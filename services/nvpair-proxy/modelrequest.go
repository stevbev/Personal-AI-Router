// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"nvpair-shared/modelrequest"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// modelRequestGate admits concurrent requests for one model, with FIFO groups
// for other models. A switch waits until every response for the current model
// has finished. Cancelled waiters never hold the queue open.
type modelRequestGate struct {
	mu     sync.Mutex
	active int
	model  string
	queue  []*modelWaiter
}

type modelWaiter struct {
	model   string
	ready   chan struct{}
	granted bool
}

func (g *modelRequestGate) schedule() {
	if g.active != 0 || len(g.queue) == 0 {
		return
	}
	g.model = g.queue[0].model
	for len(g.queue) > 0 && g.queue[0].model == g.model {
		waiter := g.queue[0]
		g.queue = g.queue[1:]
		g.active++
		waiter.granted = true
		close(waiter.ready)
	}
}

func (g *modelRequestGate) acquire(ctx context.Context, model string) (func(), error) {
	waiter := &modelWaiter{model: model, ready: make(chan struct{})}
	g.mu.Lock()
	if g.active > 0 && g.model == model && len(g.queue) == 0 {
		g.active++
		waiter.granted = true
		close(waiter.ready)
	} else {
		g.queue = append(g.queue, waiter)
		g.schedule()
	}
	g.mu.Unlock()
	var once sync.Once
	release := func() {
		once.Do(func() {
			g.mu.Lock()
			defer g.mu.Unlock()
			if waiter.granted {
				g.active--
			} else {
				for i, w := range g.queue {
					if w == waiter {
						g.queue = append(g.queue[:i], g.queue[i+1:]...)
						break
					}
				}
			}
			g.schedule()
		})
	}
	select {
	case <-ctx.Done():
		release()
		return nil, ctx.Err()
	case <-waiter.ready:
		if err := ctx.Err(); err != nil {
			release()
			return nil, err
		}
		return release, nil
	}
}

type modelRequestRelay struct {
	mu      sync.Mutex
	next    atomic.Uint64
	pending map[string]chan modelrequest.Reply
	// Lifecycle changes invalidate the last successful preparation. Concurrent
	// requests share the initial preparation without repeating the broker relay.
	preparedModel string
	generation    uint64
	preparing     *sharedModelPreparation
}

type sharedModelPreparation struct {
	model   string
	done    chan struct{}
	cancel  context.CancelFunc
	waiters int
	err     error
}

func (f *facade) prepareRequestedModel(ctx context.Context, model string) error {
	relay := &f.modelRequests
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		relay.mu.Lock()
		if relay.preparedModel == model {
			relay.mu.Unlock()
			return nil
		}
		preparation := relay.preparing
		if preparation != nil && (preparation.model != model || preparation.waiters == 0) {
			// An abandoned preparation must finish cleanup before another starts.
			relay.mu.Unlock()
			select {
			case <-preparation.done:
				continue
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		if preparation == nil {
			// No individual request owns the shared load. Its own budget remains
			// bounded, and the last interested request cancels it when leaving.
			sharedCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), modelrequest.Budget)
			preparation = &sharedModelPreparation{model: model, done: make(chan struct{}), cancel: cancel}
			relay.preparing = preparation
			relay.preparedModel = ""
			go f.runModelPreparation(sharedCtx, preparation, relay.generation)
		}
		preparation.waiters++
		relay.mu.Unlock()

		select {
		case <-preparation.done:
		case <-ctx.Done():
		}
		relay.mu.Lock()
		preparation.waiters--
		if preparation.waiters == 0 {
			preparation.cancel()
		}
		relay.mu.Unlock()
		if err := ctx.Err(); err != nil {
			return err
		}
		return preparation.err
	}
}

// runModelPreparation shares one result with the waiting requests. A successful
// load is reused only if the engine has not changed while it was loading.
func (f *facade) runModelPreparation(ctx context.Context, preparation *sharedModelPreparation, generation uint64) {
	err := f.requestModelPreparation(ctx, preparation.model)
	preparation.cancel()
	relay := &f.modelRequests
	relay.mu.Lock()
	defer relay.mu.Unlock()
	preparation.err = err
	if err == nil && generation == relay.generation && preparation.waiters > 0 {
		relay.preparedModel = preparation.model
	}
	relay.preparing = nil
	close(preparation.done)
}

func (f *facade) invalidatePreparedModel() {
	f.modelRequests.mu.Lock()
	f.modelRequests.generation++
	f.modelRequests.preparedModel = ""
	f.modelRequests.mu.Unlock()
}

func (f *facade) requestModelPreparation(ctx context.Context, model string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	relay := &f.modelRequests
	id := fmt.Sprintf("%s:%s:%d", f.host.runID, f.profile.Name, relay.next.Add(1))
	reply := make(chan modelrequest.Reply, 1)
	relay.mu.Lock()
	if len(relay.pending) >= 64 {
		relay.mu.Unlock()
		return errors.New("too many pending model preparations")
	}
	if relay.pending == nil {
		relay.pending = make(map[string]chan modelrequest.Reply)
	}
	relay.pending[id] = reply
	relay.mu.Unlock()
	defer func() { relay.mu.Lock(); delete(relay.pending, id); relay.mu.Unlock() }()
	request := modelrequest.Preparation{ID: id, Engine: f.profile.Name, Model: model}
	if err := f.host.codec.Notify(modelrequest.Request, request); err != nil {
		return err
	}
	select {
	case result := <-reply:
		if err := ctx.Err(); err != nil {
			_ = f.host.codec.Notify(modelrequest.Cancel, request)
			return err
		}
		if result.Error != "" {
			return modelPreparationFailure{status: result.Status, message: result.Error}
		}
		if result.Port != f.currentLocalBackend().Port {
			return errors.New("engine port changed while preparing the model")
		}
		return nil
	case <-ctx.Done():
		_ = f.host.codec.Notify(modelrequest.Cancel, request)
		return ctx.Err()
	}
}

func (p *Proxy) handleModelPrepared(msg *Message) bool {
	if msg.Method == modelrequest.Reset && msg.IsNotification() {
		for _, f := range p.enabledFacades() {
			f.invalidatePreparedModel()
			f.modelRequests.mu.Lock()
			for id, pending := range f.modelRequests.pending {
				select {
				case pending <- modelrequest.Reply{ID: id, Engine: f.profile.Name, Error: "engine manager restarted during model preparation", Status: http.StatusServiceUnavailable}:
				default:
				}
			}
			f.modelRequests.mu.Unlock()
		}
		return true
	}
	if msg.Method != modelrequest.ReplyMethod || !msg.IsNotification() {
		return false
	}
	var reply modelrequest.Reply
	if json.Unmarshal(msg.Params, &reply) != nil {
		return true
	}
	f := p.facadeFor(reply.Engine)
	if f == nil {
		return true
	}
	f.modelRequests.mu.Lock()
	pending := f.modelRequests.pending[reply.ID]
	f.modelRequests.mu.Unlock()
	if pending != nil {
		select {
		case pending <- reply:
		default:
		}
	}
	return true
}

// prepareModelTransport holds admission until the entire response body is
// consumed or closed, including streaming responses and failed forwards.
// modelPreparationProbe records what one attempt's model-preparation span did,
// so the estimator's cold-load exclusion (P-B6) can be answered from the span
// that actually paid the load rather than guessed from timings around it. The
// proxy has no engine-side load_duration to read — no shipped surface states it
// on a stream — so this is what `load_duration` means here: how long this
// request waited for the model to be resident before it was forwarded.
type modelPreparationProbe struct {
	// ran says the attempt went through a load-on-request preparation, which is
	// the only case whose generation is worth comparing later. A request the
	// facade never prepared — remote dispatch, or an engine with no load-on-
	// request backend — has no evidence of a swap either way.
	ran bool
	// cold says the model was not already prepared when this attempt asked, so
	// the attempt paid, or waited behind, a model load.
	cold bool
	// waited is how long that took: the model gate plus the preparation relay.
	waited time.Duration
	// generation is the facade's model-preparation generation at the moment the
	// probe ran. A different generation when the request ends means the prepared
	// model was invalidated during the request — P-B6's model swap.
	generation uint64
}

// swapped reports whether the facade invalidated its prepared model after this
// attempt's preparation. The generation moves on every invalidation — a
// lifecycle-only inventory update, an engine restart, a backend change, a
// transport failure the relay saw — and each of those means the request was
// measured against a residency picture that no longer holds.
func (probe *modelPreparationProbe) swapped(f *facade) bool {
	return probe.ran && f.modelPreparationGeneration() != probe.generation
}

// prepareModelTransport holds admission until the entire response body is
// consumed or closed, including streaming responses and failed forwards.
type prepareModelTransport struct {
	next            http.RoundTripper
	facade          *facade
	model           string
	skipPreparation bool
	// probe records what this attempt's preparation did, for the estimator.
	// Nil on the peer-ingress path, which parses usage but never reports an
	// observation of its own (ruling R2A-7).
	probe *modelPreparationProbe
}

func (t prepareModelTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	ctx, cancel := context.WithTimeout(request.Context(), modelrequest.Budget)
	defer cancel()
	// The whole wait for the model is what the request's first token paid for,
	// gate and load together, so it is what the probe measures.
	admitted := time.Now()
	release, err := t.facade.modelGate.acquire(ctx, t.model)
	if err != nil {
		return nil, err
	}
	if !t.skipPreparation {
		if t.probe != nil {
			// What the engine believed about residency, taken before this
			// request could change it: a model that was not already prepared is
			// one this attempt paid, or waited behind, a load for.
			relay := &t.facade.modelRequests
			relay.mu.Lock()
			t.probe.ran = true
			t.probe.cold = relay.preparedModel != t.model
			t.probe.generation = relay.generation
			relay.mu.Unlock()
		}
		if err := t.facade.prepareRequestedModel(ctx, t.model); err != nil {
			release()
			var failure modelPreparationFailure
			if !errors.As(err, &failure) {
				return nil, err
			}
			status := failure.status
			if status < 400 || status > 599 {
				status = http.StatusServiceUnavailable
			}
			body, encodeErr := json.Marshal(map[string]string{"error": failure.message})
			if encodeErr != nil {
				return nil, encodeErr
			}
			return &http.Response{StatusCode: status, Header: http.Header{"Content-Type": []string{"application/json"}}, Body: io.NopCloser(strings.NewReader(string(body))), Request: request}, nil
		}
	}
	if t.probe != nil {
		t.probe.waited = time.Since(admitted)
	}
	response, err := t.next.RoundTrip(request)
	if err != nil {
		t.facade.invalidatePreparedModel()
		release()
		return nil, err
	}
	if response.StatusCode == http.StatusNotFound || response.StatusCode >= http.StatusInternalServerError {
		t.facade.invalidatePreparedModel()
	}
	response.Body = &modelResponseBody{ReadCloser: response.Body, release: release}
	return response, nil
}

type modelResponseBody struct {
	io.ReadCloser
	release func()
}

func (b *modelResponseBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	if err != nil {
		b.release()
	}
	return n, err
}
func (b *modelResponseBody) Close() error { defer b.release(); return b.ReadCloser.Close() }

func (f *facade) requestTransport(next http.RoundTripper, r *http.Request, model string, probe *modelPreparationProbe) http.RoundTripper {
	if !f.profile.LoadOnRequest || model == "" || !isInferenceRequest(f.profile, r.Method, r.URL.Path) {
		return next
	}
	backend := f.currentLocalBackend()
	if !backend.LoadOnRequest {
		return next
	}
	target, ok := f.localBackendTarget()
	if !ok || target.Host != r.URL.Host {
		return next
	}
	contentType, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	// Native requests still hold the model until their responses finish, even
	// when their origin or content type forbids automatic model preparation.
	skipPreparation := len(r.Header.Values("Origin")) != 0 || err != nil || contentType != "application/json"
	return prepareModelTransport{next: next, facade: f, model: model, skipPreparation: skipPreparation, probe: probe}
}

// modelPreparationGeneration reports the facade's model-preparation generation:
// it moves whenever the prepared model is invalidated, which is the fact the
// estimator's model-swap exclusion reads. An invalidated generation is not a
// statement about which model is loaded — it says the loaded-model picture the
// in-flight requests were admitted under no longer holds.
func (f *facade) modelPreparationGeneration() uint64 {
	f.modelRequests.mu.Lock()
	defer f.modelRequests.mu.Unlock()
	return f.modelRequests.generation
}

func (f *facade) requestTransportForCandidate(c candidate, r *http.Request, model string, probe *modelPreparationProbe) http.RoundTripper {
	next := http.RoundTripper(f.host.candidateTransport(c))
	copy := r.Clone(r.Context())
	copy.URL.Scheme = c.url.Scheme
	copy.URL.Host = c.url.Host
	return f.requestTransport(next, copy, model, probe)
}

type modelPreparationFailure struct {
	status  int
	message string
}

func (e modelPreparationFailure) Error() string { return e.message }

func availableModelItems(models []string) ([]modelListItem, error) {
	items := make([]modelListItem, 0, len(models))
	for _, model := range models {
		raw, err := json.Marshal(map[string]any{"id": model, "object": "model", "owned_by": "pair", "created": 0})
		if err != nil {
			return nil, err
		}
		items = append(items, modelListItem{key: model, raw: raw})
	}
	return items, nil
}

// Available inventory is operational metadata from engine-manager. Browser
// origins still use the native engine's response and CORS decision.
func (f *facade) serveLocalAvailableModels(w http.ResponseWriter, r *http.Request) bool {
	if !f.profile.LoadOnRequest || !f.currentLocalBackend().LoadOnRequest || r.Header.Get("Origin") != "" {
		return false
	}
	route, ok := f.profile.routeFor(r.Method, r.URL.Path)
	if !ok || route.Role != roleModelListOpenAIGET {
		return false
	}
	models, known := f.discovery.LocalModels()
	if !known {
		return false
	}
	items, err := availableModelItems(models)
	if err != nil {
		writeIngressError(w, http.StatusInternalServerError, "model-inventory", "model inventory is unavailable")
		return true
	}
	records := make([]json.RawMessage, 0, len(items))
	for _, item := range items {
		records = append(records, item.raw)
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": records})
	return true
}

// Lifecycle-only updates omit Models and retain the last authoritative cached
// capability set. This lets ON and OFF take effect before the UI state event,
// independently of the next model-list poll. Empty snapshots explicitly clear it.
func (f *facade) setLocalModelInventory(inventory modelrequest.LocalInventory) error {
	f.localInventoryMu.Lock()
	defer f.localInventoryMu.Unlock()
	lifecycleOnly := inventory.Models == nil
	selfPort, _ := f.selfAddresses()
	if inventory.EnginePort < 1 || inventory.EnginePort > 65535 || inventory.EnginePort == selfPort {
		return errors.New("invalid local engine port")
	}
	if inventory.Models == nil && f.localInventory != nil {
		inventory.Models = append([]string{}, f.localInventory.Models...)
	} else {
		inventory.Models = append([]string{}, inventory.Models...)
	}
	previous := f.currentLocalBackend()
	if lifecycleOnly {
		f.invalidatePreparedModel()
	}
	if err := f.setLocalBackend(localBackend{Engine: f.profile.Name, Host: "127.0.0.1", Port: inventory.EnginePort, Healthy: inventory.Enabled && previous.Healthy && previous.Port == inventory.EnginePort, LoadOnRequest: inventory.Enabled}); err != nil {
		return err
	}
	f.localInventory = &inventory
	advertised := inventory.Models
	if !inventory.Enabled {
		advertised = []string{}
	}
	f.discovery.SetLocal(Node{ID: inventory.ID, Host: "127.0.0.1", Port: selfPort, Models: advertised, Addresses: []string{"127.0.0.1"}})
	return nil
}
