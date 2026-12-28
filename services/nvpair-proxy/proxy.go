// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"cmp"
	"context"
	"crypto/rand"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	stderrors "errors"
	"fmt"
	"io"
	"log"
	"log/slog"
	"maps"
	"math"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"nvpair-shared/applog"
	"nvpair-shared/clustertrust"
	"nvpair-shared/cors"
	"nvpair-shared/engines"
	"nvpair-shared/modelrequest"
	"nvpair-shared/models"
	"nvpair-shared/netmon"
	"nvpair-shared/netpick"
	"nvpair-shared/nodeactivity"
	"nvpair-shared/noderec"
	"nvpair-shared/schedulerwire"
)

// Version is stamped at build time via -ldflags "-X main.Version=...".
// See versions.json at the repo root for the source of truth.
var Version = "dev"

type ReadyParams struct {
	Version string `json:"version"`
	Port    int    `json:"port"`
}

// ErrorParams is sent as a JSON-RPC "error" notification when a facade hits a
// bring-up condition it wants to surface to the orchestrator. Code is a short
// machine-readable tag ("bind-failed" today); Message is a human-friendly
// string suitable for an error bar.
//
// It is no longer a pre-exit notice: a failed bind ends one facade's enable,
// not the process. The broker also learns this from the enable response, which
// carries codeFacadeBindFailed; this notification is what lets it choose the
// fallback port before that response is dispatched.
type ErrorParams struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	Port    int    `json:"port,omitempty"`
}

// codeFacadeBindFailed is the JSON-RPC error code for a facade/enable that
// failed only because the port was taken. The broker matches on it to retry on
// a fallback port; see enableProxyFacadeWithFallback in nvpair-ui-broker. It
// sits in the implementation-defined -32000..-32099 server range.
const codeFacadeBindFailed = -32010

type NodesResult struct {
	Nodes []Node `json:"nodes"`
}

type SelectParams struct {
	ID string `json:"id"`
}

type SelectedResult struct {
	ID string `json:"id"`
}

// Request events are facade-scoped: they name an engine's method, path and
// target, so they go out addressed like every other facade notification. They
// were unaddressed until the process began hosting several facades, at which
// point the broker's process-scoped router — which claims only workload and
// node-activity methods — silently dropped them instead of relaying them to
// <engine>-proxy: subscribers.
//
// RequestStartedEvent is emitted as a `proxy/request-started`
// notification the moment we've resolved a target node and are about
// to forward the request to it. Pairs with the existing
// `proxy/request` completion event by ID so the orchestrator can
// track in-flight requests per target — increment on start, decrement
// on the matching completion. Rejection-path requests (no active
// node) never get a started event because they were never in flight;
// they go straight to a completion event with an unmatched ID.
//
// NodeID is the chosen node's identifier in the discovery list. It's
// the authoritative way to attribute activity to a node card in the
// UI: Target (host:port) would be ambiguous whenever the proxy
// rewrote a local-interface address to 127.0.0.1 (see nodeURL), so
// multiple nodes could plausibly match the same Target string.
// Cluster model-list fan-out has no single node, so it reports an empty
// NodeID and the explicit Target "cluster".
type RequestStartedEvent struct {
	ID     string `json:"id"`
	NodeID string `json:"node_id,omitempty"`
	Method string `json:"method"`
	Path   string `json:"path"`
	Target string `json:"target"`
}

// RequestEvent is emitted as a `proxy/request` notification when a
// proxied request finishes (or is rejected before forwarding). The
// ID is unique within one proxy process lifetime — paired with the
// matching RequestStartedEvent so consumers can pop it from an
// in-flight map. ID is always populated even on the rejection path
// (where no Started event was emitted) so consumers don't need a
// separate code path for ID-less completions.
//
// NodeID is empty on the rejection path (no target was resolved) and
// on cluster model-list fan-out, and is the chosen node's identifier otherwise. See RequestStartedEvent
// for why attribution by NodeID is needed instead of by Target.
//
// TTFB is the time-to-first-byte: milliseconds from the moment we
// started forwarding to the node until its HTTP response status line
// came back, captured via ReverseProxy.ModifyResponse. Omitted
// (serialized as absent rather than zero) when not applicable:
// rejection path (no forward happened) and upstream-error path
// (ModifyResponse is never called on connection/dial failures). This
// is the "is the node snappy?" signal — distinct from Duration,
// which for streaming Ollama responses is dominated by token
// generation time and so doesn't really reflect latency at all.
type RequestEvent struct {
	ID     string `json:"id"`
	NodeID string `json:"node_id,omitempty"`
	// Model is the model the request named, relayed verbatim from the one
	// body probe that already exists (bufferBodyAndModel). Absent when the
	// request's route names no model — never guessed from the path, the
	// chosen node, or anything else, because a fabricated value would
	// populate a (node, model) table that never existed. This field is
	// what makes per-(node, model) TTFB and dispatch splits possible from
	// the log feed.
	Model    string `json:"model,omitempty"`
	Method   string `json:"method"`
	Path     string `json:"path"`
	Target   string `json:"target"`
	Status   int    `json:"status"`
	Duration int64  `json:"duration_ms"`
	TTFB     int64  `json:"ttfb_ms,omitempty"`
	Error    string `json:"error,omitempty"`
}

// Workload lifecycle method names (workload-manager spec 7). The proxy is
// a workload *producer*: it emits one of these per forwarded inference
// request so the broker can stamp the origin (originatedFrom) and forward it to the
// workload-manager, which broadcasts it cluster-wide. We don't emit
// workload:submitted (the proxy never queues — it forwards immediately) or
// workloads:remove (retirement is a broker concern).
const (
	workloadSubmittedMethod = "workload:submitted"
	workloadStartedMethod   = "workload:started"
	workloadCompletedMethod = "workload:completed"
	workloadErroredMethod   = "workload:errored"
)

// isInferenceRequest reports whether a request should be tracked as a cluster
// workload. Health checks, model listings and other control traffic are
// deliberately excluded so we don't flood the cluster with non-inference
// noise; the engine's profile declares which paths qualify.
//
// Kept a free function taking the profile rather than a method, so the
// classification is testable without constructing a Proxy.
func isInferenceRequest(p engineProfile, method, path string) bool {
	role, ok := p.roleFor(method, path)
	return ok && role == roleInferencePOST
}

// Workload mirrors the workload-manager spec 6 object. The proxy populates
// the fields it can observe: originatedFrom is intentionally left empty for
// the broker to stamp with the authoritative local node id (exactly like
// errors:report), while scheduledOn is set to the node this proxy actually
// routed the request to (the served candidate's node id — the same
// authoritative attribution handle), so a consumer can attribute the workload
// to where it ran rather than to where it came from. requesterId is omitted.
// Pointer fields serialize as JSON null when unset, matching the spec's
// nullable columns.
type Workload struct {
	ID             string  `json:"id"`
	Model          string  `json:"model"`
	Engine         string  `json:"engine"`
	RunID          string  `json:"runId"`
	State          string  `json:"state"`
	OriginatedFrom string  `json:"originatedFrom"`
	ScheduledOn    string  `json:"scheduledOn,omitempty"`
	CreatedAt      int64   `json:"createdAt"`
	StartedAt      *int64  `json:"startedAt"`
	CompletedAt    *int64  `json:"completedAt"`
	Error          *string `json:"error"`
	RequesterID    *string `json:"requesterId"`
	// Seq counts this workload's events, from 1, in emission order.
	//
	// The workload-manager's inter-node dedup is a permanent set, so an event
	// that repeats an earlier (state, scheduledOn) pair is indistinguishable
	// from a redelivery and is dropped by every peer. The retry loop produces
	// exactly that routinely: queued on A, placement cleared between attempts,
	// then queued on A again. Peers kept the interim unplaced record while the
	// job was running on A, so their schedulers stopped counting it against the
	// node actually doing the work.
	//
	// Sequencing each event makes the dedup exact without weakening it: a
	// broadcast retry resends an identical frame, sequence included, so a true
	// redelivery is still suppressed.
	Seq int64 `json:"seq"`
}

// workloadParams is the params envelope for a workload:* notification
// (spec 7.1): a single workloadInfo carrying the full Workload.
type workloadParams struct {
	WorkloadInfo Workload `json:"workloadInfo"`
}

// errBodyTooLarge is returned by bufferBodyAndModel when the request body
// exceeds maxInferenceBodyBytes.
var errBodyTooLarge = stderrors.New("request body exceeds 32 MiB limit")

// bufferBodyAndModel reads the request body once and returns the raw bytes
// (so each failover attempt can replay it — see the loop in handleHTTP) along
// with the JSON "model" field for workload tracking. With nameFallback set, an
// empty "model" falls back to "name", which is how /api/show clients name the
// model. Inference bodies are small (prompt + model), so full buffering is
// cheap. Returns (nil, "", nil) when the body is absent and an empty model when
// none is parseable. The caller restores r.Body from the returned bytes before
// each forward attempt. Bodies over maxInferenceBodyBytes are rejected with
// errBodyTooLarge.
func bufferBodyAndModel(r *http.Request, nameFallback bool) ([]byte, string, error) {
	if r.Body == nil {
		return nil, "", nil
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, maxInferenceBodyBytes+1))
	_ = r.Body.Close()
	if err != nil {
		return body, "", err
	}
	if len(body) > maxInferenceBodyBytes {
		return nil, "", errBodyTooLarge
	}
	var probe struct {
		Model string `json:"model"`
		Name  string `json:"name"`
	}
	if err := json.Unmarshal(body, &probe); err != nil {
		return body, "", nil
	}
	if probe.Model == "" && nameFallback {
		return body, probe.Name, nil
	}
	return body, probe.Model, nil
}

type statusCapture struct {
	http.ResponseWriter
	status int

	// idle bounds how long a single write of streamed bytes to the client may
	// block before it's abandoned. Zero disables the deadline. See
	// idleClientWriteTimeout for the rationale (killed-client / half-open
	// socket zombie jobs).
	idle time.Duration
	rc   *http.ResponseController
	// wroteErr retains the first error returned when writing the response body
	// to the client (e.g. a dead client's send buffer filling and the write
	// deadline tripping), so handleHTTP can mark the workload failed rather
	// than misreporting the truncated stream as completed.
	wroteErr error

	// upstreamAlive is called after each successful body write, but only once the
	// upstream has committed — handleHTTP sets it in ModifyResponse, so it stays
	// nil while the only thing this writer could carry is the proxy's own error
	// body. Past that point every byte written came from the node serving the
	// request, which is proof that node is working: the liveness evidence
	// discovery cannot obtain for itself while the node is too busy to answer a
	// probe. Called on the reverse proxy's copy goroutine, so it must be cheap.
	upstreamAlive func()
}

// Unwrap exposes the underlying ResponseWriter so http.ResponseController can
// reach the connection for SetWriteDeadline (and Flush) through this wrapper.
func (sc *statusCapture) Unwrap() http.ResponseWriter { return sc.ResponseWriter }

func (sc *statusCapture) WriteHeader(code int) {
	sc.status = code
	sc.ResponseWriter.WriteHeader(code)
}

// Write bounds each streamed write to the client with a deadline so a write
// blocked on a dead/half-open client fails promptly instead of hanging the
// reverse-proxy copy indefinitely. The deadline is cleared after every
// successful write, so a legitimately slow generation with long gaps between
// tokens is never penalized — only a write actively stuck on a gone client
// trips it. The first write error is retained (wroteErr) for the caller.
func (sc *statusCapture) Write(b []byte) (int, error) {
	if sc.idle > 0 {
		if sc.rc == nil {
			sc.rc = http.NewResponseController(sc.ResponseWriter)
		}
		_ = sc.rc.SetWriteDeadline(time.Now().Add(sc.idle))
	}
	n, err := sc.ResponseWriter.Write(b)
	if err != nil {
		if sc.wroteErr == nil {
			sc.wroteErr = err
		}
	} else if sc.rc != nil {
		_ = sc.rc.SetWriteDeadline(time.Time{})
	}
	// Reported on every chunk rather than once per response so a long generation
	// keeps vouching for its node for as long as it streams. The reporter
	// coalesces, so the cost of calling this per chunk is a mutex and a clock
	// read.
	if err == nil && sc.upstreamAlive != nil {
		sc.upstreamAlive()
	}
	return n, err
}

// FlushError makes the streamed flush deadline-aware. For a streaming
// (chunked) upstream, ReverseProxy flushes after every write via
// http.NewResponseController(w).Flush — and because a small chunk buffers on
// Write without touching the socket, the actual network write for it happens
// here in Flush, not in Write. Without this method that flush reaches the
// underlying connection through Unwrap with no deadline and blocks unbounded on
// a stalled client (the same zombie the Write deadline guards against). So arm
// the same idle deadline around the flush, clear it on success, and retain a
// real flush error so the workload is classified failed. Implementing
// FlushError (which also satisfies the Flusher path via the ResponseController)
// means the flush routes through here instead of unwrapping past us.
func (sc *statusCapture) FlushError() error {
	if sc.rc == nil {
		sc.rc = http.NewResponseController(sc.ResponseWriter)
	}
	if sc.idle > 0 {
		_ = sc.rc.SetWriteDeadline(time.Now().Add(sc.idle))
	}
	err := sc.rc.Flush()
	if err != nil {
		// A ResponseWriter that genuinely can't flush is not a client failure;
		// only retain real I/O errors (e.g. the deadline tripping on a dead
		// client) so we don't misreport an unsupported-flush as a failed write.
		if !stderrors.Is(err, http.ErrNotSupported) && sc.wroteErr == nil {
			sc.wroteErr = err
		}
		return err
	}
	if sc.idle > 0 {
		_ = sc.rc.SetWriteDeadline(time.Time{})
	}
	return nil
}

type Proxy struct {
	// facadeMu guards facades, which is empty until the broker enables one. The
	// process starts with no engine presence at all, so every reader has to
	// tolerate a miss rather than assume a facade exists.
	//
	// Keyed by engine because one process hosts every enabled engine's facade.
	// Each owns its own listeners, ports and dialect; what they share is this
	// host's transports, workload stream, and reservation map. See facade.go.
	facadeMu sync.Mutex
	facades  map[string]*facade

	// serveCtx is the process lifetime, and is what a facade's HTTP servers use
	// as their BaseContext. It must not be an enable request's context: that one
	// is cancelled when the request returns, which would cancel the context of
	// every request the facade later serves.
	serveCtx context.Context

	codec  *Codec
	cancel context.CancelFunc

	// mesh is this node's cluster mTLS trust fabric, loaded from --cluster-dir.
	// nil = unclustered: the LAN TLS ingress accepts nothing and the node does
	// only loopback-plaintext local routing. Read-only after startup.
	mesh *clustertrust.Mesh

	// activity coalesces the liveness reports raised when a peer's engine streams
	// response bytes back through us (see reportActivity).
	activity *nodeactivity.Reporter

	// snapshot coalesces the periodic routing snapshot debug line raised from
	// the routing path (see logRoutingSnapshotIfDue). Same coalesced-interval
	// shape as activity above: the routing path asks, no dedicated timer.
	snapshot *routingSnapshotReporter

	// priorityMu guards the scheduler's authoritative baseline and the
	// optimistic reservations made since that snapshot arrived. resolveCandidates
	// reads priority to form the failover list; reserveCandidate atomically adds
	// local dispatches before forwarding so a concurrent burst cannot repeatedly
	// choose from the same stale scheduler state.
	//
	// It also guards the per-key layer beside the node-total one (spec §6.5.1:
	// one ledger, two scopes): modelPriorities holds the applied per-(engine,
	// model) constrained orders and modelReservations the claims taken against
	// them. The node-total maps above are untouched by the per-key machinery —
	// a frame apply clears only its own key's claims, and a node-wide snapshot
	// clears only the node-total ones.
	priorityMu           sync.RWMutex
	priority             []string
	priorityPending      map[string]int
	priorityGPUPressure  map[string]int
	priorityReservations map[string]int

	// modelPriorities is the applied constrained order per (engine, model) key,
	// with the time it landed so a reader can tell a stale dump from a fresh
	// one — the per-key counterpart of appliedPriorityGeneration/At below.
	modelPriorities map[schedulerwire.ModelKey]appliedModelFrame

	// modelReservations counts the dispatches claimed against each
	// (node, key) pair since that key's frame was applied. It sits alongside
	// priorityReservations, never replacing it: the node total still carries
	// the cross-engine contention the per-key ledger deliberately cannot see,
	// and the per-key ledger carries what the node total averages away.
	modelReservations map[nodeModelReservation]int

	// pairInFlight counts this proxy's in-flight dispatches per
	// (engine, node, model). It is incremented and decremented at the exact
	// sites where a reservation is taken and released (see
	// notePairDispatchLocked and clearPairDispatchLocked), never derived
	// elsewhere, so it cannot drift from what was actually dispatched.
	//
	// observedPeakPair is the highest simultaneous pairInFlight count seen
	// per (engine, node, model). This is a measurement, not a ceiling: it is
	// a floor on what that engine demonstrably handled, and it is the number
	// stage 2 uses when an engine reports no ceiling at all. Only a proxy
	// restart resets it — a priority snapshot clears the live counts along
	// with the reservations, never the observations.
	pairInFlight     map[dispatchPair]int
	observedPeakPair map[dispatchPair]int

	// ttfbEmas holds the observed time-to-first-byte EMA per
	// (engine, node, model), sampled at each successful first content (see
	// notePairTtfb in silencebound.go). It feeds the silence bound for
	// known-free loaded owners and the Retry-After computations, and like
	// the ledgers above it is advisory and proxy-local — never a scheduler
	// input.
	ttfbEmas map[dispatchPair]ttfbEma

	// externalLoads is §6.7's external-load detector state, keyed by
	// (engine, node) — aggregates only, never per-request data (see
	// externalload.go). The sweep that writes it rides the ledger reap tick,
	// and the only reader is the routing/diagnostics dump: the verdict feeds
	// no dispatch decision in this block.
	externalLoads map[externalNodeKey]*externalLoadEntry

	// pairTouch stamps the last time each dispatch key's ledgers were
	// written — a dispatch counted against it (notePairDispatchLocked), a
	// TTFB sample recorded for it (notePairTtfb), or an admission wait
	// folded for it (noteSlotWait). reapLedgers reads it to decide which
	// observations have gone idle. Production writers always stamp, so a key
	// present without a stamp is reaped rather than kept forever.
	pairTouch map[dispatchPair]time.Time

	// observing holds the in-flight requests whose completion may become an
	// estimator observation, keyed by the attempt id their usage tail carries
	// (see observation.go). A record exists only between an attempt's commit and
	// its request's finalize, so its size is bounded by this proxy's in-flight
	// requests, and reapLedgers sweeps any record whose request span never came
	// back. It shares priorityMu with the pairInFlight ledger it samples, which
	// is what lets a concurrency fold land in the same critical section as the
	// count change it measures.
	observing map[uint64]*requestObservation

	// slotWaits holds the measured admission waits this proxy imposed per
	// (engine, node, model) — how long a request actually sat in
	// awaitLocalSlot before a slot freed (see queuestate.go). It feeds the
	// scheduler:queue-state wait statement and rotates out with the other
	// per-pair ledgers in reapLedgers.
	slotWaits map[dispatchPair]slotWaitEma

	// queueEmit is the queue-state emitter's per-pair bookkeeping: the
	// sequence it has emitted, what the last statement said, and whether the
	// drained pair's final zero has gone out (see queuestate.go). Written
	// only by the emitter goroutine under priorityMu; the ledger and capacity
	// writers merely wake it through queueWake.
	queueEmit map[dispatchPair]queueEmitState

	// queueWake is the coalescing edge signal from the ledger and capacity
	// writers to the emitter goroutine. The send is never blocking and the
	// pass reads live truth rather than counting events, so a dropped ping
	// defers a statement to the next wake at worst and a request path never
	// waits on the emitter.
	queueWake chan struct{}

	// appliedPriorityAt is when appliedPriorityGeneration was applied, so a
	// reader can tell a stale dump from a fresh one. Written and read under
	// priorityMu.
	appliedPriorityAt time.Time

	// appliedPriorityGeneration is the newest snapshot generation applied, so a
	// redelivered or superseded one cannot clear reservations twice. See
	// SetPrioritySnapshot.
	appliedPriorityGeneration uint64

	// coolMu guards coolUntil, the per-node first-byte cooldown: a candidate
	// that just spent a whole first-byte deadline without producing content is
	// ordered behind its peers until its stamp expires.
	//
	// Process-local and in-memory on purpose. The stamp records what this proxy
	// measured on its own path to that node, which is the only thing it can
	// honestly claim; nothing is shared between processes and nothing is
	// persisted. Two proxies are therefore free to disagree about a peer, each
	// reflecting its own experience, and a restart starts from no opinion.
	//
	// Shared across facades, like the reservations above: a stalled node is
	// stalled for every engine this process fronts.
	coolMu    sync.Mutex
	coolUntil map[string]time.Time

	// transportMu guards the long-lived HTTP transports reused across forwards
	// and model-list fetches. Allocating a new http.Transport per request
	// defeats connection pooling and leaks idle sockets until GC.
	//
	// Shared across facades: the pool is keyed by peer, not by engine, so a
	// second copy would double the connections this node opens to every peer.
	transportMu    sync.Mutex
	plainTransport *http.Transport
	peerTransports map[string]*http.Transport

	// runID is a per-process nonce minted at startup and stamped on every
	// workload this proxy emits. Shared across facades is correct: a workload's
	// identity is (originatedFrom, engine, runId, id), so engine already
	// separates two facades' records and only the process needs the nonce. It
	// exists because each facade's request counter restarts at 1, so without it
	// a reused id after a restart would collide in the broker's store.
	runID string

	// nextUsageAttemptID mints the per-attempt identity the usage hook
	// carries (ruling R2A-1): concurrent requests share an
	// (engine, node, model) triple, so the observation seam keys by attempt
	// and never fans in by the triple alone. Process-wide because two
	// facades can run the same triple concurrently, and two peers can route
	// to the same node.
	nextUsageAttemptID atomic.Uint64

	// noUsageInjection is the P-B7 kill switch (--no-usage-injection): it
	// disables stream_options.include_usage injection only. Observation
	// parsing still runs — Ollama-native streams carry their counts unaided,
	// and a client that set stream_options itself still grows a tail — and
	// the strip-back fires only for streams PAIR injected, so disabling
	// injection never changes what an uninjected client sees.
	noUsageInjection bool
}

// NewProxy builds a facade-less process host. Facades arrive via
// enableFacade, so nothing is listening when this returns.
func NewProxy(codec *Codec) *Proxy {
	return &Proxy{
		codec:     codec,
		runID:     newRunID(),
		activity:  nodeactivity.NewReporter(activityReportInterval),
		snapshot:  newRoutingSnapshotReporter(routingSnapshotInterval),
		queueWake: make(chan struct{}, 1),
	}
}

// facadeFor resolves the facade an addressed message names, or nil when that
// engine has no facade enabled here.
//
// An unaddressed facade-scoped message resolves to nothing: an empty engine is
// not a key. Falling back to "the only facade" would misroute as soon as a
// second one exists, which is the bug addressing is here to prevent.
func (p *Proxy) facadeFor(engine string) *facade {
	p.facadeMu.Lock()
	defer p.facadeMu.Unlock()
	return p.facades[engine]
}

// enabledFacades snapshots the live facades so a caller can iterate without
// holding facadeMu across work that might take it again.
func (p *Proxy) enabledFacades() []*facade {
	p.facadeMu.Lock()
	defer p.facadeMu.Unlock()
	out := make([]*facade, 0, len(p.facades))
	for _, f := range p.facades {
		out = append(out, f)
	}
	return out
}

// requireFacade resolves the facade for an engine-scoped request, answering the
// caller itself when that engine has none. Every engine-scoped method needs it
// now that the process starts with no facade at all: the alternative is a nil
// dereference on a request that simply arrived early.
func (p *Proxy) requireFacade(msg *Message, engine string) (*facade, bool) {
	if f := p.facadeFor(engine); f != nil {
		return f, true
	}
	p.codec.RespondError(msg.ID, -32002,
		fmt.Sprintf("no facade is enabled for engine %q on this proxy", engine))
	return nil, false
}

// activityReportInterval is how often a single node's streaming may raise a
// liveness report. A generation writes hundreds of chunks and the scanner treats
// a report as good for a minute, so anything finer is pure noise on the broker
// pipe.
const activityReportInterval = 2 * time.Second

// reportActivity tells the broker a node's engine just returned response bytes,
// so discovery can keep that node even while it is too busy to answer a liveness
// probe. This is the only liveness signal that strengthens under load, which is
// exactly when the probe-based ones fail.
//
// Reports are not filtered to remote nodes here: this proxy knows targets by URL
// and port, not by whether a uuid is its own. The scanner holds that identity and
// drops its own (see noteActivity).
func (p *Proxy) reportActivity(nodeID string) {
	if !p.activity.Due(nodeID) {
		return
	}
	if err := p.codec.Notify(noderec.NotifyNodeActivity, noderec.NodeActivityParams{HostUUID: nodeID}); err != nil {
		slog.Debug("failed to report node activity", "node_id", nodeID, "err", err)
	}
}

// newRunID returns a short random per-process nonce (hex). A crypto/rand read
// failure falls back to a timestamp — uniqueness matters more than
// unpredictability here.
func newRunID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return strconv.FormatInt(time.Now().UnixNano(), 16)
	}
	return hex.EncodeToString(b[:])
}

func (p *Proxy) Run(ctx context.Context) error {
	ctx, cancel := context.WithCancel(ctx)
	p.cancel = cancel
	p.serveCtx = ctx
	defer cancel()

	// Keep the "is this address local?" set fresh as interfaces come and go,
	// so the loopback rewrite in nodeURL stays correct after VPN/dock changes
	// or a sleep/wake IP reassignment.
	startLocalAddrWatch(ctx)

	// The measurement ledgers are bounded by a sweeper rather than by their
	// writers: it only deletes idle cells, so no request path pays for the
	// bound, and it never dials an engine.
	go p.runLedgerReaper(ctx)

	// The admission-queue truth stream (queuestate.go): one goroutine owns
	// the passes, the ledger writers only ping it, and every write it makes
	// is to the broker link — a request path can never be delayed by it.
	go p.runQueueStateEmitter(ctx)

	// No facade is brought up here: the process serves the JSON-RPC channel
	// first and binds only when the broker enables an engine. A bind failure is
	// therefore an enable failure, reported in that call's response, rather
	// than a process exit — which is what lets one engine lose a bind race
	// without taking the others down.
	err := p.readLoop(ctx)

	// The app is going away (stdin closed or ctx cancelled). Stop any
	// inference requests still in flight rather than letting them run to
	// completion: cancelling the proxy's root context propagates to every
	// in-flight request context — and thus the upstream reverse-proxy
	// connection — so the target Ollama sees the client disconnect and stops
	// generating instead of burning the GPU on a result nobody will read.
	cancel()

	// srv.Shutdown then waits for the handlers to unwind (now fast, since
	// their upstream calls were just cancelled). As each returns it emits its
	// own terminal workload:errored, so peers don't keep showing the workload
	// as a "running" ghost. A hard kill (SIGKILL) bypasses all of this.
	shutCtx, shutCancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer shutCancel()
	p.shutdown(shutCtx)

	return err
}

// Retry bounds for a single inference request.
//
// The two are not redundant, because they bound different things. An attempt is
// consumed by a dispatch, never by a resolution: finding no eligible owner
// sends nothing, so maxDispatchAttempts governs dispatch failures while
// jobDeadline governs the wait for an owner to exist at all — a wait that costs
// no attempts and would otherwise be unbounded.
//
// Both bounds are reachable. A node that sends headers and then stalls costs a
// 180s first-content cap per attempt, so with backoff the fifth dispatch would
// start past 600s and the deadline ends that job after four. The deadline is
// also the only bound on the no-owner wait.
const maxDispatchAttempts = 5

// jobDeadline is a var (not a const) only so a test can shorten it; production
// never reassigns it.
var jobDeadline = 10 * time.Minute

// targetWatchInterval is how often an in-flight attempt rechecks that its
// target is still in discovery. It bounds detection latency only: the effect is
// to replace a full first-content budget spent waiting on a node that is
// already gone with a sub-second abort.
//
// A var (not a const) only so a test can shorten it; production never
// reassigns it.
var targetWatchInterval = 500 * time.Millisecond

// defaultRetryBackoff is the delay before a retry, indexed by the number of
// dispatches already made and clamped to the last entry. It also paces the poll
// while no owner is available.
var defaultRetryBackoff = []time.Duration{time.Second, 2 * time.Second, 4 * time.Second, 8 * time.Second}

// retryBackoff is the schedule in force. A var (not a const) only so a test can
// shorten it; production never reassigns it. Naming the default separately lets
// a test that asserts the schedule itself put the real one back.
var retryBackoff = defaultRetryBackoff

// backoffFor returns the delay before the next dispatch, jittered and never
// longer than the time left before the deadline.
func backoffFor(dispatches int, remaining time.Duration) time.Duration {
	if len(retryBackoff) == 0 || remaining <= 0 {
		return 0
	}
	i := max(dispatches-1, 0)
	if i >= len(retryBackoff) {
		i = len(retryBackoff) - 1
	}
	d := retryBackoff[i]
	// Jitter by up to ±25% so a burst of requests that all failed against the
	// same node does not retry in lockstep and re-collide. The clock's
	// nanosecond low bits are the entropy source: they differ between
	// concurrent handlers, and `rand` here is crypto/rand, whose interface is
	// far heavier than spreading a backoff warrants.
	if spread := int64(d) / 2; spread > 0 {
		d = time.Duration(int64(d) - spread/2 + time.Now().UnixNano()%(spread+1))
	}
	if d > remaining {
		d = remaining
	}
	return d
}

// waitBeforeRetry sleeps d, reporting false if the request was abandoned while
// waiting. A client that has gone away should not keep a retry budget alive:
// nobody is left to receive the answer, so the remaining attempts are better
// spent on work someone is waiting for.
func waitBeforeRetry(ctx context.Context, d time.Duration) bool {
	if ctx.Err() != nil {
		return false
	}
	if d <= 0 {
		return true
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-ctx.Done():
		return false
	}
}

// errFirstBodyTimeout is returned by awaitFirstBody when an upstream sent its
// headers but produced no content within the budget.
var errFirstBodyTimeout = stderrors.New("upstream sent no response body within the first-byte budget")

// errTargetGone is the reason an attempt was abandoned because its target left
// discovery. It replaces the bare "context canceled" the transport reports,
// which in a log is indistinguishable from the client hanging up.
var errTargetGone = stderrors.New("target node left discovery mid-request")

// Attempt outcomes for attemptClaim.
const (
	attemptPending int32 = iota
	attemptCommitted
	attemptAbandoned
)

// attemptClaim resolves the race between committing an attempt and abandoning
// it because its target left discovery.
//
// Both can become true at once: the watcher's discovery check can pass while
// the commit path is already running, and between the first body byte arriving
// and the commit finishing that path does a synchronous notification write and
// takes two mutexes. A pair of channels cannot express which happened first —
// closing one says an event occurred, not that it won — so the outcome is one
// value that each side claims by compare-and-swap.
//
// Exactly one of commit and abandon succeeds, and callers must honor the
// result: a false from commit means this attempt is being cancelled and must
// not be served, and a false from abandon means the response is already
// committed and must not be torn down.
type attemptClaim struct {
	state atomic.Int32
}

// commit claims the attempt for the response. Idempotent, so an already
// committed attempt still reports true.
func (a *attemptClaim) commit() bool {
	return a.state.CompareAndSwap(attemptPending, attemptCommitted) ||
		a.state.Load() == attemptCommitted
}

// abandon claims the attempt for cancellation, reporting false when the
// response has already committed.
//
// A committed first byte wins on purpose. The byte is direct evidence that this
// node is serving this request, whereas an absence from discovery can be a
// transient announcement gap; cancelling then would truncate a working stream.
func (a *attemptClaim) abandon() bool {
	return a.state.CompareAndSwap(attemptPending, attemptAbandoned)
}

// settled reports whether either side has claimed the outcome.
func (a *attemptClaim) settled() bool {
	return a.state.Load() != attemptPending
}

// abandoned reports whether cancellation won.
func (a *attemptClaim) abandoned() bool {
	return a.state.Load() == attemptAbandoned
}

// bodyWithPeek re-attaches an already-read first byte ahead of the rest of an
// upstream body, while keeping Close bound to the original so the connection
// is still released.
type bodyWithPeek struct {
	io.Reader
	io.Closer
}

// awaitFirstBody blocks until the upstream produces the first byte of its
// response body, and returns that byte spliced back onto the front of the
// stream.
//
// It exists because response headers are not a reliable signal that an engine
// has started work, and the difference is engine-specific. LM Studio answers a
// streaming request with 200 and headers ~12ms after accepting it and then
// holds the connection open, silent, for the entire time the request waits
// behind other work — measured at 128s behind a single-slot generation. Ollama
// withholds headers until generation begins. Committing on headers therefore
// meant that on LM Studio the proxy bound itself to a node that had merely
// accepted the request: the header timeout could never fire, failover was
// impossible, and a node dying during the wait took the job with it.
//
// The first content byte is the signal both engines agree on, and it is a real
// one — no SSE keepalive or empty role delta arrives during the wait, so the
// byte means generation actually started.
//
// A read that ends in EOF with no bytes is an empty body, which is a complete
// (if unusual) response and commits. A genuine read error before any content
// is retryable, like any other pre-commit upstream failure.
func awaitFirstBody(body io.ReadCloser, budget time.Duration) (io.ReadCloser, error) {
	type peeked struct {
		b   []byte
		err error
	}
	// Buffered so the reader goroutine can always finish. On the timeout path
	// ReverseProxy closes resp.Body, which unblocks the pending Read.
	ch := make(chan peeked, 1)
	go func() {
		var one [1]byte
		n, err := body.Read(one[:])
		ch <- peeked{b: one[:n], err: err}
	}()

	timer := time.NewTimer(budget)
	defer timer.Stop()
	select {
	case p := <-ch:
		if len(p.b) == 0 && p.err != nil && !stderrors.Is(p.err, io.EOF) {
			return nil, p.err
		}
		return bodyWithPeek{Reader: io.MultiReader(bytes.NewReader(p.b), body), Closer: body}, nil
	case <-timer.C:
		return nil, errFirstBodyTimeout
	}
}

// Timeouts for upstream connections. Logged at startup so they're always
// present in any captured log for post-mortem analysis.
const (
	proxyDialTimeout     = 10 * time.Second
	proxyKeepAlive       = 30 * time.Second
	proxyMaxIdleConns    = 50
	proxyIdleConnTimeout = 90 * time.Second
	// Inbound http.Server limits — keep IdleTimeout aligned with client
	// IdleConnTimeout so idle keep-alives are reaped on both sides.
	proxyReadHeaderTimeout = 10 * time.Second
	proxyServerIdleTimeout = 90 * time.Second
	maxModelListBytes      = 16 << 20
	// maxInferenceBodyBytes caps a single proxied request body. handleHTTP
	// buffers the whole body to replay it across failover attempts, so an
	// uncapped read lets any loopback client grow the proxy until it OOMs.
	// Bodies over the cap are rejected with 413 before any routing work
	// happens.
	maxInferenceBodyBytes = 32 << 20
)

// idleClientWriteTimeout bounds how long a single write of streamed response
// bytes to the client may block. A killed client can leave a half-open socket
// whose kernel send buffer fills and never drains; without this deadline the
// reverse-proxy copy blocks indefinitely (TCP retransmit backoff runs into
// minutes, and r.Context() never fires when no FIN/RST arrives), so the request
// handler never returns and its terminal workload event is never emitted — the
// "zombie job" left showing as running until PAIR restarts. statusCapture.Write
// resets the deadline after every successful write, so this only trips a write
// that is actively stuck on a gone client, never a slow-but-live generation.
//
// It is a var (not a const) only so a test can shorten it to exercise the
// deadline against a real socket; production never reassigns it.
var idleClientWriteTimeout = 30 * time.Second

// firstBodyTimeout bounds how long awaitFirstBody waits for an engine to emit
// its first content byte, measured from the arrival of headers. The wait for
// headers itself is unbounded: the transport sets no response-header timeout.
// Keeping it generous is deliberate — it also covers a cold model load, which
// is real work rather than a stall, and which cannot be told apart from a queue
// wait from outside the engine.
//
// On a node that states free slots for a loaded model an attempt's budget is
// instead the silence bound (silencebound.go): silence there is evidence of
// trouble rather than of a queue wait, so amendment 1(ii) bounds it. Every
// other attempt keeps this budget.
//
// It is a var (not a const) only so a test can shorten it; production never
// reassigns it.
var firstBodyTimeout = 180 * time.Second

// candidateCooldown is how long a node that spent a full first-byte deadline
// without producing content is ordered behind its peers. It is set on its own,
// not derived from firstBodyTimeout.
//
// It is a var (not a const) only so a test can shorten it; production never
// reassigns it.
var candidateCooldown = 120 * time.Second

var modelListClient = &http.Client{
	Transport: &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   proxyDialTimeout,
			KeepAlive: proxyKeepAlive,
		}).DialContext,
		ResponseHeaderTimeout: proxyDialTimeout,
		MaxIdleConns:          proxyMaxIdleConns,
		IdleConnTimeout:       proxyIdleConnTimeout,
	},
	Timeout: proxyDialTimeout,
}

// shutdown stops every facade and then releases the process-wide outbound
// transport pool. The pool is closed here rather than in facade.stopServing
// because it is shared: closing it per facade would drop another engine's
// pooled connections to every peer.
func (p *Proxy) shutdown(ctx context.Context) {
	// Every facade, then the shared transports: the pool is process-wide, so
	// closing it before a facade has drained would cut that facade's own
	// in-flight upstream connections.
	for _, f := range p.enabledFacades() {
		f.stopServing(ctx)
	}
	p.closeIdleTransports()
}

// emitWorkload sends a workload:* lifecycle notification to the
// orchestrator. The broker stamps the origin (originatedFrom) and forwards it to the
// workload-manager; a failed write is logged but never blocks the request.
func (p *Proxy) emitWorkload(method string, w Workload) {
	if err := p.codec.Notify(method, workloadParams{WorkloadInfo: w}); err != nil {
		slog.Warn("failed to emit workload notification", "method", method, "err", err)
	}
}

// candidate is one forwarding target: the node's discovery ID (the
// authoritative attribution handle, stable across nodeURL's 127.0.0.1
// rewrite) and its resolved URL. peerUUID is set for a remote cluster peer:
// the request is dialed over cluster mTLS to the peer's promoted proxy (https),
// pinned to that peer's exact server cert. Empty peerUUID means a plain-HTTP
// dial — the local backend (self) or an explicit manual node.
type candidate struct {
	localInventoryKnown bool
	availableModels     []string

	id       string
	url      *url.URL
	peerUUID string

	// node is the discovery node this candidate resolved from, carried so the
	// reservation path can match the candidate to a constrained order's frame
	// entry through providerIdentity — candidate IDs may be manual keys, while
	// frame entries are host UUIDs — and read the node's own capacity record
	// for the ceiling check. Zero for candidates no node produced.
	node Node
}

// candidateTransport returns the reverse-proxy / model-list transport for a
// candidate. Plain/self/manual candidates share one long-lived Transport.
// Cluster peers share one long-lived mTLS Transport per peerUUID. Callers must
// not CloseIdleConnections on the returned value except via closeIdleTransports.
func (p *Proxy) candidateTransport(c candidate) *http.Transport {
	if c.peerUUID == "" {
		return p.plainHTTPTransport()
	}
	return p.peerHTTPTransport(c.peerUUID)
}

func newProxyTransport(tlsCfg *tls.Config) *http.Transport {
	tr := &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   proxyDialTimeout,
			KeepAlive: proxyKeepAlive,
		}).DialContext,
		MaxIdleConns:        proxyMaxIdleConns,
		MaxIdleConnsPerHost: proxyMaxIdleConns,
		IdleConnTimeout:     proxyIdleConnTimeout,
	}
	if tlsCfg != nil {
		tr.TLSClientConfig = tlsCfg
	}
	return tr
}

func (p *Proxy) plainHTTPTransport() *http.Transport {
	p.transportMu.Lock()
	defer p.transportMu.Unlock()
	if p.plainTransport == nil {
		p.plainTransport = newProxyTransport(nil)
	}
	return p.plainTransport
}

func (p *Proxy) peerHTTPTransport(peerUUID string) *http.Transport {
	p.transportMu.Lock()
	defer p.transportMu.Unlock()
	if tr, ok := p.peerTransports[peerUUID]; ok {
		if p.mesh != nil && p.mesh.HasPin(peerUUID) {
			return tr
		}
		tr.CloseIdleConnections()
		delete(p.peerTransports, peerUUID)
	}
	if p.mesh == nil {
		return unpinnedPeerTransport()
	}
	cfg, ok := p.mesh.ClientTLSConfig(peerUUID)
	if !ok {
		return unpinnedPeerTransport()
	}
	tr := newProxyTransport(cfg)
	if p.peerTransports == nil {
		p.peerTransports = make(map[string]*http.Transport)
	}
	p.peerTransports[peerUUID] = tr
	return tr
}

// errPeerUnpinned is the dial error of a fail-closed peer transport: the
// peer's certificate pin was absent when the transport was built.
var errPeerUnpinned = stderrors.New("peer is not a pinned cluster member")

// unpinnedPeerTransport returns a transport that fails every dial. It is the
// fail-closed answer when a peer has no live certificate pin — used instead
// of an unpinned (plaintext-auth) transport so a vanished pin can never
// silently downgrade a peer connection.
func unpinnedPeerTransport() *http.Transport {
	return &http.Transport{
		DialContext: func(_ context.Context, _, _ string) (net.Conn, error) {
			return nil, errPeerUnpinned
		},
	}
}

// dropUnpinnedPeerTransports closes idle conns for peer Transports whose pins
// are gone. Safe to call from the mesh Watch callback.
func (p *Proxy) dropUnpinnedPeerTransports() {
	p.transportMu.Lock()
	defer p.transportMu.Unlock()
	for uuid, tr := range p.peerTransports {
		if p.mesh != nil && p.mesh.HasPin(uuid) {
			continue
		}
		tr.CloseIdleConnections()
		delete(p.peerTransports, uuid)
	}
}

func (p *Proxy) closeIdleTransports() {
	p.transportMu.Lock()
	defer p.transportMu.Unlock()
	if p.plainTransport != nil {
		p.plainTransport.CloseIdleConnections()
	}
	for uuid, tr := range p.peerTransports {
		tr.CloseIdleConnections()
		delete(p.peerTransports, uuid)
	}
}

// retrySignal is returned from ModifyResponse to abort a retryable upstream
// response before its body streams to the client, so handleHTTP can fail over
// to the next candidate. It's a distinct type rather than errors.New(...)
// because this package aliases nvpair-shared/errors as `errors` (which has no New).
type retrySignal struct{}

func (retrySignal) Error() string { return "nvpair-proxy: retry next candidate" }

type modelListItem struct {
	key    string
	digest string
	raw    json.RawMessage
}

type modelListResult struct {
	headers http.Header
	denied  bool
	// unavailable marks a candidate that never answered — unreachable or a
	// server error — as opposed to one that answered unusably. Only the former
	// is excluded from the CORS intersection.
	unavailable bool
	items       []modelListItem
	ok          bool
	err         error
}

// serveModelList queries every candidate concurrently and returns the engine's
// model-list envelope with duplicate model records removed. Results are merged
// in candidate order, not completion order, so duplicate metadata is
// deterministic while an unavailable peer cannot hide healthy inventories.
//
// matchedRoute selects the wire dialect and the optional upstream path. The
// client-facing path remains unchanged in telemetry and in the merged response.
func (f *facade) serveModelList(w http.ResponseWriter, r *http.Request, matchedRoute route, candidates []candidate) (int, error) {
	p := f.host
	openAI := matchedRoute.Role == roleModelListOpenAIGET
	writeJSON := func(status int, body []byte) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.WriteHeader(status)
		_, _ = w.Write(body)
	}
	results := make([]modelListResult, len(candidates))
	var wg sync.WaitGroup
	for i, cand := range candidates {
		if openAI && cand.localInventoryKnown && r.Header.Get("Origin") == "" {
			items, err := availableModelItems(cand.availableModels)
			results[i] = modelListResult{items: items, ok: err == nil, err: err}
			continue
		}
		target := *cand.url
		target.Path = matchedRoute.upstreamPath()
		if matchedRoute.UpstreamPath == "" {
			target.RawPath = r.URL.RawPath
		} else {
			target.RawPath = ""
		}
		target.RawQuery = r.URL.RawQuery
		upstream, err := http.NewRequestWithContext(r.Context(), http.MethodGet, target.String(), nil)
		if err != nil {
			results[i].err = err
			continue
		}
		upstream.Header = cors.FanoutHeaders(r.Header)
		upstream.Header.Del("Content-Length")
		if upstream.Header.Get("Accept") == "" {
			upstream.Header.Set("Accept", "application/json")
		}

		// A cluster-peer candidate is queried over mTLS to its promoted proxy;
		// self/manual candidates use the shared plain client.
		clientCopy := *modelListClient
		clientCopy.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
		client := &clientCopy
		if cand.peerUUID != "" {
			client.Transport = p.candidateTransport(cand)
		}

		wg.Go(func() {
			resp, err := client.Do(upstream)
			if err != nil {
				f.targets.Forget(cand.id)
				results[i] = modelListResult{unavailable: true, err: err}
				return
			}
			defer resp.Body.Close()
			responseHeaders := cors.EndToEndHeaders(resp.Header)
			results[i].headers = responseHeaders
			if r.Header.Get("Origin") != "" && (resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden || (resp.StatusCode == http.StatusOK && !cors.AllowsOrigin(responseHeaders, r.Header.Get("Origin")))) {
				results[i].denied = true
				return
			}
			if resp.StatusCode >= 500 {
				results[i] = modelListResult{unavailable: true, err: fmt.Errorf("upstream returned %s", resp.Status)}
				return
			}
			if resp.StatusCode != http.StatusOK {
				results[i].err = fmt.Errorf("upstream returned %s", resp.Status)
				return
			}
			body, err := io.ReadAll(io.LimitReader(resp.Body, maxModelListBytes+1))
			if err != nil {
				results[i].err = err
				return
			}
			if len(body) > maxModelListBytes {
				results[i].err = fmt.Errorf("model list exceeds %d bytes", maxModelListBytes)
				return
			}
			var envelope struct {
				Models *[]json.RawMessage `json:"models"`
				Data   *[]json.RawMessage `json:"data"`
			}
			if err := json.Unmarshal(body, &envelope); err != nil {
				results[i].err = err
				return
			}
			models := envelope.Models
			if openAI {
				models = envelope.Data
			}
			if models == nil {
				results[i].err = fmt.Errorf("upstream response has no model array")
				return
			}
			items := make([]modelListItem, 0, len(*models))
			for _, raw := range *models {
				var identity struct {
					ID     string `json:"id"`
					Model  string `json:"model"`
					Name   string `json:"name"`
					Digest string `json:"digest"`
				}
				if err := json.Unmarshal(raw, &identity); err != nil {
					results[i].err = fmt.Errorf("invalid model record: %w", err)
					return
				}
				key := identity.ID
				if !openAI {
					key = identity.Model
					if key == "" {
						key = identity.Name
					}
					key = f.profile.normalizeModel(key)
				}
				if key == "" {
					results[i].err = fmt.Errorf("model record has no identity")
					return
				}
				// The remote list can be fresher than discovery. Do not list a
				// model before this facade's owner gate can route it.
				if f.profile.LoadOnRequest && cand.availableModels != nil && !slices.Contains(cand.availableModels, key) {
					continue
				}
				items = append(items, modelListItem{key: key, digest: identity.Digest, raw: raw})
			}
			results[i] = modelListResult{items: items, ok: true, headers: responseHeaders}
		})
	}
	wg.Wait()

	var combinedHeaders http.Header
	if r.Header.Get("Origin") != "" {
		headers := make([]http.Header, 0, len(results))
		invalidInventory := false
		for _, result := range results {
			// An engine that answered and refused the origin is a real denial;
			// its peers must not vote it away.
			if result.denied {
				writeJSON(http.StatusForbidden, []byte(`{"error":"an engine denied access to the model list"}`))
				return http.StatusForbidden, fmt.Errorf("engine denied model list")
			}
			// An engine that never answered expressed no opinion. Its models
			// are dropped from the merged list below, so intersecting its
			// absent headers would let one unreachable node deny the browser
			// access to every reachable one.
			if result.unavailable {
				continue
			}
			// An engine that answered unusably is reachable and broken. Do not
			// quietly hand a browser a list that silently omits it.
			if !result.ok {
				invalidInventory = true
			}
			headers = append(headers, result.headers)
		}
		if len(headers) == 0 {
			writeJSON(http.StatusBadGateway, []byte(`{"error":"model inventory unavailable"}`))
			return http.StatusBadGateway, fmt.Errorf("model inventory unavailable")
		}
		var allowed bool
		combinedHeaders, allowed = cors.Combine(r, headers)
		if invalidInventory {
			if allowed {
				maps.Copy(w.Header(), combinedHeaders)
			}
			writeJSON(http.StatusBadGateway, []byte(`{"error":"model inventory unavailable"}`))
			return http.StatusBadGateway, fmt.Errorf("model inventory unavailable")
		}
		if !allowed {
			writeJSON(http.StatusForbidden, []byte(`{"error":"engines do not all permit access to the model list"}`))
			return http.StatusForbidden, fmt.Errorf("engines denied model list")
		}
	}

	success := false
	models := make([]json.RawMessage, 0)
	seen := make(map[string]modelListItem)
	for i, result := range results {
		if !result.ok {
			slog.Debug("model list candidate unavailable",
				"node_id", candidates[i].id, "target", candidates[i].url.Host, "err", result.err)
			continue
		}
		success = true
		for _, item := range result.items {
			if previous, duplicate := seen[item.key]; duplicate {
				if previous.digest != "" && item.digest != "" && previous.digest != item.digest {
					slog.Warn("conflicting model digests across candidates",
						"model", item.key, "first_digest", previous.digest,
						"other_digest", item.digest, "node_id", candidates[i].id)
				}
				continue
			}
			seen[item.key] = item
			models = append(models, item.raw)
		}
	}
	if !success {
		err := fmt.Errorf("no valid model list from %d candidate(s)", len(candidates))
		writeJSON(http.StatusServiceUnavailable, []byte(`{"error":"model inventory unavailable"}`))
		return http.StatusServiceUnavailable, err
	}
	var body []byte
	var err error
	if openAI {
		body, err = json.Marshal(struct {
			Object string            `json:"object"`
			Data   []json.RawMessage `json:"data"`
		}{Object: "list", Data: models})
	} else {
		body, err = json.Marshal(struct {
			Models []json.RawMessage `json:"models"`
		}{Models: models})
	}
	if err != nil {
		writeJSON(http.StatusInternalServerError, []byte(`{"error":"failed to encode model inventory"}`))
		return http.StatusInternalServerError, err
	}
	maps.Copy(w.Header(), combinedHeaders)
	writeJSON(http.StatusOK, body)
	return http.StatusOK, nil
}

func (f *facade) handleHTTP(w http.ResponseWriter, r *http.Request) {
	p := f.host
	start := time.Now()

	// PAIR's own availability endpoint is answered locally, immediately —
	// before the body buffer and before resolveCandidates below — because it
	// reports what the proxy already holds and must answer even with zero
	// candidates known: no engine needs to be reachable. handlePlain has
	// already admitted only loopback, and the cluster mTLS personality never
	// reaches this function at all (see capacityhttp.go).
	if matchedRoute, ok := f.profile.routeFor(r.Method, r.URL.Path); ok && matchedRoute.Role.isCapacity() {
		f.serveCapacity(w, r)
		return
	}

	// Allocate the request ID up front so both code paths (rejection
	// and forward) can stamp the same value into their notification.
	// The rejection path never emits a Started event, so its ID won't
	// appear in any orchestrator in-flight map — that's fine; the
	// completion event still bumps the failed counter regardless of
	// whether a matching Started was seen.
	reqID := strconv.FormatUint(f.nextRequestID.Add(1), 10)

	// Parse the request's model before choosing a node. Model eligibility
	// applies to inference routes and model lookups (/api/show); other control
	// endpoints retain their existing routing behavior even when their JSON
	// happens to contain a model field.
	isInf := isInferenceRequest(f.profile, r.Method, r.URL.Path)
	role, routed := f.profile.roleFor(r.Method, r.URL.Path)
	lookup := routed && role == roleModelLookupPOST
	bodyBytes, model, bodyErr := bufferBodyAndModel(r, lookup)
	if bodyErr != nil {
		// errBodyTooLarge (413) is answered here so the oversized body never
		// reaches candidate selection or an engine. Any other read error
		// leaves bodyBytes as whatever was read before the failure.
		if stderrors.Is(bodyErr, errBodyTooLarge) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusRequestEntityTooLarge)
			_, _ = w.Write([]byte(`{"error":"request body exceeds 32 MiB limit"}`))
			_ = f.notify("proxy/request", RequestEvent{
				ID: reqID, Method: r.Method, Path: r.URL.Path, Target: "rejected",
				Status: http.StatusRequestEntityTooLarge, Duration: time.Since(start).Milliseconds(),
				Error: bodyErr.Error(),
			})
			return
		}
		slog.Warn("request body read error", "id", reqID, "err", bodyErr)
	}
	// Usage injection (spec §6.6, P-B7): on an OpenAI-dialect streaming
	// request from a client that set no stream_options of its own, PAIR adds
	// stream_options.include_usage so engines that hide usage behind it
	// (llama.cpp, vLLM) grow a usage tail the estimator can read. The rules
	// are hard (injectUsageOptions): never override the client's own
	// stream_options, stream:true only, JSON object only — anything else is
	// forwarded byte-identical, and a body that cannot be safely rewritten is
	// never mutated "best effort" (absent ≠ zero).
	//
	// The dialect classifier already gates on the inference role and names
	// exactly the OpenAI chat routes the parser can read back — never
	// /v1/responses, whose dialect's usage shape it cannot observe, so
	// injection there would be pure risk with no benefit (ruling R2A-5) —
	// and gates Ollama-native observation on the request declaring
	// stream:true, so a buffered native response never reaches the estimator
	// (ruling R2A-6). A body whose read errored is never rewritten —
	// whatever bytes arrived before the failure are forwarded as they are,
	// not mutated on a best-effort parse. The re-encoded body is what every
	// attempt replays; the attempt loop recomputes attemptReq.ContentLength
	// from it, and the tail filter attached in ModifyResponse takes the grown
	// usage chunk back before the client sees it (the strip fires only for
	// injected streams — with --no-usage-injection, or when the client set
	// stream_options itself, observation still runs but not one byte is held
	// back).
	dialect := f.profile.usageDialect(r.Method, r.URL.Path, bodyRequestsStream(bodyBytes))
	usageInjected := false
	if dialect == usageDialectInjectOpenAI && bodyErr == nil && !p.noUsageInjection && bodyBytes != nil {
		if injected, ok := injectUsageOptions(bodyBytes); ok {
			bodyBytes = injected
			usageInjected = true
		}
	}
	routingModel := ""
	if isInf || lookup {
		routingModel = model
	}
	candidates := f.resolveCandidates(routingModel)
	if cors.IsPreflight(r) {
		targets := make([]cors.Target, 0, len(candidates))
		for _, cand := range candidates {
			targets = append(targets, cors.Target{URL: cand.url, Transport: p.candidateTransport(cand)})
		}
		sc := &statusCapture{ResponseWriter: w, status: http.StatusOK}
		cors.ServePreflight(sc, r, targets)
		f.notify("proxy/request", RequestEvent{ID: reqID, Method: r.Method, Path: r.URL.Path, Target: "cluster", Status: sc.status, Duration: time.Since(start).Milliseconds()})
		return
	}
	// held is this request's claim on a node's capacity while it is in flight.
	// resMu guards it because failover re-points it from the ReverseProxy's
	// callbacks while the disconnect watcher may be releasing it.
	var (
		resMu sync.Mutex
		held  reservation
	)
	if isInf && model != "" {
		candidates, held = p.reserveCandidate(f, model, candidates)
	}
	// obs is this request's estimator record, opened at the commit point of the
	// attempt that serves it and closed in the finalize defer below. It stays nil
	// for everything the estimator cannot measure: not inference, no model named,
	// or a route whose token usage this proxy cannot read (observation.go).
	//
	// movedAfterCommit records that this request's capacity claim relocated while
	// its stream was live — P-B6's reservation move. coldRow records that the
	// serving node's own capacity row said the model was not resident when this
	// request resolved, which is a load the request paid. prep records the same
	// fact for a local load-on-request engine, from the preparation span.
	// spannedMoreThanOneDispatch says the attempt span covered a failover or a
	// retry round, which is what makes wall and ttfb describe two nodes at once.
	var (
		obs                        *requestObservation
		movedAfterCommit           bool
		coldRow                    bool
		prep                       modelPreparationProbe
		spannedMoreThanOneDispatch bool
	)

	// Released exactly once, whichever way the request ends: normal unwind,
	// client disconnect, or an early return below. Without this a node stays
	// counted as loaded until the next scheduler snapshot, so a steady trickle
	// of short requests makes it look busier than it is and drives dispatch
	// away from it.

	// Both accessors release resMu by defer. The release itself runs from a
	// defer, so a resMu stranded by a panic in the move would deadlock this
	// request against its own cleanup.
	moveHeld := func(nodeID string) {
		resMu.Lock()
		defer resMu.Unlock()
		claimBefore := held
		held = p.moveReservation(held, nodeID)
		// A claim that lands on a node other than the one serving the committed
		// stream invalidates the concurrency window that stream is measuring:
		// the ledger cell the sample was read from is no longer the cell the
		// request lives in. An unheld reservation (no scheduler ceiling to claim)
		// is not a move, and a move only relocates a claim that was actually
		// held, so both tests are needed.
		if obs != nil && claimBefore.held && held.nodeID != obs.nodeID {
			movedAfterCommit = true
		}
	}
	defer func() {
		resMu.Lock()
		defer resMu.Unlock()
		p.releaseReservation(held)
		held = reservation{}
	}()
	if matchedRoute, ok := f.profile.routeFor(r.Method, r.URL.Path); ok && matchedRoute.Role.isModelList() {
		if len(candidates) > 0 {
			_ = f.notify("proxy/request-started", RequestStartedEvent{
				ID: reqID, Method: r.Method, Path: r.URL.Path, Target: "cluster",
			})
		}
		status, err := f.serveModelList(w, r, matchedRoute, candidates)
		errText := ""
		if err != nil {
			errText = err.Error()
		}
		_ = f.notify("proxy/request", RequestEvent{
			ID: reqID, Method: r.Method, Path: r.URL.Path, Target: "cluster",
			Status: status, Duration: time.Since(start).Milliseconds(), Error: errText,
		})
		return
	}
	if len(candidates) == 0 {
		rejectionBody := `{"error":"no active node selected or available"}`
		rejectionError := "no active node"
		rejectionStatus := http.StatusBadGateway
		if routingModel != "" {
			rejectionBody = `{"error":"no available node advertises the requested model"}`
			rejectionError = "no node advertises requested model"
			if lookup {
				// A model lookup for a model nobody has is a not-found, as
				// Ollama itself answers it, not a gateway failure.
				rejectionStatus = http.StatusNotFound
			}
		}
		slog.Warn("proxy request rejected",
			"id", reqID, "method", r.Method, "path", r.URL.Path,
			"remote", r.RemoteAddr, "reason", rejectionError)
		// Not http.Error: it labels the body text/plain, so clients that read
		// the error from a JSON response (ollama-js, for one) show it raw.
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.WriteHeader(rejectionStatus)
		w.Write([]byte(rejectionBody))
		_ = f.notify("proxy/request", RequestEvent{
			ID:       reqID,
			Method:   r.Method,
			Path:     r.URL.Path,
			Status:   rejectionStatus,
			Duration: time.Since(start).Milliseconds(),
			Error:    rejectionError,
		})
		return
	}
	// shouldRetry reports whether an upstream status warrants failing over to
	// the next candidate: busy/unavailable/gateway statuses, plus a 404 on an
	// inference call or model lookup (an advertised owner's inventory may have
	// become stale).
	// Genuine client errors (400/401/422…) are not retried — they'd fail
	// identically on every node.
	shouldRetry := func(code int) bool {
		switch code {
		case http.StatusRequestTimeout,
			http.StatusTooManyRequests,
			http.StatusBadGateway,
			http.StatusServiceUnavailable,
			http.StatusGatewayTimeout:
			return true
		case http.StatusNotFound:
			return isInf || lookup
		}
		return code >= 500
	}

	var (
		servedNodeID string
		servedTarget string
		ttfbMs       int64
		proxyErr     string
		finalStatus  int
		started      bool
		wl           *Workload
	)

	// wlSeq numbers this workload's events. Every mutation of wl below happens
	// either before the watcher goroutine exists or under wlMu, so a plain
	// counter is enough; see Workload.Seq for why the sequence is needed.
	var wlSeq int64
	nextWlSeq := func() int64 { wlSeq++; return wlSeq }

	// Emit workload:submitted the moment the request is admitted, before any
	// dispatch. A burst of concurrent inference requests must surface as job
	// cards immediately — the upstream engine serializes work on a single GPU
	// slot, so a card that waited for the upstream response would leave every
	// queued job invisible until the node dequeued it, one at a time (a prior
	// regression). "queued" is what makes that visible without claiming the
	// engine is generating, which only becomes true at the commit point below.
	//
	// scheduledOn is left empty here: nothing has been dispatched yet, and the
	// scheduler counts pending work by scheduledOn, so naming a node we have
	// not tried would inflate its load. Each dispatch and each gap between
	// attempts re-points it.
	if isInf && model != "" {
		createdMs := start.UnixMilli()
		wl = &Workload{
			ID:        reqID,
			Model:     model,
			Engine:    f.profile.Name,
			RunID:     p.runID,
			State:     "queued",
			CreatedAt: createdMs,
			Seq:       nextWlSeq(),
		}
		p.emitWorkload(workloadSubmittedMethod, *wl)
	}

	// The terminal workload transition (completed/errored) can be reached from
	// two places: the normal path after the stream copy unwinds below, and the
	// disconnect watcher that fires while the copy is still blocked. terminalOnce
	// guarantees exactly one is emitted; wlMu guards the shared wl fields the
	// watcher (a separate goroutine) and ModifyResponse's failover re-point both
	// touch; terminated suppresses a late started re-point once we've finalized.
	var (
		terminalOnce sync.Once
		wlMu         sync.Mutex
		terminated   bool
	)
	emitTerminal := func(state, errMsg string) {
		if wl == nil {
			return
		}
		terminalOnce.Do(func() {
			now := time.Now().UnixMilli()
			wlMu.Lock()
			terminated = true
			wl.CompletedAt = &now
			wl.State = state
			if errMsg != "" {
				wl.Error = &errMsg
			}
			wl.Seq = nextWlSeq()
			snapshot := *wl
			wlMu.Unlock()
			// Only "completed" gets its own method; every other terminal state,
			// including "cancelled", rides workload:errored. The workload
			// manager does not validate method against state and consumers read
			// the state out of the payload, so a new terminal state needs no new
			// method on the wire.
			method := workloadCompletedMethod
			if state != "completed" {
				method = workloadErroredMethod
			}
			p.emitWorkload(method, snapshot)
		})
	}

	// Watch for the client going away while the request is in flight. The
	// terminal event is otherwise emitted only after the stream copy returns;
	// a client that disconnects mid-stream can leave the copy blocked, so we
	// emit the terminal here the moment r.Context() is cancelled instead of
	// waiting for the unwind. Cancelling r.Context() (client close, or our own
	// shutdown) also propagates to the ReverseProxy's upstream request, so the
	// engine stops generating. terminalOnce keeps this from double-emitting
	// with the normal path. The half-open case (no FIN, r.Context() never
	// fires) is caught instead by statusCapture's write deadline below.
	if wl != nil {
		reqCtx := r.Context()
		finished := make(chan struct{})
		defer close(finished)
		go func() {
			select {
			case <-reqCtx.Done():
				emitTerminal("cancelled", "client disconnected before completion")
			case <-finished:
			}
		}()
	}

	// committedSC is the statusCapture of the candidate we committed to
	// streaming; its wroteErr tells us after the fact whether the client write
	// failed (dead/half-open client) so we can mark the workload failed. It is
	// assigned at the commit point as well as after the loop, because the
	// post-loop assignment does not always run — see finalize below.
	var committedSC *statusCapture

	// finalize reports this request's outcome, and it is deferred because a
	// mid-copy error is never returned to us: ReverseProxy converts one into
	// panic(http.ErrAbortHandler) whenever it detects a real server, and that
	// panic unwinds straight past the end of this function. Reported inline,
	// both the terminal workload event and the proxy/request completion were
	// lost whenever an upstream died mid-stream while the client was healthy,
	// leaving the job "running" for the life of the broker. That is worse than
	// a stuck card: the scheduler counts queued and running by scheduledOn, so
	// the ghost permanently inflated that node's pending count and biased
	// routing away from a node whose only fault was a crashed engine.
	//
	// Client-side failures never had this problem. net/http cancels the
	// request context synchronously before a write error propagates
	// (checkConnErrorWriter), so the watcher above has always emitted by the
	// time the panic arrives. The upstream-died case is the one that had no
	// reporter at all.
	//
	// Registered after the reservation release above, so on unwind this runs
	// first and the node is still counted as loaded while we report.
	defer func() {
		aborted := recover()
		// An aborted copy is operational detail, not a verdict on the job. A
		// stream that already committed a 2xx is a completion whether or not
		// it reached its end, so this never feeds the terminal state below,
		// and proxyErr is left untouched for that reason.
		reportErr := proxyErr
		if aborted != nil && reportErr == "" {
			reportErr = "upstream stream aborted mid-response"
		}
		if committedSC != nil && finalStatus == 0 {
			// The panic skipped the post-loop assignment, but the committed
			// capture still carries the status the upstream sent.
			finalStatus = committedSC.status
		}

		slog.Debug("proxy request complete",
			"id", reqID,
			"node_id", servedNodeID,
			"method", r.Method,
			"path", r.URL.Path,
			"target", servedTarget,
			"status", finalStatus,
			"duration_ms", time.Since(start).Milliseconds(),
			"ttfb_ms", ttfbMs,
			"err", reportErr,
		)

		_ = f.notify("proxy/request", RequestEvent{
			ID:       reqID,
			NodeID:   servedNodeID,
			Model:    model,
			Method:   r.Method,
			Path:     r.URL.Path,
			Target:   servedTarget,
			Status:   finalStatus,
			Duration: time.Since(start).Milliseconds(),
			TTFB:     ttfbMs,
			Error:    reportErr,
		})

		// Terminal workload transition pairs with the workload:started emitted
		// at forward time above. Cancellation, an upstream/transport error, a
		// failed client write (dead/half-open client), or any non-2xx status is
		// a failure; a clean 2xx is a completion. The Workload carries the same
		// id so the broker (and peers) can collapse the start/finish pair.
		// Routed through emitTerminal so the disconnect watcher and this path
		// emit exactly once.
		if wl != nil {
			switch {
			case r.Context().Err() != nil:
				// The request was cancelled before it finished — either the
				// client disconnected or, on shutdown, we cancelled it to stop
				// the in-flight inference. A mid-stream cancel never reaches
				// ErrorHandler (the 200 headers are already sent), so without
				// this branch it would be misreported as completed. (The
				// watcher above usually beats us to it; emitTerminal makes that
				// a no-op.) Cancelled rather than failed: nothing went wrong
				// here, the requester stopped waiting.
				emitTerminal("cancelled", "request cancelled before completion")
			case committedSC != nil && committedSC.wroteErr != nil:
				// The response committed but a write to (or flush toward) the
				// client failed — typically the idle deadline tripping on a
				// dead/half-open client. The same event as the branch above,
				// differing only in how we noticed: a client that vanished
				// without a FIN never cancels the context, so the write
				// deadline is what surfaces it. Classified identically.
				emitTerminal("cancelled", "client connection lost: "+committedSC.wroteErr.Error())
			case proxyErr != "" || finalStatus >= http.StatusBadRequest:
				msg := proxyErr
				if msg == "" {
					msg = fmt.Sprintf("upstream returned HTTP %d", finalStatus)
				}
				emitTerminal("failed", msg)
			default:
				emitTerminal("completed", "")
			}
		}

		// The estimator sample (spec §6.6): one notification for a clean
		// completion, and nothing at all for anything else. Reported before the
		// abort is re-raised below, because a mid-copy abort IS a truncated
		// response and this is the only place that gets to say so. Every input
		// to an exclusion comes from the span that earned it: the dispatch
		// loop's count, the reservation's moves, the model-preparation probe,
		// and the outcome classified by the lines just above.
		p.reportObservation(f, obs, observationOutcome{
			failed: reportErr != "" || finalStatus >= http.StatusBadRequest ||
				r.Context().Err() != nil || (committedSC != nil && committedSC.wroteErr != nil),
			failover: spannedMoreThanOneDispatch,
			moved:    movedAfterCommit,
			cold:     prep.cold || coldRow,
			load:     prep.waited,
			swapped:  prep.swapped(f),
		}, time.Now())

		if aborted != nil {
			// Preserve ReverseProxy's contract with http.Server, which recovers
			// ErrAbortHandler silently and closes the connection. Swallowing it
			// here would leave the client waiting on a response that will never
			// be finished or closed.
			panic(aborted)
		}
	}()

	// repointWorkload records where the job is currently placed: a node id while
	// an attempt is in flight, empty between attempts. The scheduler counts
	// pending work by scheduledOn, so clearing it is what stops a node we have
	// given up on from still looking busy. The state stays "queued" throughout,
	// because "running" means the engine is generating and the broker's store
	// would reject a return to "queued" as a backwards transition.
	repointWorkload := func(nodeID string) {
		if wl == nil {
			return
		}
		wlMu.Lock()
		if terminated || wl.ScheduledOn == nodeID {
			wlMu.Unlock()
			return
		}
		wl.ScheduledOn = nodeID
		wl.Seq = nextWlSeq()
		snapshot := *wl
		wlMu.Unlock()
		p.emitWorkload(workloadSubmittedMethod, snapshot)
	}

	// releaseHeld drops the capacity claim. Called before every backoff: the
	// reservation map is process-wide and shared with the other engine's
	// facade, so holding a claim on a node we have stopped using would push
	// that engine's traffic away from a node that is in fact free. It is the
	// same reasoning as clearing scheduledOn, applied to the proxy's own
	// estimate rather than the scheduler's.
	releaseHeld := func() {
		resMu.Lock()
		defer resMu.Unlock()
		p.releaseReservation(held)
		held = reservation{}
	}
	// takeHeld re-reserves for a fresh round, replacing any claim still held.
	// reserveCandidate both orders the round and takes the claim, so a retry
	// that re-resolves has to go back through it.
	takeHeld := func(cands []candidate) []candidate {
		resMu.Lock()
		defer resMu.Unlock()
		p.releaseReservation(held)
		var out []candidate
		out, held = p.reserveCandidate(f, model, cands)
		return out
	}

	// Retry loop. Each iteration dispatches to one candidate; when a round's
	// candidates are exhausted it backs off and re-resolves, so a node that
	// recovered or a model that finished pulling becomes eligible mid-retry.
	//
	// Bounded by maxDispatchAttempts for dispatch failures and by jobDeadline
	// for the whole pre-commit life. Both bounds are checked before every
	// dispatch — the deadline never truncates an attempt already in flight,
	// because killing one seconds from its first token and then failing the job
	// for being out of time would spend the entire wait and discard the result.
	//
	// Retrying is only possible before the first byte reaches the client; past
	// the commit point we are bound to that node, and a stream truncated from
	// there is the caller's to resume. proxy/request-started fires at the commit
	// so it names the node that actually served. The self-forward guard lives in
	// resolveCandidates.
	// The budget is for inference only. Everything not in the engine's route
	// table is forwarded verbatim, and some of those are state-changing: a
	// POST /api/pull starts a model download. shouldRetry treats any 5xx as
	// retryable regardless of route, so without this split a failed pull would
	// be replayed up to five times — including against the node that just took
	// the work, since re-resolution can pick it again.
	//
	// Non-inference therefore gets one pass over the resolved candidates: no
	// re-resolution, no backoff, no deadline.
	maxDispatches := maxDispatchAttempts
	retryRounds := true
	if !isInf {
		maxDispatches = len(candidates)
		retryRounds = false
	}

	deadline := start.Add(jobDeadline)
	dispatches := 0
	committed := false
	respondedWithError := false
	round := candidates
	next := 0
	// lastTriedNode is the node the loop last dispatched to, so the
	// exhaustion answer can read the queue depth the node it was actually
	// working on stated. Zero when no attempt was ever made.
	var lastTriedNode Node

	// Honest backpressure before attempt 1 (§6.9): a cluster whose owners
	// all state they are full answers 429 with a Retry-After the client can
	// act on, instead of spending the whole dispatch budget failing against
	// them and answering an outage the client cannot distinguish from busy.
	// The verdict is the scheduler's frame or the single owner's own fresh
	// record — never a recount here — and an unknown ceiling waits as stage
	// 1 did.
	if isInf && model != "" {
		if seconds, nodeID, saturated := p.saturatedVerdict(f, model, candidates); saturated {
			slog.Warn("answered 429 (all owners at stated capacity)",
				"id", reqID, "engine", f.profile.Name, "model", model,
				"node_id", nodeID, "retry_after_s", seconds)
			proxyErr = "all owners of the requested model are at their stated capacity"
			finalStatus = http.StatusTooManyRequests
			servedNodeID = nodeID
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("X-Content-Type-Options", "nosniff")
			w.Header().Set("Retry-After", strconv.Itoa(seconds))
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":"all owners of the requested model are at their stated capacity"}`))
			return
		}
	}

	// awaitSlotFor is the bounded-in-flight wait for one attempt's candidate
	// (§6.9.1's load-bearing fifth): it holds the attempt while PAIR's own
	// ledger for the candidate's (node, model) already carries the ceiling's
	// claims, and reports false when the wait ended without a slot — the
	// dispatch deadline or a client that has gone — so the caller can end the
	// request the way the loop's own bounds would end it. Waiting never
	// rejects; there is no status to invent here.
	//
	// The count is the ledger before this request takes its own reservation:
	// the request's claim on the candidate is dropped for the wait and retaken
	// through the canonical path after it, because counting a request's own
	// reservation would deadlock a ceiling-1 owner against itself. An unknown
	// ceiling — no fresh record stating SlotsTotal — is no bound, and the
	// attempt proceeds untouched (the stage-1 path).
	awaitSlotFor := func(cand candidate) bool {
		if !isInf || model == "" {
			return true
		}
		ceiling, known := freshSlotCeiling(cand.node, time.Now())
		if !known {
			return true
		}
		key := schedulerwire.ModelKey{Engine: f.profile.Name, Model: model}
		if frame, ok := p.modelFrame(f, model); ok {
			// The ledger's identity is the applied frame's key, the same rule
			// the reservation path follows.
			key = frame.Key()
		}
		resMu.Lock()
		ownClaim := held.held && held.nodeID == cand.id
		if ownClaim {
			p.releaseReservation(held)
			held = reservation{}
		}
		resMu.Unlock()
		// The wait is bounded by the request's own dispatch deadline, and the
		// request context aborts it when the client has gone.
		waitCtx, cancelWait := context.WithDeadline(r.Context(), deadline)
		err := p.awaitLocalSlot(waitCtx, cand.id, key, ceiling)
		cancelWait()
		if err != nil {
			return false
		}
		if ownClaim {
			// Retake through the canonical path: the claim lands back on the
			// candidate, under exactly the rules that took it before the wait.
			resMu.Lock()
			_, held = p.reserveCandidate(f, model, []candidate{cand})
			resMu.Unlock()
		}
		return true
	}

	for !committed {
		if dispatches >= maxDispatches {
			break
		}
		if retryRounds && !time.Now().Before(deadline) {
			break
		}
		// Abandon-now: the requester has gone, so there is nobody left to
		// receive an answer and the remaining attempts are better spent on work
		// someone is waiting for. The watcher has already emitted the terminal
		// as cancelled; the guard on the exhaustion response below keeps this
		// from also inventing a reason for a client that stopped listening.
		if r.Context().Err() != nil {
			break
		}
		if next >= len(round) {
			if !retryRounds {
				// Single pass: the candidate list is the whole budget.
				break
			}
			// Round exhausted, or no owner was available. Either way the job is
			// on no node right now, so drop both the placement and the capacity
			// claim before waiting.
			repointWorkload("")
			releaseHeld()
			if !waitBeforeRetry(r.Context(), backoffFor(dispatches, time.Until(deadline))) {
				break
			}
			round = f.resolveCandidates(routingModel)
			if isInf && model != "" {
				round = takeHeld(round)
			}
			next = 0
			if len(round) == 0 {
				// Every owner went away mid-flight. Not a rejection: keep
				// waiting for one to come back. This consumes no attempt, which
				// is why jobDeadline is the only bound on it.
				continue
			}
		}
		cand := round[next]
		next++
		// Bounded in-flight (§6.9.1): hold the attempt at the candidate's
		// stated ceiling before it claims the node. A wait that ended without
		// a slot leaves the request to the loop's normal bounds — the
		// exhaustion answer below — rather than inventing a rejection.
		if !awaitSlotFor(cand) {
			break
		}
		dispatches++
		// The finalize defer below reports this request's estimator sample, and it
		// runs before `dispatches` is in scope, so the count it needs is carried
		// here: more than one dispatch means the attempt span covered a failover
		// or a retry round.
		spannedMoreThanOneDispatch = dispatches > 1
		// The node under inspection for this request's exhaustion answer:
		// set at dispatch, so even a dial failure counts as having been
		// read.
		lastTriedNode = cand.node
		// lastPermitted means no further dispatch can happen, so this attempt's
		// failure is the client's answer. It is not "last candidate in the
		// round" any more: another round may follow.
		lastPermitted := dispatches >= maxDispatches ||
			(retryRounds && !time.Now().Before(deadline))
		last := lastPermitted
		repointWorkload(cand.id)
		// The claim follows the node we are about to try, not the one
		// reserveCandidate happened to pick for the round — an attempt can hold
		// a node for the whole first-content budget, and for that time it is
		// the node under load. A same-node move is a no-op.
		moveHeld(cand.id)

		// The first-content budget for this attempt (amendment 1(ii)): the
		// full first-byte timeout everywhere, but on a node that states free
		// slots for a loaded model the silence bound replaces it — silence
		// there is evidence of trouble rather than of a queue wait. Read once
		// per attempt and handed to the attempt's single first-content wait,
		// so the bound and the full timeout can never race: one attempt, one
		// budget, one wait.
		attemptBound := firstBodyTimeout
		if isInf && model != "" {
			if row, found := capacityModelRow(f.profile, cand.node, model); found {
				if bound, ok := p.silenceBound(f.profile.Name, cand.id, model, row, cand.node.Capacity); ok {
					attemptBound = bound
				}
			}
		}

		// Each attempt runs on its own context, a child of the request's, so we
		// can abandon this dispatch without touching the request itself. The
		// distinction is load-bearing: the disconnect watcher and the terminal
		// classification both read r.Context(), the parent, so cancelling a
		// child cannot be mistaken for the client going away.
		attemptStart := time.Now()
		attemptCtx, cancelAttempt := context.WithCancel(r.Context())
		// claim decides, once, whether this attempt commits or is abandoned;
		// see attemptClaim for why a pair of channels could not.
		claim := &attemptClaim{}

		// Watch the target while the attempt is pre-commit. A node that has
		// dropped out of discovery is not coming back to answer a request
		// already sent to it, and without this the attempt sat out the whole
		// first-content budget before failing over — while the broker had
		// already stamped the record failed from its own node-loss sweep, so
		// the UI said failed while the client still waited.
		//
		// Polling rather than subscribing keeps this out of Discovery's
		// contract, and the interval only bounds detection latency. Watching
		// stops at the commit point, because cancelling after that would kill a
		// stream that is working.
		//
		// Read the interval once, on this goroutine: the watcher must not
		// depend on a value that could change under it mid-attempt.
		watchEvery := targetWatchInterval
		go func() {
			t := time.NewTicker(watchEvery)
			defer t.Stop()
			for {
				select {
				case <-attemptCtx.Done():
					return
				case <-t.C:
					// The commit path may have claimed the outcome since the
					// last tick, in which case this attempt is no longer ours
					// to cancel.
					if claim.settled() {
						return
					}
					if f.discovery.Has(cand.id) {
						continue
					}
					if claim.abandon() {
						cancelAttempt()
					}
					return
				}
			}
		}()

		// ReverseProxy derives the outbound request from the one it is given,
		// so the attempt context has to travel on a copy. The replayed body
		// goes on the copy for the same reason.
		attemptReq := r.WithContext(attemptCtx)
		if bodyBytes != nil {
			attemptReq.Body = io.NopCloser(bytes.NewReader(bodyBytes))
			if usageInjected {
				// The replayed body is the re-encoded one, so the outbound
				// request must advertise its length or the transport frames
				// the body against the client's original Content-Length.
				// Uninjected replays keep the request's own length: the
				// bytes are identical, including chunked framing.
				attemptReq.ContentLength = int64(len(bodyBytes))
			}
		}
		// The usage observer is per-attempt and carries a process-unique
		// attempt id (ruling R2A-1): concurrent requests share an
		// (engine, node, model) triple, so the observation seam must not fan
		// in by the triple alone. That id also keys the estimator record this
		// attempt's commit opens, so the token counts the parser reads and the
		// window they were counted over cannot come apart. An attempt that never
		// commits opens no record, and its id is never seen again.
		var usageParser *usageTailParser
		var usageAttemptID uint64
		if dialect != usageDialectNone {
			usageAttemptID = p.nextUsageAttemptID.Add(1)
			usageParser = p.usageObserver(dialect, f.profile.Name, cand.id, model, usageAttemptID)
		}
		// One probe per attempt: it records what this attempt's model-preparation
		// span did, which the finalize path reads to decide the cold-load
		// exclusion. Only the attempt that commits is ever reported on.
		prep = modelPreparationProbe{}
		retry := false
		sc := &statusCapture{ResponseWriter: w, status: http.StatusOK, idle: idleClientWriteTimeout}

		proxy := &httputil.ReverseProxy{
			Director: func(req *http.Request) {
				req.URL.Scheme = cand.url.Scheme
				req.URL.Host = cand.url.Host
				req.Host = cand.url.Host
			},
			// A remote cluster peer is dialed over mTLS (per-peer pinned config);
			// self/manual candidates use the plain transport. See candidateTransport.
			Transport: f.requestTransportForCandidate(cand, r, model, &prep),
			// ModifyResponse fires when the upstream's status line + headers
			// have arrived but before the body streams. That's both the retry
			// decision point and, on commit, the time-to-first-byte boundary.
			ModifyResponse: func(resp *http.Response) error {
				if !last && shouldRetry(resp.StatusCode) {
					// Abort before streaming: ReverseProxy closes resp.Body and
					// calls ErrorHandler with our sentinel, then we try next.
					retry = true
					return retrySignal{}
				}
				// Hold the commit until the engine actually produces content.
				// Only for inference: a control endpoint's headers mean what
				// they say, and the model-list fan-out has its own client.
				// Waiting here costs a non-streaming response nothing, since
				// its headers and body arrive together, so the request's own
				// stream flag never has to be consulted — which also avoids
				// guessing per-dialect defaults (Ollama streams by default,
				// the OpenAI routes do not).
				var peeked io.ReadCloser
				if isInf {
					body, err := awaitFirstBody(resp.Body, attemptBound)
					if err != nil {
						// This response must not commit, whether or not another
						// attempt is permitted. awaitFirstBody's reader is still
						// blocked on resp.Body, so committing would put two
						// readers on one stream — the peek could swallow a byte
						// the client never sees — and against a silent upstream
						// the copy would then block with nothing left to
						// interrupt it, hanging the request past every bound we
						// set.
						//
						// Returning an error is what releases that reader:
						// ReverseProxy closes resp.Body and calls ErrorHandler.
						proxyErr = err.Error()
						if !last {
							retry = true
							slog.Warn("proxy upstream produced no content, failing over",
								"id", reqID, "node_id", cand.id, "target", cand.url.Host,
								"path", r.URL.Path, "err", err)
							return retrySignal{}
						}
						slog.Warn("proxy upstream produced no content, retries exhausted",
							"id", reqID, "node_id", cand.id, "target", cand.url.Host,
							"method", r.Method, "path", r.URL.Path,
							"duration_ms", time.Since(start).Milliseconds(), "err", err)
						return err
					}
					peeked = body
				}
				// Claim the attempt before any commit side effect. Losing the
				// claim means the watcher has already cancelled this attempt,
				// so committing would stream through a context that is about to
				// die and truncate the response we just started.
				if !claim.commit() {
					proxyErr = errTargetGone.Error()
					if !last {
						retry = true
						slog.Warn("proxy target left discovery as the response committed, failing over",
							"id", reqID, "node_id", cand.id, "target", cand.url.Host,
							"path", r.URL.Path)
						return retrySignal{}
					}
					return errTargetGone
				}
				// The peeked byte goes back only once the commit is ours, so a
				// lost claim leaves the body untouched for ReverseProxy to close.
				if peeked != nil {
					resp.Body = peeked
				}
				// The usage tail filter (ruling R2A-2) attaches to resp.Body
				// here, inside ModifyResponse — never in statusCapture.Write,
				// which wraps the client writer, not the upstream body.
				// Wrapper order: on a load-on-request engine resp.Body is
				// already bodyWithPeek over modelResponseBody over the
				// engine's body; the filter wraps all of them, so EOF and
				// Close still reach modelResponseBody and release the model
				// gate. strip is set only for a stream PAIR injected;
				// uninjected observation parses without holding a byte back.
				if usageParser != nil {
					resp.Body = &usageTail{rc: resp.Body, parser: usageParser, strip: usageInjected}
				}
				// Committing to this candidate — body stream is about to begin.
				commitAt := time.Now()
				ttfbMs = commitAt.Sub(start).Milliseconds()
				// The estimator record opens at that same instant (spec §6.6), bound
				// to this attempt's id, so the counts its stream reports and the
				// window they were counted over cannot come apart (ruling R2A-1).
				// Only inference with a named model is measured: that is the only
				// request with a concurrency cell in the dispatch ledger and a key
				// the scheduler can fold a sample under.
				if usageParser != nil && isInf && model != "" {
					// A previous attempt of this request opened a record that its
					// stream will never report on. Retire it before opening this one:
					// the request is excluded from reporting anyway (more than one
					// dispatch), and a record nobody closes only waits for the sweep.
					if obs != nil {
						p.abandonObservation(obs.attemptID)
					}
					obs = p.startObservation(usageAttemptID, f.profile.Name, cand.id, model, start, commitAt)
					// The node's own row states whether the model was resident when
					// this request resolved. A cold row is a load this request paid,
					// whether or not the local preparation span saw it — a remote
					// node's load is visible only through its row.
					if row, found := capacityModelRow(f.profile, cand.node, model); found && !row.Loaded {
						coldRow = true
					}
				}
				// The first-content sample that feeds the silence bound and the
				// Retry-After computations: this commit is the only place a real
				// TTFB exists. Inference and model-named only — the same gate the
				// dispatch ledger and the bound itself follow — and keyed by the
				// ledger's own triple: engine, the node that served, the
				// request's model spelling.
				if isInf && model != "" {
					p.notePairTtfb(f.profile.Name, cand.id, model, float64(ttfbMs))
				}
				servedNodeID = cand.id
				servedTarget = cand.url.Host
				proxyErr = "" // clear any error recorded from a failed-over candidate
				// Arm the liveness report only now. statusCapture also carries
				// the proxy's OWN error bodies — ReverseProxy's ErrorHandler
				// writes a failed dial's message through it — and those bytes
				// prove nothing about the node. Reaching here means the upstream
				// returned a status line, so everything written from this point
				// came from the node. Same goroutine as the body copy, so no
				// synchronization is needed.
				sc.upstreamAlive = func() { p.reportActivity(cand.id) }
				// Preserve the upstream response, including absent CORS permissions.
				if !started {
					started = true
					_ = f.notify("proxy/request-started", RequestStartedEvent{
						ID:     reqID,
						NodeID: cand.id,
						Method: r.Method,
						Path:   r.URL.Path,
						Target: cand.url.Host,
					})
					// The claim already follows each dispatch, so this is a
					// no-op unless something reordered underneath us; it stays
					// as the belt-and-braces guarantee that the node that
					// actually served is the one counted as loaded.
					moveHeld(cand.id)
					// Record the commit here, not just after the loop: a copy
					// error aborts this handler by panic, and finalize needs to
					// know the response had committed (and on which capture) to
					// classify it.
					committedSC = sc
					// queued -> running: the engine is producing content, so
					// this is the first moment "running" is true. It also fixes
					// the placement on the node that actually served, which may
					// differ from the last node the queued updates named.
					// Guarded by wlMu against the disconnect watcher, and
					// skipped once terminated so a late transition cannot
					// resurrect a workload we have already finalized.
					if wl != nil {
						wlMu.Lock()
						if !terminated {
							startedMs := time.Now().UnixMilli()
							wl.State = "running"
							wl.StartedAt = &startedMs
							wl.ScheduledOn = cand.id
							wl.Seq = nextWlSeq()
							snapshot := *wl
							wlMu.Unlock()
							p.emitWorkload(workloadStartedMethod, snapshot)
						} else {
							wlMu.Unlock()
						}
					}
				}
				return nil
			},
			ErrorHandler: func(ew http.ResponseWriter, _ *http.Request, err error) {
				if _, ok := err.(retrySignal); ok {
					return // retryable status — the loop advances to the next candidate
				}
				// Transport/dial error (not a status-based retry): forget this
				// node's confirmed address so the next request re-confirms and
				// can fail over to another of its published addresses
				// (multi-homed peer). The in-request failover below moves on to
				// the next node.
				f.targets.Forget(cand.id)
				if !last {
					// Transport/dial error with candidates left: fail over.
					retry = true
					proxyErr = err.Error()
					slog.Warn("proxy upstream error, failing over",
						"id", reqID, "node_id", cand.id, "target", cand.url.Host,
						"path", r.URL.Path, "err", err)
					return
				}
				// No further dispatch is permitted: terminal, surface it.
				respondedWithError = true
				servedNodeID = cand.id
				servedTarget = cand.url.Host
				proxyErr = err.Error()
				slog.Warn("proxy upstream error, retries exhausted",
					"id", reqID, "node_id", cand.id, "target", cand.url.Host,
					"method", r.Method, "path", r.URL.Path,
					"duration_ms", time.Since(start).Milliseconds(), "err", err)
				body, mErr := json.Marshal(map[string]string{
					"error": "upstream error: " + err.Error(),
				})
				if mErr != nil {
					body = []byte(`{"error":"upstream error"}`)
				}
				// A node that answered but never produced content timed out
				// rather than failed to be reached, and 504 says so.
				status := http.StatusBadGateway
				if stderrors.Is(err, errFirstBodyTimeout) {
					status = http.StatusGatewayTimeout
				}
				ew.Header().Set("Content-Type", "application/json")
				ew.Header().Set("X-Content-Type-Options", "nosniff")
				ew.WriteHeader(status)
				ew.Write(body)
			},
		}

		proxy.ServeHTTP(sc, attemptReq)
		cancelAttempt()
		// Record how this candidate behaved for the next request's ordering.
		// Measured, not classified from the error: a dial failure is bounded by
		// the much shorter dial timeout and a status-based retry commits a
		// response, so only an attempt that produced no content at all can reach
		// the attempt's first-content budget. Headers with no body are ended by
		// the budget itself. No headers has no cap, so it reaches the budget only
		// when something else ends it after that long: the connection failing or
		// the target leaving discovery.
		//
		// The budget is the attempt's own: the full first-byte timeout, or — on
		// a node that stated free slots for a loaded model — the shorter silence
		// bound. A node stating free slots is not "known saturated", so the stamp
		// stands for it (addendum 4.2); §6.11(1) exempts only the known-saturated,
		// which the skip below enforces: saturation is a capacity fact, not
		// breakage, and a request that timed out behind a node's stated ceiling
		// leaves no stamp behind. The skip judges the node's LIVE record, read
		// from discovery at stamp time — not the candidate's resolve-time
		// snapshot, which this attempt's own budget has usually aged past belief.
		// A hung engine stops re-publishing, so its record ages and it takes the
		// stamp; only an engine that KEEPS honestly declaring itself full earns
		// the skip. A node gone from discovery reads as unknown and takes the
		// stamp as stage 1 did. The silence-bound path qualifies only free-slot
		// rows, so it can never reach the skip; this is the full-budget path's
		// exemption.
		//
		// A no-content attempt that did not reach the budget leaves the stamp
		// untouched on purpose. It cost too little to be evidence of a stall, so
		// stamping would overstate it; and a fast failure is no evidence the node
		// is serving either, so clearing an existing stamp would understate it.
		// Only a byte clears, and only a full budget stamps.
		//
		// A requester that gave up leaves it untouched too. The attempt measured
		// the client's patience, not the node, which may still be generating.
		if noContent := retry || respondedWithError; noContent {
			if time.Since(attemptStart) >= attemptBound && r.Context().Err() == nil {
				if live, ok := f.discovery.Get(cand.id); ok && p.knownSaturated(live) {
					slog.Debug("saturation is a capacity fact, not a broken node",
						"engine", f.profile.Name, "model", model, "node_id", cand.id)
				} else {
					p.noteNoFirstByte(cand.id, time.Now())
				}
			}
		} else {
			p.noteFirstByte(cand.id)
		}
		if claim.abandoned() {
			// Name the real reason rather than the bare "context canceled" the
			// transport reports, which reads identically to a client hangup.
			proxyErr = errTargetGone.Error()
		}
		if !retry {
			finalStatus = sc.status
			committedSC = sc
			committed = true
		}
	}

	// Nothing committed and no attempt wrote the client's answer, so the loop
	// ended between attempts: either the budget ran out or, more usually, every
	// owner went away and none came back before the deadline. The dispatch
	// paths answer for themselves — a final transport failure writes its own
	// 502 and a non-retryable status is passed through — so this is the only
	// outcome left without a response.
	//
	// An abandoned request is excluded: writing to a client that has gone
	// achieves nothing, and attributing its end to a missing node would be a
	// fabricated reason for something that was the requester's own choice.
	if !committed && !respondedWithError && r.Context().Err() == nil {
		// Name what the loop was actually doing when it ran out, which is what
		// the caller needs to know. The three cases are distinguishable: the
		// budget is gone; or the deadline passed while an owner was still there
		// to try, because slow attempts can reach 10 minutes before they reach
		// five dispatches; or the deadline passed with the candidate set empty,
		// which is the wait for an owner to come back.
		reason := "no node advertising the requested model became available before the retry deadline"
		switch {
		case dispatches >= maxDispatches:
			reason = "every dispatch attempt failed"
		case len(round) > 0:
			reason = "the retry deadline passed while dispatch attempts were still failing"
		}
		proxyErr = reason
		finalStatus = http.StatusServiceUnavailable
		slog.Warn("proxy request exhausted its retry budget",
			"id", reqID, "method", r.Method, "path", r.URL.Path,
			"dispatches", dispatches, "duration_ms", time.Since(start).Milliseconds(),
			"reason", reason)
		body, mErr := json.Marshal(map[string]string{"error": reason})
		if mErr != nil {
			body = []byte(`{"error":"retry budget exhausted"}`)
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		// The computed hint (ruling R44; spec §6.11(2) retires the
		// hardcoded "1" here): the queue depth the last node this request
		// inspected stated — an unstated or aged depth counts as unknown,
		// i.e. 1 — times the service time: the (engine, node, model) TTFB
		// EMA when samples exist, the engine's default otherwise. The
		// floor of one second keeps the header actionable, and the caller
		// still knows its own patience better than we do.
		w.Header().Set("Retry-After", strconv.Itoa(
			p.saturationRetryAfter(f.profile.Name, lastTriedNode.ID, model,
				freshQueueDepth(lastTriedNode, time.Now()))))
		w.WriteHeader(http.StatusServiceUnavailable)
		w.Write(body)
	}

	// Reporting happens in the deferred finalize above, so it survives the
	// ErrAbortHandler panic that a mid-copy error raises.
}

// resolveCandidates returns the ordered list of nodes to try for the current
// request. A model-bearing request first filters a request-local node copy to
// advertised owners. A manual entry and the discovered record of the same
// machine then collapse to one candidate — the manual entry's, because the
// operator authored its address — so routing sees one provider per machine.
// A user-selected eligible node then leads, followed by scheduler priority and
// stable ID fallback. The failover loop walks the resulting owner list until a
// node returns a usable response.
//
// A node that resolves to this proxy's own listen address is dropped
// (self-forward guard): with the proxy on Ollama's default :11434, a
// local-Ollama advertisement can otherwise point right back at us and loop.
//
// Returns an empty slice when no forwarding target is available; the caller
// treats that as the rejection path.
func (f *facade) resolveCandidates(model string) []candidate {
	p := f.host
	id := f.SelectedID()

	priority := p.PriorityList()

	selfPort, aliasBoundAddresses := f.selfAddresses()

	// Re-derive membership and pins before resolving so a cluster joined or left,
	// and a peer paired or removed, since the last request is reflected without a
	// restart: a removed peer stops being a routable candidate immediately, and a
	// freshly-paired one becomes one.
	p.mesh.Refresh()

	nodes := f.discovery.Nodes()
	known := len(nodes)
	if model != "" {
		owners := make([]Node, 0, len(nodes))
		for _, node := range nodes {
			if nodeAdvertisesModel(f.profile, node, model) {
				owners = append(owners, node)
			}
		}
		nodes = owners
	}
	// Sort by ID so candidate order is stable across calls — Discovery.Nodes()
	// iterates a map, whose order is randomized per call, which otherwise bounced
	// back-to-back requests between nodes. The ID sort is also the
	// fallback order for nodes the scheduler's priority list doesn't mention.
	slices.SortFunc(nodes, func(a, b Node) int {
		return cmp.Compare(a.ID, b.ID)
	})
	// Collapse manual/discovered twins before the fan-out: the same machine can
	// reach this proxy twice — once as the user's manual entry, once as its
	// discovered record — and routing must see one provider, not two. One
	// candidate per provider identity survives, in stage-1 order.
	nodes, twinAliases := collapseProviderTwins(nodes, f.discovery.IsManual)
	byID := make(map[string]Node, len(nodes)+len(twinAliases))
	for _, n := range nodes {
		byID[n.ID] = n
	}
	// A dropped twin's ID keeps resolving to the surviving candidate. The
	// scheduler's priority list, a user's node selection, and the node/* events
	// already emitted are keyed by IDs this proxy announced — including the
	// dropped twin's — so without the alias a priority entry for it would
	// silently stop leading and a selection of it would stop working.
	for aliasID, survivor := range twinAliases {
		byID[aliasID] = survivor
	}

	out := make([]candidate, 0, len(nodes))
	// Dedup by resolved backend host: providers the identity collapse above
	// kept apart (distinct IDs, distinct host UUIDs) can still resolve to the
	// same backend host:port — two manual entries aimed at one machine, say —
	// and routing to the same Ollama twice is wasteful.
	seenHost := make(map[string]bool, len(nodes))
	// placed tracks node IDs already considered so the priority-ordered and
	// fallback passes don't reconsider one (scheduler ordering).
	placed := make(map[string]bool, len(nodes))
	add := func(n Node) {
		placed[n.ID] = true
		// targetURL picks a reachable address for a multi-homed node (cached,
		// TCP-probed), falling back to the first candidate; nil only when the
		// node advertises no usable address.
		var u *url.URL
		if n.Local {
			u, _ = f.localBackendTarget()
		} else {
			u = f.targetURL(n)
		}
		if u == nil {
			return
		}
		peerUUID := ""
		switch {
		case n.Local:
			// Engine-manager's immediate inventory is this node's own capability.
		case isSelfTarget(u, selfPort) || isAnyAliasSelfTarget(u, aliasBoundAddresses):
			// Our own advertised endpoint (ol now points at this proxy). Serve
			// it from the explicit local backend — the loopback engine — rather
			// than dialing our own mTLS ingress, which would recurse. Ranking
			// still used this node's real (discovered) model list above.
			lb, ok := f.localBackendTarget()
			if !ok {
				slog.Debug("resolveCandidates: no local backend for self", "node_id", n.ID)
				return
			}
			u = lb
		case p.mesh.HasPin(n.ClusterUUID):
			// Reach this peer's proxy over mTLS using its current pin. Relay-fed
			// remote records have already passed pinned-and-trusted admission;
			// the refreshed mesh and the pinned client also authorize this dial
			// against live membership and trust.
			u.Scheme = "https"
			peerUUID = n.ClusterUUID
		case f.discovery.IsManual(n.ID):
			// An explicit user-added manual node: dialed plain to the address
			// the user supplied (a deliberate, separately-labeled bypass).
		default:
			// A relay peer we don't hold a pin for (untrusted, or this node is
			// unclustered). Its engine is loopback-only and its proxy refuses
			// plaintext from the LAN, so it is not a routable target.
			slog.Debug("resolveCandidates: dropping unpinned relay peer",
				"node_id", n.ID, "cluster_uuid", n.ClusterUUID)
			return
		}
		// Defensive: the local backend must never resolve back to this proxy.
		if isSelfTarget(u, selfPort) || isAnyAliasSelfTarget(u, aliasBoundAddresses) {
			slog.Debug("resolveCandidates: skipping self-target node",
				"node_id", n.ID, "target", u.Host)
			return
		}
		if seenHost[u.Host] {
			return
		}
		seenHost[u.Host] = true
		var availableModels []string
		if f.profile.LoadOnRequest {
			availableModels = append([]string{}, n.Models...)
		}
		out = append(out, candidate{
			localInventoryKnown: n.Local && f.profile.LoadOnRequest,
			availableModels:     availableModels,
			id:                  n.ID,
			node:                n,
			url:                 u,
			peerUUID:            peerUUID,
		})
	}

	// Capability has already been enforced. An eligible explicit selection wins,
	// then the scheduler's least-loaded order, then unlisted owners by stable ID.
	if id != "" {
		if n, ok := byID[id]; ok && !placed[id] {
			add(n)
		}
	}
	for _, pid := range priority {
		if n, ok := byID[pid]; ok && !placed[pid] {
			add(n)
		}
	}
	for _, n := range nodes {
		if !placed[n.ID] {
			add(n)
		}
	}

	// Last, so it holds over all three passes above: a candidate that just cost a
	// full first-byte deadline is ordered behind the rest.
	out = demoteCooling(out, p.coolingSet(time.Now()))

	slog.Debug("resolveCandidates resolved",
		"selected", id, "model", model, "priority", len(priority), "candidates", len(out),
		"candidate_ids", candidateIDList(out), "eligible", len(nodes), "known", known)
	// The coalesced routing snapshot rides the same path because this is
	// where decisions are made: whatever the snapshot needs to make proxy
	// placement readable has to have just been read or shaped here.
	p.logRoutingSnapshotIfDue()
	return out
}

// collapseProviderTwins reduces a stage-1-ordered node set to one node per
// provider identity (providerIdentity), keeping the survivors in their input
// order. A manual entry and the discovered record of the same machine are one
// provider to routing and to the owner counting that reads capacity; letting
// both through would count one machine twice.
//
// The survivor is the manual entry when the set holds one: the operator
// authored its address, and it is the address the user meant when they added
// the node. Otherwise the higher ID wins — a deterministic tie-break for two
// records of like provenance, which cannot be told apart any other way.
//
// aliases maps every dropped node's ID to its surviving set-mate, so IDs the
// outside world already knows keep resolving to the surviving candidate.
func collapseProviderTwins(nodes []Node, isManual func(string) bool) ([]Node, map[string]Node) {
	survivor := make(map[string]Node, len(nodes))
	for _, n := range nodes {
		id := providerIdentity(n)
		prev, ok := survivor[id]
		if ok && !twinBeats(n, prev, isManual) {
			continue
		}
		survivor[id] = n
	}
	survivors := make([]Node, 0, len(nodes))
	aliases := make(map[string]Node)
	for _, n := range nodes {
		if kept := survivor[providerIdentity(n)]; kept.ID == n.ID {
			survivors = append(survivors, n)
		} else {
			aliases[n.ID] = kept
		}
	}
	return survivors, aliases
}

// twinBeats reports whether a takes its identity's group from b: a manual
// entry always beats a discovered record, and two records of like provenance
// are ordered by ID, highest first, so the choice never depends on map
// iteration order.
func twinBeats(a, b Node, isManual func(string) bool) bool {
	aManual, bManual := isManual(a.ID), isManual(b.ID)
	if aManual != bManual {
		return aManual
	}
	return a.ID > b.ID
}

// candidateIDList names the candidates in dispatch order. The resolved debug
// line printed counts only, and counts cannot be tabulated against the
// reservation ledger and the snapshot line; node IDs are operational
// metadata and carry no request content.
func candidateIDList(candidates []candidate) []string {
	out := make([]string, 0, len(candidates))
	for _, cand := range candidates {
		out = append(out, cand.id)
	}
	return out
}

// appliedModelFrame is one applied (engine, model) constrained order with the
// time it landed, so a diagnostics reader can tell a stale dump from a fresh
// one — the per-key counterpart of appliedPriorityGeneration/At.
type appliedModelFrame struct {
	frame     schedulerwire.ModelPriority
	appliedAt time.Time
}

// nodeModelReservation is one (node, key) cell of the per-key reservation
// ledger: a count of the dispatches claimed against nodeID for the constrained
// order identified by key since that key's frame was applied.
type nodeModelReservation struct {
	nodeID string
	key    schedulerwire.ModelKey
}

// capacityFreshness is how long a capacity record's stated counters are
// believed for a ceiling check: the same window the scheduler believes them
// under (its capacityFreshness, ruling R44), because both are refreshed by the
// scanner's 2 s loop. A record older than this reads as unknown, never as a
// bound — a dead producer must cost an opinion, not freeze one.
const capacityFreshness = 10 * time.Second

// nodeKnownFull reports whether the node's capacity record states a ceiling
// and usage at it, on a record fresh enough to be believed: the ceiling check
// that keeps a dispatch from walking into a node that has stated it is full.
//
// Everything else is unknown, and unknown never skips (Review Focus 2): no
// record, an unstated counter, a record with no receipt stamp, and a record
// aged past capacityFreshness all read as "no opinion". The stamp compared is
// the record's own ObservedAtUnix — the measuring scanner's local receipt
// time, which it stamps on every successful fetch so a peer's clock cannot
// make its capacity look fresher than it is. A frozen stamp (a peer gone
// silent) therefore ages into unknown on its own. The proxy holds no receipt
// channel of its own, and the record's stamp is the receipt aging the node
// already carries.
func nodeKnownFull(n Node, now time.Time) bool {
	c := n.Capacity
	if c == nil || c.SlotsTotal == nil || c.SlotsInUse == nil || c.ObservedAtUnix <= 0 {
		return false
	}
	if now.Sub(time.Unix(c.ObservedAtUnix, 0)) > capacityFreshness {
		return false
	}
	return *c.SlotsInUse >= *c.SlotsTotal
}

// knownSaturated reports whether the node handed to it states saturation on a
// record fresh enough to be believed: the ceiling check's own predicate
// (nodeKnownFull), under the name the saturation rulings carry. There is one
// such predicate in the package. The caller supplies the node whose record is
// the decision's subject — the demotion stamp site reads it LIVE from
// discovery, because a candidate's resolve-time snapshot ages past belief
// while the attempt runs; a record aged past capacityFreshness at this read
// is unknown, never a frozen opinion, so a node that stated full and then
// went quiet still takes the demotion stamp.
func (p *Proxy) knownSaturated(n Node) bool {
	return nodeKnownFull(n, time.Now())
}

// defaultServiceTimeByEngine is the per-engine default service time the
// Retry-After hints are computed from until observed TTFB estimates exist
// (ruling R44). This is the copy at the proxy's decision site — the 429 and
// exhaustion answers below; the scheduler keeps its own copy in
// nvpair-job-scheduler/models.go for the saturated frame's hint. The two
// tables are deliberately separate: a policy table lives with its decision
// site, and each is free to learn at its own pace.
var defaultServiceTimeByEngine = map[string]time.Duration{
	engines.NameLlamaCPP: 10 * time.Second,
	engines.NameOllama:   20 * time.Second,
	engines.NameLMStudio: 15 * time.Second,
	engines.NameVLLM:     15 * time.Second,
	"strata":             30 * time.Second,
}

// defaultServiceTime is the service time for an engine the table does not name.
const defaultServiceTime = 30 * time.Second

// ttfbEMA returns the observed time-to-first-byte EMA for one
// (engine, node, model) triple, or 0 when no sample exists. Zero means "no
// opinion", never "fast": the Retry-After computation falls back to
// defaultServiceTimeByEngine, and the silence bound falls back to its floor.
// Samples are recorded at each successful first content (notePairTtfb in
// silencebound.go).
func (p *Proxy) ttfbEMA(engine, nodeID, model string) time.Duration {
	p.priorityMu.RLock()
	defer p.priorityMu.RUnlock()
	ema, ok := p.ttfbEmas[dispatchPair{engine: engine, nodeID: nodeID, model: model}]
	if !ok || ema.samples <= 0 {
		return 0
	}
	return time.Duration(ema.meanMs * float64(time.Millisecond))
}

// saturationRetryAfter computes a Retry-After hint in whole seconds:
// max(1, ceil((queueDepth ?? 1) × service time)), where the service time is
// the (engine, node, model) TTFB EMA when samples exist and the engine's
// default service time otherwise (ruling R44). An unstated queue depth counts
// as 1, and the result is never below 1: a backpressure answer the client
// cannot act on is worse than none.
func (p *Proxy) saturationRetryAfter(engine, nodeID, model string, queueDepth *int) int {
	service := p.ttfbEMA(engine, nodeID, model)
	if service <= 0 {
		service = defaultServiceTimeByEngine[engine]
	}
	if service <= 0 {
		service = defaultServiceTime
	}
	depth := 1
	if queueDepth != nil {
		depth = *queueDepth
	}
	return max(1, int(math.Ceil(float64(depth)*service.Seconds())))
}

// freshQueueDepth returns the node's stated queue depth when its capacity
// record is fresh enough to believe, and nil otherwise — the same
// fresh-record discipline the ceiling check follows: a record aged past
// capacityFreshness reads as unknown, never as a stale number (Review
// Focus 2).
func freshQueueDepth(n Node, now time.Time) *int {
	c := n.Capacity
	if c == nil || c.QueueLength == nil || c.ObservedAtUnix <= 0 {
		return nil
	}
	if now.Sub(time.Unix(c.ObservedAtUnix, 0)) > capacityFreshness {
		return nil
	}
	return c.QueueLength
}

// saturatedVerdict decides the pre-dispatch 429 (§6.9) for one inference
// request, reporting the Retry-After hint in seconds, the node ID the answer
// is attributable to (empty when the verdict is not about one node), and
// whether a verdict fired at all.
//
// The frame verdict comes first and is trusted, never recomputed: the
// scheduler is the only holder of the owner set and the ceilings, and its
// Saturated marker means every fresh owner stated a ceiling and has none
// free. The single-owner self-check then believes exactly one candidate's
// own fresh record — a single-owner model is a 429, not a 10-minute hang.
// Anything else — no frame, an unsaturated frame, more than one candidate,
// an unknown or aged ceiling — is no verdict: the request waits and
// dispatches as stage 1 did (Review Focuses 1, 2, 5).
func (p *Proxy) saturatedVerdict(f *facade, model string, candidates []candidate) (int, string, bool) {
	if frame, ok := p.modelFrame(f, model); ok && frame.Saturated {
		seconds := frame.RetryAfterSeconds
		if seconds < 1 {
			// The scheduler floors its hint at 1, so this is the backstop
			// for a frame that states saturation without one: the client
			// is still owed an actionable answer, computed from the
			// engine default instead of a zero header.
			seconds = p.saturationRetryAfter(f.profile.Name, "", model, nil)
		}
		return seconds, "", true
	}
	if len(candidates) == 1 && nodeKnownFull(candidates[0].node, time.Now()) {
		cand := candidates[0]
		// nodeKnownFull passed, so the record is fresh and its stated
		// queue depth — if any — is believable on the same discipline.
		return p.saturationRetryAfter(f.profile.Name, cand.id, model, cand.node.Capacity.QueueLength), cand.id, true
	}
	return 0, "", false
}

// slotWaitPollInterval is how often a waiter on a bounded (node, model) cell
// re-reads the ledger. Polling is the sanctioned simple path: every release
// site (releaseReservation, moveReservation, clearPairDispatchLocked) mutates
// under priorityMu, so a waiter that re-reads there cannot miss a release the
// way a subscription could. The interval only bounds wake-up latency.
//
// A var (not a const) only so a test can shorten it; production never
// reassigns it.
var slotWaitPollInterval = 250 * time.Millisecond

// awaitLocalSlot is §6.9.1's bounded fifth: the wait that keeps PAIR's own
// dispatches for one (node, model) within the ceiling the node states. It
// returns nil once the in-flight count holds fewer claims than the ceiling,
// and otherwise waits — re-reading the ledger on a poll — until ctx ends the
// wait. ctx carries the request's dispatch deadline and the client's
// departure, so an error means the request moves on the way it always would
// (failover, or the normal exhaustion answer): waiting, never rejecting.
//
// A ceiling that was never stated is no bound: ceiling <= 0 returns at once,
// and the call site does not call this for an unknown ceiling at all.
//
// The count is pairInFlight ALONE — the per-(engine, node, model) dispatch
// ledger, which increments at every dispatch whether or not a frame applies,
// so it is the exact in-flight count on both paths. Summing it with
// modelReservations would double-count the frame path (both ledgers
// increment there) and hold a multi-slot owner at half its ceiling. The
// known bounded cost: a racing request's reserve→dispatch window (reserved,
// not yet dispatched) is invisible to the waiter — at most one transient
// over-admission per racing request, safe-side.
//
// The count is as this request finds it — the caller's own claim is the
// caller's to drop before waiting and retake after, because counting a
// request's own reservation would deadlock a ceiling-1 owner against itself.
func (p *Proxy) awaitLocalSlot(ctx context.Context, nodeID string, key schedulerwire.ModelKey, ceiling int) error {
	if ceiling <= 0 {
		// An unstated ceiling is unknown, and unknown is never a bound:
		// the stage-1 path, untouched.
		return nil
	}
	// Read the interval once, on this goroutine: the wait must not depend on
	// a value that could change under it mid-wait (the same discipline the
	// discovery watcher follows).
	pollEvery := slotWaitPollInterval
	entry := time.Now()
	polls := 0
	for {
		p.priorityMu.RLock()
		// ExactID-only invariant: pairInFlight is keyed by the request's model
		// spelling, and every ceiling-stating engine is ExactID, so the cell
		// agrees with the key's name — a latent trap if a folding engine ever
		// gains a capacity surface.
		inFlight := p.pairInFlight[dispatchPair{engine: key.Engine, nodeID: nodeID, model: key.Model}]
		p.priorityMu.RUnlock()
		if inFlight < ceiling {
			if polls > 0 {
				// This pair made the request wait and then admitted it: that
				// is the measured admission wait the queue-state wire
				// publishes (queuestate.go). A first-check pass imposes no
				// wait and folds nothing, and a wait that ended in ctx's
				// error is bounded by the deadline, not the queue — neither
				// belongs in the number.
				p.noteSlotWait(dispatchPair{engine: key.Engine, nodeID: nodeID, model: key.Model}, time.Since(entry))
			}
			return nil
		}
		t := time.NewTimer(pollEvery)
		select {
		case <-t.C:
			t.Stop()
			polls++
		case <-ctx.Done():
			t.Stop()
			return ctx.Err()
		}
	}
}

// freshSlotCeiling returns the ceiling the node's capacity record states —
// SlotsTotal, the slot pool every dispatch contends for — when the record is
// fresh enough to be believed, and known=false for everything else: no
// record, no stated ceiling, no receipt stamp, a stated zero, or a record
// aged past capacityFreshness. It is nodeKnownFull's freshness discipline
// read for a bound instead of a verdict: an aged record is unknown, never a
// frozen bound — a dead producer must cost an opinion, not freeze one.
func freshSlotCeiling(n Node, now time.Time) (int, bool) {
	c := n.Capacity
	if c == nil || c.SlotsTotal == nil || c.ObservedAtUnix <= 0 {
		return 0, false
	}
	if now.Sub(time.Unix(c.ObservedAtUnix, 0)) > capacityFreshness {
		return 0, false
	}
	if *c.SlotsTotal <= 0 {
		// A stated zero is no bound: the same unknown as an unstated one.
		return 0, false
	}
	return *c.SlotsTotal, true
}

// reservation is one in-flight dispatch this proxy has made since the last
// scheduler snapshot, held so it can be released when the request ends.
//
// The generation stamps the reservation's CLAIM. A snapshot supersedes every
// claim taken before it — its pending counts already include that work — so a
// release carrying an older generation retires no claim. Without that check a
// long request finishing after a snapshot would decrement a claim counter that
// had already been reset, pushing a node's estimated load below zero and making
// it look permanently idle.
//
// The per-(engine, node, model) ledger count the reservation carries is NOT a
// claim: it is this proxy's own measurement of live dispatches (R2A-15), so it
// ends with the request whatever the generation. A stale release retires no
// claim, but it still clears the ledger cell it added — the measurement always
// ends with the request.
type reservation struct {
	nodeID     string
	generation uint64
	// engine and model name the (engine, node, model) bucket this dispatch
	// was counted in, so release and move can decrement the paired
	// in-flight ledger beside the reservation itself.
	engine string
	model  string
	// modelKey and modelGeneration name the (engine, model) constrained order
	// this dispatch was claimed against, and the frame generation it was taken
	// under. A zero modelGeneration means no frame applied when the
	// reservation was taken, and the per-key claims are untouched for it; the
	// same generation rule guards them one scope down — a release from before
	// the frame generation this claim was taken against retires nothing,
	// because applying that frame already cleared this key's claims and the
	// ones now in it are newer requests' (§6.5.1's undercount guard on the key
	// axis).
	modelKey        schedulerwire.ModelKey
	modelGeneration uint64
	// countedOnly marks the reservations the reserveCandidate paths that claim
	// nothing take: the route pin, the frameless round, and the round whose
	// candidates the scheduler does not list. They exist only to count the
	// dispatch in the per-(engine, node, model) ledger for the duration it is
	// in flight and to retire that count on release — release and move must
	// leave priorityReservations and the per-key ledger untouched, because
	// nothing was taken in either, and a counted release that decremented a
	// node-total claim would retire a framed request's claim on the same node.
	countedOnly bool
	// held distinguishes "no reservation was taken" from "a reservation on the
	// zero-value node", so release on the paths that never reserved is a no-op.
	held bool
}

// reserveCandidate atomically moves the least estimated loaded scheduler-listed
// candidate to the front of this request's failover list, and returns the
// reservation it took so the caller can release it when the request ends.
//
// The scheduler's pending count and GPU pressure form the authoritative
// baseline; reservations are local dispatches made since that snapshot arrived
// and have not necessarily completed the proxy→broker→scheduler→proxy feedback
// loop yet.
//
// Model eligibility was enforced before this function receives the list. An
// explicit node/select pin bypasses the reservation machinery — no node claim,
// no frame scoping, no reordering — and so does a round with no priority
// applied or no listed candidate; but every one of those paths still
// dispatches, and every dispatch this proxy makes is counted in the
// per-(engine, node, model) in-flight ledger. Those paths return a
// count-only reservation whose whole job is to retire the count when the
// request ends (CP2 finding A: the uncounted paths made the hub's dominant
// traffic invisible to every reader of the ledger — the estimator's
// concurrency label, the bounded in-flight wait, the gap check, the
// external-load detector, and /v1/capacity). Unlisted/manual owners retain
// their existing fallback position.
//
// The reservation map is process-wide while the route pin is per facade, so
// this stays a host method and takes the facade whose request it is serving.
// Process-wide is the point: two facades bursting at once are competing for the
// same GPU, so a dispatch through either has to be visible to the other.
//
// model names the request's model for the paired per-(engine, node, model)
// in-flight ledger. Every production caller has already checked it non-empty;
// it travels no further than this ledger and the reservation that reports it.
func (p *Proxy) reserveCandidate(f *facade, model string, candidates []candidate) ([]candidate, reservation) {
	if len(candidates) == 0 {
		return candidates, reservation{}
	}
	if selectedID := f.SelectedID(); selectedID != "" {
		for _, cand := range candidates {
			if cand.id == selectedID {
				// Counted, not claimed: the pin takes no node claim and
				// reorders nothing, but the dispatch is real load on the
				// node. The note and its generation stamp are one critical
				// section — this branch runs before the priority lock below,
				// and a snapshot landing between the two would stamp a count
				// the snapshot never saw.
				p.priorityMu.Lock()
				p.notePairDispatchLocked(f.profile.Name, cand.id, model)
				counted := reservation{
					nodeID:      cand.id,
					generation:  p.appliedPriorityGeneration,
					engine:      f.profile.Name,
					model:       model,
					countedOnly: true,
					held:        true,
				}
				p.priorityMu.Unlock()
				return candidates, counted
			}
		}
	}

	candidateIndex := make(map[string]int, len(candidates))
	for i, cand := range candidates {
		candidateIndex[cand.id] = i
	}

	// Read before taking priorityMu: the cooldown has its own lock and nothing
	// else nests the two.
	now := time.Now()
	cooling := p.coolingSet(now)

	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	if len(p.priority) == 0 {
		// Frameless: no baseline to reserve against, but the round still
		// dispatches — to its head, the node the loop tries first. Count it
		// there; a failover relocates the count through moveReservation,
		// exactly as a framed claim moves.
		p.notePairDispatchLocked(f.profile.Name, candidates[0].id, model)
		return candidates, reservation{
			nodeID:      candidates[0].id,
			generation:  p.appliedPriorityGeneration,
			engine:      f.profile.Name,
			model:       model,
			countedOnly: true,
			held:        true,
		}
	}
	if p.priorityReservations == nil {
		p.priorityReservations = make(map[string]int)
	}

	// Constrained order: when a frame is applied for this request's key, the
	// argmin is scoped to the frame's members and their per-key claims, and the
	// round is reordered to walk the frame first. A frame that scopes to nothing
	// — no candidate matches its entries, or every member is known-full — falls
	// through to the unconstrained stage-1 path below: absence and saturation
	// both mean unconstrained, never "no candidates" (Review Focus 1, §6.5).
	if frame, ok := p.lookupModelFrameLocked(f, model); ok {
		if ordered, held, ok := p.reserveByFrameLocked(f, model, frame, candidates, cooling, now); ok {
			return ordered, held
		}
	}

	// The reserved head is picked by load, not by list position, so the ordering
	// in resolveCandidates does not reach it: a cooling node would be chosen
	// straight back to the front. Skipping it here is what makes the demotion hold
	// for scheduler-ranked nodes.
	//
	// One pass, two bests tracked: the least-loaded node that is not cooling, and
	// the least-loaded one that is. The second is kept rather than recomputed
	// because demotion must not become exclusion — when every listed candidate is
	// cooling there is nothing to prefer, and leaving the round unreserved would be
	// worse than dispatching to one of them.
	bestIndex, bestOrder := -1, len(p.priority)
	coolIndex, coolOrder := -1, len(p.priority)
	var bestLoad, coolLoad uint64
	for order, id := range p.priority {
		index, ok := candidateIndex[id]
		if !ok {
			continue
		}
		load := uint64(p.priorityPending[id]) +
			uint64(p.priorityGPUPressure[id]) +
			uint64(p.priorityReservations[id])
		if cooling[id] {
			if coolIndex < 0 || load < coolLoad || (load == coolLoad && order < coolOrder) {
				coolIndex, coolOrder, coolLoad = index, order, load
			}
		} else if bestIndex < 0 || load < bestLoad || (load == bestLoad && order < bestOrder) {
			bestIndex, bestOrder, bestLoad = index, order, load
		}
	}
	if bestIndex < 0 {
		bestIndex = coolIndex
	}
	if bestIndex < 0 {
		// No candidate is scheduler-listed (manual owners only, say): there
		// is nothing to reserve against, but the round still dispatches to
		// its head. Count it there rather than leave the dispatch invisible —
		// the same defect class as the frameless and pin paths, one cause
		// over.
		p.notePairDispatchLocked(f.profile.Name, candidates[0].id, model)
		return candidates, reservation{
			nodeID:      candidates[0].id,
			generation:  p.appliedPriorityGeneration,
			engine:      f.profile.Name,
			model:       model,
			countedOnly: true,
			held:        true,
		}
	}

	chosen := candidates[bestIndex]
	p.priorityReservations[chosen.id]++
	p.notePairDispatchLocked(f.profile.Name, chosen.id, model)
	if bestIndex > 0 {
		copy(candidates[1:bestIndex+1], candidates[:bestIndex])
		candidates[0] = chosen
	}
	return candidates, reservation{
		nodeID:     chosen.id,
		generation: p.appliedPriorityGeneration,
		engine:     f.profile.Name,
		model:      model,
		held:       true,
	}
}

// reserveByFrameLocked picks the reservation head among the candidates the
// frame lists and reorders the round so the frame's order leads it. It reports
// ok=false when the frame scopes to nothing — no candidate matches its entries
// (the frame is a filter, not a source: a listed-but-gone node is simply
// absent), or every matching candidate is known-full (never-empty: the caller
// falls back to the unconstrained stage-1 choice, and the request must still
// go out).
//
// The caller holds priorityMu.
func (p *Proxy) reserveByFrameLocked(f *facade, model string, frame schedulerwire.ModelPriority, candidates []candidate, cooling map[string]bool, now time.Time) ([]candidate, reservation, bool) {
	// The ledger's identity is the applied frame's own key, not the request's
	// spelling: the broker mints and caches frames under the scheduler's
	// demanded name, a frame apply clears by that key, and a request spelling
	// an Ollama model the other legal way ("qwen3" vs "qwen3:latest") still
	// matches the frame through the shared normalization — so its claim has to
	// land in the cell the frame's own apply clears.
	key := frame.Key()

	// Frame members, in frame order. A frame entry with no candidate is simply
	// absent; a candidate the frame does not list is not a member — the frame
	// never promotes a non-candidate.
	members := make([]candidate, 0, len(candidates))
	taken := make([]bool, len(candidates))
	for _, frameID := range frame.Nodes {
		if frameID == "" {
			continue
		}
		for i := range candidates {
			if taken[i] || providerIdentity(candidates[i].node) != frameID {
				continue
			}
			taken[i] = true
			members = append(members, candidates[i])
		}
	}
	if len(members) == 0 {
		return nil, reservation{}, false
	}

	// The stage-1 argmin's shape, scoped to the members: the least estimated
	// load that is not cooling, else the least that is (demotion, never
	// exclusion — when every member is cooling there is nothing to prefer). A
	// member whose fresh record states a ceiling and usage at it is skipped
	// entirely; unknown never skips (Review Focus 2). The estimate is the
	// node-total baseline plus this key's claim on the node: the node total
	// carries the cross-engine contention, the per-key ledger what this frame
	// has dispatched since it was applied.
	bestIndex, bestOrder := -1, len(members)
	coolIndex, coolOrder := -1, len(members)
	var bestLoad, coolLoad uint64
	for order, cand := range members {
		if nodeKnownFull(cand.node, now) {
			continue
		}
		load := uint64(p.priorityPending[cand.id]) +
			uint64(p.priorityGPUPressure[cand.id]) +
			uint64(p.priorityReservations[cand.id]) +
			uint64(p.modelReservations[nodeModelReservation{nodeID: cand.id, key: key}])
		if cooling[cand.id] {
			if coolIndex < 0 || load < coolLoad || (load == coolLoad && order < coolOrder) {
				coolIndex, coolOrder, coolLoad = order, order, load
			}
		} else if bestIndex < 0 || load < bestLoad || (load == bestLoad && order < bestOrder) {
			bestIndex, bestOrder, bestLoad = order, order, load
		}
	}
	if bestIndex < 0 {
		bestIndex = coolIndex
	}
	if bestIndex < 0 {
		// Every member is known-full: the never-empty rule outranks the
		// ceiling — dispatch via the unconstrained path rather than answer
		// locally with zero attempts.
		return nil, reservation{}, false
	}

	chosen := members[bestIndex]
	p.priorityReservations[chosen.id]++
	if p.modelReservations == nil {
		p.modelReservations = make(map[nodeModelReservation]int)
	}
	p.modelReservations[nodeModelReservation{nodeID: chosen.id, key: key}]++
	p.notePairDispatchLocked(f.profile.Name, chosen.id, model)

	// Reorder: the chosen head first, then the remaining members in frame
	// order, then the non-members in their incoming order — the failover loop
	// walks the frame's order before anything else.
	ordered := make([]candidate, 0, len(candidates))
	ordered = append(ordered, chosen)
	for i, cand := range members {
		if i != bestIndex {
			ordered = append(ordered, cand)
		}
	}
	for i, cand := range candidates {
		if !taken[i] {
			ordered = append(ordered, cand)
		}
	}
	return ordered, reservation{
		nodeID:          chosen.id,
		generation:      p.appliedPriorityGeneration,
		engine:          f.profile.Name,
		model:           model,
		modelKey:        key,
		modelGeneration: frame.Generation,
		held:            true,
	}, true
}

// noteNoFirstByte records that a candidate consumed its whole first-byte budget
// and produced nothing, so the ordering passes put it behind its peers for one
// cooldown. Demotion, never exclusion: see demoteCooling.
func (p *Proxy) noteNoFirstByte(id string, now time.Time) {
	if id == "" {
		return
	}
	p.coolMu.Lock()
	defer p.coolMu.Unlock()
	if p.coolUntil == nil {
		p.coolUntil = make(map[string]time.Time)
	}
	p.coolUntil[id] = now.Add(candidateCooldown)
}

// noteFirstByte clears a candidate's cooldown on evidence that it is serving
// again, rather than holding it down for the rest of the window. A node coming
// back from its own silence is direct evidence about itself, and needs no
// inference about anybody else.
func (p *Proxy) noteFirstByte(id string) {
	if id == "" {
		return
	}
	p.coolMu.Lock()
	defer p.coolMu.Unlock()
	if len(p.coolUntil) == 0 {
		return
	}
	delete(p.coolUntil, id)
}

// coolingSet returns the node ids still inside their cooldown, and nil when no
// node has a stamp at all. That nil is the ordinary case, and both callers branch
// on the length, so a process that has never met a stalled node does exactly what
// it did before this existed.
//
// Expired stamps are dropped here rather than on a timer: the map is only read
// on the routing path, so that is the only place a sweep is worth doing.
func (p *Proxy) coolingSet(now time.Time) map[string]bool {
	p.coolMu.Lock()
	defer p.coolMu.Unlock()
	if len(p.coolUntil) == 0 {
		return nil
	}
	out := make(map[string]bool, len(p.coolUntil))
	for id, until := range p.coolUntil {
		if now.Before(until) {
			out[id] = true
		} else {
			delete(p.coolUntil, id)
		}
	}
	return out
}

// demoteCooling moves cooling candidates to the back, keeping the relative order
// of both groups so the scheduler's ranking still decides within each.
//
// Demotion, not exclusion. With a single candidate the back is also the front,
// so a one-node cluster is unaffected, and a cooling node is still tried once the
// others are exhausted.
func demoteCooling(cands []candidate, cooling map[string]bool) []candidate {
	if len(cooling) == 0 || len(cands) < 2 {
		return cands
	}
	hot := make([]candidate, 0, len(cands))
	cold := make([]candidate, 0, len(cands))
	for _, c := range cands {
		if cooling[c.id] {
			cold = append(cold, c)
		} else {
			hot = append(hot, c)
		}
	}
	if len(cold) == 0 {
		return cands
	}
	return append(hot, cold...)
}

// releaseReservation drops an in-flight dispatch's reservation once its request
// has ended, so the node stops counting as loaded before the next snapshot
// arrives. Safe to call on a request that never reserved.
//
// The per-(engine, node, model) ledger count is a measurement of live dispatches
// and always ends with the request (R2A-15): it is decremented unconditionally.
// The node total CLAIM is epoch-stamped: a release from before the current
// snapshot retires no claim, because that snapshot already accounts for the work
// and decrementing the claim would double-count the completion.
func (p *Proxy) releaseReservation(r reservation) {
	if !r.held {
		return
	}
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	// The per-key claim retires under the frame generation, which is the
	// per-key claim's own epoch and independent of the node-wide one: a
	// node-wide snapshot says nothing about the per-key claims, so gating this
	// on the node-wide guard below would leak the claim until the next frame
	// apply. The frame-generation rule mirrors the node-wide one one scope
	// down — a release from before the frame this claim was taken against
	// retires nothing, because applying that frame already cleared this key's
	// claims and the ones now in it are newer requests' (§6.5.1's undercount
	// guard).
	if r.modelGeneration > 0 {
		if applied, ok := p.modelPriorities[r.modelKey]; ok && applied.frame.Generation == r.modelGeneration {
			res := nodeModelReservation{nodeID: r.nodeID, key: r.modelKey}
			if p.modelReservations[res] <= 1 {
				// Deleted rather than left at zero, matching the node-total
				// ledger's shape.
				delete(p.modelReservations, res)
			} else {
				p.modelReservations[res]--
			}
		}
	}
	// R2A-15: the per-(engine, node, model) ledger is a measurement of what
	// this proxy has live, not a claim, so it is generation-INDEPENDENT: a
	// request that outlives a snapshot still clears its cell exactly once
	// here. A stale generation retires no claim below; the measurement always
	// ends with the request.
	p.clearPairDispatchLocked(r.engine, r.nodeID, r.model)
	// The node-total CLAIM is epoch-stamped: a release from before the current
	// snapshot retires no claim, because that snapshot already counted the
	// work (§6.5.1's undercount guard).
	if r.generation != p.appliedPriorityGeneration {
		return
	}
	if r.countedOnly {
		// The counted paths never took a node-total claim, so there is
		// nothing to decrement here — and decrementing would retire a framed
		// request's claim sitting on the same node.
		return
	}
	if p.priorityReservations[r.nodeID] <= 1 {
		// Deleted rather than left at zero so the map does not accumulate an
		// entry per node ever dispatched to.
		delete(p.priorityReservations, r.nodeID)
		return
	}
	p.priorityReservations[r.nodeID]--
}

// moveReservation transfers a reservation to the node failover actually landed
// on, so the node that refused the request stops carrying its load and the one
// now serving it starts.
//
// It returns the new reservation; the old one must not be released separately.
// The ledger count is a measurement and moves with the request unconditionally
// (R2A-15): the old cell clears and the new one notes even when an intervening
// snapshot retired the claim. The node-total CLAIM is epoch-stamped: a move
// across a snapshot boundary takes a fresh claim rather than carrying the stale
// one forward, because the new snapshot has already superseded it.
//
// Count-only reservations move too: the ledger count follows the node that
// serves, while the node-total and per-key claims stay untouched, because the
// counted paths never took either.
func (p *Proxy) moveReservation(r reservation, nodeID string) reservation {
	if !r.held || r.nodeID == nodeID {
		return r
	}
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	// The per-key claim moves with the same independence as the node-wide one:
	// its epoch is the frame generation, not the node-wide one. A stale claim
	// (the frame moved on) retires nothing — the newer frame's apply already
	// cleared this key's claims — and the new claim is stamped at the
	// generation applied now, exactly as the node-wide move re-stamps across a
	// snapshot boundary: the request is in flight on the new node under the
	// frame in force.
	modelGeneration := r.modelGeneration
	if r.modelGeneration > 0 {
		if applied, ok := p.modelPriorities[r.modelKey]; ok {
			if applied.frame.Generation == r.modelGeneration {
				res := nodeModelReservation{nodeID: r.nodeID, key: r.modelKey}
				if p.modelReservations[res] <= 1 {
					delete(p.modelReservations, res)
				} else {
					p.modelReservations[res]--
				}
			}
			p.modelReservations[nodeModelReservation{nodeID: nodeID, key: r.modelKey}]++
			modelGeneration = applied.frame.Generation
		}
	}
	// R2A-15: the ledger is a measurement, not a claim. The count follows the
	// node that serves even when an intervening snapshot retired the claim:
	// clear the old cell here and note the new one below, unconditionally.
	p.clearPairDispatchLocked(r.engine, r.nodeID, r.model)
	// The node-total CLAIM is epoch-stamped: only the current generation's
	// claim retires from the old node.
	if r.generation == p.appliedPriorityGeneration && !r.countedOnly {
		if p.priorityReservations[r.nodeID] <= 1 {
			delete(p.priorityReservations, r.nodeID)
		} else {
			p.priorityReservations[r.nodeID]--
		}
	}
	if p.priorityReservations == nil {
		p.priorityReservations = make(map[string]int)
	}
	if !r.countedOnly {
		p.priorityReservations[nodeID]++
	}
	p.notePairDispatchLocked(r.engine, nodeID, r.model)
	return reservation{
		nodeID:          nodeID,
		generation:      p.appliedPriorityGeneration,
		engine:          r.engine,
		model:           r.model,
		modelKey:        r.modelKey,
		modelGeneration: modelGeneration,
		countedOnly:     r.countedOnly,
		held:            true,
	}
}

// dispatchPair is the key of the per-(engine, node, model) concurrency ledger.
type dispatchPair struct {
	engine string
	nodeID string
	model  string
}

// notePairDispatchLocked records one in-flight dispatch on (engine, nodeID,
// model) and raises that pair's observed peak when the live count exceeds it.
// Caller holds priorityMu.
//
// It is called at the exact sites where a dispatch is claimed or counted —
// the framed, stage-1, pin, frameless, and unlisted paths of reserveCandidate,
// and moveReservation — rather than from the dispatch loop itself: the ledger
// measures what this proxy actually claimed to dispatch, so a second counter
// elsewhere could drift from it — the same defect class as reading a truth a
// sibling already records. The peak it maintains is a measurement, not a
// ceiling.
func (p *Proxy) notePairDispatchLocked(engine, nodeID, model string) {
	if p.pairInFlight == nil {
		p.pairInFlight = make(map[dispatchPair]int)
	}
	if p.observedPeakPair == nil {
		p.observedPeakPair = make(map[dispatchPair]int)
	}
	key := dispatchPair{engine: engine, nodeID: nodeID, model: model}
	p.stampPairTouchLocked(key)
	p.pairInFlight[key]++
	if p.pairInFlight[key] > p.observedPeakPair[key] {
		p.observedPeakPair[key] = p.pairInFlight[key]
	}
	// The count just moved, so every live observation of this cell folds what it
	// measured at the old count and re-stamps at the new one (observation.go).
	p.shiftPairLocked(key, 1, time.Now())
	// The queue-state emitter wakes on any ledger move; the send never blocks
	// and the pass re-reads truth, so this costs the dispatch path a channel
	// check (queuestate.go).
	p.signalQueueEmitter()
}

// stampPairTouchLocked records that key's ledgers were written at now, which
// is what keeps its observations alive past ledgerIdleTTL. Caller holds
// priorityMu.
func (p *Proxy) stampPairTouchLocked(key dispatchPair) {
	if p.pairTouch == nil {
		p.pairTouch = make(map[dispatchPair]time.Time)
	}
	p.pairTouch[key] = time.Now()
}

// clearPairDispatchLocked retires one in-flight dispatch from the ledger.
// Caller holds priorityMu. The ledger is a measurement (R2A-15), so this is not
// epoch-gated: every release and every move clears exactly one count, whether
// or not a snapshot has since retired the reservation's claim.
func (p *Proxy) clearPairDispatchLocked(engine, nodeID, model string) {
	key := dispatchPair{engine: engine, nodeID: nodeID, model: model}
	if p.pairInFlight[key] <= 1 {
		// Deleted rather than left at zero, matching priorityReservations.
		delete(p.pairInFlight, key)
	} else {
		p.pairInFlight[key]--
	}
	p.shiftPairLocked(key, -1, time.Now())
	// A cell that just emptied is the drained-pair edge: the emitter decides
	// whether the fall is a new statement or the final zero (queuestate.go).
	p.signalQueueEmitter()
}

// ledgerReapInterval is how often reapLedgers sweeps the idle dispatch
// ledgers.
//
// It is a var (not a const) only so a test can shorten it; production never
// reassigns it.
var ledgerReapInterval = 5 * time.Minute

// ledgerIdleTTL is how long an observedPeakPair or ttfbEmas entry may go
// untouched before reapLedgers drops it (resolution 4.1: an hour; a live
// peak never rotates out).
//
// It is a var (not a const) only so a test can shorten it; production never
// reassigns it.
var ledgerIdleTTL = time.Hour

// reapLedgers bounds the per-key measurement ledgers (amendment 5):
// pairInFlight cells at zero go, and observedPeakPair / ttfbEmas / slotWaits /
// queueEmit entries untouched for ledgerIdleTTL go with them. A pair with a
// live pairInFlight count is never reaped — resolution 4.1's bound is that a
// live peak never rotates out — and neither modelReservations nor
// priorityReservations is touched: the reaper owns the measurement ledgers
// only.
//
// §6.7's external-load sweep rides this tick too (externalload.go): it reads
// discovery before priorityMu is taken, because the ledger lock is never held
// across a read of another component's state.
//
// It is map surgery under priorityMu and never dials an engine, so reaping
// can never wake a sleeping one.
func (p *Proxy) reapLedgers(now time.Time) {
	p.sweepExternalLoad(now)
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	for key, count := range p.pairInFlight {
		if count <= 0 {
			delete(p.pairInFlight, key)
		}
	}
	idle := func(key dispatchPair) bool {
		if p.pairInFlight[key] > 0 {
			return false
		}
		touch, ok := p.pairTouch[key]
		return !ok || now.Sub(touch) >= ledgerIdleTTL
	}
	for key := range p.observedPeakPair {
		if idle(key) {
			delete(p.observedPeakPair, key)
		}
	}
	for key := range p.ttfbEmas {
		if idle(key) {
			delete(p.ttfbEmas, key)
		}
	}
	// The queue-state stores (wait EMAs, emission bookkeeping) rotate on this
	// same tick: they are per-pair measurements like these, and the drained
	// pair's final zero has long gone out before an hour of silence.
	p.reapSlotWaitsLocked(now)
	p.reapObservationsLocked(now)
	for key := range p.pairTouch {
		if p.keepsPairTouchLocked(key) {
			continue
		}
		delete(p.pairTouch, key)
	}
}

// runLedgerReaper sweeps the idle dispatch ledgers until ctx is cancelled.
func (p *Proxy) runLedgerReaper(ctx context.Context) {
	t := time.NewTicker(ledgerReapInterval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			p.reapLedgers(time.Now())
		}
	}
}

// nodeAdvertisesModel reports whether a node's advertised inventory contains
// the requested model, under the engine's naming convention. Both sides are
// normalized so the answer agrees with the federated model list's dedupe key;
// if they disagreed the proxy could advertise a model it then refuses to route.
//
// Two inventories can answer, and the rule between them is ruling R35's table:
//
//   - the node carries no capacity record for this engine → the name inventory
//     (Node.Models, the EngineModels projection) decides, exactly as before
//     capacity existed;
//   - a record is present but states no model rows (Models nil) → same, because
//     "the inventory was not read" is not an exclusion. This is the permanent shape
//     of every Ollama and LM Studio node and of a vLLM node, and the transient shape
//     of a llama.cpp node whose GET /models blipped;
//   - a record present with an empty row list → the engine was read and serves
//     nothing, so it owns nothing, name inventory notwithstanding;
//   - a record present with rows → the engine's own answer, authoritative: owner if
//     and only if the model is listed.
//
// The two are never unioned. For llama.cpp they cannot even disagree about what
// the engine can serve: since ruling R41 the rows are the engine's complete
// self-statement, cold models included, because both inventories read that one
// GET /models and the name list is that list minus nothing. What remains for the
// name list to disagree about is a model the engine no longer lists at all — off
// disk, or uninstalled — and that is the case a local answer is correct for, since
// no dial reaches it. It is NOT a model the engine lists while it is idle: a model
// on disk is served by the engine's own admission, by loading it on request, so its
// row is present, its `loaded` is false, and this gate owns it. Nor may the name
// list rescue a model a stated inventory omits: that is the one cell allowed to
// answer locally, and it is why the producer keeps nil and [] distinct all the way
// here.
//
// The gate deliberately ignores how old the record is. Ownership is a config fact —
// the same class EngineCapacity.EqualConfig treats as config — and it does not decay
// because time passed: it changes when the engine says so, or when the node leaves
// discovery, which the snapshot diff already handles by retiring the whole Node.
// Treating ObservedAtUnix as an expiry would make the gate oscillate between the two
// inventories every time the scanner's fetch slowed down (one capacity sweep costs
// 1 + 2·models HTTP reads per engine, so a slow engine is normal), and the failure
// direction is the worst one available here: an expired record on a real owner means
// a local 502 with zero upstream dials. The freshness window the plan reserves (10 s,
// ruling R26: no operator flag) belongs to the scheduler's ranking decisions, where a
// stale counter is a wrong number; ownership has no comparable half-life, so this
// gate reads the record it has and none other.
//
// Residency is not eligibility either, for the same reason and in both directions of
// it: a sleeping llama.cpp child and a file the engine lists as downloaded but has
// never started are both models this engine serves, and `loaded` tells the scheduler
// how expensive the request will be, not whether to send it. So `Loaded` stays out of
// this predicate entirely — and since R41 put cold rows in the record, that is now a
// decision the gate has to actually make rather than one the producer made for it.
//
// Kept a free function taking the profile so the match is testable without a
// Proxy.
func nodeAdvertisesModel(p engineProfile, n Node, model string) bool {
	requested := p.normalizeModel(model)
	if requested == "" {
		return false
	}
	if rows := capacityRows(n); rows != nil {
		for _, entry := range rows {
			if p.normalizeModel(entry.Name) == requested {
				return true
			}
		}
		return false
	}
	for _, available := range n.Models {
		if p.normalizeModel(available) == requested {
			return true
		}
	}
	return false
}

// capacityRows returns the model inventory a node's engine stated about itself, or
// nil for every case where nothing was stated: no record, a withheld record, or a
// record whose inventory was not read. The nil-vs-empty distinction is load-bearing
// — an empty slice is the engine saying it serves nothing and reaches the caller's
// loop as a definite no.
func capacityRows(n Node) []noderec.ModelEntry {
	if n.Capacity == nil {
		return nil
	}
	return n.Capacity.Models
}

// isSelfTarget reports whether u points back at this proxy's own listener.
// nodeURL has already rewritten local-interface addresses to 127.0.0.1, so a
// loopback host on our own port is us.
func isSelfTarget(u *url.URL, selfPort int) bool {
	host, portStr, err := net.SplitHostPort(u.Host)
	if err != nil {
		return false
	}
	port, err := strconv.Atoi(portStr)
	if err != nil || port != selfPort {
		return false
	}
	return isLoopbackHost(host)
}

// isAliasSelfTarget reports whether u points to the alias listener that this
// process actually owns. The configured alias is not enough: a failed bind
// leaves another process owning that endpoint, and two distinct 127/8
// addresses may legitimately use the same port.
func isAliasSelfTarget(u *url.URL, boundAddress string) bool {
	if boundAddress == "" {
		return false
	}
	targetHost, targetPort, err := net.SplitHostPort(u.Host)
	if err != nil {
		return false
	}
	boundHost, boundPort, err := net.SplitHostPort(boundAddress)
	if err != nil || targetPort != boundPort {
		return false
	}
	return equalLoopbackHosts(targetHost, boundHost)
}

func isAnyAliasSelfTarget(u *url.URL, boundAddresses []string) bool {
	for _, address := range boundAddresses {
		if isAliasSelfTarget(u, address) {
			return true
		}
	}
	return false
}

func isLoopbackHost(host string) bool {
	if strings.EqualFold(strings.TrimSuffix(host, "."), "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func equalLoopbackHosts(a, b string) bool {
	aLocalhost, bLocalhost := isLocalhostName(a), isLocalhostName(b)
	if aLocalhost || bLocalhost {
		if aLocalhost && bLocalhost {
			return true
		}
		other := a
		if aLocalhost {
			other = b
		}
		ip := net.ParseIP(other)
		return ip != nil && (ip.Equal(net.IPv4(127, 0, 0, 1)) || ip.Equal(net.IPv6loopback))
	}
	aIP, bIP := net.ParseIP(a), net.ParseIP(b)
	return aIP != nil && bIP != nil && aIP.IsLoopback() && bIP.IsLoopback() && aIP.Equal(bIP)
}

func isLocalhostName(host string) bool {
	return strings.EqualFold(strings.TrimSuffix(host, "."), "localhost")
}

// nodeURL returns the single best forward URL for a node (the first candidate
// in deterministic, loopback-first order). It does no reachability probing —
// p.targetURL is the request-path entry point. Kept as a free function so the
// URL-construction unit test can exercise it without a Proxy.
func nodeURL(n Node) *url.URL {
	candidates := nodeCandidates(n)
	if len(candidates) == 0 {
		return nil
	}
	return &url.URL{Scheme: "http", Host: candidates[0]}
}

// nodeCandidates returns the ordered, de-duplicated host:port targets for a node.
//
// Order comes from the node itself: netpick.Candidates keeps the node's published
// ranking, which it derived from evidence no observer has, and appends anything
// else it advertised. Re-sorting here by address class is what previously put a
// two-host direct-connect link ahead of a peer's real LAN address.
//
// Any local-interface address is rewritten to loopback (Ollama binds loopback
// only) and floated to the front because it's unambiguously reachable.
func nodeCandidates(n Node) []string {
	port := strconv.Itoa(n.Port)
	sorted := netpick.Candidates(n.TXT, n.Addresses)
	if len(sorted) == 0 {
		// A non-IP entry (a .local hostname) that netpick cannot parse.
		hosts := n.Addresses
		if len(hosts) == 0 {
			if n.Host == "" {
				return nil
			}
			hosts = []string{n.Host}
		}
		sorted = append([]string(nil), hosts...)
	}

	seen := make(map[string]bool, len(sorted))
	var loopback, rest []string
	for _, h := range sorted {
		// If the address belongs to a local interface, use loopback instead;
		// connecting via the machine's own external IP would be refused.
		if isLocalAddress(h) && !isLoopbackHost(h) {
			h = "127.0.0.1"
		}
		// net.JoinHostPort bracket-wraps IPv6 literals (fe80::1 -> [fe80::1]).
		hp := net.JoinHostPort(h, port)
		if seen[hp] {
			continue
		}
		seen[hp] = true
		if ip := net.ParseIP(h); ip != nil && ip.IsLoopback() {
			loopback = append(loopback, hp)
		} else {
			rest = append(rest, hp)
		}
	}
	return append(loopback, rest...)
}

var (
	localAddrsMu sync.RWMutex
	// localAddrs is the set of IPs currently bound to this host's interfaces.
	// It's used to decide whether a discovered node is actually us, so we can
	// dial loopback instead of our own external IP (Ollama binds loopback
	// only). The initial value is a one-shot enumeration; startLocalAddrWatch
	// then keeps it in sync with live interface changes, so a late VPN/dock
	// interface or a sleep/wake IP reassignment can't strand us dialing a
	// stale address.
	localAddrs = netmon.Enumerate().LocalIPs
)

func setLocalAddrs(s map[string]bool) {
	localAddrsMu.Lock()
	localAddrs = s
	localAddrsMu.Unlock()
}

func isLocalAddress(addr string) bool {
	localAddrsMu.RLock()
	defer localAddrsMu.RUnlock()
	return localAddrs[addr]
}

// startLocalAddrWatch keeps localAddrs in sync with the host's live interface
// set for the lifetime of ctx. If the network monitor can't start, the set
// stays at its initial enumeration rather than failing the proxy.
func startLocalAddrWatch(ctx context.Context) {
	mon, err := netmon.Watch(ctx)
	if err != nil {
		slog.Warn("proxy: network monitor unavailable; local address set is static", "err", err)
		return
	}
	setLocalAddrs(mon.LocalIPs())
	ch := mon.Subscribe()
	go func() {
		for range ch {
			setLocalAddrs(mon.LocalIPs())
			slog.Debug("proxy: refreshed local address set after network change")
		}
	}()
}

// upstreamUnreachableID is the canonical ServiceError id for an upstream the
// proxy no longer sees in discovery. Kept as a single function so the report and
// clear can't drift (nvpair-errors matches by literal id).
func upstreamUnreachableID(p engineProfile, nodeID string) string {
	return p.ComponentName() + ":upstream-unreachable:" + nodeID
}

// PriorityList returns a copy of the current scheduler-supplied priority order.
func (p *Proxy) PriorityList() []string {
	p.priorityMu.RLock()
	defer p.priorityMu.RUnlock()
	return append([]string(nil), p.priority...)
}

// SetPriority stores the auto-routing priority order (highest first) and returns
// the number of ids stored. The list is kept verbatim — unknown ids are retained
// (a node may appear in discovery later) and only consulted at request time. An
// empty list clears the scheduler's influence.
//
// It stamps its own generation rather than sending zero. An unversioned
// snapshot would clear the reservations without advancing the epoch, so a
// reservation taken before it would still match and release one taken after —
// the undercount the stamp exists to prevent.
//
// The stamp and the apply are one critical section. Reading the epoch, dropping
// the lock, and then applying would let two callers mint the same generation
// and have the second silently ignored by the guard.
func (p *Proxy) SetPriority(nodes []string) int {
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	return p.setPriorityLocked(schedulerwire.Priority{
		Generation: p.appliedPriorityGeneration + 1,
		Nodes:      nodes,
	})
}

// SetPrioritySnapshot replaces the scheduler baseline and clears optimistic
// reservations made against the previous snapshot. Nodes-only callers remain
// valid: a missing rank supplies zero pending and GPU-pressure baselines.
//
// Applying is idempotent per generation, and that is load-bearing rather than
// tidy. Clearing the reservations is the whole point of applying a snapshot —
// the new pending counts already account for those dispatches — so replaying a
// generation the proxy has already applied would discard reservations taken
// since, which are exactly the dispatches the scheduler cannot see yet. The
// broker can and does replay: a node/set-priority that times out may already
// have been applied.
//
// A generation is mandatory: zero is rejected at the RPC boundary and ignored
// here, because a snapshot that cleared the reservations without advancing the
// epoch would let one taken before it release one taken after.
func (p *Proxy) SetPrioritySnapshot(priority schedulerwire.Priority) int {
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	return p.setPriorityLocked(priority)
}

// setPriorityLocked is the body of SetPrioritySnapshot. Split out so a caller
// that has to mint a generation can do so in the same critical section that
// applies it. Caller holds priorityMu.
func (p *Proxy) setPriorityLocked(priority schedulerwire.Priority) int {
	cleaned := append([]string(nil), priority.Nodes...)
	pending := make(map[string]int, len(priority.Ranks))
	gpuPressure := make(map[string]int, len(priority.Ranks))
	for _, rank := range priority.Ranks {
		if rank.ID == "" {
			continue
		}
		if rank.Pending < 0 {
			rank.Pending = 0
		}
		if rank.GPUPressure < 0 {
			rank.GPUPressure = 0
		} else if rank.GPUPressure > schedulerwire.MaxGPUPressure {
			rank.GPUPressure = schedulerwire.MaxGPUPressure
		}
		pending[rank.ID] = rank.Pending
		gpuPressure[rank.ID] = rank.GPUPressure
	}

	// Unconditional, with no escape hatch for an unversioned snapshot. One used
	// to apply while leaving the epoch untouched, which reintroduced exactly
	// the undercount the stamp prevents: clear the map at epoch N, reserve
	// again, and a reservation from before the clear still matches N and
	// releases the new one. A generation of 0 now fails this comparison and is
	// ignored; both callers stamp, so it cannot arrive.
	if priority.Generation <= p.appliedPriorityGeneration {
		// Already applied, or superseded. Leave the baseline and the
		// reservations exactly as they are.
		return len(p.priority)
	}
	p.appliedPriorityGeneration = priority.Generation
	p.priority = cleaned
	p.priorityPending = pending
	p.priorityGPUPressure = gpuPressure
	// The snapshot owns the CLAIM epoch: it clears the optimistic node-total
	// reservations because the new pending numbers already count that work —
	// the undercount the generation stamp above guards. The observed peaks
	// never reset here; only a proxy restart does that.
	p.priorityReservations = make(map[string]int)
	// R2A-15: the ledger belongs to the dispatcher. pairInFlight is this
	// proxy's own measurement of what IT has live in flight, so a snapshot —
	// which owns ranking inputs and claims, not local liveness — must not wipe
	// it or re-anchor the live observations measuring it. Requests outlive
	// snapshots (seconds of streaming against ~2 snapshots/s), and the old wipe
	// plus re-anchor crushed every mid-stream request's concurrency label to
	// zero: the Checkpoint-2 bucket-1 collapse. The ledger stays bounded by
	// note/clear symmetry plus reapLedgers' zero-cell and idle pruning.
	p.appliedPriorityAt = time.Now()
	return len(cleaned)
}

// setModelPriority applies one (engine, model) constrained order delivered by
// the broker as model/set-priority, and returns the size of the order in force
// for the key — the applied frame's, or the already-applied one's when the
// call changes nothing.
//
// The generation rules are per key, and they are the proxy's FIRST ordering
// guard: the broker has a stale-skip gate too, but it is pinned only against
// its own twin, so this is the last line. Zero is rejected at the RPC boundary
// and ignored here as a backstop; an equal generation is an acknowledged no-op
// (a redelivery must not clear the claims taken since the first apply — the
// same undercount the node-wide epoch exists to prevent); an older one is
// stale and ignored; a newer one applies.
//
// Applying clears only that key's modelReservations: the frame's order
// supersedes the accounting of the one it replaces, for its own key alone. The
// node-total ledger and every other key's claims are untouched — one ledger,
// two scopes (spec §6.5.1).
func (p *Proxy) setModelPriority(priority schedulerwire.ModelPriority) int {
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	return p.setModelPriorityLocked(priority)
}

// setModelPriorityLocked is the body of setModelPriority. Caller holds
// priorityMu.
func (p *Proxy) setModelPriorityLocked(priority schedulerwire.ModelPriority) int {
	key := priority.Key()
	if priority.Generation == 0 {
		// The RPC boundary rejects zero before calling in; this is the
		// backstop for every other caller. An unversioned frame must not
		// clear claims or roll a frame back.
		if applied, ok := p.modelPriorities[key]; ok {
			return len(applied.frame.Nodes)
		}
		return 0
	}
	if applied, ok := p.modelPriorities[key]; ok && priority.Generation <= applied.frame.Generation {
		// Already applied (a redelivery — an acknowledged no-op) or superseded.
		// Leave the frame and the claims exactly as they are.
		return len(applied.frame.Nodes)
	}
	frame := priority.Clone()
	if p.modelPriorities == nil {
		p.modelPriorities = make(map[schedulerwire.ModelKey]appliedModelFrame)
	}
	p.modelPriorities[key] = appliedModelFrame{frame: frame, appliedAt: time.Now()}
	// Clear only this key's claims: the new frame's order supersedes the old
	// accounting for its own key, and nothing else.
	for res := range p.modelReservations {
		if res.key == key {
			delete(p.modelReservations, res)
		}
	}
	return len(frame.Nodes)
}

// modelFrame returns the applied constrained order for the model f serves,
// matching the frame's model name against the request's under the engine's
// shared normalization — the same code the scheduler matched capacity rows
// with — so a frame minted for one legal spelling serves requests spelled the
// other. The returned frame is an independently owned snapshot.
func (p *Proxy) modelFrame(f *facade, model string) (schedulerwire.ModelPriority, bool) {
	p.priorityMu.RLock()
	defer p.priorityMu.RUnlock()
	return p.lookupModelFrameLocked(f, model)
}

// lookupModelFrameLocked is the body of modelFrame for a caller that already
// holds priorityMu. Caller holds priorityMu.
func (p *Proxy) lookupModelFrameLocked(f *facade, model string) (schedulerwire.ModelPriority, bool) {
	var best schedulerwire.ModelPriority
	found := false
	for _, applied := range p.modelPriorities {
		if applied.frame.Engine != f.profile.Name {
			continue
		}
		if !models.SameModelName(f.profile.Name, applied.frame.Model, model) {
			continue
		}
		// Two applied frames can denote one model under Ollama's folding
		// ("llama3" and "llama3:latest" are distinct broker cache keys); the
		// smaller spelling wins so the answer never depends on map iteration
		// order.
		if !found || applied.frame.Model < best.Model {
			best, found = applied.frame, true
		}
	}
	if !found {
		return schedulerwire.ModelPriority{}, false
	}
	return best.Clone(), true
}

// subscribedToNode projects a local record or a trusted pinned peer into a
// routable node for this engine. It requires the engine's advertised service
// and a dialable IP. The service supplies the engine's registered server port.
func subscribedToNode(p engineProfile, n noderec.DirectoryNode) (Node, bool) {
	verification := n.IdentityVerification
	if verification != noderec.IdentityLocal && verification != noderec.IdentityPinned {
		// UUID, trusted, and loopback claims cannot make an unverified
		// advertisement eligible for inference routing.
		return Node{}, false
	}
	if verification == noderec.IdentityPinned && !n.Trusted {
		// A proved remote identity still needs current trust. Local records
		// come from the owned worker and do not require a peer pin.
		return Node{}, false
	}
	svc, ok := n.Services[p.DiscoveryService]
	if !ok || n.IP == "" {
		return Node{}, false
	}
	// Key routing by the stable per-host UUID, not the hostname: candidate ids,
	// scheduledOn, node selection, and the scheduler's priority list are all this
	// value, so routing survives a PC rename and never conflates two same-named
	// machines. Host stays the hostname (display / dial name). A relay
	// DirectoryNode always carries a hostUuid (the scanner guarantees it at the
	// browse boundary), so there is no name fallback here. The same value is
	// also stamped into the explicit HostUUID field, so providerIdentity reads
	// the identity itself rather than depending on the ID's convention.
	return Node{
		ID:       n.HostUUID,
		HostUUID: n.HostUUID,
		Host:     n.Name,
		Port:     svc.Port,
		// The node's whole ranked address list, not just its canonical one: a
		// multi-homed peer's best address from its own vantage point may be a
		// direct-connect link this host cannot reach, and routing needs somewhere
		// to fail over to when that happens.
		Addresses:   n.CandidateIPs(),
		TXT:         n.AddressTXT(),
		IP:          n.IP,
		ClusterUUID: n.ClusterUUID,
		// Filter on this node's Ollama models only, not any cross-engine answer
		// (see DirectoryNode.EngineModels), so a model that a dual-engine node
		// serves solely via LM Studio isn't accepted as an Ollama owner here.
		// A record with neither attribution nor a stated inventory projects no
		// names at all; the capacity record below is its own second voice.
		Models: append([]string(nil), n.EngineModels(p.Name)...),
		// This engine's capacity record, or nil when the node states nothing about
		// this engine's capacity. Selected by the map key rather than by the
		// record's own Engine field — the key is the authority on the wire — and
		// otherwise relayed exactly as the peer stated it, so nil rows and an empty
		// row list stay the two different claims they are. The rows inside it are
		// what the owner gate reads; the name list above stays in place as the
		// deferral authority wherever the engine stated no inventory — every
		// Ollama or LM Studio engine and every pre-capacity peer, permanently
		// (ruling R35) — so dual-engine attribution keeps deciding owners exactly
		// as before.
		Capacity: engineCapacity(p, n),
	}, true
}

// engineCapacity returns this facade's engine's capacity record from a directory
// node, or nil when the node carries none for it.
//
// The three absences it collapses are the same answer and must stay collapsed: no
// capacity map at all (a pre-capacity peer, or a record the broker deliberately
// stripped of capacity because its host UUID is contested and this address did not
// do the measuring), a map with no entry for this engine (that engine's reader is
// not installed on that host), and an empty map (no queryable engine). Ruling R40
// depends on the first of those: a withheld map must produce the same deferral as
// an absent one, never a new ownership claim at an address that never served the
// model.
func engineCapacity(p engineProfile, n noderec.DirectoryNode) *noderec.EngineCapacity {
	record, ok := n.EngineCapacity(p.Name)
	if !ok {
		return nil
	}
	return &record
}

func (p *Proxy) readLoop(ctx context.Context) error {
	for {
		msg, err := p.codec.Read()
		if err != nil {
			if err == io.EOF || ctx.Err() != nil {
				return nil
			}
			log.Printf("JSON-RPC read error: %v", err)
			continue
		}
		p.handleMessage(msg)
	}
}

// handleMessage dispatches one control-plane message.
//
// A panic here is contained rather than fatal. It used to be reasonable to let
// one crash the process: the process was one engine, so it took down only the
// engine whose message was being handled. Now it hosts every facade, so an
// unhandled panic while parsing one engine's request would drop every other
// engine's listener and the inference streaming through it.
//
// Contained, not swallowed: the panic is logged at error level with its stack
// and the method that caused it, and the caller is answered with an internal
// error rather than left waiting.
//
// Every critical section reachable from here releases its lock by defer, which
// unwinding runs. That is a precondition, not a nicety: a mutex stranded by a
// recovered panic would trade a contained crash for a deadlock across every
// facade — strictly worse than the crash it replaced. resolveCandidates takes
// httpMu on every request and stopServing takes it during teardown, so the
// facade bring-up path in facade.go is held to the same rule.
func (p *Proxy) handleMessage(msg *Message) {
	if p.handleModelPrepared(msg) {
		return
	}
	defer func() {
		recovered := recover()
		if recovered == nil {
			return
		}
		slog.Error("recovered from a panic while handling a proxy request",
			"method", msg.Method, "panic", fmt.Sprint(recovered),
			"stack", string(debug.Stack()))
		if msg.IsRequest() {
			p.codec.RespondError(msg.ID, -32603, "internal error handling "+msg.Method)
		}
	}()

	if msg.Method == applog.SetLevelMethod {
		resolved, err := applog.HandleSetLevelParams(msg.Params)
		if msg.IsRequest() {
			if err != nil {
				p.codec.RespondError(msg.ID, -32602, err.Error())
				return
			}
			p.codec.Respond(msg.ID, map[string]string{"level": resolved})
		}
		if err != nil {
			slog.Warn("log/set-level rejected", "err", err)
		} else {
			slog.Info("log level changed", "level", resolved)
		}
		return
	}

	// Facade-scoped traffic arrives addressed to its engine, because the broker
	// cannot know which facade a bare method is for. Split once here so every
	// case below dispatches on the bare method.
	engine, method := engines.SplitAddressedMethod(msg.Method)

	switch method {
	case noderec.NotifyNodes:
		// Dropped rather than queued when the addressed facade is not enabled:
		// the relay re-sends the full set on every change, and enabling
		// subscribes, so the next snapshot supersedes anything missed here.
		if f := p.facadeFor(engine); f != nil {
			f.replaceSubscribed(msg.Params)
			// A relayed record is the only way a node's stated slot ceiling
			// changes at runtime: wake the queue-state emitter so a stated
			// ceiling change is an edge, not a heartbeat-delayed fact
			// (queuestate.go).
			p.signalQueueEmitter()
		}
		return
	}

	if !msg.IsRequest() {
		if msg.IsNotification() {
			log.Printf("ignoring incoming notification: %s", msg.Method)
		}
		return
	}

	switch method {
	case "node/set-local-models":
		f, ok := p.requireFacade(msg, engine)
		if !ok {
			return
		}
		var inventory modelrequest.LocalInventory
		if json.Unmarshal(msg.Params, &inventory) != nil || inventory.ID == "" || inventory.Engine != engine || !f.profile.LoadOnRequest {
			p.codec.RespondError(msg.ID, -32602, "invalid local model inventory")
			return
		}
		if err := f.setLocalModelInventory(inventory); err != nil {
			p.codec.RespondError(msg.ID, -32602, err.Error())
			return
		}
		p.codec.Respond(msg.ID, map[string]bool{"ok": true})
	case "facade/enable":
		var params enableFacadeParams
		if err := json.Unmarshal(msg.Params, &params); err != nil {
			p.codec.RespondError(msg.ID, -32602, "invalid params: expected {\"engine\",\"port\",\"aliasAddresses\",\"ignorePersistedPort\"}")
			return
		}
		result, err := p.enableFacade(params)
		if err != nil {
			// A bind failure is a normal outcome the broker acts on, not a
			// process-fatal one: it picks another port and asks again. Nothing
			// else on this process is disturbed, which is the whole reason
			// bring-up moved off argv.
			code := -32000
			if stderrors.Is(err, errFacadeBindFailed) {
				code = codeFacadeBindFailed
			}
			slog.Warn("facade/enable failed", "engine", params.Engine, "port", params.Port, "err", err)
			p.codec.RespondError(msg.ID, code, err.Error())
			return
		}
		slog.Info("facade enabled", "engine", result.Engine, "port", result.Port)
		if err := p.codec.Respond(msg.ID, result); err != nil {
			log.Printf("failed to respond to facade/enable: %v", err)
		}

	case "nodes/list":
		f, ok := p.requireFacade(msg, engine)
		if !ok {
			return
		}
		nodes := f.discovery.Nodes()
		if err := p.codec.Respond(msg.ID, NodesResult{Nodes: nodes}); err != nil {
			log.Printf("failed to respond to nodes/list: %v", err)
		}

	case "routing/diagnostics":
		// Read-only by construction: this reads this process's own applied
		// state — no fetch, no mutation. It deliberately does not go through
		// requireFacade, because the snapshot reports every facade regardless
		// of which address asked, and a diagnostic is most useful exactly
		// when the addressed engine's facade is the broken part.
		if err := p.codec.Respond(msg.ID, p.routingDiagnostics(time.Now())); err != nil {
			log.Printf("failed to respond to routing/diagnostics: %v", err)
		}

	case "node/select":
		f, ok := p.requireFacade(msg, engine)
		if !ok {
			return
		}
		var params SelectParams
		if err := json.Unmarshal(msg.Params, &params); err != nil {
			p.codec.RespondError(msg.ID, -32602, "invalid params: expected {\"id\": \"...\"}")
			return
		}
		if params.ID != "" {
			found := false
			for _, n := range f.discovery.Nodes() {
				if n.ID == params.ID {
					found = true
					break
				}
			}
			if !found {
				p.codec.RespondError(msg.ID, -32602, fmt.Sprintf("node %q not found", params.ID))
				return
			}
		}
		f.SetSelected(params.ID)
		log.Printf("node selection changed to %q", params.ID)
		if err := p.codec.Respond(msg.ID, SelectedResult{ID: params.ID}); err != nil {
			log.Printf("failed to respond to node/select: %v", err)
		}
		_ = f.notify("node/selection-changed", SelectedResult{ID: params.ID})

	case "node/selected":
		f, ok := p.requireFacade(msg, engine)
		if !ok {
			return
		}
		if err := p.codec.Respond(msg.ID, SelectedResult{ID: f.SelectedID()}); err != nil {
			log.Printf("failed to respond to node/selected: %v", err)
		}

	case "node/set-priority":
		var params schedulerwire.Priority
		if err := json.Unmarshal(msg.Params, &params); err != nil {
			p.codec.RespondError(msg.ID, -32602, "invalid params: expected {\"generation\": <uint>, \"nodes\": [\"id\", ...], \"ranks\": [...]}")
			return
		}
		// A generation is required, not optional. This method is relayed
		// verbatim from any client, and an unversioned snapshot would clear the
		// reservations without advancing the epoch — letting a reservation
		// taken before it release one taken after, which reads as an idle node
		// and attracts every later dispatch.
		if params.Generation == 0 {
			p.codec.RespondError(msg.ID, -32602, "generation is required and must be greater than 0")
			return
		}
		count := p.SetPrioritySnapshot(params)
		log.Printf("priority snapshot set (%d nodes, %d ranks): %v", count, len(params.Ranks), params.Nodes)
		if err := p.codec.Respond(msg.ID, map[string]int{"count": count}); err != nil {
			log.Printf("failed to respond to node/set-priority: %v", err)
		}

	case "model/set-priority":
		var params schedulerwire.ModelPriority
		if err := json.Unmarshal(msg.Params, &params); err != nil {
			p.codec.RespondError(msg.ID, -32602, "invalid params: expected {\"engine\": ..., \"model\": ..., \"nodes\": [...], \"generation\": <uint>}")
			return
		}
		// One (engine, model) constrained order, engine carried in the payload:
		// process-scoped like node/set-priority, because a frame is per key,
		// not per facade — a proxy relaying an engine it does not host simply
		// stores a frame no lookup will ever match.
		//
		// A generation is required for the same reason as on the node-wide
		// method: this is the proxy's last ordering guard (the broker's
		// stale-skip gate is pinned only against its own twin), and an
		// unversioned frame must not clear claims or roll a frame back.
		if params.Generation == 0 {
			p.codec.RespondError(msg.ID, -32602, "generation is required and must be greater than 0")
			return
		}
		count := p.setModelPriority(params)
		log.Printf("model priority frame applied: engine=%s model=%s count=%d generation=%d",
			params.Engine, params.Model, count, params.Generation)
		if err := p.codec.Respond(msg.ID, map[string]int{"count": count}); err != nil {
			log.Printf("failed to respond to model/set-priority: %v", err)
		}

	case "set-port":
		f, ok := p.requireFacade(msg, engine)
		if !ok {
			return
		}
		var params struct {
			Port int `json:"port"`
		}
		if err := json.Unmarshal(msg.Params, &params); err != nil {
			p.codec.RespondError(msg.ID, -32602, "invalid params: expected {\"port\": <int>}")
			return
		}
		if params.Port < 1 || params.Port > 65535 {
			p.codec.RespondError(msg.ID, -32602, "port must be between 1 and 65535")
			return
		}
		if err := f.setPort(params.Port); err != nil {
			p.codec.RespondError(msg.ID, -32000, err.Error())
			return
		}
		if err := p.codec.Respond(msg.ID, ReadyParams{Version: Version, Port: params.Port}); err != nil {
			log.Printf("failed to respond to set-port: %v", err)
		}

	case "node/add-manual":
		f, ok := p.requireFacade(msg, engine)
		if !ok {
			return
		}
		var node Node
		if err := json.Unmarshal(msg.Params, &node); err != nil {
			p.codec.RespondError(msg.ID, -32602, "invalid params: expected {\"id\",\"host\",\"port\",\"addresses\"}")
			return
		}
		if node.ID == "" || node.Port == 0 || len(node.Addresses) == 0 {
			p.codec.RespondError(msg.ID, -32602, "id, port, and at least one address are required")
			return
		}
		added := f.discovery.AddManual(node)
		if err := p.codec.Respond(msg.ID, map[string]bool{"added": added}); err != nil {
			log.Printf("failed to respond to node/add-manual: %v", err)
		}
		// A manual entry can state a ceiling the relay never will (a direct
		// capacity record), so the emitter re-reads its pairs.
		p.signalQueueEmitter()
		if added {
			log.Printf("manual node added: %s (%s:%d)", node.ID, node.Addresses[0], node.Port)
			_ = f.notify("node/discovered", node.withPrimaryIP())
		} else {
			log.Printf("manual node updated: %s (%s:%d)", node.ID, node.Addresses[0], node.Port)
			_ = f.notify("node/updated", node.withPrimaryIP())
		}

	case "node/remove-manual":
		f, ok := p.requireFacade(msg, engine)
		if !ok {
			return
		}
		var params SelectParams
		if err := json.Unmarshal(msg.Params, &params); err != nil {
			p.codec.RespondError(msg.ID, -32602, "invalid params: expected {\"id\": \"...\"}")
			return
		}
		removed := f.discovery.RemoveManual(params.ID)
		if err := p.codec.Respond(msg.ID, map[string]bool{"removed": removed}); err != nil {
			log.Printf("failed to respond to node/remove-manual: %v", err)
		}
		if removed {
			log.Printf("manual node removed: %s", params.ID)
			if f.clearSelectionOf(params.ID) {
				_ = f.notify("node/selection-changed", SelectedResult{ID: ""})
			}
			_ = f.notify("node/removed", Node{ID: params.ID})
		}

	case "node/set-local-backend":
		f, ok := p.requireFacade(msg, engine)
		if !ok {
			return
		}
		var b localBackend
		if err := json.Unmarshal(msg.Params, &b); err != nil {
			p.codec.RespondError(msg.ID, -32602, "invalid params: expected {\"engine\",\"host\",\"port\",\"healthy\"}")
			return
		}
		// The address decides which facade this applies to, so a payload naming
		// a different engine is a caller bug, not a preference. Accepting it
		// would point one engine's ingress and self-candidate at the other
		// engine's port — and the old log line, which echoed the payload,
		// would have named the wrong engine and hidden the cross-wire.
		if b.Engine != "" && b.Engine != engine {
			p.codec.RespondError(msg.ID, -32602, fmt.Sprintf(
				"params name engine %q but the request is addressed to %q", b.Engine, engine))
			return
		}
		if err := f.setLocalBackend(b); err != nil {
			p.codec.RespondError(msg.ID, -32602, err.Error())
			return
		}
		slog.Info("local backend updated",
			"engine", f.profile.Name, "host", b.Host, "port", b.Port, "healthy", b.Healthy)
		if err := p.codec.Respond(msg.ID, map[string]bool{"ok": true}); err != nil {
			log.Printf("failed to respond to node/set-local-backend: %v", err)
		}

	case "shutdown":
		if err := p.codec.Respond(msg.ID, nil); err != nil {
			log.Printf("failed to respond to shutdown: %v", err)
		}
		log.Println("shutdown requested via JSON-RPC")
		p.cancel()

	default:
		if err := p.codec.RespondError(msg.ID, -32601, fmt.Sprintf("method not found: %s", msg.Method)); err != nil {
			log.Printf("failed to send error response: %v", err)
		}
	}
}
