// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// This is the only file in the proxy that carries table-driven engine values.
// Everything else reads them from the profile it is handed.
//
// Cross-process identity — Name, DisplayName, DiscoveryService, Namespace,
// FacadePort, EnginePortBase — lives in nvpair-shared/engines, because the
// broker, the scheduler and the TUI need the same values and a second
// declaration here could drift from theirs without failing to compile. What
// remains below is what only the proxy needs to know.
//
// Adding an engine is one entry here plus one in the broker's table. The
// values that are derivable are derived: the applog component and the error-ID
// prefix both come from Name via ComponentName, so they cannot disagree with
// each other. The persisted-port filename is declared instead, because
// Ollama's predates the multi-engine world — see PortFile in
// nvpair-shared/engines.

import (
	"net/http"
	"slices"
	"strings"

	"nvpair-shared/engines"
	"nvpair-shared/models"
)

// routeRole classifies an inbound request path. It carries the HTTP method
// because the method is part of the classification, not a separate axis: a
// POST to /v1/models is not a model list, and a GET to /api/chat is not
// inference. Folding them into one constant keeps the two from disagreeing.
//
// The dialect distinction is meaningful only for model-list roles. All of
// Ollama's inference paths are handled identically — no envelope, identity
// field or response shape is selected — so there is deliberately no
// per-dialect inference role.
type routeRole int

const (
	// roleInferencePOST is a POST that counts as a cluster workload: it is
	// routed to an owner of the requested model, emits workload lifecycle
	// notifications, and retries a 404 on another owner.
	roleInferencePOST routeRole = iota

	// roleModelListNativeGET is Ollama's /api/tags dialect: the upstream
	// envelope carries a "models" array, each record's identity is its
	// "model" field falling back to "name", and the federated response is
	// re-emitted as {"models": [...]}.
	roleModelListNativeGET

	// roleModelListOpenAIGET is the OpenAI /v1/models dialect: the upstream
	// envelope carries a "data" array, each record's identity is its "id",
	// and the federated response is re-emitted as
	// {"object": "list", "data": [...]}.
	roleModelListOpenAIGET

	// roleModelLookupPOST is a POST that names a model but is not a workload:
	// Ollama's /api/show. Like inference it is routed to an owner of the
	// requested model and retries a 404 on another owner, but it emits no
	// workload notifications.
	roleModelLookupPOST

	// roleCapacityGET is PAIR's own availability endpoint, GET /v1/capacity.
	// It is answered locally from stored state and must never reach an
	// engine: Routes is a classifier, not an allowlist, so classifying it is
	// the only thing standing between this path and verbatim forwarding.
	// handleHTTP answers it before any candidate resolution, so it works
	// even with zero candidates known.
	roleCapacityGET
)

// modelNaming is how an engine spells a model identifier. It governs the
// native model list's dedupe key and nodeAdvertisesModel's match against a
// node's advertised inventory; those two must agree there, or the proxy can
// list a model it then refuses to route.
//
// The OpenAI list path (roleModelListOpenAIGET) is deliberately outside that
// pairing: it dedupes on the upstream identity verbatim, as the pre-unification
// proxies both did, while nodeAdvertisesModel still normalizes. Widening the
// claim to "both list paths" would describe code that does not exist.
//
// The rule itself lives in nvpair-shared/models, because the scheduler's
// constrained orders and the per-key frame lookup must normalize with the same
// code the proxy does. The local names stay as the profile table's vocabulary.
type modelNaming = models.Naming

const (
	// impliedLatestTag is Ollama's convention: an untagged name means the
	// ":latest" tag, so "llama3" and "llama3:latest" are one model.
	impliedLatestTag = models.ImpliedLatestTag

	// exactID compares identifiers byte for byte.
	exactID = models.ExactID
)

// route is one classified request path.
type route struct {
	// Path is the client-facing path matched on the facade.
	Path string

	// UpstreamPath optionally rewrites Path for the engine; empty preserves it.
	UpstreamPath string
	Role         routeRole
}

// engineProfile is everything the proxy needs to front one engine.
type engineProfile struct {
	engines.Engine

	// StandalonePort is the port the proxy binds when nothing passes --port
	// and no port has been persisted. It must be neither FacadePort (which
	// the engine itself owns) nor a port an engine is relocated onto.
	//
	// Ollama's 11435 currently equals its EnginePortBase, which violates that
	// second half. It is left as-is because it is the value on disk in every
	// existing install; see the plan's port-field note.
	StandalonePort int

	// Routes classifies the paths this engine's clients call. It is NOT an
	// allowlist: an unlisted path is forwarded verbatim, which is how
	// /api/pull, /api/ps, /api/version and OPTIONS preflights keep working.
	Routes []route

	// ModelNaming is how this engine spells model identifiers.
	ModelNaming modelNaming

	// ReservedPersistedPort is a port that must never be restored from the
	// persisted-port file even if it is stored there, because it belongs to
	// the engine rather than the proxy. Zero means no port is reserved.
	ReservedPersistedPort int

	// SupportsHostAlias reports whether facade/enable's aliasAddresses apply to
	// this engine. Only Ollama has an inherited host variable (OLLAMA_HOST) for the
	// alias to stand in for, and the warning the proxy raises when it cannot
	// claim one names that variable. Gating on this makes the scoping
	// enforced rather than left to the broker's restraint in passing the flag.
	SupportsHostAlias bool

	// UsageInjectable reports whether PAIR may add stream_options.include_usage
	// to this engine's OpenAI-dialect streaming requests (spec §6.6, P-B7) —
	// on the routes openAIUsagePaths names, which the parser can read back.
	// llama.cpp and vLLM honor the option and grow a usage tail only when it
	// is set; Ollama's OpenAI-compat layer populates usage in its final chunk
	// either way, so injection there is harmless and observation uniform.
	//
	// LM Studio is left false because its usage behavior is UNVALIDATED —
	// recorded as unknown rather than guessed: injecting into an untested
	// OpenAI layer risks a request the engine rejects, and the estimator gains
	// nothing from a guess. See engineProfile.usageDialect for how this flag
	// feeds the per-route decision.
	UsageInjectable bool
}

// ollamaBaseRoutes is the engine-specific surface that Ollama exposes before
// the shared compatibility routes are added.
var ollamaBaseRoutes = []route{
	{Path: "/api/generate", Role: roleInferencePOST},
	{Path: "/api/chat", Role: roleInferencePOST},
	{Path: "/api/embeddings", Role: roleInferencePOST},
	{Path: "/api/embed", Role: roleInferencePOST},
	// Decision models (capability "decision") answer only this route; they
	// refuse /api/chat and /api/generate.
	{Path: "/v1/systemone", Role: roleInferencePOST},
	{Path: "/api/show", Role: roleModelLookupPOST},
	{Path: "/api/tags", Role: roleModelListNativeGET},
	{Path: "/v1/models", Role: roleModelListOpenAIGET},
	// PAIR's own availability document, answered locally on every engine.
	{Path: "/v1/capacity", Role: roleCapacityGET},
}

// lmStudioBaseRoutes is the engine-specific surface that LM Studio exposes
// before the shared compatibility routes are added.
var lmStudioBaseRoutes = []route{
	{Path: "/v1/models", Role: roleModelListOpenAIGET},
	// PAIR's own availability document, answered locally on every engine.
	{Path: "/v1/capacity", Role: roleCapacityGET},
}

// llamaCPPBaseRoutes serves both model-list paths through the fleet inventory,
// querying llama.cpp's router endpoint. Its response uses the OpenAI envelope.
var llamaCPPBaseRoutes = []route{
	{Path: "/models", Role: roleModelListOpenAIGET},
	{Path: "/v1/models", UpstreamPath: "/models", Role: roleModelListOpenAIGET},
	// PAIR's own availability document, answered locally on every engine.
	{Path: "/v1/capacity", Role: roleCapacityGET},
}

// vllmBaseRoutes is the engine-specific surface that vLLM exposes before the
// shared OpenAI routes are added. vLLM serves one model per process, so the
// fleet inventory is what makes /v1/models useful across nodes.
var vllmBaseRoutes = []route{
	{Path: "/v1/models", Role: roleModelListOpenAIGET},
	// PAIR's own availability document, answered locally on every engine.
	{Path: "/v1/capacity", Role: roleCapacityGET},
}

// openAIInferenceRoutes is the OpenAI-compatible inference surface.
var openAIInferenceRoutes = []route{
	{Path: "/v1/chat/completions", Role: roleInferencePOST},
	{Path: "/v1/completions", Role: roleInferencePOST},
	{Path: "/v1/embeddings", Role: roleInferencePOST},
	{Path: "/v1/responses", Role: roleInferencePOST},
}

// anthropicInferenceRoutes is the Anthropic-compatible inference surface.
var anthropicInferenceRoutes = []route{
	{Path: "/v1/messages", Role: roleInferencePOST},
}

// usageDialect classifies a request's response stream for token-usage
// observation (spec §6.6). It is the dialect axis the usage filter speaks:
// which record shape carries usage, whether PAIR may inject the request to
// grow one, and whether the tail may be stripped before the client sees it.
type usageDialect int

const (
	// usageDialectNone is never parsed, never injected, never stripped. It
	// covers the Anthropic routes (usage rides message_delta events — out of
	// scope, recorded), the /v1/responses route (its usage rides the
	// responses dialect's own event shape, which this parser cannot read —
	// ruling R2A-5), non-streaming Ollama-native requests (see
	// usageDialectObserveNative), LM Studio (its usage support is
	// unvalidated — see engineProfile.UsageInjectable), and every
	// non-inference or unclassified route.
	usageDialectNone usageDialect = iota

	// usageDialectObserveNative is Ollama's native generation surface for a
	// request that declares "stream":true: its terminal record already
	// carries prompt_eval_count/eval_count, so the filter only observes.
	// Never injected (the engine needs no request) and never stripped (the
	// record is part of the client's stream). A NON-streaming native request
	// classifies none instead: its single done:true body states nothing
	// about first-content timing (ttfb ≈ wall), and the scheduler derives
	// the decode span from wallMs − ttfbMs, so admitting such a sample would
	// claim thousands of tok/s and poison the estimator (ruling R2A-6).
	usageDialectObserveNative

	// usageDialectInjectOpenAI is the OpenAI-compatible chat surface
	// (/v1/chat/completions, /v1/completions) on an engine whose
	// UsageInjectable is set: PAIR may add stream_options.include_usage to
	// the request, and must take the grown usage chunk back before the
	// client sees it (the strip-back rule, Review-Focus-1).
	usageDialectInjectOpenAI
)

// ollamaNativeUsagePaths are the Ollama-native generation routes whose
// terminal record carries token counts. Ollama's embeddings and decision
// routes are deliberately absent: they are not generation, and the
// generation-shaped usage record this table promises does not apply to them.
var ollamaNativeUsagePaths = map[string]bool{
	"/api/chat":     true,
	"/api/generate": true,
}

// openAIUsagePaths are the OpenAI-compatible inference routes whose
// streaming chunk shape this filter reads. Ruling R2A-5 narrows injection
// and observation to these two chat routes: /v1/responses answers in the
// responses dialect — its usage rides an event shape the parser cannot
// read, so injecting there would grow a tail nobody observes (pure risk,
// zero benefit) — and /v1/embeddings is not generation.
var openAIUsagePaths = map[string]bool{
	"/v1/chat/completions": true,
	"/v1/completions":      true,
}

// anthropicMessagesPath is the Anthropic-dialect inference route, called out
// explicitly so the classifier reads as a decision rather than a gap.
const anthropicMessagesPath = "/v1/messages"

// usageDialect classifies one request for usage observation. The route
// table is the authority on what is inference (roleFor), so an unclassified
// path — /api/pull, /api/ps, a verbatim-forwarded oddity — is never
// observable whatever its body looks like. streaming says whether the
// request body declared "stream":true (see bodyRequestsStream); only the
// native dialect consults it, because a buffered native response is
// indistinguishable from a done:true record and states nothing about
// first-content timing (ruling R2A-6), while OpenAI-dialect usage only ever
// arrives as SSE events that a buffered response never grows.
func (p engineProfile) usageDialect(method, path string, streaming bool) usageDialect {
	if method != http.MethodPost {
		return usageDialectNone
	}
	role, ok := p.roleFor(method, path)
	if !ok || role != roleInferencePOST {
		return usageDialectNone
	}
	switch {
	case path == anthropicMessagesPath:
		// Anthropic carries usage in message_delta events; parsing them is
		// out of scope (recorded), so the route is never observable.
		return usageDialectNone
	case p.Name == "ollama" && ollamaNativeUsagePaths[path]:
		// The native paths exist only in Ollama's route table; the name check
		// keeps that scoping explicit rather than inferred. Only a streaming
		// request observes: a buffered native response would poison the
		// estimator's decode span (ruling R2A-6).
		if !streaming {
			return usageDialectNone
		}
		return usageDialectObserveNative
	case p.UsageInjectable && openAIUsagePaths[path]:
		return usageDialectInjectOpenAI
	default:
		return usageDialectNone
	}
}

var profiles = buildProfiles()

func buildProfiles() []engineProfile {
	ollama, _ := engines.ByName("ollama")
	lmstudio, _ := engines.ByName("lmstudio")
	llamacpp, _ := engines.ByName("llamacpp")
	vllm, _ := engines.ByName("vllm")
	ollamaRoutes := slices.Concat(ollamaBaseRoutes, openAIInferenceRoutes, anthropicInferenceRoutes)
	lmStudioRoutes := slices.Concat(lmStudioBaseRoutes, openAIInferenceRoutes, anthropicInferenceRoutes)
	llamaCPPRoutes := slices.Concat(llamaCPPBaseRoutes, openAIInferenceRoutes)
	vllmRoutes := slices.Concat(vllmBaseRoutes, openAIInferenceRoutes)

	return []engineProfile{
		{
			Engine:                ollama,
			StandalonePort:        11435,
			Routes:                ollamaRoutes,
			ModelNaming:           impliedLatestTag,
			ReservedPersistedPort: 0,
			SupportsHostAlias:     true,
			UsageInjectable:       true,
		},
		{
			Engine:         lmstudio,
			StandalonePort: 1234,
			Routes:         lmStudioRoutes,
			ModelNaming:    exactID,
			// 1235 is where engine-manager runs a managed LM Studio, so a
			// proxy that restored it would sit on the engine's own port. The
			// stored value predates the current default of 1234.
			ReservedPersistedPort: 1235,
			// UsageInjectable stays false: LM Studio's stream_options support
			// is unvalidated — recorded as unknown, not guessed (see the
			// field's comment).
		},
		{
			Engine:                llamacpp,
			StandalonePort:        8080,
			Routes:                llamaCPPRoutes,
			ModelNaming:           exactID,
			ReservedPersistedPort: 8081,
			UsageInjectable:       true,
		},
		{
			Engine:                vllm,
			StandalonePort:        8000,
			Routes:                vllmRoutes,
			ModelNaming:           exactID,
			ReservedPersistedPort: 8001,
			UsageInjectable:       true,
		},
	}
}

// profileFor resolves the engine named in a facade/enable request.
func profileFor(name string) (engineProfile, bool) {
	for _, p := range profiles {
		if p.Name == name {
			return p, true
		}
	}
	return engineProfile{}, false
}

// engineNames lists the accepted engine ids for a facade/enable rejection.
func engineNames() string {
	names := make([]string, 0, len(profiles))
	for _, p := range profiles {
		names = append(names, p.Name)
	}
	return strings.Join(names, ", ")
}

// routeFor classifies a request. The bool reports whether the path is one this
// engine handles specially; false means forward it verbatim.
func (p engineProfile) routeFor(method, path string) (route, bool) {
	for _, r := range p.Routes {
		// Keep scanning on a method mismatch rather than bailing: a path may
		// legitimately appear twice under different methods, and returning
		// here would make the second entry permanently unreachable — silently
		// forwarded verbatim instead of classified.
		if r.Path != path || r.Role.method() != method {
			continue
		}
		return r, true
	}
	return route{}, false
}

func (p engineProfile) roleFor(method, path string) (routeRole, bool) {
	r, ok := p.routeFor(method, path)
	return r.Role, ok
}

func (r route) upstreamPath() string {
	if r.UpstreamPath != "" {
		return r.UpstreamPath
	}
	return r.Path
}

// method is the HTTP method a role applies to.
func (r routeRole) method() string {
	if r == roleInferencePOST || r == roleModelLookupPOST {
		return "POST"
	}
	return "GET"
}

// isModelList reports whether a role serves the federated model list.
func (r routeRole) isModelList() bool {
	return r == roleModelListNativeGET || r == roleModelListOpenAIGET
}

// isCapacity reports whether a role answers PAIR's own availability endpoint
// locally. A true here means the request never reaches candidate resolution
// or an engine (see serveCapacity in capacityhttp.go).
func (r routeRole) isCapacity() bool {
	return r == roleCapacityGET
}

// normalizeModel applies the engine's naming convention to a model
// identifier, so the federated list's dedupe key and the routing gate agree.
// The rule itself lives in nvpair-shared/models so every process normalizes
// identically; see Naming.Normalize for the Ollama reduction.
func (p engineProfile) normalizeModel(model string) string {
	return p.ModelNaming.Normalize(model)
}
