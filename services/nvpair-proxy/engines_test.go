// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/engines"
	"nvpair-shared/noderec"
)

func TestProxyProfiles_MatchCanonicalEngineList(t *testing.T) {
	names := make([]string, len(profiles))
	for i, profile := range profiles {
		names[i] = profile.Name
	}
	require.Equal(t, engines.Names(), names, "proxy profiles must match the canonical engines")
}

func TestLlamaCPPProfile_DeclaresChatRouteAndReservedEnginePort(t *testing.T) {
	profile, ok := profileFor("llamacpp")
	require.True(t, ok, "llamacpp profile missing")
	role, ok := profile.roleFor("POST", "/v1/chat/completions")
	require.True(t, ok, "chat route missing")
	require.Equal(t, roleInferencePOST, role, "chat route")
	require.Equal(t, "org/model:Q4_K_M", profile.normalizeModel("org/model:Q4_K_M"), "model identifiers must match exactly")
	require.Equal(t, 8080, profile.StandalonePort, "standalone facade port")
	require.Equal(t, 8081, profile.ReservedPersistedPort, "reserved engine port")
}

func TestLlamaCPPModelList_UsesNativeInventoryForBothPublicRoutes(t *testing.T) {
	profile, ok := profileFor("llamacpp")
	require.True(t, ok, "llamacpp profile missing")
	test := func(name, path string) {
		t.Run(name, func(t *testing.T) {
			route, ok := profile.routeFor(http.MethodGet, path)
			require.True(t, ok, "model list route is not classified")
			require.Equal(t, roleModelListOpenAIGET, route.Role, "model list route")
			require.Equal(t, "/models", route.upstreamPath(), "upstream model list path")
		})
	}
	test("native model list", "/models")
	test("OpenAI model list", "/v1/models")
}

// Routes is a classifier, not an allowlist. handlePlain forwards every
// loopback path into handleHTTP with no filtering, so a path the table does
// not mention must still reach the upstream verbatim — that is how /api/pull,
// /api/ps, /api/version and OPTIONS preflights keep working.
func TestRoleFor_ClassifiesOnlyDeclaredRoutes(t *testing.T) {
	ollama, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile missing")
	lmstudio, ok := profileFor("lmstudio")
	require.True(t, ok, "lmstudio profile missing")
	llamacpp, ok := profileFor("llamacpp")
	require.True(t, ok, "llamacpp profile missing")
	vllm, ok := profileFor("vllm")
	require.True(t, ok, "vllm profile missing")

	accept := func(name string, profile engineProfile, method, path string, wantRole routeRole) {
		t.Run(name, func(t *testing.T) {
			role, ok := profile.roleFor(method, path)
			require.True(t, ok, "roleFor(%s %s) did not classify a declared route", method, path)
			require.Equal(t, wantRole, role, "roleFor(%s %s)", method, path)
		})
	}
	reject := func(name string, profile engineProfile, method, path string) {
		t.Run(name, func(t *testing.T) {
			role, ok := profile.roleFor(method, path)
			require.False(t, ok, "roleFor(%s %s) classified an undeclared route with role %v", method, path, role)
		})
	}

	accept("ollama native chat", ollama, http.MethodPost, "/api/chat", roleInferencePOST)
	accept("ollama openai chat", ollama, http.MethodPost, "/v1/chat/completions", roleInferencePOST)
	accept("ollama openai responses", ollama, http.MethodPost, "/v1/responses", roleInferencePOST)
	accept("ollama anthropic messages", ollama, http.MethodPost, "/v1/messages", roleInferencePOST)
	accept("ollama decision model", ollama, http.MethodPost, "/v1/systemone", roleInferencePOST)
	accept("ollama native list", ollama, http.MethodGet, "/api/tags", roleModelListNativeGET)
	accept("ollama openai list", ollama, http.MethodGet, "/v1/models", roleModelListOpenAIGET)
	accept("ollama show", ollama, http.MethodPost, "/api/show", roleModelLookupPOST)

	accept("lmstudio chat", lmstudio, http.MethodPost, "/v1/chat/completions", roleInferencePOST)
	accept("lmstudio responses", lmstudio, http.MethodPost, "/v1/responses", roleInferencePOST)
	accept("lmstudio anthropic messages", lmstudio, http.MethodPost, "/v1/messages", roleInferencePOST)
	accept("lmstudio list", lmstudio, http.MethodGet, "/v1/models", roleModelListOpenAIGET)
	accept("lmstudio openai responses", lmstudio, http.MethodPost, "/v1/responses", roleInferencePOST)

	accept("llamacpp responses", llamacpp, http.MethodPost, "/v1/responses", roleInferencePOST)
	accept("llamacpp openai responses", llamacpp, http.MethodPost, "/v1/responses", roleInferencePOST)

	reject("ollama passthrough", ollama, http.MethodPost, "/api/pull")
	reject("ollama version passthrough", ollama, http.MethodGet, "/api/version")
	reject("ollama models passthrough", ollama, http.MethodGet, "/models")
	reject("wrong method on list", ollama, http.MethodPost, "/v1/models")
	reject("wrong method on inference", ollama, http.MethodGet, "/api/chat")
	reject("wrong method on responses", ollama, http.MethodGet, "/v1/responses")
	reject("wrong method on show", ollama, http.MethodGet, "/api/show")
	reject("wrong method on decision", ollama, http.MethodGet, "/v1/systemone")

	reject("lmstudio models passthrough", lmstudio, http.MethodGet, "/models")
	// LM Studio serves no native Ollama routes, so /api/chat is forwarded verbatim.
	reject("lmstudio has no native routes", lmstudio, http.MethodPost, "/api/chat")
	// Decision models are an Ollama feature, so LM Studio forwards the path verbatim.
	reject("lmstudio has no decision route", lmstudio, http.MethodPost, "/v1/systemone")
	reject("lmstudio has no show", lmstudio, http.MethodPost, "/api/show")

	reject("llamacpp models post passthrough", llamacpp, http.MethodPost, "/models")

	accept("vllm chat", vllm, http.MethodPost, "/v1/chat/completions", roleInferencePOST)
	accept("vllm completions", vllm, http.MethodPost, "/v1/completions", roleInferencePOST)
	accept("vllm embeddings", vllm, http.MethodPost, "/v1/embeddings", roleInferencePOST)
	accept("vllm responses", vllm, http.MethodPost, "/v1/responses", roleInferencePOST)
	accept("vllm list", vllm, http.MethodGet, "/v1/models", roleModelListOpenAIGET)
	// vLLM's own /health and /tokenize are forwarded verbatim, not classified.
	reject("vllm health passthrough", vllm, http.MethodGet, "/health")
	reject("vllm no native routes", vllm, http.MethodPost, "/api/chat")
	reject("vllm wrong method on list", vllm, http.MethodPost, "/v1/models")
}

func TestIsInferenceRequest_FollowsTheProfile(t *testing.T) {
	ollama, _ := profileFor("ollama")
	lmstudio, _ := profileFor("lmstudio")

	assert.True(t, isInferenceRequest(ollama, "POST", "/api/generate"), "ollama /api/generate must be inference")
	assert.True(t, isInferenceRequest(ollama, "POST", "/v1/responses"), "ollama /v1/responses must be inference so model-owner filtering applies")
	assert.True(t, isInferenceRequest(lmstudio, "POST", "/v1/responses"), "lmstudio /v1/responses must be inference so model-owner filtering applies")
	assert.False(t, isInferenceRequest(lmstudio, "POST", "/api/generate"), "lmstudio serves no native routes, so /api/generate is not inference for it")
	assert.False(t, isInferenceRequest(ollama, "GET", "/api/tags"), "a model list is not inference")
	assert.False(t, isInferenceRequest(ollama, "POST", "/api/show"), "a model lookup is not inference")
}

// One naming convention governs both the federated list's dedupe key and the
// routing gate. If they disagreed the proxy could advertise a model it then
// refuses to route.
func TestModelNames_FollowEngineNormalizationRules(t *testing.T) {
	ollama, _ := profileFor("ollama")
	lmstudio, _ := profileFor("lmstudio")

	test := func(name string, profile engineProfile, in, want string) {
		t.Run(name, func(t *testing.T) {
			assert.Equal(t, want, profile.normalizeModel(in))
		})
	}
	test("Ollama default tag", ollama, "llama3", "llama3:latest")
	test("Ollama explicit default tag", ollama, "llama3:latest", "llama3:latest")
	test("Ollama explicit tag", ollama, "llama3:8b", "llama3:8b")
	test("Ollama registry prefix", ollama, "registry.example/llama3", "registry.example/llama3:latest")
	test("Ollama digest", ollama, "llama3@sha256:abc", "llama3@sha256:abc")
	test("Ollama library namespace", ollama, "library/qwen3:latest", "qwen3:latest")
	test("Ollama default registry and library", ollama, "registry.ollama.ai/library/qwen3:latest", "qwen3:latest")
	test("Ollama registry URL", ollama, "https://registry.ollama.ai/library/qwen3", "qwen3:latest")
	test("Ollama case normalization", ollama, "Qwen3", "qwen3:latest")
	test("Ollama explicit registry without namespace", ollama, "registry.ollama.ai/qwen3", "registry.ollama.ai/qwen3:latest")
	test("Ollama custom registry case normalization", ollama, "hf.co/Org/Model:Q4_K_M", "hf.co/org/model:q4_k_m")
	test("Ollama registry port", ollama, "localhost:5000/ns/m", "localhost:5000/ns/m:latest")
	test("Ollama empty name", ollama, "", "")
	test("LM Studio untagged name", lmstudio, "qwen3-8b", "qwen3-8b")
	test("LM Studio exact tag", lmstudio, "qwen3-8b:latest", "qwen3-8b:latest")
	test("LM Studio preserves case", lmstudio, "Qwen3-8B", "Qwen3-8B")
	test("LM Studio empty name", lmstudio, "", "")
}

func TestNodeAdvertisesModel_UsesEngineSpecificModelNames(t *testing.T) {
	ollama, _ := profileFor("ollama")
	lmstudio, _ := profileFor("lmstudio")

	tagged := Node{Models: []string{"llama3:latest"}}
	assert.True(t, nodeAdvertisesModel(ollama, tagged, "llama3"), "ollama must treat an untagged request as the :latest tag")
	assert.False(t, nodeAdvertisesModel(lmstudio, tagged, "llama3"), "lmstudio matches identifiers exactly, so llama3 is not llama3:latest")
	assert.False(t, nodeAdvertisesModel(ollama, Node{Models: []string{"llama3:latest"}}, ""), "an empty request model advertises nothing")
}

// capacityInt is a reported capacity counter. A nil *int is the engine saying
// nothing about that fact, which is never the same as a reported zero.
func capacityInt(v int) *int { return &v }

// capacityBool is a reported boolean fact, for the one such field a row carries:
// nil means the producer does not report download state at all.
func capacityBool(v bool) *bool { return &v }

// capacityRecord builds the record the owner gate reads. rows is passed through
// untouched so a caller can keep a nil list ("inventory not read") apart from an
// empty one ("inventory read, this engine serves nothing"): that distinction is
// the whole of ruling R35, and a helper that collapsed them would make every
// test written against it lie.
func capacityRecord(rows []noderec.ModelEntry) *noderec.EngineCapacity {
	return &noderec.EngineCapacity{Models: rows}
}

// Ruling R35, row 4. A per-model inventory the engine stated and did not leave
// empty is the engine's own answer about what it serves, so it makes this node an
// owner on its own — with no help from the legacy name inventory, which is a
// different read on a different cadence. Row names are normalized exactly as name
// rows always were, so nothing about model identity changes here.
func TestNodeAdvertisesModel_AcceptsAOwnerNamedOnlyInCapacityRecords(t *testing.T) {
	forEachEngine(t, func(t *testing.T, tc engineCase) {
		t.Run("the engine's own row is enough to own the model", func(t *testing.T) {
			node := Node{Capacity: capacityRecord([]noderec.ModelEntry{
				{Name: tc.advertisedModel, Loaded: true},
			})}

			assert.True(t, nodeAdvertisesModel(tc.profile, node, tc.requestedModel),
				"a capacity row naming the model must make this node an owner")
		})

		t.Run("a row the engine did not mark loaded still owns the model", func(t *testing.T) {
			node := Node{Capacity: capacityRecord([]noderec.ModelEntry{
				{Name: tc.advertisedModel, Loaded: false},
			})}

			assert.True(t, nodeAdvertisesModel(tc.profile, node, tc.requestedModel),
				"residency is not eligibility: a sleeping row is still a model this engine serves")
		})

		t.Run("a cold row the producer lists per R41 owns the model", func(t *testing.T) {
			// The row shape R41 makes the llama.cpp producer publish for a model
			// that is on disk and has no child process: not resident, on disk, no
			// slot facts. Before that ruling the producer omitted the row, and this
			// gate's fourth row turned the omission into a local 502 for a model the
			// engine cold-loads on request.
			node := Node{Capacity: capacityRecord([]noderec.ModelEntry{{
				Name:       tc.advertisedModel,
				Loaded:     false,
				Downloaded: capacityBool(true),
			}})}

			assert.True(t, nodeAdvertisesModel(tc.profile, node, tc.requestedModel),
				"a model the engine lists as on disk and not running is still an owner here")
		})
	})
}

// Ruling R35's one dangerous cell, stated so its name cannot be misread: the
// rejection requires a record whose Models list is NON-EMPTY and does not name the
// model. A record with nil rows, or no record at all, must never reject — only
// llama.cpp writes rows at all, so rejecting on silence would 502 every Ollama and
// LM Studio model in the field. This is the pair of the "no owner ⇒ 502" half of
// review-focus item 5.
func TestNodeAdvertisesModel_RejectsAModelWhenTheCapacityRowsNameOnlyOtherModels(t *testing.T) {
	forEachEngine(t, func(t *testing.T, tc engineCase) {
		t.Run("rows naming other models outrank a name inventory that still lists it", func(t *testing.T) {
			node := Node{
				Models:   []string{tc.advertisedModel},
				Capacity: capacityRecord([]noderec.ModelEntry{{Name: "a-model-this-engine-serves", Loaded: true}}),
			}

			assert.False(t, nodeAdvertisesModel(tc.profile, node, tc.requestedModel),
				"an engine that names what it serves and does not name this model serves none of it here")
		})

		t.Run("rows naming other models reject a model the name inventory never carried", func(t *testing.T) {
			node := Node{Capacity: capacityRecord([]noderec.ModelEntry{{Name: "a-model-this-engine-serves", Loaded: true}})}

			assert.False(t, nodeAdvertisesModel(tc.profile, node, tc.requestedModel),
				"a model absent from a stated inventory is not owned here")
		})
	})
}

// Ruling R35, row 3: an empty-but-present inventory is the engine stating that it
// serves nothing, which is a claim, not silence. It holds even against a name
// inventory that still advertises the model, because the two disagree about a
// model this engine has stopped serving — dialing it is the wasted round trip this
// gate exists to remove.
func TestNodeAdvertisesModel_RejectsEveryModelWhenTheInventoryWasReadAsEmpty(t *testing.T) {
	forEachEngine(t, func(t *testing.T, tc engineCase) {
		node := Node{
			Models:   []string{tc.advertisedModel},
			Capacity: capacityRecord([]noderec.ModelEntry{}),
		}

		assert.False(t, nodeAdvertisesModel(tc.profile, node, tc.requestedModel),
			`an inventory read as empty (Models: []) rules out every model`)
	})
}

// Ruling R35, rows 1 and 2 — the dominant case on real clusters, not a migration
// nicety. Only llama.cpp writes per-model rows, so an Ollama or LM Studio node
// carries capacity counters with no inventory forever, and a llama.cpp node whose
// GET /models blipped carries the same shape for one sweep. Neither may cost the
// node its ownership: both defer to the name inventory exactly as before capacity
// existed.
func TestNodeAdvertisesModel_DefersToTheNameInventoryWhenCapacityStatesNoInventory(t *testing.T) {
	forEachEngine(t, func(t *testing.T, tc engineCase) {
		t.Run("no capacity record at all defers to the name inventory", func(t *testing.T) {
			node := Node{Models: []string{tc.advertisedModel}}

			assert.True(t, nodeAdvertisesModel(tc.profile, node, tc.requestedModel),
				"a peer that reported no capacity for this engine keeps the answer it always gave")
		})

		t.Run("a record with no rows defers to the name inventory", func(t *testing.T) {
			node := Node{
				Models:   []string{tc.advertisedModel},
				Capacity: capacityRecord(nil),
			}

			assert.True(t, nodeAdvertisesModel(tc.profile, node, tc.requestedModel),
				`Models: nil means the inventory was not read, which is not an exclusion`)
		})

		t.Run("a record of counters only defers to the name inventory", func(t *testing.T) {
			// The shape a vLLM or an unqueryable-inventory engine actually reports:
			// a slot ceiling and no statement about which models it serves.
			rec := capacityRecord(nil)
			rec.SlotsTotal = capacityInt(4)
			node := Node{Models: []string{tc.advertisedModel}, Capacity: rec}

			assert.True(t, nodeAdvertisesModel(tc.profile, node, tc.requestedModel),
				"a saturation reading carries no opinion about ownership")
		})
	})
}

// An engine that reports neither a process pool nor a per-model share states no
// ceiling, and the caller must read that as "unbounded", never as zero: a
// fabricated zero is the bug that once made one node look like the freest in the
// cluster and take 94% of traffic.
func TestNodeSlotCeiling_ReturnsNotKnownWhenTheEngineReportsNoCeiling(t *testing.T) {
	profile, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile missing")

	t.Run("a node with no capacity record reports no ceiling", func(t *testing.T) {
		ceiling, known := nodeSlotCeiling(profile, Node{Models: []string{"qwen3:latest"}}, "qwen3")
		assert.False(t, known, "no record, no ceiling (%v)", ceiling)
	})

	t.Run("a record with neither scope reports no ceiling", func(t *testing.T) {
		rec := capacityRecord([]noderec.ModelEntry{{Name: "qwen3:latest", Loaded: true}})
		ceiling, known := nodeSlotCeiling(profile, Node{Capacity: rec}, "qwen3")
		assert.False(t, known, "no reported scope, no ceiling (%v)", ceiling)
	})

	t.Run("a model with no row and no process pool reports no ceiling", func(t *testing.T) {
		rec := capacityRecord([]noderec.ModelEntry{{Name: "other:latest", Loaded: true}})
		ceiling, known := nodeSlotCeiling(profile, Node{Capacity: rec}, "qwen3")
		assert.False(t, known, "an unlisted model inherits no ceiling from a record that does not name it (%v)", ceiling)
	})

	t.Run("an empty request model reports no ceiling", func(t *testing.T) {
		rec := capacityRecord(nil)
		rec.SlotsTotal = capacityInt(4)
		ceiling, known := nodeSlotCeiling(profile, Node{Capacity: rec}, "")
		assert.False(t, known, "a request naming no model has no per-model ceiling (%v)", ceiling)
	})
}

// Spec §6.2: ceilings live at two scopes at once, and the smaller one binds.
// llama.cpp and vLLM size one pool for the whole process (-np, --max-num-seqs) and
// hand every model that whole pool as its share; Ollama and LM Studio size each
// model on its own. A per-model share that exceeds the pool is capped by the pool,
// or one llama.cpp process with -np 4 serving two models would admit eight
// requests to four slots and let the engine defer them silently.
func TestNodeSlotCeiling_ReturnsThePerModelShareCappedByTheProcessPool(t *testing.T) {
	profile, ok := profileFor("llamacpp")
	require.True(t, ok, "llamacpp profile missing")

	t.Run("the process pool caps a larger per-model share", func(t *testing.T) {
		rec := capacityRecord([]noderec.ModelEntry{{Name: "org/model:Q4_K_M", Loaded: true, SlotsShare: capacityInt(8)}})
		rec.SlotsTotal = capacityInt(4)

		ceiling, known := nodeSlotCeiling(profile, Node{Capacity: rec}, "org/model:Q4_K_M")
		require.True(t, known, "both scopes are reported")
		assert.Equal(t, 4, ceiling, "one pool shared by several models bounds each model's share")
	})

	t.Run("the per-model share caps a larger process pool", func(t *testing.T) {
		profile, ok := profileFor("ollama")
		require.True(t, ok, "ollama profile missing")
		rec := capacityRecord([]noderec.ModelEntry{{Name: "qwen3:latest", Loaded: true, SlotsShare: capacityInt(2)}})
		rec.SlotsTotal = capacityInt(8)

		ceiling, known := nodeSlotCeiling(profile, Node{Capacity: rec}, "qwen3")
		require.True(t, known, "both scopes are reported")
		assert.Equal(t, 2, ceiling, "OLLAMA_NUM_PARALLEL bounds this model however large the node is")
	})

	t.Run("one reported scope stands alone", func(t *testing.T) {
		poolOnly := capacityRecord([]noderec.ModelEntry{{Name: "org/model:Q4_K_M", Loaded: true}})
		poolOnly.SlotsTotal = capacityInt(4)
		pool, known := nodeSlotCeiling(profile, Node{Capacity: poolOnly}, "org/model:Q4_K_M")
		require.True(t, known, "the process pool is a ceiling for a model with no share of its own")
		assert.Equal(t, 4, pool, "pool-only ceiling")

		shareOnly := capacityRecord([]noderec.ModelEntry{{Name: "qwen3:latest", Loaded: true, SlotsShare: capacityInt(3)}})
		share, known := nodeSlotCeiling(profile, Node{Capacity: shareOnly}, "qwen3:latest")
		require.True(t, known, "a per-model share is a ceiling with no pool reported")
		assert.Equal(t, 3, share, "share-only ceiling")
	})

	t.Run("a reported zero stays a reported zero", func(t *testing.T) {
		// The other side of "unknown is never zero": this helper may not turn a
		// stated number into an opinion-free result either. A producer that reports
		// zero slots has said the engine admits nothing, and hiding that as unknown
		// would be this layer inventing a fact to soften someone else's.
		rec := capacityRecord([]noderec.ModelEntry{{Name: "org/model:Q4_K_M", Loaded: true}})
		rec.SlotsTotal = capacityInt(0)

		ceiling, known := nodeSlotCeiling(profile, Node{Capacity: rec}, "org/model:Q4_K_M")
		require.True(t, known, "a stated zero is a stated ceiling")
		assert.Equal(t, 0, ceiling, "a stated zero is relayed, not laundered into unknown")
	})
}

// A path may legitimately be declared twice under different methods. roleFor
// used to return on the first path match, which made the second entry
// unreachable — it would be forwarded verbatim instead of classified, and
// nothing would say so.
func TestRoleFor_FindsAPathDeclaredUnderTwoMethods(t *testing.T) {
	p := engineProfile{Routes: []route{
		{Path: "/v1/models", Role: roleInferencePOST},
		{Path: "/v1/models", Role: roleModelListOpenAIGET},
	}}

	role, ok := p.roleFor("GET", "/v1/models")
	assert.True(t, ok, "GET /v1/models (%v, %v)", role, ok)
	assert.Equal(t, roleModelListOpenAIGET, role, "GET /v1/models (%v, %v)", role, ok)
	role, ok = p.roleFor("POST", "/v1/models")
	assert.True(t, ok, "POST /v1/models (%v, %v)", role, ok)
	assert.Equal(t, roleInferencePOST, role, "POST /v1/models (%v, %v)", role, ok)
	_, ok = p.roleFor("DELETE", "/v1/models")
	assert.False(t, ok, "DELETE /v1/models classified; an undeclared method must forward verbatim")
}

// No shipped engine declares the same (path, method) twice; a duplicate would
// make whichever entry came second dead.
func TestEngineProfiles_DeclareEachMethodAndPathOnce(t *testing.T) {
	for _, p := range profiles {
		seen := map[string]bool{}
		for _, r := range p.Routes {
			key := r.Role.method() + " " + r.Path
			assert.NotContains(t, seen, key)
			seen[key] = true
		}
	}
}

// The error-ID prefix derives from Name so it cannot disagree with the
// broker's expectations. The persisted-port filename deliberately does NOT
// derive: Ollama's predates the multi-engine world, and deriving it would
// rename the file under every existing install and orphan the port a user set.
func TestEngineProfiles_PreservePortFilesAndDeriveErrorIdentifiers(t *testing.T) {
	ollama, _ := profileFor("ollama")
	lmstudio, _ := profileFor("lmstudio")

	assert.Equal(t, "proxy-port.json", ollama.PortFile, "ollama PortFile")
	assert.Equal(t, "lmstudio-proxy-port.json", lmstudio.PortFile, "lmstudio PortFile")
	assert.Equal(t, "ollama-proxy:upstream-unreachable:peer-A", upstreamUnreachableID(ollama, "peer-A"), "ollama upstreamUnreachableID")
	assert.Equal(t, "lmstudio-proxy:upstream-unreachable:peer-A", upstreamUnreachableID(lmstudio, "peer-A"), "lmstudio upstreamUnreachableID")
}

// chooseStartupPort restores a previously chosen port, except when the broker
// forces one or when the stored value belongs to the engine itself.
func TestChooseStartupPort_RespectsOverridesAndReservedPorts(t *testing.T) {
	ollama, _ := profileFor("ollama")
	lmstudio, _ := profileFor("lmstudio")

	for _, tc := range []struct {
		name            string
		profile         engineProfile
		flagPort        int
		ignorePersisted bool
		persisted       int
		hasPersisted    bool
		want            int
	}{
		{"restores persisted", ollama, 11435, false, 11500, true, 11500},
		{"broker override wins", ollama, 11434, true, 11500, true, 11434},
		{"no persisted value", ollama, 11435, false, 0, false, 11435},
		{"lmstudio restores persisted", lmstudio, 1234, false, 1300, true, 1300},
		// 1235 is where engine-manager runs a managed LM Studio, so restoring
		// it would put the proxy on the engine's own port.
		{"lmstudio refuses the engine's port", lmstudio, 1234, false, 1235, true, 1234},
		// Ollama reserves nothing, so the equivalent value is honoured.
		{"ollama reserves nothing", ollama, 11434, false, 11435, true, 11435},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := chooseStartupPort(tc.profile, tc.flagPort, tc.ignorePersisted, tc.persisted, tc.hasPersisted)
			require.Equal(t, tc.want, got, "chooseStartupPort (%v)", got)
		})
	}
}
