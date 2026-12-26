// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('electron', () => ({ BrowserWindow: { getAllWindows: () => [] } }))
vi.mock('@/electron/window', () => ({ createOverviewWindow: vi.fn() }))
vi.mock('@/electron/service-bridge/broadcaster', () => ({
    emitBridgePush: vi.fn<typeof emitBridgePush>()
}))

import { emitBridgePush } from '@/electron/service-bridge/broadcaster'
import { getModularBridgeState } from '@/electron/service-bridge/modular-state'
import type { EngineType } from '@/shared/types/engines'
import type { JsonObject } from '@/electron/service-bridge/json-rpc-subprocess'

// Capacity-bearing nodes republish every two seconds with fresh counters and a
// fresh receipt stamp (ruling R36). The bridge must store every one of those
// records while notifying the renderer only when a config fact moved — one
// comparator for each role, the way the scanner's applyCapacity splits store
// and publish. These tests watch both sides: the pushes the renderer would
// feel, and the rows read back out of the stored mirror.
const nodeId = 'capacity-by-engine-peer'

function residentEntry(overrides: JsonObject = {}): JsonObject {
    return { name: 'resident.gguf', loaded: true, downloaded: true, ...overrides }
}

function idleEntry(overrides: JsonObject = {}): JsonObject {
    return { name: 'idle.gguf', loaded: false, downloaded: true, ...overrides }
}

function llamaCapacity(models: JsonObject[], overrides: JsonObject = {}): JsonObject {
    return {
        engine: 'llamacpp',
        slotsTotal: 2,
        slotsInUse: 0,
        queueLength: 0,
        contextPool: 8192,
        observedAtUnix: 1766000000,
        models,
        ...overrides
    }
}

function publishCapacity(capacityByEngine: JsonObject): void {
    getModularBridgeState().handleNotification({
        source: 'broker',
        method: 'discovery:nodes-changed',
        params: {
            nodes: [
                {
                    hostUuid: nodeId,
                    name: 'capacity-host',
                    ipAddress: '192.0.2.70',
                    port: 14318,
                    capacityByEngine
                }
            ]
        }
    })
}

function modelRows(engineType: EngineType) {
    return getModularBridgeState()
        .getEngineInitialState()
        .models.find(models => models.nodeId === nodeId && models.engineType === engineType)
}

afterEach(() => {
    vi.mocked(emitBridgePush).mockClear()
})

describe('capacity by engine in the desktop bridge', () => {
    it('sameNode ignores model order inside capacity entries', () => {
        const state = getModularBridgeState()
        state.setSelfId('capacity-by-engine-self')

        publishCapacity({ llamacpp: llamaCapacity([residentEntry(), idleEntry()]) })
        vi.mocked(emitBridgePush).mockClear()

        // The same two rows, stated in the opposite order, counters and stamp
        // unchanged. EngineCapacity.EqualConfig sorts by name for exactly this:
        // a peer that reorders its list has not changed what it serves, and
        // treating a re-order as a change would re-push the node every sweep.
        publishCapacity({ llamacpp: llamaCapacity([idleEntry(), residentEntry()]) })

        expect(emitBridgePush).not.toHaveBeenCalled()
        // The mirror stores the newest record even though nothing fired: the
        // rows read back in this snapshot's order, proving the config-equal
        // update was kept rather than gated away with the notification.
        expect(modelRows('llama-cpp')?.models.map(model => model.status)).toEqual([
            'idle',
            'loaded'
        ])
    })

    it('a counters-only capacity refresh stores the record without notifying the renderer', () => {
        const state = getModularBridgeState()
        state.setSelfId('capacity-by-engine-self')

        publishCapacity({ llamacpp: llamaCapacity([residentEntry(), idleEntry()]) })
        vi.mocked(emitBridgePush).mockClear()

        // A busy sweep: utilization, queue depth, per-model in-flight, and the
        // receipt stamp all moved; no config fact did. If the render gate
        // compared counters or observedAtUnix (the full Equal), this push would
        // fire every two seconds for every busy node.
        publishCapacity({
            llamacpp: llamaCapacity([residentEntry({ inFlightEngine: 2 }), idleEntry()], {
                slotsInUse: 2,
                queueLength: 1,
                observedAtUnix: 1766000002
            })
        })

        expect(emitBridgePush).not.toHaveBeenCalled()
        // The mirror keeps answering from the newest record it received — the
        // rows below are read back out of the stored node, not replayed.
        expect(modelRows('llama-cpp')?.models.map(model => model.status)).toEqual([
            'loaded',
            'idle'
        ])
    })

    it('a residency flip inside capacity entries reaches the renderer', () => {
        const state = getModularBridgeState()
        state.setSelfId('capacity-by-engine-self')

        publishCapacity({ llamacpp: llamaCapacity([residentEntry(), idleEntry()]) })
        vi.mocked(emitBridgePush).mockClear()

        // Loaded is config, not a counter: the llama.cpp child behind
        // resident.gguf went idle, and a renderer that never hears this shows
        // a loaded dot for a model that is no longer resident.
        publishCapacity({
            llamacpp: llamaCapacity([residentEntry({ loaded: false }), idleEntry()])
        })

        expect(emitBridgePush).toHaveBeenCalledWith(
            'nodes:upsert',
            expect.objectContaining({ id: nodeId })
        )
        expect(modelRows('llama-cpp')?.models.map(model => model.status)).toEqual(['idle', 'idle'])
    })

    it('a download-stated flip inside capacity entries stores the record and reaches the renderer', () => {
        const state = getModularBridgeState()
        state.setSelfId('capacity-by-engine-self')

        publishCapacity({ llamacpp: llamaCapacity([residentEntry(), idleEntry()]) })
        vi.mocked(emitBridgePush).mockClear()

        // `downloaded` is a config fact in `EngineCapacity.EqualConfig`, not a
        // counter: the llama.cpp reader states false for a model whose file is
        // still arriving (ruling R41), and a renderer gated only on name and
        // residency would keep offering a delete for a model that is not on
        // disk yet. Residency is deliberately unchanged — only the disk fact
        // moved — so this is the pin for that one field.
        publishCapacity({
            llamacpp: llamaCapacity([residentEntry({ downloaded: false }), idleEntry()])
        })

        expect(emitBridgePush).toHaveBeenCalledWith(
            'nodes:upsert',
            expect.objectContaining({ id: nodeId })
        )
        expect(modelRows('llama-cpp')?.models.map(model => model.status)).toEqual([
            'loaded',
            'idle'
        ])

        // The store half: the same record again, byte for byte, is not a
        // change. If the gated sweep had been dropped instead of stored, this
        // re-publish would compare against the stale `downloaded: true` record
        // and fire a second push for a node that said nothing new.
        vi.mocked(emitBridgePush).mockClear()
        publishCapacity({
            llamacpp: llamaCapacity([residentEntry({ downloaded: false }), idleEntry()])
        })

        expect(emitBridgePush).not.toHaveBeenCalled()
    })

    it('a download fact the engine starts stating reaches the renderer while counters alone never do', () => {
        const state = getModularBridgeState()
        state.setSelfId('capacity-by-engine-self')

        // A reader with no download surface leaves the field out, which parses
        // as null — "not reported", never false. Three states must stay three
        // statements, so absence → presence is a config move of its own.
        publishCapacity({
            llamacpp: llamaCapacity([
                { name: 'resident.gguf', loaded: true },
                { name: 'idle.gguf', loaded: false }
            ])
        })
        vi.mocked(emitBridgePush).mockClear()

        publishCapacity({ llamacpp: llamaCapacity([residentEntry(), idleEntry()]) })

        expect(emitBridgePush).toHaveBeenCalledWith(
            'nodes:upsert',
            expect.objectContaining({ id: nodeId })
        )
        expect(modelRows('llama-cpp')?.models.map(model => model.status)).toEqual([
            'loaded',
            'idle'
        ])

        // And back again: stating nothing after having stated `true` is the
        // same move in the other direction — a peer whose engine stopped
        // answering the download question has not kept the last answer.
        vi.mocked(emitBridgePush).mockClear()
        publishCapacity({
            llamacpp: llamaCapacity([
                { name: 'resident.gguf', loaded: true },
                { name: 'idle.gguf', loaded: false }
            ])
        })

        expect(emitBridgePush).toHaveBeenCalledWith(
            'nodes:upsert',
            expect.objectContaining({ id: nodeId })
        )
    })

    it('a slots-source tag arriving on a model row reaches the renderer', () => {
        const state = getModularBridgeState()
        state.setSelfId('capacity-by-engine-self')

        publishCapacity({ llamacpp: llamaCapacity([residentEntry(), idleEntry()]) })
        vi.mocked(emitBridgePush).mockClear()

        // `slotsSource` is a config fact, not a counter (ruling R61): the
        // row's slot figure gains a provenance tag, and a comparator that
        // ignored it would gate the change away — the renderer would keep
        // serving the untagged row. The tag is stable per row, so stating
        // it once never churns the renderer afterwards.
        publishCapacity({
            llamacpp: llamaCapacity([residentEntry({ slotsSource: 'runner-argv' }), idleEntry()])
        })

        expect(emitBridgePush).toHaveBeenCalledWith(
            'nodes:upsert',
            expect.objectContaining({ id: nodeId })
        )

        // And back again: a peer that stops stating the tag has made a change
        // of its own — the last answer does not carry forward.
        vi.mocked(emitBridgePush).mockClear()
        publishCapacity({ llamacpp: llamaCapacity([residentEntry(), idleEntry()]) })

        expect(emitBridgePush).toHaveBeenCalledWith(
            'nodes:upsert',
            expect.objectContaining({ id: nodeId })
        )
    })

    it('a slotsSource that is not a string is dropped like an absent tag', () => {
        const state = getModularBridgeState()
        state.setSelfId('capacity-by-engine-self')

        publishCapacity({ llamacpp: llamaCapacity([residentEntry(), idleEntry()]) })
        vi.mocked(emitBridgePush).mockClear()

        // The parser accepts the tag only when the row states a JSON string.
        // A number or null is not a statement and must not become one: had
        // the parser kept them, these records would differ from the untagged
        // baseline and fire a push for a node that said nothing.
        publishCapacity({
            llamacpp: llamaCapacity([residentEntry({ slotsSource: 42 }), idleEntry()])
        })
        expect(emitBridgePush).not.toHaveBeenCalled()

        publishCapacity({
            llamacpp: llamaCapacity([residentEntry({ slotsSource: null }), idleEntry()])
        })
        expect(emitBridgePush).not.toHaveBeenCalled()
    })

    it('a proxy event keeps the capacity records the broker reported', () => {
        const state = getModularBridgeState()
        state.setSelfId('capacity-by-engine-self')

        publishCapacity({ llamacpp: llamaCapacity([residentEntry(), idleEntry()]) })
        vi.mocked(emitBridgePush).mockClear()

        // The proxy node/* feed carries no inventory; its merge may replace
        // presence but must not blank the broker-reported capacity map, or the
        // rows would fall back to name lists the node never sent.
        state.handleNotification({
            source: 'llamacpp-proxy',
            method: 'node/discovered',
            params: {
                id: nodeId,
                host: 'capacity-host',
                port: 8080,
                addresses: ['192.0.2.70'],
                ip: '192.0.2.70'
            }
        })

        expect(modelRows('llama-cpp')?.models.map(model => model.status)).toEqual([
            'loaded',
            'idle'
        ])
    })

    it('an engine read as serving nothing lists no rows while an unread list defers to the name lists', () => {
        const state = getModularBridgeState()
        state.setSelfId('capacity-by-engine-self')

        // vLLM in production: a capacity record with counters but `models:
        // null` — the inventory was not read — beside the name lists that do
        // carry its inventory. The record defers; the name lists are the answer.
        publishCapacity({
            vllm: { engine: 'vllm', slotsTotal: 1, slotsInUse: 1, observedAtUnix: 1766000000 }
        })
        state.handleNotification({
            source: 'broker',
            method: 'discovery:nodes-changed',
            params: {
                nodes: [
                    {
                        hostUuid: nodeId,
                        name: 'capacity-host',
                        ipAddress: '192.0.2.70',
                        port: 14318,
                        modelsByEngine: { vllm: ['served'] },
                        loadedByEngine: { vllm: ['served'] },
                        downloadedByEngine: { vllm: ['served', 'cached'] }
                    }
                ]
            }
        })

        expect(
            modelRows('vllm')?.models.map(model => ({ name: model.name, status: model.status }))
        ).toEqual([
            { name: 'served', status: 'loaded' },
            { name: 'cached', status: 'idle' }
        ])

        // The same node one sweep later: the inventory was read and the engine
        // serves nothing. `[]` and `null` are the whole difference between
        // "authoritative empty" and "no opinion", so this replaces the name
        // list rows rather than blending with them.
        state.handleNotification({
            source: 'broker',
            method: 'discovery:nodes-changed',
            params: {
                nodes: [
                    {
                        hostUuid: nodeId,
                        name: 'capacity-host',
                        ipAddress: '192.0.2.70',
                        port: 14318,
                        modelsByEngine: { vllm: ['served'] },
                        loadedByEngine: { vllm: ['served'] },
                        downloadedByEngine: { vllm: ['served', 'cached'] },
                        capacityByEngine: {
                            vllm: {
                                engine: 'vllm',
                                slotsTotal: 1,
                                observedAtUnix: 1766000002,
                                models: []
                            }
                        }
                    }
                ]
            }
        })

        expect(modelRows('vllm')?.models).toEqual([])
        expect(modelRows('vllm')?.inventoryKnown).toBe(true)
    })
})
