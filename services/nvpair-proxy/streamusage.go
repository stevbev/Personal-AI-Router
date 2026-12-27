// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// Streaming token-usage injection, observation, and strip-back (spec §6.6).
//
// The proxy learns engine speeds from completed requests, and streamed
// OpenAI-dialect responses hide their token usage unless the request carries
// stream_options.include_usage=true. This file is the whole mechanism:
//
//   - injectUsageOptions grows the usage option on a request that did not set
//     stream_options of its own (the request-side rewrite; hard rules below).
//   - usageTailParser reads the terminal usage record out of the response
//     stream and keeps only integers — never content (spec §6.6 privacy: a
//     bounded reader, prompts/chunks/bodies never logged or retained).
//   - usageTail is the ReadCloser attached to an upstream body inside
//     ModifyResponse (ruling R2A-2): it feeds the parser every byte and,
//     only for a stream PAIR injected, takes the grown usage chunk back
//     before the client sees it — a client that did not ask for usage receives
//     exactly the pre-injection byte stream (Review-Focus-1).
//   - noteRequestUsage is the hook Task 4 wires into the observation emitter;
//     it carries a per-attempt identity so concurrent requests on the same
//     (engine, node, model) triple cannot fan into one accumulator (R2A-1).
//
// The dialect of a request (which record shape carries usage, whether the
// request may be injected, whether the tail may be stripped) is classified by
// engineProfile.usageDialect in engines.go. No non-streaming response is ever
// observed: OpenAI-dialect usage only arrives as SSE events a buffered
// response never grows, and Ollama-native observation is gated on the request
// declaring stream:true (ruling R2A-6) — a buffered native response would
// state nothing about first-content timing, so its done:true record must not
// reach the estimator.

import (
	"bytes"
	"encoding/json"
	stderrors "errors"
	"io"
)

// maxUsageLineBytes bounds the filter's line buffer. A usage record or SSE
// data line is chunk-sized; a line past this cap means the response is not a
// usage-carrying stream at all (a large non-streaming JSON body, say), and the
// filter abandons parsing and stripping rather than buffer it. Absent ≠ zero:
// a stream the filter gave up on is forwarded as-is, never mutated
// "best effort".
const maxUsageLineBytes = 1 << 20

// usageTailChunkBytes is how much the filter reads from the upstream body per
// round — the same order as io.Copy's buffer.
const usageTailChunkBytes = 32 << 10

// injectUsageOptions adds stream_options.include_usage=true to a request body
// under hard rules (spec §6.6): the body must parse as a JSON object,
// "stream" must be true, and the client must not have set stream_options of
// its own — never overridden in either direction, because a client that asked
// for usage keeps its request and a client that refused it is not overridden.
//
// Anything else — non-JSON, non-object, non-streaming, client stream_options
// present — is returned byte-identical with injected=false. The caller
// replays the returned bytes and must recompute the request's Content-Length
// from them (the re-encode is a different length than the client sent; see
// the attempt loop in handleHTTP).
func injectUsageOptions(body []byte) ([]byte, bool) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(body, &fields); err != nil {
		return body, false
	}
	if _, ok := fields["stream_options"]; ok {
		// Present — including null — is the client's. Absent ≠ zero: a
		// missing key is not an invitation to add one.
		return body, false
	}
	if !streamFieldIsTrue(fields) {
		return body, false
	}
	fields["stream_options"] = json.RawMessage(`{"include_usage":true}`)
	out, err := json.Marshal(fields)
	if err != nil {
		return body, false
	}
	return out, true
}

// bodyRequestsStream reports whether a buffered request body declares
// "stream":true — the fact that separates a stream whose first byte carries
// timing meaning from a buffered response whose arrival time says nothing
// about generation speed. Absent, non-boolean, false, or an unparseable body
// are all "no": absent ≠ zero, and a body that cannot be read is not a body
// whose stream flag can be trusted.
func bodyRequestsStream(body []byte) bool {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(body, &fields); err != nil {
		return false
	}
	return streamFieldIsTrue(fields)
}

// streamFieldIsTrue reports whether an already-parsed body's "stream" field
// is the JSON boolean true. Shared with injectUsageOptions so "a streaming
// request" means exactly one thing across injection and observation.
func streamFieldIsTrue(fields map[string]json.RawMessage) bool {
	streamRaw, ok := fields["stream"]
	if !ok {
		return false
	}
	var stream bool
	return json.Unmarshal(streamRaw, &stream) == nil && stream
}

// usageObservation is one completed request's token counts, as observed from
// its response stream. Only integers travel (spec §6.6 privacy): no content,
// no chunks, no bodies. PromptTokens and CompletionTokens are the required
// pair; CachedTokens is nil when the engine did not report it — absent is
// not zero.
type usageObservation struct {
	PromptTokens     int
	CompletionTokens int
	CachedTokens     *int
}

// noteRequestUsage is the seam Task 4 wires into the observation emitter
// (spec §6.6: observations flow proxy → broker → scheduler). It is called at
// most once per completed stream, from the response-copy goroutine, the
// moment the terminal usage record is parsed.
//
// The attempt identity is the point of the signature (ruling R2A-1):
// concurrent requests share an (engine, nodeID, model) triple, so the hook
// must not fan in by the triple alone. The per-attempt usageObserver mints a
// process-unique attempt id at the attempt site and carries it here; Task 4
// binds it to the per-request accumulator. The peer-ingress path passes an
// empty nodeID: that process does not know its own cluster node id (see
// observePeerUsage in ingress.go), and Task 4 decides what an unattributed
// observation is worth.
//
// Deliberately empty in Task 3: the injection, the strip-back, and the
// parsing land here first; the emitter and its exclusions list are Task 4.
func (p *Proxy) noteRequestUsage(attemptID uint64, engine, nodeID, model string, usage usageObservation) {
}

// usageObserver builds the per-attempt tail parser for one response stream.
// The returned parser is single-use and belongs to exactly one attempt: a
// failed-over attempt's parser simply never fires, and the committed
// attempt's fires once. engine/nodeID/model/attemptID travel into the
// noteRequestUsage call the parser makes (see that function for why the
// attempt id is load-bearing).
func (p *Proxy) usageObserver(dialect usageDialect, engine, nodeID, model string, attemptID uint64) *usageTailParser {
	return newUsageTailParser(dialect, func(u usageObservation) {
		p.noteRequestUsage(attemptID, engine, nodeID, model, u)
	})
}

// usageTailParser extracts the terminal token-usage record from one response
// stream. It is fed complete lines (the usageTail wrapper owns line
// assembly, because it also owns the strip decisions) and fires onUsage at
// most once per stream: the first record carrying a complete count pair
// wins, and protocol-following engines send exactly one, at the tail.
//
// Not goroutine-safe by design: one stream is copied on one goroutine, which
// is also where the parser fires.
type usageTailParser struct {
	dialect usageDialect
	onUsage func(usageObservation)
	fired   bool
}

func newUsageTailParser(dialect usageDialect, onUsage func(usageObservation)) *usageTailParser {
	return &usageTailParser{dialect: dialect, onUsage: onUsage}
}

// record classifies one complete response line — terminator and trailing CR
// already stripped — and reports whether it is a strippable terminal usage
// event. The decision is dialect-specific:
//
//   - OpenAI-compat on an injectable profile: a data event whose JSON carries
//     a non-null usage object and an empty choices array is the trailing
//     event's shape, and the only shape this filter removes. A chunk that
//     carries usage alongside real choices (Ollama's OpenAI layer populates
//     usage in its final content chunk) is observed but never stripped —
//     removing it would drop content.
//   - Ollama-native: the done:true record's prompt_eval_count/eval_count are
//     observed; nothing native is ever strippable. The classifier hands this
//     dialect only to streaming requests (ruling R2A-6), so a done:true
//     record reaching the parser here is one from a stream whose timing the
//     estimator can trust.
//   - Everything else (Anthropic routes, LM Studio, unclassified paths):
//     never parsed, never fired.
func (t *usageTailParser) record(line []byte) bool {
	switch t.dialect {
	case usageDialectInjectOpenAI:
		return t.recordOpenAI(line)
	case usageDialectObserveNative:
		t.recordNative(line)
		return false
	}
	return false
}

func (t *usageTailParser) recordOpenAI(line []byte) bool {
	payload, ok := sseDataPayload(line)
	if !ok {
		return false
	}
	var chunk openAIUsageChunk
	if err := json.Unmarshal(payload, &chunk); err != nil {
		return false
	}
	if chunk.Usage == nil {
		// Content chunks carry "usage":null until the terminal event.
		return false
	}
	strippable := chunk.Choices != nil && len(*chunk.Choices) == 0
	if chunk.Usage.PromptTokens != nil && chunk.Usage.CompletionTokens != nil {
		var cached *int
		if chunk.Usage.PromptTokensDetails != nil {
			cached = chunk.Usage.PromptTokensDetails.CachedTokens
		}
		t.fire(usageObservation{
			PromptTokens:     *chunk.Usage.PromptTokens,
			CompletionTokens: *chunk.Usage.CompletionTokens,
			CachedTokens:     cached,
		})
	}
	return strippable
}

func (t *usageTailParser) recordNative(line []byte) {
	if len(line) == 0 || line[0] != '{' {
		return
	}
	var rec ollamaUsageRecord
	if err := json.Unmarshal(line, &rec); err != nil {
		return
	}
	if !rec.Done || rec.PromptEvalCount == nil || rec.EvalCount == nil {
		// The counts ride the terminal record; a done record without them
		// states nothing, and absent is not zero.
		return
	}
	t.fire(usageObservation{
		PromptTokens:     *rec.PromptEvalCount,
		CompletionTokens: *rec.EvalCount,
	})
}

func (t *usageTailParser) fire(u usageObservation) {
	if t.fired || t.onUsage == nil {
		return
	}
	t.fired = true
	t.onUsage(u)
}

// openAIUsageChunk is the subset of a streaming chat-completion chunk the
// filter reads. Choices is a pointer to a slice so an absent "choices" and an
// empty one stay distinct: only the empty array is the trailing event's shape.
type openAIUsageChunk struct {
	Choices *[]json.RawMessage `json:"choices"`
	Usage   *openAIUsage       `json:"usage"`
}

type openAIUsage struct {
	PromptTokens        *int              `json:"prompt_tokens"`
	CompletionTokens    *int              `json:"completion_tokens"`
	PromptTokensDetails *openAICachedInfo `json:"prompt_tokens_details"`
}

type openAICachedInfo struct {
	CachedTokens *int `json:"cached_tokens"`
}

// ollamaUsageRecord is the subset of an Ollama-native record the filter reads.
type ollamaUsageRecord struct {
	Done            bool `json:"done"`
	PromptEvalCount *int `json:"prompt_eval_count"`
	EvalCount       *int `json:"eval_count"`
}

// sseDataPayload returns the payload of an SSE "data:" line, with the one
// optional leading space after the colon removed (the SSE wire format). Lines
// that are not data events — comments, event:/id: fields, blank keepalives —
// are not payloads.
func sseDataPayload(line []byte) ([]byte, bool) {
	const prefix = "data:"
	if !bytes.HasPrefix(line, []byte(prefix)) {
		return nil, false
	}
	payload := line[len(prefix):]
	if len(payload) > 0 && payload[0] == ' ' {
		payload = payload[1:]
	}
	return payload, true
}

// isDoneLine reports whether the line is the SSE stream's terminal
// "[DONE]" event — the marker that confirms a held usage event was trailing.
func isDoneLine(line []byte) bool {
	payload, ok := sseDataPayload(line)
	return ok && bytes.Equal(payload, []byte("[DONE]"))
}

// holdState is where the strip filter sits relative to a held terminal usage
// event.
type holdState int

const (
	holdNone holdState = iota
	// holdUsage: a strippable usage line is held; its blank separator has
	// not arrived yet.
	holdUsage
	// holdSep: the usage line and one blank separator are held; the next
	// event decides whether the held event was trailing.
	holdSep
)

// usageTail is the ReadCloser attached to an upstream response body inside
// ModifyResponse (ruling R2A-2): it feeds every byte to the usage-tail
// parser and, only for a stream PAIR injected (strip), holds the terminal
// usage event back so the client never sees it. Every other byte is
// forwarded exactly as the engine wrote it — the strip is an event-granular
// removal, never a reformat, so a client that did not ask for usage receives
// the pre-injection byte stream (Review-Focus-1).
//
// Wrapper order matters at the attach site: on a load-on-request engine the
// body ReverseProxy hands the copy is already bodyWithPeek wrapping
// modelResponseBody wrapping the engine's body. usageTail goes on the
// OUTSIDE of all of them — it is the last reader before the client writer —
// so EOF and Close still propagate down to modelResponseBody, which is what
// releases the model gate.
//
// Not goroutine-safe by design: ReverseProxy copies the body on a single
// goroutine.
type usageTail struct {
	rc     io.ReadCloser
	parser *usageTailParser
	strip  bool

	// buf is the per-response read scratch. It lives on the struct rather
	// than in Read because it escapes through the interface call (a fresh
	// 32 KiB allocation per Read would otherwise).
	buf [usageTailChunkBytes]byte

	out    []byte // bytes cleared to reach the client
	line   []byte // the current line, without its terminator
	held   []byte // bytes of a held terminal usage event (strip only)
	heldAt holdState
	broken bool // the line cap tripped: everything from here passes through
	err    error
	ended  bool
}

func (t *usageTail) Read(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	for {
		if len(t.out) > 0 {
			n := copy(p, t.out)
			t.out = t.out[n:]
			return n, nil
		}
		if t.ended {
			return 0, io.EOF
		}
		if t.err != nil {
			return 0, t.err
		}
		n, err := t.rc.Read(t.buf[:])
		if n > 0 {
			t.consume(t.buf[:n])
		}
		if err != nil {
			t.err = err
			if stderrors.Is(err, io.EOF) {
				t.finish()
				t.ended = true
			}
		}
	}
}

func (t *usageTail) Close() error { return t.rc.Close() }

// consume folds newly read bytes into the line buffer and handles every
// completed line.
func (t *usageTail) consume(chunk []byte) {
	if t.broken {
		t.out = append(t.out, chunk...)
		return
	}
	t.line = append(t.line, chunk...)
	for {
		i := bytes.IndexByte(t.line, '\n')
		if i < 0 {
			if len(t.line) > maxUsageLineBytes {
				t.giveUp()
			}
			return
		}
		raw := t.line[:i]
		t.line = t.line[i+1:]
		t.handleLine(raw)
	}
}

// handleLine classifies one complete line (without its terminator) and
// decides its fate: forward it, or — in a strip-enabled stream — hold a
// strippable terminal usage event until the next event confirms it was
// trailing.
func (t *usageTail) handleLine(raw []byte) {
	classified := raw
	if n := len(classified); n > 0 && classified[n-1] == '\r' {
		classified = classified[:n-1]
	}
	strippable := t.parser.record(classified)

	switch t.heldAt {
	case holdNone:
		if t.strip && strippable {
			t.heldAt = holdUsage
			t.held = append(t.held, raw...)
			t.held = append(t.held, '\n')
			return
		}
		t.emit(raw)
	case holdUsage:
		if len(classified) == 0 {
			// The event's blank separator: keep the whole event held, with
			// its original bytes (a CRLF separator stays CRLF).
			t.heldAt = holdSep
			t.held = append(t.held, raw...)
			t.held = append(t.held, '\n')
			return
		}
		if isDoneLine(classified) {
			// Confirmed trailing without a separator: drop the event.
			t.held = nil
			t.heldAt = holdNone
			t.emit(raw)
			return
		}
		t.releaseHeld()
		t.emit(raw)
	case holdSep:
		if isDoneLine(classified) {
			// The terminal shape: usage event, blank line, [DONE]. The
			// client's stream is everything except the held event.
			t.held = nil
			t.heldAt = holdNone
			t.emit(raw)
			return
		}
		// Anything else means the held event was not the trailing one —
		// forward it as-is and stop holding anything further.
		t.releaseHeld()
		t.emit(raw)
	}
}

// releaseHeld forwards the held bytes and disables further holding: the
// stream did not have the shape the strip rule promises, and guessing again
// would risk eating bytes the client needs.
func (t *usageTail) releaseHeld() {
	t.strip = false
	t.heldAt = holdNone
	t.out = append(t.out, t.held...)
	t.held = nil
}

// giveUp abandons filtering mid-stream: everything held or buffered is
// forwarded as-is and every later byte passes through untouched. The client
// then sees the engine's stream verbatim — usage chunk included — which is
// the honest degradation for a stream the filter can no longer classify.
func (t *usageTail) giveUp() {
	t.broken = true
	t.strip = false
	t.out = append(t.out, t.held...)
	t.out = append(t.out, t.line...)
	t.held = nil
	t.line = nil
	t.heldAt = holdNone
}

// finish handles end-of-stream: a held usage event at EOF is trailing by
// definition and is dropped (strip only); an unterminated final line is
// forwarded as-is — it is stream bytes, and without its terminator the
// filter cannot classify it.
func (t *usageTail) finish() {
	if t.strip {
		t.held = nil
	} else {
		t.out = append(t.out, t.held...)
	}
	t.held = nil
	t.heldAt = holdNone
	t.out = append(t.out, t.line...)
	t.line = nil
}

// emit appends one line, exactly as the engine wrote it, plus its LF
// terminator.
func (t *usageTail) emit(raw []byte) {
	t.out = append(t.out, raw...)
	t.out = append(t.out, '\n')
}
