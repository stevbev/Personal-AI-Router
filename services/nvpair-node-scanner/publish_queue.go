// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"sync"
	"time"
)

// publishItem is one queued stdio fan-out: the notification writes that carry
// a changed directory out to the broker. key is its coalescing identity and
// write performs the frames; publishQueue.mu guards the slice until the drain
// dequeues the item, after which the drain owns it alone.
type publishItem struct {
	key   string
	write func()
}

// publishQueue carries directory publications to a single drain goroutine so
// peerMu never spans a child write (OBL-20): a slow or stuck broker pipe
// parks the drain, and every other peerMu operation — heartbeat handling,
// candidate updates, the next sample's directory mutation — proceeds while
// the write is parked.
//
// The handoff is a slice plus a cap-1 wake channel, not a channel of items.
// A channel the producer must send on either blocks the sender — and every
// sender holds peerMu, so a full channel would park publication behind the
// very lock this queue exists to free — or drops the item, losing a
// notification. The wake channel is modelsWake's exact shape (one buffered
// token, non-blocking send): a token already pending is enough to make the
// drain re-examine the slice, so tokens coalesce and the producer never
// waits. The pending map is the publish-if-not-pending set: a publication
// whose key is already queued replaces the queued payload in place, last
// publish wins.
//
// Ordering: the slice is one global FIFO whose append order is peerMu order.
// A single global FIFO preserves every per-source ordering as a subsequence,
// so the publication sources — candidate announcements, peer-info samples,
// browse/trust/expiry removals, self-node publications, and models-sweep
// updates — keep their relative order without needing separate queues.
// Coalescing never reorders what survives: a replacement keeps the position of
// the item it superseded, and an item the drain has already dequeued is never
// superseded (the dequeue and the pending-set removal are one locked step), so
// at most one payload per key is ever unwritten and it is the newest one.
// publicationKey pairs the method with the record or host, so a removal never
// coalesces with a rediscovery or update of the same record — those must all
// reach the wire, in order.
//
// Shutdown is drain-with-timeout: Stop asks the drain to flush what is queued
// and exit; publications enqueued after Stop are dropped. The daemon joins Done
// under shutdownJoinTimeout, so a healthy consumer still gets the last queued
// frames while a stuck pipe only costs the bounded join — never a hung worker
// exit, which is the exact failure this queue exists to remove. Anything not
// delivered is recovered by the broker on the scanner's next start, which
// republishes the whole directory.
type publishQueue struct {
	mu sync.Mutex
	// order is the FIFO handoff; the drain writes it front to back.
	order []*publishItem
	// pending maps each coalescing key to its still-queued item. Empty-key
	// items — facts no later publication can restate — never enter it.
	pending map[string]*publishItem
	// writing is true from the moment an item is dequeued until its frames
	// are written, so a waiter can tell "nothing queued" from "nothing
	// queued AND nothing in flight". Only the drain sets it.
	writing bool
	// stopped is set by Stop: once true, enqueue drops instead of queueing,
	// so the final flush is bounded by what was queued before Stop.
	stopped bool
	// wakeCh carries one pending token, modelsWake's shape; stopCh ends the
	// drain after a final flush; doneCh closes once that flush is finished.
	wakeCh   chan struct{}
	stopCh   chan struct{}
	doneCh   chan struct{}
	stopOnce sync.Once
}

func newPublishQueue() *publishQueue {
	q := &publishQueue{
		wakeCh: make(chan struct{}, 1),
		stopCh: make(chan struct{}),
		doneCh: make(chan struct{}),
	}
	go q.drain()
	return q
}

// enqueue queues write, or replaces the payload of the still-queued item
// with the same non-empty key (last publish wins, modelsWake's coalescing
// shape: the newest sample for a host makes a queued older one worthless).
// An empty key never coalesces. Enqueue never blocks: the wake send is
// non-blocking, and a replaced item is already queued. After Stop it drops.
func (q *publishQueue) enqueue(key string, write func()) {
	q.mu.Lock()
	if q.stopped {
		q.mu.Unlock()
		return
	}
	if key != "" {
		if queued, ok := q.pending[key]; ok {
			queued.write = write
			q.mu.Unlock()
			q.wake()
			return
		}
	}
	item := &publishItem{key: key, write: write}
	q.order = append(q.order, item)
	if key != "" {
		if q.pending == nil {
			q.pending = make(map[string]*publishItem)
		}
		q.pending[key] = item
	}
	q.mu.Unlock()
	q.wake()
}

// wake hands the drain one coalescing token. A token already pending is
// enough to make it re-examine the slice, so this never blocks and never
// grows: the channel holds at most one token.
func (q *publishQueue) wake() {
	select {
	case q.wakeCh <- struct{}{}:
	default:
	}
}

// drain writes queued publications until stop, then flushes what remains and
// reports done. The stdio write runs with no queue lock held, so a parked
// broker pipe parks only this goroutine.
func (q *publishQueue) drain() {
	for {
		select {
		case <-q.stopCh:
			q.flush()
			close(q.doneCh)
			return
		case <-q.wakeCh:
			q.flush()
		}
	}
}

// flush writes every currently queued publication, front to back. An item
// enqueued during the flush is written too if it lands before the queue is
// observed empty; one that lands after is left queued for the next wake — or
// dropped if stop already fired, which is the documented shutdown semantics.
func (q *publishQueue) flush() {
	for {
		q.mu.Lock()
		if len(q.order) == 0 {
			q.writing = false
			q.mu.Unlock()
			return
		}
		item := q.order[0]
		q.order = q.order[1:]
		if item.key != "" {
			delete(q.pending, item.key)
		}
		write := item.write
		q.writing = true
		q.mu.Unlock()
		write()
	}
}

// idle reports whether every publication enqueued so far has been written:
// nothing queued and nothing in flight. It is the drain-completion signal
// tests wait on; production shutdown joins Done instead. Callers must not
// enqueue concurrently with the wait they build on — a test calls it after
// the calls that publish have returned.
func (q *publishQueue) idle() bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.order) == 0 && !q.writing
}

// waitIdle blocks until every publication enqueued so far has been written,
// or ctx is done (returning false). It is the drain-completion signal tests
// wait on so they can read codec output after a call that now only enqueues.
// Production shutdown joins Done instead.
func (q *publishQueue) waitIdle(ctx context.Context) bool {
	for {
		if q.idle() {
			return true
		}
		select {
		case <-ctx.Done():
			return false
		case <-time.After(time.Millisecond):
		}
	}
}

// Stop asks the drain to flush what is queued and exit, and marks the queue
// stopped so later enqueue calls drop. The daemon joins Done under a bounded
// timeout; a stuck pipe then costs only that join, and undelivered
// publications are republished on the scanner's next start. Safe to call more
// than once.
func (q *publishQueue) Stop() {
	q.stopOnce.Do(func() {
		q.mu.Lock()
		q.stopped = true
		q.mu.Unlock()
		close(q.stopCh)
	})
}

// Done returns a channel closed once the drain has finished its final flush.
func (q *publishQueue) Done() <-chan struct{} {
	return q.doneCh
}
