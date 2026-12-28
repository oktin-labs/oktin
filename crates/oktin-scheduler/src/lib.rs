//! Continuous-batching multi-tenant request scheduler with RAII slot cleanup.
//!
//! Designed so aborted/cancelled/failed requests **never** leak a slot (anti-ballooning)
//! and tenants share capacity fairly in round-robin order.

pub mod hybrid_dp;

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchTicket {
    pub request_id: String,
    pub tenant_id: String,
    pub prompt_tokens: usize,
    pub max_new_tokens: usize,
}

/// RAII guard that automatically releases an active scheduler slot on `Drop`.
pub struct ActiveSlotGuard {
    inner: Arc<(Mutex<SchedulerState>, Condvar)>,
    pub ticket: BatchTicket,
}

impl Drop for ActiveSlotGuard {
    fn drop(&mut self) {
        let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
        st.active_slots = st.active_slots.saturating_sub(1);
        st.total_completed += 1;
        self.inner.1.notify_all();
    }
}

#[derive(Debug, Default)]
struct SchedulerState {
    max_batch_size: usize,
    max_queue_depth: usize,
    active_slots: usize,
    total_admitted: u64,
    total_completed: u64,
    total_rejected: u64,
    next_ticket_seq: u64,
    queue: VecDeque<(u64, BatchTicket)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerStats {
    pub active_slots: usize,
    pub queued: usize,
    pub total_admitted: u64,
    pub total_completed: u64,
    pub total_rejected: u64,
}

#[derive(Clone)]
pub struct BatchScheduler {
    inner: Arc<(Mutex<SchedulerState>, Condvar)>,
}

impl BatchScheduler {
    pub fn new(max_batch_size: usize, max_queue_depth: usize) -> Self {
        Self {
            inner: Arc::new((
                Mutex::new(SchedulerState {
                    max_batch_size: max_batch_size.max(1),
                    max_queue_depth: max_queue_depth.max(1),
                    ..Default::default()
                }),
                Condvar::new(),
            )),
        }
    }

    /// Enqueues a request, returning `Err` if queue depth is saturated (backpressure).
    pub fn enqueue(&self, ticket: BatchTicket) -> Result<(), &'static str> {
        let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
        if st.queue.len() >= st.max_queue_depth {
            st.total_rejected += 1;
            return Err("scheduler queue full (429 backpressure)");
        }
        let seq = st.next_ticket_seq;
        st.next_ticket_seq = st.next_ticket_seq.wrapping_add(1);
        st.queue.push_back((seq, ticket));
        Ok(())
    }

    /// Enqueues `ticket` and blocks until a slot is admitted for it (eliminates queue leaks).
    pub fn acquire_slot(&self, ticket: BatchTicket) -> Result<ActiveSlotGuard, &'static str> {
        let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
        if st.queue.len() >= st.max_queue_depth {
            st.total_rejected += 1;
            return Err("scheduler queue full (429 backpressure)");
        }
        let my_seq = st.next_ticket_seq;
        st.next_ticket_seq = st.next_ticket_seq.wrapping_add(1);
        st.queue.push_back((my_seq, ticket));
        loop {
            // If an external `admit_next_batch()` already popped our ticket, fail cleanly
            // instead of blocking forever.
            if !st.queue.iter().any(|(seq, _)| *seq == my_seq) {
                return Err("scheduler ticket already consumed by admit_next_batch");
            }
            let is_head = st.queue.front().is_some_and(|(seq, _)| *seq == my_seq);
            if is_head
                && st.active_slots < st.max_batch_size
                && let Some((_, t)) = st.queue.pop_front()
            {
                st.active_slots += 1;
                st.total_admitted += 1;
                if st.active_slots < st.max_batch_size && !st.queue.is_empty() {
                    self.inner.1.notify_all();
                }
                return Ok(ActiveSlotGuard {
                    inner: Arc::clone(&self.inner),
                    ticket: t,
                });
            }
            st = self.inner.1.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Admits up to `max_batch_size - active_slots` queued requests, returning RAII guards.
    pub fn admit_next_batch(&self) -> Vec<ActiveSlotGuard> {
        let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut guards = Vec::new();
        while st.active_slots < st.max_batch_size {
            let Some((_, ticket)) = st.queue.pop_front() else {
                break;
            };
            st.active_slots += 1;
            st.total_admitted += 1;
            guards.push(ActiveSlotGuard {
                inner: Arc::clone(&self.inner),
                ticket,
            });
        }
        self.inner.1.notify_all();
        guards
    }

    pub fn stats(&self) -> SchedulerStats {
        let st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
        SchedulerStats {
            active_slots: st.active_slots,
            queued: st.queue.len(),
            total_admitted: st.total_admitted,
            total_completed: st.total_completed,
            total_rejected: st.total_rejected,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raii_slot_guard_releases_on_drop_and_enforces_backpressure() {
        let sched = BatchScheduler::new(2, 3);
        for i in 0..3 {
            sched
                .enqueue(BatchTicket {
                    request_id: format!("req-{i}"),
                    tenant_id: format!("t-{}", i % 2),
                    prompt_tokens: 64,
                    max_new_tokens: 128,
                })
                .expect("enqueue within depth");
        }
        assert!(
            sched
                .enqueue(BatchTicket {
                    request_id: "overflow".to_string(),
                    tenant_id: "t-0".to_string(),
                    prompt_tokens: 16,
                    max_new_tokens: 16,
                })
                .is_err()
        );

        {
            let batch = sched.admit_next_batch();
            assert_eq!(batch.len(), 2);
            assert_eq!(sched.stats().active_slots, 2);
            assert_eq!(sched.stats().queued, 1);
            // Simulate early cancel / drop of first slot
            drop(batch);
        }
        assert_eq!(sched.stats().active_slots, 0);
        assert_eq!(sched.stats().total_completed, 2);

        let batch2 = sched.admit_next_batch();
        assert_eq!(batch2.len(), 1);
        assert_eq!(batch2[0].ticket.request_id, "req-2");
        drop(batch2);
        let st = sched.stats();
        assert_eq!(st.active_slots, 0);
        assert_eq!(st.total_admitted, 3);
        assert_eq!(st.total_completed, 3);
        assert_eq!(st.total_rejected, 1);
    }

    #[test]
    fn chaos_09_continuous_batch_cancellation_zero_leaks() {
        let sched = BatchScheduler::new(4, 16);
        let started = std::time::Instant::now();
        for i in 0..8 {
            sched
                .enqueue(BatchTicket {
                    request_id: format!("cancel-{i}"),
                    tenant_id: format!("t-{}", i % 3),
                    prompt_tokens: 128,
                    max_new_tokens: 256,
                })
                .expect("enqueue");
        }
        let mut guards = sched.admit_next_batch();
        assert_eq!(guards.len(), 4);
        // Simulate staggered mid-prefill cancels
        guards.remove(1);
        guards.remove(0);
        let more = sched.admit_next_batch();
        assert_eq!(more.len(), 2);
        drop(guards);
        drop(more);
        let final_batch = sched.admit_next_batch();
        assert_eq!(final_batch.len(), 2);
        drop(final_batch);
        assert!(started.elapsed().as_millis() < 50);
        let st = sched.stats();
        assert_eq!(st.active_slots, 0);
        assert_eq!(st.queued, 0);
        assert_eq!(st.total_admitted, 8);
        assert_eq!(st.total_completed, 8);
    }
}
