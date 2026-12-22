//! `StreamingLLM` attention-sink ring buffer with cache-slot RoPE position remapping.
//!
//! Pins the initial `n_sink` tokens (4..=16) plus a fixed circular recent window so
//! infinite-length sessions stay bounded in RAM/VRAM without radix-root leaks.

/// Metadata for a single logical token held in the bounded sink+ring KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SinkSlot {
    pub logical_pos: usize,
    pub cache_slot: usize,
    pub token_id: u32,
    pub pinned_radix: bool,
}

#[derive(Debug, Clone)]
pub struct StreamingKvSink {
    n_sink: usize,
    recent_cap: usize,
    sinks: Vec<SinkSlot>,
    recent: Vec<SinkSlot>,
    next_recent_write: usize,
    total_seen: usize,
}

impl StreamingKvSink {
    pub fn new(n_sink: usize, recent_cap: usize) -> Self {
        let clamped_sink = n_sink.clamp(4, 16);
        let cap = recent_cap.max(16);
        Self {
            n_sink: clamped_sink,
            recent_cap: cap,
            sinks: Vec::with_capacity(clamped_sink),
            recent: Vec::with_capacity(cap),
            next_recent_write: 0,
            total_seen: 0,
        }
    }

    pub fn push(&mut self, token_id: u32, pinned_radix: bool) -> SinkSlot {
        let logical_pos = self.total_seen;
        self.total_seen += 1;

        if self.sinks.len() < self.n_sink {
            let slot = SinkSlot {
                logical_pos,
                cache_slot: self.sinks.len(),
                token_id,
                pinned_radix,
            };
            self.sinks.push(slot);
            return slot;
        }

        if self.recent.len() < self.recent_cap {
            let cache_slot = self.n_sink + self.recent.len();
            let slot = SinkSlot {
                logical_pos,
                cache_slot,
                token_id,
                pinned_radix: false,
            };
            self.recent.push(slot);
            return slot;
        }

        // Circular overwrite in the recent window; never touches pinned sink/radix slots.
        let idx = self.next_recent_write % self.recent_cap;
        self.next_recent_write = (self.next_recent_write + 1) % self.recent_cap;
        let slot = SinkSlot {
            logical_pos,
            cache_slot: self.n_sink + idx,
            token_id,
            pinned_radix: false,
        };
        self.recent[idx] = slot;
        slot
    }

    /// Returns active slots ordered sequentially with their **contiguous RoPE position index**
    /// (`0..active_len`), preventing RoPE phase collapse past `max_seq`.
    pub fn ordered_rope_positions(&self) -> Vec<(SinkSlot, usize)> {
        let mut out = Vec::with_capacity(self.sinks.len() + self.recent.len());
        for (i, &s) in self.sinks.iter().enumerate() {
            out.push((s, i));
        }
        let recent_len = self.recent.len();
        if recent_len > 0 {
            let start = if recent_len < self.recent_cap {
                0
            } else {
                self.next_recent_write % self.recent_cap
            };
            for offset in 0..recent_len {
                let s = self.recent[(start + offset) % recent_len];
                out.push((s, self.sinks.len() + offset));
            }
        }
        out
    }

    pub fn active_len(&self) -> usize {
        self.sinks.len() + self.recent.len()
    }

    pub fn capacity(&self) -> usize {
        self.n_sink + self.recent_cap
    }

    pub fn sinks(&self) -> &[SinkSlot] {
        &self.sinks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_streaming_sink_stability_past_max_seq() {
        let mut kv = StreamingKvSink::new(4, 32);
        for tok in 0..500u32 {
            kv.push(tok, tok < 4);
        }
        assert_eq!(kv.active_len(), 36);
        assert_eq!(kv.capacity(), 36);
        assert!(kv.sinks().iter().all(|s| s.pinned_radix));
        assert_eq!(
            kv.sinks().iter().map(|s| s.token_id).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );

        let ordered = kv.ordered_rope_positions();
        assert_eq!(ordered.len(), 36);
        for (expected_rope_pos, &(_, rope_pos)) in ordered.iter().enumerate() {
            assert_eq!(rope_pos, expected_rope_pos);
        }
        assert_eq!(ordered.last().expect("last").0.token_id, 499);
    }
}
