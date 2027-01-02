//! Bounded, per-request detection of sustained periodic output tokens.
const WINDOW: usize = 64;
const MIN_TOKENS: usize = 32;
const MIN_REPETITIONS: usize = 4;
const MAX_PERIOD: usize = 16;

pub(crate) struct TokenLoopGuard {
    enabled: bool,
    tokens: [u32; WINDOW],
    len: usize,
    observed: usize,
    stopped: bool,
}

impl TokenLoopGuard {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            tokens: [0; WINDOW],
            len: 0,
            observed: 0,
            stopped: false,
        }
    }

    pub(crate) fn observe(&mut self, token: u32) -> bool {
        if !self.enabled {
            return false;
        }
        self.observed = self.observed.saturating_add(1);
        if self.len == WINDOW {
            self.tokens.copy_within(1.., 0);
            self.len -= 1;
        }
        self.tokens[self.len] = token;
        self.len += 1;
        for period in 1..=MAX_PERIOD {
            let repeats = MIN_REPETITIONS.max(MIN_TOKENS.div_ceil(period));
            let span = repeats * period;
            if span <= self.len
                && (self.len - span + period..self.len)
                    .all(|i| self.tokens[i] == self.tokens[i - period])
            {
                self.stopped = true;
                break;
            }
        }
        self.stopped
    }

    pub(crate) fn tripped(&self) -> bool {
        self.stopped
    }
    pub(crate) fn observed(&self) -> usize {
        self.observed
    }
}

impl Drop for TokenLoopGuard {
    fn drop(&mut self) {
        oktin_protocol::zeroize_u32(&mut self.tokens);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_guard_never_stops() {
        let mut guard = TokenLoopGuard::new(false);
        assert!((0..256).all(|_| !guard.observe(42)));
        assert!(!guard.tripped());
    }

    #[test]
    fn stops_only_after_sustained_periodic_output() {
        let mut guard = TokenLoopGuard::new(true);
        for i in 0..31 {
            assert!(!guard.observe([1, 2, 3, 4][i % 4]));
        }
        assert!(guard.observe(4));
        assert!(guard.tripped());
    }

    #[test]
    fn longest_supported_cycle_requires_four_full_repetitions() {
        let mut guard = TokenLoopGuard::new(true);
        for i in 0..63 {
            assert!(!guard.observe(i % 16));
        }
        assert!(guard.observe(15));
        let mut longer = TokenLoopGuard::new(true);
        for i in 0..160 {
            assert!(!longer.observe(i % 17));
        }
    }

    #[test]
    fn counts_emitted_tokens_and_evicts_old_history() {
        let mut zeros = TokenLoopGuard::new(true);
        assert_eq!(zeros.observed(), 0);
        for i in 0..31 {
            assert!(!zeros.observe(0));
            assert_eq!(zeros.observed(), i + 1);
        }
        assert!(zeros.observe(0));
        assert_eq!(zeros.observed(), 32);
        let mut rolling = TokenLoopGuard::new(true);
        for i in 0..64 {
            assert!(!rolling.observe(i));
        }
        for _ in 0..31 {
            assert!(!rolling.observe(999));
        }
        assert!(rolling.observe(999));
        assert_eq!(rolling.observed(), 96);
    }

    #[test]
    fn changes_and_interleaved_requests_do_not_trip() {
        let mut left = TokenLoopGuard::new(true);
        let mut right = TokenLoopGuard::new(true);
        for i in 0..200 {
            assert!(!left.observe(i));
            assert!(!right.observe(i + 1000));
        }
        let mut almost = TokenLoopGuard::new(true);
        for i in 0..100 {
            assert!(!almost.observe(if i % 7 == 0 {
                i as u32 + 100
            } else {
                (i % 2) as u32
            }));
        }
    }
}
