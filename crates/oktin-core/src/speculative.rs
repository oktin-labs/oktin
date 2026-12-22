//! Exact speculative decoding coordinator (e.g. Qwen2.5-0.5B draft + Qwen2.5-3B target).
//!
//! Guarantees exact target-model greedy parity: every drafted token is verified against the
//! target model and the first mismatch is immediately replaced with the target's token.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeConfig {
    /// Number of tokens proposed by the draft model per verify round (typically 4..=6).
    pub draft_k: usize,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self { draft_k: 4 }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpeculativeStats {
    pub rounds: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub emitted: usize,
}

impl SpeculativeStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    pub fn avg_tokens_per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.emitted as f64 / self.rounds as f64
        }
    }
}

/// Verifies `draft_tokens` sequentially against `verify_next(prev_token)` (the target model's
/// exact greedy next token given the context up to and including `prev_token`).
///
/// Returns the exact sequence of tokens guaranteed to match autoregressive target decoding.
pub fn verify_greedy_round<F>(
    last_confirmed_token: u32,
    draft_tokens: &[u32],
    mut verify_next: F,
    stats: &mut SpeculativeStats,
) -> Vec<u32>
where
    F: FnMut(u32) -> u32,
{
    stats.rounds += 1;
    stats.proposed += draft_tokens.len();

    let mut out = Vec::with_capacity(draft_tokens.len() + 1);
    let mut prev = last_confirmed_token;

    for &d_tok in draft_tokens {
        let t_tok = verify_next(prev);
        if t_tok == d_tok {
            stats.accepted += 1;
            out.push(t_tok);
            prev = t_tok;
        } else {
            // Exact target correction: discard remaining draft tokens.
            out.push(t_tok);
            stats.emitted += out.len();
            return out;
        }
    }

    // All draft tokens accepted — sample one bonus token from the target model!
    let bonus = verify_next(prev);
    out.push(bonus);
    stats.emitted += out.len();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_speculative_greedy_exact_target_parity() {
        // Target sequence: 1 -> 2 -> 3 -> 4 -> 5 -> 6
        let target_step = |prev: u32| prev + 1;

        // 1) All 4 drafted tokens match -> 4 accepted + 1 bonus = 5 tokens emitted
        let mut stats = SpeculativeStats::default();
        let out = verify_greedy_round(1, &[2, 3, 4, 5], target_step, &mut stats);
        assert_eq!(out, vec![2, 3, 4, 5, 6]);
        assert_eq!(stats.accepted, 4);
        assert_eq!(stats.emitted, 5);
        assert!((stats.acceptance_rate() - 1.0).abs() < 1e-9);

        // 2) Partial match: draft diverges on 3rd token -> exact correction emitted, rest dropped
        let mut stats2 = SpeculativeStats::default();
        let out2 = verify_greedy_round(1, &[2, 3, 99, 100], target_step, &mut stats2);
        assert_eq!(out2, vec![2, 3, 4]);
        assert_eq!(stats2.accepted, 2);
        assert_eq!(stats2.emitted, 3);
        assert!((stats2.acceptance_rate() - 0.5).abs() < 1e-9);

        // 3) Zero match: first token diverges -> exact target token emitted
        let mut stats3 = SpeculativeStats::default();
        let out3 = verify_greedy_round(1, &[42, 43, 44], target_step, &mut stats3);
        assert_eq!(out3, vec![2]);
        assert_eq!(stats3.accepted, 0);
        assert_eq!(stats3.emitted, 1);
        assert_eq!(stats3.acceptance_rate(), 0.0);
    }
}
