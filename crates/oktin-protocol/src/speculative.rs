/// A process startup choice. Absence preserves legacy configuration, including
/// the distinction between an explicit opt-out and no preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculativeMode {
    Off,
    Ngram,
    Draft,
    Mtp,
    Dflash2,
}

impl SpeculativeMode {
    pub const ENV: &'static str = "OKTIN_SPECULATIVE";

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ngram => "ngram",
            Self::Draft => "draft",
            Self::Mtp => "mtp",
            Self::Dflash2 => "dflash2",
        }
    }

    /// Scan startup arguments, skipping values such as a literal system prompt.
    /// An explicit CLI value wins even when the environment value is invalid.
    pub fn resolve(
        args: &[String],
        env: Option<&str>,
        value_flags: &[&str],
    ) -> Result<Option<Self>, &'static str> {
        let mut cli = None;
        let mut args = args.iter().map(String::as_str);
        while let Some(arg) = args.next() {
            let raw = match arg {
                "--" => break,
                "--speculative" => args.next().ok_or("missing --speculative mode")?,
                _ if value_flags.contains(&arg) => {
                    args.next();
                    continue;
                }
                _ => match arg.strip_prefix("--speculative=") {
                    Some(raw) => raw,
                    None => continue,
                },
            };
            if cli.replace(raw).is_some() {
                return Err("duplicate --speculative mode");
            }
        }
        let Some(raw) = cli.or(env) else {
            return Ok(None);
        };
        let modes = [
            Self::Off,
            Self::Ngram,
            Self::Draft,
            Self::Mtp,
            Self::Dflash2,
        ];
        modes.into_iter().find(|mode| mode.as_str() == raw)
            .map(Some)
            .ok_or("expected --speculative or OKTIN_SPECULATIVE to be off, ngram, draft, mtp or dflash2")
    }
}

/// Lookahead policy shared by CPU and CUDA generation paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeOptions {
    pub draft_k: usize,
    pub adaptive: bool,
}

impl SpeculativeOptions {
    pub fn fixed(draft_k: usize) -> Self {
        Self {
            draft_k,
            adaptive: false,
        }
    }
}

/// Per-request throughput controller for exact speculative decoding.
///
/// `k = 0` is ordinary one-token decoding. The caller measures model/proposal
/// work, excluding streaming callbacks, and records only completed rounds.
/// The lookahead is capped at eight and adaptation never changes verification.
#[derive(Debug, Clone)]
pub struct AdaptiveSpeculation {
    max_k: usize,
    samples: [ThroughputSamples; 9],
    rounds: usize,
    cursor: usize,
    pause_left: usize,
    backoff: u32,
    losses: u8,
}

#[derive(Debug, Clone, Copy, Default)]
struct ThroughputSamples {
    values: [f64; 3],
    count: usize,
    next: usize,
}

impl ThroughputSamples {
    fn add(&mut self, value: f64) {
        self.values[self.next] = value;
        self.next = (self.next + 1) % self.values.len();
        self.count = (self.count + 1).min(self.values.len());
    }

    fn estimate(&self) -> f64 {
        match self.count {
            0 => 0.0,
            1 => self.values[0],
            2 => self.values[0].min(self.values[1]),
            _ => {
                let [a, b, c] = self.values;
                a.min(b).max(a.max(b).min(c))
            }
        }
    }
}

impl AdaptiveSpeculation {
    pub fn new(max_k: usize) -> Self {
        Self {
            max_k: max_k.clamp(1, 8),
            samples: [ThroughputSamples::default(); 9],
            rounds: 0,
            cursor: 1,
            pause_left: 0,
            backoff: 0,
            losses: 0,
        }
    }

    /// Select baseline, a bounded exploratory lookahead, or the best observed K.
    pub fn next_k(&mut self) -> usize {
        if self.samples[0].count < 3 {
            return 0;
        }
        if self.pause_left > 0 {
            self.pause_left -= 1;
            return 0;
        }
        if self.rounds.is_multiple_of(16) {
            return 0;
        }
        if self.samples[1].count < 2 {
            return 1;
        }
        if self.samples[self.max_k].count < 2 {
            return self.max_k;
        }
        if self.rounds.is_multiple_of(8) {
            let choice = self.cursor;
            self.cursor = self.cursor % self.max_k + 1;
            return choice;
        }
        self.best_k()
    }

    fn best_k(&self) -> usize {
        let threshold = self.samples[0].estimate() * 1.05;
        (1..=self.max_k)
            .filter(|&k| self.samples[k].count >= 2 && self.samples[k].estimate() > threshold)
            .max_by(|&a, &b| {
                self.samples[a]
                    .estimate()
                    .total_cmp(&self.samples[b].estimate())
            })
            .unwrap_or(0)
    }

    /// Record a completed round. A speculative round commits accepted drafts
    /// plus one target token; a baseline round commits one target token.
    pub fn record(&mut self, k: usize, proposed: usize, accepted: usize, elapsed_ns: u64) {
        if k > self.max_k || proposed > k || accepted > proposed || elapsed_ns == 0 {
            return;
        }
        // A missing match or an EMA pause runs an ordinary target step.
        // Charging it to the requested lookahead biases the controller.
        let k = if proposed == 0 { 0 } else { k };
        let throughput = (accepted + 1) as f64 * 1_000_000_000.0 / elapsed_ns as f64;
        self.samples[k].add(throughput);
        self.rounds = self.rounds.saturating_add(1);
        if k > 0 && self.samples[0].count >= 3 && self.samples[k].count >= 2 {
            self.update_backoff(k);
        }
    }

    fn update_backoff(&mut self, k: usize) {
        if self.samples[k].estimate() < self.samples[0].estimate() * 0.9 && self.best_k() == 0 {
            self.losses = self.losses.saturating_add(1);
            if self.losses >= 2 {
                self.pause_left = 8usize << self.backoff.min(3);
                self.backoff = (self.backoff + 1).min(3);
                self.losses = 0;
            }
        } else {
            self.losses = 0;
            self.backoff = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SpeculativeMode as Mode;

    #[test]
    fn adaptive_policy_uses_measured_throughput_and_obeys_the_k_limit() {
        use super::AdaptiveSpeculation;
        let mut policy = AdaptiveSpeculation::new(8);
        let mut high_k = 0;
        let mut baseline = 0;
        for _ in 0..120 {
            let k = policy.next_k();
            assert!(k <= 8);
            if k == 0 {
                baseline += 1;
                policy.record(k, 0, 0, 1_000);
            } else {
                if k >= 4 {
                    high_k += 1;
                }
                // Larger verified batches yield more accepted tokens per unit of time.
                policy.record(k, k, k, 1_000 + k as u64 * 100);
            }
        }
        assert!(baseline >= 3, "baseline must be measured and refreshed");
        assert!(high_k > 30, "policy should favor faster measured lookahead");
    }

    #[test]
    fn adaptive_policy_bypasses_slow_drafts_but_periodically_retries() {
        use super::AdaptiveSpeculation;
        let mut policy = AdaptiveSpeculation::new(4);
        let mut zero_run = 0;
        let mut longest_zero_run = 0;
        let mut retries_after_pause = 0;
        for i in 0..160 {
            let k = policy.next_k();
            if k == 0 {
                zero_run += 1;
                longest_zero_run = longest_zero_run.max(zero_run);
                policy.record(0, 0, 0, 1_000);
            } else {
                if i > 50 {
                    retries_after_pause += 1;
                }
                zero_run = 0;
                policy.record(k, k, 0, 10_000);
            }
        }
        assert!(longest_zero_run >= 8, "slow drafts should back off");
        assert!(
            retries_after_pause > 0,
            "backoff must not permanently disable speculation"
        );
    }

    #[test]
    fn adaptive_policy_recovers_when_draft_quality_improves() {
        use super::AdaptiveSpeculation;
        let mut policy = AdaptiveSpeculation::new(4);
        let mut profitable_late = 0;
        for i in 0..400 {
            let k = policy.next_k();
            if k == 0 {
                policy.record(0, 0, 0, 1_000);
            } else if i < 120 {
                policy.record(k, k, 0, 8_000);
            } else {
                policy.record(k, k, k, 1_000 + k as u64 * 100);
                if i > 300 {
                    profitable_late += 1;
                }
            }
        }
        assert!(
            profitable_late > 40,
            "retries must recover when drafting becomes faster"
        );
    }

    #[test]
    fn adaptive_policy_completes_the_full_backoff_even_if_baseline_slows() {
        use super::AdaptiveSpeculation;
        let mut policy = AdaptiveSpeculation::new(1);
        for _ in 0..3 {
            policy.record(0, 0, 0, 1_000);
        }
        for _ in 0..3 {
            policy.record(1, 1, 0, 2_000);
        }
        // Refreshing a much slower baseline makes the previously poor draft
        // attractive, but the already scheduled eight-round pause still completes.
        for _ in 0..8 {
            assert_eq!(policy.next_k(), 0);
            policy.record(0, 0, 0, 100_000);
        }
        assert_eq!(policy.next_k(), 1);
    }

    #[test]
    fn empty_ngram_round_only_updates_the_baseline() {
        let mut policy = super::AdaptiveSpeculation::new(4);
        policy.record(4, 0, 0, 1000);
        assert_eq!(policy.samples[0].count, 1);
        assert_eq!(policy.samples[4].count, 0);
    }

    #[test]
    fn adaptive_policy_rejects_each_invalid_sample_independently() {
        use super::AdaptiveSpeculation;
        let mut policy = AdaptiveSpeculation::new(1);
        policy.record(2, 0, 0, 100);
        policy.record(0, 1, 0, 100);
        policy.record(1, 1, 2, 100);
        policy.record(0, 0, 0, 0);
        assert_eq!(policy.next_k(), 0);
        policy.record(0, 0, 0, 1);
        policy.record(0, 0, 0, 100);
        policy.record(0, 0, 0, 100);
        assert_eq!(policy.next_k(), 1);
    }

    #[test]
    fn adaptive_policy_ignores_invalid_measurements_and_clamps_configuration() {
        use super::AdaptiveSpeculation;
        let mut policy = AdaptiveSpeculation::new(99);
        assert_eq!(policy.next_k(), 0);
        policy.record(0, 0, 0, 0);
        assert_eq!(policy.next_k(), 0);
        for _ in 0..3 {
            policy.record(0, 0, 0, 1000);
        }
        for _ in 0..50 {
            let k = policy.next_k();
            assert!(k <= 8);
            policy.record(k, k, k, 1000);
        }
    }

    #[test]
    fn cli_overrides_environment_and_missing_is_distinct_from_off() {
        assert_eq!(Mode::resolve(&[], None, &[]), Ok(None));
        for mode in [
            Mode::Off,
            Mode::Ngram,
            Mode::Draft,
            Mode::Mtp,
            Mode::Dflash2,
        ] {
            let args = ["--speculative", mode.as_str()].map(String::from);
            assert_eq!(Mode::resolve(&args, Some("bad"), &[]), Ok(Some(mode)));
            assert_eq!(Mode::resolve(&[], Some(mode.as_str()), &[]), Ok(Some(mode)));
        }
        let args = [
            "--system",
            "--speculative",
            "--speculative=off",
            "--",
            "--speculative",
        ]
        .map(String::from);
        assert_eq!(
            Mode::resolve(&args, Some("draft"), &["--system"]),
            Ok(Some(Mode::Off))
        );
    }

    #[test]
    fn invalid_or_duplicate_explicit_values_do_not_fall_back() {
        for args in [
            vec!["--speculative"],
            vec!["--speculative="],
            vec!["--speculative", "--q4"],
            vec!["--speculative", "auto"],
            vec!["--speculative=off", "--speculative", "ngram"],
        ] {
            let args = args.into_iter().map(String::from).collect::<Vec<_>>();
            assert!(Mode::resolve(&args, Some("off"), &[]).is_err());
        }
        assert!(Mode::resolve(&[], Some("unknown"), &[]).is_err());
    }
}
