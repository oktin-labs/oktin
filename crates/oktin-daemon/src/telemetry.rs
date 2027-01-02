//! Process-local aggregate inference counters. No prompts, token IDs, or request IDs are retained.
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Default)]
pub(crate) struct InferenceTelemetry {
    completed: AtomicU64,
    prompt: AtomicU64,
    cached: AtomicU64,
    output: AtomicU64,
    ttft_samples: AtomicU64,
    ttft_us: AtomicU64,
    decode_tokens: AtomicU64,
    decode_us: AtomicU64,
    proposed: AtomicU64,
    accepted: AtomicU64,
}

/// IPC field names and Prometheus types, shared by the existing metrics command.
pub const INFERENCE_FIELDS: &[(&str, &str)] = &[
    ("inference_completed_requests", "counter"),
    ("inference_prompt_tokens", "counter"),
    ("inference_cached_tokens", "counter"),
    ("inference_cache_hit_ratio", "gauge"),
    ("inference_output_tokens", "counter"),
    ("inference_ttft_samples", "counter"),
    ("inference_ttft_us", "counter"),
    ("inference_decode_tokens", "counter"),
    ("inference_decode_us", "counter"),
    ("inference_decode_tokens_per_second", "gauge"),
    ("inference_speculative_proposed", "counter"),
    ("inference_speculative_accepted", "counter"),
    ("inference_speculative_acceptance_ratio", "gauge"),
    ("inference_active_requests", "gauge"),
    ("inference_queued_requests", "gauge"),
    ("inference_kv_blocks_occupied", "gauge"),
    ("inference_kv_blocks_total", "gauge"),
];

pub(crate) fn elapsed_us(started: std::time::Instant) -> u64 {
    started.elapsed().as_micros().min(u64::MAX as u128) as u64
}

pub(crate) fn snapshot(state: &crate::DaemonState) -> String {
    if let Some(batch) = state.batching.get() {
        let (active, queued, occupied, total) = batch.telemetry_gauges();
        state
            .inference
            .json(active, queued, Some((occupied, total)))
    } else {
        let stats = state.batch_scheduler.stats();
        state.inference.json(stats.active_slots, stats.queued, None)
    }
}

fn ratio(numerator: u64, denominator: u64, scale: f64) -> String {
    if denominator == 0 {
        "null".into()
    } else {
        format!("{:.6}", numerator as f64 / denominator as f64 * scale)
    }
}

impl InferenceTelemetry {
    pub(crate) fn completed(
        &self,
        prompt: usize,
        cached: usize,
        output: usize,
        ttft_us: u64,
        total_us: u64,
    ) {
        if !cfg!(feature = "inference-metrics") {
            return;
        }
        self.prompt.fetch_add(prompt as u64, Ordering::Relaxed);
        self.cached
            .fetch_add(cached.min(prompt) as u64, Ordering::Relaxed);
        self.output.fetch_add(output as u64, Ordering::Relaxed);
        if output > 0 {
            self.ttft_samples.fetch_add(1, Ordering::Relaxed);
            self.ttft_us.fetch_add(ttft_us, Ordering::Relaxed);
        }
        if output > 1 {
            self.decode_tokens
                .fetch_add((output - 1) as u64, Ordering::Relaxed);
            self.decode_us
                .fetch_add(total_us.saturating_sub(ttft_us), Ordering::Relaxed);
        }
        self.completed.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn speculative(&self, stats: &oktin_protocol::SpeculativeStats) {
        if !cfg!(feature = "inference-metrics") {
            return;
        }
        self.proposed
            .fetch_add(stats.proposed as u64, Ordering::Relaxed);
        self.accepted
            .fetch_add(stats.accepted.min(stats.proposed) as u64, Ordering::Relaxed);
    }

    pub(crate) fn json(&self, active: usize, queued: usize, kv: Option<(usize, usize)>) -> String {
        let load = |value: &AtomicU64| value.load(Ordering::Relaxed);
        let prompt = load(&self.prompt);
        let cached = load(&self.cached);
        let decode_tokens = load(&self.decode_tokens);
        let decode_us = load(&self.decode_us);
        let proposed = load(&self.proposed);
        let accepted = load(&self.accepted);
        let (occupied, total) = kv.map_or(("null".into(), "null".into()), |(occupied, total)| {
            (occupied.to_string(), total.to_string())
        });
        format!(
            concat!(
                "{{\"inference_completed_requests\":{},\"inference_prompt_tokens\":{},",
                "\"inference_cached_tokens\":{},\"inference_cache_hit_ratio\":{},\"inference_output_tokens\":{},",
                "\"inference_ttft_samples\":{},\"inference_ttft_us\":{},\"inference_decode_tokens\":{},",
                "\"inference_decode_us\":{},\"inference_decode_tokens_per_second\":{},",
                "\"inference_speculative_proposed\":{},\"inference_speculative_accepted\":{},",
                "\"inference_speculative_acceptance_ratio\":{},\"inference_active_requests\":{},",
                "\"inference_queued_requests\":{},\"inference_kv_blocks_occupied\":{},\"inference_kv_blocks_total\":{}}}"
            ),
            load(&self.completed),
            prompt,
            cached,
            ratio(cached.min(prompt), prompt, 1.0),
            load(&self.output),
            load(&self.ttft_samples),
            load(&self.ttft_us),
            decode_tokens,
            decode_us,
            ratio(decode_tokens, decode_us, 1_000_000.0),
            proposed,
            accepted,
            ratio(accepted.min(proposed), proposed, 1.0),
            active,
            queued,
            occupied,
            total
        )
    }
}

#[cfg(all(test, feature = "inference-metrics"))]
mod tests {
    use super::*;
    use oktin_ipc::extract_json_f64;

    #[test]
    fn aggregates_completed_requests_and_speculative_acceptance() {
        let metrics = InferenceTelemetry::default();
        metrics.completed(12, 4, 5, 1_200, 1_001_200);
        metrics.completed(6, 0, 1, 2_500, 2_500);
        metrics.speculative(&oktin_protocol::SpeculativeStats {
            rounds: 2,
            proposed: 5,
            accepted: 3,
            emitted: 4,
        });
        let json = metrics.json(2, 1, Some((3, 10)));
        for (key, value) in [
            ("inference_completed_requests", 2.0),
            ("inference_prompt_tokens", 18.0),
            ("inference_cached_tokens", 4.0),
            ("inference_output_tokens", 6.0),
            ("inference_ttft_samples", 2.0),
            ("inference_ttft_us", 3700.0),
            ("inference_decode_tokens", 4.0),
            ("inference_decode_us", 1_000_000.0),
            ("inference_decode_tokens_per_second", 4.0),
            ("inference_speculative_proposed", 5.0),
            ("inference_speculative_accepted", 3.0),
            ("inference_speculative_acceptance_ratio", 0.6),
            ("inference_active_requests", 2.0),
            ("inference_queued_requests", 1.0),
            ("inference_kv_blocks_occupied", 3.0),
            ("inference_kv_blocks_total", 10.0),
        ] {
            assert_eq!(extract_json_f64(&json, key), Some(value), "{key}");
        }
        assert!(!json.contains("prompt text"));
    }

    #[test]
    fn completion_without_output_has_no_ttft_or_decode_sample() {
        let metrics = InferenceTelemetry::default();
        metrics.completed(4, 0, 0, 0, 500);
        let json = metrics.json(0, 0, None);
        assert_eq!(
            extract_json_f64(&json, "inference_completed_requests"),
            Some(1.0)
        );
        assert_eq!(extract_json_f64(&json, "inference_ttft_samples"), Some(0.0));
        assert_eq!(
            extract_json_f64(&json, "inference_decode_tokens"),
            Some(0.0)
        );
        assert!(json.contains("\"inference_decode_tokens_per_second\":null"));
    }

    #[test]
    fn undefined_ratios_and_nonpaged_occupancy_are_null() {
        let json = InferenceTelemetry::default().json(0, 0, None);
        for key in [
            "inference_cache_hit_ratio",
            "inference_decode_tokens_per_second",
            "inference_speculative_acceptance_ratio",
            "inference_kv_blocks_occupied",
            "inference_kv_blocks_total",
        ] {
            assert!(json.contains(&format!("\"{key}\":null")), "{json}");
        }
    }
}
