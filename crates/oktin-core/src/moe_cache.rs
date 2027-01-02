//! Sparse MoE expert offloader (`MoE-Infinity` EAM prefetch + `HOBBIT` mixed-precision cache)
//! with `TrimLevel`-driven eviction and zero-cost bypass on dense models.

use oktin_hw::governor::TrimLevel;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertPrecision {
    PrimaryQ4,
    CompactQ2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: usize,
    pub expert_id: usize,
}

#[derive(Debug, Clone)]
struct CachedExpert {
    precision: ExpertPrecision,
    hits: u64,
    last_step: u64,
}

/// Expert Activation Matrix (EAM) + HOBBIT mixed-precision residency tracker.
#[derive(Debug)]
pub struct MoeExpertCache {
    is_moe: bool,
    max_resident: usize,
    step: u64,
    eam_scores: HashMap<ExpertKey, f32>,
    resident: HashMap<ExpertKey, CachedExpert>,
    prewarm_bytes: usize,
    history_allowed: bool,
    route_counts: HashMap<ExpertKey, u64>,
    #[cfg(test)]
    pub(crate) last_prewarm_bytes: usize,
}

impl MoeExpertCache {
    pub fn new(is_moe: bool, max_resident: usize) -> Self {
        Self {
            is_moe,
            max_resident: max_resident.max(1),
            step: 0,
            eam_scores: HashMap::new(),
            resident: HashMap::new(),
            prewarm_bytes: 0,
            history_allowed: true,
            route_counts: HashMap::new(),
            #[cfg(test)]
            last_prewarm_bytes: 0,
        }
    }

    /// Returns `true` when the active model is dense and MoE caching should be bypassed.
    pub fn is_bypassed(&self) -> bool {
        !self.is_moe
    }

    /// Selects primary (`Q4`) vs compact (`Q2`) precision using HOBBIT gate-weight & TrimLevel rules.
    pub fn select_precision(&self, gate_weight: f32, trim_level: TrimLevel) -> ExpertPrecision {
        if trim_level >= TrimLevel::L2EvictColdKv || gate_weight < 0.25 {
            ExpertPrecision::CompactQ2
        } else {
            ExpertPrecision::PrimaryQ4
        }
    }

    /// Records expert activation into EAM and loads/updates the expert cache.
    pub fn record_activation(
        &mut self,
        layer: usize,
        expert_id: usize,
        gate_weight: f32,
        trim_level: TrimLevel,
    ) -> Option<ExpertPrecision> {
        if !self.is_moe || !self.history_allowed {
            return None;
        }
        self.step = self.step.saturating_add(1);
        let key = ExpertKey { layer, expert_id };
        if self.prewarm_bytes > 0 && trim_level == TrimLevel::L0Normal {
            let count = self.route_counts.entry(key).or_default();
            *count = count.saturating_add(1);
        }
        let prev = self.eam_scores.get(&key).copied().unwrap_or(0.0);
        self.eam_scores.insert(key, prev * 0.9 + gate_weight);

        let precision = self.select_precision(gate_weight, trim_level);
        if !self.resident.contains_key(&key) && self.resident.len() >= self.max_resident {
            self.evict_one();
        }
        let step = self.step;
        self.resident
            .entry(key)
            .and_modify(|e| {
                e.hits += 1;
                e.last_step = step;
                e.precision = precision;
            })
            .or_insert(CachedExpert {
                precision,
                hits: 1,
                last_step: step,
            });
        Some(precision)
    }

    /// Predicts top-`k` next-layer experts to prefetch based on EAM history.
    pub fn predict_prefetch(&self, next_layer: usize, top_k: usize) -> Vec<usize> {
        if !self.is_moe || top_k == 0 {
            return Vec::new();
        }
        let mut candidates: Vec<(usize, f32)> = self
            .eam_scores
            .iter()
            .filter(|(k, _)| k.layer == next_layer)
            .map(|(k, &score)| (k.expert_id, score))
            .collect();
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        candidates
            .into_iter()
            .take(top_k)
            .map(|(id, _)| id)
            .collect()
    }

    /// Configures the page-touch budget and whether request-derived history may
    /// be retained. Disallowing history immediately clears all routing state.
    pub(crate) fn configure_prewarm(&mut self, budget: usize, history_allowed: bool) {
        self.history_allowed = history_allowed;
        self.prewarm_bytes = if self.is_moe && history_allowed {
            budget
        } else {
            0
        };
        if !history_allowed {
            self.eam_scores.clear();
            self.eam_scores.shrink_to_fit();
            self.resident.clear();
            self.resident.shrink_to_fit();
            self.step = 0;
        }
        if self.prewarm_bytes == 0 {
            self.route_counts.clear();
            self.route_counts.shrink_to_fit();
        }
        #[cfg(test)]
        {
            self.last_prewarm_bytes = 0;
        }
    }

    /// Most frequently routed experts, with deterministic tie breaking.
    pub(crate) fn hot_experts(&self) -> Vec<ExpertKey> {
        let mut counts: Vec<_> = self
            .route_counts
            .iter()
            .map(|(&key, &count)| (key, count))
            .collect();
        counts.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.0.layer.cmp(&b.0.layer))
                .then_with(|| a.0.expert_id.cmp(&b.0.expert_id))
        });
        counts.into_iter().map(|(key, _)| key).collect()
    }

    pub(crate) fn prewarm_configured(&self) -> bool {
        self.prewarm_bytes > 0 && self.history_allowed
    }

    pub(crate) fn seed_frequency(&mut self, key: ExpertKey, count: u64) -> bool {
        if !self.prewarm_configured() || count == 0 {
            return false;
        }
        let current = self.route_counts.entry(key).or_default();
        *current = current.saturating_add(count);
        true
    }

    /// A trim event or insufficient RAM headroom disables prewarming for this step.
    pub(crate) fn prewarm_budget(&self, trim: TrimLevel, available_mb: u64) -> usize {
        let requested_mb = (self.prewarm_bytes as u64).div_ceil(1024 * 1024);
        let required_mb = 1024u64.saturating_add(requested_mb.saturating_mul(2));
        if !self.history_allowed
            || trim != TrimLevel::L0Normal
            || available_mb == u64::MAX
            || available_mb < required_mb
        {
            0
        } else {
            self.prewarm_bytes
        }
    }

    /// Shrinks resident expert pool under OS memory pressure (`TrimLevel`).
    pub fn apply_trim(&mut self, trim_level: TrimLevel) -> usize {
        if !self.is_moe {
            return 0;
        }
        if trim_level >= TrimLevel::L2EvictColdKv {
            self.route_counts.clear();
            self.route_counts.shrink_to_fit();
        }
        let target_cap = match trim_level {
            TrimLevel::L0Normal | TrimLevel::L1ShrinkScratch => self.max_resident,
            TrimLevel::L2EvictColdKv => (self.max_resident * 3) / 4,
            TrimLevel::L3DowngradeOrUnload => self.max_resident / 2,
            TrimLevel::L4RejectNew => (self.max_resident / 4).max(1),
        };
        let mut evicted = 0usize;
        while self.resident.len() > target_cap {
            if !self.evict_one() {
                break;
            }
            evicted += 1;
        }
        evicted
    }

    fn evict_one(&mut self) -> bool {
        let victim = self
            .resident
            .iter()
            .min_by_key(|(_, v)| (v.hits, v.last_step))
            .map(|(&k, _)| k);
        if let Some(k) = victim {
            self.resident.remove(&k);
            true
        } else {
            false
        }
    }

    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dense_bypass_and_sparse_moe_eam_hobbit() {
        let mut dense = MoeExpertCache::new(false, 8);
        assert!(dense.is_bypassed());
        assert!(
            dense
                .record_activation(0, 1, 0.9, TrimLevel::L0Normal)
                .is_none()
        );
        assert!(dense.predict_prefetch(1, 2).is_empty());

        let mut moe = MoeExpertCache::new(true, 4);
        assert!(!moe.is_bypassed());
        assert_eq!(
            moe.record_activation(1, 3, 0.85, TrimLevel::L0Normal),
            Some(ExpertPrecision::PrimaryQ4)
        );
        assert_eq!(
            moe.record_activation(1, 7, 0.15, TrimLevel::L0Normal),
            Some(ExpertPrecision::CompactQ2)
        );
        moe.record_activation(2, 5, 0.9, TrimLevel::L0Normal);
        moe.record_activation(2, 6, 0.8, TrimLevel::L0Normal);
        assert_eq!(moe.resident_count(), 4);
        assert_eq!(moe.predict_prefetch(1, 2), vec![3, 7]);

        let evicted = moe.apply_trim(TrimLevel::L4RejectNew);
        assert!(evicted >= 3);
        assert_eq!(moe.resident_count(), 1);
    }

    #[test]
    fn prewarm_uses_opt_in_frequency_and_stops_under_pressure_or_zdr() {
        let mut cache = MoeExpertCache::new(true, 8);
        cache.record_activation(0, 0, 0.5, TrimLevel::L0Normal);
        assert!(cache.hot_experts().is_empty());
        assert_eq!(cache.prewarm_budget(TrimLevel::L0Normal, 8192), 0);

        cache.configure_prewarm(1024 * 1024, true);
        cache.record_activation(1, 3, 0.1, TrimLevel::L0Normal);
        cache.record_activation(0, 2, 0.9, TrimLevel::L0Normal);
        cache.record_activation(1, 3, 0.1, TrimLevel::L0Normal);
        assert_eq!(
            cache.hot_experts()[0],
            ExpertKey {
                layer: 1,
                expert_id: 3
            }
        );
        assert_eq!(cache.prewarm_budget(TrimLevel::L0Normal, 8192), 1024 * 1024);
        assert_eq!(cache.prewarm_budget(TrimLevel::L1ShrinkScratch, 8192), 0);
        assert_eq!(cache.prewarm_budget(TrimLevel::L0Normal, 512), 0);

        cache.configure_prewarm(1024 * 1024, false);
        assert!(cache.hot_experts().is_empty());
        assert!(cache.eam_scores.is_empty());
        assert_eq!(cache.resident_count(), 0);
        cache.record_activation(0, 1, 1.0, TrimLevel::L0Normal);
        assert!(cache.eam_scores.is_empty());
        assert_eq!(cache.prewarm_budget(TrimLevel::L0Normal, 8192), 0);
    }

    #[test]
    fn trim_levels_bound_residency_and_drop_prewarm_history() {
        let mut cache = MoeExpertCache::new(true, 8);
        cache.configure_prewarm(4096, true);
        for id in 0..8 {
            cache.record_activation(0, id, 0.5, TrimLevel::L0Normal);
        }
        assert_eq!(cache.apply_trim(TrimLevel::L1ShrinkScratch), 0);
        assert_eq!(cache.apply_trim(TrimLevel::L2EvictColdKv), 2);
        assert!(cache.hot_experts().is_empty());
        assert_eq!(cache.apply_trim(TrimLevel::L3DowngradeOrUnload), 2);
        assert_eq!(cache.apply_trim(TrimLevel::L4RejectNew), 2);
        assert_eq!(cache.apply_trim(TrimLevel::L0Normal), 0);
        assert_eq!(cache.resident_count(), 2);
    }
}
