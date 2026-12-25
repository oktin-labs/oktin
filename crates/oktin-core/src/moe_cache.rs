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
}

impl MoeExpertCache {
    pub fn new(is_moe: bool, max_resident: usize) -> Self {
        Self {
            is_moe,
            max_resident: max_resident.max(1),
            step: 0,
            eam_scores: HashMap::new(),
            resident: HashMap::new(),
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
        if !self.is_moe {
            return None;
        }
        self.step += 1;
        let key = ExpertKey { layer, expert_id };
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

    /// Shrinks resident expert pool under OS memory pressure (`TrimLevel`).
    pub fn apply_trim(&mut self, trim_level: TrimLevel) -> usize {
        if !self.is_moe {
            return 0;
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
}
