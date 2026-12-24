//! Stage-specific Hybrid CPU+GPU DP tensor scheduler & multi-GPU pipeline slicer.
//!
//! Computes optimal layer placement independently for prefill (`seq_len >= 16`, compute-bound)
//! and decode (`seq_len == 1`, bandwidth-bound) using the stall penalty equation:
//! `delta_i = max(w_i - seg(j, i), 0)`.

/// Execution stage selector for DP layer placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecStage {
    Prefill { seq_len: usize },
    Decode,
}

/// Per-layer cost profile (in milliseconds), initialized from micro-probe and refined by EMA.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerCost {
    pub cpu_ms: f32,
    pub gpu_ms: f32,
    pub transfer_ms: f32,
    pub overlap_window_ms: f32,
    pub weight_bytes: u64,
}

/// Placement decision for a single transformer layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerPlacement {
    Cpu,
    Gpu { device_index: usize },
}

/// Computes the stall penalty `delta_i = max(w_i - seg(j, i), 0)`.
#[inline]
pub fn stall_penalty_ms(overlap_window_ms: f32, hidden_segment_ms: f32) -> f32 {
    (overlap_window_ms - hidden_segment_ms).max(0.0)
}

/// Solves stage-specific CPU vs GPU layer placement across `layers` with a VRAM budget.
pub fn plan_stage_placement(
    layers: &[LayerCost],
    stage: ExecStage,
    usable_vram_bytes: u64,
    is_unified_memory: bool,
) -> Vec<LayerPlacement> {
    if is_unified_memory {
        // Unified-memory hosts share a single physical pool; place layers fitting budget on GPU.
        let mut used = 0u64;
        return layers
            .iter()
            .map(|l| {
                if used.saturating_add(l.weight_bytes) <= usable_vram_bytes {
                    used = used.saturating_add(l.weight_bytes);
                    LayerPlacement::Gpu { device_index: 0 }
                } else {
                    LayerPlacement::Cpu
                }
            })
            .collect();
    }

    let is_prefill = matches!(stage, ExecStage::Prefill { seq_len } if seq_len >= 16);
    let mut used_vram = 0u64;
    let mut hidden_seg_ms = 0.0f32;
    let mut out = Vec::with_capacity(layers.len());

    for layer in layers {
        let penalty = stall_penalty_ms(layer.overlap_window_ms, hidden_seg_ms);
        // Compute-bound prefill amortizes transfer across the prompt chunk.
        let eff_gpu_ms = if is_prefill {
            layer.gpu_ms + (layer.transfer_ms + penalty) * 0.25
        } else {
            layer.gpu_ms + layer.transfer_ms + penalty
        };

        let fits_vram = used_vram.saturating_add(layer.weight_bytes) <= usable_vram_bytes;
        if fits_vram && eff_gpu_ms <= layer.cpu_ms {
            used_vram = used_vram.saturating_add(layer.weight_bytes);
            hidden_seg_ms += layer.gpu_ms.max(0.0);
            out.push(LayerPlacement::Gpu { device_index: 0 });
        } else {
            hidden_seg_ms += layer.cpu_ms.max(0.0);
            out.push(LayerPlacement::Cpu);
        }
    }

    out
}

/// Multi-GPU device descriptor used for pipeline-parallel layer slicing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiGpuDevice {
    pub device_index: usize,
    pub usable_vram_bytes: u64,
    pub measured_bw_gbs: f32,
}

/// Slices `total_layers` across `devices` weighted by `usable_vram_bytes` and bandwidth.
/// Falls back to CPU (`LayerPlacement::Cpu`) when no devices are supplied.
pub fn plan_multi_gpu_slices(
    total_layers: usize,
    bytes_per_layer: u64,
    devices: &[MultiGpuDevice],
) -> Vec<LayerPlacement> {
    if total_layers == 0 {
        return Vec::new();
    }
    if devices.is_empty() {
        return vec![LayerPlacement::Cpu; total_layers];
    }

    let mut rem_vram: Vec<u64> = devices.iter().map(|d| d.usable_vram_bytes).collect();
    let weights: Vec<f64> = devices
        .iter()
        .map(|d| (d.measured_bw_gbs.max(1.0) as f64) * (d.usable_vram_bytes.max(1) as f64).sqrt())
        .collect();
    let total_weight: f64 = weights.iter().sum::<f64>().max(1.0);

    let mut target_counts: Vec<usize> = weights
        .iter()
        .map(|w| ((total_layers as f64) * (w / total_weight)).round() as usize)
        .collect();
    let sum_targets: usize = target_counts.iter().sum();
    if sum_targets < total_layers {
        target_counts[0] += total_layers - sum_targets;
    }

    let mut out = Vec::with_capacity(total_layers);
    let mut cur_dev = 0usize;
    let mut assigned_on_cur = 0usize;
    for _ in 0..total_layers {
        while cur_dev < devices.len()
            && (assigned_on_cur >= target_counts[cur_dev] || rem_vram[cur_dev] < bytes_per_layer)
        {
            cur_dev += 1;
            assigned_on_cur = 0;
        }
        if cur_dev < devices.len() {
            rem_vram[cur_dev] = rem_vram[cur_dev].saturating_sub(bytes_per_layer);
            assigned_on_cur += 1;
            out.push(LayerPlacement::Gpu {
                device_index: devices[cur_dev].device_index,
            });
        } else if let Some((idx, _)) = rem_vram
            .iter()
            .enumerate()
            .find(|(_, &v)| v >= bytes_per_layer)
        {
            rem_vram[idx] = rem_vram[idx].saturating_sub(bytes_per_layer);
            out.push(LayerPlacement::Gpu {
                device_index: devices[idx].device_index,
            });
        } else {
            out.push(LayerPlacement::Cpu);
        }
    }
    out
}

/// Computes CPU thread cap on unified-memory hosts during GPU decode so CPU never starves GPU.
pub fn unified_memory_cpu_thread_cap(is_unified: bool, logical_cores: usize) -> usize {
    if is_unified {
        (logical_cores / 4).max(1)
    } else {
        logical_cores.max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stall_penalty_and_stage_specific_dp() {
        assert_eq!(stall_penalty_ms(2.0, 0.5), 1.5);
        assert_eq!(stall_penalty_ms(1.0, 2.5), 0.0);

        let layers = vec![
            LayerCost {
                cpu_ms: 1.0,
                gpu_ms: 0.4,
                transfer_ms: 0.8,
                overlap_window_ms: 0.5,
                weight_bytes: 100,
            };
            4
        ];
        let prefill_plan =
            plan_stage_placement(&layers, ExecStage::Prefill { seq_len: 128 }, 400, false);
        let decode_plan = plan_stage_placement(&layers, ExecStage::Decode, 400, false);
        let prefill_gpu = prefill_plan
            .iter()
            .filter(|p| matches!(p, LayerPlacement::Gpu { .. }))
            .count();
        let decode_gpu = decode_plan
            .iter()
            .filter(|p| matches!(p, LayerPlacement::Gpu { .. }))
            .count();
        assert!(prefill_gpu >= decode_gpu);
    }

    #[test]
    fn test_multi_gpu_slicing_and_unified_thread_cap() {
        let devs = vec![
            MultiGpuDevice {
                device_index: 0,
                usable_vram_bytes: 400,
                measured_bw_gbs: 200.0,
            },
            MultiGpuDevice {
                device_index: 1,
                usable_vram_bytes: 400,
                measured_bw_gbs: 200.0,
            },
        ];
        let slices = plan_multi_gpu_slices(6, 100, &devs);
        assert_eq!(slices.len(), 6);
        assert!(slices.contains(&LayerPlacement::Gpu { device_index: 0 }));
        assert!(slices.contains(&LayerPlacement::Gpu { device_index: 1 }));
        assert_eq!(unified_memory_cpu_thread_cap(true, 8), 2);
        assert_eq!(unified_memory_cpu_thread_cap(false, 8), 8);
    }
}
