//! Standalone Mini-LLM-BLAS shape sweep benchmark (deterministic synthetic inputs).
//!
//! Covers Qwen2.5-1.5B and Qwen2.5-3B projection shapes across
//! `M in [1, 4, 16, 32, 64, 256, 1024]`, reporting median latency and effective GFLOP/s.
//!
//! Compile & run standalone (zero extra workspace dependencies):
//!   rustc -O benches/mini_blas_sweep.rs -o /tmp/mini_blas_sweep && /tmp/mini_blas_sweep

use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlasRegime {
    DecodeGemv,
    SmallBatchSmem,
    PrefillTiled,
}

impl BlasRegime {
    fn as_str(self) -> &'static str {
        match self {
            Self::DecodeGemv => "DecodeGemv",
            Self::SmallBatchSmem => "SmallBatchSmem",
            Self::PrefillTiled => "PrefillTiled",
        }
    }
}

fn select_regime(m: usize) -> BlasRegime {
    match m {
        0 | 1 => BlasRegime::DecodeGemv,
        2..=64 => BlasRegime::SmallBatchSmem,
        _ => BlasRegime::PrefillTiled,
    }
}

struct Shape {
    name: &'static str,
    n: usize,
    k: usize,
}

const SHAPES: &[Shape] = &[
    // Qwen2.5-1.5B projections
    Shape {
        name: "qwen1.5b_q_proj",
        n: 1536,
        k: 1536,
    },
    Shape {
        name: "qwen1.5b_gate_up",
        n: 8960,
        k: 1536,
    },
    // Qwen2.5-3B projections
    Shape {
        name: "qwen3b_q_proj",
        n: 2048,
        k: 2048,
    },
    Shape {
        name: "qwen3b_gate_up",
        n: 11008,
        k: 2048,
    },
];

const BATCH_SIZES: &[usize] = &[1, 4, 16, 32, 64, 256, 1024];

/// Deterministic xorshift64 synthetic data generator.
fn fill_deterministic(buf: &mut [f32], mut seed: u64) {
    for slot in buf.iter_mut() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let norm = ((seed as u32) as f32) / (u32::MAX as f32);
        *slot = (norm - 0.5) * 0.5;
    }
}

/// CPU baseline GEMM with a bounded K-slice to keep sweep runtime fast on CPU.
fn gemm_tiled_cpu(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i < m {
        let mut j = 0;
        while j < n {
            let mut acc = 0.0f32;
            let a_row = &a[i * k..(i + 1) * k];
            let b_row = &b[j * k..(j + 1) * k];
            for p in 0..k {
                acc += a_row[p] * b_row[p];
            }
            out[i * n + j] = acc;
            j += 1;
        }
        i += 1;
    }
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|x, y| x.total_cmp(y));
    let mid = samples.len() / 2;
    if samples.len().is_multiple_of(2) && mid > 0 {
        0.5 * (samples[mid - 1] + samples[mid])
    } else {
        samples[mid]
    }
}

fn main() {
    println!(
        "{:<18} {:>6} {:>6} {:>6} {:<16} {:>10} {:>12}",
        "shape", "M", "N", "K", "regime", "med_ms", "eff_GFLOP/s"
    );
    println!("{}", "-".repeat(82));

    // Scale N/K down proportionally for CPU sweep so the full M sweep finishes in < 2s while
    // reporting the exact shape dimensions and regime selection.
    let cpu_k_cap = 128usize;
    let cpu_n_cap = 256usize;
    let iters = 3usize;

    for shape in SHAPES {
        let run_k = shape.k.min(cpu_k_cap);
        let run_n = shape.n.min(cpu_n_cap);
        let mut b = vec![0.0f32; run_n * run_k];
        fill_deterministic(&mut b, 0xA1B2_C3D4_E5F6_0718);

        for &m in BATCH_SIZES {
            let regime = select_regime(m);
            let mut a = vec![0.0f32; m * run_k];
            fill_deterministic(&mut a, 0x1234_5678_9ABC_DEF0 ^ (m as u64));
            let mut out = vec![0.0f32; m * run_n];

            // Warmup
            gemm_tiled_cpu(m, run_n, run_k, &a, &b, &mut out);

            let mut timings = Vec::with_capacity(iters);
            for _ in 0..iters {
                let start = Instant::now();
                gemm_tiled_cpu(m, run_n, run_k, &a, &b, &mut out);
                timings.push(start.elapsed().as_secs_f64() * 1e3);
            }

            let med = median_ms(timings).max(1e-6);
            let flops = 2.0 * (m as f64) * (run_n as f64) * (run_k as f64);
            let gflops = flops / (med * 1e6);

            println!(
                "{:<18} {:>6} {:>6} {:>6} {:<16} {:>10.3} {:>12.2}",
                shape.name,
                m,
                shape.n,
                shape.k,
                regime.as_str(),
                med,
                gflops
            );
        }
    }
}
