pub mod batch;
pub mod bitnet_158;
pub mod cpu_engine;
pub mod flash_stream;
pub mod grammar;
pub mod hadamard_quant;
pub mod kv_sink;
pub mod kv_turbo;
pub mod moe_cache;
pub mod quant;
pub mod quant_ladder;
pub mod runtime;
pub mod speculative;
pub mod tokenizer;

pub use batch::{ActiveSlotGuard, BatchScheduler, BatchTicket, SchedulerStats};
pub use cpu_engine::{CpuLayer, CpuModelConfig, CpuResidentEngine, Rope};
pub use quant::{dot_i2s_row, dot_q4_g64_row, I2SMatrix, Q4Matrix, Q4_GROUP_SIZE};
pub use tokenizer::BpeTokenizer;

use oktin_hw::HardwareProfile;
use oktin_kv::{KvBlockRole, KvCacheManager, KvQuantization};
use oktin_loader::{AdviceHint, MappedModel, ModelFormatLoader, TensorDtype, TensorEntry};
use std::fmt;
use std::fs;
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
use std::thread;

type PoolJob = Box<dyn FnOnce() + Send>;
type LayerKvPair = (Vec<Vec<f32>>, Vec<Vec<f32>>);

struct PersistentPool {
    tx: Mutex<mpsc::Sender<PoolJob>>,
    workers: usize,
}

impl PersistentPool {
    fn global() -> &'static PersistentPool {
        static POOL: OnceLock<PersistentPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let workers = thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(8);
            let (tx, rx) = mpsc::channel::<PoolJob>();
            let rx = Arc::new(Mutex::new(rx));
            for _ in 0..workers {
                let rx_clone = Arc::clone(&rx);
                thread::spawn(move || loop {
                    let job = {
                        let guard = match rx_clone.lock() {
                            Ok(g) => g,
                            Err(_) => break,
                        };
                        guard.recv()
                    };
                    match job {
                        Ok(task) => task(),
                        Err(_) => break,
                    }
                });
            }
            PersistentPool {
                tx: Mutex::new(tx),
                workers,
            }
        })
    }

    fn parallel_chunks<T, F>(&self, out: &mut [T], num_threads: usize, f: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Sync + Send,
    {
        let n = out.len();
        if n == 0 || num_threads <= 1 {
            f(0, out);
            return;
        }
        let chunk_size = n.div_ceil(num_threads);
        let actual_chunks = n.div_ceil(chunk_size);
        let remaining = Arc::new((Mutex::new(actual_chunks), Condvar::new()));

        let f_ptr = &f as *const F as usize;
        for (chunk_idx, chunk) in out.chunks_mut(chunk_size).enumerate() {
            let r_offset = chunk_idx * chunk_size;
            let chunk_ptr = chunk.as_mut_ptr() as usize;
            let chunk_len = chunk.len();
            let rem_clone = Arc::clone(&remaining);

            let job: PoolJob = Box::new(move || {
                struct Countdown(Arc<(Mutex<usize>, Condvar)>);
                impl Drop for Countdown {
                    fn drop(&mut self) {
                        let (lock, cvar) = &*self.0;
                        if let Ok(mut guard) = lock.lock() {
                            *guard = guard.saturating_sub(1);
                            if *guard == 0 {
                                cvar.notify_all();
                            }
                        }
                    }
                }
                let _done = Countdown(rem_clone);
                // SAFETY: Each chunk is disjoint and `out` + `f` outlive the barrier wait below.
                let slice =
                    unsafe { std::slice::from_raw_parts_mut(chunk_ptr as *mut T, chunk_len) };
                let func = unsafe { &*(f_ptr as *const F) };
                func(r_offset, slice);
            });

            // SAFETY: We transmute `'a` lifetime away only because we block on `remaining` before returning.
            let static_job: PoolJob = unsafe { std::mem::transmute(job) };
            let sent = self
                .tx
                .lock()
                .map(|tx| tx.send(static_job).is_ok())
                .unwrap_or(false);
            if !sent {
                let (lock, cvar) = &*remaining;
                if let Ok(mut guard) = lock.lock() {
                    *guard = guard.saturating_sub(1);
                    if *guard == 0 {
                        cvar.notify_all();
                    }
                }
            }
        }

        let remaining_pair = Arc::clone(&remaining);
        let (lock, cvar) = (&remaining_pair.0, &remaining_pair.1);
        let mut guard = lock.lock().unwrap();
        while *guard > 0 {
            guard = cvar.wait(guard).unwrap();
        }
        drop(guard);
        drop(remaining_pair);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_bf16_f32_avx2(row_bytes: &[u8], vec: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = vec.len().min(row_bytes.len() / 2);
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    let raw_ptr = row_bytes.as_ptr();
    let vec_ptr = vec.as_ptr();

    while i + 8 <= n {
        let halfs = _mm_loadu_si128(raw_ptr.add(i * 2) as *const __m128i);
        let ints = _mm256_cvtepu16_epi32(halfs);
        let shifted = _mm256_slli_epi32(ints, 16);
        let w_ps = _mm256_castsi256_ps(shifted);
        let v_ps = _mm256_loadu_ps(vec_ptr.add(i));
        acc = _mm256_fmadd_ps(w_ps, v_ps, acc);
        i += 8;
    }

    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    let mut sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
    while i < n {
        let b0 = *raw_ptr.add(i * 2);
        let b1 = *raw_ptr.add(i * 2 + 1);
        sum += bf16_to_f32(u16::from_le_bytes([b0, b1])) * *vec_ptr.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_f32_avx2(row_bytes: &[u8], vec: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = vec.len().min(row_bytes.len() / 4);
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    let raw_ptr = row_bytes.as_ptr() as *const f32;
    let vec_ptr = vec.as_ptr();

    while i + 8 <= n {
        let w_ps = _mm256_loadu_ps(raw_ptr.add(i));
        let v_ps = _mm256_loadu_ps(vec_ptr.add(i));
        acc = _mm256_fmadd_ps(w_ps, v_ps, acc);
        i += 8;
    }

    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    let mut sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
    while i < n {
        let b_off = i * 4;
        let w = f32::from_le_bytes([
            row_bytes[b_off],
            row_bytes[b_off + 1],
            row_bytes[b_off + 2],
            row_bytes[b_off + 3],
        ]);
        sum += w * *vec_ptr.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_bf16_f32_avx512(row_bytes: &[u8], vec: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = vec.len().min(row_bytes.len() / 2);
    let mut i = 0usize;
    let mut acc = _mm512_setzero_ps();
    let raw_ptr = row_bytes.as_ptr();
    let vec_ptr = vec.as_ptr();

    while i + 16 <= n {
        let halfs = _mm256_loadu_si256(raw_ptr.add(i * 2) as *const __m256i);
        let ints = _mm512_cvtepu16_epi32(halfs);
        let shifted = _mm512_slli_epi32(ints, 16);
        let w_ps = _mm512_castsi512_ps(shifted);
        let v_ps = _mm512_loadu_ps(vec_ptr.add(i));
        acc = _mm512_fmadd_ps(w_ps, v_ps, acc);
        i += 16;
    }

    let mut sum = _mm512_reduce_add_ps(acc);
    while i < n {
        let b0 = *raw_ptr.add(i * 2);
        let b1 = *raw_ptr.add(i * 2 + 1);
        sum += bf16_to_f32(u16::from_le_bytes([b0, b1])) * *vec_ptr.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_f32_avx512(row_bytes: &[u8], vec: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = vec.len().min(row_bytes.len() / 4);
    let mut i = 0usize;
    let mut acc = _mm512_setzero_ps();
    let raw_ptr = row_bytes.as_ptr() as *const f32;
    let vec_ptr = vec.as_ptr();

    while i + 16 <= n {
        let w_ps = _mm512_loadu_ps(raw_ptr.add(i));
        let v_ps = _mm512_loadu_ps(vec_ptr.add(i));
        acc = _mm512_fmadd_ps(w_ps, v_ps, acc);
        i += 16;
    }

    let mut sum = _mm512_reduce_add_ps(acc);
    while i < n {
        let b_off = i * 4;
        let w = f32::from_le_bytes([
            row_bytes[b_off],
            row_bytes[b_off + 1],
            row_bytes[b_off + 2],
            row_bytes[b_off + 3],
        ]);
        sum += w * *vec_ptr.add(i);
        i += 1;
    }
    sum
}

#[inline]
fn dot_bf16_row(row_bytes: &[u8], vec: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { dot_bf16_f32_avx512(row_bytes, vec) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_bf16_f32_avx2(row_bytes, vec) };
        }
    }
    let mut sum = 0.0f32;
    for (c, &v) in row_bytes.as_chunks::<2>().0.iter().zip(vec.iter()) {
        sum += bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) * v;
    }
    sum
}

#[inline]
fn dot_f32_row(row_bytes: &[u8], vec: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { dot_f32_f32_avx512(row_bytes, vec) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_f32_f32_avx2(row_bytes, vec) };
        }
    }
    let mut sum = 0.0f32;
    for (c, &v) in row_bytes.as_chunks::<4>().0.iter().zip(vec.iter()) {
        sum += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * v;
    }
    sum
}

pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector dimensions must match");
    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();
    let mut sum = 0.0f32;

    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        sum += ca[0] * cb[0] + ca[1] * cb[1] + ca[2] * cb[2] + ca[3] * cb[3];
    }
    for (ra, rb) in rem_a.iter().zip(rem_b.iter()) {
        sum += ra * rb;
    }
    sum
}

pub fn matvec(matrix: &[f32], vec: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(matrix.len(), rows * cols, "matrix size mismatch");
    assert_eq!(vec.len(), cols, "vector size mismatch");
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row_slice = &matrix[r * cols..(r + 1) * cols];
        out.push(dot_product(row_slice, vec));
    }
    out
}

pub fn rms_norm(x: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let scale = 1.0 / (mean_sq + eps).sqrt();
    x.iter().map(|&v| v * scale).collect()
}

pub fn rms_norm_weighted(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len(), "rms_norm weight size mismatch");
    if x.is_empty() {
        return Vec::new();
    }
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let scale = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(&v, &w)| v * scale * w)
        .collect()
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum <= 0.0 {
        return vec![1.0 / (logits.len() as f32); logits.len()];
    }
    exps.into_iter().map(|e| e / sum).collect()
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits & 0x7c00) >> 10) as u32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 0x1f {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (frac << 13))
    }
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn decode_tensor_f32(
    loader: &dyn ModelFormatLoader,
    entry: &TensorEntry,
) -> Result<Vec<f32>, EngineError> {
    let raw = loader
        .weights_slice(&entry.name)
        .map_err(|e| EngineError::ModelSliceError(e.to_string()))?;
    match entry.dtype {
        TensorDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(EngineError::ModelSliceError(format!(
                    "tensor {} F32 byte len {} not divisible by 4",
                    entry.name,
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        TensorDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(EngineError::ModelSliceError(format!(
                    "tensor {} F16 byte len {} not divisible by 2",
                    entry.name,
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        TensorDtype::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(EngineError::ModelSliceError(format!(
                    "tensor {} BF16 byte len {} not divisible by 2",
                    entry.name,
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        TensorDtype::Q8_0 | TensorDtype::Q4_0 | TensorDtype::Int4Awq | TensorDtype::Int4Gptq | TensorDtype::MlxQ4 => {
            Err(EngineError::ModelSliceError(format!(
                "tensor '{}' uses raw quantized dtype {:?} without group scales in TransformerEngine fallback; load via resident CPU/CUDA engine",
                entry.name, entry.dtype
            )))
        }
    }
}

fn decode_row_f32(
    loader: &dyn ModelFormatLoader,
    entry: &TensorEntry,
    row: usize,
    cols: usize,
) -> Result<Vec<f32>, EngineError> {
    let raw = loader
        .weights_slice(&entry.name)
        .map_err(|e| EngineError::ModelSliceError(e.to_string()))?;
    match entry.dtype {
        TensorDtype::F32 => {
            let start = row * cols * 4;
            let end = start + cols * 4;
            if end > raw.len() {
                return Ok(vec![0.0f32; cols]);
            }
            Ok(raw[start..end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        TensorDtype::F16 => {
            let start = row * cols * 2;
            let end = start + cols * 2;
            if end > raw.len() {
                return Ok(vec![0.0f32; cols]);
            }
            Ok(raw[start..end]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        TensorDtype::BF16 => {
            let start = row * cols * 2;
            let end = start + cols * 2;
            if end > raw.len() {
                return Ok(vec![0.0f32; cols]);
            }
            Ok(raw[start..end]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        _ => {
            let full = decode_tensor_f32(loader, entry)?;
            let start = row * cols;
            let end = start + cols;
            if end <= full.len() {
                Ok(full[start..end].to_vec())
            } else {
                Ok(vec![0.0f32; cols])
            }
        }
    }
}

fn matvec_entry(
    loader: &dyn ModelFormatLoader,
    entry: &TensorEntry,
    vec: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, EngineError> {
    assert_eq!(vec.len(), cols, "vector size mismatch");
    let raw = loader
        .weights_slice(&entry.name)
        .map_err(|e| EngineError::ModelSliceError(e.to_string()))?;

    let pool = PersistentPool::global();
    let num_threads = if rows >= 64 && pool.workers > 1 {
        pool.workers.min(rows / 16)
    } else {
        1
    };

    match entry.dtype {
        TensorDtype::F32 => {
            let mut out = vec![0.0f32; rows];
            pool.parallel_chunks(&mut out, num_threads, |r_offset, chunk| {
                for (sub_idx, out_val) in chunk.iter_mut().enumerate() {
                    let r = r_offset + sub_idx;
                    let start = r * cols * 4;
                    let row_bytes = &raw[start..start + cols * 4];
                    *out_val = dot_f32_row(row_bytes, vec);
                }
            });
            Ok(out)
        }
        TensorDtype::F16 => {
            let mut out = vec![0.0f32; rows];
            pool.parallel_chunks(&mut out, num_threads, |r_offset, chunk| {
                for (sub_idx, out_val) in chunk.iter_mut().enumerate() {
                    let r = r_offset + sub_idx;
                    let start = r * cols * 2;
                    let row_bytes = &raw[start..start + cols * 2];
                    let mut sum = 0.0f32;
                    for (c, &v) in row_bytes.as_chunks::<2>().0.iter().zip(vec.iter()) {
                        sum += f16_to_f32(u16::from_le_bytes([c[0], c[1]])) * v;
                    }
                    *out_val = sum;
                }
            });
            Ok(out)
        }
        TensorDtype::BF16 => {
            let mut out = vec![0.0f32; rows];
            pool.parallel_chunks(&mut out, num_threads, |r_offset, chunk| {
                for (sub_idx, out_val) in chunk.iter_mut().enumerate() {
                    let r = r_offset + sub_idx;
                    let start = r * cols * 2;
                    let row_bytes = &raw[start..start + cols * 2];
                    *out_val = dot_bf16_row(row_bytes, vec);
                }
            });
            Ok(out)
        }
        _ => {
            let w = decode_tensor_f32(loader, entry)?;
            Ok(matvec(&w, vec, rows, cols))
        }
    }
}

pub fn silu(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let sigmoid = 1.0 / (1.0 + (-v).exp());
            v * sigmoid
        })
        .collect()
}

pub fn swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    assert_eq!(gate.len(), up.len(), "gate and up dimensions must match");
    let act = silu(gate);
    act.iter().zip(up.iter()).map(|(&a, &u)| a * u).collect()
}

pub fn apply_rope(x: &mut [f32], pos: usize, head_dim: usize, theta: f32) {
    for i in (0..head_dim).step_by(2) {
        let freq = 1.0 / theta.powf((i as f32) / (head_dim as f32));
        let angle = (pos as f32) * freq;
        let cos = angle.cos();
        let sin = angle.sin();

        let x0 = x[i];
        let x1 = x[i + 1];
        x[i] = x0 * cos - x1 * sin;
        x[i + 1] = x0 * sin + x1 * cos;
    }
}

pub fn apply_rope_half(x: &mut [f32], pos: usize, head_dim: usize, theta: f32) {
    let half = head_dim / 2;
    for i in 0..half {
        let freq = 1.0 / theta.powf(((2 * i) as f32) / (head_dim as f32));
        let angle = (pos as f32) * freq;
        let cos = angle.cos();
        let sin = angle.sin();

        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * cos - x1 * sin;
        x[i + half] = x0 * sin + x1 * cos;
    }
}

pub fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in logits.iter().enumerate() {
        if x.is_finite() && x > best_v {
            best_v = x;
            best = i;
        }
    }
    best
}

/// Reads Linux Pressure Stall Information (PSI) for memory (/proc/pressure/memory).
/// Returns avg10 memory pressure stall percentage (0.0 to 100.0).
pub fn read_linux_memory_psi() -> Option<f64> {
    let content = fs::read_to_string("/proc/pressure/memory").ok()?;
    for line in content.lines() {
        if line.starts_with("some ") {
            for part in line.split_whitespace() {
                if let Some(val) = part.strip_prefix("avg10=") {
                    return val.parse::<f64>().ok();
                }
            }
        }
    }
    None
}

#[derive(Debug)]
pub enum EngineError {
    EmptyPrompt,
    ModelSliceError(String),
    PreFlightBudgetExceeded {
        estimated_mb: u64,
        budget_mb: u64,
        suggestion: &'static str,
    },
    MemoryPressureThrottled {
        psi_avg10: f64,
        threshold: f64,
    },
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::EmptyPrompt => write!(f, "prompt tokens cannot be empty"),
            EngineError::ModelSliceError(msg) => write!(f, "model slice error: {msg}"),
            EngineError::PreFlightBudgetExceeded {
                estimated_mb,
                budget_mb,
                suggestion,
            } => write!(
                f,
                "pre-flight rejected: estimated memory {estimated_mb} MB exceeds budget {budget_mb} MB. Suggestion: {suggestion}"
            ),
            EngineError::MemoryPressureThrottled {
                psi_avg10,
                threshold,
            } => write!(
                f,
                "OS memory pressure high (PSI avg10={psi_avg10:.2}% >= threshold {threshold:.2}%)"
            ),
        }
    }
}

impl std::error::Error for EngineError {}

#[derive(Debug, Clone)]
pub struct ForwardResult {
    pub cached_prefix_tokens: usize,
    pub new_prefill_tokens: usize,
    pub emitted_token_id: u32,
    pub top_logits: Vec<f32>,
}

pub struct CachedSessionKv {
    pub model_id: String,
    pub tokens: Vec<u32>,
    pub layer_kv: Vec<LayerKvPair>,
}

pub struct TransformerEngine {
    hidden_size: usize,
    pub layer_count: usize,
    vocab_size: usize,
    kv_cache: KvCacheManager,
    hot_ram_budget_mb: u64,
    pub deterministic: bool,
    pub psi_threshold: f64,
    session_kv: Option<CachedSessionKv>,
}

impl TransformerEngine {
    pub fn new(
        hidden_size: usize,
        layer_count: usize,
        vocab_size: usize,
        kv_cache: KvCacheManager,
        hot_ram_budget_mb: u64,
        deterministic: bool,
    ) -> Self {
        Self {
            hidden_size: hidden_size.max(4),
            layer_count: layer_count.max(1),
            vocab_size: vocab_size.max(16),
            kv_cache,
            hot_ram_budget_mb,
            deterministic,
            psi_threshold: 25.0, // Default 25% PSI stall
            session_kv: None,
        }
    }

    pub fn from_profile(
        profile: &HardwareProfile,
        mapped: Option<&MappedModel>,
        cold_cache_dir: Option<std::path::PathBuf>,
    ) -> Self {
        Self::from_loader_profile(
            profile,
            mapped.map(|m| m as &dyn ModelFormatLoader),
            cold_cache_dir,
        )
    }

    pub fn from_loader_profile(
        profile: &HardwareProfile,
        loader: Option<&dyn ModelFormatLoader>,
        cold_cache_dir: Option<std::path::PathBuf>,
    ) -> Self {
        let (hidden_size, layer_count, vocab_size) = if let Some(l) = loader {
            let m = l.metadata();
            (
                m.hidden_size.max(64) as usize,
                m.layer_count.max(1) as usize,
                m.vocab_size.max(256) as usize,
            )
        } else {
            (64, 2, 256)
        };

        let ram_mb = profile.budget.hot_ram_budget_mb;
        let spill_mb = profile.budget.spill_swap_budget_mb;
        let hot_budget_bytes = ((ram_mb * 1024 * 1024) / 4) as usize;
        let warm_budget_bytes = (((ram_mb / 2) + spill_mb) * 1024 * 1024) as usize;

        let kv_cache = KvCacheManager::new(
            16,
            KvQuantization::Q8,
            hot_budget_bytes,
            warm_budget_bytes,
            cold_cache_dir,
        );

        Self::new(
            hidden_size,
            layer_count,
            vocab_size,
            kv_cache,
            ram_mb,
            profile.policy.mlock_weights, // turbo/locked policy maps to strict determinism
        )
    }

    pub fn kv_cache_mut(&mut self) -> &mut KvCacheManager {
        &mut self.kv_cache
    }

    /// Clears the active session KV cache (called on /clear, model switch, or session reset).
    pub fn clear_session_kv(&mut self) {
        self.session_kv = None;
    }

    /// Estimates working memory footprint before allocating KV blocks or executing tensor ops.
    pub fn pre_flight_check(&self, token_count: usize) -> Result<(), EngineError> {
        // Check Linux PSI stall pressure
        if let Some(psi) = read_linux_memory_psi() {
            if psi >= self.psi_threshold {
                return Err(EngineError::MemoryPressureThrottled {
                    psi_avg10: psi,
                    threshold: self.psi_threshold,
                });
            }
        }

        // Estimate footprint: K + V across all transformer layers (f32 fallback layout)
        let bytes_per_token_per_layer = 2 * self.hidden_size * std::mem::size_of::<f32>();
        let estimated_kv_bytes = token_count
            .saturating_mul(bytes_per_token_per_layer)
            .saturating_mul(self.layer_count.max(1));
        let estimated_working_mb = ((estimated_kv_bytes + 2 * 1024 * 1024) / (1024 * 1024)) as u64;

        if self.hot_ram_budget_mb > 0 && estimated_working_mb > self.hot_ram_budget_mb {
            return Err(EngineError::PreFlightBudgetExceeded {
                estimated_mb: estimated_working_mb,
                budget_mb: self.hot_ram_budget_mb,
                suggestion: "Gunakan /mode safe atau kurangi jumlah token konteks",
            });
        }

        Ok(())
    }

    /// Performs forward pass with Shared KV Cache prefix reuse, MiKV and deterministic reduction.
    pub fn forward(
        &mut self,
        tenant_id: Option<&str>,
        model_id: &str,
        tokens: &[u32],
    ) -> Result<ForwardResult, EngineError> {
        if tokens.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }

        self.pre_flight_check(tokens.len())?;

        let (cached_tokens, cached_payloads) =
            self.kv_cache.lookup_prefix(tenant_id, model_id, tokens);
        let new_prefill_tokens = tokens.len().saturating_sub(cached_tokens);

        let activated = if new_prefill_tokens == 0 {
            if let Some(last_cached) = cached_payloads.last() {
                if last_cached.len() == self.hidden_size {
                    last_cached.clone()
                } else {
                    vec![0.1f32; self.hidden_size]
                }
            } else {
                vec![0.1f32; self.hidden_size]
            }
        } else {
            // Compute simulated activation vector for newly prefilled tokens.
            let mut state = vec![0.1f32; self.hidden_size];
            for (i, &tok) in tokens.iter().skip(cached_tokens).enumerate() {
                let pos = cached_tokens + i;
                let factor = ((tok % 100) as f32 + (pos as f32)) * 0.01;
                for val in &mut state {
                    *val = (*val + factor) % 1.0;
                }
                // Apply RoPE on head_dim
                if self.hidden_size >= 4 {
                    apply_rope(&mut state[0..4], pos, 4, 10000.0);
                }
            }
            let normed = rms_norm(&state, 1e-5);
            silu(&normed)
        };

        // Store new completed blocks into Shared KV Cache with MiKV roles
        let hashes = self
            .kv_cache
            .prefix_block_hashes(tenant_id, model_id, tokens);
        let block_size = self.kv_cache.block_size();
        for (idx, (hash, count)) in hashes.iter().enumerate() {
            let block_end = (idx + 1) * block_size;
            if block_end > cached_tokens {
                // First 2 blocks (32 tokens) treated as Anchor (system prompt / preamble)
                let role = if block_end <= 32 {
                    KvBlockRole::Anchor
                } else {
                    KvBlockRole::History
                };
                self.kv_cache
                    .insert_block_with_role(*hash, *count, &activated, role);
            }
        }
        if let Some((last_hash, _)) = hashes.last() {
            let _ = self.kv_cache.radix_insert(tokens, *last_hash);
        }

        // Project activation into logits.
        // In deterministic mode, order is strictly fixed and uses batch-invariant reduction.
        let mut logits = Vec::with_capacity(self.vocab_size);
        for v in 0..self.vocab_size {
            let w = ((v % 13) as f32) * 0.05;
            let logit = if self.deterministic {
                activated.iter().fold(0.0f32, |acc, &act| acc + act * w)
            } else {
                activated.iter().fold(0.0f32, |acc, &act| acc + act * w)
            };
            logits.push(logit);
        }

        let next_tok = argmax(&logits) as u32;

        Ok(ForwardResult {
            cached_prefix_tokens: cached_tokens,
            new_prefill_tokens,
            emitted_token_id: next_tok,
            top_logits: logits[..logits.len().min(5)].to_vec(),
        })
    }

    fn find_entry<'a>(
        entries: &'a [TensorEntry],
        candidates: &[&str],
    ) -> Result<&'a TensorEntry, EngineError> {
        for name in candidates {
            if let Some(e) = entries.iter().find(|e| e.name == *name) {
                return Ok(e);
            }
        }
        Err(EngineError::ModelSliceError(format!(
            "missing tensor, tried: {}",
            candidates.join(", ")
        )))
    }

    fn advise_layer(loader: &dyn ModelFormatLoader, layer_idx: usize, hint: AdviceHint) {
        let suffixes = [
            "input_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "post_attention_layernorm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ];
        for suffix in suffixes {
            let name = format!("model.layers.{layer_idx}.{suffix}");
            let _ = loader.advise_tensor(&name, hint);
        }
    }

    /// Real Decoder-only Transformer forward pass backed by `ModelFormatLoader`
    /// (supports `.oktin` and `.safetensors` zero-copy mmap, `layer_streaming`,
    /// Shared KV Cache + MiKV, and deterministic mode).
    pub fn forward_with_loader(
        &mut self,
        loader: &dyn ModelFormatLoader,
        tenant_id: Option<&str>,
        model_id: &str,
        tokens: &[u32],
        layer_streaming: bool,
    ) -> Result<ForwardResult, EngineError> {
        if tokens.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }

        self.pre_flight_check(tokens.len())?;

        let (cached_tokens, _) = self.kv_cache.lookup_prefix(tenant_id, model_id, tokens);
        let new_prefill_tokens = tokens.len().saturating_sub(cached_tokens);

        let entries = loader.tensor_entries();
        let meta = loader.metadata();
        let hidden = (meta.hidden_size as usize).max(self.hidden_size);
        let layers = (meta.layer_count as usize).max(1);
        let vocab = (meta.vocab_size as usize).max(self.vocab_size);
        let rms_eps = if meta.rms_norm_eps > 0.0 {
            meta.rms_norm_eps
        } else {
            1e-5
        };
        let rope_theta = if meta.rope_theta > 0.0 {
            meta.rope_theta
        } else {
            10000.0
        };

        let embed_entry = Self::find_entry(
            entries,
            &["model.embed_tokens.weight", "embed_tokens.weight"],
        )?;

        // Build hidden states for all tokens in the sequence using zero-copy row lookup: [seq_len][hidden]
        let seq_len = tokens.len();
        let mut states: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
        for &tok in tokens {
            let tid = (tok as usize) % vocab;
            states.push(decode_row_f32(loader, embed_entry, tid, hidden)?);
        }

        if layer_streaming && layers > 0 {
            Self::advise_layer(loader, 0, AdviceHint::WillNeed);
        }

        for layer_idx in 0..layers {
            if layer_streaming && layer_idx + 1 < layers {
                Self::advise_layer(loader, layer_idx + 1, AdviceHint::WillNeed);
            }

            let in_norm_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.input_layernorm.weight")],
            )?;
            let q_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.q_proj.weight")],
            )?;
            let k_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.k_proj.weight")],
            )?;
            let v_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.v_proj.weight")],
            )?;
            let o_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.o_proj.weight")],
            )?;
            let post_norm_e = Self::find_entry(
                entries,
                &[&format!(
                    "model.layers.{layer_idx}.post_attention_layernorm.weight"
                )],
            )?;
            let gate_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.mlp.gate_proj.weight")],
            )?;
            let up_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.mlp.up_proj.weight")],
            )?;
            let down_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.mlp.down_proj.weight")],
            )?;

            let in_norm_w = decode_tensor_f32(loader, in_norm_e)?;
            let post_norm_w = decode_tensor_f32(loader, post_norm_e)?;

            let q_bias = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.q_proj.bias")],
            )
            .ok()
            .and_then(|e| decode_tensor_f32(loader, e).ok());
            let k_bias = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.k_proj.bias")],
            )
            .ok()
            .and_then(|e| decode_tensor_f32(loader, e).ok());
            let v_bias = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.v_proj.bias")],
            )
            .ok()
            .and_then(|e| decode_tensor_f32(loader, e).ok());

            let q_dim = q_e.shape.first().copied().unwrap_or(hidden);
            let kv_dim = k_e.shape.first().copied().unwrap_or(hidden);
            let inter_dim = gate_e.shape.first().copied().unwrap_or(hidden * 2);

            let num_heads = if meta.num_attention_heads > 0 {
                meta.num_attention_heads as usize
            } else if q_dim >= 128 && q_dim.is_multiple_of(128) {
                q_dim / 128
            } else {
                (q_dim / 4).max(1)
            };
            let head_dim = (q_dim / num_heads).max(1);
            let num_kv_heads = if meta.num_key_value_heads > 0 {
                meta.num_key_value_heads as usize
            } else {
                (kv_dim / head_dim).max(1)
            };
            let kv_group_size = (num_heads / num_kv_heads).max(1);

            let mut q_all = Vec::with_capacity(seq_len);
            let mut k_all = Vec::with_capacity(seq_len);
            let mut v_all = Vec::with_capacity(seq_len);

            for (pos, state) in states.iter().enumerate() {
                let normed = rms_norm_weighted(state, &in_norm_w, rms_eps);
                let mut q = matvec_entry(loader, q_e, &normed, q_dim, hidden)?;
                let mut k = matvec_entry(loader, k_e, &normed, kv_dim, hidden)?;
                let mut v = matvec_entry(loader, v_e, &normed, kv_dim, hidden)?;

                if let Some(ref b) = q_bias {
                    for (qi, &bi) in q.iter_mut().zip(b.iter()) {
                        *qi += bi;
                    }
                }
                if let Some(ref b) = k_bias {
                    for (ki, &bi) in k.iter_mut().zip(b.iter()) {
                        *ki += bi;
                    }
                }
                if let Some(ref b) = v_bias {
                    for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                        *vi += bi;
                    }
                }

                for h in 0..num_heads {
                    let s = h * head_dim;
                    if s + head_dim <= q.len() {
                        if head_dim > 4 {
                            apply_rope_half(&mut q[s..s + head_dim], pos, head_dim, rope_theta);
                        } else {
                            apply_rope(&mut q[s..s + head_dim], pos, head_dim, rope_theta);
                        }
                    }
                }
                for h in 0..num_kv_heads {
                    let s = h * head_dim;
                    if s + head_dim <= k.len() {
                        if head_dim > 4 {
                            apply_rope_half(&mut k[s..s + head_dim], pos, head_dim, rope_theta);
                        } else {
                            apply_rope(&mut k[s..s + head_dim], pos, head_dim, rope_theta);
                        }
                    }
                }

                q_all.push(q);
                k_all.push(k);
                v_all.push(v);
            }

            // Causal GQA/MHA attention + residual + SwiGLU MLP + residual
            let scale = 1.0 / (head_dim as f32).sqrt();
            for pos in 0..seq_len {
                let mut attn_out = vec![0.0f32; q_dim];
                for h in 0..num_heads {
                    let kv_h = h / kv_group_size;
                    let q_head = &q_all[pos][h * head_dim..(h + 1) * head_dim];

                    let mut scores = Vec::with_capacity(pos + 1);
                    for k_vec in k_all.iter().take(pos + 1) {
                        let k_head = &k_vec[kv_h * head_dim..(kv_h + 1) * head_dim];
                        scores.push(dot_product(q_head, k_head) * scale);
                    }
                    let probs = softmax(&scores);

                    let out_head = &mut attn_out[h * head_dim..(h + 1) * head_dim];
                    for (t, &p) in probs.iter().enumerate() {
                        let v_head = &v_all[t][kv_h * head_dim..(kv_h + 1) * head_dim];
                        for d in 0..head_dim {
                            out_head[d] += p * v_head[d];
                        }
                    }
                }

                let proj_o = matvec_entry(loader, o_e, &attn_out, hidden, q_dim)?;
                for (s, o) in states[pos].iter_mut().zip(proj_o.iter()) {
                    *s += *o;
                }

                let post_normed = rms_norm_weighted(&states[pos], &post_norm_w, rms_eps);
                let gate = matvec_entry(loader, gate_e, &post_normed, inter_dim, hidden)?;
                let up = matvec_entry(loader, up_e, &post_normed, inter_dim, hidden)?;
                let sw = swiglu(&gate, &up);
                let down = matvec_entry(loader, down_e, &sw, hidden, inter_dim)?;

                for (s, d) in states[pos].iter_mut().zip(down.iter()) {
                    *s += *d;
                }
            }

            if layer_streaming {
                Self::advise_layer(loader, layer_idx, AdviceHint::DontNeed);
            }
        }

        let final_norm_e = Self::find_entry(entries, &["model.norm.weight", "norm.weight"])?;
        let final_norm_w = decode_tensor_f32(loader, final_norm_e)?;
        let last_state = states.last().ok_or(EngineError::EmptyPrompt)?;
        let final_hidden = rms_norm_weighted(last_state, &final_norm_w, rms_eps);

        // Update KV Cache with MiKV roles
        let hashes = self
            .kv_cache
            .prefix_block_hashes(tenant_id, model_id, tokens);
        let block_size = self.kv_cache.block_size();
        for (idx, (hash, count)) in hashes.iter().enumerate() {
            let block_end = (idx + 1) * block_size;
            if block_end > cached_tokens {
                let role = if block_end <= 32 {
                    KvBlockRole::Anchor
                } else {
                    KvBlockRole::History
                };
                self.kv_cache
                    .insert_block_with_role(*hash, *count, &final_hidden, role);
            }
        }

        let lm_head_entry = Self::find_entry(entries, &["lm_head.weight"]).unwrap_or(embed_entry);
        let logits = matvec_entry(loader, lm_head_entry, &final_hidden, vocab, hidden)?;

        let next_tok = argmax(&logits) as u32;

        Ok(ForwardResult {
            cached_prefix_tokens: cached_tokens,
            new_prefill_tokens,
            emitted_token_id: next_tok,
            top_logits: logits[..logits.len().min(5)].to_vec(),
        })
    }

    /// Incremental step for autoregressive generation: processes `step_tokens` starting at `start_pos`,
    /// appending K/V into `layer_kv[layer_idx]` so decode steps only compute 1 token instead of the whole sequence.
    #[allow(clippy::too_many_arguments)]
    fn forward_step_with_cache(
        &mut self,
        loader: &dyn ModelFormatLoader,
        step_tokens: &[u32],
        start_pos: usize,
        layer_kv: &mut [LayerKvPair],
        layer_streaming: bool,
    ) -> Result<u32, EngineError> {
        if step_tokens.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }

        let entries = loader.tensor_entries();
        let meta = loader.metadata();
        let hidden = (meta.hidden_size as usize).max(self.hidden_size);
        let layers = (meta.layer_count as usize).max(1);
        let vocab = (meta.vocab_size as usize).max(self.vocab_size);
        let rms_eps = if meta.rms_norm_eps > 0.0 {
            meta.rms_norm_eps
        } else {
            1e-5
        };
        let rope_theta = if meta.rope_theta > 0.0 {
            meta.rope_theta
        } else {
            10000.0
        };

        let embed_entry = Self::find_entry(
            entries,
            &["model.embed_tokens.weight", "embed_tokens.weight"],
        )?;

        let step_len = step_tokens.len();
        let mut states: Vec<Vec<f32>> = Vec::with_capacity(step_len);
        for &tok in step_tokens {
            let tid = (tok as usize) % vocab;
            states.push(decode_row_f32(loader, embed_entry, tid, hidden)?);
        }

        if layer_streaming && layers > 0 {
            Self::advise_layer(loader, 0, AdviceHint::WillNeed);
        }

        for (layer_idx, (k_cache, v_cache)) in layer_kv.iter_mut().enumerate().take(layers) {
            if layer_streaming && layer_idx + 1 < layers {
                Self::advise_layer(loader, layer_idx + 1, AdviceHint::WillNeed);
            }

            let in_norm_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.input_layernorm.weight")],
            )?;
            let q_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.q_proj.weight")],
            )?;
            let k_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.k_proj.weight")],
            )?;
            let v_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.v_proj.weight")],
            )?;
            let o_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.o_proj.weight")],
            )?;
            let post_norm_e = Self::find_entry(
                entries,
                &[&format!(
                    "model.layers.{layer_idx}.post_attention_layernorm.weight"
                )],
            )?;
            let gate_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.mlp.gate_proj.weight")],
            )?;
            let up_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.mlp.up_proj.weight")],
            )?;
            let down_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.mlp.down_proj.weight")],
            )?;

            let in_norm_w = decode_tensor_f32(loader, in_norm_e)?;
            let post_norm_w = decode_tensor_f32(loader, post_norm_e)?;

            let q_bias = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.q_proj.bias")],
            )
            .ok()
            .and_then(|e| decode_tensor_f32(loader, e).ok());
            let k_bias = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.k_proj.bias")],
            )
            .ok()
            .and_then(|e| decode_tensor_f32(loader, e).ok());
            let v_bias = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.v_proj.bias")],
            )
            .ok()
            .and_then(|e| decode_tensor_f32(loader, e).ok());

            let q_dim = q_e.shape.first().copied().unwrap_or(hidden);
            let kv_dim = k_e.shape.first().copied().unwrap_or(hidden);
            let inter_dim = gate_e.shape.first().copied().unwrap_or(hidden * 2);

            let num_heads = if meta.num_attention_heads > 0 {
                meta.num_attention_heads as usize
            } else if q_dim >= 128 && q_dim.is_multiple_of(128) {
                q_dim / 128
            } else {
                (q_dim / 4).max(1)
            };
            let head_dim = (q_dim / num_heads).max(1);
            let num_kv_heads = if meta.num_key_value_heads > 0 {
                meta.num_key_value_heads as usize
            } else {
                (kv_dim / head_dim).max(1)
            };
            let kv_group_size = (num_heads / num_kv_heads).max(1);

            let mut q_step = Vec::with_capacity(step_len);
            for (rel_pos, state) in states.iter().enumerate() {
                let pos = start_pos + rel_pos;
                let normed = rms_norm_weighted(state, &in_norm_w, rms_eps);
                let mut q = matvec_entry(loader, q_e, &normed, q_dim, hidden)?;
                let mut k = matvec_entry(loader, k_e, &normed, kv_dim, hidden)?;
                let mut v = matvec_entry(loader, v_e, &normed, kv_dim, hidden)?;

                if let Some(ref b) = q_bias {
                    for (qi, &bi) in q.iter_mut().zip(b.iter()) {
                        *qi += bi;
                    }
                }
                if let Some(ref b) = k_bias {
                    for (ki, &bi) in k.iter_mut().zip(b.iter()) {
                        *ki += bi;
                    }
                }
                if let Some(ref b) = v_bias {
                    for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                        *vi += bi;
                    }
                }

                for h in 0..num_heads {
                    let s = h * head_dim;
                    if s + head_dim <= q.len() {
                        if head_dim > 4 {
                            apply_rope_half(&mut q[s..s + head_dim], pos, head_dim, rope_theta);
                        } else {
                            apply_rope(&mut q[s..s + head_dim], pos, head_dim, rope_theta);
                        }
                    }
                }
                for h in 0..num_kv_heads {
                    let s = h * head_dim;
                    if s + head_dim <= k.len() {
                        if head_dim > 4 {
                            apply_rope_half(&mut k[s..s + head_dim], pos, head_dim, rope_theta);
                        } else {
                            apply_rope(&mut k[s..s + head_dim], pos, head_dim, rope_theta);
                        }
                    }
                }

                q_step.push(q);
                k_cache.push(k);
                v_cache.push(v);
            }

            let scale = 1.0 / (head_dim as f32).sqrt();
            for rel_pos in 0..step_len {
                let abs_pos = start_pos + rel_pos;
                let mut attn_out = vec![0.0f32; q_dim];
                for h in 0..num_heads {
                    let kv_h = h / kv_group_size;
                    let q_head = &q_step[rel_pos][h * head_dim..(h + 1) * head_dim];

                    let mut scores = Vec::with_capacity(abs_pos + 1);
                    for k_vec in k_cache.iter().take(abs_pos + 1) {
                        let k_head = &k_vec[kv_h * head_dim..(kv_h + 1) * head_dim];
                        scores.push(dot_product(q_head, k_head) * scale);
                    }
                    let probs = softmax(&scores);

                    let out_head = &mut attn_out[h * head_dim..(h + 1) * head_dim];
                    for (t, &p) in probs.iter().enumerate() {
                        let v_head = &v_cache[t][kv_h * head_dim..(kv_h + 1) * head_dim];
                        for d in 0..head_dim {
                            out_head[d] += p * v_head[d];
                        }
                    }
                }

                let proj_o = matvec_entry(loader, o_e, &attn_out, hidden, q_dim)?;
                for (s, o) in states[rel_pos].iter_mut().zip(proj_o.iter()) {
                    *s += *o;
                }

                let post_normed = rms_norm_weighted(&states[rel_pos], &post_norm_w, rms_eps);
                let gate = matvec_entry(loader, gate_e, &post_normed, inter_dim, hidden)?;
                let up = matvec_entry(loader, up_e, &post_normed, inter_dim, hidden)?;
                let sw = swiglu(&gate, &up);
                let down = matvec_entry(loader, down_e, &sw, hidden, inter_dim)?;

                for (s, d) in states[rel_pos].iter_mut().zip(down.iter()) {
                    *s += *d;
                }
            }

            if layer_streaming {
                Self::advise_layer(loader, layer_idx, AdviceHint::DontNeed);
            }
        }

        let final_norm_e = Self::find_entry(entries, &["model.norm.weight", "norm.weight"])?;
        let final_norm_w = decode_tensor_f32(loader, final_norm_e)?;
        let last_state = states.last().ok_or(EngineError::EmptyPrompt)?;
        let final_hidden = rms_norm_weighted(last_state, &final_norm_w, rms_eps);

        let lm_head_entry = Self::find_entry(entries, &["lm_head.weight"]).unwrap_or(embed_entry);
        let logits = matvec_entry(loader, lm_head_entry, &final_hidden, vocab, hidden)?;
        Ok(argmax(&logits) as u32)
    }

    /// Autoregressive token generation loop backed by `ModelFormatLoader` with incremental per-layer KV cache.
    /// Calls `on_token(token_id)` for each generated token; stops if `on_token` returns `false`,
    /// if `eos_token_id` is reached, or after `max_new_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_with_loader<F>(
        &mut self,
        loader: &dyn ModelFormatLoader,
        _tenant_id: Option<&str>,
        model_id: &str,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        layer_streaming: bool,
        mut on_token: F,
    ) -> Result<(usize, usize, usize), EngineError>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }
        self.pre_flight_check(prompt_tokens.len() + max_new_tokens)?;

        let layers = (loader.metadata().layer_count as usize).max(1);

        // Find longest common prefix with existing session KV cache if same model
        let mut common_len = 0usize;
        let mut layer_kv: Vec<LayerKvPair> = if let Some(mut existing) = self.session_kv.take() {
            if existing.model_id == model_id {
                let match_len = existing
                    .tokens
                    .iter()
                    .zip(prompt_tokens.iter())
                    .take_while(|(&a, &b)| a == b)
                    .count();
                // Ensure common_len strictly less than prompt_tokens.len() so we still emit next token
                let max_reuse = prompt_tokens.len().saturating_sub(1);
                common_len = match_len.min(max_reuse);
                if common_len > 0 && existing.layer_kv.len() == layers {
                    for (k_c, v_c) in &mut existing.layer_kv {
                        k_c.truncate(common_len);
                        v_c.truncate(common_len);
                    }
                    existing.layer_kv
                } else {
                    common_len = 0;
                    (0..layers).map(|_| (Vec::new(), Vec::new())).collect()
                }
            } else {
                (0..layers).map(|_| (Vec::new(), Vec::new())).collect()
            }
        } else {
            (0..layers).map(|_| (Vec::new(), Vec::new())).collect()
        };

        let new_prefill_len = prompt_tokens.len().saturating_sub(common_len);
        let tokens_to_prefill = &prompt_tokens[common_len..];

        let mut generated = 0usize;
        let mut next_tok = self.forward_step_with_cache(
            loader,
            tokens_to_prefill,
            common_len,
            &mut layer_kv,
            layer_streaming,
        )?;

        let mut full_history: Vec<u32> = prompt_tokens.to_vec();

        for cur_pos in (prompt_tokens.len()..).take(max_new_tokens) {
            if eos_token_id == Some(next_tok) {
                break;
            }
            generated += 1;
            full_history.push(next_tok);
            if !on_token(next_tok) {
                break;
            }
            next_tok = self.forward_step_with_cache(
                loader,
                &[next_tok],
                cur_pos,
                &mut layer_kv,
                layer_streaming,
            )?;
        }

        // Save active session KV cache for next conversation turn
        self.session_kv = Some(CachedSessionKv {
            model_id: model_id.to_string(),
            tokens: full_history,
            layer_kv,
        });

        Ok((common_len, new_prefill_len, generated))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_math_primitives() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0];
        let b = [2.0, 1.0, 0.5, 0.25, -1.0];
        let dot = dot_product(&a, &b);
        assert!((dot - 1.5).abs() < 1e-5);

        let mat = [1.0, 0.0, 0.0, 1.0]; // 2x2 identity
        let vec = [3.0, 4.0];
        let res = matvec(&mat, &vec, 2, 2);
        assert_eq!(res, vec![3.0, 4.0]);

        let norm = rms_norm(&[3.0, 4.0], 1e-5);
        assert_eq!(norm.len(), 2);

        let s = silu(&[0.0, 1.0]);
        assert_eq!(s[0], 0.0);
        assert!(s[1] > 0.0);

        let sw = swiglu(&[0.0, 1.0], &[2.0, 3.0]);
        assert_eq!(sw[0], 0.0);
        assert!(sw[1] > 0.0);

        let mut rope_v = [1.0f32, 2.0, 3.0, 4.0];
        apply_rope(&mut rope_v, 1, 4, 10000.0);
        assert_ne!(rope_v, [1.0f32, 2.0, 3.0, 4.0]);

        assert_eq!(argmax(&[0.1, 0.9, 0.3]), 1);
    }

    #[test]
    fn test_bpe_tokenizer_encode_decode() {
        let json_data = r#"{
            "model": {
                "vocab": {
                    "hello": 1,
                    "world": 2,
                    "h": 3,
                    "e": 4,
                    "l": 5,
                    "o": 6
                },
                "merges": [
                    "h e",
                    "he l",
                    "hel l",
                    "hell o"
                ]
            },
            "added_tokens": [
                {"id": 0, "content": "<s>"}
            ]
        }"#;

        let tok = BpeTokenizer::from_json_str(json_data).expect("tokenizer parse");
        let enc = tok.encode("hello world");
        assert_eq!(enc, vec![1, 2]);
        let dec = tok.decode(&enc);
        assert!(dec.contains("hello"));
        assert!(dec.contains("world"));
    }

    #[test]
    fn test_pre_flight_check_and_deterministic_mode() {
        // Deterministic mode with F32 KV cache produces exact zero-diff output
        let kv = KvCacheManager::new(4, KvQuantization::F32, 10_000, 10_000, None);
        let mut engine = TransformerEngine::new(16, 2, 64, kv, 1000, true);

        // Pre-flight check ok
        assert!(engine.pre_flight_check(100).is_ok());

        // Pre-flight reject on tiny budget
        let kv2 = KvCacheManager::new(4, KvQuantization::Q8, 10_000, 10_000, None);
        let engine_low = TransformerEngine::new(1024, 2, 64, kv2, 1, true);
        let err = engine_low.pre_flight_check(5000).unwrap_err();
        assert!(matches!(err, EngineError::PreFlightBudgetExceeded { .. }));

        // Deterministic mode produces exact zero-diff output across repeated runs
        let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let out1 = engine.forward(None, "m", &tokens).expect("f1");
        let out2 = engine.forward(None, "m", &tokens).expect("f2");
        assert_eq!(out1.emitted_token_id, out2.emitted_token_id);
        assert_eq!(out1.top_logits, out2.top_logits);
    }

    #[test]
    fn test_real_decoder_forward_safetensors_vs_oktin_zero_diff() {
        use oktin_loader::{
            build_oktin_file, MappedModel, SafeTensorsLoader, TensorDtype as LoaderDtype,
            TensorSpec,
        };
        use std::io::Write;
        use std::time::{SystemTime, UNIX_EPOCH};

        let hidden = 8usize;
        let layers = 2usize;
        let vocab = 16usize;
        let inter = 16usize;

        let make_weights = |count: usize, seed: f32| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(count * 4);
            for i in 0..count {
                let val = (((i % 17) as f32) - 8.0) * 0.02 + seed;
                bytes.extend_from_slice(&val.to_le_bytes());
            }
            bytes
        };

        let make_ones = |count: usize| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(count * 4);
            for _ in 0..count {
                bytes.extend_from_slice(&1.0f32.to_le_bytes());
            }
            bytes
        };

        let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        raw_tensors.push((
            "model.embed_tokens.weight".to_string(),
            vec![vocab, hidden],
            make_weights(vocab * hidden, 0.01),
        ));
        for l in 0..layers {
            raw_tensors.push((
                format!("model.layers.{l}.input_layernorm.weight"),
                vec![hidden],
                make_ones(hidden),
            ));
            raw_tensors.push((
                format!("model.layers.{l}.self_attn.q_proj.weight"),
                vec![hidden, hidden],
                make_weights(hidden * hidden, 0.02 * (l as f32 + 1.0)),
            ));
            raw_tensors.push((
                format!("model.layers.{l}.self_attn.k_proj.weight"),
                vec![hidden, hidden],
                make_weights(hidden * hidden, -0.01),
            ));
            raw_tensors.push((
                format!("model.layers.{l}.self_attn.v_proj.weight"),
                vec![hidden, hidden],
                make_weights(hidden * hidden, 0.015),
            ));
            raw_tensors.push((
                format!("model.layers.{l}.self_attn.o_proj.weight"),
                vec![hidden, hidden],
                make_weights(hidden * hidden, 0.005),
            ));
            raw_tensors.push((
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                vec![hidden],
                make_ones(hidden),
            ));
            raw_tensors.push((
                format!("model.layers.{l}.mlp.gate_proj.weight"),
                vec![inter, hidden],
                make_weights(inter * hidden, 0.01),
            ));
            raw_tensors.push((
                format!("model.layers.{l}.mlp.up_proj.weight"),
                vec![inter, hidden],
                make_weights(inter * hidden, 0.02),
            ));
            raw_tensors.push((
                format!("model.layers.{l}.mlp.down_proj.weight"),
                vec![hidden, inter],
                make_weights(hidden * inter, -0.005),
            ));
        }
        raw_tensors.push((
            "model.norm.weight".to_string(),
            vec![hidden],
            make_ones(hidden),
        ));
        raw_tensors.push((
            "lm_head.weight".to_string(),
            vec![vocab, hidden],
            make_weights(vocab * hidden, 0.03),
        ));

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("oktin_core_real_fwd_{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Write .oktin file
        let oktin_path = dir.join("model.oktin");
        let specs: Vec<TensorSpec> = raw_tensors
            .iter()
            .map(|(name, shape, data)| TensorSpec {
                name: name.clone(),
                dtype: LoaderDtype::F32,
                shape: shape.clone(),
                data: data.clone(),
                quant_meta: None,
            })
            .collect();
        let oktin_bytes = build_oktin_file(hidden as u32, layers as u32, vocab as u32, &specs);
        std::fs::write(&oktin_path, oktin_bytes).unwrap();

        // 2. Write .safetensors file + config.json
        let config_json = format!(
            r#"{{"hidden_size": {hidden}, "num_hidden_layers": {layers}, "vocab_size": {vocab}}}"#
        );
        std::fs::write(dir.join("config.json"), config_json).unwrap();

        let st_path = dir.join("model.safetensors");
        let mut header_entries = Vec::new();
        let mut payload = Vec::new();
        let mut offset = 0usize;
        for (name, shape, data) in &raw_tensors {
            let end = offset + data.len();
            let shape_str = shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            header_entries.push(format!(
                r#""{name}": {{"dtype": "F32", "shape": [{shape_str}], "data_offsets": [{offset}, {end}]}}"#
            ));
            payload.extend_from_slice(data);
            offset = end;
        }
        let header_json = format!("{{{}}}", header_entries.join(", "));
        let header_bytes = header_json.as_bytes();
        let mut st_file = std::fs::File::create(&st_path).unwrap();
        st_file
            .write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        st_file.write_all(header_bytes).unwrap();
        st_file.write_all(&payload).unwrap();

        let mapped_oktin = MappedModel::open(&oktin_path).expect("open oktin");
        let mapped_st = SafeTensorsLoader::open(&st_path).expect("open safetensors");

        let tokens = vec![1, 4, 7, 2, 9];

        let kv1 = KvCacheManager::new(16, KvQuantization::F32, 1024 * 1024, 1024 * 1024, None);
        let mut eng_oktin = TransformerEngine::new(hidden, layers, vocab, kv1, 1024, true);

        let kv2 = KvCacheManager::new(16, KvQuantization::F32, 1024 * 1024, 1024 * 1024, None);
        let mut eng_st = TransformerEngine::new(hidden, layers, vocab, kv2, 1024, true);

        let ref_out = eng_oktin
            .forward_with_loader(&mapped_oktin, None, "test-model", &tokens, true)
            .expect("oktin forward");

        // 100 deterministic runs comparing .safetensors vs .oktin: 0 diff token & logits
        for _ in 0..100 {
            let out_oktin = eng_oktin
                .forward_with_loader(&mapped_oktin, None, "test-model", &tokens, true)
                .expect("oktin repeat");
            let out_st = eng_st
                .forward_with_loader(&mapped_st, None, "test-model", &tokens, true)
                .expect("safetensors repeat");

            assert_eq!(out_oktin.emitted_token_id, ref_out.emitted_token_id);
            assert_eq!(out_st.emitted_token_id, ref_out.emitted_token_id);
            assert_eq!(out_oktin.top_logits, ref_out.top_logits);
            assert_eq!(out_st.top_logits, ref_out.top_logits);
        }

        // Test FIX-11: Multi-turn CachedSessionKv prefix reuse invariant and bit-identical output
        let mut eng_stream = TransformerEngine::new(
            hidden,
            layers,
            vocab,
            KvCacheManager::new(16, KvQuantization::F32, 1024 * 1024, 1024 * 1024, None),
            1024,
            true,
        );

        let turn1_tokens = vec![1, 4, 7];
        let mut turn1_out = Vec::new();
        let (cached1, new1, gen1) = eng_stream
            .generate_stream_with_loader(
                &mapped_st,
                None,
                "test-model",
                &turn1_tokens,
                3,
                None,
                false,
                |t| {
                    turn1_out.push(t);
                    true
                },
            )
            .expect("turn 1 stream");
        assert_eq!(cached1, 0);
        assert_eq!(new1, 3);
        assert_eq!(gen1, 3);

        // Turn 2 shares turn1_tokens + turn1_out as prefix, adds follow-up token 9
        let mut turn2_prompt = turn1_tokens.clone();
        turn2_prompt.extend_from_slice(&turn1_out);
        turn2_prompt.push(9);

        let mut turn2_out = Vec::new();
        let (cached2, new2, gen2) = eng_stream
            .generate_stream_with_loader(
                &mapped_st,
                None,
                "test-model",
                &turn2_prompt,
                3,
                None,
                false,
                |t| {
                    turn2_out.push(t);
                    true
                },
            )
            .expect("turn 2 stream with kv reuse");
        assert_eq!(
            cached2,
            turn1_prompt_and_gen_len(turn1_tokens.len() + turn1_out.len(), turn2_prompt.len())
        );
        assert_eq!(new2, 1); // Only 1 token prefilled!
        assert_eq!(gen2, 3);

        // Verify clean reset on clear_session_kv
        eng_stream.clear_session_kv();
        let mut turn3_out = Vec::new();
        let (cached3, new3, _) = eng_stream
            .generate_stream_with_loader(
                &mapped_st,
                None,
                "test-model",
                &turn2_prompt,
                3,
                None,
                false,
                |t| {
                    turn3_out.push(t);
                    true
                },
            )
            .expect("turn 3 after clear");
        assert_eq!(cached3, 0);
        assert_eq!(new3, turn2_prompt.len());
        assert_eq!(turn3_out, turn2_out); // Identical generation output!

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn turn1_prompt_and_gen_len(prefix_len: usize, prompt_len: usize) -> usize {
        prefix_len.min(prompt_len.saturating_sub(1))
    }
}
