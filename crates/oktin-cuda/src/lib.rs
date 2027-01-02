use std::fmt;
use std::process::Command;

pub mod mini_blas;
pub mod nvfp4;
pub mod nvrtc;
#[cfg(oktin_blackwell)]
pub mod qwen4;
pub mod resident;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Hybrid,
}

impl DeviceMode {
    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "gpu" | "cuda" => Self::Gpu,
            "hybrid" | "auto" => Self::Hybrid,
            _ => Self::Cpu,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Hybrid => "hybrid",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CudaDeviceInfo {
    pub device_id: i32,
    pub available: bool,
    pub name: String,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
    pub driver_version: String,
    pub compute_cap: String,
    pub has_tensor_cores: bool,
    pub has_dp4a: bool,
}

/// Classifies NVIDIA GPU compute capabilities (`sm_61+`) for `__dp4a` and Tensor Core (HMMA)
/// availability. Turing non-HMMA cards (`GTX 16*`, `MX450/550`, `T400..T2000`) report `sm_75`
/// just like RTX 20xx (`TU10x`), so we inspect the model name to distinguish them accurately.
pub fn classify_gpu_caps(
    name: &str,
    compute_cap: &str,
) -> (bool /* has_tensor_cores */, bool /* has_dp4a */) {
    let sm = compute_cap
        .trim()
        .strip_prefix("sm_")
        .or_else(|| compute_cap.trim().strip_prefix("compute_"))
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    let has_dp4a = sm >= 61;
    if sm < 70 {
        return (false, has_dp4a);
    }
    if sm == 75 {
        let upper = name.to_ascii_uppercase();
        let is_non_hmma_turing = upper.contains("GTX 16")
            || upper.contains("GTX16")
            || upper.contains("MX450")
            || upper.contains("MX550")
            || upper.contains("QUADRO T400")
            || upper.contains("QUADRO T500")
            || upper.contains("QUADRO T600")
            || upper.contains("QUADRO T1000")
            || upper.contains("QUADRO T1200")
            || upper.contains("QUADRO T2000")
            || upper.contains("NVIDIA T400")
            || upper.contains("NVIDIA T500")
            || upper.contains("NVIDIA T600")
            || upper.contains("NVIDIA T1000")
            || upper.contains("NVIDIA T1200")
            || upper.contains("NVIDIA T2000");
        return (!is_non_hmma_turing, true);
    }
    (true, has_dp4a)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuStagePlan {
    pub device_id: i32,
    pub start_layer: usize,
    pub end_layer: usize,
    pub usable_vram_mb: u64,
}

/// Plans zero-NCCL layer-split pipeline parallelism across 1+ CUDA GPUs.
/// Reserves `embed_reserve_mb` on GPU 0 and `lm_head_reserve_mb` on the last GPU.
/// Returns `(stages, cpu_overflow_layers)`.
pub fn plan_multi_gpu_layer_split(
    devices: &[CudaDeviceInfo],
    total_layers: usize,
    mb_per_layer: u64,
    embed_reserve_mb: u64,
    lm_head_reserve_mb: u64,
    explicit_split: Option<&[f32]>,
) -> (Vec<GpuStagePlan>, usize) {
    let available: Vec<&CudaDeviceInfo> = devices.iter().filter(|d| d.available).collect();
    if available.is_empty() || total_layers == 0 {
        return (Vec::new(), total_layers);
    }
    let layer_mb = mb_per_layer.max(1);
    let mut caps: Vec<usize> = Vec::with_capacity(available.len());
    for (idx, d) in available.iter().enumerate() {
        let mut reserve = CUDA_CONTEXT_OVERHEAD_MB;
        if idx == 0 {
            reserve += embed_reserve_mb;
        }
        if idx + 1 == available.len() {
            reserve += lm_head_reserve_mb;
        }
        let usable = d
            .free_vram_mb
            .saturating_sub(reserve)
            .saturating_mul(100 - DRIVER_ALLOC_ROUNDING_PCT)
            / 100;
        caps.push((usable / layer_mb) as usize);
    }

    let mut targets = if let Some(weights) = explicit_split
        && weights.len() == available.len()
    {
        let sum: f32 = weights.iter().copied().filter(|w| *w > 0.0).sum();
        if sum > 0.0 {
            let mut rem = total_layers;
            let mut t = Vec::with_capacity(available.len());
            for (idx, &w) in weights.iter().enumerate() {
                let want = if idx + 1 == available.len() {
                    rem
                } else {
                    ((total_layers as f32) * (w.max(0.0) / sum)).round() as usize
                };
                let assigned = want.min(caps[idx]).min(rem);
                t.push(assigned);
                rem = rem.saturating_sub(assigned);
            }
            t
        } else {
            caps.clone()
        }
    } else {
        // Auto proportional to free layer capacity across all GPUs.
        let total_cap: usize = caps.iter().sum();
        if total_cap == 0 {
            vec![0; available.len()]
        } else if total_cap <= total_layers {
            caps.clone()
        } else {
            let mut rem = total_layers;
            let mut t = Vec::with_capacity(available.len());
            for (idx, &c) in caps.iter().enumerate() {
                let want = if idx + 1 == available.len() {
                    rem
                } else {
                    ((total_layers as f64) * (c as f64 / total_cap as f64)).round() as usize
                };
                let assigned = want.min(c).min(rem);
                t.push(assigned);
                rem = rem.saturating_sub(assigned);
            }
            t
        }
    };

    // Redistribute any rounding remainder to GPUs with spare capacity.
    let mut assigned_sum: usize = targets.iter().sum();
    if assigned_sum < total_layers {
        for idx in 0..available.len() {
            let spare = caps[idx].saturating_sub(targets[idx]);
            let add = spare.min(total_layers - assigned_sum);
            targets[idx] += add;
            assigned_sum += add;
            if assigned_sum >= total_layers {
                break;
            }
        }
    }

    let mut stages = Vec::new();
    let mut cursor = 0usize;
    for (idx, &count) in targets.iter().enumerate() {
        if count > 0 {
            stages.push(GpuStagePlan {
                device_id: available[idx].device_id,
                start_layer: cursor,
                end_layer: cursor + count,
                usable_vram_mb: available[idx]
                    .free_vram_mb
                    .saturating_sub(CUDA_CONTEXT_OVERHEAD_MB),
            });
            cursor += count;
        }
    }
    let overflow = total_layers.saturating_sub(cursor);
    (stages, overflow)
}

impl CudaDeviceInfo {
    pub fn detect() -> Self {
        Self::detect_all()
            .into_iter()
            .next()
            .unwrap_or_else(|| Self {
                device_id: 0,
                available: false,
                name: "None".to_string(),
                total_vram_mb: 0,
                free_vram_mb: 0,
                driver_version: "none".to_string(),
                compute_cap: "none".to_string(),
                has_tensor_cores: false,
                has_dp4a: false,
            })
    }

    pub fn detect_all() -> Vec<Self> {
        let smi_list = query_nvidia_smi_all();
        #[cfg(feature = "cuda")]
        {
            if std::env::var("OKTIN_CUDA_SPIN").as_deref() != Ok("1") {
                // SAFETY: Configures CUDA host sync schedule before context creation; benign no-op if already active.
                let _ = unsafe { ffi::oktin_cuda_enable_blocking_sync() };
            }
            let count = unsafe { ffi::oktin_cuda_device_count() };
            if count > 0 {
                let mut out = Vec::with_capacity(count as usize);
                for dev in 0..count {
                    let mut free_b: usize = 0;
                    let mut total_b: usize = 0;
                    let _ =
                        unsafe { ffi::oktin_cuda_mem_info_device(dev, &mut free_b, &mut total_b) };
                    let smi = smi_list.get(dev as usize);
                    // Jetson exposes shared memory as N/A (parsed as zero) in
                    // nvidia-smi. Use the CUDA runtime memory pair in this case.
                    let memory = smi.filter(|s| s.1 > 0);
                    let name = smi
                        .map(|s| s.0.clone())
                        .unwrap_or_else(|| format!("NVIDIA CUDA GPU {dev}"));
                    let compute_cap = smi
                        .map(|s| s.4.clone())
                        .unwrap_or_else(|| "unknown".to_string());
                    let (has_tensor_cores, has_dp4a) = classify_gpu_caps(&name, &compute_cap);
                    out.push(Self {
                        device_id: dev,
                        available: true,
                        name,
                        total_vram_mb: memory.map(|s| s.1).unwrap_or((total_b >> 20) as u64),
                        free_vram_mb: memory.map(|s| s.2).unwrap_or((free_b >> 20) as u64),
                        driver_version: smi
                            .map(|s| s.3.clone())
                            .unwrap_or_else(|| "unknown".to_string()),
                        compute_cap,
                        has_tensor_cores,
                        has_dp4a,
                    });
                }
                return out;
            }
        }

        if !smi_list.is_empty() {
            return smi_list
                .into_iter()
                .enumerate()
                .map(|(idx, (name, total_mb, free_mb, driver, compute_cap))| {
                    let (has_tensor_cores, has_dp4a) = classify_gpu_caps(&name, &compute_cap);
                    Self {
                        device_id: idx as i32,
                        available: true,
                        name,
                        total_vram_mb: total_mb,
                        free_vram_mb: free_mb,
                        driver_version: driver,
                        compute_cap,
                        has_tensor_cores,
                        has_dp4a,
                    }
                })
                .collect();
        }
        Vec::new()
    }
}

fn format_compute_cap(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some((major, minor)) = trimmed.split_once('.')
        && !major.is_empty()
        && !minor.is_empty()
        && major.chars().all(|c| c.is_ascii_digit())
        && minor.chars().all(|c| c.is_ascii_digit())
    {
        return format!("sm_{major}{minor}");
    }
    if trimmed.starts_with("sm_") {
        return trimmed.to_string();
    }
    "unknown".to_string()
}

fn query_nvidia_smi_all() -> Vec<(String, u64, u64, String, String)> {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .filter_map(|raw| {
            let line = raw.trim();
            if line.is_empty() {
                return None;
            }
            let cols: Vec<&str> = line.split(',').map(str::trim).collect();
            if cols.len() < 4 {
                return None;
            }
            let name = cols[0].to_string();
            let total_mb = cols[1].parse::<u64>().unwrap_or(0);
            let free_mb = cols[2].parse::<u64>().unwrap_or(0);
            let driver = cols[3].to_string();
            let compute_cap = cols
                .get(4)
                .map(|s| format_compute_cap(s))
                .unwrap_or_else(|| "unknown".to_string());
            Some((name, total_mb, free_mb, driver, compute_cap))
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct VramBudget {
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
    pub safety_margin_mb: u64,
    pub usable_vram_mb: u64,
}

pub const CUDA_CONTEXT_OVERHEAD_MB: u64 = 280;
pub const DRIVER_ALLOC_ROUNDING_PCT: u64 = 3;

impl VramBudget {
    pub fn from_info(info: &CudaDeviceInfo, safety_margin_mb: u64) -> Self {
        let margin = safety_margin_mb.max(256);
        let usable = info.free_vram_mb.saturating_sub(margin);
        Self {
            total_vram_mb: info.total_vram_mb,
            free_vram_mb: info.free_vram_mb,
            safety_margin_mb: margin,
            usable_vram_mb: usable,
        }
    }

    /// Computes VRAM budget including explicit CUDA driver/context reserve and safety margin.
    pub fn from_info_with_rounding(info: &CudaDeviceInfo, extra_reserve_mb: u64) -> Self {
        let margin = CUDA_CONTEXT_OVERHEAD_MB.saturating_add(extra_reserve_mb);
        Self::from_info(info, margin)
    }

    /// Computes how many transformer layers can reside on GPU VRAM vs streamed on CPU RAM.
    pub fn plan_layer_offload(&self, total_layers: usize, mb_per_layer: u64) -> (usize, usize) {
        if total_layers == 0 || mb_per_layer == 0 || self.usable_vram_mb == 0 {
            return (0, total_layers);
        }
        let max_gpu = (self.usable_vram_mb / mb_per_layer) as usize;
        let gpu_layers = max_gpu.min(total_layers);
        let cpu_layers = total_layers.saturating_sub(gpu_layers);
        (gpu_layers, cpu_layers)
    }

    /// Like `plan_layer_offload`, but pads each layer by `DRIVER_ALLOC_ROUNDING_PCT` to guard
    /// against CUDA driver allocation alignment rounding on tight 4 GB GPUs.
    pub fn plan_layer_offload_guarded(
        &self,
        total_layers: usize,
        mb_per_layer: u64,
    ) -> (usize, usize) {
        if total_layers == 0 || mb_per_layer == 0 || self.usable_vram_mb == 0 {
            return (0, total_layers);
        }
        let rounded_mb = mb_per_layer.saturating_add(
            mb_per_layer
                .saturating_mul(DRIVER_ALLOC_ROUNDING_PCT)
                .div_ceil(100),
        );
        self.plan_layer_offload(total_layers, rounded_mb.max(1))
    }
}

#[derive(Debug)]
pub enum CudaError {
    NotCompiledWithCuda,
    DeviceUnavailable,
    OutOfMemory { requested_mb: u64, usable_mb: u64 },
    KernelError(i32),
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotCompiledWithCuda => {
                write!(f, "oktin-cuda compiled without --features cuda")
            }
            Self::DeviceUnavailable => write!(f, "No CUDA GPU device detected"),
            Self::OutOfMemory {
                requested_mb,
                usable_mb,
            } => write!(
                f,
                "VRAM safety margin exceeded: requested {requested_mb} MB > usable {usable_mb} MB"
            ),
            Self::KernelError(code) => write!(f, "CUDA runtime/kernel error code {code}"),
        }
    }
}

impl std::error::Error for CudaError {}

/// Runs a lightweight live CUDA kernel parity suite on the active NVIDIA GPU against scalar CPU references.
///
/// Returns per-op `(op_name, max_abs_err)` on success, or an explicit [`CudaError`] if
/// CUDA is not compiled, no NVIDIA GPU is available, or any kernel exceeds tolerance.
pub fn run_live_cuda_parity() -> Result<Vec<(&'static str, f32)>, CudaError> {
    #[cfg(not(feature = "cuda"))]
    {
        Err(CudaError::NotCompiledWithCuda)
    }
    #[cfg(feature = "cuda")]
    {
        let dev = CudaDevice::new(256)?;
        let mut results: Vec<(&'static str, f32)> = Vec::new();

        // 1. argmax_sample
        let logits = vec![0.1f32, -0.5, 4.2, 1.8, 3.9];
        let got_idx = dev.argmax_sample(&logits)?;
        if got_idx != 2 {
            return Err(CudaError::KernelError(-1));
        }
        results.push(("cuda_argmax_sample", 0.0));

        // 2. swiglu_silu_mul
        let gate = vec![0.0f32, 1.0, -1.0, 2.0];
        let up = vec![2.0f32, 3.0, 4.0, 0.5];
        let sw_gpu = dev.swiglu_silu_mul(&gate, &up)?;
        let mut sw_err = 0.0f32;
        for (i, (&g, &u)) in gate.iter().zip(up.iter()).enumerate() {
            let expected = (g / (1.0 + (-g).exp())) * u;
            let got = sw_gpu[i];
            if !got.is_finite() || !expected.is_finite() {
                return Err(CudaError::KernelError(-2));
            }
            sw_err = sw_err.max((got - expected).abs());
        }
        if sw_err > 1e-5 {
            return Err(CudaError::KernelError(-2));
        }
        results.push(("cuda_swiglu_silu_mul", sw_err));

        // 3. bf16_gemv_matmul
        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let w_bf16 = vec![
            f32_to_bf16(1.0),
            f32_to_bf16(2.0),
            f32_to_bf16(3.0),
            f32_to_bf16(4.0),
            f32_to_bf16(-1.0),
            f32_to_bf16(0.5),
            f32_to_bf16(2.0),
            f32_to_bf16(1.0),
        ];
        let x = vec![2.0f32, 1.0, 0.5, 0.25];
        let gemv_gpu = dev.gemv_bf16(&w_bf16, &x, 1, 2, 4)?;
        let gemv_ref = [6.5f32, -0.25f32];
        let mut gemv_err = 0.0f32;
        for (&got, &expected) in gemv_gpu.iter().zip(gemv_ref.iter()) {
            if !got.is_finite() || !expected.is_finite() {
                return Err(CudaError::KernelError(-3));
            }
            gemv_err = gemv_err.max((got - expected).abs());
        }
        if gemv_err > 1e-3 {
            return Err(CudaError::KernelError(-3));
        }
        results.push(("cuda_gemv_bf16", gemv_err));

        // 4. bf16_rmsnorm
        let norm_w = vec![f32_to_bf16(1.0); 4];
        let norm_gpu = dev.rmsnorm_bf16(&x, &norm_w, 4, 1e-5)?;
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / 4.0;
        let inv_rms = 1.0 / (mean_sq + 1e-5).sqrt();
        let mut rms_err = 0.0f32;
        for (i, &got) in norm_gpu.iter().enumerate() {
            let expected = x[i] * inv_rms;
            if !got.is_finite() || !expected.is_finite() {
                return Err(CudaError::KernelError(-4));
            }
            rms_err = rms_err.max((got - expected).abs());
        }
        if rms_err > 1e-3 {
            return Err(CudaError::KernelError(-4));
        }
        results.push(("cuda_rmsnorm_bf16", rms_err));

        Ok(results)
    }
}

pub trait DeviceBackend {
    fn name(&self) -> &str;
    fn rmsnorm_bf16(
        &self,
        x: &[f32],
        weight_bf16: &[u16],
        hidden: usize,
        eps: f32,
    ) -> Result<Vec<f32>, CudaError>;
    fn gemv_bf16(
        &self,
        weight_bf16: &[u16],
        x: &[f32],
        batch: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Vec<f32>, CudaError>;
    fn rope_apply(
        &self,
        vec: &mut [f32],
        num_heads: usize,
        head_dim: usize,
        pos: usize,
        theta: f32,
    ) -> Result<(), CudaError>;
    fn swiglu_silu_mul(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, CudaError>;
    fn argmax_sample(&self, logits: &[f32]) -> Result<u32, CudaError>;
}

#[cfg(feature = "cuda")]
mod ffi {
    use std::ffi::c_void;

    unsafe extern "C" {
        pub fn oktin_cuda_device_count() -> i32;
        pub fn oktin_cuda_enable_blocking_sync() -> i32;
        pub fn oktin_cuda_mem_info_device(
            dev: i32,
            free_bytes: *mut usize,
            total_bytes: *mut usize,
        ) -> i32;
        pub fn oktin_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn oktin_cuda_synchronize() -> i32;
        pub fn oktin_cuda_reset_device() -> i32;

        pub fn oktin_bf16_rmsnorm(
            d_x: *const f32,
            d_weight_bf16: *const c_void,
            d_out: *mut f32,
            rows: i32,
            hidden: i32,
            eps: f32,
        ) -> i32;

        pub fn oktin_bf16_gemv_matmul(
            d_weight_bf16: *const c_void,
            d_x: *const f32,
            d_out: *mut f32,
            batch: i32,
            out_dim: i32,
            in_dim: i32,
        ) -> i32;

        pub fn oktin_rope_apply(
            d_vec: *mut f32,
            num_heads: i32,
            head_dim: i32,
            pos: i32,
            theta: f32,
        ) -> i32;

        pub fn oktin_swiglu_silu_mul(
            d_gate: *const f32,
            d_up: *const f32,
            d_out: *mut f32,
            n: i32,
        ) -> i32;

        pub fn oktin_gqa_attention_kv(
            d_q: *const f32,
            d_k_cache: *const f32,
            d_v_cache: *const f32,
            d_out: *mut f32,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            seq_len: i32,
            scale: f32,
        ) -> i32;

        pub fn oktin_argmax_sample(d_logits: *const f32, n: i32, d_out_idx: *mut u32) -> i32;

        pub fn oktin_launch_causal_conv1d_silu_f32(
            d_input: *const f32,
            d_conv_state: *mut f32,
            d_weight: *const f32,
            d_bias: *const f32,
            conv_dim: i32,
            kernel_size: i32,
            d_out: *mut f32,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        pub fn oktin_launch_deltanet_recurrent_step_f32(
            d_state: *mut f32,
            d_q: *const f32,
            d_k: *const f32,
            d_v: *const f32,
            d_a_raw: *const f32,
            d_b_raw: *const f32,
            d_a_log: *const f32,
            d_dt_bias: *const f32,
            num_heads: i32,
            head_dim: i32,
            d_out: *mut f32,
        ) -> i32;

        #[cfg(feature = "trellis-mul1")]
        pub fn oktin_mul1_gemv_dp4a(
            d_states: *const u32,
            d_scales: *const f32,
            d_q_act: *const i8,
            act_scale: f32,
            d_out: *mut f32,
            out_dim: i32,
            in_dim: i32,
            apply_deferred_bias: i32,
        ) -> i32;
    }
}

pub struct CudaDevice {
    pub info: CudaDeviceInfo,
    pub budget: VramBudget,
}

/// Parameters for [`CudaDevice::mul1_gemv_dp4a`].
#[cfg(all(feature = "cuda", feature = "trellis-mul1"))]
pub struct Mul1GemvParams<'a> {
    pub states: &'a [u32],
    pub scales: &'a [f32],
    pub q_act: &'a [i8],
    pub act_scale: f32,
    pub out_dim: usize,
    pub in_dim: usize,
    pub apply_deferred_bias: bool,
}

/// Parameters for [`CudaDevice::gqa_attention_kv`].
#[cfg(feature = "cuda")]
pub struct GqaAttentionParams<'a> {
    pub q: &'a [f32],
    pub k_cache: &'a [f32],
    pub v_cache: &'a [f32],
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    pub scale: f32,
}

impl CudaDevice {
    pub fn new(safety_margin_mb: u64) -> Result<Self, CudaError> {
        let info = CudaDeviceInfo::detect();
        if !info.available {
            return Err(CudaError::DeviceUnavailable);
        }
        let budget = VramBudget::from_info(&info, safety_margin_mb);
        Ok(Self { info, budget })
    }

    pub fn release_device(&self) {
        #[cfg(feature = "cuda")]
        unsafe {
            let _ = ffi::oktin_cuda_reset_device();
        }
    }

    /// Parameters for [`CudaDevice::mul1_gemv_dp4a`].
    #[cfg(all(feature = "cuda", feature = "trellis-mul1"))]
    pub fn mul1_gemv_dp4a(&self, params: Mul1GemvParams<'_>) -> Result<Vec<f32>, CudaError> {
        use crate::resident::DeviceBuf;
        use std::ffi::c_void;
        let Mul1GemvParams {
            states,
            scales,
            q_act,
            act_scale,
            out_dim,
            in_dim,
            apply_deferred_bias,
        } = params;
        if out_dim == 0 || in_dim == 0 || !out_dim.is_multiple_of(16) || !in_dim.is_multiple_of(16)
        {
            return Err(CudaError::KernelError(-1));
        }
        let n_tiles = (out_dim / 16) * (in_dim / 16);
        if states.len() != n_tiles * 64 || scales.len() != n_tiles || q_act.len() != in_dim {
            return Err(CudaError::KernelError(-1));
        }
        unsafe {
            let chk = |rc: i32| {
                if rc == 0 {
                    Ok(())
                } else {
                    Err(CudaError::KernelError(rc))
                }
            };
            let d_states = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                states.as_ptr() as *const u8,
                std::mem::size_of_val(states),
            ))?;
            let d_scales = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                scales.as_ptr() as *const u8,
                std::mem::size_of_val(scales),
            ))?;
            let d_q_act = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                q_act.as_ptr() as *const u8,
                std::mem::size_of_val(q_act),
            ))?;
            let d_out = DeviceBuf::alloc(out_dim * std::mem::size_of::<f32>())?;
            chk(ffi::oktin_mul1_gemv_dp4a(
                d_states.as_ptr() as *const u32,
                d_scales.as_f32_ptr(),
                d_q_act.as_ptr() as *const i8,
                act_scale,
                d_out.as_f32_ptr(),
                out_dim as i32,
                in_dim as i32,
                i32::from(apply_deferred_bias),
            ))?;
            chk(ffi::oktin_cuda_synchronize())?;
            let mut out = vec![0.0f32; out_dim];
            chk(ffi::oktin_cuda_memcpy_d2h(
                out.as_mut_ptr() as *mut c_void,
                d_out.as_ptr(),
                out_dim * std::mem::size_of::<f32>(),
            ))?;
            Ok(out)
        }
    }

    #[cfg(feature = "cuda")]
    pub fn gqa_attention_kv(&self, params: GqaAttentionParams<'_>) -> Result<Vec<f32>, CudaError> {
        use crate::resident::DeviceBuf;
        use std::ffi::c_void;
        let GqaAttentionParams {
            q,
            k_cache,
            v_cache,
            num_heads,
            num_kv_heads,
            head_dim,
            seq_len,
            scale,
        } = params;
        let out_len = num_heads * head_dim;
        unsafe {
            let chk = |rc: i32| {
                if rc == 0 {
                    Ok(())
                } else {
                    Err(CudaError::KernelError(rc))
                }
            };
            let d_q = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                q.as_ptr() as *const u8,
                std::mem::size_of_val(q),
            ))?;
            let d_k = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                k_cache.as_ptr() as *const u8,
                std::mem::size_of_val(k_cache),
            ))?;
            let d_v = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                v_cache.as_ptr() as *const u8,
                std::mem::size_of_val(v_cache),
            ))?;
            let d_out = DeviceBuf::alloc(out_len * 4)?;

            chk(ffi::oktin_gqa_attention_kv(
                d_q.as_f32_ptr(),
                d_k.as_f32_ptr(),
                d_v.as_f32_ptr(),
                d_out.as_f32_ptr(),
                num_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                seq_len as i32,
                scale,
            ))?;
            chk(ffi::oktin_cuda_synchronize())?;

            let mut out = vec![0.0f32; out_len];
            chk(ffi::oktin_cuda_memcpy_d2h(
                out.as_mut_ptr() as *mut c_void,
                d_out.as_ptr(),
                out_len * 4,
            ))?;
            Ok(out)
        }
    }

    #[cfg(not(feature = "cuda"))]
    pub fn causal_conv1d_silu_step(
        &self,
        _input: &[f32],
        _conv_state: &mut [f32],
        _weight: &[f32],
        _bias: Option<&[f32]>,
        _conv_dim: usize,
        _kernel_size: usize,
    ) -> Result<Vec<f32>, CudaError> {
        Err(CudaError::NotCompiledWithCuda)
    }

    #[cfg(feature = "cuda")]
    pub fn causal_conv1d_silu_step(
        &self,
        input: &[f32],
        conv_state: &mut [f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        conv_dim: usize,
        kernel_size: usize,
    ) -> Result<Vec<f32>, CudaError> {
        use crate::resident::DeviceBuf;
        use std::ffi::c_void;
        let hist = kernel_size.saturating_sub(1);
        let st_need = conv_dim
            .checked_mul(hist)
            .ok_or(CudaError::KernelError(-1))?;
        let w_need = conv_dim
            .checked_mul(kernel_size)
            .ok_or(CudaError::KernelError(-1))?;
        if conv_dim == 0
            || kernel_size == 0
            || input.len() < conv_dim
            || weight.len() < w_need
            || conv_state.len() < st_need
            || bias.is_some_and(|b| b.len() < conv_dim)
        {
            return Err(CudaError::KernelError(-1));
        }
        let conv_dim_i32 = i32::try_from(conv_dim).map_err(|_| CudaError::KernelError(-1))?;
        let kernel_size_i32 = i32::try_from(kernel_size).map_err(|_| CudaError::KernelError(-1))?;
        let conv_bytes = conv_dim.checked_mul(4).ok_or(CudaError::KernelError(-1))?;
        let st_bytes = st_need.checked_mul(4).ok_or(CudaError::KernelError(-1))?;
        let w_bytes = w_need.checked_mul(4).ok_or(CudaError::KernelError(-1))?;
        unsafe {
            let chk = |rc: i32| {
                if rc == 0 {
                    Ok(())
                } else {
                    Err(CudaError::KernelError(rc))
                }
            };
            let d_in = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                input.as_ptr() as *const u8,
                conv_bytes,
            ))?;
            let d_st = if st_need > 0 {
                Some(DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                    conv_state.as_ptr() as *const u8,
                    st_bytes,
                ))?)
            } else {
                None
            };
            let d_w = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                weight.as_ptr() as *const u8,
                w_bytes,
            ))?;
            let d_b = if let Some(b) = bias {
                Some(DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                    b.as_ptr() as *const u8,
                    conv_bytes,
                ))?)
            } else {
                None
            };
            let d_out = DeviceBuf::alloc(conv_bytes)?;

            chk(ffi::oktin_launch_causal_conv1d_silu_f32(
                d_in.as_f32_ptr(),
                d_st.as_ref()
                    .map_or(std::ptr::null_mut(), |buf| buf.as_f32_ptr()),
                d_w.as_f32_ptr(),
                d_b.as_ref()
                    .map_or(std::ptr::null(), |buf| buf.as_f32_ptr()),
                conv_dim_i32,
                kernel_size_i32,
                d_out.as_f32_ptr(),
            ))?;
            chk(ffi::oktin_cuda_synchronize())?;

            if let Some(st_buf) = d_st {
                chk(ffi::oktin_cuda_memcpy_d2h(
                    conv_state.as_mut_ptr() as *mut c_void,
                    st_buf.as_ptr(),
                    st_bytes,
                ))?;
            }
            let mut out = vec![0.0f32; conv_dim];
            chk(ffi::oktin_cuda_memcpy_d2h(
                out.as_mut_ptr() as *mut c_void,
                d_out.as_ptr(),
                conv_bytes,
            ))?;
            Ok(out)
        }
    }

    #[cfg(not(feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_recurrent_step(
        &self,
        _state: &mut [f32],
        _q: &[f32],
        _k: &[f32],
        _v: &[f32],
        _a_raw: &[f32],
        _b_raw: &[f32],
        _a_log: &[f32],
        _dt_bias: &[f32],
        _num_heads: usize,
        _head_dim: usize,
    ) -> Result<Vec<f32>, CudaError> {
        Err(CudaError::NotCompiledWithCuda)
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_recurrent_step(
        &self,
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        a_raw: &[f32],
        b_raw: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        num_heads: usize,
        head_dim: usize,
    ) -> Result<Vec<f32>, CudaError> {
        use crate::resident::DeviceBuf;
        use std::ffi::c_void;
        let qkv = num_heads
            .checked_mul(head_dim)
            .ok_or(CudaError::KernelError(-1))?;
        let state_elems = qkv
            .checked_mul(head_dim)
            .ok_or(CudaError::KernelError(-1))?;
        if num_heads == 0
            || head_dim == 0
            || state.len() < state_elems
            || q.len() < qkv
            || k.len() < qkv
            || v.len() < qkv
            || a_raw.len() < num_heads
            || b_raw.len() < num_heads
            || a_log.len() < num_heads
            || dt_bias.len() < num_heads
        {
            return Err(CudaError::KernelError(-1));
        }
        let num_heads_i32 = i32::try_from(num_heads).map_err(|_| CudaError::KernelError(-1))?;
        let head_dim_i32 = i32::try_from(head_dim).map_err(|_| CudaError::KernelError(-1))?;
        let state_bytes = state_elems
            .checked_mul(4)
            .ok_or(CudaError::KernelError(-1))?;
        let qkv_bytes = qkv.checked_mul(4).ok_or(CudaError::KernelError(-1))?;
        let head_bytes = num_heads.checked_mul(4).ok_or(CudaError::KernelError(-1))?;
        unsafe {
            let chk = |rc: i32| {
                if rc == 0 {
                    Ok(())
                } else {
                    Err(CudaError::KernelError(rc))
                }
            };
            let d_st = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                state.as_ptr() as *const u8,
                state_bytes,
            ))?;
            let d_q = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                q.as_ptr() as *const u8,
                qkv_bytes,
            ))?;
            let d_k = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                k.as_ptr() as *const u8,
                qkv_bytes,
            ))?;
            let d_v = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                v.as_ptr() as *const u8,
                qkv_bytes,
            ))?;
            let d_ar = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                a_raw.as_ptr() as *const u8,
                head_bytes,
            ))?;
            let d_br = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                b_raw.as_ptr() as *const u8,
                head_bytes,
            ))?;
            let d_al = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                a_log.as_ptr() as *const u8,
                head_bytes,
            ))?;
            let d_dt = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                dt_bias.as_ptr() as *const u8,
                head_bytes,
            ))?;
            let d_out = DeviceBuf::alloc(qkv_bytes)?;

            chk(ffi::oktin_launch_deltanet_recurrent_step_f32(
                d_st.as_f32_ptr(),
                d_q.as_f32_ptr(),
                d_k.as_f32_ptr(),
                d_v.as_f32_ptr(),
                d_ar.as_f32_ptr(),
                d_br.as_f32_ptr(),
                d_al.as_f32_ptr(),
                d_dt.as_f32_ptr(),
                num_heads_i32,
                head_dim_i32,
                d_out.as_f32_ptr(),
            ))?;
            chk(ffi::oktin_cuda_synchronize())?;

            chk(ffi::oktin_cuda_memcpy_d2h(
                state.as_mut_ptr() as *mut c_void,
                d_st.as_ptr(),
                state_bytes,
            ))?;
            let mut out = vec![0.0f32; qkv];
            chk(ffi::oktin_cuda_memcpy_d2h(
                out.as_mut_ptr() as *mut c_void,
                d_out.as_ptr(),
                qkv_bytes,
            ))?;
            Ok(out)
        }
    }
}

impl DeviceBackend for CudaDevice {
    fn name(&self) -> &str {
        &self.info.name
    }

    #[cfg(not(feature = "cuda"))]
    fn rmsnorm_bf16(
        &self,
        _x: &[f32],
        _w: &[u16],
        _h: usize,
        _eps: f32,
    ) -> Result<Vec<f32>, CudaError> {
        Err(CudaError::NotCompiledWithCuda)
    }

    #[cfg(feature = "cuda")]
    fn rmsnorm_bf16(
        &self,
        x: &[f32],
        weight_bf16: &[u16],
        hidden: usize,
        eps: f32,
    ) -> Result<Vec<f32>, CudaError> {
        use crate::resident::DeviceBuf;
        use std::ffi::c_void;
        let rows = x.len() / hidden.max(1);
        unsafe {
            let chk = |rc: i32| {
                if rc == 0 {
                    Ok(())
                } else {
                    Err(CudaError::KernelError(rc))
                }
            };
            let d_x = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                x.as_ptr() as *const u8,
                std::mem::size_of_val(x),
            ))?;
            let d_w = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                weight_bf16.as_ptr() as *const u8,
                std::mem::size_of_val(weight_bf16),
            ))?;
            let d_out = DeviceBuf::alloc(std::mem::size_of_val(x))?;

            chk(ffi::oktin_bf16_rmsnorm(
                d_x.as_f32_ptr(),
                d_w.as_ptr(),
                d_out.as_f32_ptr(),
                rows as i32,
                hidden as i32,
                eps,
            ))?;
            chk(ffi::oktin_cuda_synchronize())?;

            let mut out = vec![0.0f32; x.len()];
            chk(ffi::oktin_cuda_memcpy_d2h(
                out.as_mut_ptr() as *mut c_void,
                d_out.as_ptr(),
                std::mem::size_of_val(x),
            ))?;
            Ok(out)
        }
    }

    #[cfg(not(feature = "cuda"))]
    fn gemv_bf16(
        &self,
        _w: &[u16],
        _x: &[f32],
        _b: usize,
        _o: usize,
        _i: usize,
    ) -> Result<Vec<f32>, CudaError> {
        Err(CudaError::NotCompiledWithCuda)
    }

    #[cfg(feature = "cuda")]
    fn gemv_bf16(
        &self,
        weight_bf16: &[u16],
        x: &[f32],
        batch: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Vec<f32>, CudaError> {
        use crate::resident::DeviceBuf;
        use std::ffi::c_void;
        let out_len = batch * out_dim;
        unsafe {
            let chk = |rc: i32| {
                if rc == 0 {
                    Ok(())
                } else {
                    Err(CudaError::KernelError(rc))
                }
            };
            let d_w = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                weight_bf16.as_ptr() as *const u8,
                std::mem::size_of_val(weight_bf16),
            ))?;
            let d_x = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                x.as_ptr() as *const u8,
                std::mem::size_of_val(x),
            ))?;
            let d_out = DeviceBuf::alloc(out_len * 4)?;

            chk(ffi::oktin_bf16_gemv_matmul(
                d_w.as_ptr(),
                d_x.as_f32_ptr(),
                d_out.as_f32_ptr(),
                batch as i32,
                out_dim as i32,
                in_dim as i32,
            ))?;
            chk(ffi::oktin_cuda_synchronize())?;

            let mut out = vec![0.0f32; out_len];
            chk(ffi::oktin_cuda_memcpy_d2h(
                out.as_mut_ptr() as *mut c_void,
                d_out.as_ptr(),
                out_len * 4,
            ))?;
            Ok(out)
        }
    }

    #[cfg(not(feature = "cuda"))]
    fn rope_apply(
        &self,
        _v: &mut [f32],
        _nh: usize,
        _hd: usize,
        _pos: usize,
        _theta: f32,
    ) -> Result<(), CudaError> {
        Err(CudaError::NotCompiledWithCuda)
    }

    #[cfg(feature = "cuda")]
    fn rope_apply(
        &self,
        vec: &mut [f32],
        num_heads: usize,
        head_dim: usize,
        pos: usize,
        theta: f32,
    ) -> Result<(), CudaError> {
        use crate::resident::DeviceBuf;
        use std::ffi::c_void;
        unsafe {
            let chk = |rc: i32| {
                if rc == 0 {
                    Ok(())
                } else {
                    Err(CudaError::KernelError(rc))
                }
            };
            let d_vec = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                vec.as_ptr() as *const u8,
                std::mem::size_of_val(vec),
            ))?;
            chk(ffi::oktin_rope_apply(
                d_vec.as_f32_ptr(),
                num_heads as i32,
                head_dim as i32,
                pos as i32,
                theta,
            ))?;
            chk(ffi::oktin_cuda_synchronize())?;
            chk(ffi::oktin_cuda_memcpy_d2h(
                vec.as_mut_ptr() as *mut c_void,
                d_vec.as_ptr(),
                std::mem::size_of_val(vec),
            ))?;
            Ok(())
        }
    }

    #[cfg(not(feature = "cuda"))]
    fn swiglu_silu_mul(&self, _g: &[f32], _u: &[f32]) -> Result<Vec<f32>, CudaError> {
        Err(CudaError::NotCompiledWithCuda)
    }

    #[cfg(feature = "cuda")]
    fn swiglu_silu_mul(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, CudaError> {
        use crate::resident::DeviceBuf;
        use std::ffi::c_void;
        let n = gate.len().min(up.len());
        unsafe {
            let chk = |rc: i32| {
                if rc == 0 {
                    Ok(())
                } else {
                    Err(CudaError::KernelError(rc))
                }
            };
            let d_g = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                gate.as_ptr() as *const u8,
                n * 4,
            ))?;
            let d_u = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                up.as_ptr() as *const u8,
                n * 4,
            ))?;
            let d_out = DeviceBuf::alloc(n * 4)?;

            chk(ffi::oktin_swiglu_silu_mul(
                d_g.as_f32_ptr(),
                d_u.as_f32_ptr(),
                d_out.as_f32_ptr(),
                n as i32,
            ))?;
            chk(ffi::oktin_cuda_synchronize())?;

            let mut out = vec![0.0f32; n];
            chk(ffi::oktin_cuda_memcpy_d2h(
                out.as_mut_ptr() as *mut c_void,
                d_out.as_ptr(),
                n * 4,
            ))?;
            Ok(out)
        }
    }

    #[cfg(not(feature = "cuda"))]
    fn argmax_sample(&self, _logits: &[f32]) -> Result<u32, CudaError> {
        Err(CudaError::NotCompiledWithCuda)
    }

    #[cfg(feature = "cuda")]
    fn argmax_sample(&self, logits: &[f32]) -> Result<u32, CudaError> {
        use crate::resident::DeviceBuf;
        use std::ffi::c_void;
        unsafe {
            let chk = |rc: i32| {
                if rc == 0 {
                    Ok(())
                } else {
                    Err(CudaError::KernelError(rc))
                }
            };
            let d_logits = DeviceBuf::upload_bytes(std::slice::from_raw_parts(
                logits.as_ptr() as *const u8,
                std::mem::size_of_val(logits),
            ))?;
            let d_idx = DeviceBuf::alloc(4)?;
            chk(ffi::oktin_argmax_sample(
                d_logits.as_f32_ptr(),
                logits.len() as i32,
                d_idx.as_ptr() as *mut u32,
            ))?;
            chk(ffi::oktin_cuda_synchronize())?;
            let mut idx: u32 = 0;
            chk(ffi::oktin_cuda_memcpy_d2h(
                &mut idx as *mut u32 as *mut c_void,
                d_idx.as_ptr(),
                4,
            ))?;
            Ok(idx)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vram_budget_and_hybrid_offload_planning() {
        let info = CudaDeviceInfo {
            device_id: 0,
            available: true,
            name: "NVIDIA GeForce RTX 3050 Laptop GPU".to_string(),
            total_vram_mb: 4096,
            free_vram_mb: 3769,
            driver_version: "595.104.02".to_string(),
            compute_cap: "sm_86".to_string(),
            has_tensor_cores: true,
            has_dp4a: true,
        };
        let budget = VramBudget::from_info(&info, 512);
        assert_eq!(budget.usable_vram_mb, 3257);

        // 28 layers * 105 MB/layer = 2940 MB -> fits all 28 layers in GPU
        let (gpu_1_5b, cpu_1_5b) = budget.plan_layer_offload(28, 105);
        assert_eq!(gpu_1_5b, 28);
        assert_eq!(cpu_1_5b, 0);

        // 32 layers * 180 MB/layer = 5760 MB -> Hybrid split (18 GPU, 14 CPU)
        let (gpu_hybrid, cpu_hybrid) = budget.plan_layer_offload(32, 180);
        assert_eq!(gpu_hybrid, 18);
        assert_eq!(cpu_hybrid, 14);
    }

    #[test]
    fn test_classify_gpu_caps_and_multi_gpu_split() {
        // Pascal sm_61: dp4a yes, Tensor Cores no
        assert_eq!(
            classify_gpu_caps("NVIDIA GeForce GTX 1080", "sm_61"),
            (false, true)
        );
        // Turing TU116 non-HMMA: dp4a yes, Tensor Cores no
        assert_eq!(
            classify_gpu_caps("NVIDIA GeForce GTX 1660 SUPER", "sm_75"),
            (false, true)
        );
        assert_eq!(classify_gpu_caps("NVIDIA T1000", "sm_75"), (false, true));
        // Turing TU10x RTX 2060: dp4a yes, Tensor Cores yes
        assert_eq!(
            classify_gpu_caps("NVIDIA GeForce RTX 2060", "sm_75"),
            (true, true)
        );
        // Ampere RTX 3050: dp4a yes, Tensor Cores yes
        assert_eq!(
            classify_gpu_caps("NVIDIA GeForce RTX 3050 Laptop GPU", "sm_86"),
            (true, true)
        );

        // Heterogeneous 12 GiB + 6 GiB multi-GPU layer split (36 layers, 180 MB/layer)
        let gpus = vec![
            CudaDeviceInfo {
                device_id: 0,
                available: true,
                name: "GPU 0".to_string(),
                total_vram_mb: 12288,
                free_vram_mb: 11800,
                driver_version: "580".to_string(),
                compute_cap: "sm_86".to_string(),
                has_tensor_cores: true,
                has_dp4a: true,
            },
            CudaDeviceInfo {
                device_id: 1,
                available: true,
                name: "GPU 1".to_string(),
                total_vram_mb: 6144,
                free_vram_mb: 5800,
                driver_version: "580".to_string(),
                compute_cap: "sm_75".to_string(),
                has_tensor_cores: false,
                has_dp4a: true,
            },
        ];
        let (stages, overflow) = plan_multi_gpu_layer_split(&gpus, 36, 180, 300, 300, None);
        assert_eq!(overflow, 0);
        assert_eq!(stages.len(), 2);
        assert_eq!(stages[0].start_layer, 0);
        assert_eq!(stages[0].end_layer, stages[1].start_layer);
        assert_eq!(stages[1].end_layer, 36);
        assert!(
            stages[0].end_layer > (stages[1].end_layer - stages[1].start_layer),
            "larger GPU should receive more layers"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_cuda_kernels_parity_against_cpu_reference() {
        let dev = CudaDevice::new(256).expect("CUDA GPU required for --features cuda test");

        // 1. argmax_sample
        let logits = vec![0.1, -0.5, 4.2, 1.8, 3.9];
        assert_eq!(dev.argmax_sample(&logits).unwrap(), 2);

        // 2. swiglu_silu_mul
        let gate = vec![0.0, 1.0, -1.0, 2.0];
        let up = vec![2.0, 3.0, 4.0, 0.5];
        let sw_gpu = dev.swiglu_silu_mul(&gate, &up).unwrap();
        for (i, (&g, &u)) in gate.iter().zip(up.iter()).enumerate() {
            let expected = (g / (1.0 + (-g).exp())) * u;
            assert!((sw_gpu[i] - expected).abs() < 1e-5);
        }

        // 3. bf16_gemv_matmul
        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let w_bf16 = vec![
            f32_to_bf16(1.0),
            f32_to_bf16(2.0),
            f32_to_bf16(3.0),
            f32_to_bf16(4.0),
            f32_to_bf16(-1.0),
            f32_to_bf16(0.5),
            f32_to_bf16(2.0),
            f32_to_bf16(1.0),
        ];
        let x = vec![2.0, 1.0, 0.5, 0.25];
        let gemv_gpu = dev.gemv_bf16(&w_bf16, &x, 1, 2, 4).unwrap();
        assert!((gemv_gpu[0] - 6.5).abs() < 1e-3);
        assert!((gemv_gpu[1] - (-0.25)).abs() < 1e-3);

        // 4. bf16_rmsnorm
        let norm_w = vec![f32_to_bf16(1.0); 4];
        let norm_gpu = dev.rmsnorm_bf16(&x, &norm_w, 4, 1e-5).unwrap();
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / 4.0;
        let inv_rms = 1.0 / (mean_sq + 1e-5).sqrt();
        for i in 0..4 {
            assert!((norm_gpu[i] - x[i] * inv_rms).abs() < 1e-3);
        }

        let live = run_live_cuda_parity().expect("run_live_cuda_parity must succeed on CUDA GPU");
        assert_eq!(live.len(), 4);
    }

    #[test]
    fn test_vram_budget_rounding_guard_3b_and_7b() {
        let info_4gb = CudaDeviceInfo {
            device_id: 0,
            available: true,
            name: "RTX 3050 Laptop GPU".to_string(),
            compute_cap: "sm_86".to_string(),
            driver_version: "580".to_string(),
            total_vram_mb: 4096,
            free_vram_mb: 3769,
            has_tensor_cores: true,
            has_dp4a: true,
        };
        // Qwen2.5-3B Q4_G64 (tied embed, ~41 MB/layer including KV at ctx=2048): must fit 36/0!
        let b_3b = VramBudget::from_info_with_rounding(&info_4gb, 160 + 128);
        let (gpu_3b, cpu_3b) = b_3b.plan_layer_offload_guarded(36, 41);
        assert_eq!((gpu_3b, cpu_3b), (36, 0));

        // Qwen2.5-7B Q4_G64 (untied lm_head ~276 MB + embed ~276 MB, ~127 MB/layer): stays <= 23 GPU layers
        let b_7b = VramBudget::from_info_with_rounding(&info_4gb, 552 + 128);
        let (gpu_7b_2k, cpu_7b_2k) = b_7b.plan_layer_offload_guarded(28, 127);
        assert!((18..=22).contains(&gpu_7b_2k) && gpu_7b_2k + cpu_7b_2k == 28);

        // ctx=4096 adds ~2 MB/layer in Q8 KV cache -> still safe, no OOM!
        let (gpu_7b_4k, cpu_7b_4k) = b_7b.plan_layer_offload_guarded(28, 129);
        assert!(gpu_7b_4k <= gpu_7b_2k && gpu_7b_4k + cpu_7b_4k == 28);
    }

    #[test]
    fn test_cross_backend_parity_json_fixture() {
        let fixture = include_str!("../../../tests/parity/cpu_cuda_reference.json");
        assert!(fixture.contains("\"rmsnorm_bf16\""));
        assert!(fixture.contains("\"gemv_bf16\""));
        assert!(fixture.contains("\"swiglu_silu_mul\""));
        assert!(fixture.contains("\"argmax_sample\""));

        let x = [2.0f32, 1.0, 0.5, 0.25];
        let gate = [0.0f32, 1.0, -1.0, 2.0];
        let up = [2.0f32, 3.0, 4.0, 0.5];
        let w = [1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, 1.0];
        let exp_rms = [1.7354371f32, 0.8677186, 0.4338593, 0.2169296];
        let exp_gemv = [6.5f32, -0.25];
        let exp_sw = [0.0f32, 2.1931758, -1.0757656, 0.8807971];

        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / 4.0;
        let inv_rms = 1.0 / (mean_sq + 1e-5).sqrt();
        for i in 0..4 {
            assert!((x[i] * inv_rms - exp_rms[i]).abs() < 1e-3);
            let sw = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
            assert!((sw - exp_sw[i]).abs() < 1e-3);
        }
        let dot0: f32 = (0..4).map(|i| w[i] * x[i]).sum();
        let dot1: f32 = (0..4).map(|i| w[4 + i] * x[i]).sum();
        assert!((dot0 - exp_gemv[0]).abs() < 1e-3);
        assert!((dot1 - exp_gemv[1]).abs() < 1e-3);

        #[cfg(feature = "cuda")]
        {
            let dev = CudaDevice::new(256).expect("CUDA GPU required for --features cuda test");
            let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
            let w_bf16: Vec<u16> = w.iter().copied().map(f32_to_bf16).collect();
            let norm_w = vec![f32_to_bf16(1.0); 4];
            let rms_gpu = dev.rmsnorm_bf16(&x, &norm_w, 4, 1e-5).unwrap();
            let gemv_gpu = dev.gemv_bf16(&w_bf16, &x, 1, 2, 4).unwrap();
            let sw_gpu = dev.swiglu_silu_mul(&gate, &up).unwrap();
            let arg = dev.argmax_sample(&[0.1, -0.5, 4.2, 1.8, 3.9]).unwrap();
            assert_eq!(arg, 2);
            for i in 0..4 {
                assert!((rms_gpu[i] - exp_rms[i]).abs() < 1e-3);
                assert!((sw_gpu[i] - exp_sw[i]).abs() < 1e-3);
            }
            for i in 0..2 {
                assert!((gemv_gpu[i] - exp_gemv[i]).abs() < 1e-3);
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_rem07_sm_version_l2_reset_and_multi_seq_pool() {
        let (maj, min) = resident::cuda_sm_version().expect("cuda_sm_version");
        assert!(maj >= 6, "expected sm_6x+, got sm_{maj}{min}");
        assert_eq!(resident::cuda_supports_tma_wgmma(), maj >= 9);
        resident::cuda_l2_reset_window().expect("cuda_l2_reset_window");

        let mut pool = resident::MultiSeqKvPool::new(2, 1024);
        assert_eq!(pool.max_slots(), 2);
        assert_eq!(pool.active_slots(), 0);
        let s0 = pool.allocate_slot(101).expect("slot for seq 101");
        let s1 = pool.allocate_slot(202).expect("slot for seq 202");
        assert_ne!(s0, s1);
        assert_eq!(pool.allocate_slot(101), Some(s0));
        assert_eq!(pool.allocate_slot(303), None);
        assert_eq!(pool.slot_offset(202), Some(s1 * 1024));
        assert!(pool.release_slot(101));
        assert_eq!(pool.active_slots(), 1);
        assert_eq!(pool.allocate_slot(303), Some(s0));
        pool.reset_all();
        assert_eq!(pool.active_slots(), 0);

        // Live GPU Fast-TurboQuant FWHT norm-preservation parity
        let mut v: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).sin()).collect();
        let norm_before: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        resident::turbo_fwht_rotate_f32(&mut v, 1, 64, 0xCAFE_BABE).expect("turbo_fwht_rotate_f32");
        let norm_after: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm_before - norm_after).abs() < 1e-3,
            "FWHT did not preserve norm: {norm_before} vs {norm_after}"
        );

        // Live GPU Q4 branchless unpack parity
        let packed = vec![0x97u8; 32]; // low=7 (-1), high=9 (+1)
        let scale_bf16 = (0.5f32.to_bits() >> 16) as u16;
        let unpacked =
            resident::q4_unpack_magic_bf16(&packed, &[scale_bf16], 1, 64).expect("q4_unpack");
        let u0 = f32::from_bits((unpacked[0] as u32) << 16);
        let u1 = f32::from_bits((unpacked[1] as u32) << 16);
        assert!((u0 - (-0.5)).abs() < 1e-3 && (u1 - 0.5).abs() < 1e-3);
    }

    #[cfg(all(test, feature = "cuda"))]
    #[test]
    fn test_cuda_gdn_conv1d_and_deltanet_live_parity() {
        let dev = CudaDevice::new(256).expect("CUDA GPU required for live GDN parity test");

        // --- 1. causal_conv1d_silu_step parity (output + state update) ---
        let conv_dim = 8usize;
        let kernel_size = 4usize;
        let hist = kernel_size - 1;
        let input: Vec<f32> = (0..conv_dim)
            .map(|i| ((i as f32) * 0.37 - 1.1).sin())
            .collect();
        let weight: Vec<f32> = (0..conv_dim * kernel_size)
            .map(|i| ((i as f32) * 0.23).cos() * 0.5)
            .collect();
        let bias: Vec<f32> = (0..conv_dim).map(|i| (i as f32) * 0.1 - 0.35).collect();
        let init_conv_state: Vec<f32> = (0..conv_dim * hist)
            .map(|i| ((i as f32) * 0.19 - 0.4).sin() * 0.7)
            .collect();

        let mut gpu_conv_state = init_conv_state.clone();
        let gpu_conv_out = dev
            .causal_conv1d_silu_step(
                &input,
                &mut gpu_conv_state,
                &weight,
                Some(&bias),
                conv_dim,
                kernel_size,
            )
            .expect("causal_conv1d_silu_step failed on GPU");

        let mut cpu_conv_state = init_conv_state;
        let mut cpu_conv_out = vec![0.0f32; conv_dim];
        for c in 0..conv_dim {
            let w_row = &weight[c * kernel_size..(c + 1) * kernel_size];
            let x_c = input[c];
            let mut acc = bias[c];
            let st = &mut cpu_conv_state[c * hist..(c + 1) * hist];
            for k in 0..hist {
                acc += st[k] * w_row[k];
            }
            for k in 0..hist - 1 {
                st[k] = st[k + 1];
            }
            st[hist - 1] = x_c;
            acc += x_c * w_row[hist];
            cpu_conv_out[c] = if acc.is_finite() {
                acc / (1.0 + (-acc).exp())
            } else {
                0.0
            };
        }

        fn finite_max_abs_diff(gpu: &[f32], cpu: &[f32], label: &str) -> f32 {
            assert_eq!(gpu.len(), cpu.len(), "{label} length mismatch");
            let mut max_diff = 0.0f32;
            for (idx, (&a, &b)) in gpu.iter().zip(cpu.iter()).enumerate() {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{label}[{idx}] non-finite: gpu={a}, cpu={b}"
                );
                let d = (a - b).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
            max_diff
        }

        let conv_out_max_diff = finite_max_abs_diff(&gpu_conv_out, &cpu_conv_out, "conv_out");
        let conv_state_max_diff =
            finite_max_abs_diff(&gpu_conv_state, &cpu_conv_state, "conv_state");

        println!(
            "GDN causal_conv1d_silu_step: out_max_abs_diff={conv_out_max_diff:.3e}, state_max_abs_diff={conv_state_max_diff:.3e}"
        );
        assert!(
            conv_out_max_diff < 1e-4,
            "conv1d output max_abs_diff {conv_out_max_diff:.3e} >= 1e-4"
        );
        assert!(
            conv_state_max_diff < 1e-4,
            "conv1d state max_abs_diff {conv_state_max_diff:.3e} >= 1e-4"
        );

        // --- 2. deltanet_recurrent_step parity (output + state update) ---
        let num_heads = 4usize;
        let head_dim = 16usize;
        let qkv = num_heads * head_dim;
        let state_elems = qkv * head_dim;

        let init_dn_state: Vec<f32> = (0..state_elems)
            .map(|i| ((i as f32) * 0.071).sin() * 0.25)
            .collect();
        let q: Vec<f32> = (0..qkv).map(|i| ((i as f32) * 0.29).sin() + 0.1).collect();
        let k: Vec<f32> = (0..qkv).map(|i| ((i as f32) * 0.17).cos() - 0.05).collect();
        let v: Vec<f32> = (0..qkv).map(|i| ((i as f32) * 0.43).sin() * 0.8).collect();
        let a_raw: Vec<f32> = (0..num_heads).map(|h| -0.4 + 0.3 * h as f32).collect();
        let b_raw: Vec<f32> = (0..num_heads).map(|h| 0.5 - 0.4 * h as f32).collect();
        let a_log: Vec<f32> = (0..num_heads).map(|h| -1.2 + 0.25 * h as f32).collect();
        let dt_bias: Vec<f32> = (0..num_heads).map(|h| 0.1 + 0.15 * h as f32).collect();

        let mut gpu_dn_state = init_dn_state.clone();
        let gpu_dn_out = dev
            .deltanet_recurrent_step(
                &mut gpu_dn_state,
                &q,
                &k,
                &v,
                &a_raw,
                &b_raw,
                &a_log,
                &dt_bias,
                num_heads,
                head_dim,
            )
            .expect("deltanet_recurrent_step failed on GPU");

        let mut cpu_dn_state = init_dn_state;
        let mut cpu_dn_out = vec![0.0f32; qkv];
        for h in 0..num_heads {
            let off = h * head_dim;
            let q_sq: f32 = q[off..off + head_dim].iter().map(|x| x * x).sum();
            let k_sq: f32 = k[off..off + head_dim].iter().map(|x| x * x).sum();
            let q_inv = 1.0f32 / (q_sq + 1e-6).sqrt() / (head_dim as f32).sqrt();
            let k_inv = 1.0f32 / (k_sq + 1e-6).sqrt();
            let q_s: Vec<f32> = q[off..off + head_dim].iter().map(|x| x * q_inv).collect();
            let k_s: Vec<f32> = k[off..off + head_dim].iter().map(|x| x * k_inv).collect();

            let a_exp = a_log[h].exp();
            let x_sp = a_raw[h] + dt_bias[h];
            let sp = if x_sp > 20.0 {
                x_sp
            } else {
                x_sp.exp().ln_1p()
            };
            let alpha = if a_exp.is_finite() && sp.is_finite() {
                let g = -a_exp * sp;
                if g.is_finite() {
                    let e = g.exp();
                    if e.is_finite() {
                        e.clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let beta_raw = 1.0f32 / (1.0 + (-b_raw[h]).exp());
            let beta = if beta_raw.is_finite() { beta_raw } else { 0.0 };

            let mat = &mut cpu_dn_state[h * head_dim * head_dim..(h + 1) * head_dim * head_dim];
            for i in 0..head_dim {
                let row = &mut mat[i * head_dim..(i + 1) * head_dim];
                let dot: f32 = (0..head_dim).map(|j| row[j] * k_s[j]).sum();
                let delta_i = beta * (v[off + i] - dot * alpha);
                let mut o_acc = 0.0f32;
                for j in 0..head_dim {
                    let updated = row[j] * alpha + delta_i * k_s[j];
                    row[j] = updated;
                    o_acc += updated * q_s[j];
                }
                cpu_dn_out[off + i] = o_acc;
            }
        }

        let dn_out_max_diff = finite_max_abs_diff(&gpu_dn_out, &cpu_dn_out, "dn_out");
        let dn_state_max_diff = finite_max_abs_diff(&gpu_dn_state, &cpu_dn_state, "dn_state");

        println!(
            "GDN deltanet_recurrent_step: out_max_abs_diff={dn_out_max_diff:.3e}, state_max_abs_diff={dn_state_max_diff:.3e}"
        );
        assert!(
            dn_out_max_diff < 1e-4,
            "deltanet output max_abs_diff {dn_out_max_diff:.3e} >= 1e-4"
        );
        assert!(
            dn_state_max_diff < 1e-4,
            "deltanet state max_abs_diff {dn_state_max_diff:.3e} >= 1e-4"
        );
    }

    #[cfg(all(test, feature = "cuda", feature = "trellis-mul1"))]
    #[test]
    fn test_cuda_mul1_gemv_dp4a_live_parity() {
        use oktin_quant::trellis_mul1::{
            MUL1_DEFERRED_BIAS, mul1_decode_quad_i8, mul1_encode_tile_16x16,
        };

        let dev = CudaDevice::new(256).expect("CUDA GPU required for live mul1 parity test");
        let out_dim = 32usize;
        let in_dim = 48usize;
        let n_tiles_r = out_dim / 16;
        let n_tiles_k = in_dim / 16;
        let n_tiles = n_tiles_r * n_tiles_k;

        let mut states = vec![0u32; n_tiles * 64];
        let mut scales = vec![0.0f32; n_tiles];
        for tr in 0..n_tiles_r {
            for tk in 0..n_tiles_k {
                let tile_idx = tr * n_tiles_k + tk;
                let mut w = [0.0f32; 256];
                for (i, slot) in w.iter_mut().enumerate() {
                    *slot = (((tile_idx * 256 + i) as f32) * 0.17 + 0.3).sin() * 0.85;
                }
                let (st, sc) = mul1_encode_tile_16x16(&w, 16);
                states[tile_idx * 64..(tile_idx + 1) * 64].copy_from_slice(&st);
                scales[tile_idx] = sc;
            }
        }
        let q_act: Vec<i8> = (0..in_dim)
            .map(|i| (((i as f32) * 0.29 - 0.7).cos() * 115.0).round() as i8)
            .collect();
        let act_scale = 0.0125f32;

        for apply_bias in [false, true] {
            let gpu_out = dev
                .mul1_gemv_dp4a(Mul1GemvParams {
                    states: &states,
                    scales: &scales,
                    q_act: &q_act,
                    act_scale,
                    out_dim,
                    in_dim,
                    apply_deferred_bias: apply_bias,
                })
                .expect("mul1_gemv_dp4a failed on GPU");

            let mut cpu_out = vec![0.0f32; out_dim];
            for (row, out_slot) in cpu_out.iter_mut().enumerate() {
                let tr = row / 16;
                let sub_row = row & 15;
                let mut acc = 0.0f32;
                for tk in 0..n_tiles_k {
                    let tile_idx = tr * n_tiles_k + tk;
                    let row_st = &states[tile_idx * 64 + sub_row * 4..][..4];
                    let act_slice = &q_act[tk * 16..][..16];
                    let mut tile_acc = 0i32;
                    let mut act_sum = 0i32;
                    for (g, &st) in row_st.iter().enumerate() {
                        let (_, q) = mul1_decode_quad_i8(st);
                        for j in 0..4 {
                            let a = act_slice[g * 4 + j] as i32;
                            tile_acc += (q[j] as i32) * a;
                            act_sum += a;
                        }
                    }
                    let mut v = tile_acc as f32;
                    if apply_bias {
                        v -= MUL1_DEFERRED_BIAS * (act_sum as f32);
                    }
                    acc += v * (scales[tile_idx] / 127.0) * act_scale;
                }
                *out_slot = acc;
            }

            // Ensure rows inside the same tile are NOT collapsed to identical values.
            assert!(
                (cpu_out[0] - cpu_out[1]).abs() > 1e-4,
                "test fixture rows unexpectedly identical"
            );
            let max_abs = gpu_out
                .iter()
                .zip(cpu_out.iter())
                .map(|(g, c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs < 1e-4,
                "mul1_gemv_dp4a parity failed (apply_bias={apply_bias}): max_abs={max_abs:.3e}"
            );
        }
    }
}
