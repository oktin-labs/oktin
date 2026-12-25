use std::fmt;
use std::process::Command;

pub mod mini_blas;
pub mod nvrtc;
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
    pub available: bool,
    pub name: String,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
    pub driver_version: String,
    pub compute_cap: String,
}

impl CudaDeviceInfo {
    pub fn detect() -> Self {
        #[cfg(feature = "cuda")]
        {
            if std::env::var("OKTIN_CUDA_SPIN").as_deref() != Ok("1") {
                // SAFETY: Configures CUDA host sync schedule before context creation; benign no-op if already active.
                let _ = unsafe { ffi::oktin_cuda_enable_blocking_sync() };
            }
            if unsafe { ffi::oktin_cuda_device_count() } > 0 {
                let mut free_b: usize = 0;
                let mut total_b: usize = 0;
                let _ = unsafe { ffi::oktin_cuda_mem_info(&mut free_b, &mut total_b) };
                let smi = query_nvidia_smi();
                return Self {
                    available: true,
                    name: smi
                        .as_ref()
                        .map(|s| s.0.clone())
                        .unwrap_or_else(|| "NVIDIA CUDA GPU".to_string()),
                    total_vram_mb: (total_b / (1024 * 1024)) as u64,
                    free_vram_mb: (free_b / (1024 * 1024)) as u64,
                    driver_version: smi
                        .as_ref()
                        .map(|s| s.3.clone())
                        .unwrap_or_else(|| "unknown".to_string()),
                    compute_cap: smi
                        .as_ref()
                        .map(|s| s.4.clone())
                        .unwrap_or_else(|| "unknown".to_string()),
                };
            }
        }

        if let Some((name, total_mb, free_mb, driver, compute_cap)) = query_nvidia_smi() {
            Self {
                available: true,
                name,
                total_vram_mb: total_mb,
                free_vram_mb: free_mb,
                driver_version: driver,
                compute_cap,
            }
        } else {
            Self {
                available: false,
                name: "None".to_string(),
                total_vram_mb: 0,
                free_vram_mb: 0,
                driver_version: "none".to_string(),
                compute_cap: "none".to_string(),
            }
        }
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

fn query_nvidia_smi() -> Option<(String, u64, u64, String, String)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?.trim();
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
        pub fn oktin_cuda_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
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
    }
}

pub struct CudaDevice {
    pub info: CudaDeviceInfo,
    pub budget: VramBudget,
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
            available: true,
            name: "NVIDIA GeForce RTX 3050 Laptop GPU".to_string(),
            total_vram_mb: 4096,
            free_vram_mb: 3769,
            driver_version: "595.104.02".to_string(),
            compute_cap: "sm_86".to_string(),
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
    }

    #[test]
    fn test_vram_budget_rounding_guard_3b_and_7b() {
        let info_4gb = CudaDeviceInfo {
            available: true,
            name: "RTX 3050 Laptop GPU".to_string(),
            compute_cap: "8.6".to_string(),
            driver_version: "580".to_string(),
            total_vram_mb: 4096,
            free_vram_mb: 3769,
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
        assert!(maj >= 7, "expected sm_7x+, got sm_{maj}{min}");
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
}
