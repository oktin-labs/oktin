use std::env;
#[cfg(unix)]
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn nvcc_binary_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "nvcc.exe"
    } else {
        "nvcc"
    }
}

fn find_nvcc() -> Option<PathBuf> {
    let bin = nvcc_binary_name();
    for env_key in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(root) = env::var(env_key) {
            let p = Path::new(&root).join("bin").join(bin);
            if p.exists() {
                return Some(p);
            }
        }
    }
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join(bin);
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }
    #[cfg(unix)]
    {
        let mut versioned: Vec<PathBuf> = fs::read_dir("/usr/local")
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("cuda"))
            })
            .collect();
        versioned.sort();
        versioned.reverse();
        for dir in versioned {
            let p = dir.join("bin").join(bin);
            if p.exists() {
                return Some(p);
            }
        }
        for candidate in ["/opt/cuda/bin/nvcc", "/usr/bin/nvcc"] {
            let p = Path::new(candidate);
            if p.exists() {
                return Some(p.to_path_buf());
            }
        }
    }
    None
}

fn nvcc_supports_compress_mode(nvcc: &Path) -> bool {
    let Ok(output) = Command::new(nvcc).arg("--help").output() else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut in_block = false;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("--compress-mode") {
            if trimmed.contains("size") {
                return true;
            }
            in_block = true;
        } else if in_block {
            if trimmed.is_empty() || trimmed.starts_with("--") {
                in_block = false;
            } else if trimmed.contains("size") {
                return true;
            }
        }
    }
    false
}

fn supported_nvcc_archs(nvcc: &Path) -> Vec<String> {
    let Ok(output) = Command::new(nvcc).arg("--list-gpu-arch").output() else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .filter_map(|l| l.strip_prefix("compute_"))
        .map(|code| format!("sm_{code}"))
        .collect()
}

fn detect_gpu_archs() -> Vec<String> {
    let Ok(output) = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut archs: Vec<String> = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if let Some((major, minor)) = line.split_once('.') {
            let major = major.trim();
            let minor = minor.trim();
            if !major.is_empty()
                && !minor.is_empty()
                && major.chars().all(|c| c.is_ascii_digit())
                && minor.chars().all(|c| c.is_ascii_digit())
            {
                let sm = format!("sm_{major}{minor}");
                if !archs.contains(&sm) {
                    archs.push(sm);
                }
            }
        }
    }
    archs
}

fn arch_compute_cap(arch: &str) -> Option<u32> {
    let trimmed = arch.trim();
    let code = trimmed
        .strip_prefix("sm_")
        .or_else(|| trimmed.strip_prefix("compute_"))
        .unwrap_or(trimmed);
    let digits: String = code.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u32>().ok()
}

fn arch_to_gencode(arch: &str) -> String {
    let trimmed = arch.trim();
    let code = trimmed
        .strip_prefix("sm_")
        .or_else(|| trimmed.strip_prefix("compute_"))
        .unwrap_or(trimmed);
    format!("-gencode=arch=compute_{code},code=sm_{code}")
}

fn arch_to_ptx_gencode(arch: &str) -> String {
    let trimmed = arch.trim();
    let code = trimmed
        .strip_prefix("sm_")
        .or_else(|| trimmed.strip_prefix("compute_"))
        .unwrap_or(trimmed);
    format!("-gencode=arch=compute_{code},code=compute_{code}")
}

fn find_cuda_lib_dir(nvcc: &Path) -> Option<PathBuf> {
    let subdirs: &[&str] = if cfg!(target_os = "windows") {
        &["lib/x64", "lib64", "lib"]
    } else {
        &["lib64", "lib"]
    };
    for env_key in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(root) = env::var(env_key) {
            for sub in subdirs {
                let p = Path::new(&root).join(sub);
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }
    if let Some(root) = nvcc.parent().and_then(Path::parent) {
        for sub in subdirs {
            let p = root.join(sub);
            if p.exists() {
                return Some(p);
            }
        }
    }
    None
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(oktin_blackwell)");
    let mut kernels = vec!["oktin_kernels", "mini_blas_gemm", "nvfp4_moe"];
    println!("cargo:rerun-if-changed=kernels/fused_ffn.cuh");
    println!("cargo:rerun-if-changed=kernels/nvfp4_tcgen05.cuh");
    println!("cargo:rerun-if-changed=kernels/nvfp4_activation.cuh");
    println!("cargo:rerun-if-changed=kernels/nvfp4_prefill.cuh");
    println!("cargo:rerun-if-changed=kernels/qwen4_gdn_prefill.cuh");
    println!("cargo:rerun-if-changed=kernels/qwen4_fp8.cuh");
    println!("cargo:rerun-if-changed=kernels/nvfp4_lt.cuh");
    println!("cargo:rerun-if-changed=kernels/nvfp4_flash.cuh");
    println!("cargo:rerun-if-changed=kernels/config_arch.cuh");
    println!("cargo:rerun-if-changed=kernels/config_sm75.cuh");
    println!("cargo:rerun-if-changed=kernels/config_sm80.cuh");
    println!("cargo:rerun-if-changed=kernels/config_sm89.cuh");
    println!("cargo:rerun-if-changed=kernels/config_sm120.cuh");
    println!("cargo:rerun-if-env-changed=OKTIN_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=OKTIN_CUDA_EMBED_PTX");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let nvcc = find_nvcc().expect(
        "CUDA feature enabled but nvcc was not found. Set CUDA_HOME/CUDA_PATH, add nvcc to PATH, or install the CUDA toolkit.",
    );

    let supported = supported_nvcc_archs(&nvcc);
    let family = env::var("OKTIN_CUDA_ARCH").is_ok_and(|s| s.eq_ignore_ascii_case("blackwell"));
    let raw_archs: Vec<String> = match env::var("OKTIN_CUDA_ARCH")
        .ok()
        .filter(|s| !s.trim().is_empty())
    {
        Some(_) if family => {
            let targets: Vec<_> = supported
                .iter()
                .filter(|arch| arch_compute_cap(arch).is_some_and(|sm| (100..130).contains(&sm)))
                .cloned()
                .collect();
            assert!(
                !targets.is_empty(),
                "installed toolkit has no Blackwell target"
            );
            targets
        }
        Some(val) if val.trim().eq_ignore_ascii_case("all") => [
            "sm_50", "sm_61", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90",
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
        Some(val) => val
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect(),
        None => {
            let detected = detect_gpu_archs();
            if detected.is_empty() {
                println!(
                    "cargo:warning=Could not detect GPU compute capability via nvidia-smi; defaulting to sm_75. Set OKTIN_CUDA_ARCH to override."
                );
                vec!["sm_75".to_string()]
            } else {
                detected
            }
        }
    };

    // nvcc --list-gpu-arch lists the generic target only. Thor instructions
    // require a separate, explicit architecture-specific compilation.
    let thor = raw_archs.len() == 1 && raw_archs[0] == "sm_110a";
    let mut arch_list: Vec<String> = Vec::new();
    for arch in raw_archs {
        if thor || supported.is_empty() || supported.iter().any(|s| s == &arch) {
            if !arch_list.contains(&arch) {
                arch_list.push(arch);
            }
        } else {
            println!(
                "cargo:warning=Skipping CUDA arch {arch} (not supported by installed nvcc; supported: {})",
                supported.join(", ")
            );
        }
    }
    arch_list.sort_by_key(|a| {
        a.strip_prefix("sm_")
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0)
    });
    if arch_list.is_empty() {
        let fallback = supported
            .first()
            .cloned()
            .unwrap_or_else(|| "sm_75".to_string());
        println!(
            "cargo:warning=No requested CUDA arch supported by nvcc; falling back to {fallback}"
        );
        arch_list.push(fallback);
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let lib_path = if cfg!(target_os = "windows") {
        out_dir.join("oktin_kernels.lib")
    } else {
        out_dir.join("liboktin_kernels.a")
    };

    let ptx_arch = arch_list
        .iter()
        .max_by_key(|a| arch_compute_cap(a).unwrap_or(0));
    let has_sm61_code = ptx_arch
        .and_then(|a| arch_compute_cap(a))
        .is_some_and(|cc| cc >= 61);

    let blackwell = arch_list
        .iter()
        .all(|arch| arch_compute_cap(arch).is_some_and(|sm| sm >= 100));
    // Legacy release targets (including Pascal) only install nvcc and cudart.
    if blackwell {
        println!("cargo::rustc-cfg=oktin_blackwell");
        println!("cargo::metadata=blackwell=1");
        kernels.extend([
            "qwen4_runtime",
            "qwen38_runtime",
            "qwen4_gdn",
            "qwen4_gemv",
            "qwen4_qsa",
            "qwen4_index",
        ]);
    }
    let objects: Vec<_> = kernels
        .iter()
        .map(|name| out_dir.join(format!("{name}.o")))
        .collect();
    let supports_compress_mode = nvcc_supports_compress_mode(&nvcc);
    for (name, dst) in kernels.into_iter().zip(&objects) {
        let src = format!("kernels/{name}.cu");
        let mut cmd = Command::new(&nvcc);
        cmd.args(["-O3", "-std=c++17", "-Xfatbin=-compress-all"]);
        println!("cargo:rerun-if-changed={src}");
        cmd.arg("--use_fast_math");
        if supports_compress_mode {
            cmd.args(["--compress-mode", "size"]);
        }
        if blackwell && name == "qwen4_gdn" {
            cmd.arg("-DOKTIN_THOR_GDN");
        }
        if blackwell && name == "nvfp4_moe" {
            cmd.arg("-DOKTIN_NVFP4_PREFILL_MMA");
            if thor {
                cmd.arg("-DOKTIN_TCGEN05");
            }
        }
        if has_sm61_code {
            cmd.arg("-DOKTIN_HAS_SM61_CODE");
        }
        if env::var("CARGO_FEATURE_CUDA_SM75_MARLIN").is_ok() {
            cmd.arg("-DOKTIN_ENABLE_SM75_MARLIN");
        }
        if env::var("CARGO_FEATURE_CUDA_SM120").is_ok() {
            cmd.arg("-DOKTIN_ENABLE_SM120");
        }
        if env::var("CARGO_FEATURE_CUDA_TURBO_BLOCK32").is_ok() {
            cmd.arg("-DOKTIN_ENABLE_TURBO_BLOCK32");
        }
        if env::var("CARGO_FEATURE_TRELLIS_MUL1").is_ok() {
            cmd.arg("-DOKTIN_TRELLIS_MUL1");
        }
        let embed_ptx = env::var("OKTIN_CUDA_EMBED_PTX")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if arch_list.len() == 1 {
            // Single-arch builds emit SASS-only (`code=sm_XX`) by default to reclaim
            // ~150-300 KiB of redundant PTX; opt into forward-compat PTX via
            // `OKTIN_CUDA_EMBED_PTX=1` or multi-arch `OKTIN_CUDA_ARCH=sm_XX,sm_YY`.
            cmd.arg(arch_to_gencode(&arch_list[0]));
            if embed_ptx {
                cmd.arg(arch_to_ptx_gencode(&arch_list[0]));
            }
        } else {
            for arch in &arch_list {
                cmd.arg(arch_to_gencode(arch));
            }
            if let Some(highest) = ptx_arch {
                cmd.arg(arch_to_ptx_gencode(highest));
            }
        }
        if family {
            cmd.arg(arch_to_ptx_gencode(&arch_list[0]));
        }
        if !cfg!(target_os = "windows") {
            cmd.args([
                "-Xcompiler",
                "-fPIC,-Os,-ffunction-sections,-fdata-sections,-fno-exceptions,-fno-rtti,-fno-asynchronous-unwind-tables,-fno-unwind-tables,-fvisibility=hidden",
            ]);
        }
        let status = cmd
            .args(["-c", &src, "-o"])
            .arg(dst)
            .status()
            .expect("failed to invoke nvcc");
        assert!(status.success(), "nvcc compilation of {src} failed");
    }

    let archive_ok = if cfg!(target_os = "windows") {
        Command::new(&nvcc)
            .arg("-lib")
            .args(&objects)
            .arg("-o")
            .arg(&lib_path)
            .status()
            .expect("failed to archive CUDA library with nvcc -lib")
            .success()
    } else {
        Command::new("ar")
            .args(["crs"])
            .arg(&lib_path)
            .args(&objects)
            .status()
            .expect("failed to invoke ar")
            .success()
    };
    assert!(archive_ok, "archiving oktin_kernels static library failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=oktin_kernels");

    if let Some(lib_dir) = find_cuda_lib_dir(&nvcc) {
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    if blackwell {
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=cublasLt");
    }
    if !cfg!(target_os = "windows") {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
