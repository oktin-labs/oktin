use std::env;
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
    println!("cargo:rerun-if-changed=kernels/oktin_kernels.cu");
    println!("cargo:rerun-if-changed=kernels/mini_blas_gemm.cu");
    println!("cargo:rerun-if-env-changed=OKTIN_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let nvcc = find_nvcc().expect(
        "CUDA feature enabled but nvcc was not found. Set CUDA_HOME/CUDA_PATH, add nvcc to PATH, or install the CUDA toolkit.",
    );

    let supported = supported_nvcc_archs(&nvcc);
    let raw_archs: Vec<String> = match env::var("OKTIN_CUDA_ARCH")
        .ok()
        .filter(|s| !s.trim().is_empty())
    {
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

    let mut arch_list: Vec<String> = Vec::new();
    for arch in raw_archs {
        if supported.is_empty() || supported.iter().any(|s| s == &arch) {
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
    let obj_path = out_dir.join("oktin_kernels.o");
    let mini_blas_obj_path = out_dir.join("mini_blas_gemm.o");
    let lib_path = if cfg!(target_os = "windows") {
        out_dir.join("oktin_kernels.lib")
    } else {
        out_dir.join("liboktin_kernels.a")
    };

    let sources = [
        ("kernels/oktin_kernels.cu", &obj_path),
        ("kernels/mini_blas_gemm.cu", &mini_blas_obj_path),
    ];
    for (src, dst) in sources {
        let mut cmd = Command::new(&nvcc);
        cmd.args(["-O3", "--use_fast_math", "-Xfatbin=-compress-all"]);
        if arch_list.len() == 1 {
            cmd.arg(format!("-arch={}", arch_list[0]));
        } else {
            for arch in &arch_list {
                cmd.arg(arch_to_gencode(arch));
            }
            if let Some(highest) = arch_list.last() {
                cmd.arg(arch_to_ptx_gencode(highest));
            }
        }
        if !cfg!(target_os = "windows") {
            cmd.args(["-Xcompiler", "-fPIC"]);
        }
        let status = cmd
            .args(["-c", src, "-o"])
            .arg(dst)
            .status()
            .expect("failed to invoke nvcc");
        assert!(status.success(), "nvcc compilation of {src} failed");
    }

    let archive_ok = if cfg!(target_os = "windows") {
        Command::new(&nvcc)
            .arg("-lib")
            .arg(&obj_path)
            .arg(&mini_blas_obj_path)
            .arg("-o")
            .arg(&lib_path)
            .status()
            .expect("failed to archive CUDA library with nvcc -lib")
            .success()
    } else {
        Command::new("ar")
            .args(["crs"])
            .arg(&lib_path)
            .arg(&obj_path)
            .arg(&mini_blas_obj_path)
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
    if !cfg!(target_os = "windows") {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
