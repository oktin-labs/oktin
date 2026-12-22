use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(cuda_home) = env::var("CUDA_HOME") {
        let p = Path::new(&cuda_home).join("bin/nvcc");
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join("nvcc");
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }
    for candidate in [
        "/usr/local/cuda-13.2/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
        "/usr/bin/nvcc",
    ] {
        let p = Path::new(candidate);
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }
    None
}

fn detect_gpu_arch() -> Option<String> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let first = text.lines().map(str::trim).find(|l| !l.is_empty())?;
    let mut parts = first.split('.');
    let major = parts.next()?.trim();
    let minor = parts.next()?.trim();
    if major.chars().all(|c| c.is_ascii_digit()) && minor.chars().all(|c| c.is_ascii_digit()) {
        Some(format!("sm_{major}{minor}"))
    } else {
        None
    }
}

fn arch_to_gencode(arch: &str) -> String {
    let trimmed = arch.trim();
    let code = trimmed
        .strip_prefix("sm_")
        .or_else(|| trimmed.strip_prefix("compute_"))
        .unwrap_or(trimmed);
    format!("-gencode=arch=compute_{code},code=sm_{code}")
}

fn find_cuda_lib_dir(nvcc: &Path) -> Option<PathBuf> {
    if let Ok(cuda_home) = env::var("CUDA_HOME") {
        let p = Path::new(&cuda_home).join("lib64");
        if p.exists() {
            return Some(p);
        }
    }
    if let Some(root) = nvcc.parent().and_then(Path::parent) {
        let p = root.join("lib64");
        if p.exists() {
            return Some(p);
        }
    }
    for lib_dir in ["/usr/local/cuda-13.2/lib64", "/usr/local/cuda/lib64"] {
        let p = Path::new(lib_dir);
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=kernels/oktin_kernels.cu");
    println!("cargo:rerun-if-env-changed=OKTIN_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let nvcc = find_nvcc().expect(
        "CUDA feature enabled but nvcc was not found. Set CUDA_HOME, add nvcc to PATH, or install CUDA toolkit.",
    );

    let arch_env = env::var("OKTIN_CUDA_ARCH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(detect_gpu_arch)
        .unwrap_or_else(|| "sm_86".to_string());

    let arch_list: Vec<String> = arch_env
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("oktin_kernels.o");
    let lib_path = out_dir.join("liboktin_kernels.a");

    let mut cmd = Command::new(&nvcc);
    cmd.args(["-O3", "--use_fast_math"]);
    if arch_list.len() == 1 {
        cmd.arg(format!("-arch={}", arch_list[0]));
    } else {
        for arch in &arch_list {
            cmd.arg(arch_to_gencode(arch));
        }
    }
    let status = cmd
        .args([
            "-Xcompiler",
            "-fPIC",
            "-c",
            "kernels/oktin_kernels.cu",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke nvcc");
    assert!(
        status.success(),
        "nvcc compilation of oktin_kernels.cu failed"
    );

    let ar_status = Command::new("ar")
        .args(["crs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(
        ar_status.success(),
        "ar archiving of liboktin_kernels.a failed"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=oktin_kernels");

    if let Some(lib_dir) = find_cuda_lib_dir(&nvcc) {
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
