use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_hipcc() -> Option<PathBuf> {
    if let Ok(home) = env::var("ROCM_PATH") {
        let p = Path::new(&home).join("bin/hipcc");
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(out) = Command::new("which").arg("hipcc").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() && Path::new(&s).is_file() {
                return Some(PathBuf::from(s));
            }
        }
    }
    for cand in ["/opt/rocm/bin/hipcc", "/usr/bin/hipcc"] {
        let p = Path::new(cand);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    None
}

fn detect_gfx_targets() -> Vec<String> {
    if let Ok(val) = env::var("OKTIN_ROCM_ARCH") {
        let parsed: Vec<String> = val
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !parsed.is_empty() {
            return parsed;
        }
    }
    if let Ok(out) = Command::new("rocminfo").output() {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                if let Some(val) = line.trim().strip_prefix("Name:") {
                    let name = val.trim();
                    if name.starts_with("gfx") {
                        return vec![name.to_string()];
                    }
                }
            }
        }
    }
    vec![
        "gfx942".to_string(),
        "gfx1100".to_string(),
        "gfx1030".to_string(),
    ]
}

fn main() {
    println!("cargo:rerun-if-changed=../../backends/rocm/q4_gemv.hip");
    println!("cargo:rerun-if-env-changed=OKTIN_ROCM_ARCH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");

    if env::var_os("CARGO_FEATURE_ROCM").is_none() {
        return;
    }

    let hipcc = find_hipcc().expect(
        "hipcc not found. Install ROCm toolkit or set ROCM_PATH before building with --features rocm",
    );
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj_path = out_dir.join("oktin_rocm_kernels.o");
    let lib_path = out_dir.join("liboktin_rocm_kernels.a");

    let mut cmd = Command::new(&hipcc);
    cmd.arg("-O3").arg("-fPIC").arg("-c");
    for arch in detect_gfx_targets() {
        cmd.arg(format!("--offload-arch={arch}"));
    }
    cmd.arg("../../backends/rocm/q4_gemv.hip")
        .arg("-o")
        .arg(&obj_path);

    let status = cmd.status().expect("failed to invoke hipcc");
    assert!(status.success(), "hipcc failed compiling q4_gemv.hip");

    let ar_status = Command::new("ar")
        .args(["crus"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed creating ROCm static lib");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    if let Ok(rocm_path) = env::var("ROCM_PATH") {
        println!(
            "cargo:rustc-link-search=native={}",
            Path::new(&rocm_path).join("lib").display()
        );
    } else {
        println!("cargo:rustc-link-search=native=/opt/rocm/lib");
    }
    println!("cargo:rustc-link-lib=static=oktin_rocm_kernels");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
}
