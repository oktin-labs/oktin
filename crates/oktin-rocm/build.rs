use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn is_windows_target() -> bool {
    env::var("CARGO_CFG_TARGET_OS")
        .map(|os| os == "windows")
        .unwrap_or(cfg!(target_os = "windows"))
}

fn find_on_path(bin: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let p = dir.join(bin);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn find_hipcc() -> Option<PathBuf> {
    let win = is_windows_target();
    let exe_name = if win { "hipcc.exe" } else { "hipcc" };
    for var in ["HIP_PATH", "ROCM_PATH"] {
        if let Ok(home) = env::var(var) {
            let p = Path::new(&home).join("bin").join(exe_name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if let Some(p) = find_on_path(exe_name) {
        return Some(p);
    }
    if win {
        for cand in [
            r"C:\Program Files\AMD\ROCm\7.2\bin\hipcc.exe",
            r"C:\Program Files\AMD\ROCm\7.1\bin\hipcc.exe",
            r"C:\Program Files\AMD\ROCm\6.4\bin\hipcc.exe",
            r"C:\Program Files\AMD\ROCm\6.2\bin\hipcc.exe",
        ] {
            let p = Path::new(cand);
            if p.is_file() {
                return Some(p.to_path_buf());
            }
        }
    } else {
        for cand in ["/opt/rocm/bin/hipcc", "/usr/bin/hipcc"] {
            let p = Path::new(cand);
            if p.is_file() {
                return Some(p.to_path_buf());
            }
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
    if !is_windows_target()
        && let Ok(out) = Command::new("rocminfo").output()
        && out.status.success()
    {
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
    // Includes RDNA 1 (gfx1010/gfx1012), RDNA 2 (gfx1030), RDNA 3 (gfx1100-1102),
    // RDNA 4 (gfx1200-1201), and CDNA 3 (gfx942).
    vec![
        "gfx942".to_string(),
        "gfx1010".to_string(),
        "gfx1012".to_string(),
        "gfx1030".to_string(),
        "gfx1100".to_string(),
        "gfx1101".to_string(),
        "gfx1102".to_string(),
        "gfx1200".to_string(),
        "gfx1201".to_string(),
    ]
}

fn archive_static_lib(out_dir: &Path, obj_path: &Path, hip_root: Option<&Path>) {
    let win = is_windows_target();
    if win {
        let lib_path = out_dir.join("oktin_rocm_kernels.lib");
        if let Some(lib_exe) = find_on_path("lib.exe") {
            let status = Command::new(lib_exe)
                .arg("/NOLOGO")
                .arg(format!("/OUT:{}", lib_path.display()))
                .arg(obj_path)
                .status()
                .expect("failed to invoke MSVC lib.exe");
            assert!(status.success(), "lib.exe failed creating ROCm static lib");
            return;
        }
        let ar = find_on_path("llvm-ar.exe")
            .or_else(|| find_on_path("ar.exe"))
            .or_else(|| {
                hip_root.and_then(|r| {
                    [
                        r.join("bin").join("llvm-ar.exe"),
                        r.join("lib").join("llvm").join("bin").join("llvm-ar.exe"),
                    ]
                    .into_iter()
                    .find(|p| p.is_file())
                })
            })
            .expect("neither lib.exe nor llvm-ar.exe found to archive ROCm static lib");
        let status = Command::new(ar)
            .args(["crus"])
            .arg(&lib_path)
            .arg(obj_path)
            .status()
            .expect("failed to invoke llvm-ar/ar");
        assert!(status.success(), "archiver failed creating ROCm static lib");
    } else {
        let lib_path = out_dir.join("liboktin_rocm_kernels.a");
        let ar = find_on_path("ar")
            .or_else(|| find_on_path("llvm-ar"))
            .unwrap_or_else(|| PathBuf::from("ar"));
        let ar_status = Command::new(ar)
            .args(["crus"])
            .arg(&lib_path)
            .arg(obj_path)
            .status()
            .expect("failed to invoke ar");
        assert!(ar_status.success(), "ar failed creating ROCm static lib");
    }
}

fn main() {
    println!("cargo:rerun-if-changed=../../backends/rocm/q4_gemv.hip");
    println!("cargo:rerun-if-env-changed=OKTIN_ROCM_ARCH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=HIP_PATH");

    if env::var_os("CARGO_FEATURE_ROCM").is_none() {
        return;
    }

    let win = is_windows_target();
    let hipcc = find_hipcc().expect(
        "hipcc not found. Install AMD HIP SDK / ROCm toolkit and set HIP_PATH or ROCM_PATH before building with --features rocm",
    );
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj_path = out_dir.join(if win {
        "oktin_rocm_kernels.obj"
    } else {
        "oktin_rocm_kernels.o"
    });

    let mut cmd = Command::new(&hipcc);
    cmd.arg("-O3").arg("-c");
    if !win {
        cmd.arg("-fPIC");
    }
    for arch in detect_gfx_targets() {
        cmd.arg(format!("--offload-arch={arch}"));
    }
    cmd.arg("../../backends/rocm/q4_gemv.hip")
        .arg("-o")
        .arg(&obj_path);

    let status = cmd.status().expect("failed to invoke hipcc");
    assert!(status.success(), "hipcc failed compiling q4_gemv.hip");

    let hip_root = env::var("HIP_PATH")
        .or_else(|_| env::var("ROCM_PATH"))
        .ok()
        .map(PathBuf::from)
        .or_else(|| {
            hipcc
                .parent()
                .and_then(|p| p.parent())
                .map(Path::to_path_buf)
        });

    archive_static_lib(&out_dir, &obj_path, hip_root.as_deref());

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    if let Some(root) = hip_root {
        println!(
            "cargo:rustc-link-search=native={}",
            root.join("lib").display()
        );
    } else if !win {
        println!("cargo:rustc-link-search=native=/opt/rocm/lib");
    }
    println!("cargo:rustc-link-lib=static=oktin_rocm_kernels");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
}
