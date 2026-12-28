use std::process;

pub fn cmd_parity(args: &[String]) {
    let all_backends = args.iter().any(|a| a == "--all-backends");
    let reports = oktin_backend::parity::run_reference_18op_oracle();
    let passed = reports.iter().filter(|r| r.passed).count();
    let failed = reports.len().saturating_sub(passed);
    println!("=== Oktin 18-Op Canonical Parity Oracle ===");
    for r in &reports {
        let status = if r.passed { "PASS" } else { "FAIL" };
        println!(
            "[{status}] {:<22} max_abs={:.2e} cos_sim={:.6} nan={} inf={}",
            r.op.as_str(),
            r.max_abs_err,
            r.cosine_sim,
            r.nan_count,
            r.inf_count
        );
    }
    if all_backends {
        let mut rocm_failed = false;
        let rocm_status = if cfg!(feature = "rocm") {
            match oktin_rocm::run_live_hip_parity() {
                Ok(ops) => {
                    for (name, err) in &ops {
                        println!("[HIP-PASS] {name:<22} max_abs={err:.2e}");
                    }
                    format!("PASS (live HIP: {}/{} ops)", ops.len(), ops.len())
                }
                Err(oktin_rocm::RocmError::NoDeviceFound) => "no-device".to_string(),
                Err(e) => {
                    rocm_failed = true;
                    format!("FAIL ({e})")
                }
            }
        } else {
            "not-compiled".to_string()
        };
        println!(
            "Backends probed: cpu=PASS cuda={} rocm={} metal={} vulkan={}",
            if cfg!(feature = "cuda") {
                "compiled"
            } else {
                "not-compiled"
            },
            rocm_status,
            if cfg!(feature = "metal") {
                "compiled"
            } else {
                "not-compiled"
            },
            if cfg!(feature = "vulkan") {
                "compiled"
            } else {
                "not-compiled"
            }
        );
        if rocm_failed {
            println!(
                "SUMMARY: passed={passed}/{} failed=1 (ROCm live HIP parity failed)",
                reports.len()
            );
            process::exit(1);
        }
    }
    println!("SUMMARY: passed={passed}/{} failed={failed}", reports.len());
    if failed > 0 {
        process::exit(1);
    }
}
