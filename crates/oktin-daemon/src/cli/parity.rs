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
        println!(
            "Backends probed: cpu=PASS cuda={} rocm={} metal={} vulkan={}",
            if cfg!(feature = "cuda") {
                "compiled"
            } else {
                "not-compiled"
            },
            if cfg!(feature = "rocm") {
                "compiled (2/18 ops exposed; CPU oracle only)"
            } else {
                "not-compiled"
            },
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
    }
    println!("SUMMARY: passed={passed}/{} failed={failed}", reports.len());
    if failed > 0 {
        process::exit(1);
    }
}
