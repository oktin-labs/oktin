use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=native/oktin_metal_bridge.m");
    println!("cargo:rerun-if-changed=../../backends/metal/q4_gemv.metal");

    if env::var_os("CARGO_FEATURE_METAL").is_none() {
        return;
    }
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj_path = out_dir.join("oktin_metal_bridge.o");
    let lib_path = out_dir.join("liboktin_metal_bridge.a");

    let status = Command::new("clang")
        .args([
            "-fobjc-arc",
            "-O3",
            "-c",
            "native/oktin_metal_bridge.m",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke clang for Metal bridge");
    assert!(
        status.success(),
        "clang failed compiling oktin_metal_bridge.m"
    );

    let ar_status = Command::new("ar")
        .args(["crus"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed creating Metal static lib");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=oktin_metal_bridge");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
