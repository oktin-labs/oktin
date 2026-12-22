use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn compile_spv(src: &str, out: &Path) {
    if let Ok(status) = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.3", src, "-o"])
        .arg(out)
        .status()
    {
        if status.success() {
            return;
        }
    }
    if let Ok(status) = Command::new("glslc")
        .args(["--target-env=vulkan1.3", src, "-o"])
        .arg(out)
        .status()
    {
        if status.success() {
            return;
        }
    }
    panic!(
        "Failed to compile Vulkan shader {src} to SPIR-V. Install glslang-tools (glslangValidator) or shaderc (glslc)."
    );
}

fn main() {
    println!("cargo:rerun-if-changed=../../backends/vulkan/q4_gemv.comp");
    println!("cargo:rerun-if-changed=../../backends/vulkan/rmsnorm.comp");

    if env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    compile_spv(
        "../../backends/vulkan/q4_gemv.comp",
        &out_dir.join("q4_gemv.spv"),
    );
    compile_spv(
        "../../backends/vulkan/rmsnorm.comp",
        &out_dir.join("rmsnorm.spv"),
    );
}
