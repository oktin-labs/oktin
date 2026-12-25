#![no_main]
use libfuzzer_sys::fuzz_target;
use oktin_loader::open_model_auto;

fuzz_target!(|data: &[u8]| {
    let dir = std::env::temp_dir().join(format!("oktin_fuzz_loader_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("input.safetensors");
    if std::fs::write(&path, data).is_ok() {
        let _ = open_model_auto(&path);
    }
});
