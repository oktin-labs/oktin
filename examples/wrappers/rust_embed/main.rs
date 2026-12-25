use oktin_engine::{DevicePolicy, GenerateParams, KvMode, OktinEngine, ZdrMode};
use oktin_protocol::TokenEvent;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = std::env::args()
        .nth(1)
        .expect("usage: rust_embed <model_path>");

    let engine = OktinEngine::builder()
        .model_path(model)
        .device(DevicePolicy::Auto)
        .kv_quant(KvMode::K8V4)
        .zdr_mode(ZdrMode::Strict)
        .build()?;

    let cancel = Arc::new(AtomicBool::new(false));
    let _receipt = engine.generate_text("Hello from Rust!", &GenerateParams::default(), cancel, |ev| {
        if let TokenEvent::Delta { text, .. } = ev {
            print!("{text}");
        }
    })?;
    println!();
    Ok(())
}
