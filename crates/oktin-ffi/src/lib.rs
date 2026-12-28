//! Stable C-ABI wrapper around `oktin-engine` (`cdylib` + `staticlib` + `oktin.h`).

use oktin_engine::{DevicePolicy, GenerateParams, KvMode, OktinEngine};
use oktin_protocol::TokenEvent;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub const OKTIN_ABI_VERSION: u32 = 1;

pub struct OktinEngineHandle {
    engine: OktinEngine,
    next_cancel_id: std::sync::atomic::AtomicU64,
    active_cancels: Mutex<Vec<(u64, Arc<AtomicBool>)>>,
}

pub type OktinTokenCb =
    Option<extern "C" fn(token_id: u32, text_utf8: *const c_char, user_data: *mut c_void) -> i32>;

#[unsafe(no_mangle)]
pub extern "C" fn oktin_abi_version() -> u32 {
    OKTIN_ABI_VERSION
}

/// Loads an Oktin engine instance from a model directory/file path.
/// Returns NULL on invalid arguments or load failure.
///
/// # Safety
/// `model_path` must be a valid NUL-terminated UTF-8 C string; `device` and `kv_mode` may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_engine_load(
    model_path: *const c_char,
    device: *const c_char,
    kv_mode: *const c_char,
) -> *mut OktinEngineHandle {
    unsafe {
        if model_path.is_null() {
            return std::ptr::null_mut();
        }
        let Ok(path_str) = CStr::from_ptr(model_path).to_str() else {
            return std::ptr::null_mut();
        };
        let dev_policy = if device.is_null() {
            DevicePolicy::Auto
        } else {
            match CStr::from_ptr(device)
                .to_str()
                .unwrap_or("auto")
                .to_ascii_lowercase()
                .as_str()
            {
                "cpu" => DevicePolicy::Cpu,
                "cuda" => DevicePolicy::Cuda,
                "vulkan" => DevicePolicy::Vulkan,
                "metal" => DevicePolicy::Metal,
                "rocm" => DevicePolicy::Rocm,
                _ => DevicePolicy::Auto,
            }
        };
        let kv = if kv_mode.is_null() {
            KvMode::K8V4
        } else {
            CStr::from_ptr(kv_mode)
                .to_str()
                .ok()
                .and_then(KvMode::parse)
                .unwrap_or(KvMode::K8V4)
        };

        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || match OktinEngine::builder()
                .model_path(path_str)
                .device(dev_policy)
                .kv_quant(kv)
                .build()
            {
                Ok(engine) => Box::into_raw(Box::new(OktinEngineHandle {
                    engine,
                    next_cancel_id: std::sync::atomic::AtomicU64::new(1),
                    active_cancels: Mutex::new(Vec::new()),
                })),
                Err(_) => std::ptr::null_mut(),
            },
        ))
        .unwrap_or(std::ptr::null_mut())
    }
}

struct ActiveCancelGuard<'a> {
    slots: &'a Mutex<Vec<(u64, Arc<AtomicBool>)>>,
    id: u64,
}

impl Drop for ActiveCancelGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.slots.lock() {
            guard.retain(|(id, _)| *id != self.id);
        }
    }
}

unsafe fn run_ffi_generate<F>(
    handle: *mut OktinEngineHandle,
    max_tokens: usize,
    temperature: f32,
    callback: OktinTokenCb,
    user_data: *mut c_void,
    run: F,
) -> i32
where
    F: FnOnce(
        &OktinEngine,
        &GenerateParams,
        Arc<AtomicBool>,
        &mut dyn FnMut(TokenEvent),
    ) -> Result<oktin_protocol::RunReceipt, oktin_protocol::EngineError>,
{
    unsafe {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let h = &*handle;
            let call_id = h.next_cancel_id.fetch_add(1, Ordering::Relaxed);
            let call_cancel = Arc::new(AtomicBool::new(false));
            if let Ok(mut guard) = h.active_cancels.lock() {
                guard.push((call_id, Arc::clone(&call_cancel)));
            }
            let _cancel_guard = ActiveCancelGuard {
                slots: &h.active_cancels,
                id: call_id,
            };
            let params = GenerateParams {
                max_tokens,
                temperature,
                ..GenerateParams::default()
            };
            let mut on_event = |ev: TokenEvent| {
                if let TokenEvent::Delta { token_id, text } = ev
                    && let Some(cb) = callback
                {
                    let clean = text.replace('\0', "");
                    let c_text = CString::new(clean).unwrap_or_default();
                    let keep = cb(token_id, c_text.as_ptr(), user_data);
                    if keep == 0 {
                        call_cancel.store(true, Ordering::SeqCst);
                    }
                }
            };
            run(&h.engine, &params, Arc::clone(&call_cancel), &mut on_event)
        }));

        match res {
            Ok(Ok(receipt)) => receipt.output_tokens.min(i32::MAX as usize) as i32,
            _ => -1,
        }
    }
}

/// Runs synchronous generation with streaming C callback.
/// Returns generated token count (`>= 0`), or `-1` on error.
///
/// # Safety
/// `handle` must be a valid pointer returned by `oktin_engine_load`, and `prompt_tokens` must
/// point to at least `n_tokens` `u32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_engine_generate(
    handle: *mut OktinEngineHandle,
    prompt_tokens: *const u32,
    n_tokens: usize,
    max_tokens: usize,
    temperature: f32,
    callback: OktinTokenCb,
    user_data: *mut c_void,
) -> i32 {
    unsafe {
        if handle.is_null() || prompt_tokens.is_null() || n_tokens == 0 {
            return -1;
        }
        let tokens = std::slice::from_raw_parts(prompt_tokens, n_tokens);
        run_ffi_generate(
            handle,
            max_tokens,
            temperature,
            callback,
            user_data,
            |engine, params, cancel, on_event| engine.generate(tokens, params, cancel, on_event),
        )
    }
}

/// Runs synchronous generation from a NUL-terminated UTF-8 text prompt using the model's tokenizer.
/// Returns generated token count (`>= 0`), or `-1` on error.
///
/// # Safety
/// `handle` must be a valid pointer returned by `oktin_engine_load`, and `prompt_utf8` must be
/// a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_engine_generate_text(
    handle: *mut OktinEngineHandle,
    prompt_utf8: *const c_char,
    max_tokens: usize,
    temperature: f32,
    callback: OktinTokenCb,
    user_data: *mut c_void,
) -> i32 {
    unsafe {
        if handle.is_null() || prompt_utf8.is_null() {
            return -1;
        }
        let Ok(prompt_str) = CStr::from_ptr(prompt_utf8).to_str() else {
            return -1;
        };
        if prompt_str.is_empty() {
            return -1;
        }
        run_ffi_generate(
            handle,
            max_tokens,
            temperature,
            callback,
            user_data,
            |engine, params, cancel, on_event| {
                engine.generate_text(prompt_str, params, cancel, on_event)
            },
        )
    }
}

/// Requests cooperative cancellation of the active generation on `handle`.
///
/// # Safety
/// `handle` must be a valid pointer returned by `oktin_engine_load` or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_engine_cancel(handle: *mut OktinEngineHandle) {
    unsafe {
        if let Some(h) = handle.as_ref() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if let Ok(guard) = h.active_cancels.lock() {
                    for (_, flag) in guard.iter() {
                        flag.store(true, Ordering::SeqCst);
                    }
                }
            }));
        }
    }
}

/// Trims reclaimable KV/scratch memory and returns bytes freed.
///
/// # Safety
/// `handle` must be a valid pointer returned by `oktin_engine_load` or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_engine_trim(handle: *mut OktinEngineHandle) -> usize {
    unsafe {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some(h) = handle.as_ref() {
                h.engine.trim()
            } else {
                0
            }
        }))
        .unwrap_or(0)
    }
}

/// Writes engine telemetry JSON into `out_buf` (up to `out_cap` bytes including NUL).
/// Returns total bytes required (excluding NUL).
///
/// # Safety
/// `handle` must be valid, and if `out_buf` is non-NULL it must have at least `out_cap` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_engine_stats_json(
    handle: *mut OktinEngineHandle,
    out_buf: *mut c_char,
    out_cap: usize,
) -> usize {
    unsafe {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some(h) = handle.as_ref() else {
                return 0;
            };
            let json = h.engine.stats_json();
            let bytes = json.as_bytes();
            if !out_buf.is_null() && out_cap > 0 {
                let copy_len = bytes.len().min(out_cap - 1);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, copy_len);
                *out_buf.add(copy_len) = 0;
            }
            bytes.len()
        }))
        .unwrap_or(0)
    }
}

/// Frees an `OktinEngineHandle`.
///
/// # Safety
/// `handle` must have been returned by `oktin_engine_load` (or be NULL) and not previously freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_engine_free(handle: *mut OktinEngineHandle) {
    unsafe {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if !handle.is_null() {
                drop(Box::from_raw(handle));
            }
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffi_abi_and_null_safety() {
        assert_eq!(oktin_abi_version(), 1);
        unsafe {
            assert!(
                oktin_engine_load(std::ptr::null(), std::ptr::null(), std::ptr::null()).is_null()
            );
            assert_eq!(
                oktin_engine_generate(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    0,
                    16,
                    0.0,
                    None,
                    std::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(
                oktin_engine_generate_text(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    16,
                    0.0,
                    None,
                    std::ptr::null_mut()
                ),
                -1
            );
            oktin_engine_cancel(std::ptr::null_mut());
            assert_eq!(oktin_engine_trim(std::ptr::null_mut()), 0);
            assert_eq!(
                oktin_engine_stats_json(std::ptr::null_mut(), std::ptr::null_mut(), 0),
                0
            );
            oktin_engine_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn test_ffi_load_missing_model_returns_null() {
        let missing = std::ffi::CString::new("/nonexistent/oktin-model").expect("cstr");
        let dev = std::ffi::CString::new("cpu").expect("cstr");
        let kv = std::ffi::CString::new("k8v4").expect("cstr");
        unsafe {
            assert!(oktin_engine_load(missing.as_ptr(), dev.as_ptr(), kv.as_ptr()).is_null());
        }
    }

    #[test]
    fn test_ffi_e2e_synthetic_safetensors_lifecycle() {
        extern "C" fn collect_cb(
            _token_id: u32,
            _text_utf8: *const c_char,
            user_data: *mut c_void,
        ) -> i32 {
            if !user_data.is_null() {
                unsafe {
                    let count = &mut *(user_data as *mut usize);
                    *count += 1;
                }
            }
            1
        }

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("oktin_ffi_e2e_{}_{}", std::process::id(), unique));
        std::fs::create_dir_all(&dir).expect("create temp model dir");

        let hidden = 16usize;
        let vocab = 32usize;
        let intermediate = 32usize;
        let heads = 2usize;
        let kv_heads = 2usize;
        let head_dim = hidden / heads;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;

        let config_json = format!(
            "{{\"hidden_size\":{hidden},\"num_hidden_layers\":1,\"vocab_size\":{vocab},\"num_attention_heads\":{heads},\"num_key_value_heads\":{kv_heads},\"intermediate_size\":{intermediate},\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0,\"eos_token_id\":2,\"max_position_embeddings\":128}}"
        );
        std::fs::write(dir.join("config.json"), config_json).expect("write config.json");

        let mut vocab_entries = Vec::new();
        for i in 0..vocab {
            let tok = match i {
                0 => "<unk>".to_string(),
                1 => "<s>".to_string(),
                2 => "</s>".to_string(),
                3 => "hello".to_string(),
                4 => "world".to_string(),
                _ => format!("t{i}"),
            };
            vocab_entries.push(format!("\"{tok}\":{i}"));
        }
        let tokenizer_json = format!(
            "{{\"model\":{{\"vocab\":{{{}}},\"merges\":[]}},\"added_tokens\":[{{\"id\":1,\"content\":\"<s>\"}},{{\"id\":2,\"content\":\"</s>\"}}]}}",
            vocab_entries.join(",")
        );
        std::fs::write(dir.join("tokenizer.json"), tokenizer_json).expect("write tokenizer.json");

        let tensors: Vec<(&str, Vec<usize>, f32)> = vec![
            ("model.embed_tokens.weight", vec![vocab, hidden], 0.05),
            ("model.norm.weight", vec![hidden], 1.0),
            ("model.layers.0.input_layernorm.weight", vec![hidden], 1.0),
            (
                "model.layers.0.self_attn.q_proj.weight",
                vec![q_dim, hidden],
                0.02,
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                vec![kv_dim, hidden],
                0.02,
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                vec![kv_dim, hidden],
                0.02,
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                vec![hidden, q_dim],
                0.02,
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                vec![hidden],
                1.0,
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                vec![intermediate, hidden],
                0.02,
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                vec![intermediate, hidden],
                0.02,
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                vec![hidden, intermediate],
                0.02,
            ),
        ];

        let mut header_parts = Vec::new();
        let mut raw_data = Vec::new();
        for (name, shape, fill_val) in &tensors {
            let elem_count: usize = shape.iter().product();
            let start = raw_data.len();
            let bits = (fill_val.to_bits() >> 16) as u16;
            let le = bits.to_le_bytes();
            for _ in 0..elem_count {
                raw_data.extend_from_slice(&le);
            }
            let end = raw_data.len();
            let shape_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            header_parts.push(format!(
                "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header_json = format!("{{{}}}", header_parts.join(","));
        let mut safetensors_bytes = Vec::with_capacity(8 + header_json.len() + raw_data.len());
        safetensors_bytes.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        safetensors_bytes.extend_from_slice(header_json.as_bytes());
        safetensors_bytes.extend_from_slice(&raw_data);
        let model_file = dir.join("model.safetensors");
        std::fs::write(&model_file, safetensors_bytes).expect("write model.safetensors");

        let model_c = CString::new(model_file.to_str().expect("utf8 path")).expect("cstr");
        let dev_c = CString::new("cpu").expect("cstr");
        let kv_c = CString::new("k8v4").expect("cstr");
        let prompt_c = CString::new("hello world").expect("cstr");
        let prompt_tokens = [1u32, 3u32, 4u32];

        unsafe {
            let handle = oktin_engine_load(model_c.as_ptr(), dev_c.as_ptr(), kv_c.as_ptr());
            assert!(
                !handle.is_null(),
                "oktin_engine_load must return non-null handle"
            );

            let mut stats_buf = vec![0u8; 512];
            let stats_len = oktin_engine_stats_json(
                handle,
                stats_buf.as_mut_ptr() as *mut c_char,
                stats_buf.len(),
            );
            assert!(stats_len > 0, "stats JSON must be non-empty");
            let stats_str = CStr::from_ptr(stats_buf.as_ptr() as *const c_char)
                .to_str()
                .expect("valid UTF-8 stats JSON");
            assert!(stats_str.contains("\"backend\":\"cpu\""));

            let mut cb_count = 0usize;
            let gen_rc = oktin_engine_generate(
                handle,
                prompt_tokens.as_ptr(),
                prompt_tokens.len(),
                2,
                0.0,
                Some(collect_cb),
                (&mut cb_count as *mut usize).cast::<c_void>(),
            );
            assert!(gen_rc >= 0, "oktin_engine_generate must return >= 0");
            assert_eq!(cb_count, gen_rc as usize);

            let mut text_cb_count = 0usize;
            let text_rc = oktin_engine_generate_text(
                handle,
                prompt_c.as_ptr(),
                2,
                0.0,
                Some(collect_cb),
                (&mut text_cb_count as *mut usize).cast::<c_void>(),
            );
            assert!(text_rc >= 0, "oktin_engine_generate_text must return >= 0");
            assert_eq!(text_cb_count, text_rc as usize);

            let _freed = oktin_engine_trim(handle);
            oktin_engine_cancel(handle);
            oktin_engine_free(handle);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
