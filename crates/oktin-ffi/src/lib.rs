//! Stable C-ABI wrapper around `oktin-engine` (`cdylib` + `staticlib` + `oktin.h`).

use oktin_engine::{DevicePolicy, GenerateParams, KvMode, OktinEngine};
use oktin_protocol::TokenEvent;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub const OKTIN_ABI_VERSION: u32 = 1;

pub struct OktinEngineHandle {
    engine: OktinEngine,
    active_cancel: Mutex<Option<Arc<AtomicBool>>>,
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
                    active_cancel: Mutex::new(None),
                })),
                Err(_) => std::ptr::null_mut(),
            },
        ))
        .unwrap_or(std::ptr::null_mut())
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
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let h = &*handle;
            let call_cancel = Arc::new(AtomicBool::new(false));
            if let Ok(mut guard) = h.active_cancel.lock() {
                *guard = Some(Arc::clone(&call_cancel));
            }
            let tokens = std::slice::from_raw_parts(prompt_tokens, n_tokens);
            let params = GenerateParams {
                max_tokens,
                temperature,
                ..GenerateParams::default()
            };

            let gen_res = h
                .engine
                .generate(tokens, &params, Arc::clone(&call_cancel), |ev| {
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
                });
            if let Ok(mut guard) = h.active_cancel.lock() {
                *guard = None;
            }
            gen_res
        }));

        match res {
            Ok(Ok(receipt)) => receipt.output_tokens.min(i32::MAX as usize) as i32,
            _ => -1,
        }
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
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let h = &*handle;
            let call_cancel = Arc::new(AtomicBool::new(false));
            if let Ok(mut guard) = h.active_cancel.lock() {
                *guard = Some(Arc::clone(&call_cancel));
            }
            let params = GenerateParams {
                max_tokens,
                temperature,
                ..GenerateParams::default()
            };

            let gen_res =
                h.engine
                    .generate_text(prompt_str, &params, Arc::clone(&call_cancel), |ev| {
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
                    });
            if let Ok(mut guard) = h.active_cancel.lock() {
                *guard = None;
            }
            gen_res
        }));

        match res {
            Ok(Ok(receipt)) => receipt.output_tokens.min(i32::MAX as usize) as i32,
            _ => -1,
        }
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
                if let Ok(guard) = h.active_cancel.lock()
                    && let Some(ref flag) = *guard
                {
                    flag.store(true, Ordering::SeqCst);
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
}
