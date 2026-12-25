"""Minimal zero-dependency Python ctypes wrapper for liboktin_ffi."""

import ctypes
import sys

TOKEN_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_void_p)


def main() -> int:
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <liboktin_ffi.so> <model_path>")
        return 1

    lib = ctypes.CDLL(sys.argv[1])
    lib.oktin_abi_version.restype = ctypes.c_uint32
    lib.oktin_engine_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.oktin_engine_load.restype = ctypes.c_void_p
    lib.oktin_engine_generate_text.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_float,
        TOKEN_CB,
        ctypes.c_void_p,
    ]
    lib.oktin_engine_generate_text.restype = ctypes.c_int
    lib.oktin_engine_free.argtypes = [ctypes.c_void_p]

    print(f"Oktin ABI version: {lib.oktin_abi_version()}")
    handle = lib.oktin_engine_load(sys.argv[2].encode(), b"auto", b"k8v4")
    if not handle:
        print("Failed to load model")
        return 1

    @TOKEN_CB
    def on_token(_tok_id: int, text: bytes, _user: int) -> int:
        if text:
            sys.stdout.write(text.decode("utf-8", errors="replace"))
            sys.stdout.flush()
        return 1

    rc = lib.oktin_engine_generate_text(
        handle,
        b"Explain Rust ownership in one sentence.",
        64,
        0.0,
        on_token,
        None,
    )
    print(f"\nGenerated tokens: {rc}")
    lib.oktin_engine_free(handle)
    return 0 if rc >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
