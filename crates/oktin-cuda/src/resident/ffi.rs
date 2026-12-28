#[cfg(feature = "cuda")]
use std::ffi::c_void;

#[cfg(feature = "cuda")]
unsafe extern "C" {
    pub(super) fn oktin_cuda_malloc(dev_ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub(super) fn oktin_cuda_free(dev_ptr: *mut c_void) -> i32;
    pub(super) fn oktin_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub(super) fn oktin_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub(super) fn oktin_cuda_synchronize() -> i32;
    pub(super) fn oktin_cuda_stream_create(out_stream: *mut *mut c_void) -> i32;
    pub(super) fn oktin_cuda_stream_destroy(stream: *mut c_void) -> i32;
    pub(super) fn oktin_cuda_stream_sync(stream: *mut c_void) -> i32;
    pub(super) fn oktin_cuda_set_active_stream(stream: *mut c_void);
    pub(super) fn oktin_cuda_memcpy_h2d_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn oktin_cuda_memcpy_d2h_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn oktin_cuda_graph_begin_capture(stream: *mut c_void) -> i32;
    pub(super) fn oktin_cuda_graph_end_and_instantiate(
        stream: *mut c_void,
        out_graph: *mut *mut c_void,
        out_exec: *mut *mut c_void,
    ) -> i32;
    pub(super) fn oktin_cuda_graph_launch(exec: *mut c_void, stream: *mut c_void) -> i32;
    pub(super) fn oktin_cuda_graph_destroy(graph: *mut c_void, exec: *mut c_void) -> i32;
    pub(super) fn oktin_embed_lookup_bf16_g(
        d_table_bf16: *const c_void,
        d_params: *const i32,
        vocab: i32,
        hidden: i32,
        d_out: *mut f32,
    ) -> i32;
    pub(super) fn oktin_embed_lookup_q4(
        d_table_q4: *const u8,
        d_scales_bf16: *const c_void,
        token_id: i32,
        hidden: i32,
        d_out: *mut f32,
    ) -> i32;
    pub(super) fn oktin_embed_lookup_q4_g(
        d_table_q4: *const u8,
        d_scales_bf16: *const c_void,
        d_params: *const i32,
        vocab: i32,
        hidden: i32,
        d_out: *mut f32,
    ) -> i32;
    pub(super) fn oktin_gqa_attention_kv_bf16_g(
        d_q: *const f32,
        d_k_cache_bf16: *const c_void,
        d_v_cache_bf16: *const c_void,
        d_out: *mut f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        d_params: *const i32,
        scale: f32,
    ) -> i32;
    pub(super) fn oktin_gqa_attention_kv_bf16_q8_g(
        d_q: *const f32,
        d_k_cache_bf16: *const c_void,
        d_v_cache_bf16: *const c_void,
        d_out_pairs: *mut c_void,
        d_out_scales: *mut f32,
        d_out_bias: *mut f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        d_params: *const i32,
        scale: f32,
    ) -> i32;

    pub(super) fn oktin_embed_lookup_bf16(
        d_table_bf16: *const c_void,
        token_id: i32,
        hidden: i32,
        d_out: *mut f32,
    ) -> i32;
    pub(super) fn oktin_bf16_rmsnorm(
        d_x: *const f32,
        d_weight_bf16: *const c_void,
        d_out: *mut f32,
        rows: i32,
        hidden: i32,
        eps: f32,
    ) -> i32;
    pub(super) fn oktin_bf16_gemv_fast(
        d_weight_bf16: *const c_void,
        d_x: *const f32,
        d_out: *mut f32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
    pub(super) fn oktin_q4_gemv_fast(
        d_weight_q4: *const u8,
        d_scales_bf16: *const c_void,
        d_x: *const f32,
        d_out: *mut f32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
    pub(super) fn oktin_add_bf16_bias(d_dst: *mut f32, d_bias_bf16: *const c_void, n: i32) -> i32;
    pub(super) fn oktin_add_inplace_f32(d_a: *mut f32, d_b: *const f32, n: i32) -> i32;
    pub(super) fn oktin_rope_apply(
        d_vec: *mut f32,
        num_heads: i32,
        head_dim: i32,
        pos: i32,
        theta: f32,
    ) -> i32;
    pub(super) fn oktin_kv_append_bf16(
        d_cache_bf16: *mut c_void,
        d_src: *const f32,
        pos: i32,
        kv_dim: i32,
    ) -> i32;
    pub(super) fn oktin_gqa_attention_kv_bf16(
        d_q: *const f32,
        d_k_cache_bf16: *const c_void,
        d_v_cache_bf16: *const c_void,
        d_out: *mut f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        seq_len: i32,
        scale: f32,
    ) -> i32;
    pub(super) fn oktin_swiglu_silu_mul(
        d_gate: *const f32,
        d_up: *const f32,
        d_out: *mut f32,
        n: i32,
    ) -> i32;
    pub(super) fn oktin_apply_repetition_penalty(
        d_logits: *mut f32,
        vocab_size: i32,
        d_recent_tokens: *const u32,
        n_recent: i32,
        penalty: f32,
    ) -> i32;
    pub(super) fn oktin_cuda_host_alloc(host_ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub(super) fn oktin_cuda_host_free(host_ptr: *mut c_void) -> i32;
    pub(super) fn oktin_quantize_q8_g64(
        d_x: *const f32,
        d_out_pairs: *mut c_void,
        d_out_scales: *mut f32,
        d_out_bias: *mut f32,
        n: i32,
    ) -> i32;
    pub(super) fn oktin_q4_gemv_dp4a(
        d_weight_q4: *const u8,
        d_scales_bf16: *const c_void,
        d_bias_bf16: *const c_void,
        d_x_pairs: *const c_void,
        d_x_scales: *const f32,
        d_x_bias: *const f32,
        d_out: *mut f32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
    pub(super) fn oktin_q4_gemv_qkv_dp4a(
        qw: *const u8,
        qs: *const c_void,
        qb: *const c_void,
        kw: *const u8,
        ks: *const c_void,
        kb: *const c_void,
        vw: *const u8,
        vs: *const c_void,
        vb: *const c_void,
        d_x_pairs: *const c_void,
        d_x_scales: *const f32,
        d_x_bias: *const f32,
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *mut f32,
        q_dim: i32,
        kv_dim: i32,
        in_dim: i32,
    ) -> i32;
    pub(super) fn oktin_q4_gemv_swiglu_dp4a(
        gate_w: *const u8,
        gate_s: *const c_void,
        up_w: *const u8,
        up_s: *const c_void,
        d_x_pairs: *const c_void,
        d_x_scales: *const f32,
        d_x_bias: *const f32,
        d_out: *mut f32,
        inter_dim: i32,
        in_dim: i32,
    ) -> i32;
    pub(super) fn oktin_residual_add_rmsnorm(
        d_hidden: *mut f32,
        d_proj: *const f32,
        d_weight_bf16: *const c_void,
        d_out: *mut f32,
        rows: i32,
        hidden: i32,
        eps: f32,
    ) -> i32;
    pub(super) fn oktin_residual_add_rmsnorm_q8(
        d_hidden: *mut f32,
        d_proj: *const f32,
        d_weight_bf16: *const c_void,
        d_out_pairs: *mut c_void,
        d_out_scales: *mut f32,
        d_out_bias: *mut f32,
        hidden: i32,
        eps: f32,
    ) -> i32;
    pub(super) fn oktin_rope_kv_append_g(
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *const f32,
        d_k_cache_bf16: *mut c_void,
        d_v_cache_bf16: *mut c_void,
        d_inv_freq: *const f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        d_params: *const i32,
    ) -> i32;
    pub(super) fn oktin_argmax_fast(
        d_logits: *const f32,
        n: i32,
        d_tmp_vals: *mut f32,
        d_tmp_idxs: *mut u32,
        d_out_idx: *mut u32,
    ) -> i32;
    pub(super) fn oktin_q4_gemm_prefill(
        d_weight_q4: *const u8,
        d_scales_bf16: *const c_void,
        d_x: *const f32,
        d_out: *mut f32,
        batch_m: i32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
    pub(super) fn oktin_bf16_gemv_matmul(
        d_weight_bf16: *const c_void,
        d_x: *const f32,
        d_out: *mut f32,
        batch: i32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
    pub(super) fn oktin_embed_lookup_q4_batch(
        d_table_q4: *const u8,
        d_scales_bf16: *const c_void,
        d_tokens: *const u32,
        batch_m: i32,
        vocab: i32,
        hidden: i32,
        d_out: *mut f32,
    ) -> i32;
    pub(super) fn oktin_embed_lookup_bf16_batch(
        d_table_bf16: *const c_void,
        d_tokens: *const u32,
        batch_m: i32,
        vocab: i32,
        hidden: i32,
        d_out: *mut f32,
    ) -> i32;
    pub(super) fn oktin_add_bf16_bias_batch(
        d_dst: *mut f32,
        d_bias_bf16: *const c_void,
        batch_m: i32,
        dim: i32,
    ) -> i32;
    pub(super) fn oktin_rope_kv_append_batch(
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *const f32,
        d_k_cache_bf16: *mut c_void,
        d_v_cache_bf16: *mut c_void,
        d_inv_freq: *const f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
    ) -> i32;
    pub(super) fn oktin_gqa_attention_kv_bf16_batch(
        d_q: *const f32,
        d_k_cache_bf16: *const c_void,
        d_v_cache_bf16: *const c_void,
        d_out: *mut f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        scale: f32,
    ) -> i32;
    pub(super) fn oktin_gqa_attention_kv_bf16_flash_batch(
        d_q: *const f32,
        d_k_cache_bf16: *const c_void,
        d_v_cache_bf16: *const c_void,
        d_out: *mut f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        scale: f32,
    ) -> i32;
    pub(super) fn oktin_rope_kv_append_q8_g(
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *const f32,
        d_k_cache_q8: *mut i8,
        d_v_cache_q8: *mut i8,
        d_k_scales: *mut f32,
        d_v_scales: *mut f32,
        d_inv_freq: *const f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        d_params: *const i32,
    ) -> i32;
    pub(super) fn oktin_rope_kv_append_q8_batch(
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *const f32,
        d_k_cache_q8: *mut i8,
        d_v_cache_q8: *mut i8,
        d_k_scales: *mut f32,
        d_v_scales: *mut f32,
        d_inv_freq: *const f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
    ) -> i32;
    pub(super) fn oktin_gqa_attention_kv_q8_g(
        d_q: *const f32,
        d_k_cache_q8: *const i8,
        d_v_cache_q8: *const i8,
        d_k_scales: *const f32,
        d_v_scales: *const f32,
        d_out: *mut f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        d_params: *const i32,
        scale: f32,
    ) -> i32;
    pub(super) fn oktin_gqa_attention_kv_q8_batch(
        d_q: *const f32,
        d_k_cache_q8: *const i8,
        d_v_cache_q8: *const i8,
        d_k_scales: *const f32,
        d_v_scales: *const f32,
        d_out: *mut f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        scale: f32,
    ) -> i32;
    pub(super) fn oktin_rope_kv_append_k8v4_g(
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *const f32,
        d_k_cache_q8: *mut i8,
        d_v_cache_q4: *mut u8,
        d_k_scales: *mut f32,
        d_v_scales: *mut f32,
        d_inv_freq: *const f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        d_params: *const i32,
    ) -> i32;
    pub(super) fn oktin_rope_kv_append_k8v4_batch(
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *const f32,
        d_k_cache_q8: *mut i8,
        d_v_cache_q4: *mut u8,
        d_k_scales: *mut f32,
        d_v_scales: *mut f32,
        d_inv_freq: *const f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
    ) -> i32;
    pub(super) fn oktin_gqa_attention_kv_k8v4_g(
        d_q: *const f32,
        d_k_cache_q8: *const i8,
        d_v_cache_q4: *const u8,
        d_k_scales: *const f32,
        d_v_scales: *const f32,
        d_out: *mut f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        d_params: *const i32,
        scale: f32,
    ) -> i32;
    pub(super) fn oktin_gqa_attention_kv_k8v4_batch(
        d_q: *const f32,
        d_k_cache_q8: *const i8,
        d_v_cache_q4: *const u8,
        d_k_scales: *const f32,
        d_v_scales: *const f32,
        d_out: *mut f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        scale: f32,
    ) -> i32;
    pub(super) fn oktin_quantize_q8_g64_batch(
        d_x: *const f32,
        d_out_pairs: *mut c_void,
        d_out_scales: *mut f32,
        d_out_bias: *mut f32,
        batch_m: i32,
        n: i32,
    ) -> i32;
    pub(super) fn oktin_q4_gemm_dp4a_prefill(
        d_weight_q4: *const u8,
        d_scales_bf16: *const c_void,
        d_x_pairs: *const c_void,
        d_x_scales: *const f32,
        d_x_bias: *const f32,
        d_out: *mut f32,
        batch_m: i32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
    pub fn oktin_cuda_sm_version(out_major: *mut i32, out_minor: *mut i32) -> i32;
    pub fn oktin_cuda_supports_tma_wgmma() -> i32;
    pub fn oktin_cuda_l2_pin_window(d_ptr: *mut c_void, bytes: usize, hit_ratio: f32) -> i32;
    pub fn oktin_cuda_l2_reset_window() -> i32;
    pub fn oktin_q4_unpack_magic_bf16(
        d_packed: *const u8,
        d_scales_bf16: *const c_void,
        d_out_bf16: *mut c_void,
        rows: i32,
        cols: i32,
    ) -> i32;
    pub fn oktin_turbo_fwht_rotate_f32(
        d_vec: *mut f32,
        num_heads: i32,
        head_dim: i32,
        seed: u64,
    ) -> i32;
    pub fn oktin_geglu_tanh_mul(
        d_gate: *const f32,
        d_up: *const f32,
        d_out: *mut f32,
        n: i32,
    ) -> i32;
    pub fn oktin_scale_inplace_f32(d_x: *mut f32, scale: f32, n: i32) -> i32;
    pub fn oktin_logit_softcap_f32(d_logits: *mut f32, cap: f32, n: i32) -> i32;
    pub fn oktin_cuda_set_device(dev: i32) -> i32;
    pub fn oktin_cuda_get_device(dev: *mut i32) -> i32;
    pub fn oktin_cuda_mem_info_device(dev: i32, free_b: *mut usize, total_b: *mut usize) -> i32;
    pub fn oktin_cuda_device_props(
        dev: i32,
        name_buf: *mut u8,
        name_len: usize,
        major: *mut i32,
        minor: *mut i32,
    ) -> i32;
    pub fn oktin_cuda_can_access_peer(dev: i32, peer: i32, can_access: *mut i32) -> i32;
    pub fn oktin_cuda_enable_peer_access(peer: i32) -> i32;
    pub fn oktin_cuda_memcpy_peer_async(
        dst: *mut c_void,
        dst_dev: i32,
        src: *const c_void,
        src_dev: i32,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn oktin_cuda_event_create(out_event: *mut *mut c_void) -> i32;
    pub fn oktin_cuda_event_record(event: *mut c_void, stream: *mut c_void) -> i32;
    pub fn oktin_cuda_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> i32;
    pub fn oktin_cuda_event_destroy(event: *mut c_void) -> i32;
    pub fn oktin_cuda_malloc_host(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn oktin_cuda_free_host(ptr: *mut c_void) -> i32;
}
