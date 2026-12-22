#include <metal_stdlib>
using namespace metal;

// Oktin Apple Silicon Metal kernels (M1–M5 unified-memory ready).
// Consumes Oktin's in-memory Q4Matrix buffer layout (packed nibbles + f32 per-group scales, G=64).

static inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

kernel void q4_g64_gemv(
    device const uchar* weight_q4   [[buffer(0)]],
    device const float* scales      [[buffer(1)]],
    device const float* x           [[buffer(2)]],
    device float* out_y             [[buffer(3)]],
    constant uint& out_dim          [[buffer(4)]],
    constant uint& in_dim           [[buffer(5)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_threadgroup]]
) {
    if (row >= out_dim) return;
    uint groups = in_dim >> 6;
    if (groups == 0u) {
        if (lane == 0u) out_y[row] = 0.0f;
        return;
    }
    device const uchar* w_row = weight_q4 + (size_t)row * (in_dim >> 1);
    device const float* s_row = scales + (size_t)row * groups;

    float sum = 0.0f;
    for (uint g = lane; g < groups; g += 32u) {
        float sc = s_row[g];
        uint p_base = g << 5;
        uint x_base = g << 6;
        float gsum = 0.0f;
        for (uint p = 0u; p < 32u; ++p) {
            uchar byte = w_row[p_base + p];
            float q0 = float(int(byte & 0x0Fu) - 8);
            float q1 = float(int((byte >> 4u) & 0x0Fu) - 8);
            gsum = fma(q0, x[x_base + p * 2u], gsum);
            gsum = fma(q1, x[x_base + p * 2u + 1u], gsum);
        }
        sum = fma(gsum, sc, sum);
    }

    sum = simd_sum(sum);
    if (lane == 0u) {
        out_y[row] = sum;
    }
}

kernel void bf16_gemv(
    device const ushort* weight_bf16 [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device float* out_y              [[buffer(2)]],
    constant uint& out_dim           [[buffer(3)]],
    constant uint& in_dim            [[buffer(4)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_threadgroup]]
) {
    if (row >= out_dim) return;
    device const ushort* w_row = weight_bf16 + (size_t)row * in_dim;
    float sum = 0.0f;
    for (uint i = lane; i < in_dim; i += 32u) {
        sum = fma(bf16_to_f32(w_row[i]), x[i], sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) out_y[row] = sum;
}

kernel void rmsnorm_f32(
    device const float* x           [[buffer(0)]],
    device const float* w           [[buffer(1)]],
    device float* out_y             [[buffer(2)]],
    constant uint& hidden           [[buffer(3)]],
    constant float& eps             [[buffer(4)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (hidden == 0u) return;
    threadgroup float s_sum[128];
    float acc = 0.0f;
    for (uint i = tid; i < hidden; i += 128u) {
        float v = x[i];
        acc = fma(v, v, acc);
    }
    s_sum[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(s_sum[0] / float(hidden) + eps);
    for (uint i = tid; i < hidden; i += 128u) {
        out_y[i] = x[i] * inv_rms * w[i];
    }
}

kernel void rope_apply_f32(
    device float* vec               [[buffer(0)]],
    constant uint& num_heads        [[buffer(1)]],
    constant uint& head_dim         [[buffer(2)]],
    constant uint& pos              [[buffer(3)]],
    constant float& theta           [[buffer(4)]],
    uint h                          [[threadgroup_position_in_grid]],
    uint i                          [[thread_index_in_threadgroup]]
) {
    uint half_d = head_dim >> 1u;
    if (h >= num_heads || i >= half_d) return;
    float freq = 1.0f / pow(theta, (2.0f * float(i)) / float(head_dim));
    float angle = float(pos) * freq;
    float s = sin(angle);
    float c = cos(angle);
    device float* head = vec + (size_t)h * head_dim;
    float x0 = head[i];
    float x1 = head[i + half_d];
    head[i] = x0 * c - x1 * s;
    head[i + half_d] = x1 * c + x0 * s;
}

kernel void swiglu_silu_mul_f32(
    device const float* gate        [[buffer(0)]],
    device const float* up          [[buffer(1)]],
    device float* out_y             [[buffer(2)]],
    constant uint& n                [[buffer(3)]],
    uint i                          [[thread_position_in_grid]]
) {
    if (i < n) {
        float g = gate[i];
        out_y[i] = (g / (1.0f + exp(-g))) * up[i];
    }
}

kernel void add_inplace_f32(
    device float* a                 [[buffer(0)]],
    device const float* b           [[buffer(1)]],
    constant uint& n                [[buffer(2)]],
    uint i                          [[thread_position_in_grid]]
) {
    if (i < n) a[i] += b[i];
}

kernel void gqa_attention_kv_f32(
    device const float* q           [[buffer(0)]],
    device const float* k_cache     [[buffer(1)]],
    device const float* v_cache     [[buffer(2)]],
    device float* out_y             [[buffer(3)]],
    constant uint& num_heads        [[buffer(4)]],
    constant uint& num_kv_heads     [[buffer(5)]],
    constant uint& head_dim         [[buffer(6)]],
    constant uint& seq_len          [[buffer(7)]],
    constant float& scale           [[buffer(8)]],
    uint h                          [[threadgroup_position_in_grid]],
    uint d                          [[thread_index_in_threadgroup]]
) {
    if (h >= num_heads || d >= head_dim) return;
    uint kv_group = max(1u, num_heads / max(1u, num_kv_heads));
    uint kv_h = h / kv_group;
    uint kv_dim = num_kv_heads * head_dim;
    device const float* qh = q + (size_t)h * head_dim;

    float max_s = -INFINITY;
    for (uint p = 0u; p < seq_len; ++p) {
        device const float* kh = k_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
        float dot = 0.0f;
        for (uint i = 0u; i < head_dim; ++i) dot = fma(qh[i], kh[i], dot);
        max_s = max(max_s, dot * scale);
    }

    float denom = 0.0f;
    float acc = 0.0f;
    for (uint p = 0u; p < seq_len; ++p) {
        device const float* kh = k_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
        device const float* vh = v_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
        float dot = 0.0f;
        for (uint i = 0u; i < head_dim; ++i) dot = fma(qh[i], kh[i], dot);
        float w = exp(dot * scale - max_s);
        denom += w;
        acc = fma(w, vh[d], acc);
    }
    out_y[(size_t)h * head_dim + d] = denom > 0.0f ? acc / denom : 0.0f;
}
