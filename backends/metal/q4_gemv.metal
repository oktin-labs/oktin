#include <metal_stdlib>
using namespace metal;

// Oktin Apple Silicon Metal Q4_G64 GEMV & RMSNorm kernels (unified-memory ready).
// Consumes Oktin's in-memory Q4Matrix buffer layout (packed nibbles + f32 per-group scales, G=64).
// NOTE: q4_g64_gemv MUST be dispatched with threadgroup width == 32 (one Apple SIMD group).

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
