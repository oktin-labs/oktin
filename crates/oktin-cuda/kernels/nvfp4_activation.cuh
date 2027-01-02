// ModelOpt activation quantization. Store twice each E2M1 value in a signed
// byte for DP4A. The dense MMA path represents the same scaled codes in BF16.
__device__ __forceinline__ int twice_fp4(float x) {
    float a = fabsf(x);
    int v = a <= 2.f   ? __float2int_rn(a * 2.f)
            : a < 3.5f ? (a <= 2.5f ? 4 : 6)
                       : (a <= 5.f ? 8 : 12);
    return x < 0.f ? -v : v;
}
__device__ __forceinline__ unsigned unpack4(unsigned w) {
    unsigned sel = w & 0x7777;
    unsigned plus = __byte_perm(0x03020100u, 0x0c080604u, sel);
    unsigned minus = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
    unsigned sign;
    asm("prmt.b32 %0,%1,%1,%2;" : "=r"(sign) : "r"(0x80808080u), "r"(w));
    sign = (sign & 0x01010101u) * 255;
    return (plus & ~sign) | (minus & sign);
}
struct Activation {
    int4 *data;
    float *scales;
};
template <bool Down, bool Dense>
__global__ void quantize_activation(const Expert *experts, const void *input, Activation q,
                                    void *dense, int groups) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups)
        return;
    float global = Down ? experts[0].down.input_scale : experts[0].gate.input_scale;
    float v[16], peak = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j] = Down ? static_cast<const float *>(input)[i * 16 + j]
                    : __uint_as_float(unsigned(static_cast<const uint16_t *>(input)[i * 16 + j])
                                      << 16);
        peak = fmaxf(peak, fabsf(v[j]));
    }
    float scale = e4m3(__nv_cvt_float_to_fp8(peak / (6.f * global), __NV_SATFINITE, __NV_E4M3));
    float inv = scale > 0.f ? 1.f / (global * scale) : 0.f;
    int packed[4] = {};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        int value = twice_fp4(v[j] * inv);
        if constexpr (Dense) {
            float y = value * (0.5f * scale);
            static_cast<uint16_t *>(dense)[i * 16 + j] = __float_as_uint(y) >> 16;
        } else {
            packed[j / 4] |= unsigned(value & 255) << ((j % 4) * 8);
        }
    }
    if constexpr (!Dense) {
        q.data[i] = make_int4(packed[0], packed[1], packed[2], packed[3]);
        q.scales[i] = scale * 0.25f;
    }
}

#include "nvfp4_prefill.cuh"
__device__ __forceinline__ float dot16(const Matrix &m, int group, int4 x, float scale) {
    uint2 w = reinterpret_cast<const uint2 *>(m.weight)[group];
    int dot = __dp4a(int(unpack4(w.x)), x.x, 0);
    dot = __dp4a(int(unpack4(w.x >> 16)), x.y, dot);
    dot = __dp4a(int(unpack4(w.y)), x.z, dot);
    dot = __dp4a(int(unpack4(w.y >> 16)), x.w, dot);
    return float(dot) * (e4m3(m.scales[group]) * scale);
}
__global__ void gate4(Batch p, Activation x) {
    int row = blockIdx.x * 8 + threadIdx.y, route = blockIdx.y;
    const Expert &e = p.experts[p.ids[route]];
    float g = 0.f, u = 0.f;
#pragma unroll
    for (int i = threadIdx.x; i < 128; i += 32) {
        int idx = route / 8 * 128 + i;
        int4 v = x.data[idx];
        float s = x.scales[idx];
        g += dot16(e.gate, row * 128 + i, v, s);
        u += dot16(e.up, row * 128 + i, v, s);
    }
    g = warp_sum(g) * (e.gate.scale2 * e.gate.input_scale);
    u = warp_sum(u) * (e.up.scale2 * e.up.input_scale);
    if (!threadIdx.x)
        p.scratch[route * 512 + row] = (g / (1.f + expf(-g))) * u;
}
__global__ void down4(Batch p, Activation x) {
    int row = blockIdx.x * 8 + threadIdx.y, token = blockIdx.y;
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int route = token * 8 + i, idx = route * 32 + threadIdx.x;
        const Matrix &m = p.experts[p.ids[route]].down;
        float partial = dot16(m, row * 32 + threadIdx.x, x.data[idx], x.scales[idx]);
        float y = warp_sum(partial) * (m.scale2 * m.input_scale);
        sum = fmaf(y, p.weights[route], sum);
    }
    if (!threadIdx.x)
        p.out[token * 2048 + row] = sum;
}

// Internal ABI: Qwen4's fixed 256 experts, eight valid routes per row.
// The caller supplies 2048 floats of temporary storage per token.
extern "C" int oq_experts(const void *table, const void *input, const int *ids,
                          const float *weights, float *tmp, float *scratch, float *out, int n,
                          cudaStream_t s) {
    Batch p{
        static_cast<const Expert *>(table), nullptr, ids, weights, scratch, out, 256, 8, 2048, 512};
    Activation q{reinterpret_cast<int4 *>(tmp), tmp + 1024 * n};
    if (n >= 128) {
        quantize_activation<false, true><<<n, 128, 0, s>>>(p.experts, input, q, tmp, n * 128);
        const auto *x = reinterpret_cast<const uint4 *>(tmp);
        if (n >= 3072) return mma_prefill<64, true>(p, n, s, x);
        if (n >= 1024)
            return mma_prefill<32, true>(p, n, s, x);
        return mma_prefill<16, true>(p, n, s, x);
    }
    quantize_activation<false, false><<<n, 128, 0, s>>>(p.experts, input, q, nullptr, n * 128);
    gate4<<<dim3(64, n * 8), dim3(32, 8), 0, s>>>(p, q);
    quantize_activation<true, false><<<n * 2, 128, 0, s>>>(p.experts, scratch, q, nullptr, n * 256);
    down4<<<dim3(256, n), dim3(32, 8), 0, s>>>(p, q);
    return int(cudaGetLastError());
}
