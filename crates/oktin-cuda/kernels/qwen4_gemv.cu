// BF16 projections for single-token decode and short speculative blocks.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace {
constexpr int threads = 128;

// Each lane reads 16 BF16 elements. Keep the same reduction order on older GPUs.
__device__ __forceinline__ void load16(const uint32_t *p, uint32_t (&v)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
    asm("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
          "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]) : "l"(p));
#else
#pragma unroll
    for (int j = 0; j < 8; j += 4)
        asm("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v[j]), "=r"(v[j+1]), "=r"(v[j+2]), "=r"(v[j+3]) : "l"(p + j));
#endif
}

template <int H>
__global__ void gemv(const uint32_t *__restrict__ x, const uint32_t *__restrict__ w,
                     __nv_bfloat16 *out) {
    constexpr int stride = H / 2;  // Two BF16 elements per word.
    const int tid = threadIdx.x;
    const uint32_t *row = w + size_t(blockIdx.x) * stride;
    float acc[4] = {};
#pragma unroll
    for (int base = 0; base < stride; base += threads * 8) {
        const int col = base + tid * 8;
        uint32_t a[8], b[8];
        load16(x + col, a);
        load16(row + col, b);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // Moving BF16 bits into the high halfword gives the exact FP32 value.
            float *s = &acc[2 * (i & 1)];
            s[0] = fmaf(__uint_as_float(b[i] << 16), __uint_as_float(a[i] << 16), s[0]);
            s[1] = fmaf(__uint_as_float(b[i] & 0xffff0000u), __uint_as_float(a[i] & 0xffff0000u), s[1]);
        }
    }
    float sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
#pragma unroll
    for (int d = 16; d; d >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    __shared__ float part[4];
    if (!(tid & 31)) part[tid / 32] = sum;
    __syncthreads();
    if (!tid) out[blockIdx.x] = __float2bfloat16_rn((part[0] + part[1]) + (part[2] + part[3]));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma(float4 &sum, uint32_t a, uint32_t b, uint32_t c,
                                    uint32_t d, uint32_t x, uint32_t y) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(sum.x), "+f"(sum.y), "+f"(sum.z), "+f"(sum.w)
                 : "r"(a), "r"(b), "r"(c), "r"(d), "r"(x), "r"(y));
}
#endif

// Eight token rows share K tiles. Keep the same reduction order even for
// a single token, including the final four injection coefficients.
constexpr int hc_warps = 8;
__global__ void hc_down(const uint32_t *__restrict__ x, const uint32_t *__restrict__ w,
                     __nv_bfloat16 *__restrict__ out, int n, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int stride = 8192 / 2;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int group = lane / 4, pair = lane % 4;
    const int base = blockIdx.x * 8;
    // Inactive tokens and the last half tile still participate in every MMA.
    x += (group < n ? group : 0) * stride;
    w += (base + group < rows ? base + group : base) * stride;
    float4 sum = {};
#pragma unroll 4
    for (int k = 0; k < stride; k += hc_warps * 32) {
        const int col = k + warp * 32 + pair * 8;
        uint32_t a[8], b[8];
        load16(x + col, a);
        load16(w + col, b);
#pragma unroll
        for (int j = 0; j < 8; j += 2)
            mma(sum, a[j], a[j], a[j+1], a[j+1], b[j], b[j+1]);
    }

    __shared__ float2 partial[hc_warps][32];
    partial[warp][lane] = make_float2(sum.x, sum.y);
    __syncthreads();
    const int row = base + 2 * pair;
    if (warp != 0 || group >= n || row >= rows) return;
    // The same fixed reduction tree is used at every batch size.
    float2 odd = partial[1][lane];
#pragma unroll
    for (int i = 2; i < hc_warps; i += 2) {
        float2 even_i = partial[i][lane], odd_i = partial[i+1][lane];
        sum.x += even_i.x;
        sum.y += even_i.y;
        odd.x += odd_i.x;
        odd.y += odd_i.y;
    }
    out[group * rows + row] = __float2bfloat16_rn(sum.x + odd.x);
    out[group * rows + row + 1] = __float2bfloat16_rn(sum.y + odd.y);
#endif
}

// Compute W @ X.T in tiles of 16 rows and up to 8 tokens. Warps split K.
// Unused MMA columns read token zero and are discarded at the store.
template <int Warps, bool Packed = false, typename Output = __nv_bfloat16, bool Screened = false>
__global__ void gemm(const uint4 *__restrict__ x, const uint4 *__restrict__ w,
                     Output *__restrict__ out, int tokens, int rows, int hidden,
                     const uint8_t *__restrict__ active) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x, warp = threadIdx.y;
    if constexpr (Screened) {
        // Uniform decision before any vocabulary weights are read. A retained
        // tile uses the very same MMA layout and reduction order as the full head.
        if (!active[blockIdx.x]) {
            if (warp < tokens && lane < 16)
                out[size_t(warp) * rows + blockIdx.x * 16 + lane] = Output(sizeof(Output) == 4 ? -3.402823466e38f : -CUDART_INF_F);
            return;
        }
    }
    const int group = lane / 4, row = blockIdx.x * 16 + group;
    const int stride = hidden / 8;  // uint4 units
    const uint4 *weights = w + size_t(row) * stride;
    const uint4 *input = x + (group < tokens ? group : 0) * stride;
    float4 sum = {};
#pragma unroll 4
    for (int i = warp * 4 + lane % 4; i < stride; i += Warps * 4) {
        const uint4 v = input[i];
        uint4 a, b;
        if constexpr (Packed) {
            // [rows/16, K/32, 16, 32] makes both half tiles contiguous
            // across a warp. Each lane still visits exactly the same K values.
            const uint4 *tile = w + size_t(blockIdx.x) * 16 * stride + (i / 4) * 64;
            a = tile[lane];
            b = tile[lane + 32];
        } else {
            a = weights[i];
            b = weights[8 * stride + i];
        }
        // Both operands use the same permutation of 32 consecutive K elements.
        mma(sum, a.x, b.x, a.y, b.y, v.x, v.y);
        mma(sum, a.z, b.z, a.w, b.w, v.z, v.w);
    }
    __shared__ float4 tile[Warps][32];
    tile[warp][lane] = sum;
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int i = 1; i < Warps; ++i) {
        const float4 v = tile[i][lane];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }

    const int token = 2 * (lane % 4);
    if (token >= tokens) return;
    out += size_t(token) * rows + row;
    out[0] = Output(sum.x);
    out[8] = Output(sum.z);
    if (token + 1 < tokens) {
        out[rows] = Output(sum.y);
        out[size_t(rows) + 8] = Output(sum.w);
    }
#endif
}

// Screen the full vocabulary for DFlash2 and the optional target argmax.
// Each 16-byte load supplies
// two m16n8k32 tiles. INT32 is exact for 2048 signed INT8 products. The
// shortlist is rescored with the original BF16 head before selection.
constexpr int draft_warps = 8;
__global__ void draft_scores(const uint4 *__restrict__ x, const float *__restrict__ sx,
                             const uint4 *__restrict__ w, const float *__restrict__ sw,
                             __nv_bfloat16 *__restrict__ out, int tokens, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int stride = 2048 / 16;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int row = blockIdx.x * 16 + lane / 4;
    const int token = lane / 4 < tokens ? lane / 4 : 0;
    int4 sum = {};
#pragma unroll
    for (int col = warp * 4 + lane % 4; col < stride; col += 4 * draft_warps) {
        const uint4 a = w[size_t(row) * stride + col], b = w[size_t(row + 8) * stride + col];
        const uint4 v = x[token * stride + col];
        auto dot = [&](unsigned a0, unsigned b0, unsigned a1, unsigned b1, unsigned x0, unsigned x1) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+r"(sum.x), "+r"(sum.y), "+r"(sum.z), "+r"(sum.w)
                         : "r"(a0), "r"(b0), "r"(a1), "r"(b1), "r"(x0), "r"(x1));
        };
        dot(a.x, b.x, a.y, b.y, v.x, v.y);
        dot(a.z, b.z, a.w, b.w, v.z, v.w);
    }
    __shared__ int4 partial[draft_warps][32];
    partial[warp][lane] = sum;
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int i = 1; i < draft_warps; ++i) {
        const int4 v = partial[i][lane];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }

    const int t = 2 * (lane % 4);
    if (t >= tokens) return;
    const float s = sw[row], h = sw[row + 8];
    out += size_t(t) * rows + row;
    out[0] = __float2bfloat16_rn(float(sum.x) * (s * sx[t]));
    out[8] = __float2bfloat16_rn(float(sum.z) * (h * sx[t]));
    if (t + 1 < tokens) {
        out[rows] = __float2bfloat16_rn(float(sum.y) * (s * sx[t+1]));
        out[rows + 8] = __float2bfloat16_rn(float(sum.w) * (h * sx[t+1]));
    }
#endif
}

template <int Warps, bool Packed = false, typename Output = __nv_bfloat16, bool Screened = false>
int launch_gemm(const void *x, const void *w, void *out, int tokens,
                int rows, int hidden, cudaStream_t stream, const uint8_t *active = nullptr) {
    // Check the compiled target too: old PTX can be JIT-compiled on a newer GPU.
    cudaFuncAttributes attr{};
    cudaError_t err = cudaFuncGetAttributes(&attr, gemm<Warps, Packed, Output, Screened>);
    if (err != cudaSuccess) return int(err);
    if (attr.binaryVersion < 80 || attr.ptxVersion < 80) return int(cudaErrorNotSupported);
    gemm<Warps, Packed, Output, Screened><<<rows / 16, dim3(32, Warps), 0, stream>>>(
        static_cast<const uint4 *>(x), static_cast<const uint4 *>(w),
        static_cast<Output *>(out), tokens, rows, hidden, active);
    return int(cudaGetLastError());
}
} // namespace

extern "C" int oktin_qwen4_gemv(const void *x, const void *w, void *out, int n, int h, void *stream) {
    if (!x || !w || !out || (uintptr_t(x) | uintptr_t(w)) % 32 || uintptr_t(out) % 2 ||
        n <= 0 || (h != 2048 && h != 4096))
        return int(cudaErrorInvalidValue);
    auto input = static_cast<const uint32_t *>(x);
    auto weights = static_cast<const uint32_t *>(w);
    auto result = static_cast<__nv_bfloat16 *>(out);
    auto s = static_cast<cudaStream_t>(stream);
    if (h == 2048)
        gemv<2048><<<n, threads, 0, s>>>(input, weights, result);
    else
        gemv<4096><<<n, threads, 0, s>>>(input, weights, result);
    return int(cudaGetLastError());
}

extern "C" int oktin_qwen4_gemm(const void *x, const void *w, void *out, int tokens,
                                int rows, int hidden, void *stream) {
    if (hidden == 8192) {
        if (!x || !w || !out || (uintptr_t(x) | uintptr_t(w)) % 32 || uintptr_t(out) % 2 ||
            tokens < 1 || tokens > 8 || (rows != 256 && rows != 260))
            return int(cudaErrorInvalidValue);
        cudaFuncAttributes attr{};
        cudaError_t err = cudaFuncGetAttributes(&attr, hc_down);
        if (err != cudaSuccess) return int(err);
        if (attr.binaryVersion < 80 || attr.ptxVersion < 80) return int(cudaErrorNotSupported);
        hc_down<<<(rows + 7) / 8, dim3(32, hc_warps), 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const uint32_t *>(x), static_cast<const uint32_t *>(w),
            static_cast<__nv_bfloat16 *>(out), tokens, rows);
        return int(cudaGetLastError());
    }
    if (!x || !w || !out || (uintptr_t(x) | uintptr_t(w)) % alignof(uint4) || uintptr_t(out) % 2 ||
        tokens < 1 || tokens > 8 || rows <= 0 || rows % 16 || (hidden != 2048 && hidden != 4096))
        return int(cudaErrorInvalidValue);
    auto s = static_cast<cudaStream_t>(stream);
    if (rows >= 65536) return launch_gemm<16>(x, w, out, tokens, rows, hidden, s);
    return launch_gemm<4>(x, w, out, tokens, rows, hidden, s);
}

// Keep the target vocabulary scores in FP32 through argmax. Use the same
// 16-warp reduction for a single anchor and for a complete verify block.
extern "C" int oktin_qwen4_logits(const void *x, const void *w, float *out, int tokens,
                                  int rows, int hidden, void *stream) {
    if (!x || !w || !out || (uintptr_t(x) | uintptr_t(w)) % alignof(uint4) ||
        uintptr_t(out) % alignof(float) || tokens < 1 || tokens > 8 ||
        rows < 65536 || rows % 16 || (hidden != 2048 && hidden != 2560 && hidden != 4096))
        return int(cudaErrorInvalidValue);
    return launch_gemm<16, false, float>(x, w, out, tokens, rows, hidden,
                                        static_cast<cudaStream_t>(stream));
}

extern "C" int oktin_qwen4_screened(const void *x, const void *w, const uint8_t *active,
                                    void *out, int tokens, int rows, int fp32, void *stream) {
    if (!x || !w || !active || !out || (uintptr_t(x) | uintptr_t(w)) % alignof(uint4) ||
        (fp32 != 0 && fp32 != 1) || uintptr_t(out) % (fp32 ? alignof(float) : 2) ||
        tokens < 1 || tokens > 8 || rows < 65536 || rows % 16)
        return int(cudaErrorInvalidValue);
    auto s = static_cast<cudaStream_t>(stream);
    if (fp32) return launch_gemm<16, false, float, true>(x, w, out, tokens, rows, 2048, s, active);
    return launch_gemm<16, false, __nv_bfloat16, true>(x, w, out, tokens, rows, 2048, s, active);
}

extern "C" int oktin_qwen4_gemm_packed(const void *x, const void *w, void *out, int tokens,
                                       int rows, int hidden, void *stream) {
    if (!x || !w || !out || (uintptr_t(x) | uintptr_t(w)) % alignof(uint4) || uintptr_t(out) % 2 ||
        tokens < 1 || tokens > 8 || rows < 16 || rows >= 65536 || rows % 16 || hidden != 2048)
        return int(cudaErrorInvalidValue);
    return launch_gemm<4, true>(x, w, out, tokens, rows, hidden, static_cast<cudaStream_t>(stream));
}

extern "C" int oktin_qwen4_draft_scores(const void *x, const float *sx, const void *w,
                                        const float *sw, void *out, int tokens, int rows,
                                        void *stream) {
    if (!x || !w || !sx || !sw || !out || (uintptr_t(x) | uintptr_t(w)) % alignof(uint4) ||
        (uintptr_t(sx) | uintptr_t(sw)) % alignof(float) || uintptr_t(out) % 2 ||
        tokens < 1 || tokens > 8 || rows < 16 || rows % 16)
        return int(cudaErrorInvalidValue);
    cudaFuncAttributes attr{};
    cudaError_t err = cudaFuncGetAttributes(&attr, draft_scores);
    if (err != cudaSuccess) return int(err);
    if (attr.binaryVersion < 80 || attr.ptxVersion < 80) return int(cudaErrorNotSupported);
    draft_scores<<<rows / 16, dim3(32, draft_warps), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint4 *>(x), sx, static_cast<const uint4 *>(w), sw,
        static_cast<__nv_bfloat16 *>(out), tokens, rows);
    return int(cudaGetLastError());
}
