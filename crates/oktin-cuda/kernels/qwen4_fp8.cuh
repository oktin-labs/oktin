// Block E4M3 projections for Qwen4. Include inside qwen4_runtime.cu's
// anonymous namespace after B is defined; include <cuda_fp8.h> at file scope.
//
// The caller owns all buffers. Weight bytes use [rows, inner] row-major;
// weight scales use [rows/128, inner/128]. Activations use [n, inner] and
// their scales use [n, inner/128]. All scales are FP32, not UE8M0.
namespace qwen4_fp8 {
constexpr int block = 128;

__device__ __forceinline__ float maximum(float x) {
    for (int d = 16; d; d >>= 1)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}

// One CTA owns an entire 128 x 128 weight block. A second pass writes the
// compact row-major matrix, allowing every later token batch to reuse it.
__global__ void pack_weight(const B *__restrict__ weight, uint8_t *__restrict__ packed,
                            float *__restrict__ scales, int inner) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __shared__ float partial[4], factor;
    const int tid = threadIdx.x, row0 = blockIdx.x * block, col0 = blockIdx.y * block;
    float peak = 0.f;
    for (int i = tid; i < block * block; i += block) {
        const size_t index = size_t(row0 + i / block) * inner + col0 + i % block;
        peak = fmaxf(peak, fabsf(__bfloat162float(weight[index])));
    }
    peak = maximum(peak);
    if (!(tid & 31)) partial[tid / 32] = peak;
    __syncthreads();
    if (!tid) {
        peak = fmaxf(fmaxf(partial[0], partial[1]), fmaxf(partial[2], partial[3]));
        float scale = __fdiv_rn(fmaxf(peak, 1.e-4f), 448.f);
        scales[blockIdx.x * (inner / block) + blockIdx.y] = scale;
        factor = __fdiv_rn(1.f, scale);
    }
    __syncthreads();
    for (int i = tid; i < block * block; i += block) {
        const size_t index = size_t(row0 + i / block) * inner + col0 + i % block;
        packed[index] = __nv_cvt_float_to_fp8(__bfloat162float(weight[index]) * factor,
                                               __NV_SATFINITE, __NV_E4M3);
    }
#endif
}

// Quantize one 128-wide activation group per CTA. Its BF16 input and two
// independently rounded divisions match the checked-in gated FP8 packer.
__global__ void pack_input(const B *__restrict__ x, uint8_t *__restrict__ packed,
                           float *__restrict__ scales, int inner) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __shared__ float partial[4], factor;
    const int tid = threadIdx.x;
    const size_t index = size_t(blockIdx.x) * inner + blockIdx.y * block + tid;
    const float value = __bfloat162float(x[index]);
    float peak = maximum(fabsf(value));
    if (!(tid & 31)) partial[tid / 32] = peak;
    __syncthreads();
    if (!tid) {
        peak = fmaxf(fmaxf(partial[0], partial[1]), fmaxf(partial[2], partial[3]));
        float scale = __fdiv_rn(fmaxf(peak, 1.e-10f), 448.f);
        scales[blockIdx.x * (inner / block) + blockIdx.y] = scale;
        factor = __fdiv_rn(1.f, scale);
    }
    __syncthreads();
    packed[index] = __nv_cvt_float_to_fp8(value * factor, __NV_SATFINITE, __NV_E4M3);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void mma(float4 &c, unsigned a0, unsigned a1, unsigned a2,
                                    unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// A warp multiplies 16 output channels by eight tokens. In the short case,
// four warps split consecutive K groups and reduce their FP32 partials at the end;
// larger batches instead assign four independent output tiles to each CTA.
template <bool Short>
__global__ void project(const uint8_t *__restrict__ x, const float *__restrict__ xs,
                        const uint8_t *__restrict__ w, const float *__restrict__ ws,
                        B *__restrict__ out, int tokens, int rows, int inner) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int warps = 4;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int group = lane / 4, col = lane % 4;
    const int tile = Short ? blockIdx.x : blockIdx.x * warps + warp;
    const int row = tile * 16 + group;
    const int first = Short ? 0 : blockIdx.y * 8;
    const int token = first + group < tokens ? first + group : first;
    const int t0 = first + 2 * col, t1 = t0 + 1;
    const int groups = inner / block;
    float4 total = {};
    const int span = Short ? (groups + warps - 1) / warps : groups;
    const int begin = Short ? warp * span : 0;
    for (int g = begin; g < min(groups, begin + span); ++g) {
        float4 dot = {};
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            // Both operands use the same K permutation across lanes. Each
            // aligned uint4 supplies two m16n8k32 tensor-core operations.
            const int k = g * block + part * 64 + col * 16;
            const uint4 a = *reinterpret_cast<const uint4 *>(w + size_t(row) * inner + k);
            const uint4 b = *reinterpret_cast<const uint4 *>(w + size_t(row + 8) * inner + k);
            const uint4 v = *reinterpret_cast<const uint4 *>(x + size_t(token) * inner + k);
            mma(dot, a.x, b.x, a.y, b.y, v.x, v.y);
            mma(dot, a.z, b.z, a.w, b.w, v.z, v.w);
        }
        const float weight_scale = ws[(row / block) * groups + g];
        const float s0 = t0 < tokens ? (Short ? 1.f : weight_scale) * xs[t0 * groups + g] : 0.f;
        const float s1 = t1 < tokens ? (Short ? 1.f : weight_scale) * xs[t1 * groups + g] : 0.f;
        if constexpr (Short) {
            total.x = fmaf(dot.x * s0, weight_scale, total.x);
            total.y = fmaf(dot.y * s1, weight_scale, total.y);
            total.z = fmaf(dot.z * s0, weight_scale, total.z);
            total.w = fmaf(dot.w * s1, weight_scale, total.w);
            continue;
        }
        total.x = fmaf(dot.x, s0, total.x);
        total.y = fmaf(dot.y, s1, total.y);
        total.z = fmaf(dot.z, s0, total.z);
        total.w = fmaf(dot.w, s1, total.w);
    }
    if constexpr (Short) {
        __shared__ float4 partial[warps][32];
        partial[warp][lane] = total;
        __syncthreads();
        if (warp != 0) return;
#pragma unroll
        for (int i = 1; i < warps; ++i) {
            const float4 v = partial[i][lane];
            total.x += v.x; total.y += v.y;
            total.z += v.z; total.w += v.w;
        }
    }
    if (t0 < tokens) {
        out[size_t(t0) * rows + row] = __float2bfloat16_rn(total.x);
        out[size_t(t0) * rows + row + 8] = __float2bfloat16_rn(total.z);
    }
    if (t1 < tokens) {
        out[size_t(t1) * rows + row] = __float2bfloat16_rn(total.y);
        out[size_t(t1) * rows + row + 8] = __float2bfloat16_rn(total.w);
    }
#endif
}
// A warp reuses each E4M3 load across four 8-token tiles and two
// 16-channel tiles. Keep the 128-K FP32 rescale and MMA permutation.
__global__ void panel(const uint8_t *__restrict__ x, const float *__restrict__ xs,
                      const uint8_t *__restrict__ w, const float *__restrict__ ws,
                      B *__restrict__ out, int tokens, int rows, int inner) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int lane = threadIdx.x, group = lane / 4, col = lane % 4;
    const int row = blockIdx.x * 64 + (threadIdx.y & 1) * 32 + group;
    const int first = blockIdx.y * 64 + (threadIdx.y / 2) * 32;
    const int groups = inner / block;
    float4 total[2][4] = {};
    for (int g = 0; g < groups; ++g) {
        float4 dot[2][4] = {};
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int k = g * block + part * 64 + col * 16;
            uint4 v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                v[j] = *reinterpret_cast<const uint4 *>(x + (first + j * 8 + group) * inner + k);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint8_t *base = w + (row + i * 16) * inner + k;
                const uint4 a = *reinterpret_cast<const uint4 *>(base);
                const uint4 b = *reinterpret_cast<const uint4 *>(base + 8 * inner);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma(dot[i][j], a.x, b.x, a.y, b.y, v[j].x, v[j].y);
                    mma(dot[i][j], a.z, b.z, a.w, b.w, v[j].z, v[j].w);
                }
            }
        }
        const float sw = ws[(row / block) * groups + g];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int t = first + j * 8 + 2 * col;
            float s0 = sw * xs[t * groups + g], s1 = sw * xs[(t + 1) * groups + g];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float4 &d = dot[i][j], &a = total[i][j];
                a.x = fmaf(d.x, s0, a.x);
                a.y = fmaf(d.y, s1, a.y);
                a.z = fmaf(d.z, s0, a.z);
                a.w = fmaf(d.w, s1, a.w);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            B *dst = out + (first + j * 8 + 2 * col) * rows + row + i * 16;
            auto v = total[i][j];
            dst[0] = __float2bfloat16_rn(v.x);
            dst[rows] = __float2bfloat16_rn(v.y);
            dst[8] = __float2bfloat16_rn(v.z);
            dst[rows + 8] = __float2bfloat16_rn(v.w);
        }
    }
#endif
}
} // namespace qwen4_fp8

// Pack once on the same CUDA device on which the result will be used.
// Buffers must not alias, weights and packed must be 16-byte aligned, and
// scales must be 4-byte aligned. No allocations or stream synchronization.
int oq_fp8_pack(const B *weight, uint8_t *packed, float *scales,
                int rows, int inner, cudaStream_t stream) {
    if (!weight || !packed || !scales || rows < 128 || inner < 128 ||
        rows % 128 || inner % 128 || rows > 32768 || inner > 32768 ||
        ((uintptr_t(weight) | uintptr_t(packed)) & 15) || (uintptr_t(scales) & 3))
        return int(cudaErrorInvalidValue);
    int device, major, minor;
    cudaError_t rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return int(rc);
    if ((rc = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device)) != cudaSuccess ||
        (rc = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device)) != cudaSuccess)
        return int(rc);
    if (major * 10 + minor < 89) return int(cudaErrorNotSupported);
    const dim3 grid(rows / qwen4_fp8::block, inner / qwen4_fp8::block);
    qwen4_fp8::pack_weight<<<grid, qwen4_fp8::block, 0, stream>>>(weight, packed, scales, inner);
    return int(cudaGetLastError());
}

// xq requires n*inner bytes and xs requires n*(inner/128) FP32 elements.
// Pack the weights first on this device. These launches are capture-safe.
int oq_fp8_project(const B *x, const uint8_t *weight, const float *weight_scales,
                   uint8_t *xq, float *xs, B *out, int n, int rows, int inner,
                   cudaStream_t stream) {
    if (!x || !weight || !weight_scales || !xq || !xs || !out ||
        n < 1 || n > 4096 || rows < 128 || inner < 128 || rows > 32768 || inner > 32768 ||
        rows % 128 || inner % 128 ||
        ((uintptr_t(x) | uintptr_t(weight) | uintptr_t(xq)) & 15) ||
        ((uintptr_t(weight_scales) | uintptr_t(xs)) & 3) || (uintptr_t(out) & 1))
        return int(cudaErrorInvalidValue);
    const dim3 pack_grid(n, inner / qwen4_fp8::block);
    qwen4_fp8::pack_input<<<pack_grid, qwen4_fp8::block, 0, stream>>>(x, xq, xs, inner);
    cudaError_t rc = cudaGetLastError();
    if (rc != cudaSuccess) return int(rc);
    if (n <= 8 && inner == 8192) {
        qwen4_fp8::project<true><<<rows / 16, dim3(32, 4), 0, stream>>>(
            xq, xs, weight, weight_scales, out, n, rows, inner);
    } else if (n % 64 == 0) {
        qwen4_fp8::panel<<<dim3(rows / 64, n / 64), dim3(32, 4), 0, stream>>>(
            xq, xs, weight, weight_scales, out, n, rows, inner);
    } else {
        const dim3 grid(rows / 64, (n + 7) / 8);
        qwen4_fp8::project<false><<<grid, dim3(32, 4), 0, stream>>>(
            xq, xs, weight, weight_scales, out, n, rows, inner);
    }
    return int(cudaGetLastError());
}

// Up projection uses one shared exponent per 32 consecutive values.
// Keep rounded operands as BF16 so cuBLAS can consume both HC ranks.
__global__ void mx_round(B *data, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float value = __bfloat162float(data[i]);
    float peak = qwen4_fp8::maximum(fabsf(value));
    float scale = exp2f(ceilf(log2f(fmaxf(peak, 1.e-30f) / 448.f)));
    auto code = __nv_cvt_float_to_fp8(value / scale, __NV_SATFINITE, __NV_E4M3);
    float rounded = __half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3)));
    data[i] = __float2bfloat16_rn(rounded * scale);
}
