// Qwen4 indexed prefill on Thor, BF16, 16 Q heads / 2 KV heads, D = 256.
// Retain the selected row order and keep scores in FP32 through softmax. Both
// products gather only the 16 rows being multiplied, directly into shared
// memory. No materialized [queries, KV heads, 2051, 256] tensors.
// Related design: Wallawalla47/Infernix, src/ops/qsa/qsa_prompt_column8.cu
// and Neroued/ninfer, src/ops/shared/sm12x/attention/qsa/sparse_gqa.cu.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace oktin_qsa {
constexpr int width = 2051;
constexpr int chunks = 256 / 8;  // 128-bit transactions per row
constexpr int heads = 8;        // query heads sharing a KV head

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void stage(uint4 *dst, const uint4 *src, int bytes = 16) {
    const unsigned addr = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void accumulate(float4 &c, uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// Each of eight consecutive rows starts on a different group of four banks.
template <int Stride>
__device__ __forceinline__ int slot(int row, int chunk) {
    return Stride * row + (chunk ^ (row & 7));
}

__device__ __forceinline__ void key_product(const uint4 *qbuf, const uint4 *kbuf,
                                            float *scores, unsigned mask, int base, bool verify = false,
                                            float scale = 0.0625f) {
    const int lane = threadIdx.x % 32;
    // K[16,256] @ Q[8,256]^T. Eight heads fill all eight MMA columns.
    float4 c = {};
#pragma unroll
    for (int tile = 0; tile < chunks; tile += 2) {
        const int col = tile + lane / 16;
        const unsigned ka = __cvta_generic_to_shared(kbuf + slot<chunks>(lane % 16, col));
        const unsigned qa = __cvta_generic_to_shared(qbuf + slot<chunks>(lane % 8, tile + (lane / 8) % 2));
        uint4 a;
        uint2 b;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(ka) : "memory");
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b.x), "=r"(b.y) : "r"(qa) : "memory");
        accumulate(c, a, b);
    }
    // Short verification uses BF16 matmul output before FP32 scaling.
    if (verify) {
        c.x = __bfloat162float(__float2bfloat16_rn(c.x));
        c.y = __bfloat162float(__float2bfloat16_rn(c.y));
        c.z = __bfloat162float(__float2bfloat16_rn(c.z));
        c.w = __bfloat162float(__float2bfloat16_rn(c.w));
    }
    const int head = 2 * (lane % 4), index = base + lane / 4;
    scores += head * width;
    if (index < width) {
        const bool ok = mask & (1u << (lane / 4));
        scores[index] = ok ? c.x * scale : -CUDART_INF_F;
        scores[width + index] = ok ? c.y * scale : -CUDART_INF_F;
    }
    if (index + 8 < width) {
        const bool ok = mask & (1u << (lane / 4 + 8));
        scores[index + 8] = ok ? c.z * scale : -CUDART_INF_F;
        scores[width + index + 8] = ok ? c.w * scale : -CUDART_INF_F;
    }
}
#endif

constexpr int qk_warps = 4;
__global__ void qk(const uint4 *__restrict__ q, const uint4 *__restrict__ keys,
                   const int64_t *__restrict__ rows, const uint8_t *__restrict__ valid,
                   float *__restrict__ scores, int context) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 kbuf[qk_warps][16 * chunks];
    __shared__ uint4 qbuf[heads * chunks];
    const int batch = blockIdx.y, kv = batch % 2;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int base = (blockIdx.x * qk_warps + warp) * 16;
    q += batch * heads * chunks;
    rows += (batch / 2) * width;

    // Read the selected token IDs together, then stream a cache line per
    // eight lanes. Padding participates in the block rendezvous but never
    // reads outside the row table or stores outside the score tensor.
    const int offset = (batch / 2) * width + base + lane;
    const bool present = lane < 16 && base + lane < width && valid[offset];
    const uint64_t selected = present ? uint64_t(rows[base + lane]) : uint64_t(context);
    const bool active = selected < uint64_t(context);
    const unsigned mask = __ballot_sync(0xffffffff, active);
    const int row = active ? int(selected) : 0;
#pragma unroll
    for (int h = warp; h < heads; h += qk_warps)
        stage(qbuf + slot<chunks>(h, lane), q + h * chunks + lane);
    asm volatile("cp.async.commit_group;" ::: "memory");
    if (base < width) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int token = __shfl_sync(0xffffffff, row, i);
            stage(kbuf[warp] + slot<chunks>(i, lane), keys + (2 * token + kv) * chunks + lane);
        }
    }
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (base >= width) return;

    key_product(qbuf, kbuf[warp], scores + batch * heads * width, mask, base);
#endif
}

constexpr int softmax_threads = 256;
constexpr int softmax_warps = softmax_threads / 32;

template <bool Max>
__device__ __forceinline__ float reduce(float x, float *scratch) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        const float y = __shfl_xor_sync(0xffffffff, x, step);
        x = Max ? fmaxf(x, y) : x + y;
    }
    if (!lane) scratch[threadIdx.x / 32] = x;
    __syncthreads();
    x = scratch[lane % softmax_warps];
#pragma unroll
    for (int step = softmax_warps / 2; step > 0; step /= 2) {
        const float y = __shfl_xor_sync(0xffffffff, x, step);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

// One block per query head. Keep 8 scores per lane and the three possible
// tail scores in registers. Two scratch regions avoid a cross-warp race.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void normalize(const float *scores, __nv_bfloat16 *prob,
                                          float scratch[2][softmax_warps]) {
    constexpr int per_lane = (width + softmax_threads - 1) / softmax_threads;
    float x[per_lane], maximum = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        const int col = i * softmax_threads + threadIdx.x;
        x[i] = col < width ? scores[col] : -CUDART_INF_F;
        maximum = fmaxf(maximum, x[i]);
    }
    maximum = reduce<true>(maximum, scratch[0]);
    if (maximum == -CUDART_INF_F) maximum = 0.0f;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        x[i] = __expf(x[i] - maximum);
        sum += x[i];
    }
    sum = reduce<false>(sum, scratch[1]);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        const int col = i * softmax_threads + threadIdx.x;
        if (col < width) prob[col] = __float2bfloat16_rn(x[i] * inv);
    }
}
#endif

__global__ void softmax(const float *__restrict__ scores, __nv_bfloat16 *__restrict__ prob) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float scratch[2][softmax_warps];
    const int start = blockIdx.x * width;
    normalize(scores + start, prob + start, scratch);
#endif
}

constexpr int pv_cols = 128;
constexpr int pv_warps = pv_cols / 16;
constexpr int pv_stride = pv_cols / 8;
constexpr int tiles = (width + 15) / 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int Parts>
__device__ __forceinline__ void value_tile(uint4 *smem, const uint4 *values,
                                           const int64_t *rows, const uint8_t *valid,
                                           int kv, int context, int tile) {
    const int row = threadIdx.x / pv_stride, col = threadIdx.x % pv_stride;
    const int i = tile * 16 + row;
    if (tile < tiles) {
        const uint64_t index = i < width && valid[i] ? uint64_t(rows[i]) : uint64_t(context);
        const bool ok = index < uint64_t(context);
        const int token = ok ? int(index) : 0;
#pragma unroll
        for (int part = 0; part < Parts; ++part) {
            const int c = part * pv_stride + col;
            stage(smem + slot<Parts * pv_stride>(row, c), values + (2 * token + kv) * chunks + c,
                  ok ? 16 : 0);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// The odd probability stride prevents a naturally aligned 32-bit load.
__device__ __forceinline__ unsigned pair(const uint16_t *p, int i) {
    const unsigned lo = i < width ? p[i] : 0;
    const unsigned hi = i + 1 < width ? p[i + 1] : 0;
    return lo | (hi << 16);
}

template <int Parts>
__device__ __forceinline__ void value_product(
        const uint16_t *prob, const uint4 *values, const int64_t *rows,
        const uint8_t *valid, __nv_bfloat16 *output, int kv, int context,
        uint4 vbuf[4][16 * pv_stride * Parts], int prefix = tiles - 1, int live = heads) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, p = lane % 4;
    const int row = (lane / 16) * 8 + lane % 8, col = 2 * warp + (lane / 8) % 2;
    prob += group * width;
    value_tile<Parts>(vbuf[0], values, rows, valid, kv, context, prefix ? 0 : tiles - 1);
    value_tile<Parts>(vbuf[1], values, rows, valid, kv, context, prefix == 1 ? tiles - 1 : 1);

    // V^T[128*Parts,16] @ P^T[16,8]. Eight warps cover disjoint dimensions.
    // The fourth slot keeps a tile live until every warp has passed the
    // *next* rendezvous, avoiding a second barrier after each ldmatrix.
    float4 c[Parts] = {};
#pragma unroll 4
    for (int t = 0; t <= prefix; ++t) {
        value_tile<Parts>(vbuf[(t + 2) % 4], values, rows, valid, kv, context, t + 2 == prefix ? tiles - 1 : t + 2);
        const int i = 16 * (t == prefix ? tiles - 1 : t) + 2 * p;
        const uint2 b = make_uint2(pair(prob, i), pair(prob, i + 8));
        asm volatile("cp.async.wait_group 2;" ::: "memory");
        __syncthreads();
#pragma unroll
        for (int part = 0; part < Parts; ++part) {
            const int index = slot<Parts * pv_stride>(row, col + part * pv_stride);
            const unsigned va = __cvta_generic_to_shared(vbuf[t % 4] + index);
            uint4 a;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(va) : "memory");
            accumulate(c[part], a, b);
        }
    }
#pragma unroll
    for (int part = 0; part < Parts; ++part) {
        if (2 * p >= live) continue;
        const int dim = part * pv_cols + warp * 16 + group;
        auto *dst = output + 2 * p * 256 + dim;
        dst[0] = __float2bfloat16_rn(c[part].x);
        dst[256] = __float2bfloat16_rn(c[part].y);
        dst[8] = __float2bfloat16_rn(c[part].z);
        dst[264] = __float2bfloat16_rn(c[part].w);
    }
}
#endif

__global__ void pv(const uint16_t *__restrict__ prob, const uint4 *__restrict__ values,
                   const int64_t *__restrict__ rows, const uint8_t *__restrict__ valid,
                   __nv_bfloat16 *__restrict__ output, int context) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 vbuf[4][16 * pv_stride];
    const int batch = blockIdx.y, kv = batch % 2;
    const int offset = (batch / 2) * width;
    value_product<1>(prob + batch * heads * width, values + blockIdx.x * pv_stride,
                     rows + offset, valid + offset,
                     output + batch * heads * 256 + blockIdx.x * pv_cols, kv, context, vbuf);
#endif
}

// Tri Dao et al., FlashAttention (https://arxiv.org/abs/2205.14135).
// A full sparse row fits on Thor. As in FlashAttention, no QK or P matrix
// leaves the CTA. Using the complete row instead of online rescaling preserves
// both the reference softmax reduction tree and BF16 rounding before PV.
// Keep the fused kernel below the 99 KiB opt-in limit on SM120/121.
// The probability buffer aliases the staging area after QK completes.
constexpr int fused_warps = 3;
constexpr int k_vectors = fused_warps * 16 * chunks;
constexpr int qk_vectors = 2052;
static_assert(qk_vectors >= k_vectors + heads * chunks);
constexpr int fused_bytes = qk_vectors * sizeof(uint4) + heads * width * sizeof(float);
constexpr int compact_qk_vectors = k_vectors + heads * chunks;
constexpr int compact_bytes = compact_qk_vectors * sizeof(uint4) + heads * width * sizeof(float);
static_assert(compact_qk_vectors >= 2 * 16 * chunks);
static_assert(softmax_warps == heads && softmax_warps == pv_warps);
static_assert(qk_vectors * sizeof(uint4) >= heads * width * sizeof(__nv_bfloat16));
static_assert(heads * width * sizeof(float) >= 4 * 16 * chunks * sizeof(uint4));

__global__ void fused(const uint4 *__restrict__ q, const uint4 *__restrict__ keys,
                      const uint4 *__restrict__ values, const int64_t *__restrict__ rows,
                      const uint8_t *__restrict__ valid, __nv_bfloat16 *__restrict__ output,
                      int context, int verify, int ratio) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint4 arena[];
    __shared__ float scratch[2][softmax_warps];
    // Each CTA owns at most eight queries for a KV head. For a 12:1
    // ratio, duplicate lanes only on input and suppress their stores.
    const int groups = (ratio + heads - 1) / heads;
    const int batch = blockIdx.x / groups, kv = batch % 2;
    const int first = blockIdx.x % groups * heads;
    const int live = min(heads, ratio - first);
    const int offset = batch * ratio + first;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    rows += (batch / 2) * width;
    valid += (batch / 2) * width;
    uint4 *kbuf = arena + (warp % fused_warps) * 16 * chunks;
    uint4 *qbuf = arena + k_vectors;
    float *scores = reinterpret_cast<float *>(arena + qk_vectors);
    stage(qbuf + slot<chunks>(warp, lane), q + (offset + warp % live) * chunks + lane);
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    // Dense rows have a contiguous prefix of complete groups and a
    // separate 0..3 token tail. Keep the tail at its original softmax
    // offsets so skipping zero tiles cannot change the reduction order.
    int prefix = tiles - 1;
    if (verify < 0) {
        prefix = __syncthreads_count(threadIdx.x < tiles - 1 && valid[threadIdx.x * 16]);
        for (int i = prefix * 16 + threadIdx.x; i < (tiles - 1) * 16; i += blockDim.x) {
#pragma unroll
            for (int h = 0; h < heads; ++h) scores[h * width + i] = -CUDART_INF_F;
        }
    }
    // Each warp streams its own K tiles, sharing Q with all other warps.
    for (int tile = warp; warp < fused_warps && tile <= prefix; tile += fused_warps) {
        const int base = (tile == prefix ? tiles - 1 : tile) * 16;
        const int i = base + lane;
        const bool present = lane < 16 && i < width && valid[i];
        const uint64_t selected = present ? uint64_t(rows[i]) : uint64_t(context);
        const bool active = selected < uint64_t(context);
        const unsigned mask = __ballot_sync(0xffffffff, active);
        const int row = active ? int(selected) : 0;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int token = __shfl_sync(0xffffffff, row, r);
            stage(kbuf + slot<chunks>(r, lane), keys + (2 * token + kv) * chunks + lane);
        }
        asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        key_product(qbuf, kbuf, scores, mask, base, verify > 0);
        __syncwarp();
    }
    // Reuse the K/Q tiles for probabilities, then the score area for V.
    __syncthreads();
    auto *prob = reinterpret_cast<__nv_bfloat16 *>(arena);
#pragma unroll 1
    for (int h = 0; h < heads; ++h)
        normalize(scores + h * width, prob + h * width, scratch);
    __syncthreads();
    auto *vbuf = reinterpret_cast<uint4 (*)[16 * chunks]>(arena + qk_vectors);
    value_product<2>(reinterpret_cast<const uint16_t *>(prob), values, rows, valid,
                     output + offset * 256, kv, context, vbuf, prefix, live);
#endif
}

// Match the compact Python prefill path: process 32 selected positions per
// step, round the unnormalized weights to BF16 for PV, and rescale the FP32
// accumulator whenever the running maximum changes. The QK scores remain in
// shared memory while K/Q staging storage is reused for two V tiles.
__global__ void compact(const uint4 *__restrict__ q, const uint4 *__restrict__ keys,
                        const uint4 *__restrict__ values, const int64_t *__restrict__ rows,
                        const uint8_t *__restrict__ valid, __nv_bfloat16 *__restrict__ output,
                        int context, int ratio) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint4 arena[];
    __shared__ __nv_bfloat16 probability[heads][32];
    __shared__ float alpha[heads], inverse[heads];
    const int groups = (ratio + heads - 1) / heads;
    const int batch = blockIdx.x / groups, kv = batch % 2;
    const int first = blockIdx.x % groups * heads;
    const int live = min(heads, ratio - first);
    const int offset = batch * ratio + first;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    rows += (batch / 2) * width;
    valid += (batch / 2) * width;
    uint4 *kbuf = arena + (warp % fused_warps) * 16 * chunks;
    uint4 *qbuf = arena + k_vectors;
    float *scores = reinterpret_cast<float *>(arena + compact_qk_vectors);
    stage(qbuf + slot<chunks>(warp, lane), q + (offset + warp % live) * chunks + lane);
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    for (int tile = warp; warp < fused_warps && tile < tiles; tile += fused_warps) {
        const int base = tile * 16, i = base + lane;
        const bool present = lane < 16 && i < width && valid[i];
        const uint64_t selected = present ? uint64_t(rows[i]) : uint64_t(context);
        const bool active = selected < uint64_t(context);
        const unsigned mask = __ballot_sync(0xffffffff, active);
        if (!mask)
            continue;
        const int row = active ? int(selected) : 0;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int token = __shfl_sync(0xffffffff, row, r);
            stage(kbuf + slot<chunks>(r, lane), keys + (2 * token + kv) * chunks + lane);
        }
        asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        key_product(qbuf, kbuf, scores, mask, base, false, 1.4426950408889634f / 16.f);
        __syncwarp();
    }
    __syncthreads();

    auto *vbuf = reinterpret_cast<uint4 (*)[16 * chunks]>(arena);
    const int group = lane / 4, p = lane % 4;
    const int row = (lane / 16) * 8 + lane % 8, col = 2 * warp + (lane / 8) % 2;
    float maximum = -1.e20f, denominator = 0.f;
    float4 accum[2] = {};
    for (int tile = 0; tile < (width + 31) / 32; ++tile) {
        const int i = tile * 32 + lane;
        const bool active = i < width && valid[i] && uint64_t(rows[i]) < uint64_t(context);
        // All warps inspect the same row, so this decision is block-uniform.
        // An empty tile has zero mass and leaves the online state unchanged.
        if (!__ballot_sync(0xffffffff, active))
            continue;
        const float score = active ? scores[warp * width + i] : -1.e20f;
        float peak = score;
#pragma unroll
        for (int shift = 16; shift; shift /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, shift));
        const float next = fmaxf(maximum, peak);
        const float rescale = exp2f(maximum - next);
        const float weight = active ? exp2f(score - next) : 0.f;
        float mass = weight;
#pragma unroll
        for (int shift = 16; shift; shift /= 2)
            mass += __shfl_xor_sync(0xffffffff, mass, shift);
        maximum = next;
        denominator = fmaf(denominator, rescale, mass);
        probability[warp][lane] = __float2bfloat16_rn(weight);
        if (!lane)
            alpha[warp] = rescale;

        value_tile<2>(vbuf[0], values, rows, valid, kv, context, tile * 2);
        if (tile * 2 + 1 < tiles)
            value_tile<2>(vbuf[1], values, rows, valid, kv, context, tile * 2 + 1);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        for (int part = 0; part < 2; ++part) {
            accum[part].x *= alpha[2 * p];
            accum[part].y *= alpha[2 * p + 1];
            accum[part].z *= alpha[2 * p];
            accum[part].w *= alpha[2 * p + 1];
        }
        const auto *prob = reinterpret_cast<const uint16_t *>(probability[group]);
        for (int half = 0; half < 2 && tile * 2 + half < tiles; ++half) {
            const int i = half * 16 + 2 * p;
            const uint2 b = make_uint2(unsigned(prob[i]) | (unsigned(prob[i + 1]) << 16),
                                       unsigned(prob[i + 8]) | (unsigned(prob[i + 9]) << 16));
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int index = slot<2 * pv_stride>(row, col + part * pv_stride);
                const unsigned va = __cvta_generic_to_shared(vbuf[half] + index);
                uint4 a;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                             : "r"(va) : "memory");
                accumulate(accum[part], a, b);
            }
        }
        __syncthreads();
    }
    if (!lane)
        inverse[warp] = 1.f / fmaxf(denominator, 1.e-20f);
    __syncthreads();
    if (2 * p < live) {
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int dim = part * pv_cols + warp * 16 + group;
            auto *dst = output + offset * 256 + 2 * p * 256 + dim;
            dst[0] = __float2bfloat16_rn(accum[part].x * inverse[2 * p]);
            dst[256] = __float2bfloat16_rn(accum[part].y * inverse[2 * p + 1]);
            dst[8] = __float2bfloat16_rn(accum[part].z * inverse[2 * p]);
            dst[264] = __float2bfloat16_rn(accum[part].w * inverse[2 * p + 1]);
        }
    }
#endif
}
}  // namespace oktin_qsa

// q/out [n,16,256] BF16, K/V [context,2,256] BF16. The selected int64
// rows and byte mask share the shape [n,2051]. Scratch buffers scores
// (FP32) and prob (BF16) each contain n * 16 * 2051 elements.
extern "C" int oktin_qwen4_qsa(const void *q, const void *keys, const void *values,
                               const int64_t *rows, const uint8_t *valid,
                               void *scores, void *prob, void *out, int n, int context,
                               cudaStream_t stream) {
    if (!q || !keys || !values || !rows || !valid || !scores || !prob || !out ||
        n < 32 || n > 32767 || context < 1 || context > 1048576 ||
        ((uintptr_t(q) | uintptr_t(keys) | uintptr_t(values)) & 15) ||
        (uintptr_t(rows) & 7) || (uintptr_t(scores) & 3) || ((uintptr_t(prob) | uintptr_t(out)) & 1))
        return cudaErrorInvalidValue;

    // A newer GPU can JIT an older PTX image compiled without the BF16
    // MMA body. Let the caller take its ordinary path in that case.
    cudaFuncAttributes attr{};
    cudaError_t rc = cudaFuncGetAttributes(&attr, oktin_qsa::qk);
    if (rc != cudaSuccess) return rc;
    if (attr.ptxVersion < 80) return cudaErrorNotSupported;

    constexpr int per_cta = 16 * oktin_qsa::qk_warps;
    const dim3 qk_grid((oktin_qsa::width + per_cta - 1) / per_cta, n * 2);
    oktin_qsa::qk<<<qk_grid, 32 * oktin_qsa::qk_warps, 0, stream>>>(
        static_cast<const uint4 *>(q), static_cast<const uint4 *>(keys), rows, valid,
        static_cast<float *>(scores), context);
    if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
    oktin_qsa::softmax<<<n * 16, oktin_qsa::softmax_threads, 0, stream>>>(
        static_cast<const float *>(scores), static_cast<__nv_bfloat16 *>(prob));
    if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
    const dim3 pv_grid(256 / oktin_qsa::pv_cols, n * 2);
    oktin_qsa::pv<<<pv_grid, 32 * oktin_qsa::pv_warps, 0, stream>>>(
        static_cast<const uint16_t *>(prob), static_cast<const uint4 *>(values), rows, valid,
        static_cast<__nv_bfloat16 *>(out), context);
    return cudaGetLastError();
}

static int fused_launch(const void *q, const void *keys, const void *values,
                        const int64_t *rows, const uint8_t *valid, void *out,
                        int n, int context, cudaStream_t stream, int verify, int ratio) {
    if (ratio != 8 && ratio != 12) return cudaErrorInvalidValue;
    if (!q || !keys || !values || !rows || !valid || !out ||
        n < 1 || n > 4096 ||
        context < 1 || context > 1048576 ||
        ((uintptr_t(q) | uintptr_t(keys) | uintptr_t(values)) & 15) ||
        (uintptr_t(rows) & 7) || (uintptr_t(out) & 1))
        return cudaErrorInvalidValue;

    using namespace oktin_qsa;
    cudaFuncAttributes attr{};
    cudaError_t rc = cudaFuncGetAttributes(&attr, fused);
    if (rc != cudaSuccess) return rc;
    if (attr.ptxVersion < 80) return cudaErrorNotSupported;
    if (attr.maxDynamicSharedSizeBytes < fused_bytes) {
        int device, limit;
        if ((rc = cudaGetDevice(&device)) != cudaSuccess) return rc;
        rc = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        if (rc != cudaSuccess) return rc;
        if (limit < fused_bytes + int(attr.sharedSizeBytes)) return cudaErrorNotSupported;
        rc = cudaFuncSetAttribute(fused, cudaFuncAttributeMaxDynamicSharedMemorySize, fused_bytes);
        if (rc != cudaSuccess) return rc;
    }
    fused<<<2 * n * ((ratio + heads - 1) / heads), softmax_threads, fused_bytes, stream>>>(
        static_cast<const uint4 *>(q), static_cast<const uint4 *>(keys),
        static_cast<const uint4 *>(values), rows, valid, static_cast<__nv_bfloat16 *>(out),
        context, verify, ratio);
    return cudaGetLastError();
}

// Same layout as oktin_qwen4_qsa, without either global scratch tensor.
extern "C" int oktin_qwen4_qsa_fused(const void *q, const void *keys, const void *values,
                                     const int64_t *rows, const uint8_t *valid, void *out,
                                     int n, int context, cudaStream_t stream) {
    return fused_launch(q, keys, values, rows, valid, out, n, context, stream, n <= 8, 8);
}

// Dense grouped attention retains FP32 QK scores even for single-token decode.
extern "C" int oktin_qwen4_qsa_fused_mode(const void *q, const void *keys, const void *values,
                                          const int64_t *rows, const uint8_t *valid, void *out,
                                          int n, int context, int verify, int ratio, cudaStream_t stream) {
    return fused_launch(q, keys, values, rows, valid, out, n, context, stream, verify, ratio);
}

extern "C" int oktin_qwen4_qsa_compact(const void *q, const void *keys, const void *values,
                                       const int64_t *rows, const uint8_t *valid, void *out,
                                       int n, int context, int ratio, cudaStream_t stream) {
    if ((ratio != 8 && ratio != 12) || !q || !keys || !values || !rows || !valid || !out ||
        n < 1 || n > 4096 || context < 1 || context > 1048576 ||
        ((uintptr_t(q) | uintptr_t(keys) | uintptr_t(values)) & 15) ||
        (uintptr_t(rows) & 7) || (uintptr_t(out) & 1))
        return cudaErrorInvalidValue;

    using namespace oktin_qsa;
    cudaFuncAttributes attr{};
    cudaError_t rc = cudaFuncGetAttributes(&attr, compact);
    if (rc != cudaSuccess) return rc;
    if (attr.ptxVersion < 80) return cudaErrorNotSupported;
    if (attr.maxDynamicSharedSizeBytes < compact_bytes) {
        int device, limit;
        if ((rc = cudaGetDevice(&device)) != cudaSuccess) return rc;
        rc = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        if (rc != cudaSuccess) return rc;
        if (limit < compact_bytes + int(attr.sharedSizeBytes)) return cudaErrorNotSupported;
        rc = cudaFuncSetAttribute(compact, cudaFuncAttributeMaxDynamicSharedMemorySize, compact_bytes);
        if (rc != cudaSuccess) return rc;
    }
    compact<<<2 * n * ((ratio + heads - 1) / heads), softmax_threads, compact_bytes, stream>>>(
        static_cast<const uint4 *>(q), static_cast<const uint4 *>(keys),
        static_cast<const uint4 *>(values), rows, valid, static_cast<__nv_bfloat16 *>(out),
        context, ratio);
    return cudaGetLastError();
}
