// Decode path for the routed MLP of Qwen4 MoE. Keep ModelOpt weights
// packed, and accumulate in FP32. Routing and the BF16 shared expert are external.
#include <cuda_runtime.h>
#ifdef OKTIN_NVFP4_PREFILL_MMA
#include <cublasLt.h>
#endif
#include <stdint.h>
#if CUDART_VERSION >= 11080
#include <cuda_fp8.h>
#endif

namespace {
constexpr int warps = 4;
struct Matrix {
    const uint8_t *weight;  // [out, in / 2], low nibble first
    const uint8_t *scales;  // [out, in / 16], E4M3FN
    float scale2, input_scale;
};
struct Expert {
    Matrix gate, up, down;
};
static_assert(sizeof(Matrix) == 24 && sizeof(Expert) == 72, "NVFP4 ABI requires 64-bit pointers");

__device__ __forceinline__ float e4m3(uint8_t b) {
#if __CUDA_ARCH__ >= 890 && CUDART_VERSION >= 11080
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
#else
    unsigned code = b & 127;
    if (code == 127) return __uint_as_float(0x7fc00000u);
    float v = code < 8 ? code * (1.0f / 512.0f)
                       : __uint_as_float((120u << 23) + (code << 20));
    return (b & 128) ? -v : v;
#endif
}

// Assemble FP32 bits [hi[i], lo[i], 0, 0]. PRMT selector f sign-extends
// byte 7, whose sign bit is always clear because x.w carries that sign.
template <int I>
__device__ __forceinline__ float expand(unsigned lo, unsigned hi) {
    unsigned bits;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(bits) : "r"(lo), "r"(hi), "n"(0x40ff + I * 0x1100));
    return __uint_as_float(bits);
}

__device__ __forceinline__ float dot4(float sum, float4 x, unsigned codes) {
    // Two byte lookups build the upper FP32 halfwords for four negative
    // magnitudes (0, 1, 2, 3, 4, 6, 8, 12). The group scale halves them.
    const unsigned sel = codes & 0x7777;
    const unsigned lo = __byte_perm(0x40008000u, 0x4000c080u, sel);
    const unsigned neg = __byte_perm(0xc0c0bf80u, 0xc1c1c0c0u, sel);
    // A clear nibble sign picks 0x01, a set sign picks its sign extension (0).
    unsigned positive;
    asm("prmt.b32 %0,%1,%1,%2;" : "=r"(positive) : "r"(0x01010101u), "r"(codes));
    const unsigned signed_hi = neg ^ (positive << 7);
    const unsigned hi = signed_hi & 0x7fffffff;
    const float w = __uint_as_float(__float_as_uint(x.w) ^ (signed_hi & 0x80000000u));
    sum = fmaf(expand<0>(lo, hi), x.x, sum);
    sum = fmaf(expand<1>(lo, hi), x.y, sum);
    sum = fmaf(expand<2>(lo, hi), x.z, sum);
    return fmaf(expand<3>(lo, hi), w, sum);
}

template <int Pitch = 1>
__device__ __forceinline__ float group_dot(const Matrix &m, int group, const float4 *x) {
    const uint2 w = reinterpret_cast<const uint2 *>(m.weight)[group];
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = x[i * Pitch];
        const unsigned codes = (i < 2 ? w.x : w.y) >> (16 * (i & 1));
        sum = dot4(sum, v, codes);
    }
    return sum * (0.5f * e4m3(m.scales[group]));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

struct Batch {
    const Expert *experts;
    const float *x;
    const int *ids;
    const float *weights;
    float *scratch, *out;
    int count, topk, hidden, middle;
};

// A warp computes a row, lane j uses four float4s from quantization group j.
// Stage 512 inputs as four planes. Eight consecutive float4 stores touch
// all 32 banks once: the extra two vectors per plane shift the bank by 8.
constexpr int pitch = 34, staged_warps = 8;
struct Tile {
    float4 v[4 * pitch];
    __device__ __forceinline__ void load(const float *ptr, int i) {
        v[(i & 3) * pitch + (i >> 2)] = reinterpret_cast<const float4 *>(ptr)[i];
    }
};

// At most 64 routes. The output buffer is free until the final reduction.
struct Plan {
    int n;
    int expert[64];
    int count[64];
    int routes[64][8];
};
static_assert(sizeof(Plan) <= 2048 * sizeof(float));

// One CTA of 64 threads. Rank by (expert, route), placing masked entries
// last. Equal experts form contiguous groups, split every eight occurrences
// even if a token contains duplicate picks. No atomics or host readback.
__global__ void plan_routes(Batch p, int tokens, Plan *plan) {
    __shared__ int ids[64], heads[64];
    const int route = threadIdx.x, lane = route & 31;
    const int pick = route < tokens * 8 ? p.ids[route] : -1;
    const bool valid = unsigned(pick) < unsigned(p.count);
    const int id = valid ? pick : p.count;
    ids[route] = id;
    __syncthreads();

    int smaller = 0, prior = 0, total = 0;
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        const int other = ids[i];
        smaller += other < id;
        prior += other == id && i < route;
        total += other == id;
    }
    const int rank = smaller + prior, slot = prior & 7;
    heads[rank] = valid && slot == 0;
    __syncthreads();

    const unsigned lo = __ballot_sync(0xffffffff, heads[lane]);
    const unsigned hi = __ballot_sync(0xffffffff, heads[lane + 32]);
    const uint64_t starts = (uint64_t(hi) << 32) | lo;
    if (route == 0) plan->n = __popcll(starts);
    if (!valid) return;
    const int group = __popcll(starts << (63 - rank)) - 1;
    if (slot == 0) {
        plan->expert[group] = id;
        plan->count[group] = min(total - prior, 8);
    }
    plan->routes[group][slot] = route;
}

// Several rows of inputs share the same packed weights. Keeping the calls for
// each matrix adjacent lets the compiler reuse the load and nibble decode.
// Each route still uses the original lane assignment and FP32 reductions.
template <int Rows>
__device__ __forceinline__ void grouped_rows(Batch p, const Expert &e,
                                             const int *routes, Tile tile[][4]) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int row = blockIdx.x * staged_warps + warp;
    int route[Rows];
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
        route[j] = routes[j];
        const float *input = p.x + (route[j] / 8) * 2048;
#pragma unroll
        for (int i = 32 * warp + lane; i < 512; i += 32 * staged_warps)
            tile[j][i / 128].load(input + (i / 128) * 512, i % 128);
    }
    __syncthreads();
    float gate[Rows] = {}, up[Rows] = {};
#pragma unroll 4
    for (int t = 0; t < 4; ++t) {
        const int group = row * 128 + t * 32 + lane;
#pragma unroll
        for (int j = 0; j < Rows; ++j)
            gate[j] += group_dot<pitch>(e.gate, group, tile[j][t].v + lane);
#pragma unroll
        for (int j = 0; j < Rows; ++j)
            up[j] += group_dot<pitch>(e.up, group, tile[j][t].v + lane);
    }
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
        const float g = warp_sum(gate[j]) * e.gate.scale2;
        const float u = warp_sum(up[j]) * e.up.scale2;
        if (lane == 0) p.scratch[route[j] * 512 + row] = (g / (1.f + expf(-g))) * u;
    }
}

__global__ void grouped_gate(Batch p, const Plan *plan) {
    const int i = blockIdx.y;
    if (i >= plan->n) return;
    const Expert &e = p.experts[plan->expert[i]];
    const int n = plan->count[i];
    __shared__ Tile tile[2][4];
    for (int j = 0; j < n; j += 2) {
        if (j) __syncthreads();  // All warps finished reading the previous tile.
        const int *routes = plan->routes[i] + j;
        if (j + 1 < n)
            grouped_rows<2>(p, e, routes, tile);
        else
            grouped_rows<1>(p, e, routes, tile);
    }
}

// Each prefill CTA plans 128 tokens. Assign each expert its own groups
// of up to two routes. Atomics change the schedule, never the math.
// Each route writes its own original slot and down still sums in order.
constexpr int prefill_routes = 128 * 8;
struct Prefill {
    int n;
    struct Pair {
        int expert;
        int routes[2];
    } pairs[prefill_routes];
};
// Reuse the output buffer until down starts. Even the shortest prefill
// here has 32 rows and every additional plan requires a new chunk.
static_assert(sizeof(Prefill) <= 2 * 2048 * sizeof(float));

__global__ void pair_prefill(Batch p, int tokens, Prefill *plans) {
    __shared__ int count[256], offset[256], n;
    const int t = threadIdx.x;
    if (t < 256) count[t] = 0;
    if (t == 0) n = 0;
    __syncthreads();
    const int route = blockIdx.x * prefill_routes + t;
    const int id = route < tokens * 8 ? p.ids[route] : -1;
    const bool valid = unsigned(id) < unsigned(p.count);
    const int rank = valid ? atomicAdd(count + id, 1) : 0;
    __syncthreads();
    if (t < 256 && count[t]) offset[t] = atomicAdd(&n, (count[t] + 1) / 2);
    __syncthreads();

    Prefill &plan = plans[blockIdx.x];
    if (t == 0) plan.n = n;
    if (valid) {
        auto &pair = plan.pairs[offset[id] + rank / 2];
        if (!(rank & 1)) {
            pair.expert = id;
            if (rank + 1 == count[id]) pair.routes[1] = -1;
        }
        pair.routes[rank & 1] = route;
    }
}

__global__ void prefill_gate(Batch p, const Prefill *plans) {
    const Prefill &plan = plans[blockIdx.z];
    if (blockIdx.y >= plan.n) return;
    const auto &pair = plan.pairs[blockIdx.y];
    const Expert &e = p.experts[pair.expert];
    __shared__ Tile tile[2][4];
    if (pair.routes[1] >= 0)
        grouped_rows<2>(p, e, pair.routes, tile);
    else
        grouped_rows<1>(p, e, pair.routes, tile);
}

#if defined(OKTIN_TCGEN05) || defined(OKTIN_NVFP4_PREFILL_MMA)
__device__ __forceinline__ unsigned pair4(unsigned x, unsigned scale) {
    unsigned v;
#if defined(OKTIN_TCGEN05) && CUDART_VERSION >= 13020
    asm("{ .reg .b8 a; .reg .b32 b; mov.b16 {a,_},%1; "
        "cvt.rn.bf16x2.e2m1x2 b,a; mul.rn.bf16x2 %0,b,%2; }"
        : "=r"(v) : "h"(uint16_t(x)), "r"(scale));
#else
    // Generic SM targets cannot use architecture-specific E2M1 conversions.
    // Look up the two BF16 magnitude bytes and inject both nibble signs.
    unsigned sel = x & 0x77;
    unsigned lo = __byte_perm(0xc0800000u, 0xc0804000u, sel);
    unsigned hi = __byte_perm(0x3f3f3f00u, 0x40404040u, sel);
    unsigned pair = __byte_perm(lo, hi, 0x5140) | ((x & 8) << 12) | ((x & 128) << 24);
    asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(v) : "r"(pair), "r"(scale));
#endif
    return v;
}

__device__ __forceinline__ unsigned scale_pair(uint8_t b) {
    unsigned s;
    float value = e4m3(b);
    asm("cvt.rn.bf16x2.f32 %0,%1,%1;" : "=r"(s) : "f"(value));
    return s;
}

__device__ __forceinline__ unsigned bf_pair(float u, float v) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(v), "f"(u));
    return r;
}

// Each output element has a single owner and a fixed route order.
__global__ void sum_routes(Batch p, const float *down) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = blockIdx.y * 8 + i;
        if (unsigned(p.ids[r]) < unsigned(p.count))
            sum = fmaf(down[r * 2048 + col], p.weights[r], sum);
    }
    p.out[blockIdx.y * 2048 + col] = sum;
}
#endif

#ifdef OKTIN_NVFP4_PREFILL_MMA
#include "nvfp4_activation.cuh"
#include "nvfp4_flash.cuh"
#endif

#ifdef OKTIN_TCGEN05
#include "nvfp4_tcgen05.cuh"
#endif

// Specialize hot shapes, but keep the same math for other ModelOpt widths.
// Every warp covers one row. A short last group of lanes contributes zero.
template <int H, int M, bool Stage = false>
__global__ void gate_up(Batch p) {
    const int hidden = H ? H : p.hidden, middle = M ? M : p.middle;
    constexpr int rows = Stage ? staged_warps : warps;
    const int row = blockIdx.x * rows + threadIdx.y;
    const int token = blockIdx.y, route = token * p.topk + blockIdx.z;
    const int id = p.ids[route];
    if (unsigned(id) >= unsigned(p.count)) return;
    const float *input = p.x + size_t(token) * hidden;
    __shared__ Tile tile[4];
    if constexpr (Stage) {
        static_assert(H == 2048 && M == 512);
        // All eight warps have the same route, so the early return is uniform.
        for (int i = 32 * threadIdx.y + threadIdx.x; i < 512; i += 32 * staged_warps)
            tile[i / 128].load(input + (i / 128) * 512, i % 128);
        __syncthreads();
    }
    const Expert &e = p.experts[id];
    float gate = 0.f, up = 0.f;
    const int stride = hidden / 16;
#pragma unroll 4
    for (int col = threadIdx.x, t = 0; col < stride; col += 32, ++t) {
        const int group = row * stride + col;
        constexpr int step = Stage ? pitch : 1;
        const float4 *v = Stage ? tile[t].v + threadIdx.x
                                : reinterpret_cast<const float4 *>(input + 16 * col);
        gate += group_dot<step>(e.gate, group, v);
        up += group_dot<step>(e.up, group, v);
    }
    gate = warp_sum(gate) * e.gate.scale2;
    up = warp_sum(up) * e.up.scale2;
    if (threadIdx.x == 0)
        p.scratch[size_t(route) * middle + row] = (gate / (1.f + expf(-gate))) * up;
}

// A masked route never reads scratch. Accumulate in route order without atomics.
template <int H, int M>
__global__ void down_sum(Batch p) {
    const int hidden = H ? H : p.hidden, middle = M ? M : p.middle;
    const int row = blockIdx.x * warps + threadIdx.y;
    const int token = blockIdx.y, topk = p.topk;
    float sum = 0.f;
    for (int i = 0; i < topk; ++i) {
        const int route = token * topk + i;
        const int id = p.ids[route];
        if (unsigned(id) >= unsigned(p.count)) continue;
        const Matrix &down = p.experts[id].down;
        const float *v = p.scratch + size_t(route) * middle;
        const int stride = middle / 16;
        float partial = 0.f;
        for (int col = threadIdx.x; col < stride; col += 32)
            partial += group_dot(down, row * stride + col, reinterpret_cast<const float4 *>(v + 16 * col));
        sum = fmaf(partial, p.weights[route] * down.scale2, sum);
    }
    sum = warp_sum(sum);
    if (threadIdx.x == 0) p.out[size_t(token) * hidden + row] = sum;
}

// Each warp stages one route, then consumes all eight routes for its row.
// Fetch descriptors concurrently before the loop to break the dependence
// from ids -> expert table -> weight address on every row.
__global__ void down_staged(Batch p) {
    __shared__ Tile tile[8];
    __shared__ Matrix projection[8];
    const int lane = threadIdx.x, warp = threadIdx.y, token = blockIdx.y;
    const int route = 8 * token + warp;
    const int id = p.ids[route];
    if (unsigned(id) < unsigned(p.count)) {
        const float *input = p.scratch + size_t(route) * 512;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            tile[warp].load(input, 32 * i + lane);
        if (lane == 0) {
            Matrix m = p.experts[id].down;
            m.scale2 *= p.weights[route];
            projection[warp] = m;
        }
    } else if (lane == 0) {
        projection[warp].weight = nullptr;
    }
    __syncthreads();

    const int row = blockIdx.x * staged_warps + warp;
    float sum = 0.f;
#pragma unroll 8
    for (int i = 0; i < 8; ++i) {
        const Matrix &m = projection[i];
        if (!m.weight) continue;
        const float partial = group_dot<pitch>(m, row * 32 + lane, tile[i].v + lane);
        sum = fmaf(partial, m.scale2, sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) p.out[size_t(token) * 2048 + row] = sum;
}

template <int H, int M, bool Stage = false>
int launch(Batch p, int tokens, cudaStream_t s) {
    constexpr int rows = Stage ? staged_warps : warps;
    const dim3 block(32, rows);
    const auto x = uintptr_t(p.x), out = uintptr_t(p.out);
    const bool separate = (x > out ? x - out : out - x) >= size_t(tokens) * p.hidden * sizeof(float);
    if (Stage && tokens > 1 && tokens <= 8 && separate) {
        auto *plan = reinterpret_cast<Plan *>(p.out);
        plan_routes<<<1, 64, 0, s>>>(p, tokens, plan);
        if (auto err = cudaGetLastError(); err != cudaSuccess) return int(err);
        grouped_gate<<<dim3(64, tokens * 8), block, 0, s>>>(p, plan);
    } else if (Stage && tokens >= 32 && p.count <= 256 && separate) {
        auto *plans = reinterpret_cast<Prefill *>(p.out);
        const int chunks = (tokens + 127) / 128;
        pair_prefill<<<chunks, prefill_routes, 0, s>>>(p, tokens, plans);
        if (auto err = cudaGetLastError(); err != cudaSuccess) return int(err);
        // Sum of rounded up per-expert group counts, bounded without a sync.
        const int pairs = (min(tokens, 128) * 8 + p.count) / 2;
        prefill_gate<<<dim3(64, pairs, chunks), block, 0, s>>>(p, plans);
    } else {
        gate_up<H, M, Stage><<<dim3(p.middle / rows, tokens, p.topk), block, 0, s>>>(p);
    }
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return int(err);
    if constexpr (Stage)
        down_staged<<<dim3(2048 / rows, tokens), block, 0, s>>>(p);
    else
        down_sum<H, M><<<dim3(p.hidden / rows, tokens), block, 0, s>>>(p);
    return int(cudaGetLastError());
}

bool width_ok(int n) { return n >= 16 && n <= 32768 && n % 16 == 0; }
} // namespace

extern "C" int oktin_nvfp4_moe_decode(const void *table, int count, const float *x,
                                      const int *ids, const float *weights, float *scratch,
                                      float *out, int tokens, int topk, int hidden,
                                      int middle, void *stream) {
    if (!table || !x || !ids || !weights || !scratch || !out ||
        (uintptr_t(x) | uintptr_t(scratch)) % alignof(float4) ||
        (uintptr_t(out) | uintptr_t(weights) | uintptr_t(ids)) % 4 ||
        uintptr_t(table) % alignof(Expert) ||
        count < 1 || count > 4096 || tokens < 1 || tokens > 65535 ||
        topk < 1 || topk > 32 || !width_ok(hidden) || !width_ok(middle))
        return int(cudaErrorInvalidValue);
    Batch p{static_cast<const Expert *>(table), x, ids, weights, scratch, out,
            count, topk, hidden, middle};
    auto s = static_cast<cudaStream_t>(stream);
    if (hidden == 2048 && middle == 512 && topk == 8)
        return launch<2048, 512, true>(p, tokens, s);
    if (hidden == 2048 && middle == 512)
        return launch<2048, 512>(p, tokens, s);
    return launch<0, 0>(p, tokens, s);
}

extern "C" int oktin_nvfp4_has_prefill() {
#ifdef OKTIN_NVFP4_PREFILL_MMA
    return 1;
#else
    return 0;
#endif
}

// Row-major weights only. For the MMA shape, append tokens * 8 * 2048
// floats to the regular tokens * 8 * 512 intermediate. The ordinary
// decode entry point always uses just its documented scratch space.
extern "C" int oktin_nvfp4_moe_prefill(const void *table, int count, const float *x,
                                       const int *ids, const float *weights, float *scratch,
                                       float *out, int tokens, int topk, int hidden,
                                       int middle, void *stream) {
#ifdef OKTIN_NVFP4_PREFILL_MMA
    if (hidden == 2048 && middle == 512 && topk == 8 && count >= 1 && count <= 256 &&
        tokens >= 512 && tokens <= 4096) {
        if (!table || !x || !ids || !weights || !scratch || !out ||
            (uintptr_t(x) | uintptr_t(scratch)) % alignof(float4) ||
            (uintptr_t(out) | uintptr_t(weights) | uintptr_t(ids)) % 4 ||
            uintptr_t(table) % alignof(Expert))
            return int(cudaErrorInvalidValue);
        const auto src = uintptr_t(x), dst = uintptr_t(out);
        if ((src > dst ? src - dst : dst - src) >= size_t(tokens) * hidden * sizeof(float)) {
            Batch p{static_cast<const Expert *>(table), x, ids, weights, scratch, out,
                    count, topk, hidden, middle};
            auto s = static_cast<cudaStream_t>(stream);
            if (tokens >= 2048) return mma_prefill<32>(p, tokens, s);
            return mma_prefill<16>(p, tokens, s);
        }
    }
#endif
    return oktin_nvfp4_moe_decode(table, count, x, ids, weights, scratch, out, tokens,
                                  topk, hidden, middle, stream);
}

// Same scratch and disjoint FP32 output as prefill. Never fall back to a
// kernel that interprets the BF16 input as FP32.
extern "C" int oktin_nvfp4_moe_prefill_bf16(const void *table, int count, const void *x,
                                            const int *ids, const float *weights, float *scratch,
                                            float *out, int tokens, int topk, int hidden,
                                            int middle, void *stream) {
#ifdef OKTIN_NVFP4_PREFILL_MMA
    if (hidden != 2048 || middle != 512 || topk != 8 || count < 1 || count > 256 ||
        tokens < 512 || tokens > 4096 || !table || !x || !ids || !weights || !scratch || !out ||
        (uintptr_t(x) | uintptr_t(scratch)) % 16 ||
        (uintptr_t(out) | uintptr_t(weights) | uintptr_t(ids)) % 4 ||
        uintptr_t(table) % alignof(Expert))
        return int(cudaErrorInvalidValue);
    const auto src = uintptr_t(x), dst = uintptr_t(out);
    const size_t elements = size_t(tokens) * hidden;
    if (src > dst ? src - dst < elements * sizeof(float) : dst - src < elements * sizeof(uint16_t))
        return int(cudaErrorInvalidValue);
    Batch p{static_cast<const Expert *>(table), nullptr, ids, weights, scratch, out,
            count, topk, hidden, middle};
    auto s = static_cast<cudaStream_t>(stream);
    const auto *input = static_cast<const uint4 *>(x);
    if (tokens >= 2048) return mma_prefill<32>(p, tokens, s, input);
    return mma_prefill<16>(p, tokens, s, input);
#else
    return int(cudaErrorNotSupported);
#endif
}

extern "C" int oktin_nvfp4_has_tcgen05() {
#ifdef OKTIN_TCGEN05
    return 1;
#else
    return 0;
#endif
}

// TC tables are tiled at load time. Never feed their weights to the row-major path.
// Reserve 64 x 2048 floats after the normal intermediate for per-route outputs.
extern "C" int oktin_nvfp4_moe_tcgen05(const void *table, int count, const float *x,
                                      const int *ids, const float *weights, float *scratch,
                                      float *out, int tokens, int topk, int hidden,
                                      int middle, void *stream) {
#ifndef OKTIN_TCGEN05
    return int(cudaErrorNotSupported);
#else
    if (!table || !x || !ids || !weights || !scratch || !out ||
        (uintptr_t(x) | uintptr_t(scratch)) % alignof(float4) ||
        (uintptr_t(out) | uintptr_t(weights) | uintptr_t(ids)) % 4 ||
        uintptr_t(table) % alignof(Expert) ||
        count < 1 || count > 4096 || tokens < 1 || tokens > 65535 ||
        x == out || topk != 8 || hidden != 2048 || middle != 512)
        return int(cudaErrorInvalidValue);
    Batch p{static_cast<const Expert *>(table), x, ids, weights, scratch, out,
            count, topk, hidden, middle};
    auto s = static_cast<cudaStream_t>(stream);
    float *down = scratch + size_t(tokens) * 8 * 512;
    for (int start = 0; start < tokens; start += 8) {
        const int n = tokens - start < 8 ? tokens - start : 8;
        auto *plan = reinterpret_cast<Plan *>(p.out);
        plan_routes<<<1, 64, 0, s>>>(p, n, plan);
        if (auto err = cudaGetLastError(); err != cudaSuccess) return int(err);
        if (int err = tc_moe(p, n, s, plan, down)) return err;
        p.x += n * 2048;
        p.ids += n * 8;
        p.weights += n * 8;
        p.scratch += n * 8 * 512;
        p.out += n * 2048;
    }
    return int(cudaSuccess);
#endif
}

#include "nvfp4_lt.cuh"
