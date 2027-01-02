// Qwen4 35B-A3B and Flash Next BF16/NVFP4 primitives. The Rust owner validates shapes,
// schedules the layers and retains weights, per-slot KV and recurrent state.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stddef.h>

extern "C" int oktin_qwen4_gemm(const void *, const void *, void *, int, int, int, void *);
extern "C" int oktin_qwen4_gemm_packed(const void *, const void *, void *, int, int, int, void *);
extern "C" int oktin_qwen4_logits(const void *, const void *, float *, int, int, int, void *);
extern "C" int oktin_qwen4_gdn(const void *, const void *, const void *, float *, void *, int, int,
                               int, int, int, void *);
extern "C" int oktin_qwen4_gdn_batch(const void *, const float *, const float *, float *const *,
                                     void *, int, int, int, int, int, void *);
extern "C" int oktin_qwen4_index_topk(const void *, const void *, const int64_t *, void *,
                                      int64_t *, int, int, cudaStream_t, unsigned *);
extern "C" int oktin_qwen4_qsa_fused_mode(const void *, const void *, const void *, const int64_t *,
                                          const uint8_t *, void *, int, int, int, int,
                                          cudaStream_t);
extern "C" int oktin_nvfp4_moe_decode(const void *, int, const float *, const int *, const float *,
                                      float *, float *, int, int, int, int, void *);
extern "C" int oktin_nvfp4_moe_prefill_bf16(const void *, int, const void *, const int *,
                                            const float *, float *, float *, int, int, int, int,
                                            void *);
extern "C" int oktin_nvfp4_has_prefill();
extern "C" int oq_lt(const void *, const void *, void *, const void *, const int *, const float *,
                     float *, float *, int, cudaStream_t);
extern "C" int oq_experts(const void *, const void *, const int *, const float *, float *, float *,
                          float *, int, cudaStream_t);

namespace {
using B = __nv_bfloat16;
#ifdef OKTIN_FLASH_NEXT
constexpr bool flash = true;
#else
constexpr bool flash = false;
#endif
constexpr int H = flash ? 2560 : 2048, S = H * 4, M = 4096, V = 248320;
constexpr int rank_hc = H / 8, hidden_ff = H / 4, value_heads = flash ? 48 : 32;
constexpr int experts = flash ? 512 : 256, picks = flash ? 10 : 8;
constexpr int q_heads = flash ? 24 : 16, q_width = q_heads * 256, q_proj = q_width * 2;
static_assert(q_width == value_heads * 128 && S == q_width + 4096);
struct DeltaState {
    float state[value_heads * 128 * 128];
    B history[3 * S];
};
struct State {
    DeltaState delta[flash ? 36 : 30];
    B lexical[9 * S];
    int prev[2];
};
struct Batch {
    State *states[4];
    B *caches[4];
    int starts[4];
    int count, width, context;
    const int *positions; // Optional device array, used by decode graphs.
};
static thread_local cudaStream_t g_stream = nullptr;
struct Work {
    B x[M * S], norm[M * S], gate[M * S], mix[M * H], y[M * H];
    B tmp[M * 16384], aux[M * 16384];
    float scale[M * 4], decay[M * value_heads], beta[M * value_heads];
    int ids[M], routes[M * picks];
    float probs[M * picks], input[M * (flash ? 3200 : H)], routed[M * H];
    union {
        float experts[M * picks * (hidden_ff + H)];
        uint2 candidates[M * 9 * 512];
    } scratch;
    int64_t complete[M], chosen[M * 512], rows[M * 2051];
    uint8_t valid[M * 2051];
    unsigned spill[128 * 9 * 4112];
    uint8_t lexical_input[flash ? M * H : 1];
    float logits[4 * V];
};
#define TRY(call)                                                                                  \
    do {                                                                                           \
        int rc = (call);                                                                           \
        if (rc)                                                                                    \
            return rc;                                                                             \
    } while (0)
#define W(i) static_cast<const B *>(w[i])
__device__ inline float f(B x) { return __bfloat162float(x); }
__device__ inline B bf(float x) { return __float2bfloat16_rn(x); }
__device__ inline float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float sum(float v) {
    __shared__ float scratch[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int i = 16; i; i /= 2)
        v += __shfl_xor_sync(0xffffffff, v, i);
    if (!lane)
        scratch[warp] = v;
    __syncthreads();
    v = lane < blockDim.x / 32 ? scratch[lane] : 0.f;
    for (int i = 16; i; i /= 2)
        v += __shfl_xor_sync(0xffffffff, v, i);
    __syncthreads();
    return v;
}
#ifndef OKTIN_FLASH_NEXT
// Same [row/16, K/32, 16, 32] traversal as gemm<4,true>.
__global__ void tile_weights(uint4 *dst, const uint4 *src) {
    const int row = blockIdx.x * 16 + threadIdx.y;
    const int chunk = blockIdx.y * 32 + threadIdx.x;
    const int tile = blockIdx.x * 64 + chunk / 4;
    dst[tile * 64 + threadIdx.y * 4 + chunk % 4] = src[row * 256 + chunk];
}
#endif
int mm(cublasHandle_t h, const B *x, const B *w, B *y, int n, int k, int r) {
    if (!flash && n <= 8 &&
        ((k == S && r == 256) || ((k == H || k == 4096) && r >= 2048 && r % 16 == 0))) {
        int rc = oktin_qwen4_gemm(x, w, y, n, r, k, g_stream);
        if (rc != cudaErrorNotSupported)
            return rc;
    }
    // cuBLAS may change its split-K reduction when a slot finishes. Keep
    // the same shape for all decode widths. Every operand is a Work panel
    // with room for M rows. Outputs are produced in ascending order, so
    // each subsequent projection replaces any temporary padding it needs.
    n = max(n, 4);
    const float a = 1, b = 0;
    auto status =
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, r, n, k, &a, w, CUDA_R_16BF, k, x, CUDA_R_16BF, k,
                     &b, y, CUDA_R_16BF, r, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return status == CUBLAS_STATUS_SUCCESS ? 0 : 10000 + int(status);
}
__global__ void embed(Work *a, const B *table) {
    int i = blockIdx.x * 256 + threadIdx.x;
    a->x[i] = table[size_t(a->ids[i / S]) * H + i % H];
}
template <bool Hc> __global__ void normalize(const B *x, const B *gain, B *dst, int stride) {
    int row = blockIdx.x / 4, ch = blockIdx.x % 4;
    int j = threadIdx.x;
    float v[H / 256], ss = 0;
    for (int i = 0; i < H / 256; i++) {
        v[i] = f(x[row * stride + ch * H + j + 256 * i]);
        ss += v[i] * v[i];
    }
    float inv = rsqrtf(sum(ss) / H + 1.e-6f);
    for (int i = 0; i < H / 256; i++) {
        int col = ch * H + j + i * 256;
        const float unit = v[i] * inv;
        // FP32 HC combines the unit offset with one fused multiply-add.
        // PLE uses a separately materialized (1 + gain) weight instead.
        dst[row * S + col] = bf(Hc ? fmaf(unit, f(gain[col]), unit) : unit * (1.f + f(gain[col])));
    }
}
#include "qwen4_fp8.cuh"
int block_project(Work *a, const B *x, const void *weight, B *y, int n, int rows, int inner) {
    auto *w = static_cast<const uint8_t *>(weight);
    auto *q = reinterpret_cast<uint8_t *>(a->scratch.experts);
    return oq_fp8_project(x, w, reinterpret_cast<const float *>(w + rows * inner),
                          q, reinterpret_cast<float *>(q + n * inner), y, n, rows, inner, g_stream);
}

__global__ void hc_act(Work *a, bool inject, int stride) {
    int row = blockIdx.x, i = threadIdx.x;
    const B *raw = stride ? a->aux + row * stride : a->tmp + row * rank_hc;
    float x = f(raw[i]) * 0.25f;
    a->tmp[row * rank_hc + i] = bf(x * sig(x));
    if (inject && i < 4)
        a->scale[row * 4 + i] = 2.f * sig(f(stride ? raw[rank_hc+i] : a->aux[row * 4 + i]) * 0.25f);
}
__global__ void hc_mix(Work *a) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int base = i / H * S + i % H;
    float v = 0;
    for (int c = 0; c < 4; c++) {
        int j = base + c * H;
        v += f(a->norm[j]) * sig(f(a->gate[j]));
    }
    a->mix[i] = bf(v * 0.25f);
}
__global__ void add(Work *a) {
    int i = blockIdx.x * 256 + threadIdx.x;
    a->x[i] = bf(f(a->x[i]) + a->scale[i / H] * f(a->y[i / S * H + i % H]));
}
__global__ void last_rows(Work *a, int width) {
    int i = blockIdx.x * 256 + threadIdx.x;
    a->aux[i] = a->x[(i / S * width + width - 1) * S + i % S];
}
// History updates are separate from convolution so parallel rows cannot
// observe a partially updated boundary. A short tail can be just one row.
template <int D>
__global__ void conv(const B *x, const B *hist, const B *weight, B *out, bool fuse) {
    int row = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    float v = 0;
    for (int i = 0; i < 4; i++) {
        int t = row + (i - 3) * D;
        float z = t < 0 ? f(hist[(3 * D + t) * S + c]) : f(x[t * S + c]);
        const float w = f(weight[c * 4 + i]);
        v = fuse ? fmaf(z, w, v) : __fadd_rn(v, __fmul_rn(z, w));
    }
    out[row * S + c] = bf(__fdiv_rn(v, 1.f + expf(-v)));
}
template <int D> __global__ void commit(const B *x, B *hist, int n) {
    int c = blockIdx.x * 256 + threadIdx.x;
    for (int i = 0; i < 3 * D; i++) {
        int t = i + n - 3 * D;
        hist[i * S + c] = t < 0 ? hist[(t + 3 * D) * S + c] : x[t * S + c];
    }
}
struct GdnHistories {
    B *values[4];
};
// For one token, each thread reads and shifts one column of one slot.
// No other thread accesses that column, so the update can follow the
// convolution without the separate history-commit launch.
__global__ void conv_step(const B *x, GdnHistories histories, const B *weight, B *out) {
    int slot = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    const B *input = x + slot * S;
    B *hist = histories.values[slot];
    float v = 0;
    for (int i = 0; i < 4; i++) {
        float z = i < 3 ? f(hist[i * S + c]) : f(input[c]);
        v = fmaf(z, f(weight[c * 4 + i]), v);
    }
    out[slot * S + c] = bf(__fdiv_rn(v, 1.f + expf(-v)));
    hist[c] = hist[S + c];
    hist[S + c] = hist[2 * S + c];
    hist[2 * S + c] = input[c];
}
__global__ void gdn_gates(Work *a, const B *rate, const B *bias, int n) {
    int i = blockIdx.x * value_heads + threadIdx.x;
    float v = f(a->tmp[n * S + i]) + f(bias[i % value_heads]);
    a->decay[i] = expf(-expf(f(rate[i % value_heads])) * (v > 20.f ? v : log1pf(expf(v))));
    a->beta[i] = sig(f(a->tmp[n * (S + value_heads) + i]));
}
__global__ void gdn_gate(Work *a, const B *gain) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float x = f(a->aux[i]);
    float inv = rsqrtf(sum(x * x) / 128 + 1.e-6f);
    a->tmp[i] = bf(x * inv * f(gain[threadIdx.x]) * sig(f(a->gate[i])));
}
__global__ void route(Work *a) {
    int row = blockIdx.x, lane = threadIdx.x;
    // Sort ordered BF16 bits first and inverse expert ID second.
    // Equal signed zeros are one key. Only one score per warp visits shared memory.
    __shared__ unsigned winners[experts / 32];
    const B *scores = a->tmp + row * experts;
    unsigned bits = __bfloat16_as_ushort(scores[lane]);
    if (bits == 0x8000u)
        bits = 0;
    unsigned key = ((bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u)) << 16) | (65535u - lane);
    for (int k = 0; k < picks; k++) {
        const unsigned local = __reduce_max_sync(0xffffffff, key);
        if (!(lane % 32))
            winners[lane / 32] = local;
        __syncthreads();
        const unsigned candidate = lane % 32 < experts / 32 ? winners[lane % 32] : 0;
        const unsigned best = __reduce_max_sync(0xffffffff, candidate);
        if (!lane) {
            const int id = 65535 - (best & 65535);
            a->routes[row * picks + k] = id;
            a->probs[row * picks + k] = f(scores[id]);
        }
        if (key == best)
            key = 0;
        __syncthreads();
    }
    if (!lane) {
        float mass = 0, *p = a->probs + row * picks, peak = p[0];
        for (int k = 0; k < picks; k++) {
            p[k] = expf(p[k] - peak);
            mass += p[k];
        }
        for (int k = 0; k < picks; k++)
            p[k] /= mass;
    }
}
__global__ void swiglu(Work *a, int n, bool round_silu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = f(a->tmp[i]);
    float gate = x * sig(x);
    a->tmp[i] = bf((round_silu ? f(bf(gate)) : gate) * f(a->tmp[n * hidden_ff + i]));
}
__global__ void widen(Work *a) {
    int i = blockIdx.x * 256 + threadIdx.x;
    a->input[i] = f(a->mix[i]);
}
// The CUTLASS reference materializes SiLU in BF16 but keeps the shared
// gate and the HC residual update in FP32 through the final FMA.
__global__ void shared_residual(Work *a) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int col = i / S * H + i % H;
    float merged = fmaf(f(a->y[col]), sig(f(a->gate[i / S])), f(bf(a->routed[col])));
    a->x[i] = bf(fmaf(a->scale[i / H], merged, f(a->x[i])));
}
__global__ void shared_add(Work *a) {
    int i = blockIdx.x * 256 + threadIdx.x;
    B g = bf(sig(f(a->gate[i / H])));
    a->y[i] = bf(f(bf(a->routed[i])) + f(bf(f(g) * f(a->y[i]))));
}
} // namespace

#ifndef OKTIN_FLASH_NEXT
extern "C" int oq_pack_fp8(const B *src, uint8_t *dst, int rows, int inner) {
    TRY(oq_fp8_pack(src, dst, reinterpret_cast<float *>(dst+rows*inner), rows, inner, nullptr));
    return cudaStreamSynchronize(nullptr);
}
extern "C" int oq_mx_round(B *src, int count) {
    mx_round<<<(count+255)/256,256>>>(src,count);
    TRY(cudaGetLastError());
    return cudaStreamSynchronize(nullptr);
}
extern "C" int oq_tile_bf16(uint4 *dst, const uint4 *src, int rows) {
    if (!dst || !src || (rows != 8192 && rows != 4096))
        return cudaErrorInvalidValue;
    tile_weights<<<dim3(rows / 16, 8), dim3(32, 16)>>>(dst, src);
    TRY(cudaGetLastError());
    return cudaStreamSynchronize(nullptr);
}
#endif
extern "C" size_t oq_work_size() { return sizeof(Work); }
extern "C" size_t oq_state_size() { return sizeof(State); }
extern "C" void oq_set_stream(void *stream) { g_stream = static_cast<cudaStream_t>(stream); }
extern "C" int oq_stage(Work *a, const int *ids, int n) {
    return cudaMemcpyAsync(a->ids, ids, n * sizeof(int), cudaMemcpyHostToDevice, g_stream);
}
extern "C" int oq_embed(Work *a, const B *table, int n) {
    embed<<<n * S / 256, 256, 0, g_stream>>>(a, table);
    return cudaGetLastError();
}
extern "C" int oq_mix(Work *a, cublasHandle_t h, const void *const *w, int n, int width) {
    const B *x = a->x;
    if (width) {
        last_rows<<<n * S / 256, 256, 0, g_stream>>>(a, width);
        x = a->aux;
    }
    normalize<true><<<n * 4, 256, 0, g_stream>>>(x, W(0), a->norm, S);
    if (w[4]) {
        const int stride = ((rank_hc + (width ? 0 : 4) + 127) / 128) * 128;
        TRY(block_project(a, a->norm, w[4], a->aux, n, stride, S));
        hc_act<<<n, rank_hc, 0, g_stream>>>(a, !width, stride);
        mx_round<<<(n * rank_hc + 255) / 256, 256, 0, g_stream>>>(a->tmp, n * rank_hc);
    } else {
        TRY(mm(h, a->norm, W(1), a->tmp, n, S, rank_hc));
        if (!width)
            TRY(mm(h, a->norm, W(3), a->aux, n, S, 4));
        hc_act<<<n, rank_hc, 0, g_stream>>>(a, !width, 0);
    }
    TRY(mm(h, a->tmp, W(2), a->gate, n, rank_hc, S));
    hc_mix<<<n * H / 256, 256, 0, g_stream>>>(a);
    return cudaGetLastError();
}
extern "C" int oq_delta(Work *a, cublasHandle_t h, const void *const *w, const Batch *b,
                        int layer) {
    int t = b->width, n = t * b->count;
    if (w[9] && n <= 8) {
        TRY(oktin_qwen4_gemm_packed(a->mix, W(9), a->tmp, n, S, H, g_stream));
        TRY(oktin_qwen4_gemm_packed(a->mix, W(9) + S * H, a->gate, n, q_width, H, g_stream));
    } else {
        TRY(mm(h, a->mix, W(0), a->tmp, n, H, S));
        TRY(mm(h, a->mix, W(1), a->gate, n, H, q_width));
    }
    TRY(mm(h, a->mix, W(2), a->tmp + n * S, n, H, value_heads));
    TRY(mm(h, a->mix, W(3), a->tmp + n * (S + value_heads), n, H, value_heads));
    gdn_gates<<<n, value_heads, 0, g_stream>>>(a, W(4), W(5), n);
    if (t == 1 && b->count > 1) {
        GdnHistories histories{};
        float *states[4]{};
        for (int i = 0; i < b->count; i++) {
            auto &st = b->states[i]->delta[layer];
            histories.values[i] = st.history;
            states[i] = st.state;
        }
        conv_step<<<dim3(S / 256, b->count), 256, 0, g_stream>>>(a->tmp, histories, W(6), a->norm);
        TRY(int(cudaGetLastError()));
        TRY(oktin_qwen4_gdn_batch(a->norm, a->decay, a->beta, states, a->aux, b->count, 16,
                                  value_heads, 128, 128, g_stream));
    } else {
        for (int i = 0; i < b->count; i++) {
            auto &st = b->states[i]->delta[layer];
            B *x = a->tmp + i * t * S;
            B *qkv = a->norm + i * t * S;
            conv<1><<<dim3(S / 256, t), 256, 0, g_stream>>>(x, st.history, W(6), qkv, t <= 8);
            commit<1><<<S / 256, 256, 0, g_stream>>>(x, st.history, t);
            TRY(oktin_qwen4_gdn(qkv, a->decay + i * t * value_heads, a->beta + i * t * value_heads,
                                st.state, a->aux + i * t * q_width, t, 16, value_heads, 128, 128,
                                g_stream));
        }
    }
    gdn_gate<<<n * value_heads, 128, 0, g_stream>>>(a, W(7));
    if (w[10])
        TRY(block_project(a, a->tmp, w[10], a->y, n, H, q_width));
    else
        TRY(mm(h, a->tmp, W(8), a->y, n, q_width, H));
    add<<<n * S / 256, 256, 0, g_stream>>>(a);
    return cudaGetLastError();
}
extern "C" int oq_moe(Work *a, cublasHandle_t h, const void *const *w, int n) {
    TRY(mm(h, a->mix, W(0), a->tmp, n, H, experts));
    TRY(mm(h, a->mix, W(1), a->gate, n, H, 1));
    route<<<n, experts, 0, g_stream>>>(a);
    static const bool weight_only = getenv("OKTIN_Q4_WEIGHT_ONLY") != nullptr;
    bool grouped = false;
    if (!flash && w[6] && !weight_only && n >= 512) {
        int rc = oq_lt(w[5], w[6], a->tmp, a->mix, a->routes, a->probs, a->scratch.experts,
                       a->routed, n, g_stream);
        if (rc && rc != cudaErrorNotSupported)
            return rc;
        grouped = !rc;
    }
    if ((flash || !weight_only) && !grouped) {
        TRY(oq_experts(w[5], a->mix, a->routes, a->probs, a->input, a->scratch.experts, a->routed,
                       n, g_stream));
    } else if (weight_only && n >= 512 && oktin_nvfp4_has_prefill()) {
        TRY(oktin_nvfp4_moe_prefill_bf16(w[5], 256, a->mix, a->routes, a->probs, a->scratch.experts,
                                         a->routed, n, 8, H, 512, g_stream));
    } else if (weight_only) {
        widen<<<n * H / 256, 256, 0, g_stream>>>(a);
        TRY(oktin_nvfp4_moe_decode(w[5], 256, a->input, a->routes, a->probs, a->scratch.experts,
                                   a->routed, n, 8, H, 512, g_stream));
    }
    TRY(mm(h, a->mix, W(2), a->tmp, n, H, hidden_ff));
    TRY(mm(h, a->mix, W(3), a->tmp + n * hidden_ff, n, H, hidden_ff));
    static const bool fused = [] {
        const char *mode = getenv("OKTIN_Q4_FUSED_SHARED");
        return mode && mode[0] == '1' && mode[1] == 0;
    }();
    swiglu<<<n * hidden_ff / 128, 128, 0, g_stream>>>(a, n, fused);
    TRY(mm(h, a->tmp, W(4), a->y, n, hidden_ff, H));
    if (fused) {
        shared_residual<<<n * S / 256, 256, 0, g_stream>>>(a);
    } else {
        shared_add<<<n * H / 256, 256, 0, g_stream>>>(a);
        add<<<n * S / 256, 256, 0, g_stream>>>(a);
    }
    return cudaGetLastError();
}
namespace {
bool bf16_vocabulary() {
    static const bool enabled = [] {
        const char *mode = getenv("OKTIN_Q4_BF16_HEAD");
        return mode && mode[0] == '1' && mode[1] == 0;
    }();
    return enabled;
}
// Match the checkpoint's BF16 output projection before sampling. The
// reduction is still FP32, including all split-K partials.
__global__ void round_head(float *scores, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        scores[i] = __bfloat162float(__float2bfloat16_rn(scores[i]));
}
} // namespace
extern "C" int oq_logits(Work *a, const B *head, int n) {
    TRY(oktin_qwen4_logits(a->mix, head, a->logits, n, V, H, g_stream));
    if (bf16_vocabulary())
        round_head<<<(n * V + 255) / 256, 256, 0, g_stream>>>(a->logits, n * V);
    return cudaGetLastError();
}
extern "C" int oq_download(Work *a, int n, float *dst) {
    return cudaMemcpyAsync(dst, a->logits, size_t(n) * V * sizeof(float), cudaMemcpyDeviceToHost,
                           g_stream);
}
namespace {
__device__ float e4m3(uint8_t byte) {
    int u = byte & 127;
    float v = u < 8 ? u / 512.f : __uint_as_float((120u << 23) + (u << 20));
    return byte & 128 ? -v : v;
}
#ifdef OKTIN_FLASH_NEXT
extern "C" int oq38_lexical_stage(Work *a, const uint8_t *fp8, int n) {
    return cudaMemcpyAsync(a->lexical_input, fp8, size_t(n) * H, cudaMemcpyHostToDevice, g_stream);
}
__global__ void expand_lexical(Work *a, const float *scale) {
    int i = blockIdx.x * 256 + threadIdx.x;
    a->mix[i] = bf(e4m3(a->lexical_input[i]) * scale[0]);
}
#else
__global__ void lexical(Work *a, State *st, const int64_t *mult, const int64_t *sizes,
                        const int64_t *offsets, const uint8_t *const *table, const float *scale,
                        int begin, int pos, const int *dynamic_pos) {
    pos = dynamic_pos ? *dynamic_pos : pos;
    int t = blockIdx.x, head = blockIdx.y;
    const int *ids = a->ids + begin;
    uint64_t hash = uint64_t(mult[0]) * ids[t];
    bool visible = true;
    for (int k = 1; k <= 1 + head / 8; k++) {
        int id = t >= k ? ids[t - k] : (pos + t >= k ? st->prev[2 + t - k] : 248044);
        visible = visible && id != 248044;
        hash ^= uint64_t(mult[k]) * (visible ? id : 248044);
    }
    int64_t idx = int64_t(hash) % sizes[head];
    if (idx < 0)
        idx += sizes[head];
    idx += offsets[head];
    constexpr int shard = 1250028;
    uint8_t data = table[idx / shard][(idx % shard) * 128 + threadIdx.x];
    a->mix[(begin + t) * H + head * 128 + threadIdx.x] = bf(e4m3(data) * scale[0]);
}
__global__ void previous(Work *a, State *st, int start, int pos, int n, const int *dynamic_pos) {
    pos = dynamic_pos ? *dynamic_pos : pos;
    st->prev[0] = n > 1 ? a->ids[start + n - 2] : (pos ? st->prev[1] : 248044);
    st->prev[1] = a->ids[start + n - 1];
}
#endif
__global__ void lexical_gate(Work *a, int n) {
    int off = blockIdx.x * H + threadIdx.x;
    float dot = 0;
    for (int i = 0; i < H / 256; i++) {
        int j = off + 256 * i;
        dot += f(bf(f(a->norm[j]) * f(a->gate[j])));
    }
    // The reduction, division and square root each produce BF16 tensors in
    // the reference PLE path, so retain their separate rounding boundaries.
    dot = f(bf(sum(dot)));
    dot = f(bf(dot * rsqrtf(float(H))));
    const float magnitude = f(bf(fmaxf(fabsf(dot), 1.e-6f)));
    const float root = f(bf(sqrtf(magnitude)));
    const float signed_root = dot > 0.f ? root : dot < 0.f ? -root : 0.f;
    float gate = f(bf(sig(signed_root)));
    for (int i = 0; i < H / 256; i++) {
        int j = off + i * 256;
        a->aux[j] = bf(gate * f(a->tmp[n * S + blockIdx.x / 4 * H + j % H]));
    }
}
__global__ void lexical_add(Work *a) {
    int i = blockIdx.x * 256 + threadIdx.x;
    a->x[i] = bf(f(a->x[i]) + f(bf(f(a->aux[i]) + f(a->gate[i]))));
}
__device__ inline float norm_inv(float v) { return rsqrtf(sum(v * v) / blockDim.x + 1.e-6f); }
// kind: 0 = main Q/K, 1 = index query, 2 = compressed index key.
__device__ inline B rotate(float v, float peer, int col, int pos, int kind = 0) {
    if (col >= 64)
        return bf(v);
    const float frequency = __fdiv_rn(1.f, powf(1.e7f, float(col % 32) / 32.f));
    float phase = float(pos) * frequency;
    float c = f(bf(cosf(phase))), s = f(bf(sinf(phase)));
    float main = __fmul_rn(v, c), cross = __fmul_rn(peer, s);
    if (kind) {
        if (kind == 2 && col >= 32)
            main = f(bf(main));
        else
            cross = f(bf(cross));
    }
    return bf(__fadd_rn(main, col < 32 ? -cross : cross));
}
// First 64 features use split-half rotary embedding. The query gate
// occupies the second half of each 512-column query projection.
__global__ void attention_rows(Work *a, B *keys, B *values, B *raw, const B *qgain, const B *kgain,
                               int start, int pos, int n, const int *dynamic_pos) {
    pos = dynamic_pos ? *dynamic_pos : pos;
    int r = blockIdx.x + start, head = blockIdx.y, j = threadIdx.x;
    if (gridDim.y == 2)
        head += q_heads;
    bool query = head < q_heads;
    int offset = query ? r * q_proj + head * 512 : n * q_proj + r * 512 + (head - q_heads) * 256;
    const B *src = a->tmp + offset;
    float x = f(src[j]);
    float inv = norm_inv(x);
    B value = bf(x * inv * (1 + f((query ? qgain : kgain)[j])));
    __shared__ B norms[256];
    norms[j] = value;
    __syncthreads();
    int p = pos + blockIdx.x;
    B y = rotate(f(value), f(norms[j ^ 32]), j, p);
    if (query) {
        a->norm[r * q_width + head * 256 + j] = y;
    } else {
        int d = (head - q_heads) * 256 + j;
        keys[p * 512 + d] = y;
        values[p * 512 + d] = a->tmp[n * (q_proj + 512) + r * 512 + d];
        if (d < 128)
            raw[p * 128 + d] = a->tmp[n * (q_proj + 1024) + r * 640 + 512 + d];
    }
}
__global__ void index_rows(Work *a, B *raw, B *pool, const B *qgain, const B *kgain, int start,
                           int pos, int n, const int *dynamic_pos) {
    pos = dynamic_pos ? *dynamic_pos : pos;
    int r = blockIdx.x + start, j = threadIdx.x, p = pos + blockIdx.x, head = blockIdx.y;
    if (gridDim.y == 1)
        head = 4;
    bool key = head == 4;
    if (key && (p % 4) != 3)
        return;
    float x = 0;
    if (key) {
        for (int i = 0; i < 4; i++)
            x += f(raw[(p - 3 + i) * 128 + j]);
        x = f(bf(x * 0.25f));
    } else
        x = f(a->tmp[n * (q_proj + 1024) + r * 640 + head * 128 + j]);
    __shared__ B norms[128];
    const float inv = norm_inv(x);
    B v = bf(x * inv * (1.f + f((key ? kgain : qgain)[j])));
    norms[j] = v;
    __syncthreads();
    B y = rotate(f(v), f(norms[j ^ 32]), j, key ? p - 3 : p, key ? 2 : 1);
    if (key)
        pool[(p / 4) * 128 + j] = y;
    else
        a->aux[r * 512 + head * 128 + j] = y;
    if (!head && !j)
        a->complete[r] = (p + 1) / 4;
}
__global__ void expand_index(Work *a, int start, int pos, bool sparse, const int *dynamic_pos) {
    pos = dynamic_pos ? *dynamic_pos : pos;
    int t = blockIdx.x, r = start + t, done = (pos + t + 1) / 4;
    for (int i = threadIdx.x; i < 2051; i += blockDim.x) {
        int group = i / 4;
        if (sparse && i < 2048)
            group = int(a->chosen[r * 512 + group]);
        int src = i < 2048 ? 4 * group + i % 4 : 4 * done + i - 2048;
        bool ok = i < 2048 ? (group >= 0 && group < done) : src <= pos + t;
        a->rows[r * 2051 + i] = ok ? src : 0;
        a->valid[r * 2051 + i] = ok;
    }
}
__global__ void apply_gate(Work *a, int width, unsigned compact) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float g = sig(f(a->tmp[blockIdx.x * 512 + 256 + threadIdx.x]));
    bool fp32 = compact & (1u << (blockIdx.x / (q_heads * width)));
    a->gate[i] = bf(f(a->gate[i]) * (fp32 ? g : f(bf(g))));
}
} // namespace

extern "C" int oq_lexical(Work *a, cublasHandle_t h, const void *const *w, const Batch *b) {
    int t = b->width, n = t * b->count;
#ifdef OKTIN_FLASH_NEXT
    expand_lexical<<<n * H / 256, 256, 0, g_stream>>>(a, static_cast<const float *>(w[4]));
#else
    for (int i = 0; i < b->count; i++) {
        lexical<<<dim3(t, 16), 128, 0, g_stream>>>(
            a, b->states[i], static_cast<const int64_t *>(w[0]), static_cast<const int64_t *>(w[1]),
            static_cast<const int64_t *>(w[2]), static_cast<const uint8_t *const *>(w[3]),
            static_cast<const float *>(w[4]), i * t, b->starts[i],
            b->positions ? b->positions + i : nullptr);
        previous<<<1, 1, 0, g_stream>>>(a, b->states[i], i * t, b->starts[i], t,
                                        b->positions ? b->positions + i : nullptr);
    }
#endif
    TRY(mm(h, a->mix, W(5), a->tmp, n, H, S));
    TRY(mm(h, a->mix, W(6), a->tmp + n * S, n, H, H));
    // Keep K and V in separate contiguous matrices.
    normalize<false><<<n * 4, 256, 0, g_stream>>>(a->tmp, W(7), a->norm, S);
    normalize<false><<<n * 4, 256, 0, g_stream>>>(a->x, W(8), a->gate, S);
    lexical_gate<<<n * 4, 256, 0, g_stream>>>(a, n);
    normalize<false><<<n * 4, 256, 0, g_stream>>>(a->aux, W(9), a->norm, S);
    for (int i = 0; i < b->count; i++) {
        B *x = a->norm + i * t * S;
        B *hist = b->states[i]->lexical;
        conv<3><<<dim3(S / 256, t), 256, 0, g_stream>>>(x, hist, W(10), a->gate + i * t * S, false);
        commit<3><<<S / 256, 256, 0, g_stream>>>(x, hist, t);
    }
    lexical_add<<<n * S / 256, 256, 0, g_stream>>>(a);
    return cudaGetLastError();
}
extern "C" int oktin_qwen4_qsa_compact(const void *, const void *, const void *, const int64_t *,
                                       const uint8_t *, void *, int, int, int, cudaStream_t);
extern "C" int oq_attention(Work *a, cublasHandle_t h, const void *const *w, const Batch *b,
                            int layer, int kv_only) {
    int t = b->width, n = t * b->count, c = b->context;
    static const bool compact = [] {
        const char *mode = getenv("OKTIN_Q4_COMPACT_QSA");
        return mode && mode[0] == '1' && mode[1] == 0;
    }();
    unsigned compact_slots = 0;
    if (!kv_only && w[9] && n <= 8)
        TRY(oktin_qwen4_gemm_packed(a->mix, W(9), a->tmp, n, q_proj, H, g_stream));
    else if (!kv_only)
        TRY(mm(h, a->mix, W(0), a->tmp, n, H, q_proj));
    TRY(mm(h, a->mix, W(1), a->tmp + n * q_proj, n, H, 512));
    TRY(mm(h, a->mix, W(2), a->tmp + n * (q_proj + 512), n, H, 512));
    TRY(mm(h, a->mix, W(3), a->tmp + n * (q_proj + 1024), n, H, 640));
    for (int i = 0; i < b->count; i++) {
        int pos = b->starts[i], r = i * t;
        B *k = b->caches[i] + size_t(layer) * c * 1184;
        B *v = k + c * 512;
        B *raw = v + c * 512;
        B *pool = raw + c * 128;
        attention_rows<<<dim3(t, kv_only ? 2 : q_heads + 2), 256, 0, g_stream>>>(
            a, k, v, raw, W(4), W(5), r, pos, n, b->positions ? b->positions + i : nullptr);
        index_rows<<<dim3(t, kv_only ? 1 : 5), 128, 0, g_stream>>>(
            a, raw, pool, W(6), W(7), r, pos, n, b->positions ? b->positions + i : nullptr);
        if (kv_only)
            continue;
        bool sparse = pos + t > 2048;
        if (sparse) {
            int groups = (pos + t) / 4;
            if (b->positions)
                // Graph keys use the same per-slot bound. KV allocations are
                // initialized on load, and the final pool has c / 4 rows.
                groups = min((groups + 255) / 256 * 256, c / 4);
            TRY(oktin_qwen4_index_topk(a->aux + r * 512, pool, a->complete + r,
                                       a->scratch.candidates, a->chosen + r * 512, t, groups,
                                       g_stream, a->spill));
        }
        expand_index<<<t, 256, 0, g_stream>>>(a, r, pos, sparse,
                                              b->positions ? b->positions + i : nullptr);
        int rc = cudaErrorNotSupported;
        if (compact && sparse && t >= 512) {
            rc = oktin_qwen4_qsa_compact(a->norm + r * q_width, k, v, a->rows + r * 2051,
                                         a->valid + r * 2051, a->gate + r * q_width,
                                         t, c, q_heads / 2, g_stream);
            if (!rc)
                compact_slots |= 1u << i;
        }
        if (rc == cudaErrorNotSupported)
            rc = oktin_qwen4_qsa_fused_mode(a->norm + r * q_width, k, v, a->rows + r * 2051,
                                            a->valid + r * 2051, a->gate + r * q_width, t, c,
                                            sparse ? int(t <= 8) : -1, q_heads / 2, g_stream);
        if (rc)
            return rc;
    }
    if (kv_only)
        return cudaGetLastError();
    apply_gate<<<n * q_heads, 256, 0, g_stream>>>(a, t, compact_slots);
    TRY(mm(h, a->gate, W(8), a->y, n, q_width, H));
    add<<<n * S / 256, 256, 0, g_stream>>>(a);
    return cudaGetLastError();
}

// Keep greedy decode on the GPU. Propagate nonfinite rows and resolve
// equal logits by the lowest vocabulary index, as on the CPU.
namespace {
struct Choice {
    float value;
    unsigned id;
};
__device__ Choice best(Choice a, Choice b) {
    if (!isfinite(a.value))
        return a;
    if (!isfinite(b.value))
        return b;
    return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
}
template <bool Final> __global__ void select_token(Work *a) {
    constexpr unsigned partitions = 128;
    __shared__ Choice candidates[256];
    const unsigned row = blockIdx.y, lane = threadIdx.x;
    const auto *scores = a->logits + row * V;
    auto *partial = reinterpret_cast<Choice *>(a->scratch.experts) + row * partitions;
    Choice b = {-3.402823466e38f, ~0u};
    if constexpr (Final) {
        if (lane < partitions)
            b = partial[lane];
    } else {
        for (unsigned i = blockIdx.x * 256 + lane; i < V; i += 256 * partitions)
            b = best(b, {scores[i], i});
    }
    candidates[lane] = b;
    for (unsigned step = 128; step; step /= 2) {
        __syncthreads();
        if (lane < step)
            candidates[lane] = best(candidates[lane], candidates[lane + step]);
    }
    if (!lane) {
        if constexpr (Final)
            a->ids[row] = isfinite(candidates[0].value) ? int(candidates[0].id) : -1;
        else
            partial[blockIdx.x] = candidates[0];
    }
}
} // namespace
extern "C" int oq_argmax(Work *a, int n, unsigned *dst) {
    select_token<false><<<dim3(128, n), 256, 0, g_stream>>>(a);
    select_token<true><<<dim3(1, n), 256, 0, g_stream>>>(a);
    TRY(cudaGetLastError());
    return cudaMemcpyAsync(dst, a->ids, n * sizeof(unsigned), cudaMemcpyDeviceToHost, g_stream);
}
#ifndef OKTIN_FLASH_NEXT
// Greedy decoding only. INT8 screens 16-row tiles, then the ordinary
// vocabulary GEMM recomputes every possible winner from BF16 weights.
namespace {
struct Screen {
    signed char w[V * H];
    float scale[V], norm[V], error[V];
};
struct Query {
    signed char x[4 * H];
    float scale[4], norm[4], error[4];
    B scores[4 * V];
    float lower[4];
    uint8_t active[V / 16];
};
static_assert(sizeof(Query) <= sizeof(Work::scratch));

template <bool Max> __device__ float fold(float x) {
    __shared__ float buf[256];
    const unsigned i = threadIdx.x;
    buf[i] = x;
    __syncthreads();
    for (int step = 128; step; step >>= 1) {
        if (i < step)
            buf[i] = Max ? fmaxf(buf[i], buf[i + step]) : buf[i] + buf[i + step];
        __syncthreads();
    }
    float result = buf[0];
    __syncthreads();
    return result;
}
__global__ void quant_rows(const B *src, signed char *dst, float *s, float *norm, float *err) {
    int r = blockIdx.x;
    float peak = 0.f, v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = f(src[r * H + j * 256 + threadIdx.x]);
        peak = fmaxf(peak, fabsf(v[j]));
    }
    float scale = fmaxf(1e-8f, fold<true>(peak)) / 127.f;
    float x = 0.f, e = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int q = __float2int_rn(v[j] / scale);
        dst[r * H + j * 256 + threadIdx.x] = q;
        x += v[j] * v[j];
        float residual = v[j] - q * scale;
        e += residual * residual;
    }
    x = sqrtf(fold<false>(x));
    e = sqrtf(fold<false>(e));
    if (!threadIdx.x) {
        s[r] = scale;
        norm[r] = x <= 1.e6f ? x : CUDART_INF_F;
        err[r] = e;
    }
}
__global__ void lower_bound_score(Query *q, const Screen *w, const B *head, const B *inputs) {
    int r = blockIdx.x;
    float peak = -CUDART_INF_F;
    int id = 0;
    for (int i = threadIdx.x; i < V; i += 256) {
        float v = f(q->scores[r * V + i]);
        if (v > peak) {
            peak = v;
            id = i;
        }
    }
    float top = fold<true>(peak);
    __shared__ int winner;
    if (!threadIdx.x)
        winner = V;
    __syncthreads();
    if (peak == top)
        atomicMin(&winner, id);
    __syncthreads();
    id = min(winner, V - 1);
    float value = 0.f;
    for (int j = threadIdx.x; j < H; j += 256)
        value += f(inputs[r * H + j]) * f(head[id * H + j]);
    value = fold<false>(value);
    if (!threadIdx.x)
        q->lower[r] = value - 0.001f * q->norm[r] * w->norm[id] - 1e-8f;
}
__global__ void mark_tiles(Query *q, const Screen *w, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    bool keep = false;
    if (i < V) {
        for (int r = 0; r < n; r++) {
            // Cauchy-Schwarz bounds the two quantization errors. The slack
            // covers FP32 reductions and rounding the INT8 estimate to BF16.
            float x = q->norm[r], e = q->error[r], v = f(q->scores[r * V + i]);
            float radius = 1.02f * ((e + 0.001f * x) * w->norm[i] + (x + e) * w->error[i]) +
                           0.01f * fabsf(v) + 1e-8f;
            keep |= !(v + radius < q->lower[r]);
        }
    }
    unsigned votes = __ballot_sync(0xffffffff, keep);
    if (i < V && !(i % 16))
        q->active[i / 16] = (votes >> (i % 32)) & 65535u ? 1 : 0;
}
} // namespace
extern "C" int oktin_qwen4_draft_scores(const void *, const float *, const void *, const float *,
                                        void *, int, int, void *);
extern "C" int oktin_qwen4_screened(const void *, const void *, const uint8_t *, void *, int, int,
                                    int, void *);
extern "C" size_t oq_screen_size() { return sizeof(Screen); }
extern "C" int oq_pack_head(Screen *w, const B *head) {
    quant_rows<<<V, 256>>>(head, w->w, w->scale, w->norm, w->error);
    TRY(cudaGetLastError());
    return cudaStreamSynchronize(nullptr);
}
extern "C" int oq_greedy_head(Work *a, const Screen *w, const B *head, int n) {
    // A BF16 tie may include a tile excluded by FP32 screening.
    if (bf16_vocabulary())
        return oq_logits(a, head, n);
    auto *q = reinterpret_cast<Query *>(&a->scratch);
    quant_rows<<<n, 256, 0, g_stream>>>(a->mix, q->x, q->scale, q->norm, q->error);
    TRY(oktin_qwen4_draft_scores(q->x, q->scale, w->w, w->scale, q->scores, n, V, g_stream));
    lower_bound_score<<<n, 256, 0, g_stream>>>(q, w, head, a->mix);
    mark_tiles<<<(V + 255) / 256, 256, 0, g_stream>>>(q, w, n);
    return oktin_qwen4_screened(a->mix, head, q->active, a->logits, n, V, 1, g_stream);
}

#endif
