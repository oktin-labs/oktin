// Qwen4 sparse index prefill. Keep all four trained index heads and all
// candidates. Fuse dot products and head reduction into one FP32 score per
// (query, block). The optional second path masks and selects in the same CTA.
#include <cuda_runtime.h>
#include <stdint.h>

namespace oktin_qsa_index {
constexpr int heads = 4;
constexpr int chunks = 128 / 8;  // 16-byte chunks per BF16 row
constexpr int queries = 16;
constexpr int blocks = 128;
constexpr int threads = 256;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ int slot(int row, int chunk) {
    return row * chunks + (chunk ^ (row & 7));
}

template <int Rows, int Threads = threads>
__device__ __forceinline__ void stage(uint4 *smem, const uint4 *input, int start, int count) {
    // All threads participate even in the final, partially covered tile.
    // Repeated rows are padding only. Their scores never reach global memory.
    const int tid = threadIdx.x % Threads;
    const int chunk = tid % chunks;
#pragma unroll
    for (int i = 0; i < Rows; i += Threads / chunks) {
        const int row = i + tid / chunks;
        const int src = start + row < count ? start + row : 0;
        const unsigned addr = __cvta_generic_to_shared(smem + slot(row, chunk));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(addr), "l"(input + src * chunks + chunk) : "memory");
    }
}

__device__ __forceinline__ uint4 load_tile(const uint4 *ptr) {
    uint4 a;
    const unsigned addr = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr) : "memory");
    return a;
}

__device__ __forceinline__ void dot(float4 &c, uint4 a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// A pair of lanes owns two blocks of one query. Even lanes have heads
// 0/1, odd lanes 2/3. Exchange the last two terms of the first block and
// the partial sum of the second, retaining head order in both reductions.
__device__ __forceinline__ float combine(float4 c, bool second) {
    const float a = fmaxf(c.x, 0.0f), b = fmaxf(c.y, 0.0f);
    const float d = fmaxf(c.z, 0.0f), e = fmaxf(c.w, 0.0f);
    const float other = __shfl_xor_sync(0xffffffff, second ? a : __fadd_rn(d, e), 1);
    const float last = __shfl_xor_sync(0xffffffff, b, 1);
    const float first = second ? other : __fadd_rn(a, b);
    return __fadd_rn(__fadd_rn(first, second ? d : other), second ? e : last);
}

__device__ __forceinline__ void tile(const uint4 *keys, const uint4 *query,
                                    int key_row, int q_row, float4 sums[2][4]) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int c = 0; c < chunks; c += 2) {
        uint4 a[2], b[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            // A packs two groups of eight keys for each half of K=16.
            // B packs both halves for eight query heads before the next eight.
            const int ar = key_row + i * 16 + lane % 16;
            const int br = q_row + i * 16 + lane % 8 + (lane / 16) * 8;
            a[i] = load_tile(keys + slot(ar, c + lane / 16));
            b[i] = load_tile(query + slot(br, c + (lane / 8) % 2));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                dot(sums[i][2 * j], a[i], b[j].x, b[j].y);
                dot(sums[i][2 * j + 1], a[i], b[j].z, b[j].w);
            }
        }
    }
}
#endif

// One CTA scores 16 queries against 128 keys. Each warp covers 32 keys
// and 32 query heads, accumulating all 128 channels without split-K.
__global__ void score(const uint4 *__restrict__ q, const uint4 *__restrict__ pool,
                      float *__restrict__ scores, int n, int m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 keys[blocks * chunks];
    __shared__ uint4 query[queries * heads * chunks];
    const int q0 = blockIdx.x * queries, k0 = blockIdx.y * blocks;
    stage<blocks>(keys, pool, k0, m);
    stage<queries * heads>(query, q, q0 * heads, n * heads);
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int key_row = (warp % 4) * 32, q_row = (warp / 4) * 32;
    float4 sums[2][4] = {};
    tile(keys, query, key_row, q_row, sums);

    // One warp writes two contiguous 16-score spans per MMA fragment.
    const bool second = lane & 1;
    const int key = k0 + key_row + lane / 4 + 8 * int(second);
    const int row = q0 + q_row / heads + (lane % 4) / 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float result = combine(sums[i][j], second);
            const int token = row + 2 * j, col = key + 16 * i;
            if (token < n && col < m) scores[token * m + col] = result;
        }
    }
#endif
}

// Fused indexer and top-k: Ziqi Yin et al., LiteTopK (https://arxiv.org/abs/2607.11976).
// Radix selection: Yifei Li et al., RadiK (https://arxiv.org/abs/2501.14336).
// A segment returns 512 winners in original key order. A discarded entry
// already loses to 512 entries in that segment alone, including the lower-ID
// tie break, so it cannot be part of the global top 512.
constexpr int keep = 512;
constexpr int segment = 4096;
constexpr int max_groups = 65536;
constexpr int warps = threads / 32;
constexpr int stride = segment + 16;  // separate the two MMA rows' shared banks
constexpr int key_vectors = warps * 32 * chunks;
constexpr int stage_vectors = key_vectors + warps * heads * chunks;
constexpr int select_bytes = stage_vectors * sizeof(uint4) + warps * stride * sizeof(unsigned);
static_assert(stage_vectors * sizeof(uint4) >= warps * 256 * sizeof(unsigned));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// One warp per query. Descend the exact FP32 radix, retaining the number
// of ties needed in the last bucket. Counts are warp-private. The first
// byte often has only a few distinct values, including the causal mask.
__device__ __forceinline__ unsigned threshold(const unsigned *keys, int count,
                                              unsigned *hist, int &ties) {
    const int lane = threadIdx.x % 32;
    unsigned prefix = 0, mask = 0;
    ties = keep;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int i = lane; i < 256; i += 32) hist[i] = 0;
        __syncwarp();
        for (int i = lane; i < count; i += 32) {
            const unsigned key = keys[i];
            const bool match = (key & mask) == prefix;
            const unsigned digit = (key >> shift) & 255;
            const unsigned peers = __match_any_sync(0xffffffff, match ? digit : 256u);
            if (match && lane == __ffs(peers) - 1) atomicAdd(hist + digit, __popc(peers));
        }
        __syncwarp();

        // Scan from the largest digit. All lanes choose the same bucket.
        for (int end = 255; end >= 0; end -= 32) {
            const int bin = end - lane;
            const int hits = hist[bin];
            int inclusive = hits;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const int earlier = __shfl_up_sync(0xffffffff, inclusive, d);
                if (lane >= d) inclusive += earlier;
            }
            const unsigned found = __ballot_sync(0xffffffff, inclusive >= ties);
            if (found) {
                const int first = __ffs(found) - 1;
                prefix |= unsigned(end - first) << shift;
                ties -= __shfl_sync(0xffffffff, inclusive - hits, first);
                break;
            }
            ties -= __shfl_sync(0xffffffff, inclusive, 31);
        }
        mask |= 255u << shift;
        __syncwarp();
    }
    return prefix;
}

// A local list must stay in source order, including ties. Only the final
// output uses CUDA torch.topk(sorted=False) gather order: greater scores by
// ascending ID, then the earliest ties by ascending ID.
template <bool Local>
__device__ __forceinline__ void select_row(const unsigned *keys, int count,
                                          unsigned *hist, int start, uint2 *candidates,
                                          int64_t *out) {
    const int lane = threadIdx.x % 32;
    int ties;
    const unsigned cutoff = threshold(keys, count, hist, ties);
    const unsigned lower = (1u << lane) - 1;
    int written = 0, equal = 0;
    for (int i = lane; i < count; i += 32) {
        const unsigned key = keys[i];
        const unsigned same = __ballot_sync(0xffffffff, key == cutoff);
        const int eq = equal + __popc(same & lower);
        const bool take_tie = key == cutoff && eq < ties;
        const bool take = key > cutoff || (Local && take_tie);
        const unsigned members = __ballot_sync(0xffffffff, take);
        const int rank = written + __popc(members & lower);
        if constexpr (Local) {
            if (take) candidates[rank] = make_uint2(key, start + i);
        } else if (take || take_tie) {
            out[take ? rank : keep - ties + eq] = candidates ? candidates[i].y : i;
        }
        written += __popc(members);
        equal += __popc(same);
    }
}
#endif

// Eight queries share each BF16 key load. Each warp computes a 32-key
// stripe for all eight, using the same MMA and ordered four-head reduction
// as score(). Reuse staging storage for the selection histograms.
__global__ void index_select(const uint4 *__restrict__ q, const uint4 *__restrict__ pool,
                             const int64_t *__restrict__ complete, uint2 *candidates,
                             int64_t *__restrict__ out, int n, int m, unsigned *spill) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint4 arena[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int q0 = blockIdx.x * warps, start = blockIdx.y * segment;
    const int count = min(segment, m - start);
    const int padded = max(keep, (count + 31) & ~31);
    uint4 *keys = arena + warp * 32 * chunks;
    uint4 *query = arena + key_vectors;
    unsigned *table = spill ? spill + (blockIdx.x * gridDim.y + blockIdx.y) * warps * stride
                            : reinterpret_cast<unsigned *>(arena + stage_vectors);
    stage<warps * heads>(query, q, q0 * heads, n * heads);
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    const int row = (lane % 4) / 2;
    const bool second = lane & 1;
    const int col = lane / 4 + 8 * int(second);
    int64_t limit[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int token = q0 + row + 2 * j;
        limit[j] = token < n ? complete[token] : 0;
    }
    for (int k = warp * 32; k < padded; k += warps * 32) {
        stage<32, 32>(keys, pool, start + k, m);
        asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        float4 sums[2][4] = {};
        tile(keys, query, 0, 0, sums);
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int c = k + col + 16 * i;
                const float value = combine(sums[i][j], second);
                // ReLU scores are nonnegative. Reserve 0 for padding and
                // 1 for masked groups (-inf), below even valid zero scores.
                const unsigned key = __float_as_uint(value) + 2u;
                table[(row + 2 * j) * stride + c] =
                    c >= count ? 0u : start + c >= limit[j] ? 1u : key;
            }
        }
    }

    __syncthreads();
    const int token = q0 + warp;
    if (token >= n) return;
    unsigned *hist = reinterpret_cast<unsigned *>(arena) + warp * 256;
    const unsigned *scores = table + warp * stride;
    if (gridDim.y == 1) {
        select_row<false>(scores, padded, hist, 0, nullptr, out + token * keep);
    } else {
        uint2 *dst = candidates + (token * gridDim.y + blockIdx.y) * keep;
        select_row<true>(scores, padded, hist, start, dst, nullptr);
    }
#endif
}

__global__ void merge(uint2 *candidates, int64_t *out, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ unsigned keys[];
    __shared__ unsigned hist[256];
    candidates += blockIdx.x * count;
    for (int i = threadIdx.x; i < count; i += 32) keys[i] = candidates[i].x;
    __syncwarp();
    select_row<false>(keys, count, hist, 0, candidates, out + blockIdx.x * keep);
#endif
}
}  // namespace oktin_qsa_index

// Contiguous BF16 q[n,4,128], pool[m,128] and disjoint FP32 scores[n,m].
// The stream owner retains all three buffers until the kernel completes.
extern "C" int oktin_qwen4_index(const void *q, const void *pool, float *scores,
                                 int n, int m, cudaStream_t stream) {
    if (!q || !pool || !scores || n < 32 || n > 4096 || m < 1 || m > 262144 ||
        ((uintptr_t(q) | uintptr_t(pool)) & 15) || (uintptr_t(scores) & 3))
        return cudaErrorInvalidValue;
    cudaFuncAttributes attr{};
    cudaError_t rc = cudaFuncGetAttributes(&attr, oktin_qsa_index::score);
    if (rc != cudaSuccess) return rc;
    if (attr.ptxVersion < 80) return cudaErrorNotSupported;

    constexpr int nq = oktin_qsa_index::queries, nk = oktin_qsa_index::blocks;
    const dim3 grid((n + nq - 1) / nq, (m + nk - 1) / nk);
    oktin_qsa_index::score<<<grid, oktin_qsa_index::threads, 0, stream>>>(
        static_cast<const uint4 *>(q), static_cast<const uint4 *>(pool), scores, n, m);
    return cudaGetLastError();
}

// q[n,4,128], pool[m,128] BF16. complete[n] and out[n,512] int64.
// For m > 4096, scratch holds n * ceil(m/4096) * 512 (score, ID) pairs.
// All pointers are disjoint and must stay live through stream completion.
extern "C" int oktin_qwen4_index_topk(const void *q, const void *pool, const int64_t *complete,
                                      void *scratch, int64_t *out, int n, int m, cudaStream_t stream, unsigned *spill) {
    using namespace oktin_qsa_index;
    if (!q || !pool || !complete || !out || n < 1 || n > 4096 ||
        m < keep || m > max_groups || (m > segment && !scratch) ||
        ((uintptr_t(q) | uintptr_t(pool)) & 15) ||
        ((uintptr_t(complete) | uintptr_t(scratch) | uintptr_t(out)) & 7))
        return cudaErrorInvalidValue;

    cudaFuncAttributes attr{};
    cudaError_t rc = cudaFuncGetAttributes(&attr, index_select);
    if (rc != cudaSuccess) return rc;
    if (attr.ptxVersion < 80) return cudaErrorNotSupported;
    int device, limit;
    if ((rc = cudaGetDevice(&device)) != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (rc != cudaSuccess) return rc;
    const bool small = limit < select_bytes + int(attr.sharedSizeBytes);
    const int bytes = small ? stage_vectors * sizeof(uint4) : select_bytes;
    if (small && !spill) return cudaErrorInvalidValue;
    if (attr.maxDynamicSharedSizeBytes < bytes) {
        rc = cudaFuncSetAttribute(index_select, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (rc != cudaSuccess) return rc;
    }
    const int parts = (m + segment - 1) / segment;
    auto *candidates = static_cast<uint2 *>(scratch);
    // On smaller SMs stage the same scores in a bounded global slab.
    // Selection and tie breaking do not depend on the storage location.
    const int slab = small ? 128 : n;
    for (int base = 0; base < n; base += slab) {
        const int rows = min(n - base, slab);
        const dim3 grid((rows + warps - 1) / warps, parts);
        index_select<<<grid, threads, bytes, stream>>>(
            static_cast<const uint4 *>(q) + base * heads * chunks, static_cast<const uint4 *>(pool),
            complete + base, candidates, out + base * keep, rows, m, small ? spill : nullptr);
        if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
        if (parts > 1) {
            const int count = parts * keep;
            merge<<<rows, 32, count * sizeof(unsigned), stream>>>(candidates, out + base * keep, count);
            if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
        }
    }
    return cudaSuccess;
}
