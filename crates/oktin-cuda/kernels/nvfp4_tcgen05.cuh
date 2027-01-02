// Blackwell SM110a, CUDA 13.2+. W4A16 grouped experts, FP32 accumulation.
// Each 16-weight group shares one E4M3FN scale. E2M1 * E4M3FN is exact
// in BF16. Keep the tensor scale in FP32 until the projection is complete.
__device__ __forceinline__ uint32_t smem(const void *p) {
    return uint32_t(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint64_t kmajor(const uint4 *tile, unsigned rows) {
    // Unswizzled 16-byte vectors in [K/8][rows][8]. Leading stride is
    // rows vectors, the stride between groups of eight rows is 128 bytes.
    return (smem(tile) >> 4) | (uint64_t(rows) << 16) | (8ull << 32) | (1ull << 46);
}

__device__ __forceinline__ uint4 unpack8(unsigned x, unsigned scale) {
    return make_uint4(pair4(x, scale), pair4(x >> 8, scale),
                      pair4(x >> 16, scale), pair4(x >> 24, scale));
}

__device__ __forceinline__ uint4 cast8(const float4 *x) {
    float4 a = x[0], b = x[1];
    return make_uint4(bf_pair(a.x, a.y), bf_pair(a.z, a.w), bf_pair(b.x, b.y), bf_pair(b.z, b.w));
}

__device__ __forceinline__ void wait_mma(unsigned bar, unsigned phase) {
    unsigned done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; "
                     "selp.u32 %0,1,0,p; }" : "=r"(done) : "r"(bar), "r"(phase) : "memory");
    } while (!done);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void publish(unsigned ready) {
    // All lanes must finish writing before one lane signals for the warp.
    __syncwarp();
    if ((threadIdx.x & 31) == 0)
        asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(ready) : "memory");
}

// Each CTA owns all K for 128 output channels and up to 8 routes of one expert.
// Gate/up are paired in the two halves of each warp.
template <bool Gate>
__global__ void tc_projection(Batch p, const Plan *plan, float *down) {
    constexpr int K = Gate ? 2048 : 512;
    const int item = blockIdx.y;
    if (item >= plan->n) return;
    const int id = plan->expert[item], count = plan->count[item];
    const Expert &e = p.experts[id];
    const int tid = threadIdx.x, row = tid & 127, sub = tid >> 7;
    const Matrix m = Gate ? (row & 16 ? e.up : e.gate) : e.down;
    const int oc = Gate ? blockIdx.x * 64 + (row / 32) * 16 + (row & 15)
                        : blockIdx.x * 128 + row;
    // Three 64-column weight tiles fit below the accumulator at column 224.
    // 16 producer warps feed tensor memory, two feed shared memory, one issues MMA.
    constexpr int stages = 3, tiles = K / 128, acc = 224;
    __shared__ uint4 activations[stages][16 * 8];
    __shared__ unsigned base;
    __shared__ uint64_t consumed[stages], ready[stages];
    if (tid < stages)
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1; mbarrier.init.shared::cta.b64 [%1],18; "
                     "fence.mbarrier_init.release.cluster;"
                     :: "r"(smem(consumed + tid)), "r"(smem(ready + tid)) : "memory");
    if (tid < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],256; "
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(smem(&base)) : "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tb = base;
    if (tid < 512) {
        // Weights and scales use [out/64][K/16][64] at load time. Prefetch
        // four adjacent k64 stripes, then publish two complete k128 tiles.
        const auto *w = reinterpret_cast<const uint2 *>(m.weight);
        const int group = ((oc / 64) * (K / 16) + sub) * 64 + (oc & 63);
#pragma unroll 1
        for (int k = 0; k < tiles; k += 2) {
            uint2 v[4];
            uint8_t sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int index = group + (2 * k + j) * 256;
                v[j] = __ldg(w + index);
                sc[j] = __ldg(m.scales + index);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int slot = (k + j) % stages;
                if (k + j >= stages)
                    wait_mma(smem(consumed + slot), ((k + j) / stages - 1) & 1);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const unsigned scale = scale_pair(sc[2 * j + r]);
                    const uint4 lo = unpack8(v[2 * j + r].x, scale);
                    const uint4 hi = unpack8(v[2 * j + r].y, scale);
                    const unsigned dst = tb + slot * 64 + r * 32 + sub * 8 + ((row / 32) << 21);
                    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"
                                 :: "r"(dst), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w) : "memory");
                }
                asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
                publish(smem(ready + slot));
            }
        }
    } else if (tid < 576) {
        const int n = (tid - 512) >> 3;
        const int src = n < count ? plan->routes[item][n] : 0;
        const float *input = Gate ? p.x + (src / 8) * K : p.scratch + src * K;
#pragma unroll 4
        for (int k = 0; k < tiles; ++k) {
            const int slot = k % stages;
            uint4 v[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int i = k * 128 + j * 64 + (tid & 7) * 8;
                v[j] = n < count ? cast8(reinterpret_cast<const float4 *>(input + i))
                                 : make_uint4(0, 0, 0, 0);
            }
            if (k >= stages) wait_mma(smem(consumed + slot), (k / stages - 1) & 1);
            activations[slot][(tid & 7) * 8 + n] = v[0];
            activations[slot][64 + (tid & 7) * 8 + n] = v[1];
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            publish(smem(ready + slot));
        }
    } else if (tid == 576) {
        // M128 N8 K16, FP32 D, BF16 A/B, both K-major. One thread
        // issues every MMA in order. Only the first one clears D.
        constexpr unsigned desc = (8u << 24) | (1u << 17) | (1u << 10) | (1u << 7) | (1u << 4);
#pragma unroll 1
        for (int k = 0; k < tiles; ++k) {
            const int slot = k % stages;
            const uint64_t db = kmajor(activations[slot], 8);
            wait_mma(smem(ready + slot), (k / stages) & 1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                asm volatile("{ .reg .pred add; setp.ne.u32 add,%4,0; "
                             "tcgen05.mma.cta_group::1.kind::f16 [%0],[%1],%2,%3,add; }"
                             :: "r"(tb + acc), "r"(tb + slot * 64 + j * 8), "l"(db + j * 16),
                                "r"(desc), "r"(k * 8 + j) : "memory");
            }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                         :: "r"(smem(consumed + slot)) : "memory");
        }
    }
    wait_mma(smem(consumed + (tiles - 1) % stages), ((tiles - 1) / stages) & 1);
    if (tid < 128) {
        float v[8];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8]; "
                     "tcgen05.wait::ld.sync.aligned;"
                     : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                       "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
                     : "r"(tb + acc + ((tid / 32) << 21)) : "memory");
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= count) break;
            const int r = plan->routes[item][j];
            if constexpr (Gate) {
                const float g = v[j] * e.gate.scale2;
                const float u = __shfl_xor_sync(0xffffffff, v[j], 16) * e.up.scale2;
                if (!(tid & 16)) {
                    const int col = blockIdx.x * 64 + (tid / 32) * 16 + (tid & 15);
                    p.scratch[r * 512 + col] = (g / (1.f + expf(-g))) * u;
                }
            } else {
                down[r * 2048 + blockIdx.x * 128 + tid] = v[j] * e.down.scale2;
            }
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
    if (tid < 32)
        asm volatile("tcgen05.fence::after_thread_sync; "
                     "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,256;" :: "r"(tb) : "memory");
}

int tc_moe(Batch p, int tokens, cudaStream_t s, const Plan *plan, float *down) {
    tc_projection<true><<<dim3(8, 8 * tokens), 608, 0, s>>>(p, plan, down);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return int(err);
    tc_projection<false><<<dim3(16, 8 * tokens), 608, 0, s>>>(p, plan, down);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return int(err);
    sum_routes<<<dim3(8, tokens), 256, 0, s>>>(p, down);
    return int(cudaGetLastError());
}
