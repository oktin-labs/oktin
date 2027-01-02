// Blackwell prefill for row-major Qwen4 2048/512/top-8 experts.
// Use -DOKTIN_NVFP4_PREFILL_MMA with CUDA 13.0+. Keep the row-major
// descriptor ABI. Reuse shared weights across 16 or 32 routes.
template <int Routes>
struct MmaPlan {
    int count;
    struct Group {
        int expert, size;
        int routes[Routes];
    } groups[(4096 * 8 + 256 * (Routes - 1)) / Routes];
};
static_assert(sizeof(MmaPlan<16>) <= 512 * 2048 * sizeof(float));
static_assert(sizeof(MmaPlan<32>) <= 512 * 2048 * sizeof(float));

// One shared histogram for all routes. The output is free until sum_routes.
// Ordering the groups differently never changes an individual dot product or
// the final summation order. An invalid expert has no group and no stores.
template <int Routes>
__global__ void plan_mma(Batch p, int routes, MmaPlan<Routes> *plan) {
    __shared__ int hist[256], pos[256], start[256], n;
    const int t = threadIdx.x;
    hist[t] = pos[t] = 0;
    if (!t) n = 0;
    __syncthreads();
    for (int r = t; r < routes; r += 256) {
        const int id = p.ids[r];
        if (unsigned(id) < unsigned(p.count)) atomicAdd(hist + id, 1);
    }
    __syncthreads();
    if (hist[t]) start[t] = atomicAdd(&n, (hist[t] + Routes - 1) / Routes);
    __syncthreads();
    if (!t) plan->count = n;
    for (int r = t; r < routes; r += 256) {
        const int id = p.ids[r];
        if (unsigned(id) >= unsigned(p.count)) continue;
        const int rank = atomicAdd(pos + id, 1);
        auto &g = plan->groups[start[id] + rank / Routes];
        if (!(rank % Routes)) {
            g.expert = id;
            g.size = min(hist[id] - rank, Routes);
        }
        g.routes[rank % Routes] = r;
    }
}

__device__ __forceinline__ void prefill_dot(float4 &v, unsigned a, unsigned b,
                                            unsigned c, unsigned d, unsigned x, unsigned y) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(v.x), "+f"(v.y), "+f"(v.z), "+f"(v.w)
                 : "r"(a), "r"(b), "r"(c), "r"(d), "r"(x), "r"(y));
}

// Four lanes visit four adjacent 16-value scale blocks. Both operands use
// the same permutation within the 64 columns. E2M1 * E4M3FN is exact in
// BF16. The per-matrix scale stays in FP32 until all K have accumulated.
template <bool Gate, int Routes, bool Direct = false, bool A4 = false>
__global__ void mma_projection(Batch p, const MmaPlan<Routes> *plan, float *down,
                               const uint4 *bf16_input) {
    static_assert(Gate || !Direct || A4);
    constexpr int K = Gate ? 2048 : 512;
    const int item = blockIdx.y;
    if (item >= plan->count) return;
    const auto &g = plan->groups[item];
    const Expert &e = p.experts[g.expert];
    const int t = threadIdx.x, lane = t & 31;
    const int row = (blockIdx.x * 8 + t / 32) * (Gate ? 8 : 16) + lane / 4;
    const Matrix &a = Gate ? e.gate : e.down;
    const Matrix &b = Gate ? e.up : e.down;
    const int first = row * (K / 16) + lane % 4;
    const int second = first + (Gate ? 0 : 8 * (K / 16));

    // Each CTA stages 256 input columns. XOR the low row bits with
    // the 64-column slice so both stores and reads use all 32 banks.
    static_assert(Routes == 16 || Routes == 32 || (Routes == 64 && A4));
    constexpr int stride = Routes * 4, fragments = Routes / 8;
    __shared__ unsigned x[Direct ? 8 : 16][4 * stride];
    const int group = t % 16, stripe = group / 4;
    float4 hi[fragments] = {}, lo[fragments] = {};
#pragma unroll 1
    for (int base = 0; base < K; base += 256) {
        unsigned residue = 0;
#pragma unroll
        for (int part = 0; part < Routes / 16; ++part) {
            const int slot = t / 16 + 16 * part;
            const int src = g.routes[slot < g.size ? slot : 0];
            const int dest = stripe * stride + (slot ^ (2 * stripe)) * 4 + group % 4;
            if constexpr (Direct) {
                // A BF16 input has no rounding residual. Stage its 16 columns
                // in two vector loads without a widened global or shared tile.
                const int start = ((Gate ? src / 8 : src) * K + base + group * 16) / 8;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint4 v = bf16_input[start + j];
                    x[4*j][dest] = v.x;
                    x[4*j+1][dest] = v.y;
                    x[4*j+2][dest] = v.z;
                    x[4*j+3][dest] = v.w;
                }
                continue;
            }
            const float *input = Gate ? p.x + (src / 8) * K : p.scratch + src * K;
            const auto *v = reinterpret_cast<const float4 *>(input + base + group * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 f = v[j];
                const unsigned h = bf_pair(f.x, f.y), u = bf_pair(f.z, f.w);
                x[2*j][dest] = h;
                x[2*j+1][dest] = u;
                const unsigned rh = bf_pair(f.x - __uint_as_float(h << 16),
                                            f.y - __uint_as_float(h & 0xffff0000u));
                const unsigned ru = bf_pair(f.z - __uint_as_float(u << 16),
                                            f.w - __uint_as_float(u & 0xffff0000u));
                x[8+2*j][dest] = rh;
                x[9+2*j][dest] = ru;
                residue |= rh | ru;
            }
        }
        // FP32 inputs, including the down projection, keep the low term.
        bool correction = false;
        if constexpr (Direct) __syncthreads();
        else correction = __syncthreads_or(residue != 0);
#pragma unroll 2
        for (int k = 0; k < 4; ++k) {
            const int off = base / 16 + 4 * k;
            const uint2 w = reinterpret_cast<const uint2 *>(a.weight)[first + off];
            const uint2 z = reinterpret_cast<const uint2 *>(b.weight)[second + off];
            const unsigned sa = scale_pair(a.scales[first + off]);
            const unsigned sb = scale_pair(b.scales[second + off]);
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const unsigned l = (j < 4 ? w.x : w.y) >> ((j & 2) * 8);
                const unsigned r = (j < 4 ? z.x : z.y) >> ((j & 2) * 8);
                const unsigned a0 = pair4(l, sa), b0 = pair4(r, sb);
                const unsigned a1 = pair4(l >> 8, sa), b1 = pair4(r >> 8, sb);
#pragma unroll
                for (int i = 0; i < fragments; ++i) {
                    const int col = k * stride + (lane ^ (k * 8)) + i * 32;
                    prefill_dot(hi[i], a0, b0, a1, b1, x[j][col], x[j+1][col]);
                    if (!Direct && correction)
                        prefill_dot(lo[i], a0, b0, a1, b1, x[8+j][col], x[9+j][col]);
                }
            }
        }
        // All warps finish reading the current tile before its reuse.
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < fragments; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int column = i * 8 + lane % 4 * 2 + j;
            if (column >= g.size) continue;
            const int route = g.routes[column];
            const float u = ((j ? hi[i].y : hi[i].x) + (j ? lo[i].y : lo[i].x)) * (a.scale2 * (A4 ? a.input_scale : 1.f));
            const float v = ((j ? hi[i].w : hi[i].z) + (j ? lo[i].w : lo[i].z)) * (b.scale2 * (A4 ? b.input_scale : 1.f));
            if constexpr (Gate) {
                p.scratch[route * 512 + row] = (u / (1.f + expf(-u))) * v;
            } else {
                down[route * 2048 + row] = u;
                down[route * 2048 + row + 8] = v;
            }
        }
    }
}

template <int Routes, bool A4 = false>
int mma_prefill(Batch p, int tokens, cudaStream_t s, const uint4 *bf16_input = nullptr) {
    // Each route has a separate down result in the caller's scratch.
    float *down = p.scratch + size_t(tokens) * 8 * 512;
    auto *plan = reinterpret_cast<MmaPlan<Routes> *>(p.out);
    const int groups = (tokens * 8 + p.count * (Routes - 1)) / Routes;
    plan_mma<Routes><<<1, 256, 0, s>>>(p, tokens * 8, plan);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return int(err);
    if constexpr (A4) {
        mma_projection<true, Routes, true, true><<<dim3(8, groups), 256, 0, s>>>(p, plan, down, bf16_input);
    } else if (bf16_input)
        mma_projection<true, Routes, true, A4><<<dim3(8, groups), 256, 0, s>>>(p, plan, down, bf16_input);
    else
        mma_projection<true, Routes><<<dim3(8, groups), 256, 0, s>>>(p, plan, down, nullptr);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return int(err);
    if constexpr (A4) {
        // Reuse the now-dead gate input for the quantized down projection.
        // 8 routes x 512 BF16 elements fit in the 2048-float workspace.
        auto *middle = const_cast<uint4 *>(bf16_input);
        quantize_activation<true, true><<<tokens * 2, 128, 0, s>>>(p.experts, p.scratch, {}, middle, tokens * 256);
        mma_projection<false, Routes, true, true><<<dim3(16, groups), 256, 0, s>>>(p, plan, down, middle);
    } else {
        mma_projection<false, Routes><<<dim3(16, groups), 256, 0, s>>>(p, plan, down, nullptr);
    }
    if (auto err = cudaGetLastError(); err != cudaSuccess) return int(err);
    sum_routes<<<dim3(8, tokens), 256, 0, s>>>(p, down);
    return int(cudaGetLastError());
}
