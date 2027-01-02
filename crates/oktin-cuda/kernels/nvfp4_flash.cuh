// Qwen Flash Next routed experts. Included after nvfp4_activation.cuh in the
// same CUDA translation unit so the E2M1 and BF16-MMA primitives are shared.
namespace nvfp4_flash {
constexpr int hidden = 2560, middle = 640, experts = 512, picks = 10;
constexpr int hidden_groups = hidden / 16, middle_groups = middle / 16;

// Packed E2M1 activations are shared across routes from the same token. Each
// warp owns an output row and preserves the same FP32 reduction as gate4.
__global__ void gate(Batch p, Activation x) {
    const int row = blockIdx.x * 8 + threadIdx.y, route = blockIdx.y;
    int id = p.ids[route];
    if (unsigned(id) >= experts)
        return;
    const Expert &e = p.experts[id];
    float g = 0.f, u = 0.f;
#pragma unroll
    for (int i = threadIdx.x; i < hidden_groups; i += 32) {
        int idx = route / picks * hidden_groups + i;
        int4 v = x.data[idx];
        float scale = x.scales[idx];
        g += dot16(e.gate, row * hidden_groups + i, v, scale);
        u += dot16(e.up, row * hidden_groups + i, v, scale);
    }
    g = warp_sum(g) * (e.gate.scale2 * e.gate.input_scale);
    u = warp_sum(u) * (e.up.scale2 * e.up.input_scale);
    if (!threadIdx.x)
        p.scratch[route * middle + row] = (g / (1.f + expf(-g))) * u;
}
__global__ void down(Batch p, Activation x) {
    const int row = blockIdx.x * 8 + threadIdx.y, token = blockIdx.y;
    float sum = 0.f;
#pragma unroll
    for (int pick = 0; pick < picks; ++pick) {
        int route = token * picks + pick, id = p.ids[route];
        if (unsigned(id) >= experts)
            continue;
        const Matrix &m = p.experts[id].down;
        float partial = 0.f;
#pragma unroll
        for (int i = threadIdx.x; i < middle_groups; i += 32) {
            int idx = route * middle_groups + i;
            partial += dot16(m, row * middle_groups + i, x.data[idx], x.scales[idx]);
        }
        float y = warp_sum(partial) * (m.scale2 * m.input_scale);
        sum = fmaf(y, p.weights[route], sum);
    }
    if (!threadIdx.x)
        p.out[token * hidden + row] = sum;
}

// Group routes by expert on-device, so each MMA tile reuses its weight. The
// plan lives in output storage until the final sum and handles empty experts,
// partial tiles, and invalid route IDs without reading an invalid descriptor.
template <int Routes> struct Plan {
    int count;
    struct Group {
        int expert, size, route[Routes];
    };
    Group groups[(4096 * picks + experts * (Routes - 1)) / Routes];
};
template <int Routes> __global__ void plan_routes(Batch p, int routes, Plan<Routes> *plan) {
    __shared__ int hist[experts], pos[experts], start[experts], count;
    int t = threadIdx.x;
    hist[t] = pos[t] = 0;
    if (!t)
        count = 0;
    __syncthreads();
    for (int route = t; route < routes; route += experts) {
        int id = p.ids[route];
        if (unsigned(id) < experts)
            atomicAdd(hist + id, 1);
    }
    __syncthreads();
    if (hist[t])
        start[t] = atomicAdd(&count, (hist[t] + Routes - 1) / Routes);
    __syncthreads();
    if (!t)
        plan->count = count;
    for (int route = t; route < routes; route += experts) {
        int id = p.ids[route];
        if (unsigned(id) >= experts)
            continue;
        int rank = atomicAdd(pos + id, 1);
        auto &g = plan->groups[start[id] + rank / Routes];
        if (!(rank % Routes)) {
            g.expert = id;
            g.size = min(hist[id] - rank, Routes);
        }
        g.route[rank % Routes] = route;
    }
}

template <bool Gate, int Routes>
__global__ void projection(Batch p, const Plan<Routes> *plan, float *results, const uint4 *input) {
    constexpr int K = Gate ? hidden : middle;
    constexpr int stride = Routes * 4, fragments = Routes / 8;
    int item = blockIdx.y;
    if (item >= plan->count)
        return;
    const auto &group = plan->groups[item];
    const Expert &e = p.experts[group.expert];
    const int t = threadIdx.x, lane = t & 31;
    const int row = (blockIdx.x * 8 + t / 32) * (Gate ? 8 : 16) + lane / 4;
    const Matrix &a = Gate ? e.gate : e.down;
    const Matrix &b = Gate ? e.up : e.down;
    const int first = row * (K / 16) + lane % 4;
    const int second = first + (Gate ? 0 : 8 * (K / 16));
    __shared__ unsigned x[8][4 * stride];
    const int section = t % 16, stripe = section / 4;
    float4 accum[fragments] = {};
#pragma unroll 1
    for (int base = 0; base < K; base += 256) {
#pragma unroll
        for (int part = 0; part < Routes / 16; ++part) {
            int slot = t / 16 + 16 * part;
            int route = group.route[slot < group.size ? slot : 0];
            int dest = stripe * stride + (slot ^ (2 * stripe)) * 4 + section % 4;
            if (base + section * 16 < K) {
                int source = ((Gate ? route / picks : route) * K + base + section * 16) / 8;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint4 v = input[source + i];
                    x[4 * i][dest] = v.x;
                    x[4 * i + 1][dest] = v.y;
                    x[4 * i + 2][dest] = v.z;
                    x[4 * i + 3][dest] = v.w;
                }
            }
        }
        __syncthreads();
#pragma unroll 2
        for (int k = 0; k < 4; ++k) {
            int off = base / 16 + 4 * k;
            // The down matrix has a 128-column final K tile.
            if (off >= K / 16)
                break;
            uint2 w = reinterpret_cast<const uint2 *>(a.weight)[first + off];
            uint2 z = reinterpret_cast<const uint2 *>(b.weight)[second + off];
            unsigned sa = scale_pair(a.scales[first + off]);
            unsigned sb = scale_pair(b.scales[second + off]);
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                unsigned wa = (j < 4 ? w.x : w.y) >> ((j & 2) * 8);
                unsigned wb = (j < 4 ? z.x : z.y) >> ((j & 2) * 8);
                unsigned a0 = pair4(wa, sa), b0 = pair4(wb, sb);
                unsigned a1 = pair4(wa >> 8, sa), b1 = pair4(wb >> 8, sb);
#pragma unroll
                for (int i = 0; i < fragments; ++i) {
                    int col = k * stride + (lane ^ (k * 8)) + i * 32;
                    prefill_dot(accum[i], a0, b0, a1, b1, x[j][col], x[j + 1][col]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < fragments; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int column = i * 8 + lane % 4 * 2 + j;
            if (column >= group.size)
                continue;
            int route = group.route[column];
            float u = ((j ? accum[i].y : accum[i].x) + 0.f) * (a.scale2 * a.input_scale);
            float v = ((j ? accum[i].w : accum[i].z) + 0.f) * (b.scale2 * b.input_scale);
            if constexpr (Gate)
                p.scratch[route * middle + row] = (u / (1.f + expf(-u))) * v;
            else {
                results[route * hidden + row] = u;
                results[route * hidden + row + 8] = v;
            }
        }
    }
}
__global__ void combine(Batch p, const float *results) {
    int col = blockIdx.x * 256 + threadIdx.x, token = blockIdx.y;
    float sum = 0.f;
#pragma unroll
    for (int pick = 0; pick < picks; ++pick) {
        int route = token * picks + pick;
        if (unsigned(p.ids[route]) < experts)
            sum = fmaf(results[route * hidden + col], p.weights[route], sum);
    }
    p.out[token * hidden + col] = sum;
}
template <int Routes> int prefill(Batch p, int tokens, cudaStream_t stream, uint4 *input) {
    auto *plan = reinterpret_cast<Plan<Routes> *>(p.out);
    auto *results = p.scratch + size_t(tokens) * picks * middle;
    int groups = (tokens * picks + experts * (Routes - 1)) / Routes;
    plan_routes<Routes><<<1, experts, 0, stream>>>(p, tokens * picks, plan);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        return int(err);
    projection<true, Routes>
        <<<dim3(middle / 64, groups), 256, 0, stream>>>(p, plan, results, input);
    if ((err = cudaGetLastError()) != cudaSuccess)
        return int(err);
    quantize_activation<true, true>
        <<<((tokens * picks * middle_groups) + 127) / 128, 128, 0, stream>>>(
            p.experts, p.scratch, {}, input, tokens * picks * middle_groups);
    if ((err = cudaGetLastError()) != cudaSuccess)
        return int(err);
    projection<false, Routes>
        <<<dim3(hidden / 128, groups), 256, 0, stream>>>(p, plan, results, input);
    if ((err = cudaGetLastError()) != cudaSuccess)
        return int(err);
    combine<<<dim3(hidden / 256, tokens), 256, 0, stream>>>(p, results);
    return int(cudaGetLastError());
}
} // namespace nvfp4_flash

// Internal ABI: 512 experts, 10 routes, 2560->640->2560.
// `input` is BF16; the input, tmp, scratch and out allocations are disjoint.
// tmp has 3200 floats/token; scratch has 32000 floats/token; out has 2560
// floats/token. Gate/up input_scale is shared by every expert, as is down's.
extern "C" int oq38_experts(const void *table, const void *input, const int *ids,
                            const float *weights, float *tmp, float *scratch, float *out, int n,
                            cudaStream_t stream) {
    using namespace nvfp4_flash;
    if (!table || !input || !ids || !weights || !tmp || !scratch || !out || n < 1 || n > 4096 ||
        (uintptr_t(table) % alignof(Expert)) || (uintptr_t(input) & 15) || (uintptr_t(tmp) & 15) ||
        (uintptr_t(scratch) & 15) || ((uintptr_t(ids) | uintptr_t(weights) | uintptr_t(out)) & 3))
        return int(cudaErrorInvalidValue);
    Batch p{static_cast<const Expert *>(table),
            nullptr,
            ids,
            weights,
            scratch,
            out,
            experts,
            picks,
            hidden,
            middle};
    // The short path stores one byte per activation and one float per
    // 16-value scale group; down has the larger of the two tensors.
    Activation q{reinterpret_cast<int4 *>(tmp), tmp + size_t(n) * picks * middle / 4};
    int groups = n * hidden_groups;
    if (n >= 128) {
        quantize_activation<false, true>
            <<<(groups + 127) / 128, 128, 0, stream>>>(p.experts, input, q, tmp, groups);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
            return int(err);
        auto *dense = reinterpret_cast<uint4 *>(tmp);
        if (n >= 3072)
            return prefill<64>(p, n, stream, dense);
        if (n >= 1024)
            return prefill<32>(p, n, stream, dense);
        return prefill<16>(p, n, stream, dense);
    }
    quantize_activation<false, false>
        <<<(groups + 127) / 128, 128, 0, stream>>>(p.experts, input, q, nullptr, groups);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        return int(err);
    gate<<<dim3(middle / 8, n * picks), dim3(32, 8), 0, stream>>>(p, q);
    if ((err = cudaGetLastError()) != cudaSuccess)
        return int(err);
    groups = n * picks * middle_groups;
    quantize_activation<true, false>
        <<<(groups + 127) / 128, 128, 0, stream>>>(p.experts, scratch, q, nullptr, groups);
    if ((err = cudaGetLastError()) != cudaSuccess)
        return int(err);
    down<<<dim3(hidden / 8, n), dim3(32, 8), 0, stream>>>(p, q);
    return int(cudaGetLastError());
}
