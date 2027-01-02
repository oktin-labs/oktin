// Blackwell long prefill. Keep the decode XOR reduction order, with
// four logical lanes packed into each thread. Replay remains unchanged.
constexpr int pw = 8;
constexpr int v_rows = pw * 4, hk = 16, dk = 128, dv = 128;

struct alignas(16) Step {
    alignas(16) float q[4][32], k[4][32];
    float v[v_rows], decay, beta;
};

// Each group of eight lanes holds one value row. One lane owns four of
// the old logical lanes, with offsets 0, 8, 16, 24. Preserve the original
// reduction tree by doing the XOR16 and XOR8 stages inside each thread.
__device__ __forceinline__ float reduce8(float2 a, float2 b) {
    float x = (a.x + b.x) + (a.y + b.y);
#pragma unroll
    for (int d = 4; d; d >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

// One warp stages one time step. The transposed low lane bits give the
// eight consumers a contiguous float4 and preserve each logical lane's
// original four elements, separated by 32 columns.
template <int hv, bool RoundQK = false>
__device__ __forceinline__ void stage_step(Gdn p, Step &step, int t, int head, int base) {
    const int lane = threadIdx.x;
    const auto *x = p.qkv + size_t(t) * (2 * hk * dk + hv * dv);
    if (lane < v_rows) step.v[lane] = __bfloat162float(x[2 * hk * dk + base + lane]);
    if (lane == 0) {
        step.decay = p.decay[size_t(t) * hv + head];
        step.beta = p.beta[size_t(t) * hv + head];
    }

    float q[4], k[4], qq = 0.f, kk = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = (head / (hv / hk)) * dk + i * 32 + lane;
        q[i] = __bfloat162float(x[col]);
        k[i] = __bfloat162float(x[hk * dk + col]);
        qq = fmaf(q[i], q[i], qq);
        kk = fmaf(k[i], k[i], kk);
    }
    const float q_inv = rsqrtf(warp_sum(qq) + 1e-6f);
    const float q_scale = q_inv * rsqrtf(float(dk));
    const float k_scale = rsqrtf(warp_sum(kk) + 1e-6f);
    const int slot = (lane % 8) * 4 + lane / 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (RoundQK) {
            // The fused post-convolution prefill writes normalized BF16 Q/K.
            // Apply the head scale after that boundary and keep state in FP32.
            step.q[i][slot] = __bfloat162float(__float2bfloat16_rn(q[i] * q_inv)) * rsqrtf(float(dk));
            step.k[i][slot] = __bfloat162float(__float2bfloat16_rn(k[i] * k_scale));
        } else {
            step.q[i][slot] = q[i] * q_scale;
            step.k[i][slot] = k[i] * k_scale;
        }
    }
}

template <int hv, bool RoundQK = false>
__global__ void prefill_recurrent(Gdn p) {
#if defined(__CUDA_ARCH__)
    __shared__ Step batch[pw];
    const int lane = threadIdx.x, warp = threadIdx.y, head = blockIdx.y;
    const int base = head * dv + blockIdx.x * v_rows;
    const int value = warp * 4 + lane / 8, col = lane % 8;
    float *state = p.state + (base + value) * dk + col;
    float2 s[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s[i][0] = make_float2(state[32*i], state[32*i+8]);
        s[i][1] = make_float2(state[32*i+16], state[32*i+24]);
    }
    for (int start = 0; start < p.tokens; start += pw) {
        if (start + warp < p.tokens)
            stage_step<hv, RoundQK>(p, batch[warp], start + warp, head, base);
        __syncthreads();
#pragma unroll 1
        for (int t = 0; t < min(pw, p.tokens - start); ++t) {
            const Step &step = batch[t];
            const float2 g = make_float2(step.decay, step.decay);
            float2 pred[2] = {};
            float2 k[4][2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 key = reinterpret_cast<const float4 *>(step.k[i])[col];
                k[i][0] = make_float2(key.x, key.y);
                k[i][1] = make_float2(key.z, key.w);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    s[i][j] = __fmul2_rn(s[i][j], g);
                    pred[j] = __ffma2_rn(s[i][j], k[i][j], pred[j]);
                }
            }
            const float delta = step.beta * (step.v[value] - reduce8(pred[0], pred[1]));
            const float2 d = make_float2(delta, delta);
            float2 y[2] = {};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 query = reinterpret_cast<const float4 *>(step.q[i])[col];
                const float2 q[2] = {make_float2(query.x, query.y), make_float2(query.z, query.w)};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    s[i][j] = __ffma2_rn(d, k[i][j], s[i][j]);
                    y[j] = __ffma2_rn(s[i][j], q[j], y[j]);
                }
            }
            const float res = reduce8(y[0], y[1]);
            if (col == 0)
                p.out[size_t(start + t) * hv * dv + base + value] = __float2bfloat16_rn(res);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        state[32*i] = s[i][0].x;
        state[32*i+8] = s[i][0].y;
        state[32*i+16] = s[i][1].x;
        state[32*i+24] = s[i][1].y;
    }
#endif
}
