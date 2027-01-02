// Grouped NVFP4 prefill for cuBLASLt builds that support block-scaled
// pointer arrays. Sorted activations stay on the device. Both matrix
// dimensions and expert pointer arrays are produced on the inference stream.
#if defined(OKTIN_NVFP4_PREFILL_MMA) && CUBLAS_VERSION >= 130400
namespace lt4 {
constexpr int N = 256, Routes = 4096 * 8 + N, Padded = 4096 * 8 + 128 * N;
constexpr int workspace = 32 * 1024 * 1024;
struct alignas(256) Work {
    unsigned char ws[workspace];
    uint8_t x[Routes * 1024], scales[Padded * 128];
    int h[N], m[N], counts[N], start[N], offsets[4096 * 8], base[N];
    const void *w[3][N], *sf[3][N], *xs[2][N], *input[2][N];
    void *result[3][N];
};
static_assert(sizeof(Work) <= 4096 * 16384 * 2);
static_assert(Routes * 2048 <= 4096 * 8 * (512 + 2048));

__device__ int swizzle(int row, int group, int width) {
    return ((row / 128) * (width / 64) + group / 4) * 512 + (row % 32) * 16 + (row % 128) / 32 * 4 +
           group % 4;
}
__global__ void repack(const Expert *e, uint8_t *dest) {
    int i = blockIdx.x * 256 + threadIdx.x, id = blockIdx.y, j = blockIdx.z;
    const Matrix &w = j == 0 ? e[id].gate : j == 1 ? e[id].up : e[id].down;
    int k = j == 2 ? 512 : 2048;
    dest[(id * 3 + j) * 65536 + swizzle(i / (k / 16), i % (k / 16), k)] = w.scales[i];
}

__global__ void plan(Work *a, const Expert *table, const uint8_t *sf, const int *ids, float *out,
                     int routes) {
    __shared__ int hist[N], pos[N];
    int t = threadIdx.x;
    hist[t] = 0;
    __syncthreads();
    for (int r = t; r < routes; r += N)
        atomicAdd(hist + ids[r], 1);
    __syncthreads();
    int start = 0, base = 0;
    for (int i = 0; i < t; i++) {
        start += max(1, hist[i]);
        base += max(1, (hist[i] + 127) / 128) * 128;
    }
    a->counts[t] = max(1, hist[t]);
    a->h[t] = 2048;
    a->m[t] = 512;
    a->start[t] = pos[t] = start;
    a->base[t] = base;
    const Expert &e = table[t];
    a->w[0][t] = e.gate.weight;
    a->w[1][t] = e.up.weight;
    a->w[2][t] = e.down.weight;
    for (int j = 0; j < 3; j++)
        a->sf[j][t] = sf + (3 * t + j) * 65536;
    a->input[0][t] = a->x + start * 1024;
    a->input[1][t] = a->x + start * 256;
    a->xs[0][t] = a->scales + base * 128;
    a->xs[1][t] = a->scales + base * 32;
    a->result[0][t] = out + start * 512;
    a->result[1][t] = out + (Routes + start) * 512;
    a->result[2][t] = out + start * 2048;
    __syncthreads();
    for (int r = t; r < routes; r += N)
        a->offsets[r] = atomicAdd(pos + ids[r], 1);
}
__device__ unsigned encode4(float x) {
    int t = twice_fp4(x);
    int v = abs(t);
    return (t < 0 ? 8 : 0) | (v <= 4 ? v : v == 6 ? 5 : v == 8 ? 6 : 7);
}
// Each thread quantizes one 16-column scale group. Adjacent groups share
// neither scale nor rounding. Outputs are sorted only for the two GEMMs.
template <bool Down>
__global__ void quant(Work *a, const Expert *table, const int *ids, const uint16_t *input,
                      const float *mid) {
    constexpr int k = Down ? 512 : 2048;
    int r = blockIdx.x, id = ids[r], slot = a->offsets[r], group = threadIdx.x;
    const Expert &e = table[id];
    float global = Down ? e.down.input_scale : e.gate.input_scale;
    float peak = 0.f, v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        int c = group * 16 + j;
        if constexpr (Down) {
            float g = mid[slot * 512 + c] * (e.gate.scale2 * e.gate.input_scale);
            float u = mid[(Routes + slot) * 512 + c] * (e.up.scale2 * e.up.input_scale);
            v[j] = (g / (1.f + expf(-g))) * u;
        } else
            v[j] = __uint_as_float(unsigned(input[(r / 8) * 2048 + c]) << 16);
        peak = fmaxf(peak, fabsf(v[j]));
    }
    uint8_t sc = __nv_cvt_float_to_fp8(peak / (6.f * global), __NV_SATFINITE, __NV_E4M3);
    int row = a->base[id] + slot - a->start[id];
    a->scales[swizzle(row, group, k)] = sc;
    float inv = sc ? 1.f / (e4m3(sc) * global) : 0.f;
    uint64_t bits = 0;
#pragma unroll
    for (int j = 0; j < 16; j++)
        bits |= uint64_t(encode4(v[j] * inv)) << (4 * j);
    reinterpret_cast<uint64_t *>(a->x)[slot * (k / 16) + group] = bits;
}
__global__ void combine(Work *a, Batch p, const float *src) {
    int r = blockIdx.y * 8, col = blockIdx.x * 256 + threadIdx.x;
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const Matrix &m = p.experts[p.ids[r + i]].down;
        float y = src[a->offsets[r + i] * 2048 + col] * (m.scale2 * m.input_scale);
        total = fmaf(y, p.weights[r + i], total);
    }
    p.out[blockIdx.y * 2048 + col] = total;
}
struct Lt {
    cublasLtHandle_t handle = nullptr;
    ~Lt() {
        if (handle)
            cublasLtDestroy(handle);
    }
};
struct Group {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t w = nullptr, x = nullptr, y = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    ~Group() {
        if (w)
            cublasLtMatrixLayoutDestroy(w);
        if (x)
            cublasLtMatrixLayoutDestroy(x);
        if (y)
            cublasLtMatrixLayoutDestroy(y);
        if (op)
            cublasLtMatmulDescDestroy(op);
        if (pref)
            cublasLtMatmulPreferenceDestroy(pref);
    }
};
#define LT_TRY(expr)                                                                               \
    do {                                                                                           \
        if ((expr) != CUBLAS_STATUS_SUCCESS)                                                       \
            return int(cudaErrorNotSupported);                                                     \
    } while (0)
int gemm(Work *a, int j, cudaStream_t stream) {
    static thread_local Lt lt;
    if (!lt.handle)
        LT_TRY(cublasLtCreate(&lt.handle));
    Group g;
    int side = int(j == 2);
    int *m = side ? a->h : a->m;
    int *k = side ? a->m : a->h;
    LT_TRY(cublasLtGroupedMatrixLayoutCreate(&g.w, CUDA_R_4F_E2M1, N, k, m, k));
    LT_TRY(cublasLtGroupedMatrixLayoutCreate(&g.x, CUDA_R_4F_E2M1, N, k, a->counts, k));
    LT_TRY(cublasLtGroupedMatrixLayoutCreate(&g.y, CUDA_R_32F, N, m, a->counts, m));
    LT_TRY(cublasLtMatmulDescCreate(&g.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t trans = CUBLAS_OP_T;
    LT_TRY(
        cublasLtMatmulDescSetAttribute(g.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    auto ws = a->sf[j], xs = a->xs[side];
    LT_TRY(cublasLtMatmulDescSetAttribute(g.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode,
                                          sizeof(mode)));
    LT_TRY(cublasLtMatmulDescSetAttribute(g.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode,
                                          sizeof(mode)));
    LT_TRY(cublasLtMatmulDescSetAttribute(g.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws,
                                          sizeof(ws)));
    LT_TRY(cublasLtMatmulDescSetAttribute(g.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xs,
                                          sizeof(xs)));
    LT_TRY(cublasLtMatmulPreferenceCreate(&g.pref));
    size_t size = workspace;
    LT_TRY(cublasLtMatmulPreferenceSetAttribute(g.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &size, sizeof(size)));
    int count = 0;
    cublasLtMatmulHeuristicResult_t res{};
    LT_TRY(cublasLtMatmulAlgoGetHeuristic(lt.handle, g.op, g.w, g.x, g.y, g.y, g.pref, 1, &res,
                                          &count));
    if (!count)
        return int(cudaErrorNotSupported);
    float alpha = 1, beta = 0;
    LT_TRY(cublasLtMatmul(lt.handle, g.op, &alpha, a->w[j], g.w, a->input[side], g.x, &beta,
                          a->result[j], g.y, a->result[j], g.y, &res.algo, a->ws, size, stream));
    return int(cudaGetLastError());
}
#undef LT_TRY
} // namespace lt4
extern "C" size_t oq_lt_size() { return sizeof(lt4::Work); }
extern "C" int oq_lt_pack(const Expert *e, uint8_t *sf) {
    lt4::repack<<<dim3(256, 256, 3), 256>>>(e, sf);
    return int(cudaStreamSynchronize(nullptr));
}
extern "C" int oq_lt(const Expert *table, const uint8_t *sf, lt4::Work *a, const uint16_t *x,
                     const int *ids, const float *weights, float *scratch, float *out, int n,
                     cudaStream_t s) {
    Batch p{table, nullptr, ids, weights, scratch, out, 256, 8, 2048, 512};
    lt4::plan<<<1, 256, 0, s>>>(a, table, sf, ids, scratch, n * 8);
    lt4::quant<false><<<n * 8, 128, 0, s>>>(a, table, ids, x, nullptr);
    if (auto err = cudaGetLastError(); err != cudaSuccess)
        return int(err);
    if (int rc = lt4::gemm(a, 0, s))
        return rc;
    if (int rc = lt4::gemm(a, 1, s))
        return rc;
    lt4::quant<true><<<n * 8, 32, 0, s>>>(a, table, ids, nullptr, scratch);
    if (auto err = cudaGetLastError(); err != cudaSuccess)
        return int(err);
    if (int rc = lt4::gemm(a, 2, s))
        return rc;
    lt4::combine<<<dim3(8, n), 256, 0, s>>>(a, p, scratch);
    return int(cudaGetLastError());
}
#else
extern "C" size_t oq_lt_size() { return 0; }
extern "C" int oq_lt_pack(const void *, void *) { return int(cudaErrorNotSupported); }
extern "C" int oq_lt(const void *, const void *, void *, const void *, const int *, const float *,
                     float *, float *, int, cudaStream_t) {
    return int(cudaErrorNotSupported);
}
#endif
