// Compare the two prefill geometries against the step-by-step recurrence.
// Build with nvcc -O3 --use_fast_math -std=c++17 -arch=sm_XXX tests/gdn.cu.
#define OKTIN_THOR_GDN
#include "../kernels/qwen4_gdn.cu"
#include <cstdio>
#include <cstring>
#include <random>
#include <cstdlib>

template <class T> T *buffer(size_t n) {
    T *p;
    if (cudaMallocManaged(&p, n * sizeof(T)) != cudaSuccess)
        std::abort();
    return p;
}
template <int Heads> int compare() {
    constexpr int T = 513;
    constexpr int K = 16;
    constexpr int width = (2 * K + Heads) * 128;
    constexpr int size = Heads * 128 * 128;
    std::mt19937 gen(74113);
    auto *x = buffer<__nv_bfloat16>(width * T);
    auto *decay = buffer<float>(Heads * T);
    auto *beta = buffer<float>(Heads * T);
    auto *a = buffer<float>(size), *b = buffer<float>(size);
    auto *y = buffer<__nv_bfloat16>(T * Heads * 128), *z = buffer<__nv_bfloat16>(T * Heads * 128);
    for (int i = 0; i < width * T; i++)
        x[i] = __float2bfloat16_rn((int(gen() % 1024) - 512) / 512.f);
    for (int i = 0; i < Heads * T; i++) {
        decay[i] = 0.90f + float(gen() % 100) / 1000.f;
        beta[i] = float(gen() % 256) / 256.f;
    }
    for (int i = 0; i < size; i++)
        a[i] = b[i] = (int(gen() % 1024) - 512) / 1024.f;
    Gdn ref{x, decay, beta, a, y, T, K, Heads, 128};
    recurrent<128, false>
        <<<dim3(128 / (warps * rows), Heads), dim3(32, warps)>>>(ref, nullptr, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess)
        return 1;
    if (oktin_qwen4_gdn(x, decay, beta, b, z, T, K, Heads, 128, 128, nullptr) ||
        cudaDeviceSynchronize() != cudaSuccess)
        return 2;
    if (memcmp(y, z, T * Heads * 128 * sizeof(*y)) || memcmp(a, b, size * sizeof(float)))
        return 3;
    printf("%d heads: outputs and final states match bit for bit\n", Heads);
    cudaFree(a);
    cudaFree(b);
    cudaFree(x);
    cudaFree(y);
    cudaFree(z);
    cudaFree(beta);
    cudaFree(decay);
    return 0;
}
#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; \
} } while (0)

template <int HV> int compare_batch(int count) {
    constexpr int HK = 16, DK = 128, DV = 128;
    constexpr int WIDTH = 2 * HK * DK + HV * DV;
    constexpr int STATE = HV * DV * DK;
    constexpr int OUTPUT = HV * DV;
    auto *x = buffer<__nv_bfloat16>(count * WIDTH);
    auto *decay = buffer<float>(count * HV), *beta = buffer<float>(count * HV);
    auto *a = buffer<float>(count * STATE), *b = buffer<float>(count * STATE);
    auto *y = buffer<__nv_bfloat16>(count * OUTPUT), *z = buffer<__nv_bfloat16>(count * OUTPUT);
    float *states[4] = {};
    for (int i = 0; i < count; ++i) states[i] = b + size_t(i) * STATE;
    std::mt19937 gen(74113 + HV + count);
    for (size_t i = 0; i < size_t(count) * STATE; ++i)
        a[i] = b[i] = (int(gen() % 1024) - 512) / 1024.f;
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    if (oktin_qwen4_gdn_batch(x, decay, beta, states, z, count, HK, HV, DK, DV, stream)) return 2;
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int step = 0; step < 3; ++step) {
        for (int i = 0; i < count * WIDTH; ++i)
            x[i] = __float2bfloat16_rn((int(gen() % 1024) - 512) / 512.f);
        for (int i = 0; i < count * HV; ++i) {
            decay[i] = 0.90f + float(gen() % 100) / 1000.f;
            beta[i] = float(gen() % 256) / 256.f;
        }
        for (int i = 0; i < count; ++i) {
            if (oktin_qwen4_gdn(x + size_t(i) * WIDTH, decay + i * HV, beta + i * HV,
                                 a + size_t(i) * STATE, y + size_t(i) * OUTPUT,
                                 1, HK, HV, DK, DV, stream)) return 3;
        }
        if (step == 0) {
            if (oktin_qwen4_gdn_batch(x, decay, beta, states, z, count, HK, HV, DK, DV, stream)) return 4;
        } else {
            CUDA(cudaGraphLaunch(exec, stream));
        }
        CUDA(cudaStreamSynchronize(stream));
        if (std::memcmp(y, z, size_t(count) * OUTPUT * sizeof(*y)) ||
            std::memcmp(a, b, size_t(count) * STATE * sizeof(*a))) {
            std::fprintf(stderr, "mismatch heads=%d count=%d step=%d\n", HV, count, step);
            return 5;
        }
    }
    std::printf("%d heads, %d slots: eager and graph outputs/states match\n", HV, count);
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaStreamDestroy(stream));
    CUDA(cudaFree(x)); CUDA(cudaFree(decay)); CUDA(cudaFree(beta));
    CUDA(cudaFree(a)); CUDA(cudaFree(b)); CUDA(cudaFree(y)); CUDA(cudaFree(z));
    return 0;
}
int main() {
    if (int rc = compare<32>()) return rc;
    if (int rc = compare<48>()) return rc;
    for (int n = 2; n <= 4; ++n) {
        if (int rc = compare_batch<32>(n)) return rc;
        if (int rc = compare_batch<48>(n)) return rc;
    }
    return 0;
}
