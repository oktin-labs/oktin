// Build from this crate with nvcc -O3 --use_fast_math -std=c++17 -arch=sm_XXX tests/sparse_graph.cu
#include "../kernels/qwen4_index.cu"
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; \
} } while (0)
template <class T> T *buffer(size_t n) {
    T *p = nullptr;
    if (cudaMallocManaged(&p, n * sizeof(T)) != cudaSuccess) std::abort();
    return p;
}
int compare(int bound, const int *counts, int size, bool ties) {
    auto *q = buffer<__nv_bfloat16>(4 * 128);
    // Allocate exactly the permitted pool extent. Bounds checking tools can
    // detect any cp.async from beyond the clipped final context row.
    auto *pool = buffer<__nv_bfloat16>(size_t(bound) * 128);
    auto *complete = buffer<int64_t>(1), *out = buffer<int64_t>(512), *ref = buffer<int64_t>(512);
    auto *scratch = buffer<uint2>(size_t((bound + 4095) / 4096) * 512);
    auto *spill = buffer<unsigned>(128 * 9 * 4112);
    std::mt19937 gen(74113 + bound);
    for (int i = 0; i < 4 * 128; ++i)
        q[i] = __float2bfloat16_rn(ties ? 0.f : float(gen() % 512) / 512.f);
    std::vector<__nv_bfloat16> originals(size_t(bound) * 128);
    for (size_t i = 0; i < size_t(bound) * 128; ++i)
        pool[i] = originals[i] = __float2bfloat16_rn(ties ? 0.f : (int(gen() % 1024) - 512) / 512.f);
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    *complete = counts[0];
    // Warm attributes in the same manner as the production sparse path.
    CUDA(static_cast<cudaError_t>(oktin_qwen4_index_topk(q, pool, complete, scratch, ref, 1, counts[0], stream, spill)));
    CUDA(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CUDA(static_cast<cudaError_t>(oktin_qwen4_index_topk(q, pool, complete, scratch, out, 1, bound, stream, spill)));
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int step = 0; step < size; ++step) {
        *complete = counts[step];
        // Future groups score above valid keys, but must be excluded.
        for (size_t i = 0; i < size_t(bound) * 128; ++i)
            pool[i] = i / 128 < size_t(*complete) ? originals[i] : __float2bfloat16_rn(64.f);
        CUDA(static_cast<cudaError_t>(oktin_qwen4_index_topk(q, pool, complete, scratch, ref, 1, counts[step], stream, spill)));
        CUDA(cudaGraphLaunch(exec, stream));
        CUDA(cudaStreamSynchronize(stream));
        if (std::memcmp(ref, out, 512 * sizeof(*out))) {
            for (int i = 0; i < 512; ++i) if (ref[i] != out[i]) {
                std::fprintf(stderr, "mismatch bound=%d complete=%d ties=%d index=%d ref=%lld graph=%lld\n",
                             bound, counts[step], ties, i, (long long)ref[i], (long long)out[i]);
                break;
            }
            return 2;
        }
        for (int i = 0; i < 512; ++i)
            if (out[i] < 0 || out[i] >= *complete) return 3;
    }
    std::printf("bound %d ties %d: graph top-k matches %d exact-length runs\n", bound, ties, size);
    CUDA(cudaGraphExecDestroy(exec)); CUDA(cudaGraphDestroy(graph)); CUDA(cudaStreamDestroy(stream));
    CUDA(cudaFree(q)); CUDA(cudaFree(pool)); CUDA(cudaFree(complete));
    CUDA(cudaFree(out)); CUDA(cudaFree(ref)); CUDA(cudaFree(scratch)); CUDA(cudaFree(spill));
    return 0;
}
int main() {
    const int short_counts[] = {513, 514, 515, 700, 767, 768};
    const int end_counts[] = {512, 513, 514, 515};
    const int long_counts[] = {4096, 4097, 4101, 4200, 4352};
    for (int ties = 0; ties != 2; ++ties) {
        if (int rc = compare(768, short_counts, 6, ties)) return rc;
        if (int rc = compare(515, end_counts, 4, ties)) return rc;
        if (int rc = compare(4352, long_counts, 5, ties)) return rc;
    }
    return 0;
}
