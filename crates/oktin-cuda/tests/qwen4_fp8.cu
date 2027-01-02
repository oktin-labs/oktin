// Build with nvcc -O3 --use_fast_math -std=c++17 -arch=sm_XXX tests/qwen4_fp8.cu.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

using B = __nv_bfloat16;
#include "../kernels/qwen4_fp8.cuh"

template <class T> T *buffer(size_t n) {
    T *ptr;
    if (cudaMallocManaged(&ptr, n * sizeof(T)) != cudaSuccess)
        std::abort();
    return ptr;
}

static int compare(int rows, int k) {
    constexpr int n = 128;
    std::mt19937 rng(74113);
    auto *x = buffer<B>(n * k), *w = buffer<B>(rows * k);
    auto *q = buffer<uint8_t>(n * k), *p = buffer<uint8_t>(rows * k);
    auto *xs = buffer<float>(n * k / 128), *ws = buffer<float>(rows * k / 16384);
    auto *actual = buffer<B>(n * rows), *expected = buffer<B>(n * rows);
    for (int i = 0; i < n * k; ++i)
        x[i] = __float2bfloat16_rn(i < k ? 0.f : (int(rng() % 511) - 255) / 512.f);
    for (int i = 0; i < rows * k; ++i)
        w[i] = __float2bfloat16_rn((int(rng() % 511) - 255) / 512.f);
    if (oq_fp8_pack(w, p, ws, rows, k, nullptr) ||
        oq_fp8_project(x, p, ws, q, xs, actual, n, rows, k, nullptr))
        return 1;
    qwen4_fp8::project<false><<<dim3(rows / 64, n / 8), dim3(32, 4)>>>(
        q, xs, p, ws, expected, n, rows, k);
    if (cudaDeviceSynchronize() != cudaSuccess ||
        std::memcmp(actual, expected, n * rows * sizeof(B)))
        return 2;
    for (int i = 0; i < rows; ++i)
        if (__bfloat162float(actual[i]) != 0.f)
            return 3;
    // Keep decode width independent even when an adjacent sequence ends.
    for (int t = 1; t <= 8; ++t) {
        if (oq_fp8_project(x, p, ws, q, xs, actual, t, rows, k, nullptr) ||
            cudaDeviceSynchronize() != cudaSuccess)
            return 4;
        if (t > 1 && std::memcmp(expected, actual, (t - 1) * rows * sizeof(B)))
            return 5;
        std::memcpy(expected, actual, t * rows * sizeof(B));
    }
    for (void *ptr : std::initializer_list<void *>{x, w, q, p, xs, ws, actual, expected})
        cudaFree(ptr);
    std::printf("FP8 %dx%d bulk tiles and short prefixes match\n", rows, k);
    return 0;
}
int main() {
    if (int rc = compare(384, 8192)) return rc;
    if (int rc = compare(384, 10240)) return rc;
    return compare(2048, 4096);
}
