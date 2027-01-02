// Compile with kernels/qwen4_qsa.cu using the same flags as the daemon.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" int oktin_qwen4_qsa_compact(const void *, const void *, const void *, const int64_t *,
                                       const uint8_t *, void *, int, int, int, cudaStream_t);
extern "C" int oktin_qwen4_qsa_fused_mode(const void *, const void *, const void *, const int64_t *,
                                          const uint8_t *, void *, int, int, int, int, cudaStream_t);

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return false; \
} } while (0)

static uint16_t bf(float x) {
    uint32_t bits; std::memcpy(&bits, &x, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return uint16_t(bits >> 16);
}
static float from_bf(uint16_t x) {
    uint32_t bits = uint32_t(x) << 16; float value;
    std::memcpy(&value, &bits, sizeof(value)); return value;
}

template <class T> static bool upload(T **dst, const std::vector<T> &src) {
    CHECK(cudaMalloc(reinterpret_cast<void **>(dst), src.size() * sizeof(T)));
    CHECK(cudaMemcpy(*dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    return true;
}

static bool run(int ratio) {
    constexpr int n = 4, context = 2077, width = 2051, dim = 256;
    const int heads = 2 * ratio;
    std::vector<uint16_t> q(size_t(n) * heads * dim), k(size_t(context) * 2 * dim), v(k.size());
    std::vector<int64_t> rows(size_t(n) * width);
    std::vector<uint8_t> valid(rows.size());
    for (int t = 0; t < n; ++t) for (int h = 0; h < heads; ++h)
        q[(size_t(t) * heads + h) * dim] = bf(((h * 7 + t * 5) % 17 - 8) * 0.75f);
    for (int token = 0; token < context; ++token) for (int kv = 0; kv < 2; ++kv) {
        k[(size_t(token) * 2 + kv) * dim] = bf(((token * 13 + kv * 7) % 41 - 20) * 0.25f);
        for (int d = 0; d < dim; ++d)
            v[(size_t(token) * 2 + kv) * dim + d] = bf(((token * 7 + kv * 13 + d * 17) % 31 - 15) * 0.125f);
    }
    for (int t = 0; t < n; ++t) for (int i = 0; i < width; ++i) {
        rows[size_t(t) * width + i] = (i * 37 + t * 13) % context;
        valid[size_t(t) * width + i] = t == 0 ? i == 2048 :
            t == 1 ? ((i < 257 && i % 11 != 0) || i == 2048 || i == 2049) :
            t == 2 ? (i < 2048 && i % 5 != 0) : false;
    }
    // A masked-out or out-of-range row must never contribute or be read.
    rows[width + 50] = context + 9;
    valid[width + 50] = 1;

    uint16_t *dq, *dk, *dv, *dy, *dbase;
    int64_t *dr; uint8_t *dm;
    if (!upload(&dq, q) || !upload(&dk, k) || !upload(&dv, v) ||
        !upload(&dr, rows) || !upload(&dm, valid)) return false;
    CHECK(cudaMalloc(reinterpret_cast<void **>(&dy), q.size() * sizeof(uint16_t)));
    CHECK(cudaMalloc(reinterpret_cast<void **>(&dbase), q.size() * sizeof(uint16_t)));
    CHECK(cudaMemset(dy, 0x7f, q.size() * sizeof(uint16_t)));
    CHECK(cudaError_t(oktin_qwen4_qsa_compact(dq, dk, dv, dr, dm, dy, n, context, ratio, nullptr)));
    CHECK(cudaError_t(oktin_qwen4_qsa_fused_mode(dq, dk, dv, dr, dm, dbase, n, context, 0, ratio, nullptr)));
    CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> actual(q.size()), baseline(q.size());
    CHECK(cudaMemcpy(actual.data(), dy, actual.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(baseline.data(), dbase, baseline.size() * 2, cudaMemcpyDeviceToHost));
    float worst = 0.f; size_t changed = 0, failures = 0;
    for (size_t j = 0; j < actual.size(); ++j) changed += actual[j] != baseline[j];
    for (int t = 0; t < n; ++t) for (int h = 0; h < heads; ++h) {
        const int kv = h / ratio;
        const float query = from_bf(q[(size_t(t) * heads + h) * dim]);
        float accum[dim] = {}, maximum = -1.e20f, denominator = 0.f;
        for (int tile = 0; tile < (width + 31) / 32; ++tile) {
            float scores[32], weights[32];
            bool live[32];
            float peak = -1.e20f;
            for (int lane = 0; lane < 32; ++lane) {
                int i = tile * 32 + lane;
                size_t p = size_t(t) * width + i;
                live[lane] = i < width && valid[p] && uint64_t(rows[p]) < uint64_t(context);
                scores[lane] = live[lane] ? query * from_bf(k[(size_t(rows[p]) * 2 + kv) * dim]) *
                                             (1.4426950408889634f / 16.f) : -1.e20f;
                peak = std::max(peak, scores[lane]);
            }
            float next = std::max(maximum, peak), alpha = std::exp2(maximum - next);
            for (int lane = 0; lane < 32; ++lane)
                weights[lane] = live[lane] ? std::exp2(scores[lane] - next) : 0.f;
            float sums[32]; std::memcpy(sums, weights, sizeof(sums));
            for (int shift = 16; shift; shift /= 2) {
                float previous[32]; std::memcpy(previous, sums, sizeof(sums));
                for (int lane = 0; lane < 32; ++lane) sums[lane] = previous[lane] + previous[lane ^ shift];
            }
            denominator = std::fma(denominator, alpha, sums[0]);
            for (int d = 0; d < dim; ++d) accum[d] *= alpha;
            for (int lane = 0; lane < 32; ++lane) if (live[lane]) {
                const int token = int(rows[size_t(t) * width + tile * 32 + lane]);
                const float weight = from_bf(bf(weights[lane]));
                for (int d = 0; d < dim; ++d)
                    accum[d] = std::fma(weight, from_bf(v[(size_t(token) * 2 + kv) * dim + d]), accum[d]);
            }
            maximum = next;
        }
        for (int d = 0; d < dim; ++d) {
            size_t p = (size_t(t) * heads + h) * dim + d;
            float expected = from_bf(bf(accum[d] / std::max(denominator, 1.e-20f)));
            float got = from_bf(actual[p]);
            float error = std::fabs(got - expected);
            worst = std::max(worst, error);
            if (!std::isfinite(got) || error > 0.004f) {
                if (failures < 8) std::fprintf(stderr, "ratio=%d t=%d h=%d d=%d got=%g expected=%g\n", ratio, t, h, d, got, expected);
                ++failures;
            }
        }
    }
    std::printf("ratio=%d values=%zu max_abs=%g failures=%zu different_from_full_softmax=%zu\n",
                ratio, actual.size(), worst, failures, changed);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dr); cudaFree(dm); cudaFree(dy); cudaFree(dbase);
    return failures == 0 && changed != 0;
}
int main() { return run(8) && run(12) ? 0 : 1; }
