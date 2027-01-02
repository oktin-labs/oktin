// Standalone GPU check for the exact conversion used by the grouped MMA path.
// Build with nvcc -std=c++17 -arch=sm_XXX tests/blackwell.cu -lcublasLt -o check.
#define OKTIN_NVFP4_PREFILL_MMA
#include "../kernels/nvfp4_moe.cu"
#include <cstdio>
#include <cstring>

__global__ void convert(unsigned *out) {
    unsigned code = threadIdx.x, scale = blockIdx.x;
    out[scale * 256 + code] = pair4(code, scale_pair(scale));
}

__global__ void activation(unsigned *out) {
    unsigned code = blockIdx.x * blockDim.x + threadIdx.x;
    out[code] = unpack4(code);
    if (code <= 64)
        out[65536 + code] = twice_fp4((int(code) - 32) * 0.25f) + 12;
}

static unsigned reference(int code, float scale) {
    constexpr float magnitudes[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    float value = (code & 8 ? -scale : scale) * magnitudes[code & 7];
    unsigned bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits >> 16;
}

int main() {
    // All finite nonnegative E4M3FN scales, including zero and subnormals.
    unsigned *out = nullptr;
    if (cudaMallocManaged(&out, (65536 + 65) * sizeof(unsigned)) != cudaSuccess)
        return 1;
    convert<<<127, 256>>>(out);
    if (cudaDeviceSynchronize() != cudaSuccess)
        return 2;
    for (int s = 0; s < 127; ++s) {
        float scale = s < 8 ? s / 512.f : ldexpf(1 + (s % 8) / 8.f, s / 8 - 7);
        for (int code = 0; code < 256; ++code) {
            unsigned expected = reference(code, scale) | (reference(code >> 4, scale) << 16);
            if (out[s * 256 + code] != expected) {
                fprintf(stderr, "scale=%d byte=%d got=%x expected=%x\n", s, code,
                        out[s * 256 + code], expected);
                return 3;
            }
        }
    }
    activation<<<256, 256>>>(out);
    if (cudaDeviceSynchronize() != cudaSuccess)
        return 4;
    constexpr int levels[] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (int i = 0; i < 65536; ++i) {
        for (int j = 0; j < 4; ++j) {
            unsigned nibble = (i >> (4 * j)) & 15;
            int value = levels[nibble & 7] * (nibble & 8 ? -1 : 1);
            if (((out[i] >> (8 * j)) & 255) != unsigned(value & 255))
                return 5;
        }
    }
    for (int i = -32; i <= 32; ++i) {
        int nearest = 0;
        for (int j = 1; j < 8; ++j) {
            int diff = abs(abs(i) - 2 * levels[j]) - abs(abs(i) - 2 * levels[nearest]);
            if (diff < 0 || (diff == 0 && !(j & 1)))
                nearest = j;
        }
        if (out[65536 + i + 32] != unsigned(12 + (i < 0 ? -1 : 1) * levels[nearest]))
            return 6;
    }
    puts("65536 packed quartets and 65 activation rounding cases passed");
    cudaFree(out);
    puts("32512 FP4 pairs matched BF16 reference bit for bit");
}
