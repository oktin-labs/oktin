#include <hip/hip_runtime.h>
#include <stdint.h>

// Oktin experimental ROCm / hiprtc Q4_G64 GEMV kernel (MI300X / RDNA ready).
// Consumes Oktin's in-memory Q4Matrix buffer layout (packed nibbles + f32 per-group scales, G=64).
// Must be dispatched with blockDim.x == 64 (one CDNA wavefront).
extern "C" __global__ void oktin_q4_g64_gemv_hip(
    const uint8_t* __restrict__ weight_q4,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out_y,
    int out_dim,
    int in_dim
) {
    int row = (int)blockIdx.x;
    int lane = (int)threadIdx.x;
    if (row >= out_dim) return;

    int groups = in_dim >> 6;
    if (groups == 0) {
        if (lane == 0) out_y[row] = 0.0f;
        return;
    }
    const uint8_t* w_row = weight_q4 + (size_t)row * (in_dim >> 1);
    const float* s_row = scales + (size_t)row * groups;

    float sum = 0.0f;
    for (int g = lane; g < groups; g += 64) {
        float sc = s_row[g];
        int p_base = g << 5;
        int x_base = g << 6;
        float gsum = 0.0f;
        for (int p = 0; p < 32; ++p) {
            uint8_t byte = w_row[p_base + p];
            float q0 = (float)((int)(byte & 0x0F) - 8);
            float q1 = (float)((int)((byte >> 4) & 0x0F) - 8);
            gsum = fmaf(q0, x[x_base + p * 2], gsum);
            gsum = fmaf(q1, x[x_base + p * 2 + 1], gsum);
        }
        sum = fmaf(gsum, sc, sum);
    }

    // Wavefront-64 reduction for CDNA (MI300X)
    for (int off = 32; off > 0; off >>= 1) {
        sum += __shfl_down(sum, off, 64);
    }
    if (lane == 0) {
        out_y[row] = sum;
    }
}
