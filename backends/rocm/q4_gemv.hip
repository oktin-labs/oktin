#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

// Oktin AMD ROCm / HIP kernels (CDNA MI300X wavefront-64 & RDNA wavefront-32 compatible).
// Consumes Oktin's in-memory Q4Matrix buffer layout (packed nibbles + f32 per-group scales, G=64).

static __device__ __forceinline__ float oktin_hip_bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    return __uint_as_float(u);
}

static __device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        val += __shfl_down(val, off, warpSize);
    }
    return val;
}

extern "C" int oktin_hip_device_count() {
    int count = 0;
    hipError_t err = hipGetDeviceCount(&count);
    if (err != hipSuccess) return 0;
    return count;
}

extern "C" int oktin_hip_mem_info(size_t* free_bytes, size_t* total_bytes) {
    return (int)hipMemGetInfo(free_bytes, total_bytes);
}

static void oktin_copy_cstr(char* dst, size_t cap, const char* src) {
    if (cap == 0) return;
    size_t i = 0;
    for (; i + 1 < cap && src[i] != '\0'; ++i) {
        dst[i] = src[i];
    }
    dst[i] = '\0';
}

// Device 0 honors HIP_VISIBLE_DEVICES; rocminfo ignores it and always reports the first gfx agent.
extern "C" int oktin_hip_device_info(char* name_buf, size_t name_cap, char* arch_buf, size_t arch_cap, size_t* total_global_mem) {
    hipDeviceProp_t prop;
    hipError_t err = hipGetDeviceProperties(&prop, 0);
    if (err != hipSuccess) return (int)err;
    oktin_copy_cstr(name_buf, name_cap, prop.name);
    oktin_copy_cstr(arch_buf, arch_cap, prop.gcnArchName);
    if (total_global_mem != nullptr) {
        *total_global_mem = prop.totalGlobalMem;
    }
    return 0;
}

extern "C" int oktin_hip_malloc(void** dev_ptr, size_t bytes) {
    return (int)hipMalloc(dev_ptr, bytes == 0 ? 4 : bytes);
}

extern "C" int oktin_hip_free(void* dev_ptr) {
    if (!dev_ptr) return 0;
    return (int)hipFree(dev_ptr);
}

extern "C" int oktin_hip_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    return (int)hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
}

extern "C" int oktin_hip_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    return (int)hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost);
}

extern "C" int oktin_hip_memcpy_d2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    return (int)hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice);
}

extern "C" int oktin_hip_synchronize() {
    return (int)hipDeviceSynchronize();
}

__global__ void kernel_q4_g64_gemv_hip(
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
    for (int g = lane; g < groups; g += blockDim.x) {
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

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        out_y[row] = sum;
    }
}

extern "C" int oktin_hip_q4_g64_gemv(
    const uint8_t* d_weight_q4,
    const float* d_scales,
    const float* d_x,
    float* d_out_y,
    int out_dim,
    int in_dim
) {
    if (out_dim <= 0 || in_dim <= 0) return -1;
    static int cached_warp = 0;
    int warp = cached_warp;
    if (warp != 32 && warp != 64) {
        int dev = 0;
        hipGetDevice(&dev);
        warp = 64;
        hipDeviceGetAttribute(&warp, hipDeviceAttributeWarpSize, dev);
        if (warp != 32 && warp != 64) warp = 64;
        cached_warp = warp;
    }
    hipLaunchKernelGGL(
        kernel_q4_g64_gemv_hip,
        dim3((unsigned)out_dim),
        dim3((unsigned)warp),
        0, 0,
        d_weight_q4, d_scales, d_x, d_out_y, out_dim, in_dim
    );
    return (int)hipGetLastError();
}

__global__ void kernel_bf16_gemv_hip(
    const uint16_t* __restrict__ weight_bf16,
    const float* __restrict__ x,
    float* __restrict__ out_y,
    int out_dim,
    int in_dim
) {
    int row = (int)blockIdx.x;
    int lane = (int)threadIdx.x;
    if (row >= out_dim) return;
    const uint16_t* w_row = weight_bf16 + (size_t)row * in_dim;
    float sum = 0.0f;
    for (int i = lane; i < in_dim; i += blockDim.x) {
        sum = fmaf(oktin_hip_bf16_to_f32(w_row[i]), x[i], sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out_y[row] = sum;
}

extern "C" int oktin_hip_bf16_gemv(
    const uint16_t* d_weight_bf16,
    const float* d_x,
    float* d_out_y,
    int out_dim,
    int in_dim
) {
    if (out_dim <= 0 || in_dim <= 0) return -1;
    static int cached_warp = 0;
    int warp = cached_warp;
    if (warp != 32 && warp != 64) {
        int dev = 0;
        hipGetDevice(&dev);
        warp = 64;
        hipDeviceGetAttribute(&warp, hipDeviceAttributeWarpSize, dev);
        if (warp != 32 && warp != 64) warp = 64;
        cached_warp = warp;
    }
    hipLaunchKernelGGL(
        kernel_bf16_gemv_hip,
        dim3((unsigned)out_dim),
        dim3((unsigned)warp),
        0, 0,
        d_weight_bf16, d_x, d_out_y, out_dim, in_dim
    );
    return (int)hipGetLastError();
}

__global__ void kernel_rmsnorm_hip(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_y,
    int hidden,
    float eps
) {
    __shared__ float s_sum[128];
    int tid = (int)threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = x[i];
        acc = fmaf(v, v, acc);
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_sum[0] / (float)hidden + eps);
    for (int i = tid; i < hidden; i += blockDim.x) {
        out_y[i] = x[i] * inv_rms * w[i];
    }
}

extern "C" int oktin_hip_rmsnorm(
    const float* d_x,
    const float* d_w,
    float* d_out_y,
    int hidden,
    float eps
) {
    if (hidden <= 0) return -1;
    hipLaunchKernelGGL(kernel_rmsnorm_hip, dim3(1), dim3(128), 0, 0, d_x, d_w, d_out_y, hidden, eps);
    return (int)hipGetLastError();
}

__global__ void kernel_rope_apply_hip(
    float* __restrict__ vec,
    int num_heads,
    int head_dim,
    int pos,
    float theta
) {
    int h = (int)blockIdx.x;
    int i = (int)threadIdx.x;
    int half = head_dim >> 1;
    if (h >= num_heads) return;
    float* head = vec + (size_t)h * head_dim;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float freq = 1.0f / powf(theta, (2.0f * (float)i) / (float)head_dim);
        float angle = (float)pos * freq;
        float s = sinf(angle);
        float c = cosf(angle);
        float x0 = head[i];
        float x1 = head[i + half];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x1 * c + x0 * s;
    }
}

extern "C" int oktin_hip_rope_apply(
    float* d_vec,
    int num_heads,
    int head_dim,
    int pos,
    float theta
) {
    if (num_heads <= 0 || head_dim <= 0) return -1;
    int half = head_dim >> 1;
    hipLaunchKernelGGL(
        kernel_rope_apply_hip,
        dim3((unsigned)num_heads),
        dim3((unsigned)(half < 256 ? half : 256)),
        0, 0,
        d_vec, num_heads, head_dim, pos, theta
    );
    return (int)hipGetLastError();
}

__global__ void kernel_swiglu_silu_mul_hip(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out_y,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        float g = gate[i];
        out_y[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

extern "C" int oktin_hip_swiglu_silu_mul(
    const float* d_gate,
    const float* d_up,
    float* d_out_y,
    int n
) {
    if (n <= 0) return -1;
    int blocks = (n + 255) / 256;
    hipLaunchKernelGGL(kernel_swiglu_silu_mul_hip, dim3((unsigned)blocks), dim3(256), 0, 0, d_gate, d_up, d_out_y, n);
    return (int)hipGetLastError();
}

__global__ void kernel_add_inplace_f32_hip(
    float* __restrict__ a,
    const float* __restrict__ b,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) a[i] += b[i];
}

extern "C" int oktin_hip_add_inplace_f32(float* d_a, const float* d_b, int n) {
    if (n <= 0) return -1;
    int blocks = (n + 255) / 256;
    hipLaunchKernelGGL(kernel_add_inplace_f32_hip, dim3((unsigned)blocks), dim3(256), 0, 0, d_a, d_b, n);
    return (int)hipGetLastError();
}

__global__ void kernel_kv_append_f32_hip(
    float* __restrict__ cache,
    const float* __restrict__ src,
    int pos,
    int kv_dim
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < kv_dim) cache[(size_t)pos * kv_dim + i] = src[i];
}

extern "C" int oktin_hip_kv_append_f32(float* d_cache, const float* d_src, int pos, int kv_dim) {
    if (pos < 0 || kv_dim <= 0) return -1;
    int blocks = (kv_dim + 255) / 256;
    hipLaunchKernelGGL(kernel_kv_append_f32_hip, dim3((unsigned)blocks), dim3(256), 0, 0, d_cache, d_src, pos, kv_dim);
    return (int)hipGetLastError();
}

__global__ void kernel_gqa_attention_kv_hip(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out_y,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    float scale
) {
    int h = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    if (h >= num_heads || d >= head_dim) return;
    int kv_group = num_heads / num_kv_heads;
    if (kv_group < 1) kv_group = 1;
    int kv_h = h / kv_group;
    int kv_dim = num_kv_heads * head_dim;
    const float* qh = q + (size_t)h * head_dim;

    float max_s = -INFINITY;
    for (int p = 0; p < seq_len; ++p) {
        const float* kh = k_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
        float dot = 0.0f;
        for (int i = 0; i < head_dim; ++i) dot = fmaf(qh[i], kh[i], dot);
        float s = dot * scale;
        if (s > max_s) max_s = s;
    }

    float denom = 0.0f;
    float acc = 0.0f;
    for (int p = 0; p < seq_len; ++p) {
        const float* kh = k_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
        const float* vh = v_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
        float dot = 0.0f;
        for (int i = 0; i < head_dim; ++i) dot = fmaf(qh[i], kh[i], dot);
        float w = expf(dot * scale - max_s);
        denom += w;
        acc = fmaf(w, vh[d], acc);
    }
    out_y[(size_t)h * head_dim + d] = denom > 0.0f ? acc / denom : 0.0f;
}

extern "C" int oktin_hip_gqa_attention_kv(
    const float* d_q,
    const float* d_k_cache,
    const float* d_v_cache,
    float* d_out_y,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    float scale
) {
    if (num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 || seq_len <= 0) return -1;
    hipLaunchKernelGGL(
        kernel_gqa_attention_kv_hip,
        dim3((unsigned)num_heads),
        dim3((unsigned)head_dim),
        0, 0,
        d_q, d_k_cache, d_v_cache, d_out_y, num_heads, num_kv_heads, head_dim, seq_len, scale
    );
    return (int)hipGetLastError();
}

__global__ void kernel_argmax_sample_hip(const float* __restrict__ logits, int n, uint32_t* __restrict__ out_idx) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    int tid = (int)threadIdx.x;
    float best_v = -INFINITY;
    uint32_t best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (isfinite(v) && v > best_v) {
            best_v = v;
            best_i = (uint32_t)i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) *out_idx = s_idx[0];
}

extern "C" int oktin_hip_argmax_sample(const float* d_logits, int n, uint32_t* d_out_idx) {
    if (n <= 0) return -1;
    hipLaunchKernelGGL(kernel_argmax_sample_hip, dim3(1), dim3(256), 0, 0, d_logits, n, d_out_idx);
    return (int)hipGetLastError();
}

// ============================================================================
// Oktin v0.1.2 — Full 18-Op ROCm/HIP Kernel Parity & Explicit Stream Helpers
// ============================================================================

static hipStream_t g_active_hip_stream = 0;

extern "C" int oktin_hip_stream_create(void** out_stream) {
    if (!out_stream) return -1;
    hipStream_t s = 0;
    hipError_t err = hipStreamCreate(&s);
    if (err != hipSuccess) return (int)err;
    *out_stream = (void*)s;
    return 0;
}

extern "C" int oktin_hip_stream_destroy(void* stream) {
    if (!stream) return 0;
    if (g_active_hip_stream == (hipStream_t)stream) {
        g_active_hip_stream = 0;
    }
    return (int)hipStreamDestroy((hipStream_t)stream);
}

extern "C" int oktin_hip_stream_sync(void* stream) {
    return (int)hipStreamSynchronize((hipStream_t)stream);
}

extern "C" void oktin_hip_set_active_stream(void* stream) {
    g_active_hip_stream = (hipStream_t)stream;
}

__global__ void kernel_embed_lookup_hip(
    const float* __restrict__ table,
    int token_id,
    int vocab,
    int hidden,
    float* __restrict__ out_h
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= hidden) return;
    out_h[i] = (token_id >= 0 && token_id < vocab) ? table[(size_t)token_id * hidden + i] : 0.0f;
}

extern "C" int oktin_hip_embed_lookup(const float* d_table, int token_id, int vocab, int hidden, float* d_out_h) {
    if (hidden <= 0) return -1;
    int blocks = (hidden + 255) / 256;
    hipLaunchKernelGGL(kernel_embed_lookup_hip, dim3((unsigned)blocks), dim3(256), 0, g_active_hip_stream, d_table, token_id, vocab, hidden, d_out_h);
    return (int)hipGetLastError();
}

__global__ void kernel_residual_add_rmsnorm_hip(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ w,
    float* __restrict__ out_y,
    int hidden,
    float eps
) {
    __shared__ float s_sum[128];
    int tid = (int)threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < hidden; i += 128) {
        float v = x[i] + delta[i];
        x[i] = v;
        acc = fmaf(v, v, acc);
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_sum[0] / (float)(hidden > 0 ? hidden : 1) + eps);
    for (int i = tid; i < hidden; i += 128) {
        out_y[i] = x[i] * inv_rms * w[i];
    }
}

extern "C" int oktin_hip_residual_add_rmsnorm(float* d_x, const float* d_delta, const float* d_w, float* d_out_y, int hidden, float eps) {
    if (hidden <= 0) return -1;
    hipLaunchKernelGGL(kernel_residual_add_rmsnorm_hip, dim3(1), dim3(128), 0, g_active_hip_stream, d_x, d_delta, d_w, d_out_y, hidden, eps);
    return (int)hipGetLastError();
}

__global__ void kernel_quantize_act_q8_hip(
    const float* __restrict__ x,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_scales,
    int n
) {
    __shared__ float s_max[64];
    int g = (int)blockIdx.x;
    int lane = (int)threadIdx.x;
    int idx = g * 64 + lane;
    float v = (idx < n) ? x[idx] : 0.0f;
    s_max[lane] = fabsf(v);
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (lane < s) s_max[lane] = fmaxf(s_max[lane], s_max[lane + s]);
        __syncthreads();
    }
    float scale = (s_max[0] > 0.0f) ? (s_max[0] / 127.0f) : 1.0f;
    if (lane == 0) out_scales[g] = scale;
    if (idx < n) {
        float qf = roundf(v / scale);
        qf = fminf(fmaxf(qf, -127.0f), 127.0f);
        out_q[idx] = (int8_t)qf;
    }
}

extern "C" int oktin_hip_quantize_act_q8(const float* d_x, int8_t* d_out_q, float* d_out_scales, int n) {
    if (n <= 0) return -1;
    int groups = (n + 63) / 64;
    hipLaunchKernelGGL(kernel_quantize_act_q8_hip, dim3((unsigned)groups), dim3(64), 0, g_active_hip_stream, d_x, d_out_q, d_out_scales, n);
    return (int)hipGetLastError();
}

__global__ void kernel_gemm_prefill_q4_hip(
    const uint8_t* __restrict__ weight_q4,
    const float* __restrict__ scales,
    const float* __restrict__ x_batch,
    float* __restrict__ out_batch,
    int batch_m,
    int out_dim,
    int in_dim
) {
    int row = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int lane = (int)threadIdx.x;
    if (row >= out_dim || m >= batch_m) return;
    int groups = in_dim >> 6;
    const uint8_t* w_row = weight_q4 + (size_t)row * (in_dim >> 1);
    const float* s_row = scales + (size_t)row * groups;
    const float* x_row = x_batch + (size_t)m * in_dim;
    float sum = 0.0f;
    for (int g = lane; g < groups; g += 32) {
        float sc = s_row[g];
        int p_base = g << 5;
        int x_base = g << 6;
        float gsum = 0.0f;
        for (int p = 0; p < 32; ++p) {
            uint8_t byte = w_row[p_base + p];
            float q0 = (float)((int)(byte & 0x0Fu) - 8);
            float q1 = (float)((int)((byte >> 4u) & 0x0Fu) - 8);
            gsum = fmaf(q0, x_row[x_base + p * 2], gsum);
            gsum = fmaf(q1, x_row[x_base + p * 2 + 1], gsum);
        }
        sum = fmaf(gsum, sc, sum);
    }
    __shared__ float s_part[32];
    s_part[lane] = sum;
    __syncthreads();
    for (int s = 16; s > 0; s >>= 1) {
        if (lane < s) s_part[lane] += s_part[lane + s];
        __syncthreads();
    }
    if (lane == 0) out_batch[(size_t)m * out_dim + row] = s_part[0];
}

extern "C" int oktin_hip_gemm_prefill(const uint8_t* d_w, const float* d_s, const float* d_x, float* d_out, int batch_m, int out_dim, int in_dim) {
    if (batch_m <= 0 || out_dim <= 0 || in_dim <= 0) return -1;
    hipLaunchKernelGGL(kernel_gemm_prefill_q4_hip, dim3((unsigned)out_dim, (unsigned)batch_m), dim3(32), 0, g_active_hip_stream, d_w, d_s, d_x, d_out, batch_m, out_dim, in_dim);
    return (int)hipGetLastError();
}

__global__ void kernel_qkv_proj_fused_hip(
    const uint8_t* __restrict__ weight_q4,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    int q_dim,
    int k_dim,
    int v_dim,
    int in_dim
) {
    int total = q_dim + k_dim + v_dim;
    int row = (int)blockIdx.x;
    int lane = (int)threadIdx.x;
    if (row >= total) return;
    int groups = in_dim >> 6;
    const uint8_t* w_row = weight_q4 + (size_t)row * (in_dim >> 1);
    const float* s_row = scales + (size_t)row * groups;
    float sum = 0.0f;
    for (int g = lane; g < groups; g += 32) {
        float sc = s_row[g];
        int p_base = g << 5;
        int x_base = g << 6;
        float gsum = 0.0f;
        for (int p = 0; p < 32; ++p) {
            uint8_t byte = w_row[p_base + p];
            gsum = fmaf((float)((int)(byte & 0x0Fu) - 8), x[x_base + p * 2], gsum);
            gsum = fmaf((float)((int)((byte >> 4u) & 0x0Fu) - 8), x[x_base + p * 2 + 1], gsum);
        }
        sum = fmaf(gsum, sc, sum);
    }
    __shared__ float s_part[32];
    s_part[lane] = sum;
    __syncthreads();
    for (int s = 16; s > 0; s >>= 1) {
        if (lane < s) s_part[lane] += s_part[lane + s];
        __syncthreads();
    }
    if (lane == 0) {
        if (row < q_dim) out_q[row] = s_part[0];
        else if (row < q_dim + k_dim) out_k[row - q_dim] = s_part[0];
        else out_v[row - q_dim - k_dim] = s_part[0];
    }
}

extern "C" int oktin_hip_qkv_proj_fused(const uint8_t* d_w, const float* d_s, const float* d_x, float* d_q, float* d_k, float* d_v, int q_dim, int k_dim, int v_dim, int in_dim) {
    int total = q_dim + k_dim + v_dim;
    if (total <= 0 || in_dim <= 0) return -1;
    hipLaunchKernelGGL(kernel_qkv_proj_fused_hip, dim3((unsigned)total), dim3(32), 0, g_active_hip_stream, d_w, d_s, d_x, d_q, d_k, d_v, q_dim, k_dim, v_dim, in_dim);
    return (int)hipGetLastError();
}

__global__ void kernel_attention_prefill_online_hip(
    const float* __restrict__ q_batch,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out_batch,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (h >= num_heads || m >= batch_m) return;
    int seq_len = start_pos + m + 1;
    int kv_group = num_heads / (num_kv_heads > 0 ? num_kv_heads : 1);
    if (kv_group < 1) kv_group = 1;
    int kv_h = h / kv_group;
    int q_dim = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    const float* qh = q_batch + (size_t)m * q_dim + (size_t)h * head_dim;

    for (int d = (int)threadIdx.x; d < head_dim; d += (int)blockDim.x) {
        float max_s = -INFINITY;
        float sum_w = 0.0f;
        float acc = 0.0f;
        for (int p = 0; p < seq_len; ++p) {
            const float* kh = k_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
            const float* vh = v_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
            float dot = 0.0f;
            for (int i = 0; i < head_dim; ++i) dot = fmaf(qh[i], kh[i], dot);
            float s = dot * scale;
            float new_max = fmaxf(max_s, s);
            float alpha = (sum_w > 0.0f) ? expf(max_s - new_max) : 0.0f;
            float w = expf(s - new_max);
            acc = fmaf(w, vh[d], acc * alpha);
            sum_w = fmaf(sum_w, alpha, w);
            max_s = new_max;
        }
        out_batch[(size_t)m * q_dim + (size_t)h * head_dim + d] = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
    }
}

extern "C" int oktin_hip_attention_prefill(const float* d_q, const float* d_k, const float* d_v, float* d_out, int batch_m, int start_pos, int num_heads, int num_kv_heads, int head_dim, float scale) {
    if (batch_m <= 0 || num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0) return -1;
    hipLaunchKernelGGL(kernel_attention_prefill_online_hip, dim3((unsigned)num_heads, (unsigned)batch_m), dim3(64), 0, g_active_hip_stream, d_q, d_k, d_v, d_out, batch_m, start_pos, num_heads, num_kv_heads, head_dim, scale);
    return (int)hipGetLastError();
}

__global__ void kernel_mla_absorb_kv_hip(const float* __restrict__ latent, const float* __restrict__ w, float* __restrict__ out_y, int latent_dim, int out_dim) {
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= out_dim) return;
    const float* wr = w + (size_t)row * latent_dim;
    float sum = 0.0f;
    for (int i = 0; i < latent_dim; ++i) sum = fmaf(latent[i], wr[i], sum);
    out_y[row] = sum;
}

extern "C" int oktin_hip_mla_absorb_kv(const float* d_latent, const float* d_w, float* d_out_y, int latent_dim, int out_dim) {
    if (latent_dim <= 0 || out_dim <= 0) return -1;
    int blocks = (out_dim + 63) / 64;
    hipLaunchKernelGGL(kernel_mla_absorb_kv_hip, dim3((unsigned)blocks), dim3(64), 0, g_active_hip_stream, d_latent, d_w, d_out_y, latent_dim, out_dim);
    return (int)hipGetLastError();
}

__global__ void kernel_moe_route_gather_hip(const float* __restrict__ experts, const float* __restrict__ weights, float* __restrict__ out_h, int top_k, int hidden) {
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= hidden) return;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) acc = fmaf(weights[k], experts[(size_t)k * hidden + d], acc);
    out_h[d] = acc;
}

extern "C" int oktin_hip_moe_route_gather(const float* d_experts, const float* d_weights, float* d_out_h, int top_k, int hidden) {
    if (top_k <= 0 || hidden <= 0) return -1;
    int blocks = (hidden + 63) / 64;
    hipLaunchKernelGGL(kernel_moe_route_gather_hip, dim3((unsigned)blocks), dim3(64), 0, g_active_hip_stream, d_experts, d_weights, d_out_h, top_k, hidden);
    return (int)hipGetLastError();
}

__global__ void kernel_rep_penalty_hip(float* __restrict__ logits, const uint32_t* __restrict__ recent, int window_len, int vocab_size, float penalty) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= window_len) return;
    uint32_t tok = recent[i];
    if (tok >= (uint32_t)vocab_size) return;
    for (int j = 0; j < i; ++j) if (recent[j] == tok) return;
    float v = logits[tok];
    logits[tok] = (v > 0.0f) ? (v / penalty) : (v * penalty);
}

extern "C" int oktin_hip_rep_penalty(float* d_logits, const uint32_t* d_recent, int window_len, int vocab_size, float penalty) {
    if (window_len <= 0 || vocab_size <= 0) return 0;
    int blocks = (window_len + 63) / 64;
    hipLaunchKernelGGL(kernel_rep_penalty_hip, dim3((unsigned)blocks), dim3(64), 0, g_active_hip_stream, d_logits, d_recent, window_len, vocab_size, penalty);
    return (int)hipGetLastError();
}
