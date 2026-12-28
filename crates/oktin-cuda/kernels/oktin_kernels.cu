#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Portable BF16 <-> FP32 helpers: hardware intrinsics on Ampere+ (sm_80+),
// exact IEEE-754 bit conversion on Turing (sm_75) and earlier.
__device__ __forceinline__ float oktin_bf16_to_f32(__nv_bfloat16 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat162float(v);
#else
    uint16_t raw = *reinterpret_cast<const uint16_t*>(&v);
    return __uint_as_float((uint32_t)raw << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 oktin_f32_to_bf16(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __float2bfloat16(v);
#else
    uint32_t bits = __float_as_uint(v);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint16_t raw;
    if (exp == 0xFFu) {
        raw = ((bits & 0x007FFFFFu) != 0u) ? ((uint16_t)(bits >> 16) | 0x0040u) : (uint16_t)(bits >> 16);
    } else {
        uint32_t lsb = (bits >> 16) & 1u;
        raw = (uint16_t)((bits + 0x7FFFu + lsb) >> 16);
    }
    __nv_bfloat16 out;
    *reinterpret_cast<uint16_t*>(&out) = raw;
    return out;
#endif
}

__device__ __forceinline__ float2 oktin_bf162_to_f32x2(__nv_bfloat162 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat1622float2(v);
#else
    return make_float2(oktin_bf16_to_f32(v.x), oktin_bf16_to_f32(v.y));
#endif
}

// Portable signed INT8x4 dot-product helper: hardware __dp4a on Pascal+ (sm_61+),
// exact software fallback on Maxwell (sm_50/sm_52) and Pascal GP100 (sm_60).
static __device__ __forceinline__ int oktin_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    uint32_t ua = (uint32_t)a;
    uint32_t ub = (uint32_t)b;
    int p0 = (int)(int8_t)ua * (int)(int8_t)ub;
    int p1 = (int)(int8_t)(ua >> 8) * (int)(int8_t)(ub >> 8);
    int p2 = (int)(int8_t)(ua >> 16) * (int)(int8_t)(ub >> 16);
    int p3 = (int)(int8_t)(ua >> 24) * (int)(int8_t)(ub >> 24);
    return (int)((uint32_t)c + (uint32_t)p0 + (uint32_t)p1 + (uint32_t)p2 + (uint32_t)p3);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void oktin_cp_async_u128(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void oktin_cp_async_u64(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void oktin_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void oktin_cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
#endif

extern "C" {

int oktin_cuda_device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        return 0;
    }
    return count;
}

int oktin_cuda_mem_info(size_t* free_bytes, size_t* total_bytes) {
    return (int)cudaMemGetInfo(free_bytes, total_bytes);
}

int oktin_cuda_malloc(void** dev_ptr, size_t bytes) {
    return (int)cudaMalloc(dev_ptr, bytes);
}

int oktin_cuda_free(void* dev_ptr) {
    return (int)cudaFree(dev_ptr);
}

int oktin_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}

int oktin_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}

int oktin_cuda_enable_blocking_sync() {
    cudaError_t err = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    if (err == cudaErrorSetOnActiveProcess) {
        cudaGetLastError();
        return 0;
    }
    return (int)err;
}

int oktin_cuda_synchronize() {
    return (int)cudaDeviceSynchronize();
}

int oktin_cuda_reset_device() {
    return (int)cudaDeviceReset();
}

// Thread-local active stream for CUDA Graph capture and concurrent engine safety
#if defined(_MSC_VER)
static __declspec(thread) cudaStream_t g_decode_stream = 0;
#else
static thread_local cudaStream_t g_decode_stream = 0;
#endif

static inline cudaStream_t decode_stream() {
    return g_decode_stream;
}

void* oktin_cuda_get_active_stream(void) {
    return (void*)g_decode_stream;
}

void oktin_cuda_set_active_stream(void* stream) {
    g_decode_stream = (cudaStream_t)stream;
}

int oktin_cuda_stream_create(void** out_stream) {
    cudaStream_t s = 0;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) return (int)err;
    g_decode_stream = s;
    *out_stream = (void*)s;
    return 0;
}

int oktin_cuda_stream_destroy(void* stream) {
    if (g_decode_stream == (cudaStream_t)stream) g_decode_stream = 0;
    return stream ? (int)cudaStreamDestroy((cudaStream_t)stream) : 0;
}

int oktin_cuda_stream_sync(void* stream) {
    return (int)cudaStreamSynchronize((cudaStream_t)stream);
}

int oktin_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream);
}

int oktin_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream);
}

int oktin_cuda_graph_begin_capture(void* stream) {
    return (int)cudaStreamBeginCapture((cudaStream_t)stream, cudaStreamCaptureModeThreadLocal);
}

int oktin_cuda_graph_end_and_instantiate(void* stream, void** out_graph, void** out_exec) {
    cudaGraph_t graph = 0;
    cudaGraphExec_t exec = 0;
    cudaError_t err = cudaStreamEndCapture((cudaStream_t)stream, &graph);
    if (err != cudaSuccess) return (int)err;
    err = cudaGraphInstantiate(&exec, graph, 0, 0, 0);
    if (err != cudaSuccess) {
        cudaGraphDestroy(graph);
        return (int)err;
    }
    *out_graph = (void*)graph;
    *out_exec = (void*)exec;
    return 0;
}

int oktin_cuda_graph_launch(void* exec, void* stream) {
    return (int)cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)stream);
}

int oktin_cuda_graph_destroy(void* graph, void* exec) {
    if (exec) cudaGraphExecDestroy((cudaGraphExec_t)exec);
    if (graph) cudaGraphDestroy((cudaGraph_t)graph);
    return 0;
}

// 1. bf16_rmsnorm: RMSNorm with FP32 accumulation
__global__ void kernel_bf16_rmsnorm(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ out,
    int hidden,
    float eps
) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int row = blockIdx.x;
    const float* row_x = x + (size_t)row * hidden;
    float* row_out = out + (size_t)row * hidden;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = row_x[i];
        sum_sq += v * v;
    }
    sdata[tid] = sum_sq;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    float inv_rms = rsqrtf((sdata[0] / (float)hidden) + eps);
    for (int i = tid; i < hidden; i += blockDim.x) {
        float w = oktin_bf16_to_f32(weight[i]);
        row_out[i] = row_x[i] * inv_rms * w;
    }
}

int oktin_bf16_rmsnorm(
    const float* d_x,
    const void* d_weight_bf16,
    float* d_out,
    int rows,
    int hidden,
    float eps
) {
    int threads = 256;
    while (threads > hidden && threads > 32) threads >>= 1;
    kernel_bf16_rmsnorm<<<rows, threads, threads * sizeof(float), decode_stream()>>>(
        d_x,
        (const __nv_bfloat16*)d_weight_bf16,
        d_out,
        hidden,
        eps
    );
    return (int)cudaGetLastError();
}

// 2. bf16_gemv_matmul: BM=4 register-tiled warp-per-row BF16 GEMM (reads each weight once for 4 tokens)
__global__ void kernel_bf16_gemv_matmul(
    const __nv_bfloat16* __restrict__ weight, // [out_dim, in_dim]
    const float* __restrict__ x,              // [batch, in_dim]
    float* __restrict__ out,                  // [batch, out_dim]
    int batch,
    int out_dim,
    int in_dim
) {
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_in_block;
    if (row >= out_dim) return;

    int b0 = blockIdx.y * 4;
    int bm = batch - b0;
    if (bm > 4) bm = 4;

    const __nv_bfloat16* w_row = weight + (size_t)row * in_dim;
    const float* x0 = x + (size_t)b0 * in_dim;
    const float* x1 = (bm > 1) ? x0 + in_dim : x0;
    const float* x2 = (bm > 2) ? x1 + in_dim : x0;
    const float* x3 = (bm > 3) ? x2 + in_dim : x0;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    bool aligned16 = (((uintptr_t)w_row & 15) == 0) && ((in_dim & 7) == 0)
        && (((uintptr_t)x0 & 15) == 0)
        && (bm < 2 || ((uintptr_t)x1 & 15) == 0)
        && (bm < 3 || ((uintptr_t)x2 & 15) == 0)
        && (bm < 4 || ((uintptr_t)x3 & 15) == 0);

    if (aligned16 && bm == 4) {
        int vec8 = in_dim >> 3;
        const uint4* w_u4 = (const uint4*)w_row;
        const float4* x0_f4 = (const float4*)x0;
        const float4* x1_f4 = (const float4*)x1;
        const float4* x2_f4 = (const float4*)x2;
        const float4* x3_f4 = (const float4*)x3;
        for (int col = lane; col < vec8; col += 32) {
            uint4 w8 = w_u4[col];
            float2 w01 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.x));
            float2 w23 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.y));
            float2 w45 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.z));
            float2 w67 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.w));
            int xc = col << 1;

            float4 a = x0_f4[xc];
            float4 b = x0_f4[xc + 1];
            s0 = fmaf(w01.x, a.x, s0); s0 = fmaf(w01.y, a.y, s0);
            s0 = fmaf(w23.x, a.z, s0); s0 = fmaf(w23.y, a.w, s0);
            s0 = fmaf(w45.x, b.x, s0); s0 = fmaf(w45.y, b.y, s0);
            s0 = fmaf(w67.x, b.z, s0); s0 = fmaf(w67.y, b.w, s0);

            a = x1_f4[xc]; b = x1_f4[xc + 1];
            s1 = fmaf(w01.x, a.x, s1); s1 = fmaf(w01.y, a.y, s1);
            s1 = fmaf(w23.x, a.z, s1); s1 = fmaf(w23.y, a.w, s1);
            s1 = fmaf(w45.x, b.x, s1); s1 = fmaf(w45.y, b.y, s1);
            s1 = fmaf(w67.x, b.z, s1); s1 = fmaf(w67.y, b.w, s1);

            a = x2_f4[xc]; b = x2_f4[xc + 1];
            s2 = fmaf(w01.x, a.x, s2); s2 = fmaf(w01.y, a.y, s2);
            s2 = fmaf(w23.x, a.z, s2); s2 = fmaf(w23.y, a.w, s2);
            s2 = fmaf(w45.x, b.x, s2); s2 = fmaf(w45.y, b.y, s2);
            s2 = fmaf(w67.x, b.z, s2); s2 = fmaf(w67.y, b.w, s2);

            a = x3_f4[xc]; b = x3_f4[xc + 1];
            s3 = fmaf(w01.x, a.x, s3); s3 = fmaf(w01.y, a.y, s3);
            s3 = fmaf(w23.x, a.z, s3); s3 = fmaf(w23.y, a.w, s3);
            s3 = fmaf(w45.x, b.x, s3); s3 = fmaf(w45.y, b.y, s3);
            s3 = fmaf(w67.x, b.z, s3); s3 = fmaf(w67.y, b.w, s3);
        }
    } else {
        for (int col = lane; col < in_dim; col += 32) {
            float wf = oktin_bf16_to_f32(w_row[col]);
            s0 = fmaf(wf, x0[col], s0);
            if (bm > 1) s1 = fmaf(wf, x1[col], s1);
            if (bm > 2) s2 = fmaf(wf, x2[col], s2);
            if (bm > 3) s3 = fmaf(wf, x3[col], s3);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        s0 += __shfl_down_sync(0xffffffff, s0, offset);
        if (bm > 1) s1 += __shfl_down_sync(0xffffffff, s1, offset);
        if (bm > 2) s2 += __shfl_down_sync(0xffffffff, s2, offset);
        if (bm > 3) s3 += __shfl_down_sync(0xffffffff, s3, offset);
    }
    if (lane == 0) {
        out[(size_t)b0 * out_dim + row] = s0;
        if (bm > 1) out[(size_t)(b0 + 1) * out_dim + row] = s1;
        if (bm > 2) out[(size_t)(b0 + 2) * out_dim + row] = s2;
        if (bm > 3) out[(size_t)(b0 + 3) * out_dim + row] = s3;
    }
}

int oktin_bf16_gemv_matmul(
    const void* d_weight_bf16,
    const float* d_x,
    float* d_out,
    int batch,
    int out_dim,
    int in_dim
) {
    if (batch <= 0 || out_dim <= 0 || in_dim <= 0) return 0;
    dim3 grid((out_dim + 3) / 4, (batch + 3) / 4);
    int threads = 128; // 4 warps/block
    kernel_bf16_gemv_matmul<<<grid, threads, 0, decode_stream()>>>(
        (const __nv_bfloat16*)d_weight_bf16,
        d_x,
        d_out,
        batch,
        out_dim,
        in_dim
    );
    return (int)cudaGetLastError();
}

// 3. rope_apply: in-place RoPE half-rotation
__global__ void kernel_rope_apply(
    float* __restrict__ vec, // [num_heads, head_dim]
    int num_heads,
    int head_dim,
    int pos,
    float theta
) {
    int h = blockIdx.x;
    int idx = threadIdx.x;
    int half = head_dim / 2;
    if (h >= num_heads || idx >= half) return;

    float* head_ptr = vec + (size_t)h * head_dim;
    float freq = 1.0f / powf(theta, (2.0f * (float)idx) / (float)head_dim);
    float angle = (float)pos * freq;
    float cos_a = cosf(angle);
    float sin_a = sinf(angle);

    float x0 = head_ptr[idx];
    float x1 = head_ptr[idx + half];
    head_ptr[idx] = x0 * cos_a - x1 * sin_a;
    head_ptr[idx + half] = x1 * cos_a + x0 * sin_a;
}

int oktin_rope_apply(
    float* d_vec,
    int num_heads,
    int head_dim,
    int pos,
    float theta
) {
    int half = head_dim / 2;
    if (half <= 0) return 0;
    kernel_rope_apply<<<num_heads, half, 0, decode_stream()>>>(d_vec, num_heads, head_dim, pos, theta);
    return (int)cudaGetLastError();
}

// 4. swiglu_silu_mul: silu(gate) * up
__global__ void kernel_swiglu_silu_mul(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float silu_g = g / (1.0f + expf(-g));
        out[i] = silu_g * up[i];
    }
}

int oktin_swiglu_silu_mul(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    int n
) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_swiglu_silu_mul<<<blocks, threads, 0, decode_stream()>>>(d_gate, d_up, d_out, n);
    return (int)cudaGetLastError();
}

// 5. gqa_attention_kv: Grouped-Query Attention with persistent VRAM KV cache
__global__ void kernel_gqa_attention_kv(
    const float* __restrict__ q,       // [num_heads, head_dim]
    const float* __restrict__ k_cache, // [seq_len, num_kv_heads * head_dim]
    const float* __restrict__ v_cache, // [seq_len, num_kv_heads * head_dim]
    float* __restrict__ out,           // [num_heads, head_dim]
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8; // supports head_dim up to 256 (32 * 8)

    int h = blockIdx.x;
    if (h >= num_heads) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int kv_stride = num_kv_heads * head_dim;

    const float* q_head = q + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;

    // 8 warps split seq_len with ZERO __syncthreads() inside the loop
    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const float* k_head = k_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const float* v_head = v_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], __ldg(&k_head[lane + i * 32]), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;

        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);

        for (int i = 0; i < n_items; ++i) {
            acc[i] = fmaf(exp_cur, __ldg(&v_head[lane + i * 32]), acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    // Merge 8 warp states once at the end (only 2 barriers total)
    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];

    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) {
                g_max = s_max[w];
            }
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

// 5b. gqa_attention_kv_bf16: 8-warp online-softmax GQA reading BF16 KV cache (2x less VRAM & 2x bandwidth!)
__global__ void kernel_gqa_attention_kv_bf16(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;

    int h = blockIdx.x;
    if (h >= num_heads) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int kv_stride = num_kv_heads * head_dim;

    const float* q_head = q + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;

    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const __nv_bfloat16* k_head = k_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const __nv_bfloat16* v_head = v_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], oktin_bf16_to_f32(__ldg(&k_head[lane + i * 32])), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;

        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);

        for (int i = 0; i < n_items; ++i) {
            acc[i] = fmaf(exp_cur, oktin_bf16_to_f32(__ldg(&v_head[lane + i * 32])), acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];

    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) {
                g_max = s_max[w];
            }
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

int oktin_gqa_attention_kv_bf16(
    const float* d_q,
    const void* d_k_cache_bf16,
    const void* d_v_cache_bf16,
    float* d_out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    float scale
) {
    if (head_dim <= 0 || head_dim > 256) return -1;
    kernel_gqa_attention_kv_bf16<<<num_heads, 256, 0, decode_stream()>>>(
        d_q,
        (const __nv_bfloat16*)d_k_cache_bf16,
        (const __nv_bfloat16*)d_v_cache_bf16,
        d_out,
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len,
        scale
    );
    return (int)cudaGetLastError();
}

int oktin_gqa_attention_kv(
    const float* d_q,
    const float* d_k_cache,
    const float* d_v_cache,
    float* d_out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    float scale
) {
    if (head_dim <= 0 || head_dim > 256) return -1;
    int threads = 1;
    while (threads < head_dim) threads <<= 1;
    if (threads > 256) threads = 256;
    kernel_gqa_attention_kv<<<num_heads, 256, 0, decode_stream()>>>(
        d_q, d_k_cache, d_v_cache, d_out, num_heads, num_kv_heads, head_dim, seq_len, scale
    );
    return (int)cudaGetLastError();
}

// 6. argmax_sample: single-block parallel argmax returning uint32_t token ID
__global__ void kernel_argmax_sample(
    const float* __restrict__ logits,
    int n,
    uint32_t* __restrict__ out_idx
) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];

    int tid = threadIdx.x;
    float best_v = -1e38f;
    uint32_t best_i = 0;

    for (int i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = (uint32_t)i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid]) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        *out_idx = s_idx[0];
    }
}

int oktin_argmax_sample(
    const float* d_logits,
    int n,
    uint32_t* d_out_idx
) {
    kernel_argmax_sample<<<1, 256, 0, decode_stream()>>>(d_logits, n, d_out_idx);
    return (int)cudaGetLastError();
}

// 6b. apply_repetition_penalty: penalize logits for recently emitted token IDs (anti-loop for Q4)
__global__ void kernel_apply_repetition_penalty(
    float* __restrict__ logits,
    int vocab_size,
    const uint32_t* __restrict__ recent_tokens,
    int n_recent,
    float penalty
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_recent) {
        uint32_t tid = recent_tokens[i];
        if (tid < (uint32_t)vocab_size) {
            for (int j = 0; j < i; ++j) {
                if (recent_tokens[j] == tid) return;
            }
            float v = logits[tid];
            logits[tid] = (v > 0.0f) ? (v / penalty) : (v * penalty);
        }
    }
}

int oktin_apply_repetition_penalty(
    float* d_logits,
    int vocab_size,
    const uint32_t* d_recent_tokens,
    int n_recent,
    float penalty
) {
    if (n_recent <= 0 || penalty <= 1.0f) return 0;
    int threads = 128;
    int blocks = (n_recent + threads - 1) / threads;
    kernel_apply_repetition_penalty<<<blocks, threads, 0, decode_stream()>>>(
        d_logits, vocab_size, d_recent_tokens, n_recent, penalty
    );
    return (int)cudaGetLastError();
}

// 7. embed_lookup_bf16: copy one BF16 embedding row into FP32 output buffer
__global__ void kernel_embed_lookup_bf16(
    const __nv_bfloat16* __restrict__ table,
    int token_id,
    int hidden,
    float* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        out[i] = oktin_bf16_to_f32(table[(size_t)token_id * hidden + i]);
    }
}

int oktin_embed_lookup_bf16(
    const void* d_table_bf16,
    int token_id,
    int hidden,
    float* d_out
) {
    int threads = 256;
    int blocks = (hidden + threads - 1) / threads;
    kernel_embed_lookup_bf16<<<blocks, threads, 0, decode_stream()>>>(
        (const __nv_bfloat16*)d_table_bf16,
        token_id,
        hidden,
        d_out
    );
    return (int)cudaGetLastError();
}

// 8. add_bias_f32: dst[i] += src[i] (supports BF16 bias or FP32 bias)
__global__ void kernel_add_bf16_bias(
    float* __restrict__ dst,
    const __nv_bfloat16* __restrict__ bias,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += oktin_bf16_to_f32(bias[i]);
    }
}

int oktin_add_bf16_bias(float* d_dst, const void* d_bias_bf16, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_add_bf16_bias<<<blocks, threads, 0, decode_stream()>>>(d_dst, (const __nv_bfloat16*)d_bias_bf16, n);
    return (int)cudaGetLastError();
}

// 9. add_inplace_f32: a[i] += b[i]
__global__ void kernel_add_inplace_f32(
    float* __restrict__ a,
    const float* __restrict__ b,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] += b[i];
    }
}

int oktin_add_inplace_f32(float* d_a, const float* d_b, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_add_inplace_f32<<<blocks, threads, 0, decode_stream()>>>(d_a, d_b, n);
    return (int)cudaGetLastError();
}

// 10. kv_append_f32: copy src[0..kv_dim] into cache[pos * kv_dim .. (pos+1) * kv_dim]
__global__ void kernel_kv_append_f32(
    float* __restrict__ cache,
    const float* __restrict__ src,
    int pos,
    int kv_dim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        cache[(size_t)pos * kv_dim + i] = src[i];
    }
}

int oktin_kv_append_f32(float* d_cache, const float* d_src, int pos, int kv_dim) {
    int threads = 256;
    int blocks = (kv_dim + threads - 1) / threads;
    kernel_kv_append_f32<<<blocks, threads, 0, decode_stream()>>>(d_cache, d_src, pos, kv_dim);
    return (int)cudaGetLastError();
}

// 10b. kv_append_bf16: convert FP32 k/v into BF16 cache[pos * kv_dim .. (pos+1) * kv_dim]
__global__ void kernel_kv_append_bf16(
    __nv_bfloat16* __restrict__ cache,
    const float* __restrict__ src,
    int pos,
    int kv_dim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        cache[(size_t)pos * kv_dim + i] = oktin_f32_to_bf16(src[i]);
    }
}

int oktin_kv_append_bf16(void* d_cache_bf16, const float* d_src, int pos, int kv_dim) {
    int threads = 256;
    int blocks = (kv_dim + threads - 1) / threads;
    kernel_kv_append_bf16<<<blocks, threads, 0, decode_stream()>>>((__nv_bfloat16*)d_cache_bf16, d_src, pos, kv_dim);
    return (int)cudaGetLastError();
}

// 11. bf16_gemv_fast: warp-per-row BF16 GEMV using 128-bit uint4 (8x BF16) LDG.128 loads
__global__ void kernel_bf16_gemv_fast(
    const __nv_bfloat16* __restrict__ weight, // [out_dim, in_dim]
    const float* __restrict__ x,              // [in_dim]
    float* __restrict__ out,                  // [out_dim]
    int out_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= out_dim) return;

    const __nv_bfloat16* w_row = weight + (size_t)warp_global * in_dim;
    float sum = 0.0f;

    if ((((uintptr_t)w_row & 15) == 0) && (((uintptr_t)x & 15) == 0) && ((in_dim & 7) == 0)) {
        int vec8 = in_dim >> 3;
        const uint4* w_u4 = (const uint4*)w_row;
        const float4* x_f4 = (const float4*)x;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (int col = lane; col < vec8; col += 32) {
            uint4 w8 = w_u4[col];
            float4 x0 = x_f4[col << 1];
            float4 x1 = x_f4[(col << 1) + 1];
            float2 w01 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.x));
            float2 w23 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.y));
            float2 w45 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.z));
            float2 w67 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.w));
            sum0 = fmaf(w01.x, x0.x, sum0);
            sum1 = fmaf(w01.y, x0.y, sum1);
            sum0 = fmaf(w23.x, x0.z, sum0);
            sum1 = fmaf(w23.y, x0.w, sum1);
            sum0 = fmaf(w45.x, x1.x, sum0);
            sum1 = fmaf(w45.y, x1.y, sum1);
            sum0 = fmaf(w67.x, x1.z, sum0);
            sum1 = fmaf(w67.y, x1.w, sum1);
        }
        sum = sum0 + sum1;
    } else if ((((uintptr_t)w_row & 3) == 0) && (((uintptr_t)x & 7) == 0)) {
        int vec_dim = in_dim >> 1;
        const __nv_bfloat162* w2 = (const __nv_bfloat162*)w_row;
        const float2* x2 = (const float2*)x;
        for (int col = lane; col < vec_dim; col += 32) {
            float2 wf = oktin_bf162_to_f32x2(w2[col]);
            float2 xf = x2[col];
            sum = fmaf(wf.x, xf.x, sum);
            sum = fmaf(wf.y, xf.y, sum);
        }
        if ((in_dim & 1) && lane == 0) {
            sum = fmaf(oktin_bf16_to_f32(w_row[in_dim - 1]), x[in_dim - 1], sum);
        }
    } else {
        for (int col = lane; col < in_dim; col += 32) {
            sum = fmaf(oktin_bf16_to_f32(w_row[col]), x[col], sum);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
        out[warp_global] = sum;
    }
}

int oktin_bf16_gemv_fast(
    const void* d_weight_bf16,
    const float* d_x,
    float* d_out,
    int out_dim,
    int in_dim
) {
    int warps_per_block = 4; // 128 threads/block
    int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
    kernel_bf16_gemv_fast<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
        (const __nv_bfloat16*)d_weight_bf16,
        d_x,
        d_out,
        out_dim,
        in_dim
    );
    return (int)cudaGetLastError();
}

// 12. q4_gemv_fast: in-situ symmetric group-wise 4-bit GEMV (group_size = 64)
// Packing: 2 weights per byte, lo = (q0 + 8), hi = (q1 + 8) << 4
// Scale: 1 BF16 scale per 64 weights (0.53125 bytes/weight — tighter than GGUF Q4_K_M!)
__global__ void kernel_q4_gemv_fast(
    const uint8_t* __restrict__ weight_q4,   // [out_dim, in_dim / 2]
    const __nv_bfloat16* __restrict__ scales, // [out_dim, in_dim / 64]
    const float* __restrict__ x,             // [in_dim]
    float* __restrict__ out,                 // [out_dim]
    int out_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= out_dim) return;

    int packed_u32 = in_dim >> 3;          // in_dim / 8 (4 packed bytes = 8 weights)
    int groups_per_row = in_dim >> 6;      // in_dim / 64 (8 u32 per group)
    const uint32_t* w_u32 = (const uint32_t*)(weight_q4 + (size_t)warp_global * (in_dim >> 1));
    const __nv_bfloat16* s_row = scales + (size_t)warp_global * groups_per_row;
    const float4* x4 = (const float4*)x;

    float sum = 0.0f;
    for (int col4 = lane; col4 < packed_u32; col4 += 32) {
        uint32_t p = __ldg(&w_u32[col4]);
        float s = oktin_bf16_to_f32(__ldg(&s_row[col4 >> 3]));
        float4 a = __ldg(&x4[col4 * 2]);
        float4 b = __ldg(&x4[col4 * 2 + 1]);

        float gs = 0.0f;
        gs = fmaf((float)((int)( p        & 0x0F) - 8), a.x, gs);
        gs = fmaf((float)((int)((p >>  4) & 0x0F) - 8), a.y, gs);
        gs = fmaf((float)((int)((p >>  8) & 0x0F) - 8), a.z, gs);
        gs = fmaf((float)((int)((p >> 12) & 0x0F) - 8), a.w, gs);
        gs = fmaf((float)((int)((p >> 16) & 0x0F) - 8), b.x, gs);
        gs = fmaf((float)((int)((p >> 20) & 0x0F) - 8), b.y, gs);
        gs = fmaf((float)((int)((p >> 24) & 0x0F) - 8), b.z, gs);
        gs = fmaf((float)((int)((p >> 28) & 0x0F) - 8), b.w, gs);
        sum = fmaf(gs, s, sum);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
        out[warp_global] = sum;
    }
}

int oktin_q4_gemv_fast(
    const uint8_t* d_weight_q4,
    const void* d_scales_bf16,
    const float* d_x,
    float* d_out,
    int out_dim,
    int in_dim
) {
    int warps_per_block = 4; // 128 threads/block
    int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
    kernel_q4_gemv_fast<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
        d_weight_q4,
        (const __nv_bfloat16*)d_scales_bf16,
        d_x,
        d_out,
        out_dim,
        in_dim
    );
    return (int)cudaGetLastError();
}

// 12b. q4_gemm_prefill: batched M>1 Q4_G64 x Q8_G64 DP4A GEMM (zero FP32 weight dequant,
// reads each weight uint2 ONCE across 8 prompt tokens simultaneously!)
__global__ void kernel_quantize_q8_g64_batch(
    const float* __restrict__ x,          // [batch_m, n]
    int2* __restrict__ out_pairs,         // [batch_m, n / 8]
    float* __restrict__ out_scales,       // [batch_m, n / 64]
    float* __restrict__ out_bias,         // [batch_m, n / 64]
    int batch_m,
    int n_groups
) {
    int g = blockIdx.x;
    int m = blockIdx.y;
    if (g >= n_groups || m >= batch_m) return;
    int t = threadIdx.x; // 0..63
    int lane = t & 31;
    int wid = t >> 5;
    int n = n_groups * 64;

    float v = x[(size_t)m * n + (size_t)g * 64 + t];
    float a = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
    }
    __shared__ float s_max[2];
    __shared__ int s_sum[2];
    __shared__ int8_t s_q[64];

    if (lane == 0) s_max[wid] = a;
    __syncthreads();

    float max_abs = fmaxf(s_max[0], s_max[1]);
    float scale = max_abs * (1.0f / 127.0f);
    float inv_scale = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;

    int q = __float2int_rn(v * inv_scale);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    s_q[t] = (int8_t)q;

    int qsum = q;
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffff, qsum, off);
    }
    if (lane == 0) s_sum[wid] = qsum;
    __syncthreads();

    size_t g_idx = (size_t)m * n_groups + (size_t)g;
    if (t == 0) {
        out_scales[g_idx] = scale;
        out_bias[g_idx] = -8.0f * (float)(s_sum[0] + s_sum[1]) * scale;
    }
    if (t < 8) {
        int b = t * 8;
        uint32_t xe = ((uint32_t)(uint8_t)s_q[b + 0])
                    | ((uint32_t)(uint8_t)s_q[b + 2] << 8)
                    | ((uint32_t)(uint8_t)s_q[b + 4] << 16)
                    | ((uint32_t)(uint8_t)s_q[b + 6] << 24);
        uint32_t xo = ((uint32_t)(uint8_t)s_q[b + 1])
                    | ((uint32_t)(uint8_t)s_q[b + 3] << 8)
                    | ((uint32_t)(uint8_t)s_q[b + 5] << 16)
                    | ((uint32_t)(uint8_t)s_q[b + 7] << 24);
        out_pairs[g_idx * 8 + t] = make_int2((int)xe, (int)xo);
    }
}

int oktin_quantize_q8_g64_batch(
    const float* d_x,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    int batch_m,
    int n
) {
    int n_groups = n >> 6;
    if (n_groups <= 0 || batch_m <= 0) return 0;
    dim3 grid(n_groups, batch_m);
    kernel_quantize_q8_g64_batch<<<grid, 64, 0, decode_stream()>>>(
        d_x, (int2*)d_out_pairs, d_out_scales, d_out_bias, batch_m, n_groups
    );
    return (int)cudaGetLastError();
}

// Fast 2D-tiled DP4A prefill GEMM: grid = (ceil(out_dim/4), ceil(batch_m/8))
// Each warp loads 1 weight row ONCE per tile of 8 tokens and computes all 8 dots via __dp4a.
__global__ void kernel_q4_gemm_dp4a_prefill(
    const uint8_t* __restrict__ weight_q4,    // [out_dim, in_dim / 2]
    const __nv_bfloat16* __restrict__ scales, // [out_dim, in_dim / 64]
    const int2* __restrict__ x_pairs,         // [batch_m, in_dim / 8]
    const float* __restrict__ x_scales,       // [batch_m, in_dim / 64]
    const float* __restrict__ x_bias,         // [batch_m, in_dim / 64]
    float* __restrict__ out,                  // [batch_m, out_dim]
    int batch_m,
    int out_dim,
    int in_dim
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int m0 = blockIdx.y * 8;
    if (row >= out_dim || m0 >= batch_m) return;
    int m_cnt = (batch_m - m0 < 8) ? (batch_m - m0) : 8;

    int packed_u64 = in_dim >> 4; // 8 bytes = 16 Q4 weights per uint2
    int groups_per_row = in_dim >> 6;
    const uint2* w_u64 = (const uint2*)(weight_q4 + (size_t)row * (in_dim >> 1));
    const __nv_bfloat16* s_row = scales + (size_t)row * groups_per_row;
    const int4* x_i4 = (const int4*)x_pairs;
    int i4_stride = packed_u64;
    bool is_group_leader = ((lane & 3) == 0);

    float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int col8 = lane; col8 < packed_u64; col8 += 32) {
        int g = col8 >> 2;
        uint2 pw = __ldg(&w_u64[col8]);
        int w_lo0 = (int)(pw.x & 0x0F0F0F0Fu);
        int w_hi0 = (int)((pw.x >> 4) & 0x0F0F0F0Fu);
        int w_lo1 = (int)(pw.y & 0x0F0F0F0Fu);
        int w_hi1 = (int)((pw.y >> 4) & 0x0F0F0F0Fu);
        float sw = oktin_bf16_to_f32(__ldg(&s_row[g]));

        for (int t = 0; t < m_cnt; ++t) {
            int4 xv = __ldg(&x_i4[(size_t)(m0 + t) * i4_stride + col8]);
            int dot = oktin_dp4a(w_lo0, xv.x, 0);
            dot = oktin_dp4a(w_hi0, xv.y, dot);
            dot = oktin_dp4a(w_lo1, xv.z, dot);
            dot = oktin_dp4a(w_hi1, xv.w, dot);
            size_t xg = (size_t)(m0 + t) * groups_per_row + g;
            float xs = __ldg(&x_scales[xg]);
            float xb = is_group_leader ? __ldg(&x_bias[xg]) : 0.0f;
            sums[t] = fmaf((float)dot * xs + xb, sw, sums[t]);
        }
    }

    for (int t = 0; t < m_cnt; ++t) {
        float v = sums[t];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (lane == 0) {
            out[(size_t)(m0 + t) * out_dim + row] = v;
        }
    }
}

// Double-buffered cp.async DP4A prefill GEMM (Ampere+ sm_80+; clean fallback on < sm_80).
// Overlaps global->shared weight loads with INT4xINT8 __dp4a math across M_TILE=8 tokens.
__global__ void kernel_q4_gemm_dp4a_prefill_async(
    const uint8_t* __restrict__ weight_q4,    // [out_dim, in_dim / 2]
    const __nv_bfloat16* __restrict__ scales, // [out_dim, in_dim / 64]
    const int2* __restrict__ x_pairs,         // [batch_m, in_dim / 8]
    const float* __restrict__ x_scales,       // [batch_m, in_dim / 64]
    const float* __restrict__ x_bias,         // [batch_m, in_dim / 64]
    float* __restrict__ out,                  // [batch_m, out_dim]
    int batch_m,
    int out_dim,
    int in_dim
) {
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_in_block;
    int m0 = blockIdx.y * 8;
    if (row >= out_dim || m0 >= batch_m) return;
    int m_cnt = (batch_m - m0 < 8) ? (batch_m - m0) : 8;

    int packed_u64 = in_dim >> 4; // 8 bytes = 16 Q4 weights per uint2
    int groups_per_row = in_dim >> 6;
    const uint2* w_u64 = (const uint2*)(weight_q4 + (size_t)row * (in_dim >> 1));
    const __nv_bfloat16* s_row = scales + (size_t)row * groups_per_row;
    const int4* x_i4 = (const int4*)x_pairs;
    int i4_stride = packed_u64;
    bool is_group_leader = ((lane & 3) == 0);

    float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint2 s_w[2][4][32];
    int n_steps = (packed_u64 + 31) >> 5;
    int stage = 0;

    // Prologue: issue 8-byte async load for step 0
    if (n_steps > 0) {
        int col8 = lane;
        if (col8 < packed_u64) {
            oktin_cp_async_u64(&s_w[0][warp_in_block][lane], &w_u64[col8]);
        }
        oktin_cp_async_commit();
    }

    for (int step = 0; step < n_steps; ++step) {
        int next_stage = stage ^ 1;
        int next_col8 = (step + 1) * 32 + lane;
        bool has_next = (step + 1 < n_steps);
        if (has_next && next_col8 < packed_u64) {
            oktin_cp_async_u64(&s_w[next_stage][warp_in_block][lane], &w_u64[next_col8]);
        }
        oktin_cp_async_commit();
        oktin_cp_async_wait_group<1>();

        int col8 = step * 32 + lane;
        if (col8 < packed_u64) {
            int g = col8 >> 2;
            uint2 pw = s_w[stage][warp_in_block][lane];
            int w_lo0 = (int)(pw.x & 0x0F0F0F0Fu);
            int w_hi0 = (int)((pw.x >> 4) & 0x0F0F0F0Fu);
            int w_lo1 = (int)(pw.y & 0x0F0F0F0Fu);
            int w_hi1 = (int)((pw.y >> 4) & 0x0F0F0F0Fu);
            float sw = oktin_bf16_to_f32(__ldg(&s_row[g]));

            for (int t = 0; t < m_cnt; ++t) {
                int4 xv = __ldg(&x_i4[(size_t)(m0 + t) * i4_stride + col8]);
                int dot = oktin_dp4a(w_lo0, xv.x, 0);
                dot = oktin_dp4a(w_hi0, xv.y, dot);
                dot = oktin_dp4a(w_lo1, xv.z, dot);
                dot = oktin_dp4a(w_hi1, xv.w, dot);
                size_t xg = (size_t)(m0 + t) * groups_per_row + g;
                float xs = __ldg(&x_scales[xg]);
                float xb = is_group_leader ? __ldg(&x_bias[xg]) : 0.0f;
                sums[t] = fmaf((float)dot * xs + xb, sw, sums[t]);
            }
        }
        stage = next_stage;
    }
    oktin_cp_async_wait_group<0>();
#else
    for (int col8 = lane; col8 < packed_u64; col8 += 32) {
        int g = col8 >> 2;
        uint2 pw = __ldg(&w_u64[col8]);
        int w_lo0 = (int)(pw.x & 0x0F0F0F0Fu);
        int w_hi0 = (int)((pw.x >> 4) & 0x0F0F0F0Fu);
        int w_lo1 = (int)(pw.y & 0x0F0F0F0Fu);
        int w_hi1 = (int)((pw.y >> 4) & 0x0F0F0F0Fu);
        float sw = oktin_bf16_to_f32(__ldg(&s_row[g]));

        for (int t = 0; t < m_cnt; ++t) {
            int4 xv = __ldg(&x_i4[(size_t)(m0 + t) * i4_stride + col8]);
            int dot = oktin_dp4a(w_lo0, xv.x, 0);
            dot = oktin_dp4a(w_hi0, xv.y, dot);
            dot = oktin_dp4a(w_lo1, xv.z, dot);
            dot = oktin_dp4a(w_hi1, xv.w, dot);
            size_t xg = (size_t)(m0 + t) * groups_per_row + g;
            float xs = __ldg(&x_scales[xg]);
            float xb = is_group_leader ? __ldg(&x_bias[xg]) : 0.0f;
            sums[t] = fmaf((float)dot * xs + xb, sw, sums[t]);
        }
    }
#endif

    for (int t = 0; t < m_cnt; ++t) {
        float v = sums[t];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (lane == 0) {
            out[(size_t)(m0 + t) * out_dim + row] = v;
        }
    }
}

int oktin_q4_gemm_dp4a_prefill_async(
    const uint8_t* d_weight_q4,
    const void* d_scales_bf16,
    const void* d_x_pairs,
    const float* d_x_scales,
    const float* d_x_bias,
    float* d_out,
    int batch_m,
    int out_dim,
    int in_dim
) {
    int warps_per_block = 4;
    dim3 grid((out_dim + warps_per_block - 1) / warps_per_block, (batch_m + 7) / 8);
    kernel_q4_gemm_dp4a_prefill_async<<<grid, warps_per_block * 32, 0, decode_stream()>>>(
        d_weight_q4,
        (const __nv_bfloat16*)d_scales_bf16,
        (const int2*)d_x_pairs,
        d_x_scales,
        d_x_bias,
        d_out,
        batch_m,
        out_dim,
        in_dim
    );
    return (int)cudaGetLastError();
}

int oktin_q4_gemm_dp4a_prefill(
    const uint8_t* d_weight_q4,
    const void* d_scales_bf16,
    const void* d_x_pairs,
    const float* d_x_scales,
    const float* d_x_bias,
    float* d_out,
    int batch_m,
    int out_dim,
    int in_dim
) {
    if (in_dim >= 512 && (in_dim & 255) == 0 && batch_m >= 8) {
        return oktin_q4_gemm_dp4a_prefill_async(
            d_weight_q4, d_scales_bf16, d_x_pairs, d_x_scales, d_x_bias,
            d_out, batch_m, out_dim, in_dim
        );
    }
    int warps_per_block = 4;
    dim3 grid((out_dim + warps_per_block - 1) / warps_per_block, (batch_m + 7) / 8);
    kernel_q4_gemm_dp4a_prefill<<<grid, warps_per_block * 32, 0, decode_stream()>>>(
        d_weight_q4,
        (const __nv_bfloat16*)d_scales_bf16,
        (const int2*)d_x_pairs,
        d_x_scales,
        d_x_bias,
        d_out,
        batch_m,
        out_dim,
        in_dim
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_q4_gemm_prefill(
    const uint8_t* __restrict__ weight_q4,    // [out_dim, in_dim / 2]
    const __nv_bfloat16* __restrict__ scales, // [out_dim, in_dim / 64]
    const float* __restrict__ x,              // [batch_m, in_dim]
    float* __restrict__ out,                  // [batch_m, out_dim]
    int batch_m,
    int out_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= out_dim) return;

    int packed_u32 = in_dim >> 3;
    int groups_per_row = in_dim >> 6;
    const uint32_t* w_u32 = (const uint32_t*)(weight_q4 + (size_t)warp_global * (in_dim >> 1));
    const __nv_bfloat16* s_row = scales + (size_t)warp_global * groups_per_row;

    // Tile across batch tokens in chunks of 8 in registers so each weight word is loaded once
    for (int m0 = 0; m0 < batch_m; m0 += 8) {
        int m_cnt = (batch_m - m0 < 8) ? (batch_m - m0) : 8;
        float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int col4 = lane; col4 < packed_u32; col4 += 32) {
            uint32_t p = __ldg(&w_u32[col4]);
            float s = oktin_bf16_to_f32(__ldg(&s_row[col4 >> 3]));
            float w0 = (float)((int)( p        & 0x0F) - 8) * s;
            float w1 = (float)((int)((p >>  4) & 0x0F) - 8) * s;
            float w2 = (float)((int)((p >>  8) & 0x0F) - 8) * s;
            float w3 = (float)((int)((p >> 12) & 0x0F) - 8) * s;
            float w4 = (float)((int)((p >> 16) & 0x0F) - 8) * s;
            float w5 = (float)((int)((p >> 20) & 0x0F) - 8) * s;
            float w6 = (float)((int)((p >> 24) & 0x0F) - 8) * s;
            float w7 = (float)((int)((p >> 28) & 0x0F) - 8) * s;
            for (int t = 0; t < m_cnt; ++t) {
                const float4* x4 = (const float4*)(x + (size_t)(m0 + t) * in_dim);
                float4 a = __ldg(&x4[col4 * 2]);
                float4 b = __ldg(&x4[col4 * 2 + 1]);
                float acc = sums[t];
                acc = fmaf(w0, a.x, acc);
                acc = fmaf(w1, a.y, acc);
                acc = fmaf(w2, a.z, acc);
                acc = fmaf(w3, a.w, acc);
                acc = fmaf(w4, b.x, acc);
                acc = fmaf(w5, b.y, acc);
                acc = fmaf(w6, b.z, acc);
                acc = fmaf(w7, b.w, acc);
                sums[t] = acc;
            }
        }
        for (int t = 0; t < m_cnt; ++t) {
            float v = sums[t];
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffff, v, offset);
            }
            if (lane == 0) {
                out[(size_t)(m0 + t) * out_dim + warp_global] = v;
            }
        }
    }
}

int oktin_q4_gemm_prefill(
    const uint8_t* d_weight_q4,
    const void* d_scales_bf16,
    const float* d_x,
    float* d_out,
    int batch_m,
    int out_dim,
    int in_dim
) {
    int warps_per_block = 4;
    int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
    kernel_q4_gemm_prefill<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
        d_weight_q4,
        (const __nv_bfloat16*)d_scales_bf16,
        d_x,
        d_out,
        batch_m,
        out_dim,
        in_dim
    );
    return (int)cudaGetLastError();
}

// =========================================================================
// CUDA Graph-safe device-param kernels: d_params = {token_id, pos, seq_len}
// =========================================================================
__global__ void kernel_embed_lookup_bf16_g(
    const __nv_bfloat16* __restrict__ table,
    const int* __restrict__ d_params,
    int vocab,
    int hidden,
    float* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        int tid = d_params[0] % vocab;
        if (tid < 0) tid += vocab;
        out[i] = oktin_bf16_to_f32(table[(size_t)tid * hidden + i]);
    }
}

int oktin_embed_lookup_bf16_g(
    const void* d_table_bf16,
    const int* d_params,
    int vocab,
    int hidden,
    float* d_out
) {
    int threads = 256;
    int blocks = (hidden + threads - 1) / threads;
    kernel_embed_lookup_bf16_g<<<blocks, threads, 0, decode_stream()>>>(
        (const __nv_bfloat16*)d_table_bf16, d_params, vocab, hidden, d_out
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_embed_lookup_q4_g(
    const uint8_t* __restrict__ table_q4,
    const __nv_bfloat16* __restrict__ scales_bf16,
    const int* __restrict__ d_params,
    int vocab,
    int hidden,
    float* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        int tid = d_params[0] % vocab;
        if (tid < 0) tid += vocab;
        int packed_per_row = hidden >> 1;
        int groups_per_row = hidden >> 6;
        uint8_t byte = table_q4[(size_t)tid * packed_per_row + (i >> 1)];
        int q = (i & 1) ? (((byte >> 4) & 0x0F) - 8) : ((byte & 0x0F) - 8);
        float s = oktin_bf16_to_f32(scales_bf16[(size_t)tid * groups_per_row + (i >> 6)]);
        out[i] = (float)q * s;
    }
}

__global__ void kernel_embed_lookup_q4(
    const uint8_t* __restrict__ table_q4,
    const __nv_bfloat16* __restrict__ scales_bf16,
    int token_id,
    int hidden,
    float* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        int tid = token_id < 0 ? 0 : token_id;
        int packed_per_row = hidden >> 1;
        int groups_per_row = hidden >> 6;
        uint8_t byte = table_q4[(size_t)tid * packed_per_row + (i >> 1)];
        int q = (i & 1) ? (((byte >> 4) & 0x0F) - 8) : ((byte & 0x0F) - 8);
        float s = oktin_bf16_to_f32(scales_bf16[(size_t)tid * groups_per_row + (i >> 6)]);
        out[i] = (float)q * s;
    }
}

int oktin_embed_lookup_q4(
    const uint8_t* d_table_q4,
    const void* d_scales_bf16,
    int token_id,
    int hidden,
    float* d_out
) {
    if (token_id < 0 || hidden <= 0) return -1;
    int threads = 256;
    int blocks = (hidden + threads - 1) / threads;
    kernel_embed_lookup_q4<<<blocks, threads, 0, decode_stream()>>>(
        d_table_q4, (const __nv_bfloat16*)d_scales_bf16, token_id, hidden, d_out
    );
    return (int)cudaGetLastError();
}

int oktin_embed_lookup_q4_g(
    const uint8_t* d_table_q4,
    const void* d_scales_bf16,
    const int* d_params,
    int vocab,
    int hidden,
    float* d_out
) {
    int threads = 256;
    int blocks = (hidden + threads - 1) / threads;
    kernel_embed_lookup_q4_g<<<blocks, threads, 0, decode_stream()>>>(
        d_table_q4, (const __nv_bfloat16*)d_scales_bf16, d_params, vocab, hidden, d_out
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_rope_apply_g(
    float* __restrict__ vec,
    int num_heads,
    int head_dim,
    const int* __restrict__ d_params,
    float theta
) {
    int h = blockIdx.x;
    int idx = threadIdx.x;
    int half = head_dim / 2;
    if (h >= num_heads || idx >= half) return;

    int pos = d_params[1];
    float* head_ptr = vec + (size_t)h * head_dim;
    float freq = 1.0f / powf(theta, (2.0f * (float)idx) / (float)head_dim);
    float angle = (float)pos * freq;
    float cos_a = cosf(angle);
    float sin_a = sinf(angle);

    float x0 = head_ptr[idx];
    float x1 = head_ptr[idx + half];
    head_ptr[idx] = x0 * cos_a - x1 * sin_a;
    head_ptr[idx + half] = x1 * cos_a + x0 * sin_a;
}

int oktin_rope_apply_g(
    float* d_vec,
    int num_heads,
    int head_dim,
    const int* d_params,
    float theta
) {
    int half = head_dim / 2;
    if (half <= 0) return 0;
    kernel_rope_apply_g<<<num_heads, half, 0, decode_stream()>>>(
        d_vec, num_heads, head_dim, d_params, theta
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_kv_append_bf16_g(
    __nv_bfloat16* __restrict__ cache,
    const float* __restrict__ src,
    const int* __restrict__ d_params,
    int kv_dim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        int pos = d_params[1];
        cache[(size_t)pos * kv_dim + i] = oktin_f32_to_bf16(src[i]);
    }
}

int oktin_kv_append_bf16_g(void* d_cache_bf16, const float* d_src, const int* d_params, int kv_dim) {
    int threads = 256;
    int blocks = (kv_dim + threads - 1) / threads;
    kernel_kv_append_bf16_g<<<blocks, threads, 0, decode_stream()>>>(
        (__nv_bfloat16*)d_cache_bf16, d_src, d_params, kv_dim
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_gqa_attention_kv_bf16_g(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int* __restrict__ d_params,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;

    int h = blockIdx.x;
    if (h >= num_heads) return;

    int seq_len = d_params[2];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int kv_stride = num_kv_heads * head_dim;

    const float* q_head = q + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;

    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const __nv_bfloat16* k_head = k_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const __nv_bfloat16* v_head = v_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], oktin_bf16_to_f32(__ldg(&k_head[lane + i * 32])), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;

        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);

        for (int i = 0; i < n_items; ++i) {
            acc[i] = fmaf(exp_cur, oktin_bf16_to_f32(__ldg(&v_head[lane + i * 32])), acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];

    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) {
                g_max = s_max[w];
            }
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

int oktin_gqa_attention_kv_bf16_g(
    const float* d_q,
    const void* d_k_cache_bf16,
    const void* d_v_cache_bf16,
    float* d_out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int* d_params,
    float scale
) {
    if (head_dim <= 0 || head_dim > 256) return -1;
    kernel_gqa_attention_kv_bf16_g<<<num_heads, 256, 0, decode_stream()>>>(
        d_q,
        (const __nv_bfloat16*)d_k_cache_bf16,
        (const __nv_bfloat16*)d_v_cache_bf16,
        d_out,
        num_heads,
        num_kv_heads,
        head_dim,
        d_params,
        scale
    );
    return (int)cudaGetLastError();
}

// Fused GQA attention + Q8_G64 quantization (for head_dim == 64 or 128, i.e. 1 or 2 groups/head).
// Eliminates global write/read of d_attn and removes 28-36 kernel launches per token.
__global__ void kernel_gqa_attention_kv_bf16_q8_g(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    int2* __restrict__ out_pairs,
    float* __restrict__ out_scales,
    float* __restrict__ out_bias,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int* __restrict__ d_params,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;

    int h = blockIdx.x;
    if (h >= num_heads) return;

    int seq_len = d_params[2];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int kv_stride = num_kv_heads * head_dim;

    const float* q_head = q + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;

    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const __nv_bfloat16* k_head = k_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const __nv_bfloat16* v_head = v_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], oktin_bf16_to_f32(__ldg(&k_head[lane + i * 32])), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;

        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);

        for (int i = 0; i < n_items; ++i) {
            acc[i] = fmaf(exp_cur, oktin_bf16_to_f32(__ldg(&v_head[lane + i * 32])), acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];

    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    float out_val = 0.0f;
    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) {
                g_max = s_max[w];
            }
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out_val = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
    __syncthreads();
    // Reuse s_acc[0] to hold head_dim output floats for fused Q8_G64 quantization
    if (tid < head_dim) {
        s_acc[0][tid] = out_val;
    }
    __syncthreads();

    int groups_per_head = head_dim >> 6;
    if (warp_id < groups_per_head) {
        int g_global = h * groups_per_head + warp_id;
        int base = warp_id * 64;
        float v0 = s_acc[0][base + lane * 2];
        float v1 = s_acc[0][base + lane * 2 + 1];
        float a = fmaxf(fabsf(v0), fabsf(v1));
        for (int off = 16; off > 0; off >>= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
        }
        float qscale = a * (1.0f / 127.0f);
        float inv_scale = (a > 0.0f) ? (127.0f / a) : 0.0f;
        int q0 = __float2int_rn(v0 * inv_scale);
        int q1 = __float2int_rn(v1 * inv_scale);
        if (q0 > 127) q0 = 127;
        if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127;
        if (q1 < -127) q1 = -127;

        int qsum = q0 + q1;
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_xor_sync(0xffffffff, qsum, off);
        }
        if (lane == 0) {
            out_scales[g_global] = qscale;
            out_bias[g_global] = -8.0f * (float)qsum * qscale;
        }
        uint32_t e0 = (uint32_t)(uint8_t)(int8_t)q0;
        uint32_t o0 = (uint32_t)(uint8_t)(int8_t)q1;
        uint32_t e1 = __shfl_down_sync(0xffffffff, e0, 1);
        uint32_t e2 = __shfl_down_sync(0xffffffff, e0, 2);
        uint32_t e3 = __shfl_down_sync(0xffffffff, e0, 3);
        uint32_t o1 = __shfl_down_sync(0xffffffff, o0, 1);
        uint32_t o2 = __shfl_down_sync(0xffffffff, o0, 2);
        uint32_t o3 = __shfl_down_sync(0xffffffff, o0, 3);
        if ((lane & 3) == 0) {
            uint32_t xe = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
            uint32_t xo = o0 | (o1 << 8) | (o2 << 16) | (o3 << 24);
            out_pairs[(size_t)g_global * 8 + (lane >> 2)] = make_int2((int)xe, (int)xo);
        }
    }
}

int oktin_gqa_attention_kv_bf16_q8_g(
    const float* d_q,
    const void* d_k_cache_bf16,
    const void* d_v_cache_bf16,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int* d_params,
    float scale
) {
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 63) != 0) return -1;
    kernel_gqa_attention_kv_bf16_q8_g<<<num_heads, 256, 0, decode_stream()>>>(
        d_q,
        (const __nv_bfloat16*)d_k_cache_bf16,
        (const __nv_bfloat16*)d_v_cache_bf16,
        (int2*)d_out_pairs,
        d_out_scales,
        d_out_bias,
        num_heads,
        num_kv_heads,
        head_dim,
        d_params,
        scale
    );
    return (int)cudaGetLastError();
}

// =========================================================================
// High-throughput DP4A Q4xQ8, Fused Layer Kernels, Multi-Block Argmax,
// Pinned Host Memory, and True Batched GPU Prefill Kernels
// =========================================================================

int oktin_cuda_host_alloc(void** host_ptr, size_t bytes) {
    return (int)cudaMallocHost(host_ptr, bytes);
}

int oktin_cuda_host_free(void* host_ptr) {
    return host_ptr ? (int)cudaFreeHost(host_ptr) : 0;
}

// 13. quantize_q8_g64: quantize FP32 vector [n] (n % 64 == 0) into de-interleaved int2 pairs
// plus per-group scale and precomputed bias (-8 * sum(q) * scale) to eliminate -8 in inner DP4A loop.
__global__ void kernel_quantize_q8_g64(
    const float* __restrict__ x,
    int2* __restrict__ out_pairs,
    float* __restrict__ out_scales,
    float* __restrict__ out_bias,
    int n_groups
) {
    int g = blockIdx.x;
    if (g >= n_groups) return;
    int t = threadIdx.x; // 0..63
    int lane = t & 31;
    int wid = t >> 5;

    float v = x[(size_t)g * 64 + t];
    float a = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
    }
    __shared__ float s_max[2];
    __shared__ int s_sum[2];
    __shared__ int8_t s_q[64];

    if (lane == 0) s_max[wid] = a;
    __syncthreads();

    float max_abs = fmaxf(s_max[0], s_max[1]);
    float scale = max_abs * (1.0f / 127.0f);
    float inv_scale = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;

    int q = __float2int_rn(v * inv_scale);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    s_q[t] = (int8_t)q;

    int qsum = q;
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffff, qsum, off);
    }
    if (lane == 0) s_sum[wid] = qsum;
    __syncthreads();

    if (t == 0) {
        out_scales[g] = scale;
        out_bias[g] = -8.0f * (float)(s_sum[0] + s_sum[1]) * scale;
    }
    if (t < 8) {
        int b = t * 8;
        uint32_t xe = ((uint32_t)(uint8_t)s_q[b + 0])
                    | ((uint32_t)(uint8_t)s_q[b + 2] << 8)
                    | ((uint32_t)(uint8_t)s_q[b + 4] << 16)
                    | ((uint32_t)(uint8_t)s_q[b + 6] << 24);
        uint32_t xo = ((uint32_t)(uint8_t)s_q[b + 1])
                    | ((uint32_t)(uint8_t)s_q[b + 3] << 8)
                    | ((uint32_t)(uint8_t)s_q[b + 5] << 16)
                    | ((uint32_t)(uint8_t)s_q[b + 7] << 24);
        out_pairs[(size_t)g * 8 + t] = make_int2((int)xe, (int)xo);
    }
}

int oktin_quantize_q8_g64(
    const float* d_x,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    int n
) {
    int n_groups = n >> 6;
    if (n_groups <= 0) return 0;
    kernel_quantize_q8_g64<<<n_groups, 64, 0, decode_stream()>>>(
        d_x, (int2*)d_out_pairs, d_out_scales, d_out_bias, n_groups
    );
    return (int)cudaGetLastError();
}

// 14. q4_gemv_dp4a: 2-rows-per-warp 64-bit vectorized (uint2 = 16 weights/iter) INT8 DP4A GEMV
// with optional fused BF16 bias. Achieves 100% warp lane utilization on hidden=1536 & 2048.
__global__ void kernel_q4_gemv_dp4a(
    const uint8_t* __restrict__ weight_q4,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ bias, // nullable
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int out_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int row0 = warp_global * 2;
    if (row0 >= out_dim) return;
    int row1 = row0 + 1;
    bool has_row1 = (row1 < out_dim);

    int packed_u64 = in_dim >> 4; // 8 bytes = 16 weights per uint2
    int groups_per_row = in_dim >> 6;
    size_t row_bytes = (size_t)(in_dim >> 1);
    const uint2* w0 = (const uint2*)(weight_q4 + (size_t)row0 * row_bytes);
    const __nv_bfloat16* s0 = scales + (size_t)row0 * groups_per_row;
    const uint2* w1 = has_row1 ? (const uint2*)(weight_q4 + (size_t)row1 * row_bytes) : w0;
    const __nv_bfloat16* s1 = has_row1 ? (scales + (size_t)row1 * groups_per_row) : s0;
    const int4* x_i4 = (const int4*)x_pairs; // 16 bytes = 2x int2 = 16 INT8 activations

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    bool is_group_leader = ((lane & 3) == 0);

    for (int col8 = lane; col8 < packed_u64; col8 += 32) {
        int g = col8 >> 2; // 4 uint2 per 64-weight group
        int4 xv = __ldg(&x_i4[col8]);
        float xs = __ldg(&x_scales[g]);
        float xb = is_group_leader ? __ldg(&x_bias[g]) : 0.0f;

        uint2 p0 = __ldg(&w0[col8]);
        int dot0 = oktin_dp4a((int)(p0.x & 0x0F0F0F0Fu), xv.x, 0);
        dot0 = oktin_dp4a((int)((p0.x >> 4) & 0x0F0F0F0Fu), xv.y, dot0);
        dot0 = oktin_dp4a((int)(p0.y & 0x0F0F0F0Fu), xv.z, dot0);
        dot0 = oktin_dp4a((int)((p0.y >> 4) & 0x0F0F0F0Fu), xv.w, dot0);
        float sw0 = oktin_bf16_to_f32(__ldg(&s0[g]));
        sum0 = fmaf((float)dot0 * xs + xb, sw0, sum0);

        if (has_row1) {
            uint2 p1 = __ldg(&w1[col8]);
            int dot1 = oktin_dp4a((int)(p1.x & 0x0F0F0F0Fu), xv.x, 0);
            dot1 = oktin_dp4a((int)((p1.x >> 4) & 0x0F0F0F0Fu), xv.y, dot1);
            dot1 = oktin_dp4a((int)(p1.y & 0x0F0F0F0Fu), xv.z, dot1);
            dot1 = oktin_dp4a((int)((p1.y >> 4) & 0x0F0F0F0Fu), xv.w, dot1);
            float sw1 = oktin_bf16_to_f32(__ldg(&s1[g]));
            sum1 = fmaf((float)dot1 * xs + xb, sw1, sum1);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        sum0 += __shfl_down_sync(0xffffffff, sum0, off);
        sum1 += __shfl_down_sync(0xffffffff, sum1, off);
    }
    if (lane == 0) {
        if (bias != nullptr) {
            sum0 += oktin_bf16_to_f32(__ldg(&bias[row0]));
            if (has_row1) sum1 += oktin_bf16_to_f32(__ldg(&bias[row1]));
        }
        out[row0] = sum0;
        if (has_row1) out[row1] = sum1;
    }
}

// 128-bit (uint4) coalesced Q4_G64 x Q8_G64 DP4A GEMV: 32 Q4 weights per load.
__global__ void kernel_q4_gemv_dp4a_u128(
    const uint8_t* __restrict__ weight_q4,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ bias, // nullable
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int out_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int row0 = warp_global * 2;
    if (row0 >= out_dim) return;
    int row1 = row0 + 1;
    bool has_row1 = (row1 < out_dim);

    int packed_u128 = in_dim >> 5; // 16 bytes = 32 weights per uint4
    int groups_per_row = in_dim >> 6;
    size_t row_bytes = (size_t)(in_dim >> 1);
    const uint4* w0 = (const uint4*)(weight_q4 + (size_t)row0 * row_bytes);
    const __nv_bfloat16* s0 = scales + (size_t)row0 * groups_per_row;
    const uint4* w1 = has_row1 ? (const uint4*)(weight_q4 + (size_t)row1 * row_bytes) : w0;
    const __nv_bfloat16* s1 = has_row1 ? (scales + (size_t)row1 * groups_per_row) : s0;
    const int4* x_i4 = (const int4*)x_pairs;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    bool is_group_leader = ((lane & 1) == 0);

    for (int col16 = lane; col16 < packed_u128; col16 += 32) {
        int col8_a = col16 * 2;
        int g = col16 >> 1; // 2 uint4 per 64-weight group
        int4 xva = __ldg(&x_i4[col8_a]);
        int4 xvb = __ldg(&x_i4[col8_a + 1]);
        float xs = __ldg(&x_scales[g]);
        float xb = is_group_leader ? __ldg(&x_bias[g]) : 0.0f;

        uint4 p0 = __ldg(&w0[col16]);
        int dot0 = oktin_dp4a((int)(p0.x & 0x0F0F0F0Fu), xva.x, 0);
        dot0 = oktin_dp4a((int)((p0.x >> 4) & 0x0F0F0F0Fu), xva.y, dot0);
        dot0 = oktin_dp4a((int)(p0.y & 0x0F0F0F0Fu), xva.z, dot0);
        dot0 = oktin_dp4a((int)((p0.y >> 4) & 0x0F0F0F0Fu), xva.w, dot0);
        dot0 = oktin_dp4a((int)(p0.z & 0x0F0F0F0Fu), xvb.x, dot0);
        dot0 = oktin_dp4a((int)((p0.z >> 4) & 0x0F0F0F0Fu), xvb.y, dot0);
        dot0 = oktin_dp4a((int)(p0.w & 0x0F0F0F0Fu), xvb.z, dot0);
        dot0 = oktin_dp4a((int)((p0.w >> 4) & 0x0F0F0F0Fu), xvb.w, dot0);
        float sw0 = oktin_bf16_to_f32(__ldg(&s0[g]));
        sum0 = fmaf((float)dot0 * xs + xb, sw0, sum0);

        if (has_row1) {
            uint4 p1 = __ldg(&w1[col16]);
            int dot1 = oktin_dp4a((int)(p1.x & 0x0F0F0F0Fu), xva.x, 0);
            dot1 = oktin_dp4a((int)((p1.x >> 4) & 0x0F0F0F0Fu), xva.y, dot1);
            dot1 = oktin_dp4a((int)(p1.y & 0x0F0F0F0Fu), xva.z, dot1);
            dot1 = oktin_dp4a((int)((p1.y >> 4) & 0x0F0F0F0Fu), xva.w, dot1);
            dot1 = oktin_dp4a((int)(p1.z & 0x0F0F0F0Fu), xvb.x, dot1);
            dot1 = oktin_dp4a((int)((p1.z >> 4) & 0x0F0F0F0Fu), xvb.y, dot1);
            dot1 = oktin_dp4a((int)(p1.w & 0x0F0F0F0Fu), xvb.z, dot1);
            dot1 = oktin_dp4a((int)((p1.w >> 4) & 0x0F0F0F0Fu), xvb.w, dot1);
            float sw1 = oktin_bf16_to_f32(__ldg(&s1[g]));
            sum1 = fmaf((float)dot1 * xs + xb, sw1, sum1);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        sum0 += __shfl_down_sync(0xffffffff, sum0, off);
        sum1 += __shfl_down_sync(0xffffffff, sum1, off);
    }
    if (lane == 0) {
        if (bias != nullptr) {
            sum0 += oktin_bf16_to_f32(__ldg(&bias[row0]));
            if (has_row1) sum1 += oktin_bf16_to_f32(__ldg(&bias[row1]));
        }
        out[row0] = sum0;
        if (has_row1) out[row1] = sum1;
    }
}

int oktin_q4_gemv_dp4a(
    const uint8_t* d_weight_q4,
    const void* d_scales_bf16,
    const void* d_bias_bf16,
    const void* d_x_pairs,
    const float* d_x_scales,
    const float* d_x_bias,
    float* d_out,
    int out_dim,
    int in_dim
) {
    int warps_needed = (out_dim + 1) / 2;
    int warps_per_block = 4;
    int blocks = (warps_needed + warps_per_block - 1) / warps_per_block;
    // Dispatch u128 for multiples of 1024, or large inner dims (>= 4096, e.g. down_proj)
    // where almost every warp iteration is 100% full.
    if (((in_dim & 1023) == 0 && in_dim >= 1024) || ((in_dim & 63) == 0 && in_dim >= 4096)) {
        kernel_q4_gemv_dp4a_u128<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
            d_weight_q4,
            (const __nv_bfloat16*)d_scales_bf16,
            (const __nv_bfloat16*)d_bias_bf16,
            (const int2*)d_x_pairs,
            d_x_scales,
            d_x_bias,
            d_out,
            out_dim,
            in_dim
        );
    } else {
        kernel_q4_gemv_dp4a<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
            d_weight_q4,
            (const __nv_bfloat16*)d_scales_bf16,
            (const __nv_bfloat16*)d_bias_bf16,
            (const int2*)d_x_pairs,
            d_x_scales,
            d_x_bias,
            d_out,
            out_dim,
            in_dim
        );
    }
    return (int)cudaGetLastError();
}

// 15. q4_gemv_qkv_dp4a: fused Q + K + V projection + optional biases in a single launch.
__global__ void kernel_q4_gemv_qkv_dp4a(
    const uint8_t* __restrict__ qw, const __nv_bfloat16* __restrict__ qs, const __nv_bfloat16* __restrict__ qb,
    const uint8_t* __restrict__ kw, const __nv_bfloat16* __restrict__ ks, const __nv_bfloat16* __restrict__ kb,
    const uint8_t* __restrict__ vw, const __nv_bfloat16* __restrict__ vs, const __nv_bfloat16* __restrict__ vb,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v,
    int q_dim,
    int kv_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int row0 = warp_global * 2;
    int total_rows = q_dim + kv_dim + kv_dim;
    if (row0 >= total_rows) return;

    const uint8_t* w_base;
    const __nv_bfloat16* s_base;
    const __nv_bfloat16* b_base;
    float* out_base;
    int local_row;
    int local_dim;
    if (row0 < q_dim) {
        w_base = qw; s_base = qs; b_base = qb; out_base = d_q;
        local_row = row0; local_dim = q_dim;
    } else if (row0 < q_dim + kv_dim) {
        w_base = kw; s_base = ks; b_base = kb; out_base = d_k;
        local_row = row0 - q_dim; local_dim = kv_dim;
    } else {
        w_base = vw; s_base = vs; b_base = vb; out_base = d_v;
        local_row = row0 - q_dim - kv_dim; local_dim = kv_dim;
    }
    int local_row1 = local_row + 1;
    bool has_row1 = (local_row1 < local_dim);

    int packed_u64 = in_dim >> 4;
    int groups_per_row = in_dim >> 6;
    size_t row_bytes = (size_t)(in_dim >> 1);
    const uint2* w0 = (const uint2*)(w_base + (size_t)local_row * row_bytes);
    const __nv_bfloat16* s0 = s_base + (size_t)local_row * groups_per_row;
    const uint2* w1 = has_row1 ? (const uint2*)(w_base + (size_t)local_row1 * row_bytes) : w0;
    const __nv_bfloat16* s1 = has_row1 ? (s_base + (size_t)local_row1 * groups_per_row) : s0;
    const int4* x_i4 = (const int4*)x_pairs;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    bool is_group_leader = ((lane & 3) == 0);

    for (int col8 = lane; col8 < packed_u64; col8 += 32) {
        int g = col8 >> 2;
        int4 xv = __ldg(&x_i4[col8]);
        float xs = __ldg(&x_scales[g]);
        float xb = is_group_leader ? __ldg(&x_bias[g]) : 0.0f;

        uint2 p0 = __ldg(&w0[col8]);
        int dot0 = oktin_dp4a((int)(p0.x & 0x0F0F0F0Fu), xv.x, 0);
        dot0 = oktin_dp4a((int)((p0.x >> 4) & 0x0F0F0F0Fu), xv.y, dot0);
        dot0 = oktin_dp4a((int)(p0.y & 0x0F0F0F0Fu), xv.z, dot0);
        dot0 = oktin_dp4a((int)((p0.y >> 4) & 0x0F0F0F0Fu), xv.w, dot0);
        float sw0 = oktin_bf16_to_f32(__ldg(&s0[g]));
        sum0 = fmaf((float)dot0 * xs + xb, sw0, sum0);

        if (has_row1) {
            uint2 p1 = __ldg(&w1[col8]);
            int dot1 = oktin_dp4a((int)(p1.x & 0x0F0F0F0Fu), xv.x, 0);
            dot1 = oktin_dp4a((int)((p1.x >> 4) & 0x0F0F0F0Fu), xv.y, dot1);
            dot1 = oktin_dp4a((int)(p1.y & 0x0F0F0F0Fu), xv.z, dot1);
            dot1 = oktin_dp4a((int)((p1.y >> 4) & 0x0F0F0F0Fu), xv.w, dot1);
            float sw1 = oktin_bf16_to_f32(__ldg(&s1[g]));
            sum1 = fmaf((float)dot1 * xs + xb, sw1, sum1);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        sum0 += __shfl_down_sync(0xffffffff, sum0, off);
        sum1 += __shfl_down_sync(0xffffffff, sum1, off);
    }
    if (lane == 0) {
        if (b_base != nullptr) {
            sum0 += oktin_bf16_to_f32(__ldg(&b_base[local_row]));
            if (has_row1) sum1 += oktin_bf16_to_f32(__ldg(&b_base[local_row1]));
        }
        out_base[local_row] = sum0;
        if (has_row1) out_base[local_row1] = sum1;
    }
}

int oktin_q4_gemv_qkv_dp4a(
    const uint8_t* qw, const void* qs, const void* qb,
    const uint8_t* kw, const void* ks, const void* kb,
    const uint8_t* vw, const void* vs, const void* vb,
    const void* d_x_pairs, const float* d_x_scales, const float* d_x_bias,
    float* d_q, float* d_k, float* d_v,
    int q_dim, int kv_dim, int in_dim
) {
    int total_rows = q_dim + kv_dim + kv_dim;
    int warps_needed = (total_rows + 1) / 2;
    int warps_per_block = 4;
    int blocks = (warps_needed + warps_per_block - 1) / warps_per_block;
    kernel_q4_gemv_qkv_dp4a<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
        qw, (const __nv_bfloat16*)qs, (const __nv_bfloat16*)qb,
        kw, (const __nv_bfloat16*)ks, (const __nv_bfloat16*)kb,
        vw, (const __nv_bfloat16*)vs, (const __nv_bfloat16*)vb,
        (const int2*)d_x_pairs, d_x_scales, d_x_bias,
        d_q, d_k, d_v, q_dim, kv_dim, in_dim
    );
    return (int)cudaGetLastError();
}

// 16. q4_gemv_swiglu_dp4a: fused gate_proj + up_proj + SiLU(gate)*up in ONE kernel!
__global__ void kernel_q4_gemv_swiglu_dp4a(
    const uint8_t* __restrict__ gate_w,
    const __nv_bfloat16* __restrict__ gate_s,
    const uint8_t* __restrict__ up_w,
    const __nv_bfloat16* __restrict__ up_s,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int inter_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= inter_dim) return;

    int packed_u64 = in_dim >> 4;
    int groups_per_row = in_dim >> 6;
    size_t row_bytes = (size_t)(in_dim >> 1);
    const uint2* wg = (const uint2*)(gate_w + (size_t)warp_global * row_bytes);
    const __nv_bfloat16* sg = gate_s + (size_t)warp_global * groups_per_row;
    const uint2* wu = (const uint2*)(up_w + (size_t)warp_global * row_bytes);
    const __nv_bfloat16* su = up_s + (size_t)warp_global * groups_per_row;
    const int4* x_i4 = (const int4*)x_pairs;

    float sum_g = 0.0f;
    float sum_u = 0.0f;
    bool is_group_leader = ((lane & 3) == 0);

    for (int col8 = lane; col8 < packed_u64; col8 += 32) {
        int g = col8 >> 2;
        int4 xv = __ldg(&x_i4[col8]);
        float xs = __ldg(&x_scales[g]);
        float xb = is_group_leader ? __ldg(&x_bias[g]) : 0.0f;

        uint2 pg = __ldg(&wg[col8]);
        int dg = oktin_dp4a((int)(pg.x & 0x0F0F0F0Fu), xv.x, 0);
        dg = oktin_dp4a((int)((pg.x >> 4) & 0x0F0F0F0Fu), xv.y, dg);
        dg = oktin_dp4a((int)(pg.y & 0x0F0F0F0Fu), xv.z, dg);
        dg = oktin_dp4a((int)((pg.y >> 4) & 0x0F0F0F0Fu), xv.w, dg);
        sum_g = fmaf((float)dg * xs + xb, oktin_bf16_to_f32(__ldg(&sg[g])), sum_g);

        uint2 pu = __ldg(&wu[col8]);
        int du = oktin_dp4a((int)(pu.x & 0x0F0F0F0Fu), xv.x, 0);
        du = oktin_dp4a((int)((pu.x >> 4) & 0x0F0F0F0Fu), xv.y, du);
        du = oktin_dp4a((int)(pu.y & 0x0F0F0F0Fu), xv.z, du);
        du = oktin_dp4a((int)((pu.y >> 4) & 0x0F0F0F0Fu), xv.w, du);
        sum_u = fmaf((float)du * xs + xb, oktin_bf16_to_f32(__ldg(&su[g])), sum_u);
    }

    for (int off = 16; off > 0; off >>= 1) {
        sum_g += __shfl_down_sync(0xffffffff, sum_g, off);
        sum_u += __shfl_down_sync(0xffffffff, sum_u, off);
    }
    if (lane == 0) {
        float silu_g = sum_g / (1.0f + __expf(-sum_g));
        out[warp_global] = silu_g * sum_u;
    }
}

int oktin_q4_gemv_swiglu_dp4a(
    const uint8_t* gate_w, const void* gate_s,
    const uint8_t* up_w, const void* up_s,
    const void* d_x_pairs, const float* d_x_scales, const float* d_x_bias,
    float* d_out, int inter_dim, int in_dim
) {
    int warps_per_block = 4;
    int blocks = (inter_dim + warps_per_block - 1) / warps_per_block;
    kernel_q4_gemv_swiglu_dp4a<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
        gate_w, (const __nv_bfloat16*)gate_s,
        up_w, (const __nv_bfloat16*)up_s,
        (const int2*)d_x_pairs, d_x_scales, d_x_bias,
        d_out, inter_dim, in_dim
    );
    return (int)cudaGetLastError();
}

// 17. residual_add_rmsnorm: fused hidden[i] += proj[i] (if proj != nullptr) + RMSNorm into out[i]
__global__ void kernel_residual_add_rmsnorm(
    float* __restrict__ hidden,
    const float* __restrict__ proj, // nullable
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ out,
    int dim,
    float eps
) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int row = blockIdx.x;
    float* row_h = hidden + (size_t)row * dim;
    const float* row_p = proj ? (proj + (size_t)row * dim) : nullptr;
    float* row_out = out + (size_t)row * dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = row_p ? (row_h[i] + row_p[i]) : row_h[i];
        if (row_p) row_h[i] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    // Warp-level reduce then shared reduce
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) sdata[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float total = (lane < (blockDim.x >> 5)) ? sdata[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, off);
        }
        if (lane == 0) sdata[0] = rsqrtf((total / (float)dim) + eps);
    }
    __syncthreads();

    float inv_rms = sdata[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        row_out[i] = row_h[i] * inv_rms * oktin_bf16_to_f32(weight[i]);
    }
}

int oktin_residual_add_rmsnorm(
    float* d_hidden,
    const float* d_proj,
    const void* d_weight_bf16,
    float* d_out,
    int rows,
    int hidden,
    float eps
) {
    int threads = 256;
    while (threads > hidden && threads > 32) threads >>= 1;
    kernel_residual_add_rmsnorm<<<rows, threads, 32 * sizeof(float), decode_stream()>>>(
        d_hidden, d_proj, (const __nv_bfloat16*)d_weight_bf16, d_out, hidden, eps
    );
    return (int)cudaGetLastError();
}

// 17b. residual_add_rmsnorm_q8: fused hidden += proj + RMSNorm + Q8_G64 quantize in ONE kernel!
// Eliminates global write/read of d_normed and cuts 57-73 kernel launches per token.
__global__ void kernel_residual_add_rmsnorm_q8(
    float* __restrict__ hidden,
    const float* __restrict__ proj, // nullable
    const __nv_bfloat16* __restrict__ weight,
    int2* __restrict__ out_pairs,
    float* __restrict__ out_scales,
    float* __restrict__ out_bias,
    int dim,
    float eps
) {
    extern __shared__ float smem[]; // [32] warp scratch + [dim] normed values
    float* s_warp = smem;
    float* s_normed = smem + 32;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = blockDim.x >> 5;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = proj ? (hidden[i] + proj[i]) : hidden[i];
        if (proj) hidden[i] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    }
    if (lane == 0) s_warp[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float total = (lane < num_warps) ? s_warp[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, off);
        }
        if (lane == 0) s_warp[0] = rsqrtf((total / (float)dim) + eps);
    }
    __syncthreads();

    float inv_rms = s_warp[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        s_normed[i] = hidden[i] * inv_rms * oktin_bf16_to_f32(weight[i]);
    }
    __syncthreads();

    int n_groups = dim >> 6;
    for (int g = wid; g < n_groups; g += num_warps) {
        int base = g * 64;
        float v0 = s_normed[base + lane * 2];
        float v1 = s_normed[base + lane * 2 + 1];
        float a = fmaxf(fabsf(v0), fabsf(v1));
        for (int off = 16; off > 0; off >>= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
        }
        float scale = a * (1.0f / 127.0f);
        float inv_scale = (a > 0.0f) ? (127.0f / a) : 0.0f;
        int q0 = __float2int_rn(v0 * inv_scale);
        int q1 = __float2int_rn(v1 * inv_scale);
        if (q0 > 127) q0 = 127;
        if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127;
        if (q1 < -127) q1 = -127;

        int qsum = q0 + q1;
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_xor_sync(0xffffffff, qsum, off);
        }
        if (lane == 0) {
            out_scales[g] = scale;
            out_bias[g] = -8.0f * (float)qsum * scale;
        }
        // Gather 4 consecutive lanes into 1 int2 (4 even bytes in .x, 4 odd bytes in .y)
        uint32_t e0 = (uint32_t)(uint8_t)(int8_t)q0;
        uint32_t o0 = (uint32_t)(uint8_t)(int8_t)q1;
        uint32_t e1 = __shfl_down_sync(0xffffffff, e0, 1);
        uint32_t e2 = __shfl_down_sync(0xffffffff, e0, 2);
        uint32_t e3 = __shfl_down_sync(0xffffffff, e0, 3);
        uint32_t o1 = __shfl_down_sync(0xffffffff, o0, 1);
        uint32_t o2 = __shfl_down_sync(0xffffffff, o0, 2);
        uint32_t o3 = __shfl_down_sync(0xffffffff, o0, 3);
        if ((lane & 3) == 0) {
            uint32_t xe = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
            uint32_t xo = o0 | (o1 << 8) | (o2 << 16) | (o3 << 24);
            out_pairs[(size_t)g * 8 + (lane >> 2)] = make_int2((int)xe, (int)xo);
        }
    }
}

int oktin_residual_add_rmsnorm_q8(
    float* d_hidden,
    const float* d_proj,
    const void* d_weight_bf16,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    int hidden,
    float eps
) {
    if (hidden <= 0 || (hidden & 63) != 0) return -1;
    size_t smem_bytes = (size_t)(32 + hidden) * sizeof(float);
    if (smem_bytes > 48 * 1024) {
        int dev = 0;
        int max_optin = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (max_optin > 0 && smem_bytes > (size_t)max_optin) {
            // Pascal (sm_61) caps shared memory at 48 KiB: fall back to unfused path cleanly.
            float* d_tmp = nullptr;
            cudaError_t mr = cudaMalloc(&d_tmp, (size_t)hidden * sizeof(float));
            if (mr != cudaSuccess) return (int)mr;
            int rc = oktin_residual_add_rmsnorm(d_hidden, d_proj, d_weight_bf16, d_tmp, 1, hidden, eps);
            if (rc == 0) {
                rc = oktin_quantize_q8_g64(d_tmp, d_out_pairs, d_out_scales, d_out_bias, hidden);
            }
            cudaFree(d_tmp);
            return rc;
        }
        cudaError_t attr_rc = cudaFuncSetAttribute(
            kernel_residual_add_rmsnorm_q8,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes
        );
        if (attr_rc != cudaSuccess) return (int)attr_rc;
    }
    kernel_residual_add_rmsnorm_q8<<<1, 256, smem_bytes, decode_stream()>>>(
        d_hidden, d_proj, (const __nv_bfloat16*)d_weight_bf16,
        (int2*)d_out_pairs, d_out_scales, d_out_bias, hidden, eps
    );
    return (int)cudaGetLastError();
}

// 18. rope_kv_append_g: fused RoPE(Q) + RoPE(K) + KV_append(K, V) using precomputed inv_freq!
__global__ void kernel_rope_kv_append_g(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const float* __restrict__ inv_freq,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    const int* __restrict__ d_params
) {
    int b = blockIdx.x;
    int idx = threadIdx.x;
    int half = head_dim >> 1;
    if (idx >= half) return;
    int rhalf = (rotary_dim > 0 && rotary_dim < head_dim) ? (rotary_dim >> 1) : half;

    int pos = d_params[1];
    int i0, i1;
    float sin_a = 0.0f, cos_a = 1.0f;
    if (idx < rhalf) {
        i0 = idx;
        i1 = idx + rhalf;
        float angle = (float)pos * __ldg(&inv_freq[idx]);
        __sincosf(angle, &sin_a, &cos_a);
    } else {
        i0 = (rhalf << 1) + (idx - rhalf);
        i1 = i0 + (half - rhalf);
    }

    if (b < num_heads) {
        float* qh = q + (size_t)b * head_dim;
        float x0 = qh[i0];
        float x1 = qh[i1];
        qh[i0] = x0 * cos_a - x1 * sin_a;
        qh[i1] = x1 * cos_a + x0 * sin_a;
    } else {
        int kh = b - num_heads;
        if (kh >= num_kv_heads) return;
        int kv_dim = num_kv_heads * head_dim;
        float* kp = k + (size_t)kh * head_dim;
        const float* vp = v + (size_t)kh * head_dim;
        float x0 = kp[i0];
        float x1 = kp[i1];
        float r0 = x0 * cos_a - x1 * sin_a;
        float r1 = x1 * cos_a + x0 * sin_a;
        kp[i0] = r0;
        kp[i1] = r1;
        size_t base = (size_t)pos * kv_dim + (size_t)kh * head_dim;
        k_cache[base + i0] = oktin_f32_to_bf16(r0);
        k_cache[base + i1] = oktin_f32_to_bf16(r1);
        v_cache[base + i0] = oktin_f32_to_bf16(vp[i0]);
        v_cache[base + i1] = oktin_f32_to_bf16(vp[i1]);
    }
}

int oktin_rope_kv_append_g(
    float* d_q, float* d_k, const float* d_v,
    void* d_k_cache_bf16, void* d_v_cache_bf16,
    const float* d_inv_freq,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
    const int* d_params
) {
    int half = head_dim >> 1;
    if (half <= 0) return 0;
    kernel_rope_kv_append_g<<<num_heads + num_kv_heads, half, 0, decode_stream()>>>(
        d_q, d_k, d_v,
        (__nv_bfloat16*)d_k_cache_bf16,
        (__nv_bfloat16*)d_v_cache_bf16,
        d_inv_freq,
        num_heads, num_kv_heads, head_dim, rotary_dim, d_params
    );
    return (int)cudaGetLastError();
}

// 19. argmax_fast: 2-stage 64-block parallel argmax over vocab logits (20x faster than 1-block!)
__global__ void kernel_argmax_stage1(
    const float* __restrict__ logits,
    int n,
    float* __restrict__ block_vals,
    uint32_t* __restrict__ block_idxs
) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];

    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    float best_v = -1e38f;
    uint32_t best_i = 0;

    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float v = __ldg(&logits[i]);
        if (v > best_v) {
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
    if (tid == 0) {
        block_vals[blockIdx.x] = s_val[0];
        block_idxs[blockIdx.x] = s_idx[0];
    }
}

__global__ void kernel_argmax_stage2(
    const float* __restrict__ block_vals,
    const uint32_t* __restrict__ block_idxs,
    int num_blocks,
    uint32_t* __restrict__ out_idx
) {
    __shared__ float s_val[64];
    __shared__ uint32_t s_idx[64];
    int tid = threadIdx.x;
    s_val[tid] = (tid < num_blocks) ? block_vals[tid] : -1e38f;
    s_idx[tid] = (tid < num_blocks) ? block_idxs[tid] : 0;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) *out_idx = s_idx[0];
}

int oktin_argmax_fast(
    const float* d_logits,
    int n,
    float* d_tmp_vals,
    uint32_t* d_tmp_idxs,
    uint32_t* d_out_idx
) {
    constexpr int NUM_BLOCKS = 64;
    kernel_argmax_stage1<<<NUM_BLOCKS, 256, 0, decode_stream()>>>(
        d_logits, n, d_tmp_vals, d_tmp_idxs
    );
    kernel_argmax_stage2<<<1, 64, 0, decode_stream()>>>(
        d_tmp_vals, d_tmp_idxs, NUM_BLOCKS, d_out_idx
    );
    return (int)cudaGetLastError();
}

// 20. Batched GPU Prefill Kernels (M > 1 prompt tokens in parallel!)
__global__ void kernel_embed_lookup_q4_batch(
    const uint8_t* __restrict__ table_q4,
    const __nv_bfloat16* __restrict__ scales_bf16,
    const uint32_t* __restrict__ tokens,
    int batch_m,
    int vocab,
    int hidden,
    float* __restrict__ out
) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= batch_m || i >= hidden) return;
    int tid = (int)(tokens[m] % (uint32_t)vocab);
    int packed_per_row = hidden >> 1;
    int groups_per_row = hidden >> 6;
    uint8_t byte = table_q4[(size_t)tid * packed_per_row + (i >> 1)];
    int q = (i & 1) ? (((byte >> 4) & 0x0F) - 8) : ((byte & 0x0F) - 8);
    float s = oktin_bf16_to_f32(scales_bf16[(size_t)tid * groups_per_row + (i >> 6)]);
    out[(size_t)m * hidden + i] = (float)q * s;
}

int oktin_embed_lookup_q4_batch(
    const uint8_t* d_table_q4, const void* d_scales_bf16,
    const uint32_t* d_tokens, int batch_m, int vocab, int hidden, float* d_out
) {
    dim3 grid((hidden + 255) / 256, batch_m);
    kernel_embed_lookup_q4_batch<<<grid, 256, 0, decode_stream()>>>(
        d_table_q4, (const __nv_bfloat16*)d_scales_bf16, d_tokens, batch_m, vocab, hidden, d_out
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_embed_lookup_bf16_batch(
    const __nv_bfloat16* __restrict__ table,
    const uint32_t* __restrict__ tokens,
    int batch_m,
    int vocab,
    int hidden,
    float* __restrict__ out
) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= batch_m || i >= hidden) return;
    int tid = (int)(tokens[m] % (uint32_t)vocab);
    out[(size_t)m * hidden + i] = oktin_bf16_to_f32(table[(size_t)tid * hidden + i]);
}

int oktin_embed_lookup_bf16_batch(
    const void* d_table_bf16, const uint32_t* d_tokens,
    int batch_m, int vocab, int hidden, float* d_out
) {
    dim3 grid((hidden + 255) / 256, batch_m);
    kernel_embed_lookup_bf16_batch<<<grid, 256, 0, decode_stream()>>>(
        (const __nv_bfloat16*)d_table_bf16, d_tokens, batch_m, vocab, hidden, d_out
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_add_bf16_bias_batch(
    float* __restrict__ dst,
    const __nv_bfloat16* __restrict__ bias,
    int batch_m,
    int dim
) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < batch_m && i < dim) {
        dst[(size_t)m * dim + i] += oktin_bf16_to_f32(__ldg(&bias[i]));
    }
}

int oktin_add_bf16_bias_batch(float* d_dst, const void* d_bias_bf16, int batch_m, int dim) {
    dim3 grid((dim + 255) / 256, batch_m);
    kernel_add_bf16_bias_batch<<<grid, 256, 0, decode_stream()>>>(
        d_dst, (const __nv_bfloat16*)d_bias_bf16, batch_m, dim
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_rope_kv_append_batch(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const float* __restrict__ inv_freq,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim
) {
    int b = blockIdx.x;
    int m = blockIdx.y;
    int idx = threadIdx.x;
    int half = head_dim >> 1;
    if (m >= batch_m || idx >= half) return;
    int rhalf = (rotary_dim > 0 && rotary_dim < head_dim) ? (rotary_dim >> 1) : half;

    int pos = start_pos + m;
    int i0, i1;
    float sin_a = 0.0f, cos_a = 1.0f;
    if (idx < rhalf) {
        i0 = idx;
        i1 = idx + rhalf;
        float angle = (float)pos * __ldg(&inv_freq[idx]);
        __sincosf(angle, &sin_a, &cos_a);
    } else {
        i0 = (rhalf << 1) + (idx - rhalf);
        i1 = i0 + (half - rhalf);
    }

    if (b < num_heads) {
        int q_dim = num_heads * head_dim;
        float* qh = q + (size_t)m * q_dim + (size_t)b * head_dim;
        float x0 = qh[i0];
        float x1 = qh[i1];
        qh[i0] = x0 * cos_a - x1 * sin_a;
        qh[i1] = x1 * cos_a + x0 * sin_a;
    } else {
        int kh = b - num_heads;
        if (kh >= num_kv_heads) return;
        int kv_dim = num_kv_heads * head_dim;
        float* kp = k + (size_t)m * kv_dim + (size_t)kh * head_dim;
        const float* vp = v + (size_t)m * kv_dim + (size_t)kh * head_dim;
        float x0 = kp[i0];
        float x1 = kp[i1];
        float r0 = x0 * cos_a - x1 * sin_a;
        float r1 = x1 * cos_a + x0 * sin_a;
        kp[i0] = r0;
        kp[i1] = r1;
        size_t base = (size_t)pos * kv_dim + (size_t)kh * head_dim;
        k_cache[base + i0] = oktin_f32_to_bf16(r0);
        k_cache[base + i1] = oktin_f32_to_bf16(r1);
        v_cache[base + i0] = oktin_f32_to_bf16(vp[i0]);
        v_cache[base + i1] = oktin_f32_to_bf16(vp[i1]);
    }
}

int oktin_rope_kv_append_batch(
    float* d_q, float* d_k, const float* d_v,
    void* d_k_cache_bf16, void* d_v_cache_bf16,
    const float* d_inv_freq,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim
) {
    int half = head_dim >> 1;
    if (half <= 0 || batch_m <= 0) return 0;
    dim3 grid(num_heads + num_kv_heads, batch_m);
    kernel_rope_kv_append_batch<<<grid, half, 0, decode_stream()>>>(
        d_q, d_k, d_v,
        (__nv_bfloat16*)d_k_cache_bf16,
        (__nv_bfloat16*)d_v_cache_bf16,
        d_inv_freq, batch_m, start_pos, num_heads, num_kv_heads, head_dim, rotary_dim
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_gqa_attention_kv_bf16_batch(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;

    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= num_heads || m >= batch_m) return;

    int seq_len = start_pos + m + 1;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int q_dim = num_heads * head_dim;
    int kv_stride = num_kv_heads * head_dim;

    const float* q_head = q + (size_t)m * q_dim + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;

    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const __nv_bfloat16* k_head = k_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const __nv_bfloat16* v_head = v_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], oktin_bf16_to_f32(__ldg(&k_head[lane + i * 32])), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;

        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);

        for (int i = 0; i < n_items; ++i) {
            acc[i] = fmaf(exp_cur, oktin_bf16_to_f32(__ldg(&v_head[lane + i * 32])), acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];

    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) {
                g_max = s_max[w];
            }
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)m * q_dim + (size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

int oktin_gqa_attention_kv_bf16_batch(
    const float* d_q,
    const void* d_k_cache_bf16,
    const void* d_v_cache_bf16,
    float* d_out,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, float scale
) {
    if (batch_m <= 0) return 0;
    if (head_dim <= 0 || head_dim > 256) return -1;
    dim3 grid(num_heads, batch_m);
    kernel_gqa_attention_kv_bf16_batch<<<grid, 256, 0, decode_stream()>>>(
        d_q,
        (const __nv_bfloat16*)d_k_cache_bf16,
        (const __nv_bfloat16*)d_v_cache_bf16,
        d_out, batch_m, start_pos, num_heads, num_kv_heads, head_dim, scale
    );
    return (int)cudaGetLastError();
}

// =============================================================================
// Phase 2.2: Per-head Q8 KV Cache kernels (~48-50% VRAM reduction vs BF16)
// =============================================================================

__device__ __forceinline__ float block_reduce_max_abs_kv(float v, float* s_buf, int tid, int half_dim) {
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (half_dim + 31) >> 5;
    unsigned mask = __activemask();
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(mask, v, off));
    }
    if (lane == 0) s_buf[wid] = v;
    __syncthreads();
    float m = 0.0f;
    for (int w = 0; w < n_warps; ++w) {
        m = fmaxf(m, s_buf[w]);
    }
    return m;
}

__global__ void kernel_rope_kv_append_q8_g(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    int8_t* __restrict__ k_cache_q8,
    int8_t* __restrict__ v_cache_q8,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const float* __restrict__ inv_freq,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    const int* __restrict__ d_params // [token_id, pos, seq_len]
) {
    int pos = d_params[1];
    int b = blockIdx.x;
    int idx = threadIdx.x;
    int half = head_dim >> 1;
    if (idx >= half) return;
    int rhalf = (rotary_dim > 0 && rotary_dim < head_dim) ? (rotary_dim >> 1) : half;

    int i0, i1;
    float sin_a = 0.0f, cos_a = 1.0f;
    if (idx < rhalf) {
        i0 = idx;
        i1 = idx + rhalf;
        float angle = (float)pos * __ldg(&inv_freq[idx]);
        __sincosf(angle, &sin_a, &cos_a);
    } else {
        i0 = (rhalf << 1) + (idx - rhalf);
        i1 = i0 + (half - rhalf);
    }

    if (b < num_heads) {
        float* qh = q + (size_t)b * head_dim;
        float x0 = qh[i0];
        float x1 = qh[i1];
        qh[i0] = x0 * cos_a - x1 * sin_a;
        qh[i1] = x1 * cos_a + x0 * sin_a;
    } else {
        int kh = b - num_heads;
        if (kh >= num_kv_heads) return;
        __shared__ float s_max_k[8];
        __shared__ float s_max_v[8];
        int kv_dim = num_kv_heads * head_dim;
        float* kp = k + (size_t)kh * head_dim;
        const float* vp = v + (size_t)kh * head_dim;
        float x0 = kp[i0];
        float x1 = kp[i1];
        float r0 = x0 * cos_a - x1 * sin_a;
        float r1 = x1 * cos_a + x0 * sin_a;
        kp[i0] = r0;
        kp[i1] = r1;
        float v0 = vp[i0];
        float v1 = vp[i1];

        float km = block_reduce_max_abs_kv(fmaxf(fabsf(r0), fabsf(r1)), s_max_k, idx, half);
        float vm = block_reduce_max_abs_kv(fmaxf(fabsf(v0), fabsf(v1)), s_max_v, idx, half);
        float ks = km * (1.0f / 127.0f);
        float vs = vm * (1.0f / 127.0f);
        float iks = (km > 0.0f) ? (127.0f / km) : 0.0f;
        float ivs = (vm > 0.0f) ? (127.0f / vm) : 0.0f;

        size_t base = (size_t)pos * kv_dim + (size_t)kh * head_dim;
        k_cache_q8[base + i0] = (int8_t)max(-127, min(127, __float2int_rn(r0 * iks)));
        k_cache_q8[base + i1] = (int8_t)max(-127, min(127, __float2int_rn(r1 * iks)));
        v_cache_q8[base + i0] = (int8_t)max(-127, min(127, __float2int_rn(v0 * ivs)));
        v_cache_q8[base + i1] = (int8_t)max(-127, min(127, __float2int_rn(v1 * ivs)));
        if (idx == 0) {
            size_t s_idx = (size_t)pos * num_kv_heads + (size_t)kh;
            k_scales[s_idx] = ks;
            v_scales[s_idx] = vs;
        }
    }
}

int oktin_rope_kv_append_q8_g(
    float* d_q, float* d_k, const float* d_v,
    int8_t* d_k_cache_q8, int8_t* d_v_cache_q8,
    float* d_k_scales, float* d_v_scales,
    const float* d_inv_freq,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim, const int* d_params
) {
    int half = head_dim >> 1;
    if (half <= 0 || half > 256) return -1;
    kernel_rope_kv_append_q8_g<<<num_heads + num_kv_heads, half, 0, decode_stream()>>>(
        d_q, d_k, d_v, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
        d_inv_freq, num_heads, num_kv_heads, head_dim, rotary_dim, d_params
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_rope_kv_append_q8_batch(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    int8_t* __restrict__ k_cache_q8,
    int8_t* __restrict__ v_cache_q8,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const float* __restrict__ inv_freq,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim
) {
    int b = blockIdx.x;
    int m = blockIdx.y;
    int idx = threadIdx.x;
    int half = head_dim >> 1;
    if (m >= batch_m || idx >= half) return;
    int rhalf = (rotary_dim > 0 && rotary_dim < head_dim) ? (rotary_dim >> 1) : half;

    int pos = start_pos + m;
    int i0, i1;
    float sin_a = 0.0f, cos_a = 1.0f;
    if (idx < rhalf) {
        i0 = idx;
        i1 = idx + rhalf;
        float angle = (float)pos * __ldg(&inv_freq[idx]);
        __sincosf(angle, &sin_a, &cos_a);
    } else {
        i0 = (rhalf << 1) + (idx - rhalf);
        i1 = i0 + (half - rhalf);
    }

    if (b < num_heads) {
        int q_dim = num_heads * head_dim;
        float* qh = q + (size_t)m * q_dim + (size_t)b * head_dim;
        float x0 = qh[i0];
        float x1 = qh[i1];
        qh[i0] = x0 * cos_a - x1 * sin_a;
        qh[i1] = x1 * cos_a + x0 * sin_a;
    } else {
        int kh = b - num_heads;
        if (kh >= num_kv_heads) return;
        __shared__ float s_max_k[8];
        __shared__ float s_max_v[8];
        int kv_dim = num_kv_heads * head_dim;
        float* kp = k + (size_t)m * kv_dim + (size_t)kh * head_dim;
        const float* vp = v + (size_t)m * kv_dim + (size_t)kh * head_dim;
        float x0 = kp[i0];
        float x1 = kp[i1];
        float r0 = x0 * cos_a - x1 * sin_a;
        float r1 = x1 * cos_a + x0 * sin_a;
        kp[i0] = r0;
        kp[i1] = r1;
        float v0 = vp[i0];
        float v1 = vp[i1];

        float km = block_reduce_max_abs_kv(fmaxf(fabsf(r0), fabsf(r1)), s_max_k, idx, half);
        float vm = block_reduce_max_abs_kv(fmaxf(fabsf(v0), fabsf(v1)), s_max_v, idx, half);
        float ks = km * (1.0f / 127.0f);
        float vs = vm * (1.0f / 127.0f);
        float iks = (km > 0.0f) ? (127.0f / km) : 0.0f;
        float ivs = (vm > 0.0f) ? (127.0f / vm) : 0.0f;

        size_t base = (size_t)pos * kv_dim + (size_t)kh * head_dim;
        k_cache_q8[base + i0] = (int8_t)max(-127, min(127, __float2int_rn(r0 * iks)));
        k_cache_q8[base + i1] = (int8_t)max(-127, min(127, __float2int_rn(r1 * iks)));
        v_cache_q8[base + i0] = (int8_t)max(-127, min(127, __float2int_rn(v0 * ivs)));
        v_cache_q8[base + i1] = (int8_t)max(-127, min(127, __float2int_rn(v1 * ivs)));
        if (idx == 0) {
            size_t s_idx = (size_t)pos * num_kv_heads + (size_t)kh;
            k_scales[s_idx] = ks;
            v_scales[s_idx] = vs;
        }
    }
}

int oktin_rope_kv_append_q8_batch(
    float* d_q, float* d_k, const float* d_v,
    int8_t* d_k_cache_q8, int8_t* d_v_cache_q8,
    float* d_k_scales, float* d_v_scales,
    const float* d_inv_freq,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim
) {
    int half = head_dim >> 1;
    if (batch_m <= 0) return 0;
    if (half <= 0 || half > 256) return -1;
    dim3 grid(num_heads + num_kv_heads, batch_m);
    kernel_rope_kv_append_q8_batch<<<grid, half, 0, decode_stream()>>>(
        d_q, d_k, d_v, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
        d_inv_freq, batch_m, start_pos, num_heads, num_kv_heads, head_dim, rotary_dim
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_gqa_attention_kv_q8_g(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const int8_t* __restrict__ v_cache_q8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int* __restrict__ d_params, // [token_id, pos, seq_len]
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;
    int seq_len = d_params[2];
    int h = blockIdx.x;
    if (h >= num_heads) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int kv_stride = num_kv_heads * head_dim;
    const float* q_head = q + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;
    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const int8_t* k_head = k_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const int8_t* v_head = v_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        size_t s_idx = (size_t)t * num_kv_heads + (size_t)kv_h;
        float ks = __ldg(&k_scales[s_idx]);
        float vs = __ldg(&v_scales[s_idx]);

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], (float)__ldg(&k_head[lane + i * 32]) * ks, dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;
        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);
        for (int i = 0; i < n_items; ++i) {
            acc[i] = fmaf(exp_cur * vs, (float)__ldg(&v_head[lane + i * 32]), acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];
    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

int oktin_gqa_attention_kv_q8_g(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const int8_t* d_v_cache_q8,
    const float* d_k_scales,
    const float* d_v_scales,
    float* d_out,
    int num_heads, int num_kv_heads, int head_dim, const int* d_params, float scale
) {
    if (head_dim <= 0 || head_dim > 256) return -1;
    kernel_gqa_attention_kv_q8_g<<<num_heads, 256, 0, decode_stream()>>>(
        d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales, d_out,
        num_heads, num_kv_heads, head_dim, d_params, scale
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_gqa_attention_kv_q8_batch(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const int8_t* __restrict__ v_cache_q8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;
    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= num_heads || m >= batch_m) return;

    int seq_len = start_pos + m + 1;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int q_dim = num_heads * head_dim;
    int kv_stride = num_kv_heads * head_dim;
    const float* q_head = q + (size_t)m * q_dim + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;
    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const int8_t* k_head = k_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const int8_t* v_head = v_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        size_t s_idx = (size_t)t * num_kv_heads + (size_t)kv_h;
        float ks = __ldg(&k_scales[s_idx]);
        float vs = __ldg(&v_scales[s_idx]);

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], (float)__ldg(&k_head[lane + i * 32]) * ks, dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;
        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);
        for (int i = 0; i < n_items; ++i) {
            acc[i] = fmaf(exp_cur * vs, (float)__ldg(&v_head[lane + i * 32]), acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];
    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)m * q_dim + (size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

int oktin_gqa_attention_kv_q8_batch(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const int8_t* d_v_cache_q8,
    const float* d_k_scales,
    const float* d_v_scales,
    float* d_out,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, float scale
) {
    if (batch_m <= 0) return 0;
    if (head_dim <= 0 || head_dim > 256) return -1;
    dim3 grid(num_heads, batch_m);
    kernel_gqa_attention_kv_q8_batch<<<grid, 256, 0, decode_stream()>>>(
        d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
        d_out, batch_m, start_pos, num_heads, num_kv_heads, head_dim, scale
    );
    return (int)cudaGetLastError();
}

// =============================================================================
// Phase 2.5: Tiled Shared-Memory FlashAttention-style BF16 Prefill
// Cooperatively stages K/V tiles (TILE_KV=16) in shared memory and reduces via
// online softmax to keep global memory traffic flat for long prompts.
// =============================================================================

__global__ void kernel_gqa_attention_kv_bf16_flash_batch(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    constexpr int TILE_KV = 16;
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;

    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= num_heads || m >= batch_m || head_dim > 256) return;

    int seq_len = start_pos + m + 1;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int q_dim = num_heads * head_dim;
    int kv_stride = num_kv_heads * head_dim;

    const float* q_head = q + (size_t)m * q_dim + (size_t)h * head_dim;
    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    __shared__ __nv_bfloat16 s_k[TILE_KV][256];
    __shared__ __nv_bfloat16 s_v[TILE_KV][256];

    float max_w = -1e30f;
    float sum_w = 0.0f;

    for (int t0 = 0; t0 < seq_len; t0 += TILE_KV) {
        int tile_len = min(TILE_KV, seq_len - t0);
        // Cooperatively load K and V tiles into shared memory
        for (int idx = tid; idx < tile_len * head_dim; idx += NUM_WARPS * 32) {
            int row = idx / head_dim;
            int col = idx % head_dim;
            size_t base = (size_t)(t0 + row) * kv_stride + (size_t)kv_h * head_dim + col;
            s_k[row][col] = __ldg(&k_cache[base]);
            s_v[row][col] = __ldg(&v_cache[base]);
        }
        __syncthreads();

        for (int r = warp_id; r < tile_len; r += NUM_WARPS) {
            float dot = 0.0f;
            for (int i = 0; i < n_items; ++i) {
                dot = fmaf(q_reg[i], oktin_bf16_to_f32(s_k[r][lane + i * 32]), dot);
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffff, dot, offset);
            }
            float score = dot * scale;
            float new_max = fmaxf(max_w, score);
            float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
            float exp_cur = __expf(score - new_max);
            for (int i = 0; i < n_items; ++i) {
                acc[i] = fmaf(exp_cur, oktin_bf16_to_f32(s_v[r][lane + i * 32]), acc[i] * exp_old);
            }
            sum_w = fmaf(sum_w, exp_old, exp_cur);
            max_w = new_max;
        }
        __syncthreads();
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];
    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)m * q_dim + (size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

int oktin_gqa_attention_kv_bf16_flash_batch(
    const float* d_q,
    const void* d_k_cache_bf16,
    const void* d_v_cache_bf16,
    float* d_out,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, float scale
) {
    if (batch_m <= 0) return 0;
    if (head_dim <= 0 || head_dim > 256) return -1;
    dim3 grid(num_heads, batch_m);
    kernel_gqa_attention_kv_bf16_flash_batch<<<grid, 256, 0, decode_stream()>>>(
        d_q,
        (const __nv_bfloat16*)d_k_cache_bf16,
        (const __nv_bfloat16*)d_v_cache_bf16,
        d_out, batch_m, start_pos, num_heads, num_kv_heads, head_dim, scale
    );
    return (int)cudaGetLastError();
}

// =============================================================================
// Oktin v0.1.1: Hybrid k8v4 KV Cache kernels (K in INT8, V in packed INT4)
// Shrinks KV cache VRAM to 1.5 bytes/element (62.5% smaller than BF16, 25% smaller than Q8).
// =============================================================================

__global__ void kernel_rope_kv_append_k8v4_g(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    int8_t* __restrict__ k_cache_q8,
    uint8_t* __restrict__ v_cache_q4,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const float* __restrict__ inv_freq,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    const int* __restrict__ d_params // [token_id, pos, seq_len]
) {
    int pos = d_params[1];
    int b = blockIdx.x;
    int idx = threadIdx.x;
    int half = head_dim >> 1;
    if (idx >= half) return;
    int rhalf = (rotary_dim > 0 && rotary_dim < head_dim) ? (rotary_dim >> 1) : half;

    int i0, i1;
    float sin_a = 0.0f, cos_a = 1.0f;
    if (idx < rhalf) {
        i0 = idx;
        i1 = idx + rhalf;
        float angle = (float)pos * __ldg(&inv_freq[idx]);
        __sincosf(angle, &sin_a, &cos_a);
    } else {
        i0 = (rhalf << 1) + (idx - rhalf);
        i1 = i0 + (half - rhalf);
    }

    if (b < num_heads) {
        float* qh = q + (size_t)b * head_dim;
        float x0 = qh[i0];
        float x1 = qh[i1];
        qh[i0] = x0 * cos_a - x1 * sin_a;
        qh[i1] = x1 * cos_a + x0 * sin_a;
    } else {
        int kh = b - num_heads;
        if (kh >= num_kv_heads) return;
        __shared__ float s_max_k[8];
        __shared__ float s_max_v[8];
        int kv_dim = num_kv_heads * head_dim;
        int v_stride = num_kv_heads * half;
        float* kp = k + (size_t)kh * head_dim;
        const float* vp = v + (size_t)kh * head_dim;
        float x0 = kp[i0];
        float x1 = kp[i1];
        float r0 = x0 * cos_a - x1 * sin_a;
        float r1 = x1 * cos_a + x0 * sin_a;
        kp[i0] = r0;
        kp[i1] = r1;
        float v0 = vp[idx];
        float v1 = vp[idx + half];

        float km = block_reduce_max_abs_kv(fmaxf(fabsf(r0), fabsf(r1)), s_max_k, idx, half);
        float vm = block_reduce_max_abs_kv(fmaxf(fabsf(v0), fabsf(v1)), s_max_v, idx, half);
        float ks = km * (1.0f / 127.0f);
        float vs = vm * (1.0f / 7.0f);
        float iks = (km > 0.0f) ? (127.0f / km) : 0.0f;
        float ivs = (vm > 0.0f) ? (7.0f / vm) : 0.0f;

        size_t k_base = (size_t)pos * kv_dim + (size_t)kh * head_dim;
        k_cache_q8[k_base + i0] = (int8_t)max(-127, min(127, __float2int_rn(r0 * iks)));
        k_cache_q8[k_base + i1] = (int8_t)max(-127, min(127, __float2int_rn(r1 * iks)));

        int qv0 = max(-8, min(7, __float2int_rn(v0 * ivs))) + 8;
        int qv1 = max(-8, min(7, __float2int_rn(v1 * ivs))) + 8;
        size_t v_base = (size_t)pos * v_stride + (size_t)kh * half;
        v_cache_q4[v_base + idx] = (uint8_t)((qv0 & 0x0F) | ((qv1 & 0x0F) << 4));

        if (idx == 0) {
            size_t s_idx = (size_t)pos * num_kv_heads + (size_t)kh;
            k_scales[s_idx] = ks;
            v_scales[s_idx] = vs;
        }
    }
}

int oktin_rope_kv_append_k8v4_g(
    float* d_q, float* d_k, const float* d_v,
    int8_t* d_k_cache_q8, uint8_t* d_v_cache_q4,
    float* d_k_scales, float* d_v_scales,
    const float* d_inv_freq,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim, const int* d_params
) {
    int half = head_dim >> 1;
    if (half <= 0 || half > 256) return -1;
    kernel_rope_kv_append_k8v4_g<<<num_heads + num_kv_heads, half, 0, decode_stream()>>>(
        d_q, d_k, d_v, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
        d_inv_freq, num_heads, num_kv_heads, head_dim, rotary_dim, d_params
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_rope_kv_append_k8v4_batch(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    int8_t* __restrict__ k_cache_q8,
    uint8_t* __restrict__ v_cache_q4,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const float* __restrict__ inv_freq,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim
) {
    int b = blockIdx.x;
    int m = blockIdx.y;
    int idx = threadIdx.x;
    int half = head_dim >> 1;
    if (m >= batch_m || idx >= half) return;
    int rhalf = (rotary_dim > 0 && rotary_dim < head_dim) ? (rotary_dim >> 1) : half;

    int pos = start_pos + m;
    int i0, i1;
    float sin_a = 0.0f, cos_a = 1.0f;
    if (idx < rhalf) {
        i0 = idx;
        i1 = idx + rhalf;
        float angle = (float)pos * __ldg(&inv_freq[idx]);
        __sincosf(angle, &sin_a, &cos_a);
    } else {
        i0 = (rhalf << 1) + (idx - rhalf);
        i1 = i0 + (half - rhalf);
    }

    if (b < num_heads) {
        int q_dim = num_heads * head_dim;
        float* qh = q + (size_t)m * q_dim + (size_t)b * head_dim;
        float x0 = qh[i0];
        float x1 = qh[i1];
        qh[i0] = x0 * cos_a - x1 * sin_a;
        qh[i1] = x1 * cos_a + x0 * sin_a;
    } else {
        int kh = b - num_heads;
        if (kh >= num_kv_heads) return;
        __shared__ float s_max_k[8];
        __shared__ float s_max_v[8];
        int kv_dim = num_kv_heads * head_dim;
        int v_stride = num_kv_heads * half;
        float* kp = k + (size_t)m * kv_dim + (size_t)kh * head_dim;
        const float* vp = v + (size_t)m * kv_dim + (size_t)kh * head_dim;
        float x0 = kp[i0];
        float x1 = kp[i1];
        float r0 = x0 * cos_a - x1 * sin_a;
        float r1 = x1 * cos_a + x0 * sin_a;
        kp[i0] = r0;
        kp[i1] = r1;
        float v0 = vp[idx];
        float v1 = vp[idx + half];

        float km = block_reduce_max_abs_kv(fmaxf(fabsf(r0), fabsf(r1)), s_max_k, idx, half);
        float vm = block_reduce_max_abs_kv(fmaxf(fabsf(v0), fabsf(v1)), s_max_v, idx, half);
        float ks = km * (1.0f / 127.0f);
        float vs = vm * (1.0f / 7.0f);
        float iks = (km > 0.0f) ? (127.0f / km) : 0.0f;
        float ivs = (vm > 0.0f) ? (7.0f / vm) : 0.0f;

        size_t k_base = (size_t)pos * kv_dim + (size_t)kh * head_dim;
        k_cache_q8[k_base + i0] = (int8_t)max(-127, min(127, __float2int_rn(r0 * iks)));
        k_cache_q8[k_base + i1] = (int8_t)max(-127, min(127, __float2int_rn(r1 * iks)));

        int qv0 = max(-8, min(7, __float2int_rn(v0 * ivs))) + 8;
        int qv1 = max(-8, min(7, __float2int_rn(v1 * ivs))) + 8;
        size_t v_base = (size_t)pos * v_stride + (size_t)kh * half;
        v_cache_q4[v_base + idx] = (uint8_t)((qv0 & 0x0F) | ((qv1 & 0x0F) << 4));

        if (idx == 0) {
            size_t s_idx = (size_t)pos * num_kv_heads + (size_t)kh;
            k_scales[s_idx] = ks;
            v_scales[s_idx] = vs;
        }
    }
}

int oktin_rope_kv_append_k8v4_batch(
    float* d_q, float* d_k, const float* d_v,
    int8_t* d_k_cache_q8, uint8_t* d_v_cache_q4,
    float* d_k_scales, float* d_v_scales,
    const float* d_inv_freq,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim
) {
    int half = head_dim >> 1;
    if (batch_m <= 0) return 0;
    if (half <= 0 || half > 256) return -1;
    dim3 grid(num_heads + num_kv_heads, batch_m);
    kernel_rope_kv_append_k8v4_batch<<<grid, half, 0, decode_stream()>>>(
        d_q, d_k, d_v, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
        d_inv_freq, batch_m, start_pos, num_heads, num_kv_heads, head_dim, rotary_dim
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_gqa_attention_kv_k8v4_g(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q4,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int* __restrict__ d_params,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;
    int seq_len = d_params[2];
    int h = blockIdx.x;
    if (h >= num_heads) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int half = head_dim >> 1;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int kv_stride = num_kv_heads * head_dim;
    int v_stride = num_kv_heads * half;
    const float* q_head = q + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;
    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const int8_t* k_head = k_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const uint8_t* v_head = v_cache_q4 + (size_t)t * v_stride + (size_t)kv_h * half;
        size_t s_idx = (size_t)t * num_kv_heads + (size_t)kv_h;
        float ks = __ldg(&k_scales[s_idx]);
        float vs = __ldg(&v_scales[s_idx]);

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], (float)__ldg(&k_head[lane + i * 32]) * ks, dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;
        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);
        for (int i = 0; i < n_items; ++i) {
            int d = lane + i * 32;
            uint8_t packed = __ldg(&v_head[(d < half) ? d : (d - half)]);
            int qv = (d < half) ? ((int)(packed & 0x0F) - 8) : ((int)((packed >> 4) & 0x0F) - 8);
            acc[i] = fmaf(exp_cur * vs, (float)qv, acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];
    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

int oktin_gqa_attention_kv_k8v4_g(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const uint8_t* d_v_cache_q4,
    const float* d_k_scales,
    const float* d_v_scales,
    float* d_out,
    int num_heads, int num_kv_heads, int head_dim, const int* d_params, float scale
) {
    if (head_dim <= 0 || head_dim > 256) return -1;
    kernel_gqa_attention_kv_k8v4_g<<<num_heads, 256, 0, decode_stream()>>>(
        d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales, d_out,
        num_heads, num_kv_heads, head_dim, d_params, scale
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_gqa_attention_kv_k8v4_batch(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q4,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;
    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= num_heads || m >= batch_m) return;

    int seq_len = start_pos + m + 1;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int half = head_dim >> 1;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int q_dim = num_heads * head_dim;
    int kv_stride = num_kv_heads * head_dim;
    int v_stride = num_kv_heads * half;
    const float* q_head = q + (size_t)m * q_dim + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;
    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const int8_t* k_head = k_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const uint8_t* v_head = v_cache_q4 + (size_t)t * v_stride + (size_t)kv_h * half;
        size_t s_idx = (size_t)t * num_kv_heads + (size_t)kv_h;
        float ks = __ldg(&k_scales[s_idx]);
        float vs = __ldg(&v_scales[s_idx]);

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], (float)__ldg(&k_head[lane + i * 32]) * ks, dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;
        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);
        for (int i = 0; i < n_items; ++i) {
            int d = lane + i * 32;
            uint8_t packed = __ldg(&v_head[(d < half) ? d : (d - half)]);
            int qv = (d < half) ? ((int)(packed & 0x0F) - 8) : ((int)((packed >> 4) & 0x0F) - 8);
            acc[i] = fmaf(exp_cur * vs, (float)qv, acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];
    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)m * q_dim + (size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

int oktin_gqa_attention_kv_k8v4_batch(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const uint8_t* d_v_cache_q4,
    const float* d_k_scales,
    const float* d_v_scales,
    float* d_out,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, float scale
) {
    if (batch_m <= 0) return 0;
    if (head_dim <= 0 || head_dim > 256) return -1;
    dim3 grid(num_heads, batch_m);
    kernel_gqa_attention_kv_k8v4_batch<<<grid, 256, 0, decode_stream()>>>(
        d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
        d_out, batch_m, start_pos, num_heads, num_kv_heads, head_dim, scale
    );
    return (int)cudaGetLastError();
}

// ============================================================================
// Oktin v0.1.2 Flagship Kernels (REM-07):
//   - SM version & Hopper sm_90+ TMA/WGMMA capability probe
//   - L2 persistence window pinning & clean reset
//   - Branchless IEEE-754 mantissa magic INT4 -> BF16 unpack
//   - Fast-TurboQuant FWHT + Rademacher sign-flip rotation kernel
// ============================================================================

int oktin_cuda_sm_version(int* out_major, int* out_minor) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return (int)err;
    int major = 0, minor = 0;
    err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (err != cudaSuccess) return (int)err;
    err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (err != cudaSuccess) return (int)err;
    if (out_major) *out_major = major;
    if (out_minor) *out_minor = minor;
    return 0;
}

int oktin_cuda_supports_tma_wgmma(void) {
    int major = 0, minor = 0;
    if (oktin_cuda_sm_version(&major, &minor) != 0) return 0;
    return (major >= 9) ? 1 : 0;
}

int oktin_cuda_l2_pin_window(void* d_ptr, size_t bytes, float hit_ratio) {
    if (!d_ptr || bytes == 0) return -1;
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return (int)err;
    int max_persist = 0;
    err = cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
    if (err != cudaSuccess || max_persist <= 0) {
        return 0; // Unsupported on pre-Ampere GPUs; graceful no-op.
    }
    size_t clamped = bytes > (size_t)max_persist ? (size_t)max_persist : bytes;
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, clamped);
    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.base_ptr = d_ptr;
    attr.accessPolicyWindow.num_bytes = clamped;
    attr.accessPolicyWindow.hitRatio = hit_ratio < 0.0f ? 0.0f : (hit_ratio > 1.0f ? 1.0f : hit_ratio);
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    return (int)cudaStreamSetAttribute(decode_stream(), cudaStreamAttributeAccessPolicyWindow, &attr);
}

int oktin_cuda_l2_reset_window(void) {
    int dev = 0;
    int max_persist = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
    if (max_persist <= 0) {
        return 0; // Unsupported on pre-Ampere GPUs (sm_61, sm_75); graceful no-op.
    }
    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(decode_stream(), cudaStreamAttributeAccessPolicyWindow, &attr);
    return (int)cudaCtxResetPersistingL2Cache();
}

__global__ void kernel_q4_unpack_magic_bf16(
    const uint8_t* __restrict__ packed,
    const __nv_bfloat16* __restrict__ scales_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    size_t total_pairs
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    uint8_t byte = __ldg(&packed[idx]);
    size_t group_idx = idx >> 5; // 32 bytes = 64 nibbles per group
    float sc = oktin_bf16_to_f32(__ldg(&scales_bf16[group_idx]));
    float q0 = (float)((int)(byte & 0x0F) - 8) * sc;
    float q1 = (float)((int)((byte >> 4) & 0x0F) - 8) * sc;
    out_bf16[idx * 2]     = oktin_f32_to_bf16(q0);
    out_bf16[idx * 2 + 1] = oktin_f32_to_bf16(q1);
}

int oktin_q4_unpack_magic_bf16(
    const uint8_t* d_packed,
    const void* d_scales_bf16,
    void* d_out_bf16,
    int rows,
    int cols
) {
    if (!d_packed || !d_scales_bf16 || !d_out_bf16 || rows <= 0 || cols <= 0 || (cols & 63) != 0) {
        return -1;
    }
    size_t total_pairs = ((size_t)rows * (size_t)cols) >> 1;
    int threads = 256;
    size_t blocks = (total_pairs + (size_t)threads - 1) / (size_t)threads;
    kernel_q4_unpack_magic_bf16<<<(unsigned int)blocks, threads, 0, decode_stream()>>>(
        d_packed,
        (const __nv_bfloat16*)d_scales_bf16,
        (__nv_bfloat16*)d_out_bf16,
        total_pairs
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_turbo_fwht_rotate_f32(
    float* __restrict__ vec,
    int head_dim,
    uint64_t seed
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (tid >= head_dim || (head_dim & (head_dim - 1)) != 0 || head_dim > 256) return;
    __shared__ float s_buf[256];
    float* vh = vec + (size_t)h * head_dim;
    // Deterministic Rademacher sign flip (+/-1)
    uint64_t x = seed ^ ((uint64_t)tid * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    float sign = (x & 1ULL) ? -1.0f : 1.0f;
    s_buf[tid] = vh[tid] * sign;
    __syncthreads();
    for (int len = 1; len < head_dim; len <<= 1) {
        if ((tid & len) == 0) {
            float a = s_buf[tid];
            float b = s_buf[tid + len];
            s_buf[tid] = a + b;
            s_buf[tid + len] = a - b;
        }
        __syncthreads();
    }
    float inv_sqrt = rsqrtf((float)head_dim);
    vh[tid] = s_buf[tid] * inv_sqrt;
}

int oktin_turbo_fwht_rotate_f32(
    float* d_vec,
    int num_heads,
    int head_dim,
    uint64_t seed
) {
    if (!d_vec || num_heads <= 0 || head_dim <= 0 || head_dim > 256 || (head_dim & (head_dim - 1)) != 0) {
        return -1;
    }
    kernel_turbo_fwht_rotate_f32<<<num_heads, head_dim, 0, decode_stream()>>>(d_vec, head_dim, seed);
    return (int)cudaGetLastError();
}

// ============================================================================
// Gemma 2/3 elementwise kernels (GeGLU, embedding scale, logit softcap)
// ============================================================================

__global__ void kernel_geglu_tanh_mul(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = gate[idx];
    const float k = 0.7978845608f; // sqrt(2 / pi)
    float inner = k * (g + 0.044715f * g * g * g);
    float gelu = 0.5f * g * (1.0f + tanhf(inner));
    out[idx] = gelu * up[idx];
}

int oktin_geglu_tanh_mul(const float* d_gate, const float* d_up, float* d_out, int n) {
    if (n <= 0) return 0;
    if (!d_gate || !d_up || !d_out) return (int)cudaErrorInvalidValue;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_geglu_tanh_mul<<<blocks, threads, 0, decode_stream()>>>(d_gate, d_up, d_out, n);
    return (int)cudaGetLastError();
}

__global__ void kernel_scale_inplace_f32(float* __restrict__ x, float scale, int n) {
    int idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    x[idx] *= scale;
}

int oktin_scale_inplace_f32(float* d_x, float scale, int n) {
    if (n <= 0) return 0;
    if (!d_x) return (int)cudaErrorInvalidValue;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_scale_inplace_f32<<<blocks, threads, 0, decode_stream()>>>(d_x, scale, n);
    return (int)cudaGetLastError();
}

__global__ void kernel_logit_softcap_f32(float* __restrict__ logits, float cap, int n) {
    int idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    logits[idx] = cap * tanhf(logits[idx] / cap);
}

int oktin_logit_softcap_f32(float* d_logits, float cap, int n) {
    if (n <= 0 || cap <= 0.0f) return 0;
    if (!d_logits) return (int)cudaErrorInvalidValue;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_logit_softcap_f32<<<blocks, threads, 0, decode_stream()>>>(d_logits, cap, n);
    return (int)cudaGetLastError();
}

// ============================================================================
// Multi-GPU zero-NCCL device management, P2P & pinned host staging helpers
// ============================================================================

int oktin_cuda_set_device(int dev) {
    return (int)cudaSetDevice(dev);
}

int oktin_cuda_get_device(int* dev) {
    if (!dev) return (int)cudaErrorInvalidValue;
    return (int)cudaGetDevice(dev);
}

int oktin_cuda_mem_info_device(int dev, size_t* free_b, size_t* total_b) {
    if (!free_b || !total_b) return (int)cudaErrorInvalidValue;
    int prev = 0;
    cudaGetDevice(&prev);
    cudaError_t rc = cudaSetDevice(dev);
    if (rc != cudaSuccess) return (int)rc;
    rc = cudaMemGetInfo(free_b, total_b);
    cudaSetDevice(prev);
    return (int)rc;
}

int oktin_cuda_device_props(int dev, char* name_buf, size_t name_len, int* major, int* minor) {
    cudaDeviceProp prop;
    cudaError_t rc = cudaGetDeviceProperties(&prop, dev);
    if (rc != cudaSuccess) return (int)rc;
    if (name_buf && name_len > 0) {
        strncpy(name_buf, prop.name, name_len - 1);
        name_buf[name_len - 1] = '\0';
    }
    if (major) *major = prop.major;
    if (minor) *minor = prop.minor;
    return 0;
}

int oktin_cuda_can_access_peer(int dev, int peer, int* can_access) {
    if (!can_access) return (int)cudaErrorInvalidValue;
    return (int)cudaDeviceCanAccessPeer(can_access, dev, peer);
}

int oktin_cuda_enable_peer_access(int peer) {
    cudaError_t rc = cudaDeviceEnablePeerAccess(peer, 0);
    if (rc == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        return 0;
    }
    return (int)rc;
}

int oktin_cuda_memcpy_peer_async(
    void* dst,
    int dst_dev,
    const void* src,
    int src_dev,
    size_t bytes,
    void* stream
) {
    return (int)cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, (cudaStream_t)stream);
}

int oktin_cuda_event_create(void** out_event) {
    if (!out_event) return (int)cudaErrorInvalidValue;
    cudaEvent_t ev = nullptr;
    cudaError_t rc = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (rc == cudaSuccess) *out_event = (void*)ev;
    return (int)rc;
}

int oktin_cuda_event_record(void* event, void* stream) {
    return (int)cudaEventRecord((cudaEvent_t)event, (cudaStream_t)stream);
}

int oktin_cuda_stream_wait_event(void* stream, void* event) {
    return (int)cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)event, 0);
}

int oktin_cuda_event_destroy(void* event) {
    if (!event) return 0;
    return (int)cudaEventDestroy((cudaEvent_t)event);
}

int oktin_cuda_malloc_host(void** out_ptr, size_t bytes) {
    if (!out_ptr) return (int)cudaErrorInvalidValue;
    return (int)cudaMallocHost(out_ptr, bytes);
}

int oktin_cuda_free_host(void* ptr) {
    if (!ptr) return 0;
    return (int)cudaFreeHost(ptr);
}

// ============================================================================
// Gated DeltaNet (Linear Attention) constant-state recurrent CUDA kernels
// ============================================================================

__global__ void oktin_causal_conv1d_silu_f32(
    const float* __restrict__ input,
    float* __restrict__ conv_state,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int conv_dim,
    int kernel_size,
    float* __restrict__ out
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim || kernel_size <= 0) return;

    int hist = kernel_size - 1;
    const float* w_row = weight + (size_t)c * kernel_size;
    float x_c = input[c];
    float acc = bias ? bias[c] : 0.0f;

    if (hist > 0 && conv_state != nullptr) {
        float* st = conv_state + (size_t)c * hist;
        for (int k = 0; k < hist; ++k) {
            acc += st[k] * w_row[k];
        }
        for (int k = 0; k < hist - 1; ++k) {
            st[k] = st[k + 1];
        }
        st[hist - 1] = x_c;
    }

    acc += x_c * w_row[hist];
    out[c] = isfinite(acc) ? (acc / (1.0f + expf(-acc))) : 0.0f;
}

int oktin_launch_causal_conv1d_silu_f32(
    const float* d_input,
    float* d_conv_state,
    const float* d_weight,
    const float* d_bias,
    int conv_dim,
    int kernel_size,
    float* d_out
) {
    if (conv_dim <= 0 || kernel_size <= 0 || !d_input || !d_weight || !d_out) {
        return (int)cudaErrorInvalidValue;
    }
    if (kernel_size > 1 && !d_conv_state) {
        return (int)cudaErrorInvalidValue;
    }
    int threads = 256;
    int blocks = (int)(((size_t)conv_dim + threads - 1) / threads);
    oktin_causal_conv1d_silu_f32<<<blocks, threads, 0, decode_stream()>>>(
        d_input, d_conv_state, d_weight, d_bias, conv_dim, kernel_size, d_out
    );
    return (int)cudaGetLastError();
}

__global__ void oktin_deltanet_recurrent_step_f32(
    float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    int num_heads,
    int head_dim,
    float* __restrict__ out
) {
    extern __shared__ float smem[];
    int h = blockIdx.x;
    if (h >= num_heads || head_dim <= 0) return;

    float* q_s = smem;
    float* k_s = smem + head_dim;
    float* red = smem + 2 * head_dim;

    int tid = threadIdx.x;
    size_t off = (size_t)h * head_dim;

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float qv = q[off + d];
        float kv = k[off + d];
        q_s[d] = qv;
        k_s[d] = kv;
        q_sq += qv * qv;
        k_sq += kv * kv;
    }

    red[tid] = q_sq;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float q_inv = rsqrtf(red[0] + 1e-6f) / sqrtf((float)head_dim);
    __syncthreads();

    red[tid] = k_sq;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float k_inv = rsqrtf(red[0] + 1e-6f);
    __syncthreads();

    for (int d = tid; d < head_dim; d += blockDim.x) {
        q_s[d] *= q_inv;
        k_s[d] *= k_inv;
    }
    __syncthreads();

    // NaN-safe decay and gate computation matching linear_attn.rs
    float a_exp = expf(a_log[h]);
    float x_sp = a_raw[h] + dt_bias[h];
    float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
    float alpha = 0.0f;
    if (isfinite(a_exp) && isfinite(sp)) {
        float g = -a_exp * sp;
        if (isfinite(g)) {
            float e = expf(g);
            if (isfinite(e)) {
                alpha = fminf(fmaxf(e, 0.0f), 1.0f);
            }
        }
    }
    float beta_raw = 1.0f / (1.0f + expf(-b_raw[h]));
    float beta = isfinite(beta_raw) ? beta_raw : 0.0f;

    float* mat = state + (size_t)h * head_dim * head_dim;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float* row = mat + (size_t)i * head_dim;
        float dot = 0.0f;
        for (int j = 0; j < head_dim; ++j) {
            dot += row[j] * k_s[j];
        }
        float delta_i = beta * (v[off + i] - dot * alpha);
        float o_acc = 0.0f;
        for (int j = 0; j < head_dim; ++j) {
            float updated = row[j] * alpha + delta_i * k_s[j];
            row[j] = updated;
            o_acc += updated * q_s[j];
        }
        out[off + i] = o_acc;
    }
}

int oktin_launch_deltanet_recurrent_step_f32(
    float* d_state,
    const float* d_q,
    const float* d_k,
    const float* d_v,
    const float* d_a_raw,
    const float* d_b_raw,
    const float* d_a_log,
    const float* d_dt_bias,
    int num_heads,
    int head_dim,
    float* d_out
) {
    if (num_heads <= 0 || head_dim <= 0 || !d_state || !d_q || !d_k || !d_v ||
        !d_a_raw || !d_b_raw || !d_a_log || !d_dt_bias || !d_out) {
        return (int)cudaErrorInvalidValue;
    }
    int threads = 256;
    while (threads > head_dim && threads > 32) threads >>= 1;
    size_t smem_bytes = ((size_t)2 * head_dim + threads) * sizeof(float);
    if (smem_bytes > 48 * 1024) {
        return (int)cudaErrorInvalidValue;
    }
    oktin_deltanet_recurrent_step_f32<<<num_heads, threads, smem_bytes, decode_stream()>>>(
        d_state, d_q, d_k, d_v, d_a_raw, d_b_raw, d_a_log, d_dt_bias,
        num_heads, head_dim, d_out
    );
    return (int)cudaGetLastError();
}

} // extern "C"
