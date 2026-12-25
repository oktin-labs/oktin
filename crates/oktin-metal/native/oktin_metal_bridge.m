#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>

// Zero-dependency Apple Silicon Metal bridge using MTLResourceStorageModeShared (Unified Memory).

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLLibrary> g_library = nil;
static id<MTLComputePipelineState> g_q4_gemv = nil;
static id<MTLComputePipelineState> g_rmsnorm = nil;

static int ensure_metal_ready(const char* msl_source) {
    static dispatch_once_t once_dev;
    dispatch_once(&once_dev, ^{
        g_device = MTLCreateSystemDefaultDevice();
        if (g_device != nil) {
            g_queue = [g_device newCommandQueue];
        }
    });
    @autoreleasepool {
        if (g_device == nil) return -1;
        if (g_queue == nil) return -2;
        if (g_library == nil && msl_source != NULL) {
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:msl_source];
            g_library = [g_device newLibraryWithSource:src options:nil error:&err];
            if (g_library == nil) return -3;

            id<MTLFunction> fn_q4 = [g_library newFunctionWithName:@"q4_g64_gemv"];
            if (fn_q4 != nil) {
                g_q4_gemv = [g_device newComputePipelineStateWithFunction:fn_q4 error:&err];
            }
            id<MTLFunction> fn_rms = [g_library newFunctionWithName:@"rmsnorm_f32"];
            if (fn_rms != nil) {
                g_rmsnorm = [g_device newComputePipelineStateWithFunction:fn_rms error:&err];
            }
            if (g_q4_gemv == nil || g_rmsnorm == nil) return -4;
        }
        return 0;
    }
}

int oktin_metal_init(const char* msl_source) {
    return ensure_metal_ready(msl_source);
}

int oktin_metal_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = g_device != nil ? g_device : MTLCreateSystemDefaultDevice();
        return dev != nil ? 1 : 0;
    }
}

uint64_t oktin_metal_recommended_working_set_bytes(void) {
    @autoreleasepool {
        id<MTLDevice> dev = g_device != nil ? g_device : MTLCreateSystemDefaultDevice();
        if (dev == nil) return 0;
        return (uint64_t)[dev recommendedMaxWorkingSetSize];
    }
}

int oktin_metal_has_unified_memory(void) {
    @autoreleasepool {
        id<MTLDevice> dev = g_device != nil ? g_device : MTLCreateSystemDefaultDevice();
        if (dev == nil) return 0;
        return [dev hasUnifiedMemory] ? 1 : 0;
    }
}

static MTLResourceOptions oktin_metal_preferred_options(void) {
    if (g_device != nil && [g_device hasUnifiedMemory]) {
        return MTLResourceStorageModeShared;
    }
    return MTLResourceStorageModeManaged;
}

int oktin_metal_q4_g64_gemv(
    const uint8_t* weight_q4,
    const float* scales,
    const float* x,
    float* out_y,
    uint32_t out_dim,
    uint32_t in_dim
) {
    @autoreleasepool {
        if (g_device == nil || g_q4_gemv == nil || out_dim == 0 || in_dim == 0) return -1;
        size_t w_bytes = (size_t)out_dim * (in_dim >> 1);
        size_t s_bytes = (size_t)out_dim * (in_dim >> 6) * sizeof(float);
        if (s_bytes == 0) return -1;
        size_t x_bytes = (size_t)in_dim * sizeof(float);
        size_t y_bytes = (size_t)out_dim * sizeof(float);

        MTLResourceOptions opts = oktin_metal_preferred_options();
        id<MTLBuffer> buf_w = [g_device newBufferWithBytes:weight_q4 length:w_bytes options:opts];
        id<MTLBuffer> buf_s = [g_device newBufferWithBytes:scales length:s_bytes options:opts];
        id<MTLBuffer> buf_x = [g_device newBufferWithBytes:x length:x_bytes options:opts];
        id<MTLBuffer> buf_y = [g_device newBufferWithLength:y_bytes options:opts];
        if (!buf_w || !buf_s || !buf_x || !buf_y) return -2;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_q4_gemv];
        [enc setBuffer:buf_w offset:0 atIndex:0];
        [enc setBuffer:buf_s offset:0 atIndex:1];
        [enc setBuffer:buf_x offset:0 atIndex:2];
        [enc setBuffer:buf_y offset:0 atIndex:3];
        [enc setBytes:&out_dim length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&in_dim length:sizeof(uint32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(out_dim, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        if (opts == MTLResourceStorageModeManaged) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit synchronizeResource:buf_y];
            [blit endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) return -3;
        memcpy(out_y, [buf_y contents], y_bytes);
        return 0;
    }
}

int oktin_metal_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out_y,
    uint32_t hidden,
    float eps
) {
    @autoreleasepool {
        if (g_device == nil || g_rmsnorm == nil || hidden == 0) return -1;
        size_t bytes = (size_t)hidden * sizeof(float);
        MTLResourceOptions opts = oktin_metal_preferred_options();
        id<MTLBuffer> buf_x = [g_device newBufferWithBytes:x length:bytes options:opts];
        id<MTLBuffer> buf_w = [g_device newBufferWithBytes:w length:bytes options:opts];
        id<MTLBuffer> buf_y = [g_device newBufferWithLength:bytes options:opts];
        if (!buf_x || !buf_w || !buf_y) return -2;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_rmsnorm];
        [enc setBuffer:buf_x offset:0 atIndex:0];
        [enc setBuffer:buf_w offset:0 atIndex:1];
        [enc setBuffer:buf_y offset:0 atIndex:2];
        [enc setBytes:&hidden length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&eps length:sizeof(float) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        if (opts == MTLResourceStorageModeManaged) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit synchronizeResource:buf_y];
            [blit endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) return -3;
        memcpy(out_y, [buf_y contents], bytes);
        return 0;
    }
}
