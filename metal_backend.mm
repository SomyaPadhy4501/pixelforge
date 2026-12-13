#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include "ops.h"

#ifndef PF_SRC_DIR
#define PF_SRC_DIR "."
#endif

static const char* kernel_source = R"(
kernel void stage_kernel(device const Pixel* src [[buffer(0)]],
                         device Pixel* dst [[buffer(1)]],
                         constant Stage& s [[buffer(2)]],
                         device const Op* ops [[buffer(3)]],
                         uint2 pos [[thread_position_in_grid]]) {
    int x = int(pos.x);
    int y = int(pos.y);
    if (x >= s.out_w || y >= s.out_h) return;

    dst[y * s.out_w + x] = stage_pixel(src, s, ops, x, y);
}
)";

static id<MTLDevice> device = nil;
static id<MTLCommandQueue> queue = nil;
static id<MTLComputePipelineState> pipeline = nil;
static id<MTLBuffer> buffer_a = nil;
static id<MTLBuffer> buffer_b = nil;

bool run_metal(const Pixel* src, Pixel* dst, const Stage* stages, int n_stages, const Op* ops, int n_ops) {
    @autoreleasepool {
        if (pipeline == nil) {
            device = MTLCreateSystemDefaultDevice();
            if (device == nil) {
                printf("no Metal GPU found\n");
                return false;
            }

            NSError* error = nil;
            NSString* ops_path = [NSString stringWithUTF8String:PF_SRC_DIR "/ops.h"];
            NSString* ops_source = [NSString stringWithContentsOfFile:ops_path
                                                             encoding:NSUTF8StringEncoding
                                                                error:&error];
            if (ops_source == nil) {
                printf("could not read %s\n", ops_path.UTF8String);
                return false;
            }

            NSString* source = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n%@\n%s",
                                                          ops_source, kernel_source];
            id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
            if (library == nil) {
                printf("Metal compile error:\n%s\n", error.localizedDescription.UTF8String);
                return false;
            }

            id<MTLFunction> function = [library newFunctionWithName:@"stage_kernel"];
            pipeline = [device newComputePipelineStateWithFunction:function error:&error];
            if (pipeline == nil) {
                printf("Metal pipeline error:\n%s\n", error.localizedDescription.UTF8String);
                return false;
            }
            queue = [device newCommandQueue];
        }

        long in_count = long(stages[0].in_w) * stages[0].in_h;
        long out_count = long(stages[n_stages - 1].out_w) * stages[n_stages - 1].out_h;
        long biggest = in_count;
        for (int i = 0; i < n_stages; i++) {
            long count = long(stages[i].out_w) * stages[i].out_h;
            if (count > biggest) biggest = count;
        }

        if (buffer_a == nil || buffer_a.length < biggest * sizeof(Pixel)) {
            buffer_a = [device newBufferWithLength:biggest * sizeof(Pixel) options:MTLResourceStorageModeShared];
            buffer_b = [device newBufferWithLength:biggest * sizeof(Pixel) options:MTLResourceStorageModeShared];
        }
        id<MTLBuffer> a = buffer_a;
        id<MTLBuffer> b = buffer_b;
        id<MTLBuffer> op_buffer = [device newBufferWithBytes:ops length:n_ops * sizeof(Op) options:MTLResourceStorageModeShared];
        memcpy(a.contents, src, in_count * sizeof(Pixel));

        id<MTLCommandBuffer> commands = [queue commandBuffer];
        for (int i = 0; i < n_stages; i++) {
            Stage s = stages[i];
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:a offset:0 atIndex:0];
            [encoder setBuffer:b offset:0 atIndex:1];
            [encoder setBytes:&s length:sizeof(Stage) atIndex:2];
            [encoder setBuffer:op_buffer offset:0 atIndex:3];
            [encoder dispatchThreads:MTLSizeMake(s.out_w, s.out_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [encoder endEncoding];

            id<MTLBuffer> swap = a;
            a = b;
            b = swap;
        }
        [commands commit];
        [commands waitUntilCompleted];

        if (commands.status != MTLCommandBufferStatusCompleted) {
            printf("Metal run failed\n");
            return false;
        }

        memcpy(dst, a.contents, out_count * sizeof(Pixel));
        return true;
    }
}
