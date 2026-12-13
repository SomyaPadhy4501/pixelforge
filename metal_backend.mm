#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include "ops.h"

#ifndef PF_SRC_DIR
#define PF_SRC_DIR "."
#endif

static const char* kernel_source = R"(
kernel void pipeline_kernel(device Pixel* pixels [[buffer(0)]],
                            constant Op* ops [[buffer(1)]],
                            constant int& n_ops [[buffer(2)]],
                            constant uint& count [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= count) return;

    Pixel p = pixels[i];
    for (int k = 0; k < n_ops; k++) {
        p = apply_op(p, ops[k]);
    }
    pixels[i] = p;
}
)";

static id<MTLDevice> device = nil;
static id<MTLCommandQueue> queue = nil;
static id<MTLComputePipelineState> pipeline = nil;

bool run_metal(Pixel* pixels, long count, const Op* ops, int n_ops) {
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

            id<MTLFunction> function = [library newFunctionWithName:@"pipeline_kernel"];
            pipeline = [device newComputePipelineStateWithFunction:function error:&error];
            if (pipeline == nil) {
                printf("Metal pipeline error:\n%s\n", error.localizedDescription.UTF8String);
                return false;
            }
            queue = [device newCommandQueue];
        }

        size_t pixel_bytes = count * sizeof(Pixel);
        id<MTLBuffer> buffer = [device newBufferWithBytes:pixels
                                                   length:pixel_bytes
                                                  options:MTLResourceStorageModeShared];
        uint32_t count32 = (uint32_t)count;

        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer offset:0 atIndex:0];
        [encoder setBytes:ops length:n_ops * sizeof(Op) atIndex:1];
        [encoder setBytes:&n_ops length:sizeof(int) atIndex:2];
        [encoder setBytes:&count32 length:sizeof(uint32_t) atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];

        if (commands.status != MTLCommandBufferStatusCompleted) {
            printf("Metal run failed\n");
            return false;
        }

        memcpy(pixels, buffer.contents, pixel_bytes);
        return true;
    }
}
