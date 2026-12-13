#include "ops.h"

static Pixel* buffer_a = nullptr;
static Pixel* buffer_b = nullptr;
static long buffer_pixels = 0;
static Op* gpu_ops = nullptr;
static int gpu_op_count = 0;

bool cuda_ready() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

__global__ void stage_kernel(const Pixel* src, Pixel* dst, Stage s, const Op* ops) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= s.out_w || y >= s.out_h) return;

    dst[y * s.out_w + x] = stage_pixel(src, s, ops, x, y);
}

bool run_cuda(const Pixel* src, Pixel* dst, const Stage* stages, int n_stages, const Op* ops, int n_ops) {
    long in_count = long(stages[0].in_w) * stages[0].in_h;
    long out_count = long(stages[n_stages - 1].out_w) * stages[n_stages - 1].out_h;
    long biggest = in_count;
    for (int i = 0; i < n_stages; i++) {
        long count = long(stages[i].out_w) * stages[i].out_h;
        if (count > biggest) biggest = count;
    }

    if (biggest > buffer_pixels) {
        cudaFree(buffer_a);
        cudaFree(buffer_b);
        buffer_pixels = 0;
        if (cudaMalloc(&buffer_a, biggest * sizeof(Pixel)) != cudaSuccess) return false;
        if (cudaMalloc(&buffer_b, biggest * sizeof(Pixel)) != cudaSuccess) return false;
        buffer_pixels = biggest;
    }
    if (n_ops > gpu_op_count) {
        cudaFree(gpu_ops);
        gpu_op_count = 0;
        if (cudaMalloc(&gpu_ops, n_ops * sizeof(Op)) != cudaSuccess) return false;
        gpu_op_count = n_ops;
    }

    Pixel* a = buffer_a;
    Pixel* b = buffer_b;
    cudaMemcpy(a, src, in_count * sizeof(Pixel), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_ops, ops, n_ops * sizeof(Op), cudaMemcpyHostToDevice);

    for (int i = 0; i < n_stages; i++) {
        Stage s = stages[i];
        dim3 threads(16, 16);
        dim3 blocks((s.out_w + 15) / 16, (s.out_h + 15) / 16);
        stage_kernel<<<blocks, threads>>>(a, b, s, gpu_ops);

        Pixel* swap = a;
        a = b;
        b = swap;
    }

    return cudaGetLastError() == cudaSuccess &&
           cudaMemcpy(dst, a, out_count * sizeof(Pixel), cudaMemcpyDeviceToHost) == cudaSuccess;
}
