#include "ops.h"

__global__ void pipeline_kernel(Pixel* pixels, long count, const Op* ops, int n_ops) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= count) return;

    Pixel p = pixels[i];
    for (int k = 0; k < n_ops; k++) {
        p = apply_op(p, ops[k]);
    }
    pixels[i] = p;
}

bool run_cuda(Pixel* pixels, long count, const Op* ops, int n_ops) {
    size_t pixel_bytes = count * sizeof(Pixel);
    size_t op_bytes = n_ops * sizeof(Op);

    Pixel* gpu_pixels = nullptr;
    Op* gpu_ops = nullptr;
    if (cudaMalloc(&gpu_pixels, pixel_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&gpu_ops, op_bytes) != cudaSuccess) {
        cudaFree(gpu_pixels);
        return false;
    }

    cudaMemcpy(gpu_pixels, pixels, pixel_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_ops, ops, op_bytes, cudaMemcpyHostToDevice);

    int threads = 256;
    long blocks = (count + threads - 1) / threads;
    pipeline_kernel<<<blocks, threads>>>(gpu_pixels, count, gpu_ops, n_ops);

    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess) {
        status = cudaMemcpy(pixels, gpu_pixels, pixel_bytes, cudaMemcpyDeviceToHost);
    }

    cudaFree(gpu_pixels);
    cudaFree(gpu_ops);
    return status == cudaSuccess;
}
