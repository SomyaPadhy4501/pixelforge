#include "ops.h"

#ifdef PF_CUDA
bool run_cuda(Pixel* pixels, long count, const Op* ops, int n_ops);
#endif

#ifdef PF_METAL
bool run_metal(Pixel* pixels, long count, const Op* ops, int n_ops);
#endif

void run_cpu(Pixel* pixels, long count, const Op* ops, int n_ops) {
    for (long i = 0; i < count; i++) {
        Pixel p = pixels[i];
        for (int k = 0; k < n_ops; k++) {
            p = apply_op(p, ops[k]);
        }
        pixels[i] = p;
    }
}

extern "C" const char* pf_backend() {
#if defined(PF_CUDA)
    return "cuda";
#elif defined(PF_METAL)
    return "metal";
#else
    return "none";
#endif
}

extern "C" int pf_run(uint8_t* data, int width, int height, const Op* ops, int n_ops, int use_gpu) {
    Pixel* pixels = reinterpret_cast<Pixel*>(data);
    long count = long(width) * height;

    if (n_ops == 0) return 0;

    if (!use_gpu) {
        run_cpu(pixels, count, ops, n_ops);
        return 0;
    }

#if defined(PF_CUDA)
    return run_cuda(pixels, count, ops, n_ops) ? 0 : -1;
#elif defined(PF_METAL)
    return run_metal(pixels, count, ops, n_ops) ? 0 : -1;
#else
    return -1;
#endif
}
