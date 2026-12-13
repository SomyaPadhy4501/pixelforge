#ifndef PF_OPS_H
#define PF_OPS_H

#ifndef __METAL_VERSION__
#include <cstdint>
#endif

#ifdef __CUDACC__
#define PF_FN __host__ __device__ inline
#else
#define PF_FN inline
#endif

struct Pixel {
    uint8_t r, g, b;
};

struct Op {
    int code;
    float value;
};

#define OP_BRIGHTEN 0
#define OP_CONTRAST 1
#define OP_GRAYSCALE 2
#define OP_INVERT 3
#define OP_THRESHOLD 4

PF_FN uint8_t clamp255(float v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return uint8_t(v);
}

PF_FN Pixel apply_op(Pixel p, Op op) {
    float r = p.r;
    float g = p.g;
    float b = p.b;
    float gray = 0.299f * r + 0.587f * g + 0.114f * b;

    if (op.code == OP_BRIGHTEN) {
        r = r + op.value;
        g = g + op.value;
        b = b + op.value;
    } else if (op.code == OP_CONTRAST) {
        r = (r - 128) * op.value + 128;
        g = (g - 128) * op.value + 128;
        b = (b - 128) * op.value + 128;
    } else if (op.code == OP_GRAYSCALE) {
        r = gray;
        g = gray;
        b = gray;
    } else if (op.code == OP_INVERT) {
        r = 255 - r;
        g = 255 - g;
        b = 255 - b;
    } else if (op.code == OP_THRESHOLD) {
        float v = (gray > op.value) ? 255.0f : 0.0f;
        r = v;
        g = v;
        b = v;
    }

    Pixel out = {clamp255(r), clamp255(g), clamp255(b)};
    return out;
}

#endif
