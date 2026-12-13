#ifndef PF_OPS_H
#define PF_OPS_H

#ifndef __METAL_VERSION__
#include <cstdint>
#endif

#if defined(__CUDACC__)
#define PF_FN __host__ __device__ inline
#define PF_MEM
#elif defined(__METAL_VERSION__)
#define PF_FN inline
#define PF_MEM device
#else
#define PF_FN inline
#define PF_MEM
#endif

struct Pixel {
    uint8_t r, g, b;
};

struct Op {
    int code;
    float a, b, c, d;
};

struct Stage {
    Op gather;
    int first_op;
    int op_count;
    int in_w, in_h;
    int out_w, out_h;
};

#define OP_NONE -1

#define OP_BRIGHTEN 0
#define OP_CONTRAST 1
#define OP_GRAYSCALE 2
#define OP_INVERT 3
#define OP_THRESHOLD 4
#define OP_SEPIA 5
#define OP_SATURATION 6
#define OP_HUE_SHIFT 7
#define OP_CHANNEL 8
#define OP_POSTERIZE 9
#define OP_VIGNETTE 10

#define OP_BOX_BLUR 20
#define OP_GAUSSIAN_BLUR 21
#define OP_MEDIAN 22
#define OP_SHARPEN 23
#define OP_EDGES 24
#define OP_EMBOSS 25

#define OP_FLIP_H 30
#define OP_FLIP_V 31
#define OP_ROTATE_CW 32
#define OP_ROTATE_CCW 33
#define OP_CROP 34
#define OP_RESIZE 35

#define OP_EQUALIZE 40
#define OP_DITHER 41

PF_FN uint8_t clamp255(float v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return uint8_t(v);
}

PF_FN Pixel apply_op(Pixel p, Op op, int x, int y, int w, int h) {
    float r = p.r;
    float g = p.g;
    float b = p.b;
    float gray = 0.299f * r + 0.587f * g + 0.114f * b;

    if (op.code == OP_BRIGHTEN) {
        r = r + op.a;
        g = g + op.a;
        b = b + op.a;
    } else if (op.code == OP_CONTRAST) {
        r = (r - 128) * op.a + 128;
        g = (g - 128) * op.a + 128;
        b = (b - 128) * op.a + 128;
    } else if (op.code == OP_GRAYSCALE) {
        r = gray;
        g = gray;
        b = gray;
    } else if (op.code == OP_INVERT) {
        r = 255 - r;
        g = 255 - g;
        b = 255 - b;
    } else if (op.code == OP_THRESHOLD) {
        float v = (gray > op.a) ? 255.0f : 0.0f;
        r = v;
        g = v;
        b = v;
    } else if (op.code == OP_SEPIA) {
        float nr = 0.393f * r + 0.769f * g + 0.189f * b;
        float ng = 0.349f * r + 0.686f * g + 0.168f * b;
        float nb = 0.272f * r + 0.534f * g + 0.131f * b;
        r = nr;
        g = ng;
        b = nb;
    } else if (op.code == OP_SATURATION) {
        r = gray + (r - gray) * op.a;
        g = gray + (g - gray) * op.a;
        b = gray + (b - gray) * op.a;
    } else if (op.code == OP_HUE_SHIFT) {
        float c = op.b;
        float s = op.c;
        float nr = (0.213f + c * 0.787f - s * 0.213f) * r + (0.715f - c * 0.715f - s * 0.715f) * g + (0.072f - c * 0.072f + s * 0.928f) * b;
        float ng = (0.213f - c * 0.213f + s * 0.143f) * r + (0.715f + c * 0.285f + s * 0.140f) * g + (0.072f - c * 0.072f - s * 0.283f) * b;
        float nb = (0.213f - c * 0.213f - s * 0.787f) * r + (0.715f - c * 0.715f + s * 0.715f) * g + (0.072f + c * 0.928f + s * 0.072f) * b;
        r = nr;
        g = ng;
        b = nb;
    } else if (op.code == OP_CHANNEL) {
        int keep = int(op.a);
        if (keep != 0) r = 0;
        if (keep != 1) g = 0;
        if (keep != 2) b = 0;
    } else if (op.code == OP_POSTERIZE) {
        float step = 255.0f / (op.a - 1);
        r = int(r / step + 0.5f) * step;
        g = int(g / step + 0.5f) * step;
        b = int(b / step + 0.5f) * step;
    } else if (op.code == OP_VIGNETTE) {
        float dx = (x - w * 0.5f) / (w * 0.5f);
        float dy = (y - h * 0.5f) / (h * 0.5f);
        float f = 1 - op.a * (dx * dx + dy * dy) * 0.5f;
        r = r * f;
        g = g * f;
        b = b * f;
    }

    Pixel out = {clamp255(r), clamp255(g), clamp255(b)};
    return out;
}

PF_FN Pixel read_pixel(PF_MEM const Pixel* src, int w, int h, int x, int y) {
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x >= w) x = w - 1;
    if (y >= h) y = h - 1;
    return src[y * w + x];
}

PF_FN Pixel gather_pixel(PF_MEM const Pixel* src, int w, int h, Op op, int x, int y) {
    int code = op.code;

    if (code == OP_FLIP_H) return read_pixel(src, w, h, w - 1 - x, y);
    if (code == OP_FLIP_V) return read_pixel(src, w, h, x, h - 1 - y);
    if (code == OP_ROTATE_CW) return read_pixel(src, w, h, y, h - 1 - x);
    if (code == OP_ROTATE_CCW) return read_pixel(src, w, h, w - 1 - y, x);
    if (code == OP_CROP) return read_pixel(src, w, h, x + int(op.a), y + int(op.b));

    if (code == OP_RESIZE) {
        float fx = (x + 0.5f) * w / op.a - 0.5f;
        float fy = (y + 0.5f) * h / op.b - 0.5f;
        if (fx < 0) fx = 0;
        if (fy < 0) fy = 0;
        int x0 = int(fx);
        int y0 = int(fy);
        float tx = fx - x0;
        float ty = fy - y0;
        Pixel p00 = read_pixel(src, w, h, x0, y0);
        Pixel p10 = read_pixel(src, w, h, x0 + 1, y0);
        Pixel p01 = read_pixel(src, w, h, x0, y0 + 1);
        Pixel p11 = read_pixel(src, w, h, x0 + 1, y0 + 1);
        float r = (p00.r * (1 - tx) + p10.r * tx) * (1 - ty) + (p01.r * (1 - tx) + p11.r * tx) * ty;
        float g = (p00.g * (1 - tx) + p10.g * tx) * (1 - ty) + (p01.g * (1 - tx) + p11.g * tx) * ty;
        float b = (p00.b * (1 - tx) + p10.b * tx) * (1 - ty) + (p01.b * (1 - tx) + p11.b * tx) * ty;
        Pixel out = {clamp255(r + 0.5f), clamp255(g + 0.5f), clamp255(b + 0.5f)};
        return out;
    }

    if (code == OP_MEDIAN) {
        int radius = int(op.a);
        uint8_t v[3][49];
        int n = 0;
        for (int dy = -radius; dy <= radius; dy++) {
            for (int dx = -radius; dx <= radius; dx++) {
                Pixel q = read_pixel(src, w, h, x + dx, y + dy);
                v[0][n] = q.r;
                v[1][n] = q.g;
                v[2][n] = q.b;
                n++;
            }
        }
        for (int c = 0; c < 3; c++) {
            for (int i = 1; i < n; i++) {
                uint8_t key = v[c][i];
                int j = i - 1;
                while (j >= 0 && v[c][j] > key) {
                    v[c][j + 1] = v[c][j];
                    j--;
                }
                v[c][j + 1] = key;
            }
        }
        Pixel out = {v[0][n / 2], v[1][n / 2], v[2][n / 2]};
        return out;
    }

    if (code == OP_EDGES) {
        float gx = 0;
        float gy = 0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                Pixel q = read_pixel(src, w, h, x + dx, y + dy);
                float v = 0.299f * q.r + 0.587f * q.g + 0.114f * q.b;
                gx += v * dx * (dy == 0 ? 2 : 1);
                gy += v * dy * (dx == 0 ? 2 : 1);
            }
        }
        float m = (gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy);
        Pixel out = {clamp255(m), clamp255(m), clamp255(m)};
        return out;
    }

    if (code == OP_BOX_BLUR || code == OP_GAUSSIAN_BLUR || code == OP_SHARPEN || code == OP_EMBOSS) {
        int radius = (code == OP_BOX_BLUR || code == OP_GAUSSIAN_BLUR) ? int(op.a) : 1;
        float row[17];
        row[0] = 1;
        for (int k = 1; k <= 2 * radius; k++) row[k] = row[k - 1] * (2 * radius - k + 1) / k;

        float r = 0, g = 0, b = 0, total = 0;
        for (int dy = -radius; dy <= radius; dy++) {
            for (int dx = -radius; dx <= radius; dx++) {
                float weight = 1;
                if (code == OP_GAUSSIAN_BLUR) weight = row[dy + radius] * row[dx + radius];
                if (code == OP_SHARPEN) weight = (dx == 0 && dy == 0) ? 1 + 4 * op.a : ((dx == 0 || dy == 0) ? -op.a : 0);
                if (code == OP_EMBOSS) weight = (dx == 0 && dy == 0) ? 1 : dx + dy;
                Pixel q = read_pixel(src, w, h, x + dx, y + dy);
                r += weight * q.r;
                g += weight * q.g;
                b += weight * q.b;
                total += weight;
            }
        }
        Pixel out = {clamp255(r / total + 0.5f), clamp255(g / total + 0.5f), clamp255(b / total + 0.5f)};
        return out;
    }

    return read_pixel(src, w, h, x, y);
}

PF_FN Pixel stage_pixel(PF_MEM const Pixel* src, Stage s, PF_MEM const Op* ops, int x, int y) {
    Pixel p = gather_pixel(src, s.in_w, s.in_h, s.gather, x, y);
    for (int k = 0; k < s.op_count; k++) {
        p = apply_op(p, ops[s.first_op + k], x, y, s.out_w, s.out_h);
    }
    return p;
}

#endif
