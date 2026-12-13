#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

#include "ops.h"

#ifdef PF_CUDA
bool cuda_ready();
bool run_cuda(const Pixel* src, Pixel* dst, const Stage* stages, int n_stages, const Op* ops, int n_ops);
#endif

#ifdef PF_METAL
bool metal_ready();
bool run_metal(const Pixel* src, Pixel* dst, const Stage* stages, int n_stages, const Op* ops, int n_ops);
#endif

bool is_colour_op(int code) { return code < 20; }
bool is_whole_image_op(int code) { return code >= 40; }

std::vector<Stage> plan_stages(const Op* ops, int n_ops, int w, int h) {
    std::vector<Stage> stages;

    for (int i = 0; i < n_ops; i++) {
        Op op = ops[i];

        if (is_colour_op(op.code) && !stages.empty() && !is_whole_image_op(stages.back().gather.code)) {
            Stage& last = stages.back();
            if (last.op_count == 0) last.first_op = i;
            last.op_count++;
            continue;
        }

        Stage s;
        s.gather = op;
        s.first_op = i;
        s.op_count = 0;
        s.in_w = w;
        s.in_h = h;
        s.out_w = w;
        s.out_h = h;

        if (is_colour_op(op.code)) {
            s.gather.code = OP_NONE;
            s.op_count = 1;
        } else if (op.code == OP_ROTATE_CW || op.code == OP_ROTATE_CCW) {
            s.out_w = h;
            s.out_h = w;
        } else if (op.code == OP_CROP) {
            int x0 = std::min(std::max(int(op.a), 0), w - 1);
            int y0 = std::min(std::max(int(op.b), 0), h - 1);
            s.gather.a = x0;
            s.gather.b = y0;
            s.out_w = std::max(std::min(int(op.c), w - x0), 1);
            s.out_h = std::max(std::min(int(op.d), h - y0), 1);
        } else if (op.code == OP_RESIZE) {
            s.out_w = std::max(int(op.a), 1);
            s.out_h = std::max(int(op.b), 1);
            s.gather.a = s.out_w;
            s.gather.b = s.out_h;
        }

        stages.push_back(s);
        w = s.out_w;
        h = s.out_h;
    }
    return stages;
}

void run_cpu(const Pixel* src, Pixel* dst, const Stage* stages, int n_stages, const Op* ops) {
    std::vector<Pixel> buffers[2];
    const Pixel* in = src;
    int n_threads = std::max(1, int(std::thread::hardware_concurrency()));

    for (int i = 0; i < n_stages; i++) {
        Stage s = stages[i];
        Pixel* out = dst;
        if (i < n_stages - 1) {
            buffers[i % 2].resize(long(s.out_w) * s.out_h);
            out = buffers[i % 2].data();
        }

        std::vector<std::thread> workers;
        for (int t = 0; t < n_threads; t++) {
            workers.emplace_back([=]() {
                for (int y = t; y < s.out_h; y += n_threads) {
                    for (int x = 0; x < s.out_w; x++) {
                        out[long(y) * s.out_w + x] = stage_pixel(in, s, ops, x, y);
                    }
                }
            });
        }
        for (std::thread& worker : workers) worker.join();

        in = out;
    }
}

void equalize(const Pixel* in, Pixel* out, long total) {
    long count[3][256] = {};
    for (long i = 0; i < total; i++) {
        count[0][in[i].r]++;
        count[1][in[i].g]++;
        count[2][in[i].b]++;
    }

    uint8_t table[3][256];
    for (int c = 0; c < 3; c++) {
        long first = 0;
        for (int v = 0; v < 256 && first == 0; v++) first = count[c][v];

        long seen = 0;
        for (int v = 0; v < 256; v++) {
            seen += count[c][v];
            if (total == first) table[c][v] = v;
            else table[c][v] = clamp255(float(seen - first) * 255 / (total - first) + 0.5f);
        }
    }

    for (long i = 0; i < total; i++) {
        out[i] = {table[0][in[i].r], table[1][in[i].g], table[2][in[i].b]};
    }
}

void dither(const Pixel* in, Pixel* out, int w, int h, int levels) {
    long total = long(w) * h;
    std::vector<float> v(total * 3);
    for (long i = 0; i < total; i++) {
        v[i * 3] = in[i].r;
        v[i * 3 + 1] = in[i].g;
        v[i * 3 + 2] = in[i].b;
    }

    float step = 255.0f / (levels - 1);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            for (int c = 0; c < 3; c++) {
                long i = (long(y) * w + x) * 3 + c;
                float old = v[i];
                float now = std::min(std::max(int(old / step + 0.5f) * step, 0.0f), 255.0f);
                float error = old - now;
                v[i] = now;
                if (x + 1 < w) v[i + 3] += error * 7 / 16;
                if (y + 1 < h && x > 0) v[i + long(w - 1) * 3] += error * 3 / 16;
                if (y + 1 < h) v[i + long(w) * 3] += error * 5 / 16;
                if (y + 1 < h && x + 1 < w) v[i + long(w + 1) * 3] += error * 1 / 16;
            }
        }
    }

    for (long i = 0; i < total; i++) {
        out[i] = {clamp255(v[i * 3]), clamp255(v[i * 3 + 1]), clamp255(v[i * 3 + 2])};
    }
}

extern "C" const char* pf_backend() {
#if defined(PF_CUDA)
    if (cuda_ready()) return "cuda";
#elif defined(PF_METAL)
    if (metal_ready()) return "metal";
#endif
    return "none";
}

extern "C" int pf_plan(int width, int height, const Op* ops, int n_ops, int* out_w, int* out_h) {
    std::vector<Stage> stages = plan_stages(ops, n_ops, width, height);
    *out_w = stages.empty() ? width : stages.back().out_w;
    *out_h = stages.empty() ? height : stages.back().out_h;
    return int(stages.size());
}

extern "C" int pf_run(const uint8_t* src, int width, int height, uint8_t* dst, const Op* ops_in, int n_ops, int use_gpu) {
    std::vector<Op> ops(ops_in, ops_in + n_ops);
    for (Op& op : ops) {
        if (op.code == OP_HUE_SHIFT) {
            float angle = op.a * 3.14159265f / 180;
            op.b = std::cos(angle);
            op.c = std::sin(angle);
        }
    }

    std::vector<Stage> stages = plan_stages(ops.data(), n_ops, width, height);
    const Pixel* in = reinterpret_cast<const Pixel*>(src);
    Pixel* final_out = reinterpret_cast<Pixel*>(dst);
    if (stages.empty()) {
        memcpy(final_out, in, long(width) * height * sizeof(Pixel));
        return 0;
    }

    std::vector<Pixel> buffers[2];
    int next = 0;
    size_t i = 0;
    while (i < stages.size()) {
        size_t end = i + 1;
        if (!is_whole_image_op(stages[i].gather.code)) {
            while (end < stages.size() && !is_whole_image_op(stages[end].gather.code)) end++;
        }

        Stage first = stages[i];
        Stage last = stages[end - 1];
        Pixel* out = final_out;
        if (end < stages.size()) {
            buffers[next].resize(long(last.out_w) * last.out_h);
            out = buffers[next].data();
            next = 1 - next;
        }

        bool ok = true;
        if (first.gather.code == OP_EQUALIZE) {
            equalize(in, out, long(first.in_w) * first.in_h);
        } else if (first.gather.code == OP_DITHER) {
            dither(in, out, first.in_w, first.in_h, int(first.gather.a));
        } else if (!use_gpu) {
            run_cpu(in, out, &stages[i], int(end - i), ops.data());
        } else {
#if defined(PF_CUDA)
            ok = run_cuda(in, out, &stages[i], int(end - i), ops.data(), n_ops);
#elif defined(PF_METAL)
            ok = run_metal(in, out, &stages[i], int(end - i), ops.data(), n_ops);
#else
            ok = false;
#endif
        }
        if (!ok) return -1;

        in = out;
        i = end;
    }
    return 0;
}
