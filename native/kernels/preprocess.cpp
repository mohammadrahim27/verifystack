#include "preprocess.h"

// Built with -ffp-contract=off: a fused multiply-add rounds differently, and the
// C++ and assembly versions must give bit-identical results.

namespace {
struct Planes { float* p[3]; };

Planes planes(float* dst, size_t pixels, int swap_rb) {
    // p[i] is where channel i of the *source* pixel goes
    Planes out{{dst, dst + pixels, dst + 2 * pixels}};
    if (swap_rb) { float* t = out.p[0]; out.p[0] = out.p[2]; out.p[2] = t; }
    return out;
}

void row(const uint8_t* s, size_t n, const float* scale, const float* bias, float* a, float* b, float* c) {
    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<float>(s[3 * i]) * scale[0] + bias[0];
        b[i] = static_cast<float>(s[3 * i + 1]) * scale[1] + bias[1];
        c[i] = static_cast<float>(s[3 * i + 2]) * scale[2] + bias[2];
    }
}

// scale/bias are given in output order (R,G,B); reorder them to source order
void source_order(const float* in, int swap_rb, float* out) {
    out[0] = in[swap_rb ? 2 : 0]; out[1] = in[1]; out[2] = in[swap_rb ? 0 : 2];
}
}  // namespace

#if defined(__aarch64__)
extern "C" void vs_row_neon(const uint8_t* src, float* a, float* b, float* c,
                            size_t blocks_of_16, const float* scale, const float* bias);
#endif

extern "C" void vs_preprocess_ref(const uint8_t* src, size_t w, size_t h, size_t stride,
                                  const float* scale, const float* bias, int swap_rb, float* dst) {
    float sc[3], bi[3];
    source_order(scale, swap_rb, sc);
    source_order(bias, swap_rb, bi);
    const Planes d = planes(dst, w * h, swap_rb);
    for (size_t y = 0; y < h; ++y)
        row(src + y * stride, w, sc, bi, d.p[0] + y * w, d.p[1] + y * w, d.p[2] + y * w);
}

extern "C" void vs_preprocess(const uint8_t* src, size_t w, size_t h, size_t stride,
                              const float* scale, const float* bias, int swap_rb, float* dst) {
#if defined(__aarch64__)
    float sc[3], bi[3];
    source_order(scale, swap_rb, sc);
    source_order(bias, swap_rb, bi);
    const Planes d = planes(dst, w * h, swap_rb);
    const size_t fast = w / 16 * 16;
    for (size_t y = 0; y < h; ++y) {
        const uint8_t* s = src + y * stride;
        float *a = d.p[0] + y * w, *b = d.p[1] + y * w, *c = d.p[2] + y * w;
        if (fast) vs_row_neon(s, a, b, c, fast / 16, sc, bi);
        row(s + 3 * fast, w - fast, sc, bi, a + fast, b + fast, c + fast);
    }
#else
    vs_preprocess_ref(src, w, h, stride, scale, bias, swap_rb, dst);
#endif
}

extern "C" const char* vs_preprocess_impl() {
#if defined(__aarch64__)
    return "arm64 assembly (NEON)";
#else
    return "C++";
#endif
}
