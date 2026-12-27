// Standalone check: the fast version must match the C++ version bit for bit, and
// must not write outside its output. Exits with 1 on any difference.
#include "preprocess.h"
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    const float scale[3] = {0.0171f, 0.0175f, 0.0174f}, bias[3] = {-2.118f, -2.036f, -1.804f};
    unsigned rng = 1;
    int cases = 0;
    for (size_t w = 1; w <= 70; ++w)
        for (size_t h : {1u, 3u})
            for (size_t pad : {0u, 7u})
                for (int swap : {0, 1}) {
                    const size_t stride = 3 * w + pad, guard = 32;
                    std::vector<uint8_t> src(stride * h);
                    for (auto& v : src) { rng = rng * 1664525u + 1013904223u; v = rng >> 24; }
                    std::vector<float> a(3 * w * h + guard, 7.f), b = a;
                    vs_preprocess(src.data(), w, h, stride, scale, bias, swap, a.data());
                    vs_preprocess_ref(src.data(), w, h, stride, scale, bias, swap, b.data());
                    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float))) {
                        std::printf("MISMATCH w=%zu h=%zu pad=%zu swap=%d\n", w, h, pad, swap);
                        return 1;
                    }
                    ++cases;
                }
    std::printf("%s: %d cases identical to the C++ version\n", vs_preprocess_impl(), cases);
    return 0;
}
