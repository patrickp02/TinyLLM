#include <algorithm>
#include <cmath>
#include <cstdint>
#include <arm_neon.h>

extern "C" void project8(const int8_t* weights, const float* scales, const float* x, float* out) {
    alignas(64) int8_t q[640];
    float peak = 0;
    for (int c = 0; c < 640; ++c) peak = std::max(peak, std::abs(x[c]));
    const float scale = peak ? peak / 127.f : 1.f;
    for (int c = 0; c < 640; ++c)
        q[c] = static_cast<int8_t>(std::clamp(std::nearbyint(x[c] / scale), -127.f, 127.f));
    for (int r = 0; r < 16384; r += 4) {
        int32x4_t sums[4] = {};
        for (int c = 0; c < 640; c += 16) {
            const auto activation = vld1q_s8(q + c);
            for (int i = 0; i < 4; ++i) {
                const auto w = vld1q_s8(weights + (r + i) * 640 + c);
                sums[i] = vdotq_s32(sums[i], w, activation);
            }
        }
        for (int i = 0; i < 4; ++i) out[r + i] = (vaddvq_s32(sums[i]) * scale) * scales[r + i];
    }
}
