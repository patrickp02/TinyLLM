#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#ifndef _OPENMP
#error Compile with OpenMP enabled
#endif

// Each tile holds two output channels, interleaving gate and up in 16-byte strips.
static float quantize_input(const float* x, int8_t* q) {
    float peak = 0;
    for (int c = 0; c < 640; ++c) peak = std::max(peak, std::abs(x[c]));
    const float scale = peak ? peak / 127.f : 1.f;
    for (int c = 0; c < 640; ++c)
        q[c] = static_cast<int8_t>(std::clamp(std::nearbyint(x[c] / scale), -127.f, 127.f));

    return scale;
}

template<bool track_peak>
static inline void gate_tile(const int8_t* weights, const float* scales, const int8_t* q,
                             float scale, int tile, float* out, float& peak) {
    const int8_t* w = weights + tile * 4 * 640;
    int32x4_t sums[4] = {};
    for (int c = 0; c < 640; c += 16, w += 64) {
        const auto a = vld1q_s8(q + c);
        for (int lane = 0; lane < 4; ++lane)
            sums[lane] = vdotq_s32(sums[lane], vld1q_s8(w + 16 * lane), a);
    }
    for (int pair = 0; pair < 2; ++pair) {
        const int row = tile * 2 + pair;
        const float gate = (vaddvq_s32(sums[2 * pair]) * scale) * scales[2 * row];
        const float up = (vaddvq_s32(sums[2 * pair + 1]) * scale) * scales[2 * row + 1];
        out[row] = (gate / (1.f + std::exp(-gate))) * up;
        if constexpr (track_peak) peak = std::max(peak, std::abs(out[row]));
    }
}

template<int width>
static void gate_up_impl(const int8_t* weights, const float* scales, const float* x,
                        float* out, int threads) {
    alignas(64) int8_t q[640];
    const float scale = quantize_input(x, q);
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
    for (int tile = 0; tile < width / 2; ++tile) {
        float unused = 0;
        gate_tile<false>(weights, scales, q, scale, tile, out, unused);
    }
}

// Single-token, single-core path. Down weights are tiled [160,width/16,4,16].
template<int width>
static void feed_forward_impl(const int8_t* weights, const float* scales, const float* x,
                             const int8_t* down, float weight_scale, float* out) {
    alignas(64) int8_t q[640];
    const float scale = quantize_input(x, q);
    alignas(64) float hidden[width];
    float peak = 0;
    for (int tile = 0; tile < width / 2; ++tile)
        gate_tile<true>(weights, scales, q, scale, tile, hidden, peak);
    const float hidden_scale = peak ? peak / 127.f : 1.f;
    alignas(64) int8_t h[width];
    for (int c = 0; c < width; ++c)
        h[c] = static_cast<int8_t>(std::clamp(std::nearbyint(hidden[c] / hidden_scale), -127.f, 127.f));
    for (int r = 0; r < 640; r += 4) {
        int32x4_t sums[4] = {};
        for (int c = 0; c < width; c += 16, down += 64) {
            const auto a = vld1q_s8(h + c);
            for (int lane = 0; lane < 4; ++lane)
                sums[lane] = vdotq_s32(sums[lane], vld1q_s8(down + 16 * lane), a);
        }
        for (int lane = 0; lane < 4; ++lane)
            out[r + lane] = (vaddvq_s32(sums[lane]) * hidden_scale) * weight_scale;
    }
}

extern "C" void gate_up(const int8_t* w, const float* scales, const float* x, float* out, int threads) {
    gate_up_impl<1792>(w, scales, x, out, threads);
}
extern "C" void feed_forward(const int8_t* w, const float* scales, const float* x,
                                  const int8_t* down, float down_scale, float* out) {
    feed_forward_impl<1792>(w, scales, x, down, down_scale, out);
}

extern "C" void gate_up_1536(const int8_t* w, const float* scales, const float* x, float* out, int threads) {
    gate_up_impl<1536>(w, scales, x, out, threads);
}
extern "C" void feed_forward_1536(const int8_t* w, const float* scales, const float* x,
                                  const int8_t* down, float down_scale, float* out) {
    feed_forward_impl<1536>(w, scales, x, down, down_scale, out);
}
