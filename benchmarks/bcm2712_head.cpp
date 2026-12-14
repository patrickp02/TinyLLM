#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define HAS_SDOT 1
#else
#define HAS_SDOT 0
#endif

// TinyLLM's tied vocabulary head, one input token at a time.
constexpr int rows = 16384;
constexpr int cols = 640;
constexpr int inputs = 8;
using Kernel = void (*)(const uint8_t*, const int8_t*, int32_t*);

void row_major(const uint8_t* weights, const int8_t* x, int32_t* y) {
    for (int r = 0; r < rows; ++r) {
        int32_t sum = 0;
        for (int c = 0; c < cols; ++c)
            sum += (int(weights[r * cols + c]) - 8) * x[c];
        y[r] = sum;
    }
}

// A 16-byte load covers 4 output rows × 8 input columns. For each row,
// the low and high nibbles hold the first and second groups of four weights.
std::vector<uint8_t> pack(const std::vector<uint8_t>& weights) {
    std::vector<uint8_t> packed;
    packed.reserve(weights.size() / 2);
    for (int r = 0; r < rows; r += 4)
        for (int c = 0; c < cols; c += 8)
            for (int lane = 0; lane < 4; ++lane)
                for (int j = 0; j < 4; ++j) {
                    const int i = (r + lane) * cols + c + j;
                    packed.push_back(uint8_t(weights[i] | (weights[i + 4] << 4)));
                }
    return packed;
}

void packed_scalar(const uint8_t* weights, const int8_t* x, int32_t* y) {
    for (int r = 0; r < rows; r += 4) {
        int32_t sums[4] = {};
        for (int c = 0; c < cols; c += 8, weights += 16)
            for (int lane = 0; lane < 4; ++lane)
                for (int j = 0; j < 4; ++j) {
                    const int w = weights[4 * lane + j];
                    sums[lane] += ((w & 15) - 8) * x[c + j] + ((w >> 4) - 8) * x[c + j + 4];
                }
        std::copy_n(sums, 4, y + r);
    }
}

#if HAS_SDOT
void packed_sdot(const uint8_t* weights, const int8_t* x, int32_t* y) {
    const uint8x16_t mask = vdupq_n_u8(15);
    const int8x16_t offset = vdupq_n_s8(8);
    for (int r = 0; r < rows; r += 4) {
        int32x4_t low = vdupq_n_s32(0), high = vdupq_n_s32(0);
        for (int c = 0; c < cols; c += 8, weights += 16) {
            const uint8x16_t tile = vld1q_u8(weights);
            const int32x2_t input = vreinterpret_s32_s8(vld1_s8(x + c));
            const int8x16_t wl = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(tile, mask)), offset);
            const int8x16_t wh = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(tile, 4)), offset);
            low = vdotq_s32(low, wl, vreinterpretq_s8_s32(vdupq_lane_s32(input, 0)));
            high = vdotq_s32(high, wh, vreinterpretq_s8_s32(vdupq_lane_s32(input, 1)));
        }
        vst1q_s32(y + r, vaddq_s32(low, high));
    }
}
#endif

int main(int argc, char** argv) {
    char* end = nullptr;
    const long iterations = argc == 2 ? std::strtol(argv[1], &end, 10) : 40;
    if (argc > 2 || (end && *end) || iterations < 1 || iterations > 100000) {
        std::fprintf(stderr, "Usage: bcm2712_head [iterations: 1-100000]\n");
        return 2;
    }
    std::mt19937 rng(2712);
    std::vector<uint8_t> weights(rows * cols);
    std::vector<int8_t> activations(inputs * cols);
    for (auto& w : weights) w = uint8_t(rng() % 16);
    for (auto& x : activations) x = int8_t(int(rng() % 256) - 128);
    const auto packed = pack(weights);
    std::vector<int32_t> expected(rows), actual(rows);
    struct Case {
        const char* name;
        Kernel run;
        const std::vector<uint8_t>& data;
    };
    const Case cases[] = {
        {"row_major_8bit", row_major, weights},
        {"packed_4bit_scalar", packed_scalar, packed},
#if HAS_SDOT
        {"packed_4bit_sdot", packed_sdot, packed},
#endif
    };
    for (int i = 0; i < inputs; ++i) {
        const int8_t* x = activations.data() + i * cols;
        row_major(weights.data(), x, expected.data());
        for (const auto& test : cases) {
            test.run(test.data.data(), x, actual.data());
            if (expected != actual) {
                std::fprintf(stderr, "%s mismatch on input %d\n", test.name, i);
                return 1;
            }
        }
    }
    std::printf("Outputs match on %d inputs. Cortex-A76 SDOT enabled: %s\n", inputs, HAS_SDOT ? "yes" : "no");
    for (const auto& test : cases) {
        std::vector<double> timings;
        int64_t checksum = 0;
        for (int trial = 0; trial < 5; ++trial) {
            test.run(test.data.data(), activations.data(), actual.data());
            const auto start = std::chrono::steady_clock::now();
            for (long i = 0; i < iterations; ++i) {
                test.run(test.data.data(), activations.data() + (i % inputs) * cols, actual.data());
                checksum += actual[i % rows];
            }
            const auto elapsed = std::chrono::steady_clock::now() - start;
            timings.push_back(std::chrono::duration<double, std::milli>(elapsed).count() / iterations);
        }
        std::sort(timings.begin(), timings.end());
        std::printf("%-22s %8.3f ms/projection  %zu weight bytes/pass  checksum=%lld\n",
                    test.name, timings[2], test.data.size(), static_cast<long long>(checksum));
    }
}
