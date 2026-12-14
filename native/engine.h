#pragma once
#include "tokenizer.h"
#include "workers.h"
#include <cmath>
#include <memory>
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define PI_SDOT 1
#else
#define PI_SDOT 0
#endif

constexpr int dim = 640, width = 1792, layers = 20, kv = 128, head = 64;
struct Matrix {
    const int8_t* weights;
    const float* scales;
    Matrix(Reader& reader, int rows, int cols)
        : weights(reader.take<int8_t>(rows * cols)), scales(reader.take<float>(rows)) {}
};

struct Block {
    const float* attn_norm;
    Matrix qkv, proj;
    const float* ffn_norm;
    Matrix gate_up, down;
    explicit Block(Reader& r) : attn_norm(r.take<float>(dim)), qkv(r, dim + 2*kv, dim),
        proj(r, dim, dim), ffn_norm(r.take<float>(dim)), gate_up(r, 2*width, dim), down(r, dim, width) {}
};

struct Model {
    const float *embedding, *cosine, *sine;
    std::vector<Block> blocks;
    const float* norm;
    Matrix output;
    Tokenizer tokenizer;
    static const float* read_embedding(Reader& r) {
        if (std::memcmp(r.take<char>(64), "TINYPI01", 8)) throw std::runtime_error("Wrong model format");
        return r.take<float>(vocab * dim);
    }
    static std::vector<Block> read_blocks(Reader& r) {
        std::vector<Block> blocks;
        for (int i = 0; i < layers; ++i) blocks.emplace_back(r);
        return blocks;
    }
    explicit Model(Reader& r) : embedding(read_embedding(r)), cosine(r.take<float>(context * 32)),
        sine(r.take<float>(context * 32)), blocks(read_blocks(r)), norm(r.take<float>(dim)),
        output(r, vocab, dim), tokenizer(r) {
        if (r.offset != r.file.size) throw std::runtime_error("Unexpected export length");
    }
};

inline void normalize(const float* x, const float* weights, float* out) {
    float sum = 0;
#if PI_SDOT
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < dim; i += 4) {
        auto v = vld1q_f32(x+i);
        acc = vfmaq_f32(acc, v, v);
    }
    sum = vaddvq_f32(acc);
#else
    for (int i = 0; i < dim; ++i) sum += x[i]*x[i];
#endif
    float scale = 1.f / std::sqrt(sum / dim + 1e-5f);
    for (int i = 0; i < dim; ++i) out[i] = x[i] * scale * weights[i];
}

inline float quantize(const float* x, int8_t* q, int cols) {
    float peak = 0;
#if PI_SDOT
    auto maximum = vdupq_n_f32(0);
    for (int c = 0; c < cols; c += 4)
        maximum = vmaxq_f32(maximum, vabsq_f32(vld1q_f32(x+c)));
    peak = vmaxvq_f32(maximum);
#else
    for (int c = 0; c < cols; ++c) peak = std::max(peak, std::abs(x[c]));
#endif
    float scale = peak ? peak / 127.f : 1.f;
#if PI_SDOT
    auto divisor = vdupq_n_f32(scale);
    for (int i = 0; i < cols; i += 8) {
        auto a = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(x+i), divisor));
        auto b = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(x+i+4), divisor));
        vst1_s8(q+i, vqmovn_s16(vcombine_s16(vmovn_s32(a), vmovn_s32(b))));
    }
#else
    for (int i = 0; i < cols; ++i) q[i] = static_cast<int8_t>(std::nearbyint(x[i] / scale));
#endif
    return scale;
}

// Each cache line holds four rows of 16 weights. Load it once for all active tokens.
template<int N>
inline void dot_tile(const Matrix& m, int row, int cols, const int8_t (&q)[N][width],
                     const float (&scales)[N], float* out, int rows) {
    const int8_t* w = m.weights + row * cols;
#if PI_SDOT
    int32x4_t sums[N][4] = {};
    for (int c = 0; c < cols; c += 16, w += 64) {
        int8x16_t a[N];
        for (int n = 0; n < N; ++n) a[n] = vld1q_s8(q[n]+c);
        for (int j = 0; j < 4; ++j) {
            auto v = vld1q_s8(w + j*16);
            for (int n = 0; n < N; ++n) sums[n][j] = vdotq_s32(sums[n][j], v, a[n]);
        }
    }
    for (int n = 0; n < N; ++n) {
        auto lo = vpaddq_s32(sums[n][0], sums[n][1]);
        auto hi = vpaddq_s32(sums[n][2], sums[n][3]);
        auto dots = vcvtq_f32_s32(vpaddq_s32(lo, hi));
        vst1q_f32(out + n*rows + row, vmulq_f32(vmulq_n_f32(dots, scales[n]), vld1q_f32(m.scales+row)));
    }
#else
    int sums[N][4] = {};
    for (int c = 0; c < cols; c += 16, w += 64)
        for (int n = 0; n < N; ++n)
            for (int j = 0; j < 4; ++j)
                for (int k = 0; k < 16; ++k)
                    sums[n][j] += int(w[j*16+k]) * q[n][c+k];
    for (int n = 0; n < N; ++n)
        for (int j = 0; j < 4; ++j)
            out[n*rows+row+j] = (sums[n][j] * scales[n]) * m.scales[row+j];
#endif
}

template<int N>
void project(const Matrix& m, int rows, int cols, const float* input, float* output, Workers& team) {
    alignas(64) int8_t q[N][width];
    float scales[N];
    for (int n = 0; n < N; ++n) scales[n] = quantize(input+n*cols, q[n], cols);
    team.run(rows / 4, [&](int begin, int end) {
        for (int tile = begin; tile < end; ++tile)
            dot_tile<N>(m, tile*4, cols, q, scales, output, rows);
    });
}

inline void rotate(float* x, int size, const float* cosine, const float* sine) {
    for (int base = 0; base < size; base += head) {
        float* p = x+base;
#if PI_SDOT
        for (int i = 0; i < 32; i += 4) {
            auto a = vld1q_f32(p+i), b = vld1q_f32(p+i+32);
            auto cs = vld1q_f32(cosine+i), sn = vld1q_f32(sine+i);
            vst1q_f32(p+i, vsubq_f32(vmulq_f32(a,cs), vmulq_f32(b,sn)));
            vst1q_f32(p+i+32, vaddq_f32(vmulq_f32(b,cs), vmulq_f32(a,sn)));
        }
#else
        for (int i = 0; i < 32; ++i) {
            float a = p[i], b = p[i+32];
            p[i] = a*cosine[i] - b*sine[i];
            p[i+32] = b*cosine[i] + a*sine[i];
        }
#endif
    }
}

struct Entry { float key[kv], value[kv]; };
struct Session {
    std::unique_ptr<Entry[]> cache{new Entry[layers * context]};
    int length = 0;
};

inline void attention(float* qkv, Entry* history, int pos, float* out, const Model& model) {
    const auto* cs = model.cosine + pos*32;
    const auto* sn = model.sine + pos*32;
    rotate(qkv, dim, cs, sn);
    rotate(qkv + dim, kv, cs, sn);
    std::copy_n(qkv + dim, kv, history[pos].key);
    std::copy_n(qkv + dim + kv, kv, history[pos].value);
    float scores[context];
    for (int h = 0; h < 10; ++h) {
        const float* q = qkv + h*head;
        const int group = (h/5) * head;
        float peak = -INFINITY;
        for (int t = 0; t <= pos; ++t) {
            const float* k = history[t].key + group;
            float sum = 0;
#if PI_SDOT
            auto acc = vdupq_n_f32(0);
            for (int j = 0; j < head; j += 4)
                acc = vfmaq_f32(acc, vld1q_f32(k+j), vld1q_f32(q+j));
            sum = vaddvq_f32(acc);
#else
            for (int j = 0; j < head; ++j) sum += q[j]*k[j];
#endif
            scores[t] = sum * 0.125f;
            peak = std::max(peak, scores[t]);
        }
        float total = 0;
        for (int t = 0; t <= pos; ++t) {
            scores[t] = std::exp(scores[t] - peak);
            total += scores[t];
        }
        float* dst = out + h*head;
        std::fill_n(dst, head, 0.f);
        for (int t = 0; t <= pos; ++t) {
            const float* v = history[t].value + group;
            float a = scores[t] / total;
            for (int j = 0; j < head; ++j) dst[j] += a * v[j];
        }
    }
}

// A batch can represent independent sessions or successive prompt positions.
// Attention visits the latter in causal order before advancing the next layer.
struct Engine {
    const Model& model;
    Workers team;
    Engine(const Model& m, int threads) : model(m), team(threads) {}
    alignas(64) float x[4*dim], temp[4*dim], y[4*dim], qkv[4*(dim+2*kv)];
    alignas(64) float gates[4*2*width], hidden[4*width], logits[4*vocab];

    template<int N>
    void step(Session** sessions, const int* ids, bool need_logits) {
        int positions[N];
        for (int n = 0; n < N; ++n) {
            if (sessions[n]->length >= context || ids[n] < 0 || ids[n] >= vocab)
                throw std::runtime_error("Invalid token or context overflow");
            positions[n] = sessions[n]->length++;
            std::copy_n(model.embedding + ids[n]*dim, dim, x+n*dim);
        }
        for (int l = 0; l < layers; ++l) {
            const auto& b = model.blocks[l];
            for (int i = 0; i < N*dim; i += dim) normalize(x+i, b.attn_norm, temp+i);
            project<N>(b.qkv, dim+2*kv, dim, temp, qkv, team);
            for (int n = 0; n < N; ++n)
                attention(qkv+n*(dim+2*kv), sessions[n]->cache.get()+l*context, positions[n], temp+n*dim, model);
            project<N>(b.proj, dim, dim, temp, y, team);
            for (int i = 0; i < N*dim; ++i) x[i] += y[i];
            for (int i = 0; i < N*dim; i += dim) normalize(x+i, b.ffn_norm, temp+i);
            project<N>(b.gate_up, 2*width, dim, temp, gates, team);
            for (int n = 0; n < N; ++n) {
                const float* gate = gates + n*2*width;
                for (int j = 0; j < width; ++j)
                    hidden[n*width+j] = gate[j] / (1.f + std::exp(-gate[j])) * gate[j+width];
            }
            project<N>(b.down, dim, width, hidden, y, team);
            for (int i = 0; i < N*dim; ++i) x[i] += y[i];
        }
        if (need_logits) {
            for (int i = 0; i < N*dim; i += dim) normalize(x+i, model.norm, temp+i);
            project<N>(model.output, vocab, dim, temp, logits, team);
        }
    }

    void prefill(Session& session, const Tokens& prompt, size_t begin = 0) {
        Session* repeat[4] = {&session, &session, &session, &session};
        while (begin + 4 < prompt.size()) {
            step<4>(repeat, prompt.data()+begin, false);
            begin += 4;
        }
        if (begin + 2 < prompt.size()) {
            step<2>(repeat, prompt.data()+begin, false);
            begin += 2;
        }
        while (begin + 1 < prompt.size()) {
            step<1>(repeat, prompt.data()+begin, false);
            ++begin;
        }
    }
};
