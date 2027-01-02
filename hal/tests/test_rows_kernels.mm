// Kernels of qwen4_rows.metal against double precision sums, with random weights in every stored format. No model needed.
//
//   make -C hal test-rows
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "qwen4_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using Bytes = std::vector<uint8_t>;
std::mt19937 rng(20270101u);
int failures = 0;
id<MTLDevice> dev;
id<MTLCommandQueue> queue;
id<MTLLibrary> lib;

constexpr int8_t kIq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

void check(const std::string &name, double err, double tol) {
    const bool ok = err <= tol;
    if (!ok) ++failures;
    printf("%s %-58s largest error %.3g (at most %.3g)\n", ok ? "ok  " : "FAIL", name.c_str(), err, tol);
}

uint16_t half_bits(float x) { __fp16 h = __fp16(x); uint16_t u; std::memcpy(&u, &h, 2); return u; }
float half_value(float x) { return float(__fp16(x)); }
double silu(double x) { return x / (1.0 + std::exp(-x)); }
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

enum class Format { Q5, Q6, Q4, Iq4, Q8, F16, F32 };
const char *name_of(Format f) {
    switch (f) {
        case Format::Q5: return "q5_soa32";
        case Format::Q6: return "q6_soa32";
        case Format::Q4: return "q4_soa32";
        case Format::Iq4: return "iq4_soa32";
        case Format::Q8: return "q8_0";
        case Format::F32: return "f32";
        default: return "f16";
    }
}

struct Weights {
    Bytes p0, p1, p2;
    std::vector<float> value; // [n, k]
};

Weights make_weights(Format f, size_t n, size_t k) {
    Weights w;
    const size_t blocks = n * k / 32;
    w.value.resize(n * k);
    std::uniform_real_distribution<float> scale(0.002f, 0.01f);
    const auto code = [&](int most) { return int(rng() % uint32_t(most + 1)); };
    w.p0.assign(blocks * (f == Format::Q8 ? 34 : f == Format::F16 ? 64 : f == Format::F32 ? 128 : 16), 0);
    w.p1.assign(blocks * 8, 0);
    w.p2.assign(blocks * 4, 0);
    for (size_t b = 0; b < blocks; ++b) {
        float *v = &w.value[b * 32];
        const float s = half_value(scale(rng)), s2 = half_value(scale(rng)), m = half_value(-16.0f * scale(rng));
        if (f == Format::F32) {
            for (int i = 0; i < 32; ++i) v[i] = (code(200000) - 100000) * 1e-6f;
            std::memcpy(&w.p0[b * 128], v, 128);
            continue;
        }
        if (f == Format::F16) {
            for (int i = 0; i < 32; ++i) {
                v[i] = half_value((code(2000) - 1000) * 1e-4f);
                const uint16_t h = half_bits(v[i]);
                std::memcpy(&w.p0[b * 64 + i * 2], &h, 2);
            }
            continue;
        }
        if (f == Format::Q8) {
            const uint16_t h = half_bits(s * 0.1f);
            std::memcpy(&w.p0[b * 34], &h, 2);
            for (int i = 0; i < 32; ++i) {
                const int8_t q = int8_t(code(254) - 127);
                w.p0[b * 34 + 2 + i] = uint8_t(q);
                v[i] = float(q) * half_value(s * 0.1f);
            }
            continue;
        }
        uint32_t high = 0, pairs[2] = {0, 0};
        for (int i = 0; i < 32; ++i) {
            const int q = code(f == Format::Q5 ? 31 : f == Format::Q6 ? 63 : 15);
            w.p0[b * 16 + i % 16] |= uint8_t((q & 15) << (i < 16 ? 0 : 4));
            if (f == Format::Q5) high |= uint32_t(q >> 4) << i;
            if (f == Format::Q6) pairs[i / 16] |= uint32_t(q >> 4) << (2 * (i % 16));
            switch (f) {
                case Format::Q5: case Format::Q4: v[i] = float(q) * s + m; break;
                case Format::Q6: v[i] = float(q - 32) * (i < 16 ? s : s2); break;
                default: v[i] = float(kIq4[q]) * s * 0.1f; break;
            }
        }
        const uint16_t hs = half_bits(s), hs2 = half_bits(s2), hm = half_bits(m), hq = half_bits(s * 0.1f);
        if (f == Format::Q5) {
            std::memcpy(&w.p1[b * 8], &high, 4);
            std::memcpy(&w.p1[b * 8 + 4], &hs, 2);
            std::memcpy(&w.p1[b * 8 + 6], &hm, 2);
        } else if (f == Format::Q6) {
            std::memcpy(&w.p1[b * 8], pairs, 8);
            std::memcpy(&w.p2[b * 4], &hs, 2);
            std::memcpy(&w.p2[b * 4 + 2], &hs2, 2);
        } else if (f == Format::Q4) {
            std::memcpy(&w.p1[b * 4], &hs, 2);
            std::memcpy(&w.p1[b * 4 + 2], &hm, 2);
        } else {
            std::memcpy(&w.p1[b * 2], &hq, 2);
            for (int i = 0; i < 32; ++i) v[i] = v[i] / (s * 0.1f) * half_value(s * 0.1f);
        }
    }
    return w;
}

std::vector<float> make_rows(size_t n, float most) {
    std::vector<float> v(n);
    std::uniform_real_distribution<float> d(-most, most);
    for (float &x : v) x = d(rng);
    return v;
}

id<MTLBuffer> buffer(const void *data, size_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    if (data) std::memcpy(b.contents, data, bytes);
    else std::memset(b.contents, 0, bytes);
    return b;
}
template <class T> id<MTLBuffer> buffer(const std::vector<T> &v) { return buffer(v.data(), v.size() * sizeof(T)); }

id<MTLComputePipelineState> pipeline(const std::string &name) {
    NSError *e = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@(name.c_str())];
    id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
    if (!p) { printf("FAIL no pipeline %s: %s\n", name.c_str(), e.localizedDescription.UTF8String); exit(1); }
    return p;
}

struct Arg { id<MTLBuffer> buf; const void *bytes; size_t size; };
Arg b(id<MTLBuffer> buf) { return {buf, nullptr, 0}; }
template <class T> Arg c(const T &v) { return {nil, &v, sizeof(T)}; }

void run(const std::string &kernel, const std::vector<Arg> &args, MTLSize grid, uint32_t threads, uint32_t shared_bytes = 0) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipeline(kernel)];
        for (size_t i = 0; i < args.size(); ++i) {
            if (args[i].buf) [enc setBuffer:args[i].buf offset:0 atIndex:i];
            else [enc setBytes:args[i].bytes length:args[i].size atIndex:i];
        }
        if (shared_bytes) [enc setThreadgroupMemoryLength:(shared_bytes + 15) / 16 * 16 atIndex:0];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            printf("FAIL %s: %s\n", kernel.c_str(), cb.error.localizedDescription.UTF8String);
            exit(1);
        }
    }
}

const float *floats(id<MTLBuffer> b) { return static_cast<const float *>(b.contents); }

double product(const float *w, const float *x, size_t k) {
    double s = 0.0;
    for (size_t i = 0; i < k; ++i) s += double(w[i]) * x[i];
    return s;
}

std::string kernel(const char *op, uint32_t m) {
    if (m > 32) return "rows_prompt_" + std::string(op);
    return m <= 2 ? "rows_dot_" + std::string(op) + (m == 1 ? "_r1" : "_r2")
                  : "rows_tile_" + std::string(op) + (m <= 8 ? "_t1" : m <= 16 ? "_t2" : "_t4");
}

// share: the weight rows of a threadgroup (1 and 2 rows), or the simdgroups with the same weight rows.
void linear(Format f, uint32_t m, uint32_t n, uint32_t k, uint32_t share, bool hc) {
    const Weights w = make_weights(f, n, k);
    const std::vector<float> x = make_rows(size_t(m) * k, 1.0f);
    const uint32_t stride = hc ? n : n + 64, offset = hc ? 0 : 32;
    id<MTLBuffer> y = buffer(nullptr, size_t(m) * stride * 4), side = buffer(nullptr, size_t(m) * 16);
    const Q4MatmulParams p{m, n, k, stride, offset, k, 0, 0};
    const std::vector<Arg> args = {b(buffer(w.p0)), b(buffer(w.p1)), b(buffer(w.p2)), b(buffer(x)), b(y), b(side), c(p), c(share)};
    const std::string name = kernel(((hc ? "hc_down_" : "linear_") + std::string(name_of(f))).c_str(), m);
    if (m > 32) {
        run(name, args, MTLSizeMake((n + 63) / 64, (m + 31) / 32, 1), 128);
    } else if (m <= 2) {
        const uint32_t sgs = m == 1 ? k / 1024 : k / 512;
        run(name, args, MTLSizeMake((n + share - 1) / share, 1, 1), 32 * sgs, sgs * share * m * 4);
    } else {
        const uint32_t rows = f == Format::Q5 && m <= 8 ? 16 : 8, sgs = std::max(share, 4u), grid = (n + rows - 1) / rows;
        run(name, args, MTLSizeMake((grid * share + sgs - 1) / sgs, 1, 1), 32 * sgs,
            sgs * rows / 8 * (m <= 8 ? 1 : m <= 16 ? 2 : 4) * 256);
    }
    double err = 0.0;
    for (uint32_t r = 0; r < m; ++r)
        for (uint32_t i = 0; i < n; i += (n > 1024 ? 7 : 1)) {
            const double v = product(&w.value[size_t(i) * k], &x[size_t(r) * k], k);
            double want = v, got = floats(y)[size_t(r) * stride + offset + i];
            if (hc && i < 256) want = silu(v / 4);
            if (hc && i >= 256) want = 2 * sigmoid(v / 4), got = floats(side)[r * 4 + i - 256];
            err = std::max(err, std::fabs(got - want));
        }
    char what[96];
    snprintf(what, sizeof what, "%s %s, %u rows, %u x %u by %u", hc ? "stream gate down" : "projection", name_of(f), m, n, k, share);
    check(what, err, 1e-4);
}

void stream_gates(Format f, uint32_t m) {
    const uint32_t d = 2048, streams = 4, rank = 256, stride = 260;
    const Weights w = make_weights(f, size_t(d) * streams, rank);
    const std::vector<float> low = make_rows(size_t(m) * stride, 1.0f), norm = make_rows(size_t(m) * d * streams, 2.0f);
    id<MTLBuffer> out = buffer(nullptr, size_t(m) * d * 4);
    Q4HcParams p{};
    p.M = m; p.hidden = d; p.streams = streams; p.rank = rank; p.inject = 1;
    run(kernel(("hc_up_mix_" + std::string(name_of(f))).c_str(), m),
        {b(buffer(w.p0)), b(buffer(w.p1)), b(buffer(w.p2)), b(buffer(low)), b(buffer(norm)), b(out), c(p)}, MTLSizeMake(d / (m <= 2 ? 16 : 32), m > 32 ? (m + 31) / 32 : 1, 1), 128);
    double err = 0.0;
    for (uint32_t r = 0; r < m; ++r)
        for (uint32_t i = 0; i < d; i += (m > 8 ? 5 : 1)) {
            double want = 0.0;
            for (uint32_t s = 0; s < streams; ++s)
                want += norm[(size_t(r) * streams + s) * d + i] *
                        sigmoid(product(&w.value[(size_t(s) * d + i) * rank], &low[size_t(r) * stride], rank));
            err = std::max(err, std::fabs(floats(out)[size_t(r) * d + i] - want / 4));
        }
    check("stream gates " + std::string(name_of(f)) + ", " + std::to_string(m) + " rows", err, 1e-4);
}

// Attention of the last rows of a history of len tokens, over all of it or over some selected blocks, in splits parts.
void attention(uint32_t len, uint32_t m, uint32_t blocks, uint32_t splits) {
    const uint32_t layer = 2, pages = (len + 31) / 32;
    static const float code_value[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
    std::vector<uint8_t> pool(size_t(pages) * Q4_KV_PAGE_BYTES);
    for (uint8_t &v : pool) v = uint8_t(rng());
    std::vector<uint32_t> table(pages);
    for (uint32_t i = 0; i < pages; ++i) table[i] = i;
    std::shuffle(table.begin(), table.end(), rng);
    const auto vec = [&](uint32_t t, uint32_t head, uint32_t v) {
        return &pool[size_t(table[t / 32]) * Q4_KV_PAGE_BYTES + (size_t(layer) * 32 + t % 32) * Q4_KV_TOK_LAYER_BYTES + (head * 2 + v) * Q4_NVFP4_VEC_BYTES];
    };
    for (uint32_t t = 0; t < len; ++t)
        for (uint32_t h = 0; h < 2; ++h)
            for (uint32_t v = 0; v < 2; ++v)
                for (uint32_t i = 0; i < 16; ++i) vec(t, h, v)[128 + i] = uint8_t(0x28 + rng() % 12);
    const auto element = [&](const uint8_t *p, uint32_t d) {
        const uint16_t bits = uint16_t((p[128 + d / 16] & 0x7F) << 7);
        __fp16 scale;
        std::memcpy(&scale, &bits, 2);
        return double(code_value[(p[d / 2] >> (d % 2 * 4)) & 15]) * scale * 256.0;
    };
    const std::vector<float> q = make_rows(size_t(m) * 4096, 1.0f), gate = make_rows(size_t(m) * 8192, 2.0f);
    std::vector<Q4LaneDesc> desc(8);
    desc[0] = Q4LaneDesc{0, 0, m, len - m, pages, 0, m, 0};
    std::vector<uint32_t> selected(size_t(m) * 512), counts(m);
    for (uint32_t r = 0; r < m; ++r) { // ascending blocks out of the complete ones
        const uint32_t complete = (len - m + r) / 4;
        counts[r] = std::min(blocks, complete);
        std::vector<uint32_t> all(complete);
        for (uint32_t i = 0; i < complete; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        std::sort(all.begin(), all.begin() + counts[r]);
        std::copy(all.begin(), all.begin() + counts[r], &selected[size_t(r) * 512]);
    }
    Q4QsaParams p{};
    p.n_lanes = 1; p.qsa_layer_idx = layer; p.total_rows = m; p.use_sparse = blocks > 0; p.top_blocks = 512; p.attn_scale = 0.0625f;
    id<MTLBuffer> out = buffer(nullptr, size_t(m) * 4096 * 4), part = buffer(nullptr, size_t(m) * splits * 4096 * 4), ml = buffer(nullptr, size_t(m) * splits * 16 * 8),
                  gates = buffer(gate);
    run("qsa_attention_tiles", {b(buffer(q)), b(buffer(pool)), b(buffer(table)), b(buffer(desc)), b(buffer(selected)), b(buffer(counts)), b(part), b(ml), c(p),
        c(splits), b(gates), b(out)}, MTLSizeMake(2, splits, m), 128);
    if (splits > 1) run("qsa_decode_split_reduce", {b(part), b(ml), b(gates), b(out), c(p), c(splits)}, MTLSizeMake(16, m, 1), 256);
    double err = 0.0;
    for (uint32_t r = 0; r < m; r += (m > 9 ? 7 : 1)) {
        const uint32_t pos = len - m + r;
        std::vector<uint32_t> tokens;
        if (!blocks || !counts[r]) for (uint32_t t = 0; t <= pos; ++t) tokens.push_back(t);
        else {
            for (uint32_t i = 0; i < counts[r] * 4; ++i) tokens.push_back(selected[size_t(r) * 512 + i / 4] * 4 + i % 4);
            for (uint32_t t = pos / 4 * 4; t <= pos; ++t) tokens.push_back(t);
        }
        for (uint32_t h = r % 3; h < 16; h += 5) {
            std::vector<double> score(tokens.size());
            double most = -1e300, sum = 0;
            for (size_t i = 0; i < tokens.size(); ++i) {
                for (uint32_t d = 0; d < 256; ++d) score[i] += q[(size_t(r) * 16 + h) * 256 + d] * element(vec(tokens[i], h / 8, 0), d);
                score[i] *= 0.0625;
                most = std::max(most, score[i]);
            }
            for (double &v : score) sum += v = std::exp(v - most);
            for (uint32_t d = 0; d < 256; d += 3) {
                double want = 0;
                for (size_t i = 0; i < tokens.size(); ++i) want += score[i] / sum * element(vec(tokens[i], h / 8, 1), d);
                want *= sigmoid(gate[(size_t(r) * 16 + h) * 512 + 256 + d]);
                err = std::max(err, std::fabs(floats(out)[(size_t(r) * 16 + h) * 256 + d] - want));
            }
        }
    }
    check("attention, " + std::to_string(m) + " rows at " + std::to_string(len) + (blocks ? ", " + std::to_string(blocks) + " blocks" : "") + ", " +
          std::to_string(splits) + " splits", err, 2e-5);
}

void shared_expert(uint32_t m, bool routed = false) {
    const uint32_t d = 2048, ffn = 512;
    const Weights g = make_weights(Format::Q8, ffn, d), u = make_weights(Format::Q8, ffn, d), w = make_weights(Format::Q8, d, ffn);
    const std::vector<float> x = make_rows(size_t(m) * d, 1.0f), gate = make_rows(m, 1.0f), before = make_rows(size_t(m) * d, 1.0f),
                             routes = make_rows(routed ? size_t(m) * 8 * d : 4, 1.0f);
    id<MTLBuffer> inter = buffer(nullptr, size_t(m) * ffn * 4), branch = buffer(before);
    Q4MoeParams p{};
    p.M = m; p.hidden = d; p.ffn_dim = ffn; p.num_experts = 256; p.top_k = 8; p.pad0 = routed;
    run(kernel("shared_gate_up", m), {b(buffer(g.p0)), b(buffer(u.p0)), b(buffer(x)), b(inter), c(p)}, MTLSizeMake(ffn / (m > 32 ? 32 : m <= 2 ? 4 : 8), (m + 31) / 32, 1), 128);
    run(kernel("shared_down_add", m), {b(buffer(w.p0)), b(inter), b(buffer(gate)), b(branch), c(p), b(buffer(routes))}, MTLSizeMake(d / (m > 32 ? 64 : m <= 2 ? 16 : 32), (m + 31) / 32, 1), 128);
    double err = 0.0;
    for (uint32_t r = 0; r < m; ++r) {
        std::vector<float> mid(ffn);
        for (uint32_t i = 0; i < ffn; ++i)
            mid[i] = float(silu(product(&g.value[size_t(i) * d], &x[size_t(r) * d], d)) * product(&u.value[size_t(i) * d], &x[size_t(r) * d], d));
        for (uint32_t i = 0; i < d; i += 9) {
            double base = routed ? 0.0 : before[size_t(r) * d + i];
            for (uint32_t k = 0; routed && k < 8; ++k) base += routes[(size_t(r) * 8 + k) * d + i];
            const double want = base + gate[r] * product(&w.value[size_t(i) * ffn], mid.data(), ffn);
            err = std::max(err, std::fabs(floats(branch)[size_t(r) * d + i] - want));
        }
    }
    check("shared expert, " + std::to_string(m) + " rows" + (routed ? " with routes" : ""), err, 1e-4);
}

// Routes of m rows over a few experts, so that some serve one row and some more than a tile holds.
void experts(Format down_format, uint32_t m, uint32_t distinct) {
    const uint32_t d = 2048, ffn = 512, k = 8, n_experts = distinct;
    const Weights g = make_weights(Format::Iq4, size_t(n_experts) * ffn, d), u = make_weights(Format::Iq4, size_t(n_experts) * ffn, d),
                  w = make_weights(down_format, size_t(n_experts) * d, ffn);
    const std::vector<float> x = make_rows(size_t(m) * d, 1.0f);
    std::vector<uint32_t> ids(m * k);
    std::vector<float> weight(m * k);
    for (uint32_t r = 0; r < m; ++r) {
        std::vector<uint32_t> all(n_experts);
        for (uint32_t i = 0; i < n_experts; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        for (uint32_t i = 0; i < k; ++i) ids[r * k + i] = all[i], weight[r * k + i] = float(rng() % 1000) / 1000.0f;
    }
    Q4MoeParams p{};
    p.M = m; p.hidden = d; p.ffn_dim = ffn; p.num_experts = 256; p.top_k = k;
    p.pad0 = m > 32 ? ffn / 32 : ffn / 16; p.pad1 = d / 64; p.pad2 = m > 32 ? 32 : 4;
    id<MTLBuffer> offsets = buffer(nullptr, 257 * 4), sorted = buffer(nullptr, m * k * 12), tile = buffer(nullptr, 512 * 12),
                  args = buffer(nullptr, 32), inter = buffer(nullptr, size_t(m) * k * ffn * 4), out = buffer(nullptr, size_t(m) * k * d * 4);
    run("moe_bucket_sort_tiles", {b(buffer(ids)), b(buffer(weight)), b(offsets), b(sorted), b(tile), b(args), c(p)}, MTLSizeMake(1, 1, 1), 256);
    const uint32_t *a = static_cast<const uint32_t *>(args.contents);
    uint32_t want_tiles = 0;
    for (uint32_t e = 0; e < n_experts; ++e) want_tiles += uint32_t((std::count(ids.begin(), ids.end(), e) + p.pad2 - 1) / p.pad2);
    check("expert tiles, " + std::to_string(m) + " rows", std::fabs(double(a[1]) - want_tiles), 0);
    const std::string family = m > 32 ? "rows_prompt_expert_" : "rows_expert_";
    run(family + "gate_up", {b(buffer(g.p0)), b(buffer(g.p1)), b(buffer(u.p0)), b(buffer(u.p1)), b(buffer(x)), b(sorted), b(tile), b(inter), c(p)},
        MTLSizeMake(a[0], a[1], 1), 128);
    run(family + "down_" + name_of(down_format), {b(buffer(w.p0)), b(buffer(w.p1)), b(inter), b(sorted), b(tile), b(out), c(p)},
        MTLSizeMake(a[4], a[5], 1), 128);
    double err = 0.0;
    for (uint32_t r = 0; r < m * k; r += (m > 32 ? 31 : m > 4 ? 3 : 1)) {
        const uint32_t e = ids[r];
        const float *xr = &x[size_t(r / k) * d];
        std::vector<float> mid(ffn);
        for (uint32_t i = 0; i < ffn; ++i) {
            const size_t at = (size_t(e) * ffn + i) * d;
            mid[i] = float(silu(product(&g.value[at], xr, d)) * product(&u.value[at], xr, d));
        }
        for (uint32_t i = 0; i < d; i += 11)
            err = std::max(err, std::fabs(floats(out)[size_t(r) * d + i] - weight[r] * product(&w.value[(size_t(e) * d + i) * ffn], mid.data(), ffn)));
    }
    check(std::string("experts, down ") + name_of(down_format) + ", " + std::to_string(m) + " rows, " + std::to_string(distinct) + " experts", err, 2e-4);
}

// The routes of one row, with rows beside it that share none, some or all of its experts: the same to the bit.
void experts_beside_others(Format down_format) {
    const uint32_t d = 2048, ffn = 512, k = 8, n_experts = 16;
    const Weights g = make_weights(Format::Iq4, size_t(n_experts) * ffn, d), u = make_weights(Format::Iq4, size_t(n_experts) * ffn, d),
                  w = make_weights(down_format, size_t(n_experts) * d, ffn);
    const std::vector<float> first = make_rows(d, 1.0f);
    std::vector<float> alone;
    uint32_t differ = 0;
    for (uint32_t m : {1u, 2u, 3u, 4u, 5u, 8u, 16u, 32u}) {
        for (uint32_t shared : {0u, 3u, 8u}) {
            std::vector<float> x = make_rows(size_t(m) * d, 1.0f);
            std::copy(first.begin(), first.end(), x.begin());
            std::vector<uint32_t> ids(m * k);
            std::vector<float> weight(m * k);
            for (uint32_t i = 0; i < m * k; ++i) {
                ids[i] = i % k + (i >= k && i % k >= shared ? k : 0u);
                weight[i] = 0.1f + 0.1f * float(i % k);
            }
            Q4MoeParams p{};
            p.M = m; p.hidden = d; p.ffn_dim = ffn; p.num_experts = 256; p.top_k = k; p.pad0 = ffn / 16; p.pad1 = d / 64; p.pad2 = 4;
            id<MTLBuffer> offsets = buffer(nullptr, 257 * 4), sorted = buffer(nullptr, m * k * 12), tile = buffer(nullptr, 512 * 12),
                          args = buffer(nullptr, 32), inter = buffer(nullptr, size_t(m) * k * ffn * 4), out = buffer(nullptr, size_t(m) * k * d * 4);
            run("moe_bucket_sort_tiles", {b(buffer(ids)), b(buffer(weight)), b(offsets), b(sorted), b(tile), b(args), c(p)}, MTLSizeMake(1, 1, 1), 256);
            const uint32_t *a = static_cast<const uint32_t *>(args.contents);
            run("rows_expert_gate_up", {b(buffer(g.p0)), b(buffer(g.p1)), b(buffer(u.p0)), b(buffer(u.p1)), b(buffer(x)), b(sorted), b(tile), b(inter), c(p)},
                MTLSizeMake(a[0], a[1], 1), 128);
            run(std::string("rows_expert_down_") + name_of(down_format), {b(buffer(w.p0)), b(buffer(w.p1)), b(inter), b(sorted), b(tile), b(out), c(p)},
                MTLSizeMake(a[4], a[5], 1), 128);
            if (alone.empty()) alone.assign(floats(out), floats(out) + size_t(k) * d);
            differ += std::memcmp(alone.data(), floats(out), alone.size() * sizeof(float)) != 0;
        }
    }
    check(std::string("experts of a row beside others, down ") + name_of(down_format), differ, 0);
}

void single_row_experts(Format down_format) {
    const uint32_t d = 2048, ffn = 512, k = 8, n_experts = 11;
    const Weights g = make_weights(Format::Iq4, size_t(n_experts) * ffn, d), u = make_weights(Format::Iq4, size_t(n_experts) * ffn, d),
                  w = make_weights(down_format, size_t(n_experts) * d, ffn);
    const std::vector<float> x = make_rows(d, 1.0f);
    const std::vector<uint32_t> ids = {3, 10, 0, 7, 1, 9, 4, 6};
    const std::vector<float> weight = {0.3f, 0.2f, 0.1f, 0.1f, 0.1f, 0.08f, 0.07f, 0.05f};
    Q4MoeParams p{};
    p.M = 1; p.hidden = d; p.ffn_dim = ffn; p.num_experts = 256; p.top_k = k;
    id<MTLBuffer> inter = buffer(nullptr, k * ffn * 4), out = buffer(nullptr, d * 4);
    run("rows_single_gate_up", {b(buffer(g.p0)), b(buffer(g.p1)), b(buffer(u.p0)), b(buffer(u.p1)), b(buffer(x)), b(buffer(ids)), b(inter), c(p)},
        MTLSizeMake(ffn / 8, k, 1), 128);
    run(std::string("rows_single_down_") + name_of(down_format), {b(buffer(w.p0)), b(buffer(w.p1)), b(inter), b(buffer(ids)), b(buffer(weight)), b(out), c(p)},
        MTLSizeMake(d / 16, 1, 1), 256);
    std::vector<double> want(d, 0.0);
    for (uint32_t r = 0; r < k; ++r) {
        std::vector<float> mid(ffn);
        for (uint32_t i = 0; i < ffn; ++i) {
            const size_t at = (size_t(ids[r]) * ffn + i) * d;
            mid[i] = float(silu(product(&g.value[at], x.data(), d)) * product(&u.value[at], x.data(), d));
        }
        for (uint32_t i = 0; i < d; ++i) want[i] += weight[r] * product(&w.value[(size_t(ids[r]) * d + i) * ffn], mid.data(), ffn);
    }
    double err = 0.0;
    for (uint32_t i = 0; i < d; ++i) err = std::max(err, std::fabs(floats(out)[i] - want[i]));
    check(std::string("experts of one row, down ") + name_of(down_format), err, 1e-4);
}

void head(Format f, uint32_t m) {
    const uint32_t vocab = 1000, d = 2048, groups = (vocab + 63) / 64;
    const Weights w = make_weights(f, vocab, d);
    const std::vector<float> x = make_rows(size_t(m) * d, 1.0f);
    const Q4MatmulParams p{m, vocab, d, vocab, 0, d, 0, 1};
    id<MTLBuffer> logits = buffer(nullptr, size_t(m) * vocab * 4), best = buffer(nullptr, size_t(m) * groups * 8);
    run(std::string("rows_head_") + name_of(f), {b(buffer(w.p0)), b(buffer(w.p1)), b(buffer(w.p2)), b(buffer(x)), b(logits), b(best), c(p)},
        MTLSizeMake(groups, 1, 1), 128);
    double err = 0.0;
    uint32_t wrong = 0;
    for (uint32_t r = 0; r < m; ++r)
        for (uint32_t t = 0; t < groups; ++t) {
            uint32_t top = t * 64;
            for (uint32_t i = t * 64; i < std::min(vocab, t * 64 + 64); ++i) {
                const float got = floats(logits)[size_t(r) * vocab + i];
                err = std::max(err, std::fabs(got - product(&w.value[size_t(i) * d], &x[size_t(r) * d], d)));
                if (got > floats(logits)[size_t(r) * vocab + top]) top = i;
            }
            const auto *pair = static_cast<const Q4ArgmaxPair *>(best.contents) + r * groups + t;
            wrong += pair->idx != top || pair->val != floats(logits)[size_t(r) * vocab + top];
        }
    check(std::string("head ") + name_of(f) + ", " + std::to_string(m) + " rows", err, 1e-4);
    check(std::string("head ") + name_of(f) + ", " + std::to_string(m) + " rows, wrong winners", wrong, 0);
}

float bf16_value(uint16_t u) { const uint32_t v = uint32_t(u) << 16; float f; std::memcpy(&f, &v, 4); return f; }
uint16_t bf16_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }

// The GDN scan in blocks against the recurrence in double precision, for lanes of counts[l] tokens. Without direct, the state
// after accepted[l] tokens comes from the tape; the tape keeps what the other tokens left on it, which must not matter.
void scan(const std::vector<uint32_t> &counts, const std::vector<uint32_t> &accepted, bool direct, uint32_t checkpoint) {
    constexpr uint32_t kHeads = 32, kDim = 128, kSlots = 4, kLayer = 1, kRecord = 258;
    const uint32_t n_lanes = uint32_t(counts.size());
    uint32_t rows = 0, most = 0;
    std::vector<Q4LaneDesc> desc(8);
    for (uint32_t l = 0; l < n_lanes; ++l) {
        desc[l] = Q4LaneDesc{};
        desc[l].slot_id = l + 1;
        desc[l].row_offset = rows;
        desc[l].n_tokens = counts[l];
        desc[l].accepted = accepted[l];
        rows += counts[l];
        most = std::max(most, counts[l]);
    }
    const std::vector<float> conv = make_rows(size_t(rows) * 8192, 1.5f), gate = make_rows(size_t(rows) * 12288, 2.0f),
                             ba = make_rows(size_t(rows) * 64, 3.0f), bias = make_rows(32, 1.0f), norm = make_rows(128, 1.0f);
    std::vector<float> a(32);
    for (float &v : a) v = -0.01f - float(rng() % 1000) * 2e-4f;
    const size_t layer = size_t(kHeads) * kDim * kDim;
    std::vector<uint16_t> state(kSlots * 30 * layer);
    const std::vector<float> first = make_rows(state.size() / 30, 0.3f);
    for (uint32_t s = 0; s < kSlots; ++s)
        for (size_t i = 0; i < layer; ++i) state[(size_t(s) * 30 + kLayer) * layer + i] = bf16_bits(first[s * layer + i]);
    Q4GdnParams p{};
    p.n_lanes = n_lanes; p.layer_gdn_idx = kLayer; p.commit_direct = direct; p.total_rows = rows; p.max_spec_rows = most; p.rms_eps = 1e-6f;
    p.cp_slot_id = 0; p.cp_offset = checkpoint;
    id<MTLBuffer> st = buffer(state), out = buffer(nullptr, size_t(rows) * 4096 * 4), lanes_buf = buffer(desc),
                  tape = buffer(nullptr, size_t(n_lanes) * kHeads * most * kRecord * 4), zs = buffer(gate);
    const uint32_t sgs = direct ? 4 : 16;
    run("gdn_scan_blocks", {b(buffer(conv)), b(zs), b(buffer(ba)), b(buffer(a)), b(buffer(bias)), b(buffer(norm)), b(st), b(out), b(tape), b(lanes_buf), c(p)},
        MTLSizeMake(kHeads, 16 / sgs, n_lanes), 32 * sgs, sgs * 1024);
    if (direct) run("gdn_prefill_post_gate", {b(out), b(zs), b(buffer(norm)), c(p)}, MTLSizeMake(kHeads, rows, 1), 128);
    else run("gdn_commit_scan_blocks", {b(tape), b(st), b(lanes_buf), c(p)}, MTLSizeMake(kHeads, 4, n_lanes), 128);
    const auto *got = static_cast<const uint16_t *>(st.contents);
    double out_err = 0.0, state_err = 0.0, check_err = 0.0;
    const auto compare = [&](uint32_t slot, uint32_t h, const std::vector<double> &S) {
        double e = 0.0;
        for (size_t i = 0; i < S.size(); ++i) // beyond what the stored 8 bits round away
            e = std::max(e, std::fabs(bf16_value(got[((size_t(slot) * 30 + kLayer) * kHeads + h) * kDim * kDim + i]) - S[i]) - std::fabs(S[i]) / 256.0);
        return e;
    };
    for (uint32_t l = 0; l < n_lanes; ++l)
        for (uint32_t h = 0; h < kHeads; h += 7) {
            std::vector<double> S(kDim * kDim);
            for (size_t i = 0; i < S.size(); ++i) S[i] = bf16_value(state[((size_t(l + 1) * 30 + kLayer) * kHeads + h) * kDim * kDim + i]);
            for (uint32_t t = 0; t < counts[l]; ++t) {
                const uint32_t r = desc[l].row_offset + t;
                const float *q = &conv[size_t(r) * 8192 + (h % 16) * 128], *k = q + 2048, *v = &conv[size_t(r) * 8192 + 4096 + h * 128];
                double qq = 0, kk = 0;
                for (uint32_t i = 0; i < kDim; ++i) qq += double(q[i]) * q[i], kk += double(k[i]) * k[i];
                const double qs = 1 / std::sqrt(qq / 128 + 1e-6) / 128, ks = 1 / std::sqrt(kk / 128 + 1e-6) * std::sqrt(1.0 / 128);
                const double beta = sigmoid(ba[size_t(r) * 64 + h]), decay = std::exp(a[h] * std::log1p(std::exp(double(ba[size_t(r) * 64 + 32 + h]) + bias[h])));
                std::vector<double> y(kDim);
                double yy = 0;
                for (uint32_t i = 0; i < kDim; ++i) {
                    double read = 0;
                    for (uint32_t j = 0; j < kDim; ++j) read += S[i * kDim + j] * k[j] * ks;
                    const double delta = (v[i] - decay * read) * beta;
                    for (uint32_t j = 0; j < kDim; ++j) {
                        S[i * kDim + j] = S[i * kDim + j] * decay + delta * k[j] * ks;
                        y[i] += S[i * kDim + j] * q[j] * qs;
                    }
                    yy += y[i] * y[i];
                }
                for (uint32_t i = 0; i < kDim; ++i) {
                    const double want = y[i] / std::sqrt(yy / 128 + 1e-6) * norm[i] * sigmoid(gate[size_t(r) * 12288 + 8192 + h * 128 + i]);
                    out_err = std::max(out_err, std::fabs(floats(out)[size_t(r) * 4096 + h * 128 + i] - want));
                }
                if (direct && checkpoint == t + 1) check_err = std::max(check_err, compare(0, h, S));
                if (t + 1 == (direct ? counts[l] : accepted[l])) state_err = std::max(state_err, compare(l + 1, h, S));
            }
        }
    const std::string what = "scan of " + std::to_string(counts[0]) + (n_lanes > 1 ? " and " + std::to_string(counts[1]) : "") + " tokens" +
                             (direct ? "" : ", " + std::to_string(accepted[0]) + " accepted");
    check(what + ", output", out_err, 2e-5);
    check(what + ", state", state_err, 2e-5);
    if (checkpoint) check(what + ", checkpoint after " + std::to_string(checkpoint), check_err, 2e-5);
}

} // namespace

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *e = nil;
        lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argc > 1 ? argv[1] : "build/qwen4.metallib")] error:&e];
        if (!lib) { printf("FAIL %s\n", e.localizedDescription.UTF8String); return 1; }
        for (uint32_t m = 1; m <= 9; ++m) {
            linear(Format::Q5, m, 1000, 2048, m <= 2 ? 32 : 1, false);
            linear(Format::Q8, m, 300, 4096, m <= 2 ? 24 : 2, false);
            linear(Format::Q8, m, 260, 8192, m <= 2 ? 8 : 16, true);
            stream_gates(Format::Q6, m);
            shared_expert(m);
            if (m > 1 && m <= 32) shared_expert(m, true);
        }
        for (uint32_t m : {3u, 8u}) linear(Format::Q5, m, 1040, 2048, 2, false);
        for (uint32_t m : {11u, 16u, 17u, 25u, 32u}) {
            linear(Format::Q5, m, 1040, 2048, 1, false);
            linear(Format::Q8, m, 512, 2048, 4, false);
            linear(Format::Q8, m, 260, 8192, m <= 16 ? 16 : 8, true);
            stream_gates(Format::Q6, m);
            shared_expert(m);
            if (m > 1 && m <= 32) shared_expert(m, true);
        }
        for (uint32_t m : {1u, 2u, 4u, 8u, 13u, 32u}) {
            linear(Format::F16, m, 256, 2048, m <= 2 ? 8 : 8, false);
            linear(Format::F32, m, 256, 2048, m <= 2 ? 8 : 8, false);
            stream_gates(Format::Q8, m);
        }
        for (uint32_t n : {1u, 2u, 3u, 7u, 8u, 9u, 20u}) scan({n}, {(n + 1) / 2}, false, 0);
        scan({8, 3}, {8, 1}, false, 0);
        scan({5, 9}, {2, 9}, false, 0);
        for (uint32_t n : {16u, 61u, 256u}) scan({n}, {n}, true, 0);
        scan({100}, {100}, true, 37);
        scan({40}, {40}, true, 40);
        attention(1, 1, 0, 16);
        attention(16, 2, 0, 1);
        attention(17, 1, 0, 2);
        attention(333, 8, 0, 6);
        attention(2048, 3, 0, 16);
        attention(600, 64, 0, 1);
        attention(2100, 8, 512, 6);
        attention(2049, 1, 511, 16);
        attention(13350, 5, 512, 9);
        attention(9000, 40, 512, 1);
        single_row_experts(Format::Q4);
        single_row_experts(Format::Iq4);
        experts_beside_others(Format::Q4);
        experts_beside_others(Format::Iq4);
        // few experts: tiles of every size up to 4 and experts with several tiles
        for (uint32_t m : {1u, 2u, 3u, 5u, 8u, 16u, 32u})
            for (uint32_t distinct : {8u, 12u, 40u}) experts(m % 2 || m == 8 ? Format::Q4 : Format::Iq4, m, distinct);
        for (uint32_t m : {33u, 64u, 100u, 257u}) {
            linear(Format::Q5, m, 1000, 2048, 0, false);
            linear(Format::Q8, m, 300, 4096, 0, false);
            linear(Format::Q8, m, 64, 2048, 0, false);
            linear(Format::Q8, m, 260, 8192, 0, true);
            stream_gates(Format::Q6, m);
            shared_expert(m);
            if (m > 1 && m <= 32) shared_expert(m, true);
            for (uint32_t distinct : {12u, 60u}) experts(m % 2 ? Format::Q4 : Format::Iq4, m, distinct);
        }
        stream_gates(Format::Q8, 70);
        for (uint32_t m : {3u, 5u, 8u}) head(Format::Q6, m);
        head(Format::Q8, 7);
    }
    printf(failures ? "%d failed\n" : "all kernels agree\n", failures);
    return failures ? 1 : 0;
}
