// The batched Inkling prompt kernels against a plain CPU computation, on random data. Needs a GPU but no model.
//   test_inkling_kernels qwen4.metallib
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../kernels/inkling_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static int failures = 0;
static std::mt19937 rng(7);

static float gauss(float s) { return std::normal_distribution<float>(0.0f, s)(rng); }

static id<MTLBuffer> buf(size_t bytes) { return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]; }
static float *F(id<MTLBuffer> b) { return static_cast<float *>([b contents]); }
static __fp16 *H(id<MTLBuffer> b) { return static_cast<__fp16 *>([b contents]); }
static __fp16 *HF(id<MTLBuffer> b) { return H(b); }

static id<MTLComputePipelineState> pso(const char *name, int mode = -1, bool whole = false) {
    NSError *e = nil;
    id<MTLFunction> fn;
    if (mode >= 0) {
        MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
        uint32_t m = static_cast<uint32_t>(mode);
        [fc setConstantValue:&m type:MTLDataTypeUInt atIndex:0];
        if (whole) [fc setConstantValue:&whole type:MTLDataTypeBool atIndex:1];
        fn = [lib newFunctionWithName:@(name) constantValues:fc error:&e];
    } else {
        fn = [lib newFunctionWithName:@(name)];
    }
    id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
    if (!p) {
        fprintf(stderr, "kernel %s: %s\n", name, e ? [[e localizedDescription] UTF8String] : "missing");
        exit(1);
    }
    return p;
}

struct Arg {
    int index;
    id<MTLBuffer> buf;
};

static void run(id<MTLComputePipelineState> p, std::vector<Arg> args, const void *params, size_t n, int at, MTLSize grid, int threads,
                id<MTLBuffer> indirect = nil) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    for (const Arg &a : args) [e setBuffer:a.buf offset:0 atIndex:a.index];
    if (indirect) [e useResource:indirect usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [e setBytes:params length:n atIndex:at];
    [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] == MTLCommandBufferStatusError) {
        fprintf(stderr, "command buffer: %s\n", [[[cb error] localizedDescription] UTF8String]);
        exit(1);
    }
}

static void report(const char *what, const std::vector<double> &want, const float *got, double limit) {
    double e = 0.0, s = 0.0, m = 0.0;
    bool finite = true;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = got[i] - want[i];
        finite = finite && std::isfinite(got[i]);
        e += d * d;
        s += want[i] * want[i];
        m = std::max(m, std::fabs(d));
    }
    const double rel = std::sqrt(e / s);
    const bool ok = finite && rel <= limit;
    printf("%s  %s: relative error %.2e (limit %.0e), largest %.2e\n", ok ? "ok  " : "FAIL", what, rel, limit, m);
    if (!ok) ++failures;
}

// One lane of M rows that starts at `start`. mode: ring (one row), page or chunk. big: scores near the clip limits.
static void attention(const char *kernel, uint32_t mode, uint32_t start, uint32_t M, bool big, double limit, uint32_t splits = 1) {
    const uint32_t stride = 512, total = start + M, n_pages = total / 32 + 1, visits = 2, kv = 1;
    const float clip = 22.6274f, tau = mode == INK_KV_PAGE ? 1.3f : 1.0f;
    const uint32_t ring_base = 65536;
    id<MTLBuffer> Q = buf(stride * INK_Q_DIM * 4), R = buf(stride * INK_REL_DIM * 4), S = buf(stride * INK_Q_HEADS * 4), G = buf(stride * INK_Q_DIM * 4);
    id<MTLBuffer> rel = buf((INK_EXTENT + 2 * INK_REL_PAD) * INK_REL * 4), out = buf(stride * INK_Q_DIM * 4);
    id<MTLBuffer> lanes = buf(sizeof(InkLane)), rows = buf(stride * sizeof(InkRow)), pages = buf(n_pages * 4);
    id<MTLBuffer> pool = buf(static_cast<size_t>(n_pages) * visits * INK_PAGE_VISIT_BYTES), chunk = buf(stride * 2 * INK_KV_DIM * 2);
    id<MTLBuffer> slot = buf(ring_base + 2ull * INK_RING_VISIT_BYTES), po = buf(256 * INK_Q_DIM * 4), pl = buf(256 * INK_Q_HEADS * 4);
    std::vector<float> K(static_cast<size_t>(total) * INK_KV_DIM), V(K.size());
    for (float &x : K) x = static_cast<__fp16>(gauss(big ? 2.0f : 0.5f));
    for (float &x : V) x = static_cast<__fp16>(gauss(1.0f));
    float *relp = F(rel) + INK_REL_PAD * INK_REL;
    float rel_norm = 0.0f;
    for (uint32_t d = 0; d < INK_EXTENT; ++d) {
        float n = 0.0f;
        for (uint32_t k = 0; k < INK_REL; ++k) {
            relp[d * INK_REL + k] = gauss(0.7f);
            n += relp[d * INK_REL + k] * relp[d * INK_REL + k];
        }
        rel_norm = std::max(rel_norm, std::sqrt(n));
    }
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t i = 0; i < INK_Q_DIM; ++i) {
            // big: queries aligned with some key, so the scores reach the shift
            const uint32_t h = i / 384, d = i % 128, target = (m * 7 + i / 128 * 13) % (start + m + 1);
            F(Q)[m * INK_Q_DIM + i] = big ? K[target * INK_KV_DIM + h * 128 + d] * tau : gauss(1.0f) * tau;
            F(G)[m * INK_Q_DIM + i] = gauss(2.0f);
        }
        for (uint32_t i = 0; i < INK_REL_DIM; ++i) F(R)[m * INK_REL_DIM + i] = gauss(big ? 2.0f : 1.0f) * tau;
        for (uint32_t i = 0; i < INK_Q_HEADS; ++i) F(S)[m * INK_Q_HEADS + i] = gauss(2.0f) - (big ? 10.0f : 0.0f);
        static_cast<InkRow *>([rows contents])[m] = InkRow{0, m, start + m, tau};
    }
    *static_cast<InkLane *>([lanes contents]) = InkLane{[slot gpuAddress], 0, M, start, M, 0, 0};
    // Stale values everywhere a kernel must not look
    for (size_t i = 0; i < [pool length] / 2; ++i) H(pool)[i] = 3.0f;
    for (size_t i = 0; i < [chunk length] / 2; ++i) H(chunk)[i] = 3.0f;
    for (size_t i = ring_base / 2; i < [slot length] / 2; ++i) H(slot)[i] = 3.0f;
    for (uint32_t i = 0; i < n_pages; ++i) static_cast<uint32_t *>([pages contents])[i] = n_pages - 1 - i;
    for (uint32_t t = 0; t < total; ++t) {
        for (uint32_t v = 0; v < 2; ++v) {
            for (uint32_t h = 0; h < INK_KV_HEADS; ++h) {
                const float *src = (v ? V : K).data() + t * INK_KV_DIM + h * 128;
                __fp16 *dst;
                if (mode == INK_KV_PAGE) {
                    dst = H(pool) + ((n_pages - 1 - t / 32) * visits + kv) * (INK_PAGE_VISIT_BYTES / 2ull) + v * (INK_PAGE_KV_BYTES / 2) + (h * 32 + t % 32) * 128;
                } else if (t < start || mode == INK_KV_RING) {
                    dst = H(slot) + ring_base / 2 + kv * (INK_RING_VISIT_BYTES / 2ull) + v * (INK_RING_KV_BYTES / 2) + (h * 1024 + t % 1024) * 128;
                } else {
                    dst = H(chunk) + ((v * 8 + h) * static_cast<size_t>(stride) + t - start) * 128;
                }
                for (uint32_t i = 0; i < 128; ++i) dst[i] = src[i];
            }
        }
    }
    std::vector<double> want(static_cast<size_t>(M) * INK_Q_DIM);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t pos = start + m;
        for (uint32_t qh = 0; qh < INK_Q_HEADS; ++qh) {
            const uint32_t h = qh / 3;
            std::vector<double> s;
            const uint32_t n = mode == INK_KV_PAGE ? pos + 1 : std::min(pos + 1, INK_WINDOW);
            double top = 0.0;
            for (uint32_t d = 0; d < n; ++d) {
                double x = -F(S)[m * INK_Q_HEADS + qh];
                const float *k = K.data() + (pos - d) * INK_KV_DIM + h * 128, *q = F(Q) + m * INK_Q_DIM + qh * 128;
                for (uint32_t i = 0; i < 128; ++i) x += double(q[i]) * k[i] / std::sqrt(128.0);
                if (d < INK_EXTENT) for (uint32_t i = 0; i < INK_REL; ++i) x += double(relp[d * INK_REL + i]) * F(R)[m * INK_REL_DIM + qh * INK_REL + i];
                s.push_back(x);
                top = std::max(top, x);
            }
            double l = std::exp(-top), o[128] = {};
            for (uint32_t d = 0; d < n; ++d) {
                const double p = std::exp(s[d] - top);
                l += p;
                const float *v = V.data() + (pos - d) * INK_KV_DIM + h * 128;
                for (uint32_t i = 0; i < 128; ++i) o[i] += p * v[i];
            }
            for (uint32_t i = 0; i < 128; ++i) {
                const size_t at = m * static_cast<size_t>(INK_Q_DIM) + qh * 128 + i;
                want[at] = o[i] / l / (1.0 + std::exp(-double(F(G)[at])));
            }
        }
    }
    InkVisitParams p{};
    p.M = M;
    p.n_lanes = 1;
    p.kv_index = kv;
    p.n_kv_visits = visits;
    p.ring_base = ring_base;
    p.stride_rows = stride;
    p.kv_mode = mode;
    p.n_split = splits;
    p.scale = rel_norm;
    p.clip = clip;
    const bool block = std::strcmp(kernel, "ink_attn_block") == 0, tile = std::strncmp(kernel, "ink_attn_tile", 13) == 0;
    const uint32_t heads = tile ? kernel[14] - '0' : 0, groups = tile ? kernel[16] - '0' : 0;
    id<MTLBuffer> table = rel;
    if (!block && !tile) {
        table = buf(INK_EXTENT * INK_REL * 4);
        std::memcpy([table contents], relp, INK_EXTENT * INK_REL * 4);
    }
    run(pso(kernel, static_cast<int>(mode)), {{0, Q}, {1, R}, {2, S}, {3, table}, {4, lanes}, {5, rows}, {6, pages}, {7, pool}, {8, chunk}, {10, po}, {11, pl}, {12, G}, {13, out}},
        &p, sizeof(p), 9, tile ? MTLSizeMake(INK_Q_HEADS / heads, (M + 8 * groups - 1) / (8 * groups), splits) : block ? MTLSizeMake(INK_Q_HEADS, (M + 7) / 8, splits) : MTLSizeMake(INK_KV_HEADS, splits, M),
        tile ? 32 * heads * groups : block ? 32 : 128, slot);
    if (splits > 1) run(pso("ink_attn_reduce"), {{0, po}, {1, pl}, {2, G}, {3, out}}, &p, sizeof(p), 4, MTLSizeMake(INK_Q_HEADS, M, 1), 32);
    char what[160];
    snprintf(what, sizeof(what), "%s mode %u, rows %u at %u, %u splits%s", kernel, mode, M, start, splits, big ? ", large scores" : "");
    report(what, want, F(out), limit);
}

// Tiles of `cnt` rows per expert, against dequantized weights.
static void experts(bool q8, double limit, uint32_t tile_rows) {
    const uint32_t n_tiles = 5, n_exp = 3;
    const std::vector<uint32_t> counts = tile_rows == 64 ? std::vector<uint32_t>{64, 33, 49, 16, 1} : std::vector<uint32_t>{32, 17, 9, 3, 1};
    const uint32_t blk = q8 ? 34 : 18;
    static const float lut[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const auto weights = [&](uint32_t n_rows, uint32_t K, std::vector<float> &dense) {
        const size_t n = static_cast<size_t>(n_rows) * K / 32;
        id<MTLBuffer> w = buf(n * blk);
        auto *b = static_cast<uint8_t *>([w contents]);
        dense.resize(n * 32);
        for (size_t i = 0; i < n; ++i, b += blk) {
            const __fp16 d = std::fabs(gauss(0.001f)) + 0.0002f;
            std::memcpy(b, &d, 2);
            for (uint32_t j = 0; j < blk - 2; ++j) b[2 + j] = static_cast<uint8_t>(rng());
            for (uint32_t j = 0; j < 32; ++j) dense[i * 32 + j] = d * (q8 ? float(static_cast<int8_t>(b[2 + j])) : lut[j < 16 ? b[2 + j] & 15 : b[2 + j - 16] >> 4]);
        }
        return w;
    };
    std::vector<float> gu, dn;
    id<MTLBuffer> W1 = weights(n_exp * 2 * INK_FFN, INK_HIDDEN, gu), W2 = weights(n_exp * INK_HIDDEN, INK_FFN, dn);
    struct Route { uint32_t row, rank; float weight; };
    struct Tile { uint32_t eid, s0, cnt; };
    const uint32_t M = 64, routes = M * INK_TOP_K;
    id<MTLBuffer> X = buf(M * INK_HIDDEN * 4), rt = buf(routes * 12), tl = buf(n_tiles * 12), inter = buf(routes * INK_FFN * 4), ro = buf(routes * INK_HIDDEN * 4);
    for (uint32_t i = 0; i < M * INK_HIDDEN; ++i) F(X)[i] = gauss(1.0f);
    std::vector<Route> list;
    uint32_t s0 = 0;
    for (uint32_t t = 0; t < n_tiles; ++t) {
        static_cast<Tile *>([tl contents])[t] = Tile{t % n_exp, s0, counts[t]};
        for (uint32_t i = 0; i < counts[t]; ++i) list.push_back({(i * 5 + t) % M, t, 0.5f + 0.01f * i});
        s0 += counts[t];
    }
    std::memcpy([rt contents], list.data(), list.size() * 12);
    InkMoeParams p{M, routes, 8.0f, 4.0f, 25.0f, 0, 0, 0};
    const std::string fmt = std::string(q8 ? "q8_" : "iq4_") + std::to_string(tile_rows);
    run(pso(("ink_tile_gate_up_" + fmt).c_str()), {{0, W1}, {1, X}, {2, rt}, {3, tl}, {4, inter}}, &p, sizeof(p), 5, MTLSizeMake(INK_FFN / 32, n_tiles, 1), 4 * tile_rows);
    std::vector<double> want, wdown;
    std::vector<float> got, gdown;
    s0 = 0;
    for (uint32_t t = 0; t < n_tiles; s0 += counts[t], ++t) {
        for (uint32_t i = 0; i < counts[t]; ++i) {
            const Route &r = list[s0 + i];
            for (uint32_t o = 0; o < INK_FFN; ++o) {
                double g = 0.0, u = 0.0;
                const float *w = gu.data() + (static_cast<size_t>(t % n_exp) * 2 * INK_FFN + o) * INK_HIDDEN, *x = F(X) + r.row * INK_HIDDEN;
                for (uint32_t k = 0; k < INK_HIDDEN; ++k) {
                    g += double(w[k]) * x[k];
                    u += double(w[static_cast<size_t>(INK_FFN) * INK_HIDDEN + k]) * x[k];
                }
                want.push_back(4.0 * std::tanh(g / 4.0) / (1.0 + std::exp(-g)) * 25.0 * std::tanh(u / 25.0));
                got.push_back(F(inter)[(r.row * INK_TOP_K + r.rank) * static_cast<size_t>(INK_FFN) + o]);
            }
        }
    }
    report((std::string("gate and up, ") + fmt).c_str(), want, got.data(), limit);
    run(pso(("ink_tile_down_" + fmt).c_str()), {{0, W2}, {1, inter}, {2, rt}, {3, tl}, {4, ro}}, &p, sizeof(p), 5, MTLSizeMake(INK_HIDDEN / 64, n_tiles, 1), 4 * tile_rows);
    s0 = 0;
    for (uint32_t t = 0; t < n_tiles; s0 += counts[t], ++t) {
        for (uint32_t i = 0; i < counts[t]; ++i) {
            const Route &r = list[s0 + i];
            const float *x = F(inter) + (r.row * INK_TOP_K + r.rank) * static_cast<size_t>(INK_FFN);
            for (uint32_t o = 0; o < INK_HIDDEN; ++o) {
                double v = 0.0;
                const float *w = dn.data() + (static_cast<size_t>(t % n_exp) * INK_HIDDEN + o) * INK_FFN;
                for (uint32_t k = 0; k < INK_FFN; ++k) v += double(w[k]) * x[k];
                wdown.push_back(v * r.weight);
                gdown.push_back(F(ro)[(r.row * INK_TOP_K + r.rank) * static_cast<size_t>(INK_HIDDEN) + o]);
            }
        }
    }
    report((std::string("down, ") + fmt).c_str(), wdown, gdown.data(), limit);
}

// Every route must be in exactly one tile, with its weight, and every tile within its expert.
static void bucket(uint32_t M, uint32_t tile_rows) {
    const uint32_t n = M * INK_TOP_K;
    id<MTLBuffer> ids = buf(n * 4), weights = buf(n * 4), sorted = buf(n * 12), tiles = buf(1024 * 12), grids = buf(64);
    auto *id = static_cast<uint32_t *>([ids contents]);
    for (uint32_t i = 0; i < n; ++i) {
        const float x = std::fabs(gauss(20.0f)); // a few experts take most routes
        id[i] = static_cast<uint32_t>(x) % INK_EXPERTS;
        F(weights)[i] = gauss(1.0f);
    }
    InkMoeParams p{M, n, 8.0f, 4.0f, 25.0f, 36, 37, tile_rows};
    run(pso("ink_bucket"), {{0, ids}, {1, weights}, {2, sorted}, {3, tiles}, {4, grids}}, &p, sizeof(p), 5, MTLSizeMake(1, 1, 1), 128);
    struct Route { uint32_t row, rank; float weight; };
    struct Tile { uint32_t eid, s0, cnt; };
    const auto *g = static_cast<const uint32_t *>([grids contents]);
    std::vector<uint32_t> seen(n), count(INK_EXPERTS), rows(INK_EXPERTS);
    for (uint32_t i = 0; i < n; ++i) ++count[id[i]];
    uint32_t want_tiles = 0;
    for (uint32_t c : count) want_tiles += (c + tile_rows - 1) / tile_rows;
    bool ok = g[0] == 36 && g[4] == 37 && g[1] == want_tiles && g[5] == want_tiles && g[2] == 1 && g[6] == 1;
    for (uint32_t t = 0; ok && t < want_tiles; ++t) {
        const Tile x = static_cast<const Tile *>([tiles contents])[t];
        ok = x.cnt > 0 && x.cnt <= tile_rows && x.s0 + x.cnt <= n;
        for (uint32_t i = 0; ok && i < x.cnt; ++i) {
            const Route r = static_cast<const Route *>([sorted contents])[x.s0 + i];
            const uint32_t at = r.row * INK_TOP_K + r.rank;
            ok = at < n && id[at] == x.eid && r.weight == F(weights)[at] && seen[at]++ == 0;
        }
        rows[x.eid] += x.cnt;
    }
    ok = ok && rows == count;
    printf("%s  routes of %u rows in %u tiles of up to %u\n", ok ? "ok  " : "FAIL", M, want_tiles, tile_rows);
    if (!ok) ++failures;
}

// Random blocks of one weight format, and their values.
static id<MTLBuffer> blocks(bool q8, size_t n_values, std::vector<float> &dense) {
    static const float lut[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const size_t n = n_values / 32, blk = q8 ? 34 : 18;
    id<MTLBuffer> w = buf(n * blk);
    auto *b = static_cast<uint8_t *>([w contents]);
    dense.resize(n * 32);
    for (size_t i = 0; i < n; ++i, b += blk) {
        const __fp16 d = std::fabs(gauss(0.001f)) + 0.0002f;
        std::memcpy(b, &d, 2);
        for (size_t j = 2; j < blk; ++j) b[j] = static_cast<uint8_t>(rng());
        for (uint32_t j = 0; j < 32; ++j) dense[i * 32 + j] = d * (q8 ? float(static_cast<int8_t>(b[2 + j])) : lut[j < 16 ? b[2 + j] & 15 : b[2 + j - 16] >> 4]);
    }
    return w;
}

// The whole expert stage of a decode step: routing, gate and up, down, convolution, residual and history.
// drafts: one lane holds all rows and the history stays; otherwise every row has its own lane and the history moves on.
// The experts that can win are 0, 8, 16, ...; the weights of the others are left as zeros, so a wrong expert shows.
static void decode_experts(bool q8, uint32_t M, bool drafts, uint32_t up_rows = INK_FEW_UP, uint32_t down_rows = INK_FEW_DOWN) {
    const uint32_t H = INK_HIDDEN, I = INK_FFN, K = INK_TOP_K, E = INK_EXPERTS;
    const size_t blk = q8 ? 34 : 18, up_bytes = static_cast<size_t>(2 * I) * H / 32 * blk, down_bytes = up_bytes / 2;
    std::vector<std::vector<float>> gu(E), dn(E);
    id<MTLBuffer> W1 = buf(E * up_bytes), W2 = buf(E * down_bytes);
    for (uint32_t e = 0; e < E; e += 8) {
        std::memcpy(static_cast<uint8_t *>([W1 contents]) + e * up_bytes, [blocks(q8, static_cast<size_t>(2 * I) * H, gu[e]) contents], up_bytes);
        std::memcpy(static_cast<uint8_t *>([W2 contents]) + e * down_bytes, [blocks(q8, static_cast<size_t>(H) * I, dn[e]) contents], down_bytes);
    }
    id<MTLBuffer> logits = buf(M * E * 4), bias = buf(E * 4), ids = buf(M * K * 4), weights = buf(M * K * 4), tiles = buf(4096), grids = buf(64);
    id<MTLBuffer> X = buf(M * H * 4), inter = buf(M * K * I * 4), ro = buf(M * K * H * 4), conv = buf(H * 16), res = buf(M * H * 4), out = buf(M * H * 4), raw = buf(M * H * 4);
    id<MTLBuffer> lanes = buf(16 * sizeof(InkLane)), rows = buf(16 * sizeof(InkRow)), slot = buf(16 * INK_CONV_VISIT_BYTES);
    for (id<MTLBuffer> b : {X, conv, res, slot}) for (size_t i = 0; i < [b length] / 4; ++i) F(b)[i] = gauss(1.0f);
    for (uint32_t i = 0; i < E; ++i) F(bias)[i] = gauss(0.05f);
    // rows lean towards the same experts, so that some tiles are full and some hold one route
    std::vector<float> lean(E);
    for (float &x : lean) x = gauss(1.5f);
    for (uint32_t m = 0; m < M; ++m) for (uint32_t i = 0; i < E; ++i) F(logits)[m * E + i] = (i % 8 ? -9.0f : lean[i]) + gauss(1.0f);
    for (uint32_t m = 0; m < M; ++m) {
        static_cast<InkRow *>([rows contents])[m] = drafts ? InkRow{0, m, 50 + m, 1.0f} : InkRow{m, 0, 50, 1.0f};
        static_cast<InkLane *>([lanes contents])[m] = InkLane{[slot gpuAddress] + (drafts ? 0ull : m * INK_CONV_VISIT_BYTES), drafts ? 0 : m, drafts ? M : 1, 50, 0, 0, 0};
    }
    const std::vector<float> past(F(slot), F(slot) + [slot length] / 4);
    InkMoeParams p{M, M * K, 8.0f, 4.0f, 25.0f, INK_FFN / (8 * up_rows), INK_HIDDEN / (16 * down_rows), 0};
    InkVisitParams v{};
    v.M = M;
    v.n_lanes = drafts ? 1 : M;
    v.channel_off = INK_CONV_OFF_FFN;
    v.scale = 0.4472136f;
    v.inline_state = !drafts;
    const std::string fmt = q8 ? "q8" : "iq4";
    const auto name = [&](const char *k) { return std::string(k) + fmt; };
    if (M == 1) {
        run(pso("ink_route"), {{0, logits}, {1, bias}, {2, ids}, {3, weights}}, &p, sizeof(p), 4, MTLSizeMake(1, 1, 1), 128);
        run(pso(name("ink_moe_gate_up_").c_str()), {{0, W1}, {1, X}, {2, ids}, {3, inter}}, &p, sizeof(p), 4, MTLSizeMake(I / 16, K, 1), 128);
        run(pso(name("ink_moe_down_conv_").c_str()), {{0, W2}, {1, inter}, {2, ids}, {3, weights}, {4, conv}, {5, res}, {6, out}, {7, lanes}, {8, rows}}, &v, sizeof(v), 9, MTLSizeMake(H / 16, 1, 1), 128, slot);
    } else {
        run(pso("ink_route_few"), {{0, logits}, {1, bias}, {2, ids}, {3, weights}, {5, tiles}, {6, grids}}, &p, sizeof(p), 4, MTLSizeMake(1, 1, 1), 128);
        const auto *g = static_cast<const uint32_t *>([grids contents]);
        run(pso((name("ink_few_gate_up_") + "_" + std::to_string(up_rows)).c_str()), {{0, W1}, {1, X}, {2, tiles}, {3, inter}}, &p, sizeof(p), 4, MTLSizeMake(g[0], g[1], g[2]), 128);
        run(pso((name("ink_few_down_") + "_" + std::to_string(down_rows)).c_str()), {{0, W2}, {1, inter}, {2, tiles}, {3, weights}, {4, ro}}, &p, sizeof(p), 5, MTLSizeMake(g[4], g[5], g[6]), 128);
        run(pso("ink_few_tail"), {{0, ro}, {1, conv}, {2, res}, {3, out}, {4, lanes}, {5, rows}, {7, raw}}, &v, sizeof(v), 6, MTLSizeMake(H / 256, 1, 1), 64, slot);
    }
    std::vector<double> ffn(static_cast<size_t>(M) * H), want(ffn.size()), hist(past.begin(), past.end());
    bool routed = true;
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<uint32_t> order(E);
        for (uint32_t i = 0; i < E; ++i) order[i] = i;
        const auto prob = [&](uint32_t e) { return 1.0 / (1.0 + std::exp(-double(F(logits)[m * E + e]))); };
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return prob(a) + F(bias)[a] > prob(b) + F(bias)[b]; });
        double sum = 0.0;
        for (uint32_t k = 0; k < K; ++k) sum += prob(order[k]);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t e = order[k];
            const double w = prob(e) / sum * 8.0;
            routed = routed && static_cast<uint32_t *>([ids contents])[m * K + k] == e && std::fabs(F(weights)[m * K + k] - w) < 1e-5;
            std::vector<double> y(I);
            for (uint32_t o = 0; o < I; ++o) {
                double a = 0.0, c = 0.0;
                const float *gw = gu[e].data() + static_cast<size_t>(o) * H, *uw = gw + static_cast<size_t>(I) * H, *x = F(X) + m * H;
                for (uint32_t i = 0; i < H; ++i) {
                    a += double(gw[i]) * x[i];
                    c += double(uw[i]) * x[i];
                }
                y[o] = 4.0 * std::tanh(a / 4.0) / (1.0 + std::exp(-a)) * 25.0 * std::tanh(c / 25.0);
            }
            for (uint32_t o = 0; o < H; ++o) {
                double a = 0.0;
                const float *dw = dn[e].data() + static_cast<size_t>(o) * I;
                for (uint32_t i = 0; i < I; ++i) a += dw[i] * y[i];
                ffn[m * H + o] += a * w;
            }
        }
    }
    for (uint32_t m = 0; m < M; ++m) {
        const size_t lane_hist = (drafts ? 0 : m * static_cast<size_t>(INK_CONV_VISIT_BYTES / 4)) + INK_CONV_OFF_FFN * 3;
        for (uint32_t o = 0; o < H; ++o) {
            double y = ffn[m * H + o];
            for (uint32_t back = 0; back < 4; ++back) {
                const bool own = drafts ? m >= back : back == 0;
                const double x = own ? ffn[(m - back) * H + o] : past[lane_hist + o * 3 + 3 + (drafts ? m : 0) - back];
                y += x * F(conv)[o * 4 + 3 - back];
            }
            want[m * H + o] = y * v.scale + F(res)[m * H + o];
            if (!drafts) {
                hist[lane_hist + o * 3] = past[lane_hist + o * 3 + 1];
                hist[lane_hist + o * 3 + 1] = past[lane_hist + o * 3 + 2];
                hist[lane_hist + o * 3 + 2] = ffn[m * H + o];
            }
        }
    }
    const std::string what = "decode experts " + fmt + ", " + std::to_string(M) + (drafts ? " rows of one lane" : " lanes") + ", " + std::to_string(up_rows) + " and " + std::to_string(down_rows) + " outputs";
    printf("%s  %s: routing\n", routed ? "ok  " : "FAIL", what.c_str());
    if (!routed) ++failures;
    report((what + ": output").c_str(), want, F(out), 1e-5);
    report((what + ": history").c_str(), hist, F(slot), 1e-5);
    if (drafts) report((what + ": kept FFN output").c_str(), ffn, F(raw), 1e-5);
}

// Message gates of a few rows, from half-precision weights.
static void gates(uint32_t M, uint32_t first, uint32_t count) {
    const uint32_t H = INK_HIDDEN, R = INK_GATE_RANK, stride = 16;
    id<MTLBuffer> cur = buf(3 * stride * H * 4), msg = buf(4 * stride * H * 4), w = buf(INK_CTRLS * R * 4 * H * 2), gate = buf(4 * stride * R * 4), out = buf(3 * stride * H * 4);
    for (id<MTLBuffer> b : {cur, msg}) for (size_t i = 0; i < [b length] / 4; ++i) F(b)[i] = gauss(1.0f);
    for (size_t i = 0; i < [w length] / 2; ++i) HF(w)[i] = gauss(0.03f);
    InkCtrlParams p{};
    p.M = M;
    p.stride_rows = stride;
    p.first = first;
    p.count = count;
    p.shared_in = count == 1;
    const std::string suffix = M > 1 ? "_4" : "";
    const uint32_t groups = M > 1 ? (M + 3) / 4 : 1;
    run(pso(("ink_ctrl_down" + suffix).c_str()), {{0, cur}, {1, msg}, {2, w}, {3, gate}}, &p, sizeof(p), 4, MTLSizeMake(R / 4, groups, count), 128);
    run(pso(("ink_ctrl_apply" + suffix).c_str()), {{0, cur}, {1, msg}, {2, w}, {3, gate}, {5, out}}, &p, sizeof(p), 4, MTLSizeMake(H / 128, groups, count), 32);
    std::vector<double> want;
    std::vector<float> got;
    for (uint32_t c = 0; c < count; ++c) for (uint32_t m = 0; m < M; ++m) {
        const float *x = F(cur) + (c * stride + m) * H, *y = F(msg) + ((first + c) * stride + m) * H;
        double sx = 0.0, sy = 0.0, g[INK_GATE_RANK];
        for (uint32_t i = 0; i < H; ++i) {
            sx += double(x[i]) * x[i];
            sy += double(y[i]) * y[i];
        }
        for (uint32_t r = 0; r < R; ++r) {
            const __fp16 *d = HF(w) + ((first + c) * R + r) * 2 * H;
            double a = 0.0, b = 0.0;
            for (uint32_t i = 0; i < H; ++i) {
                a += double(d[i]) * x[i];
                b += double(d[H + i]) * y[i];
            }
            g[r] = a / std::sqrt(sx / H + 1e-6) + b / std::sqrt(sy / H + 1e-6);
        }
        const __fp16 *gain = HF(w) + (INK_CTRLS + first + c) * 2ull * R * H, *forget = gain + R * H;
        for (uint32_t i = 0; i < H; ++i) {
            double a = 0.0, b = 0.0;
            for (uint32_t r = 0; r < R; ++r) {
                a += gain[r * H + i] * g[r];
                b += forget[r * H + i] * g[r];
            }
            want.push_back(x[i] - std::tanh(b) * x[i] + std::tanh(a) * y[i]);
            got.push_back(F(out)[(c * stride + m) * H + i]);
        }
    }
    report(("message gates, " + std::to_string(count) + " of " + std::to_string(M) + " rows").c_str(), want, got.data(), 1e-5);
}

// ink_conv_mix must agree with ink_out_conv followed by ink_mix, including the history it leaves.
static void fused(uint32_t M, bool inline_state, uint32_t n_static, bool norm) {
    const uint32_t stride = 16, H = INK_HIDDEN;
    id<MTLBuffer> X = buf(stride * H * 4), conv = buf(H * 4 * 4), res = buf(stride * H * 4), states = buf(6 * stride * H * 4), q = buf(H * 4), w = buf(H * 4);
    id<MTLBuffer> lanes = buf(8 * sizeof(InkLane)), rows = buf(stride * sizeof(InkRow));
    for (id<MTLBuffer> b : {X, conv, res, states, q, w}) {
        for (size_t i = 0; i < [b length] / 4; ++i) F(b)[i] = gauss(1.0f);
    }
    id<MTLBuffer> out[2], mixed[2], slot[2];
    for (int v = 0; v < 2; ++v) {
        out[v] = buf(stride * H * 4);
        mixed[v] = buf(stride * H * 4);
        slot[v] = buf(8 * INK_CONV_VISIT_BYTES);
    }
    for (size_t i = 0; i < [slot[0] length] / 4; ++i) F(slot[0])[i] = F(slot[1])[i] = gauss(1.0f);
    InkVisitParams p{};
    p.M = M;
    p.n_lanes = inline_state ? M : 1;
    p.channels = H;
    p.channel_off = INK_CONV_OFF_FFN;
    p.add_residual = 1;
    p.inline_state = inline_state;
    p.scale = 0.4472136f;
    InkMixParams m{};
    m.M = M;
    m.stride_rows = stride;
    m.n_static = n_static;
    m.n_query = 1;
    m.has_cur = 1;
    m.has_norm = norm;
    for (uint32_t i = 0; i < n_static; ++i) m.ids[i] = 5 - i;
    for (int v = 0; v < 2; ++v) {
        for (uint32_t i = 0; i < M; ++i) {
            // one row per lane, or one lane with all rows
            static_cast<InkRow *>([rows contents])[i] = inline_state ? InkRow{i, 0, 9, 1.0f} : InkRow{0, i, i, 1.0f};
            if (i < 8) static_cast<InkLane *>([lanes contents])[i] = InkLane{[slot[v] gpuAddress] + (inline_state ? i * INK_CONV_VISIT_BYTES : 0ull), inline_state ? i : 0, inline_state ? 1 : M, 0, 0, 0, 0};
        }
        id<MTLBuffer> params = [dev newBufferWithBytes:&m length:sizeof(m) options:0];
        if (v == 0) {
            run(pso("ink_out_conv"), {{0, X}, {1, conv}, {2, res}, {3, out[0]}, {4, lanes}, {5, rows}}, &p, sizeof(p), 6, MTLSizeMake(H / 256, M, 1), 64, slot[0]);
            run(pso("ink_mix"), {{0, states}, {1, out[0]}, {2, q}, {3, mixed[0]}, {4, w}}, &m, sizeof(m), 5, MTLSizeMake(M, 1, 1), INK_HIDDEN / 4);
        } else {
            run(pso("ink_conv_mix"), {{0, X}, {1, conv}, {2, res}, {3, out[1]}, {4, lanes}, {5, rows}, {7, states}, {8, q}, {9, mixed[1]}, {10, w}, {11, params}}, &p, sizeof(p), 6, MTLSizeMake(M, 1, 1), 192, slot[1]);
        }
    }
    char what[120];
    const auto same = [&](const char *name, id<MTLBuffer> a, id<MTLBuffer> b, size_t n) {
        snprintf(what, sizeof(what), "ink_conv_mix %s, %u rows, %u states%s%s", name, M, n_static, inline_state ? ", inline history" : "", norm ? ", norm" : "");
        report(what, std::vector<double>(F(a), F(a) + n), F(b), 1e-6);
    };
    same("output", out[0], out[1], M * H);
    same("mix", mixed[0], mixed[1], M * H);
    same("history", slot[0], slot[1], [slot[0] length] / 4);
}

// Attention that prepares its own inputs must leave the same output, keys, values and history as the separate kernels.
static void whole_attention(uint32_t mode, uint32_t pos, uint32_t M, uint32_t splits) {
    const uint32_t n_pages = pos / 32 + 1, visits = 2, ring_base = 65536;
    const auto noise = [](size_t n, float s) {
        id<MTLBuffer> b = buf(n * 4);
        for (size_t i = 0; i < n; ++i) F(b)[i] = gauss(s);
        return b;
    };
    id<MTLBuffer> Q = noise(M * INK_Q_DIM, 3.0f), R = noise(M * INK_REL_DIM, 3.0f), S = noise(M * INK_Q_HEADS, 2.0f), G = noise(M * INK_Q_DIM, 2.0f);
    id<MTLBuffer> K = noise(M * INK_KV_DIM, 1.5f), V = noise(M * INK_KV_DIM, 1.0f), kc = noise(INK_KV_DIM * 4, 0.5f), vc = noise(INK_KV_DIM * 4, 0.5f);
    id<MTLBuffer> kd = noise(M * 32, 0.5f), vd = noise(M * 32, 0.5f), qclip = noise(INK_Q_DIM, 1.0f), rclip = noise(INK_REL_DIM, 1.0f), rel = noise(INK_EXTENT * INK_REL, 0.5f);
    id<MTLBuffer> lanes = buf(M * sizeof(InkLane)), rows = buf(M * sizeof(InkRow)), pages = buf(M * n_pages * 4), po = buf(M * splits * INK_Q_DIM * 4), pl = buf(M * splits * INK_Q_HEADS * 4);
    for (uint32_t i = 0; i < M * n_pages; ++i) static_cast<uint32_t *>([pages contents])[i] = M * n_pages - 1 - i;
    const size_t slot_bytes = ring_base + 2ull * INK_RING_VISIT_BYTES, pool_bytes = mode == INK_KV_PAGE ? static_cast<size_t>(M) * n_pages * visits * INK_PAGE_VISIT_BYTES : 64;
    id<MTLBuffer> slot[2] = {buf(M * slot_bytes), buf(M * slot_bytes)}, pool[2] = {buf(pool_bytes), buf(pool_bytes)}, out[2] = {buf(M * INK_Q_DIM * 4), buf(M * INK_Q_DIM * 4)};
    for (uint32_t m = 0; m < M; ++m) {
        float *h = F(slot[0]) + m * slot_bytes / 4;
        for (size_t i = 0; i < 2 * INK_CONV_VISIT_BYTES / 4; ++i) h[i] = gauss(1.0f);
        __fp16 *k = H(slot[0]) + (m * slot_bytes + ring_base) / 2;
        for (size_t i = 0; i < (slot_bytes - ring_base) / 2; ++i) k[i] = static_cast<__fp16>(float(rng() % 2001) / 1000.0f - 1.0f);
    }
    for (size_t i = 0; i < pool_bytes / 2; ++i) H(pool[0])[i] = static_cast<__fp16>(float(rng() % 2001) / 1000.0f - 1.0f);
    std::memcpy([slot[1] contents], [slot[0] contents], M * slot_bytes);
    std::memcpy([pool[1] contents], [pool[0] contents], pool_bytes);
    InkVisitParams p{};
    p.M = p.n_lanes = M;
    p.visit = p.kv_index = 1;
    p.n_kv_visits = visits;
    p.ring_base = ring_base;
    p.kv_mode = mode;
    p.inline_state = 1;
    p.n_split = splits;
    p.clip = 22.6274f;
    const float clip_eps[2] = {8.0f, 1e-6f};
    const uint32_t full = mode == INK_KV_PAGE;
    id<MTLBuffer> ce = [dev newBufferWithBytes:clip_eps length:8 options:0], fb = [dev newBufferWithBytes:&full length:4 options:0], chunk = buf(64);
    for (int v = 0; v < 2; ++v) {
        for (uint32_t m = 0; m < M; ++m) {
            static_cast<InkRow *>([rows contents])[m] = InkRow{m, 0, pos - m, full ? 1.07f : 1.0f};
            static_cast<InkLane *>([lanes contents])[m] = InkLane{[slot[v] gpuAddress] + m * slot_bytes, m, 1, pos - m, 1, m * n_pages, 0};
        }
        InkVisitParams a = p;
        a.scale = 4.0f;
        const MTLSize grid = MTLSizeMake(INK_KV_HEADS, splits, M);
        if (v == 0) {
            InkVisitParams q = p;
            q.scale = clip_eps[1];
            // conv first: q_prep works in place
            run(pso("ink_kv_conv"), {{0, K}, {1, V}, {2, kc}, {3, vc}, {4, kd}, {5, vd}, {6, lanes}, {7, rows}, {8, pages}, {9, pool[0]}, {10, chunk}}, &q, sizeof(q), 11, MTLSizeMake(INK_KV_HEADS, 2, M), 32, slot[0]);
            id<MTLBuffer> Q2 = [dev newBufferWithBytes:[Q contents] length:[Q length] options:0], R2 = [dev newBufferWithBytes:[R contents] length:[R length] options:0];
            run(pso("ink_q_prep"), {{0, Q2}, {1, R2}, {2, qclip}, {3, rclip}, {4, rows}, {6, ce}, {7, fb}}, &p, sizeof(p), 5, MTLSizeMake(INK_Q_HEADS, M, 1), 32);
            run(pso("ink_attn_row", static_cast<int>(mode)), {{0, Q2}, {1, R2}, {2, S}, {3, rel}, {4, lanes}, {5, rows}, {6, pages}, {7, pool[0]}, {8, chunk}, {10, po}, {11, pl}, {12, G}, {13, out[0]}}, &a, sizeof(a), 9, grid, 128, slot[0]);
        } else {
            run(pso("ink_attn_row", static_cast<int>(mode), true), {{0, Q}, {1, R}, {2, S}, {3, rel}, {4, lanes}, {5, rows}, {6, pages}, {7, pool[1]}, {8, chunk}, {10, po}, {11, pl}, {12, G}, {13, out[1]},
                {14, K}, {15, V}, {16, kc}, {17, vc}, {18, kd}, {19, vd}, {20, qclip}, {21, rclip}, {22, ce}}, &a, sizeof(a), 9, grid, 128, slot[1]);
        }
        if (splits > 1) run(pso("ink_attn_reduce"), {{0, po}, {1, pl}, {2, G}, {3, out[v]}}, &a, sizeof(a), 4, MTLSizeMake(INK_Q_HEADS, M, 1), 32);
    }
    char what[120];
    snprintf(what, sizeof(what), "whole attention mode %u, %u lanes at %u, %u splits", mode, M, pos, splits);
    report((std::string(what) + ": output").c_str(), std::vector<double>(F(out[0]), F(out[0]) + M * INK_Q_DIM), F(out[1]), 1e-6);
    // History to the bit. Keys and values may round differently in the last bit of a half, since the compiler is free to
    // contract the same expression another way in another kernel.
    bool history = true;
    for (uint32_t m = 0; m < M; ++m) history = history && std::memcmp(F(slot[0]) + m * slot_bytes / 4, F(slot[1]) + m * slot_bytes / 4, ring_base) == 0;
    uint32_t differ = 0;
    int ulps = 0;
    const auto compare = [&](const void *x, const void *y, size_t bytes) {
        for (size_t i = 0; i < bytes / 2; ++i) {
            const int d = std::abs(static_cast<const int16_t *>(x)[i] - static_cast<const int16_t *>(y)[i]);
            differ += d != 0;
            ulps = std::max(ulps, d);
        }
    };
    for (uint32_t m = 0; m < M; ++m) compare(F(slot[0]) + (m * slot_bytes + ring_base) / 4, F(slot[1]) + (m * slot_bytes + ring_base) / 4, slot_bytes - ring_base);
    compare([pool[0] contents], [pool[1] contents], pool_bytes);
    const bool state = history && ulps <= 1;
    printf("%s  %s: history %s, %u of %u new keys and values differ, by at most %d ulp\n", state ? "ok  " : "FAIL", what, history ? "equal" : "differs", differ, M * 2 * INK_KV_DIM, ulps);
    if (!state) ++failures;
}

// The joined projections and the router, which normalize their input themselves, against a CPU computation.
static void projections(uint32_t M, bool full) {
    const uint32_t HD = INK_HIDDEN, stride = 16, widths[8] = {INK_Q_DIM, INK_Q_DIM, INK_KV_DIM, INK_KV_DIM, INK_REL_DIM, INK_Q_HEADS, 32, 32};
    const uint32_t inputs[8] = {0, 0, 1, 2, 0, 0, 1, 2}, unit = M <= 4 ? 4 : 32;
    InkProjParams p{};
    p.M = M;
    p.stride_rows = stride;
    p.has_norm = 1;
    p.inputs = HD;
    p.n_parts = full ? 8 : 6;
    p.eps = 1e-6f;
    std::vector<float> dense[8];
    std::vector<id<MTLBuffer>> w(p.n_parts), y(8);
    size_t at = 64; // parts start anywhere on a multiple of 32 bytes
    for (uint32_t i = 0; i < 8; ++i) y[i] = buf(M * widths[i] * 4);
    for (uint32_t i = 0; i < p.n_parts; ++i) {
        w[i] = blocks(true, static_cast<size_t>(widths[i]) * HD, dense[i]);
        p.width[i] = widths[i];
        p.first[i + 1] = p.first[i] + (widths[i] + unit - 1) / unit;
        p.input[i] = full ? inputs[i] : 0;
        p.w_off[i] = static_cast<uint32_t>(at / 32);
        at += ([w[i] length] + 63) / 32 * 32;
    }
    id<MTLBuffer> W = buf(at + 3 * HD * 4), X = buf(3 * stride * HD * 4);
    for (uint32_t i = 0; i < p.n_parts; ++i) std::memcpy(static_cast<uint8_t *>([W contents]) + p.w_off[i] * 32ull, [w[i] contents], [w[i] length]);
    for (uint32_t i = 0; i < 3; ++i) p.norm_off[i] = static_cast<uint32_t>(at / 4) + i * HD;
    for (uint32_t i = 0; i < 3 * HD; ++i) F(W)[at / 4 + i] = gauss(1.0f);
    for (uint32_t i = 0; i < 3 * stride * HD; ++i) F(X)[i] = gauss(5.0f);
    run(pso(M == 1 ? "ink_proj_1" : M == 2 ? "ink_proj_2" : M <= 4 ? "ink_proj_4" : "ink_proj_8"), {{0, W}, {1, X}, {3, y[0]}, {4, y[1]}, {5, y[2]}, {6, y[3]}, {7, y[4]}, {8, y[5]}, {9, y[6]}, {10, y[7]}},
        &p, sizeof(p), 2, MTLSizeMake(p.first[p.n_parts], M <= 4 ? 1 : (M + 7) / 8, 1), M <= 4 ? 64 : 128);
    const auto normalized = [&](uint32_t in, uint32_t m) {
        const float *x = F(X) + (static_cast<size_t>(in) * stride + m) * HD, *n = F(W) + p.norm_off[in];
        double ss = 0.0;
        for (uint32_t i = 0; i < HD; ++i) ss += double(x[i]) * x[i];
        std::vector<double> v(HD);
        for (uint32_t i = 0; i < HD; ++i) v[i] = x[i] / std::sqrt(ss / HD + 1e-6) * n[i];
        return v;
    };
    const auto product = [&](const float *d, const std::vector<double> &x) {
        double v = 0.0;
        for (uint32_t i = 0; i < HD; ++i) v += d[i] * x[i];
        return v;
    };
    for (uint32_t i = 0; i < p.n_parts; ++i) {
        std::vector<double> want;
        for (uint32_t m = 0; m < M; ++m) {
            const std::vector<double> x = normalized(p.input[i], m);
            for (uint32_t o = 0; o < widths[i]; ++o) want.push_back(product(dense[i].data() + static_cast<size_t>(o) * HD, x));
        }
        report(("projection " + std::to_string(i) + " of " + std::to_string(p.n_parts) + ", " + std::to_string(M) + " rows").c_str(), want, F(y[i]), 1e-5);
    }
    id<MTLBuffer> router = buf(INK_EXPERTS * HD * 4), norm = buf(HD * 4), logits = buf(M * INK_EXPERTS * 4);
    for (uint32_t i = 0; i < INK_EXPERTS * HD; ++i) F(router)[i] = gauss(0.1f);
    std::memcpy([norm contents], F(W) + p.norm_off[0], HD * 4);
    InkNormParams n{M, 1, 1e-6f, 0};
    run(pso("ink_router_norm"), {{0, router}, {1, X}, {2, norm}, {3, logits}}, &n, sizeof(n), 4, MTLSizeMake(INK_EXPERTS / 4, 1, 1), 64);
    std::vector<double> want;
    for (uint32_t m = 0; m < M; ++m) {
        const std::vector<double> x = normalized(0, m);
        for (uint32_t o = 0; o < INK_EXPERTS; ++o) want.push_back(product(F(router) + static_cast<size_t>(o) * HD, x));
    }
    report(("router, " + std::to_string(M) + " rows").c_str(), want, F(logits), 1e-5);
}

// One matrix whose width is no multiple of 32, like the head, or with the inputs of the output projection.
static void matrix(uint32_t M, uint32_t N, uint32_t K) {
    std::vector<float> dense;
    id<MTLBuffer> W = blocks(true, static_cast<size_t>(N) * K, dense), X = buf(M * K * 4), y = buf((M * N + 64) * 4);
    for (uint32_t i = 0; i < M * K; ++i) F(X)[i] = gauss(3.0f);
    for (uint32_t i = 0; i < 64; ++i) F(y)[M * N + i] = 7.0f; // nothing may be written past the end
    InkProjParams p{};
    p.M = M;
    p.n_parts = 1;
    p.width[0] = N;
    p.first[1] = (N + 31) / 32;
    p.inputs = K;
    run(pso("ink_proj_8"), {{0, W}, {1, X}, {3, y}, {4, y}, {5, y}, {6, y}, {7, y}, {8, y}, {9, y}, {10, y}}, &p, sizeof(p), 2, MTLSizeMake(p.first[1], (M + 7) / 8, 1), 128);
    std::vector<double> want(static_cast<size_t>(M) * N);
    for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) for (uint32_t k = 0; k < K; ++k) want[m * N + n] += double(dense[static_cast<size_t>(n) * K + k]) * F(X)[m * K + k];
    const std::string what = "matrix of " + std::to_string(N) + " outputs and " + std::to_string(K) + " inputs, " + std::to_string(M) + " rows";
    report(what.c_str(), want, F(y), 1e-5);
    bool inside = true;
    for (uint32_t i = 0; i < 64; ++i) inside = inside && F(y)[M * N + i] == 7.0f;
    if (!inside) {
        printf("FAIL  %s: wrote past the end\n", what.c_str());
        ++failures;
    }
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:nil];
        for (bool big : {false, true}) {
            attention("ink_attn_row", INK_KV_RING, 700, 1, big, 1e-4);
            attention("ink_attn_row", INK_KV_RING, 3000, 1, big, 1e-4);
            attention("ink_attn_row", INK_KV_PAGE, 1500, 3, big, 1e-4);
            attention("ink_attn_row", INK_KV_CHUNK, 1300, 5, big, 1e-4);
            attention("ink_attn_row", INK_KV_PAGE, 4100, 1, big, 1e-4, 4);
            attention("ink_attn_row", INK_KV_PAGE, 16900, 3, big, 1e-4, 5);
            attention("ink_attn_block", INK_KV_CHUNK, 0, 31, big, 1e-4);
            attention("ink_attn_block", INK_KV_CHUNK, 1000, 64, big, 1e-4);
            attention("ink_attn_block", INK_KV_CHUNK, 2077, 45, big, 1e-4);
            attention("ink_attn_block", INK_KV_PAGE, 0, 31, big, 1e-4);
            attention("ink_attn_block", INK_KV_PAGE, 1333, 40, big, 1e-4);
            attention("ink_attn_block", INK_KV_PAGE, 2500, 8, big, 1e-4, 8);
            attention("ink_attn_block", INK_KV_PAGE, 5, 3, big, 1e-4, 2);
            attention("ink_attn_block", INK_KV_CHUNK, 1300, 5, big, 1e-4, 8);
            attention("ink_attn_block", INK_KV_CHUNK, 3, 15, big, 1e-4, 4);
            attention("ink_attn_block", INK_KV_PAGE, 16900, 9, big, 1e-4, 16);
            for (const char *tile : {"ink_attn_tile_3x2x32", "ink_attn_tile_1x4x16"}) {
                attention(tile, INK_KV_CHUNK, 0, 31, big, 1e-4);
                attention(tile, INK_KV_CHUNK, 1000, 64, big, 1e-4);
                attention(tile, INK_KV_CHUNK, 2077, 45, big, 1e-4);
                attention(tile, INK_KV_CHUNK, 1300, 5, big, 1e-4, 8);
                attention(tile, INK_KV_CHUNK, 3, 15, big, 1e-4, 4);
                attention(tile, INK_KV_PAGE, 0, 31, big, 1e-4);
                attention(tile, INK_KV_PAGE, 1333, 40, big, 1e-4);
                attention(tile, INK_KV_PAGE, 2500, 8, big, 1e-4, 8);
                attention(tile, INK_KV_PAGE, 5, 3, big, 1e-4, 2);
                attention(tile, INK_KV_PAGE, 16900, 9, big, 1e-4, 16);
            }
        }
        for (bool q8 : {false, true}) for (uint32_t rows : {32u, 64u}) experts(q8, 2e-3, rows);
        for (uint32_t M : {16u, 100u, 1024u}) for (uint32_t rows : {32u, 64u}) bucket(M, rows);
        for (bool q8 : {false, true}) {
            @autoreleasepool { decode_experts(q8, 1, false); }
            @autoreleasepool { decode_experts(q8, 3, false); }
            @autoreleasepool { decode_experts(q8, q8 ? 8 : 15, true); }
            for (uint32_t rows : {1u, 2u, 4u}) @autoreleasepool { decode_experts(q8, 7, true, rows, rows); }
        }
        gates(1, 3, 1);
        gates(1, 0, 3);
        gates(7, 0, 3);
        gates(8, 3, 1);
        for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 8u, 13u}) {
            @autoreleasepool { projections(M, M % 2 == 0); }
        }
        matrix(5, 2304, 3072);
        matrix(8, 1002, 2304);
        matrix(16, 24, 2304);
        for (uint32_t pos : {5u, 700u, 1023u, 1024u, 5000u}) whole_attention(INK_KV_RING, pos, pos == 700 ? 3 : 1, pos > 300 ? 4 : 1);
        for (uint32_t pos : {3u, 1055u, 4100u, 16900u}) whole_attention(INK_KV_PAGE, pos, pos == 1055 ? 2 : 1, pos > 1000 ? 16 : 1);
        fused(1, true, 1, true);
        fused(4, true, 4, false);
        fused(13, false, 3, true);
    }
    printf("%s\n", failures ? "FAILED" : "all Inkling kernel checks passed");
    return failures ? 1 : 0;
}
