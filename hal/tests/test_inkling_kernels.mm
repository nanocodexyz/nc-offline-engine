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

static id<MTLComputePipelineState> pso(const char *name, int mode = -1) {
    NSError *e = nil;
    id<MTLFunction> fn;
    if (mode >= 0) {
        MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
        uint32_t m = static_cast<uint32_t>(mode);
        [fc setConstantValue:&m type:MTLDataTypeUInt atIndex:0];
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
static void attention(const char *kernel, uint32_t mode, uint32_t start, uint32_t M, bool big, double limit) {
    const uint32_t stride = 512, total = start + M, n_pages = total / 32 + 1, visits = 2, kv = 1;
    const float clip = 22.6274f, tau = mode == INK_KV_PAGE ? 1.3f : 1.0f;
    const uint32_t ring_base = 65536;
    id<MTLBuffer> Q = buf(stride * INK_Q_DIM * 4), R = buf(stride * INK_REL_DIM * 4), S = buf(stride * INK_Q_HEADS * 4), G = buf(stride * INK_Q_DIM * 4);
    id<MTLBuffer> rel = buf((INK_EXTENT + 2 * INK_REL_PAD) * INK_REL * 4), out = buf(stride * INK_Q_DIM * 4);
    id<MTLBuffer> lanes = buf(sizeof(InkLane)), rows = buf(stride * sizeof(InkRow)), pages = buf(n_pages * 4);
    id<MTLBuffer> pool = buf(static_cast<size_t>(n_pages) * visits * INK_PAGE_VISIT_BYTES), chunk = buf(stride * 2 * INK_KV_DIM * 2);
    id<MTLBuffer> slot = buf(ring_base + 2ull * INK_RING_VISIT_BYTES), po = buf(16 * INK_Q_DIM * 4), pl = buf(16 * INK_Q_HEADS * 4);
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
    p.n_split = 1;
    p.scale = rel_norm;
    p.clip = clip;
    const bool block = std::strcmp(kernel, "ink_attn_block") == 0;
    id<MTLBuffer> table = rel;
    if (!block) {
        table = buf(INK_EXTENT * INK_REL * 4);
        std::memcpy([table contents], relp, INK_EXTENT * INK_REL * 4);
    }
    run(pso(kernel, static_cast<int>(mode)), {{0, Q}, {1, R}, {2, S}, {3, table}, {4, lanes}, {5, rows}, {6, pages}, {7, pool}, {8, chunk}, {10, po}, {11, pl}, {12, G}, {13, out}},
        &p, sizeof(p), 9, block ? MTLSizeMake(INK_Q_HEADS, (M + 7) / 8, 1) : MTLSizeMake(INK_KV_HEADS, 1, M), block ? 32 : 128, slot);
    char what[160];
    snprintf(what, sizeof(what), "%s mode %u, rows %u at %u%s", kernel, mode, M, start, big ? ", large scores" : "");
    report(what, want, F(out), limit);
}

// Tiles of `cnt` rows per expert, against dequantized weights.
static void experts(bool q8, double limit) {
    const uint32_t counts[] = {32, 17, 9, 3, 1}, n_tiles = 5, n_exp = 3;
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
    const char *fmt = q8 ? "q8" : "iq4";
    run(pso((std::string("ink_tile_gate_up_") + fmt).c_str()), {{0, W1}, {1, X}, {2, rt}, {3, tl}, {4, inter}}, &p, sizeof(p), 5, MTLSizeMake(INK_FFN / 32, n_tiles, 1), 128);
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
    run(pso((std::string("ink_tile_down_") + fmt).c_str()), {{0, W2}, {1, inter}, {2, rt}, {3, tl}, {4, ro}}, &p, sizeof(p), 5, MTLSizeMake(INK_HIDDEN / 64, n_tiles, 1), 128);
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
            run(pso("ink_mix"), {{0, states}, {1, out[0]}, {2, q}, {3, mixed[0]}, {4, w}}, &m, sizeof(m), 5, MTLSizeMake(M, 1, 1), 192);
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
            attention("ink_attn_block", INK_KV_CHUNK, 0, 31, big, 1e-4);
            attention("ink_attn_block", INK_KV_CHUNK, 1000, 64, big, 1e-4);
            attention("ink_attn_block", INK_KV_CHUNK, 2077, 45, big, 1e-4);
            attention("ink_attn_block", INK_KV_PAGE, 0, 31, big, 1e-4);
            attention("ink_attn_block", INK_KV_PAGE, 1333, 40, big, 1e-4);
        }
        for (bool q8 : {false, true}) experts(q8, 2e-3);
        fused(1, true, 1, true);
        fused(4, true, 4, false);
        fused(13, false, 3, true);
    }
    printf("%s\n", failures ? "FAILED" : "all Inkling kernel checks passed");
    return failures ? 1 : 0;
}
