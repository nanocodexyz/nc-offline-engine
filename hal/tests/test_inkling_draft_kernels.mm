// The kernels of the Inkling drafter against plain CPU code, on random data. Needs a GPU but no model.
//   test_inkling_draft_kernels qwen4.metallib
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../kernels/inkling_draft_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static constexpr uint32_t W = INK_DRAFT_WINDOW, D = INK_DRAFT_HEAD_DIM, B = INK_DRAFT_BLOCK, kSplits = 12;
static constexpr float kEps = 1e-6f, kTheta = 10000.0f;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static int failures = 0;
static std::mt19937 rng(11);

static id<MTLBuffer> buf(size_t bytes) { return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]; }
static float *F(id<MTLBuffer> b) { return static_cast<float *>([b contents]); }
static __fp16 *Half(id<MTLBuffer> b) { return static_cast<__fp16 *>([b contents]); }

static id<MTLBuffer> noise(size_t n, float scale = 1.0f) {
    id<MTLBuffer> b = buf(n * 4);
    std::normal_distribution<float> g(0.0f, scale);
    for (size_t i = 0; i < n; ++i) F(b)[i] = g(rng);
    return b;
}

static id<MTLComputePipelineState> pso(const char *name) {
    NSError *e = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
    id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
    if (!p) {
        fprintf(stderr, "kernel %s: %s\n", name, e ? [[e localizedDescription] UTF8String] : "missing");
        exit(1);
    }
    return p;
}

struct Step {
    id<MTLComputePipelineState> p;
    std::vector<id<MTLBuffer>> buffers; // bound from index 0; the parameters follow
    InkDraftParams params;
    MTLSize grid;
    bool whole; // the grid counts threadgroups, else threads
    uint32_t threads;
};

static void run(const std::vector<Step> &steps, id<MTLBuffer> indirect = nil) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (indirect) [e useResource:indirect usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    for (const Step &s : steps) {
        [e setComputePipelineState:s.p];
        for (size_t i = 0; i < s.buffers.size(); ++i) [e setBuffer:s.buffers[i] offset:0 atIndex:i];
        [e setBytes:&s.params length:sizeof(s.params) atIndex:s.buffers.size()];
        if (s.whole) [e dispatchThreadgroups:s.grid threadsPerThreadgroup:MTLSizeMake(s.threads, 1, 1)];
        else [e dispatchThreads:s.grid threadsPerThreadgroup:MTLSizeMake(s.threads, 1, 1)];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] == MTLCommandBufferStatusError) {
        fprintf(stderr, "command buffer: %s\n", [[[cb error] localizedDescription] UTF8String]);
        exit(1);
    }
}

struct Worst {
    double off = 0.0;
    void add(double want, double got) { off = std::isfinite(got) ? std::max(off, std::fabs(want - got)) : INFINITY; }
};

static void report(const std::string &what, const Worst &w, double limit) {
    const bool ok = w.off <= limit;
    if (!ok) ++failures;
    printf("%s  %s: off by %.1e at most (limit %.0e)\n", ok ? "ok  " : "FAIL", what.c_str(), w.off, limit);
}

// RMS norm with weights, then the rotation of position pos
static std::vector<double> rotated(const float *x, const float *w, uint32_t pos) {
    std::vector<double> v(D), out(D);
    double s = 0.0;
    for (uint32_t d = 0; d < D; ++d) s += double(x[d]) * x[d];
    for (uint32_t d = 0; d < D; ++d) v[d] = x[d] / std::sqrt(s / D + kEps) * w[d];
    for (uint32_t d = 0; d < D / 2; ++d) {
        const double a = pos * std::pow(double(kTheta), -2.0 * d / D), c = std::cos(a), n = std::sin(a);
        out[d] = v[d] * c - v[d + D / 2] * n;
        out[d + D / 2] = v[d + D / 2] * c + v[d] * n;
    }
    return out;
}

static InkDraftParams params(uint32_t M, uint32_t pos = 0, uint32_t context = 0) {
    InkDraftParams p{};
    p.M = M;
    p.start_pos = pos;
    p.context = std::min(context, INK_DRAFT_CONTEXT);
    p.eps = kEps;
    for (uint32_t i = 0; i < INK_DRAFT_HEAD_DIM / 2u; ++i) p.rate[i] = static_cast<float>(std::pow(double(kTheta), -2.0 * i / INK_DRAFT_HEAD_DIM));
    return p;
}

static void attention() {
    id<MTLComputePipelineState> attn = pso("ink_draft_attn"), reduce = pso("ink_draft_attn_reduce");
    id<MTLBuffer> q = noise(B * INK_DRAFT_Q_DIM, 1.4f), own = buf(2 * B * INK_DRAFT_KV_DIM * 2), ring = buf(2 * INK_DRAFT_RING_BYTES);
    id<MTLBuffer> part_o = buf(kSplits * B * INK_DRAFT_Q_DIM * 4), part_l = buf(kSplits * B * INK_DRAFT_Q_HEADS * 4), out = buf(B * INK_DRAFT_Q_DIM * 4);
    std::normal_distribution<float> g(0.0f, 1.2f);
    for (size_t i = 0; i < [own length] / 2; ++i) Half(own)[i] = static_cast<__fp16>(g(rng));
    std::vector<__fp16> full([ring length] / 2);
    for (__fp16 &x : full) x = static_cast<__fp16>(g(rng));
    struct At { uint32_t pos, context; };
    std::vector<At> cases;
    for (uint32_t n : {0u, 1u, 5u, 31u, 32u, 33u, 100u, 511u, 512u, 513u, 1000u, 1024u, 1025u, 1537u, 2000u, 2039u, 2040u, 2041u, 2046u, 2047u, 2048u, 2049u, 3001u, 4095u, 4096u, 13350u, 100003u}) cases.push_back({n, n});
    for (At a : {At{2100, 60}, At{4099, 3}, At{5000, 700}, At{6000, 1900}, At{9001, 2046}}) cases.push_back(a); // what came before is not in the ring
    Worst all;
    for (const At &a : cases) {
        InkDraftParams p = params(B, a.pos, a.context);
        // Entries outside the context hold the largest half: a kernel that reads one shows it.
        std::fill_n(Half(ring), full.size(), static_cast<__fp16>(65504.0f));
        const size_t half = INK_DRAFT_RING_BYTES / 2u;
        for (uint32_t t = a.pos - p.context; t < a.pos; ++t) {
            for (uint32_t h = 0; h < INK_DRAFT_KV_HEADS; ++h) {
                const size_t at = (size_t(h) * W + t % W) * D;
                std::copy_n(&full[at], D, Half(ring) + at);
                std::copy_n(&full[half + at], D, Half(ring) + half + at);
            }
        }
        const uint32_t splits[] = {1, 3, 6, 12};
        std::vector<std::vector<float>> got;
        for (uint32_t n : splits) {
            p.n_split = n;
            run({{attn, {q, own, ring, part_o, part_l}, p, MTLSizeMake(INK_DRAFT_KV_HEADS, n, 1), true, 128},
                 {reduce, {part_o, part_l, out}, p, MTLSizeMake(INK_DRAFT_Q_DIM / 4, B, 1), false, 64}});
            got.emplace_back(F(out), F(out) + B * INK_DRAFT_Q_DIM);
        }
        Worst w;
        for (uint32_t r = 0; r < B; ++r) {
            const uint32_t stand = a.pos + r, from = std::max(a.pos - p.context, stand >= W ? stand - (W - 1u) : 0u);
            for (uint32_t h = 0; h < INK_DRAFT_Q_HEADS; ++h) {
                const uint32_t kv = h / INK_DRAFT_Q_PER_KV;
                const float *qr = F(q) + r * INK_DRAFT_Q_DIM + h * D;
                std::vector<double> sum(D, 0.0);
                double total = 0.0;
                for (uint32_t t = from; t < a.pos + B; ++t) {
                    const __fp16 *k = t < a.pos ? Half(ring) + (size_t(kv) * W + t % W) * D : Half(own) + (kv * B + t - a.pos) * D;
                    const __fp16 *v = k + (t < a.pos ? half : size_t(INK_DRAFT_KV_HEADS) * B * D);
                    double s = 0.0;
                    for (uint32_t d = 0; d < D; ++d) s += double(qr[d]) * k[d];
                    const double e = std::exp(s / std::sqrt(double(D)));
                    total += e;
                    for (uint32_t d = 0; d < D; ++d) sum[d] += e * v[d];
                }
                for (uint32_t d = 0; d < D; ++d) {
                    for (const std::vector<float> &g : got) w.add(sum[d] / total, g[r * INK_DRAFT_Q_DIM + h * D + d]);
                }
            }
        }
        all.off = std::max(all.off, w.off);
        if (w.off > 2e-5) report("attention at " + std::to_string(a.pos) + " with " + std::to_string(a.context) + " rows before it", w, 2e-5);
    }
    report("attention of a block, " + std::to_string(cases.size()) + " contexts of 0 to 100003 tokens, 1 to 12 splits", all, 2e-5);
}

static void heads() {
    id<MTLComputePipelineState> store = pso("ink_draft_store"), own_heads = pso("ink_draft_heads");
    constexpr uint32_t kStride = 512, L = INK_DRAFT_LAYERS;
    id<MTLBuffer> kv = noise(2ull * L * kStride * INK_DRAFT_KV_DIM, 3.0f), norms = noise(L * D), ring = buf(2ull * L * INK_DRAFT_RING_BYTES);
    Worst k_off, v_off;
    for (const auto &[pos, M] : std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}, {0, 512}, {3, 7}, {2047, 2}, {1900, 300}, {14000, 512}}) {
        InkDraftParams p = params(M, pos);
        p.stride_rows = kStride;
        for (uint32_t i = 0; i < L; ++i) p.k_norm_off[i] = (L - 1u - i) * D;
        std::fill_n(Half(ring), [ring length] / 2, static_cast<__fp16>(7.0f));
        run({{store, {kv, norms, ring}, p, MTLSizeMake(INK_DRAFT_KV_HEADS, M, L), true, 32}});
        uint32_t written = 0;
        for (uint32_t l = 0; l < L; ++l) {
            const float *src = F(kv) + size_t(2u * l) * kStride * INK_DRAFT_KV_DIM;
            const __fp16 *dst = Half(ring) + size_t(l) * INK_DRAFT_RING_BYTES;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t h = 0; h < INK_DRAFT_KV_HEADS; ++h) {
                    const size_t from = size_t(m) * INK_DRAFT_KV_DIM + h * D, to = (size_t(h) * W + (pos + m) % W) * D;
                    const std::vector<double> want = rotated(src + from, F(norms) + p.k_norm_off[l], pos + m);
                    for (uint32_t d = 0; d < D; ++d) {
                        k_off.add(want[d], dst[to + d]);
                        v_off.add(src[size_t(kStride) * INK_DRAFT_KV_DIM + from + d], dst[INK_DRAFT_RING_BYTES / 2u + to + d]);
                    }
                }
            }
            for (uint32_t t = 0; t < W; ++t) written += dst[size_t(t) * D] != static_cast<__fp16>(7.0f);
        }
        if (written > L * M) k_off.off = INFINITY; // an entry of another position changed
    }
    report("context keys, normalized and rotated into the rings", k_off, 1e-2);
    report("context values in the rings", v_off, 1e-2);

    Worst q_off, own_off;
    for (uint32_t pos : {0u, 1u, 77u, 2045u, 14001u, 260000u}) {
        id<MTLBuffer> q = noise(B * INK_DRAFT_Q_DIM, 2.0f), k = noise(B * INK_DRAFT_KV_DIM, 2.0f), v = noise(B * INK_DRAFT_KV_DIM, 2.0f);
        id<MTLBuffer> q_norm = noise(D), k_norm = noise(D), own = buf(2 * B * INK_DRAFT_KV_DIM * 2);
        const std::vector<float> before(F(q), F(q) + B * INK_DRAFT_Q_DIM);
        run({{own_heads, {q, k, v, q_norm, k_norm, own}, params(B, pos), MTLSizeMake(INK_DRAFT_Q_HEADS + INK_DRAFT_KV_HEADS, B, 1), true, 32}});
        for (uint32_t r = 0; r < B; ++r) {
            for (uint32_t h = 0; h < INK_DRAFT_Q_HEADS; ++h) {
                const size_t at = size_t(r) * INK_DRAFT_Q_DIM + h * D;
                const std::vector<double> want = rotated(&before[at], F(q_norm), pos + r);
                for (uint32_t d = 0; d < D; ++d) q_off.add(want[d], F(q)[at + d]);
            }
            for (uint32_t h = 0; h < INK_DRAFT_KV_HEADS; ++h) {
                const size_t at = size_t(r) * INK_DRAFT_KV_DIM + h * D, to = (h * B + r) * D;
                const std::vector<double> want = rotated(F(k) + at, F(k_norm), pos + r);
                for (uint32_t d = 0; d < D; ++d) {
                    own_off.add(want[d], Half(own)[to + d]);
                    own_off.add(F(v)[at + d], Half(own)[INK_DRAFT_KV_HEADS * B * D + to + d]);
                }
            }
        }
    }
    report("queries of a block, up to position 260000", q_off, 5e-2);
    report("keys and values of a block", own_off, 5e-2);
}

static void convolution() {
    id<MTLComputePipelineState> conv = pso("ink_draft_conv"), glu = pso("ink_draft_glu");
    const uint32_t n = INK_HIDDEN, G = INK_DRAFT_CONV_GROUPS;
    id<MTLBuffer> x = noise(B * n), dyn = noise(B * INK_DRAFT_CONV_DIM), fixed = noise(4 * n), residual = noise(B * n), out = buf(B * n * 4);
    Worst w;
    for (uint32_t stage : {0u, 1u}) {
        InkDraftParams p = params(B);
        p.stage = stage;
        run({{conv, {x, dyn, fixed, residual, out}, p, MTLSizeMake(n / 4, B, 1), false, 64}});
        for (uint32_t r = 0; r < B; ++r) {
            for (uint32_t d = 0; d < n; ++d) {
                double want = stage ? F(residual)[r * n + d] : 0.0;
                for (uint32_t tap = 0; tap <= std::min(r, 1u); ++tap) {
                    const double weight = double(F(fixed)[(stage * 2 + tap) * n + d]) + F(dyn)[r * INK_DRAFT_CONV_DIM + (stage * 2 + tap) * G + d / 16];
                    want += weight * F(x)[(r - tap) * n + d];
                }
                w.add(want, F(out)[r * n + d]);
            }
        }
    }
    report("convolution before and after a sublayer", w, 1e-5);
    id<MTLBuffer> gate = noise(B * INK_DRAFT_FFN, 4.0f), up = noise(B * INK_DRAFT_FFN), product = buf(B * INK_DRAFT_FFN * 4);
    // The kernel has no parameters; the spare binding is ignored.
    run({{glu, {gate, up, product}, params(B), MTLSizeMake(INK_DRAFT_FFN / 4, B, 1), false, 64}});
    Worst g;
    for (uint32_t i = 0; i < B * INK_DRAFT_FFN; ++i) g.add(F(gate)[i] / (1.0 + std::exp(-double(F(gate)[i]))) * F(up)[i], F(product)[i]);
    report("gated product", g, 3e-5);
}

// Hidden states that wait in a slot come back in order, rounded to bf16, whatever the position.
static void waiting() {
    id<MTLComputePipelineState> tap = pso("ink_draft_tap"), pull = pso("ink_draft_pull");
    const uint32_t M = 9, n = INK_HIDDEN, kBase = 64;
    id<MTLBuffer> slot = buf(kBase + INK_DRAFT_SLOT_BYTES), lanes = buf(sizeof(InkLane)), rows = buf(M * sizeof(InkRow)), scratch = buf(M * INK_DRAFT_TAP_DIM * 4);
    id<MTLBuffer> out = buf(M * INK_DRAFT_TAP_DIM * 4);
    *static_cast<InkLane *>([lanes contents]) = InkLane{[slot gpuAddress], 0, M, 0, M, 0, 0};
    Worst w, direct;
    for (uint32_t pos : {0u, 125u, 4000u}) {
        id<MTLBuffer> x[INK_DRAFT_TAPS];
        for (uint32_t i = 0; i < M; ++i) static_cast<InkRow *>([rows contents])[i] = InkRow{0, i, pos + i, 1.0f};
        for (uint32_t t = 0; t < INK_DRAFT_TAPS; ++t) {
            x[t] = noise(M * n);
            InkDraftParams p = params(M);
            p.tap = t;
            p.slot_base = kBase;
            for (uint32_t to_slot : {0u, 1u}) {
                p.to_slot = to_slot;
                run({{tap, {x[t], lanes, rows, scratch}, p, MTLSizeMake(n / 4, M, 1), false, 64}}, slot);
            }
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        const InkDraftParams p = params(M, pos);
        [e setComputePipelineState:pull];
        [e setBuffer:slot offset:kBase + INK_DRAFT_WAIT_OFF atIndex:0];
        [e setBuffer:out offset:0 atIndex:1];
        [e setBytes:&p length:sizeof(p) atIndex:2];
        [e dispatchThreads:MTLSizeMake(INK_DRAFT_TAP_DIM / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t t = 0; t < INK_DRAFT_TAPS; ++t) {
                for (uint32_t d = 0; d < n; ++d) {
                    const float want = F(x[t])[i * n + d];
                    const size_t at = (size_t(i) * INK_DRAFT_TAPS + t) * n + d;
                    w.add(0.0, (F(out)[at] - want) / std::max(std::fabs(want), 1e-30f));
                    direct.add(want, F(scratch)[at]);
                }
            }
        }
    }
    report("hidden states that waited in a slot (relative)", w, 1.0 / 256.0);
    report("hidden states in scratch", direct, 0.0);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "usage: %s <metallib>\n", argv[0]);
            return 2;
        }
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *e = nil;
        lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&e];
        if (!lib) {
            fprintf(stderr, "cannot load %s\n", argv[1]);
            return 1;
        }
        attention();
        heads();
        convolution();
        waiting();
        printf("%s\n", failures ? "FAILED" : "all drafter kernels agree with the CPU");
        return failures ? 1 : 0;
    }
}
