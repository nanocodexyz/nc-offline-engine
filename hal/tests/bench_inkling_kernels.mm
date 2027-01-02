// GPU time of alternative Inkling kernels on synthetic data, without a model. Cases are interleaved, so slow drifts of the
// machine hit all of them alike.
//   bench_inkling_kernels qwen4.metallib [rounds] [filter] [other.metallib]     the other library's kernels are marked *
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../kernels/inkling_abi.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> libs[2];
static std::mt19937 rng(7);

static id<MTLBuffer> buf(size_t bytes) { return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]; }

static id<MTLComputePipelineState> pso(int which, const std::string &name, int mode = -1) {
    NSError *e = nil;
    MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
    const uint32_t m = static_cast<uint32_t>(std::max(mode, 0));
    [fc setConstantValue:&m type:MTLDataTypeUInt atIndex:0];
    id<MTLFunction> fn = [libs[which] newFunctionWithName:@(name.c_str()) constantValues:fc error:&e];
    id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
    if (!p) {
        fprintf(stderr, "kernel %s: %s\n", name.c_str(), e ? [[e localizedDescription] UTF8String] : "missing");
        exit(1);
    }
    return p;
}

struct Case {
    std::string group, name;
    std::function<void(id<MTLComputeCommandEncoder>)> encode;
    std::vector<double> ms;
};
static std::vector<Case> cases;

static void set(id<MTLComputeCommandEncoder> e, std::initializer_list<id<MTLBuffer>> b) {
    int i = 0;
    for (id<MTLBuffer> x : b) {
        if (x) [e setBuffer:x offset:0 atIndex:i];
        ++i;
    }
}

static void attention(uint32_t mode, uint32_t start, uint32_t M) {
    const uint32_t stride = 1024, total = start + M, n_pages = total / 32 + 1;
    const auto noise = [](size_t bytes, float s) {
        id<MTLBuffer> b = buf(bytes);
        for (size_t i = 0; i < bytes / 4; ++i) static_cast<float *>([b contents])[i] = s * (float(rng() % 2001) / 1000.0f - 1.0f);
        return b;
    };
    const auto halves = [](size_t bytes) {
        id<MTLBuffer> b = buf(bytes);
        for (size_t i = 0; i < bytes / 2; ++i) static_cast<__fp16 *>([b contents])[i] = static_cast<__fp16>((i * 2654435761u >> 16 & 1023) / 512.0f - 1.0f);
        return b;
    };
    id<MTLBuffer> Q = noise(stride * INK_Q_DIM * 4, 1.0f), R = noise(stride * INK_REL_DIM * 4, 1.0f), S = noise(stride * INK_Q_HEADS * 4, 1.0f), G = noise(stride * INK_Q_DIM * 4, 1.0f);
    id<MTLBuffer> rel = noise((INK_EXTENT + 2 * INK_REL_PAD) * INK_REL * 4, 0.5f), out = buf(stride * INK_Q_DIM * 4);
    id<MTLBuffer> lanes = buf(sizeof(InkLane)), rows = buf(stride * sizeof(InkRow)), pages = buf(n_pages * 4);
    id<MTLBuffer> pool = halves(mode == INK_KV_PAGE ? static_cast<size_t>(n_pages) * INK_PAGE_VISIT_BYTES : 64), chunk = halves(stride * 2 * INK_KV_DIM * 2);
    id<MTLBuffer> slot = halves(INK_RING_VISIT_BYTES), po = buf(1024 * INK_Q_DIM * 4), pl = buf(1024 * INK_Q_HEADS * 4);
    for (uint32_t m = 0; m < M; ++m) static_cast<InkRow *>([rows contents])[m] = InkRow{0, m, start + m, 1.0f};
    for (uint32_t i = 0; i < n_pages; ++i) static_cast<uint32_t *>([pages contents])[i] = i;
    *static_cast<InkLane *>([lanes contents]) = InkLane{[slot gpuAddress], 0, M, start, M, 0, 0};
    InkVisitParams p{};
    p.M = M;
    p.n_lanes = p.n_kv_visits = 1;
    p.stride_rows = stride;
    p.kv_mode = mode;
    p.scale = 2.0f;
    p.clip = 22.6f;
    const std::string group = (mode == INK_KV_PAGE ? "full attention, " : "sliding attention, ") + std::to_string(M) + " rows at " + std::to_string(start);
    const auto add = [&](int which, const std::string &kernel, MTLSize grid, int threads, uint32_t splits) {
        id<MTLComputePipelineState> s = pso(which, kernel, static_cast<int>(mode)), red = pso(0, "ink_attn_reduce");
        InkVisitParams q = p;
        q.n_split = splits;
        cases.push_back({group, kernel + (which ? " *" : "") + ", " + std::to_string(splits) + " splits", [=](id<MTLComputeCommandEncoder> e) {
            set(e, {Q, R, S, rel, lanes, rows, pages, pool, chunk, nil, po, pl, G, out});
            [e useResource:slot usage:MTLResourceUsageRead];
            [e setBytes:&q length:sizeof(q) atIndex:9];
            [e setComputePipelineState:s];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            if (splits > 1) {
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                set(e, {po, pl, G, out});
                [e setBytes:&q length:sizeof(q) atIndex:4];
                [e setComputePipelineState:red];
                [e dispatchThreadgroups:MTLSizeMake(INK_Q_HEADS, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }, {}});
    };
    const std::vector<uint32_t> splits = M > 16 ? std::vector<uint32_t>{1} : std::vector<uint32_t>{2, 4, 8, 16};
    for (uint32_t n : splits) {
        add(0, "ink_attn_block", MTLSizeMake(INK_Q_HEADS, (M + 7) / 8, n), 32, n);
        for (const char *t : {"3x2x32", "1x4x16"}) {
            const uint32_t heads = static_cast<uint32_t>(t[0] - '0'), groups = static_cast<uint32_t>(t[2] - '0');
            if (M > 8 || groups == 1) add(0, std::string("ink_attn_tile_") + t, MTLSizeMake(INK_Q_HEADS / heads, (M + 8 * groups - 1) / (8 * groups), n), 32 * heads * groups, n);
        }
        if (M <= 8) add(0, "ink_attn_row", MTLSizeMake(INK_KV_HEADS, n, M), 128, n);
    }
    if (libs[1] && M > 16) add(1, "ink_attn_block", MTLSizeMake(INK_Q_HEADS, (M + 7) / 8, 1), 32, 1);
}

// The experts of a prompt chunk: as many tiles as real text makes (1024 rows: 570 groups of 16 routes, 320 tiles of 32).
static void expert_tiles(uint32_t M) {
    const uint32_t n_exp = 24; // enough weights to leave the caches
    const size_t up = static_cast<size_t>(2) * INK_FFN * INK_HIDDEN / 32 * 18;
    id<MTLBuffer> W = buf(n_exp * up), X = buf(M * INK_HIDDEN * 4), inter = buf(static_cast<size_t>(M) * INK_TOP_K * INK_FFN * 4), ro = buf(static_cast<size_t>(M) * INK_TOP_K * INK_HIDDEN * 4);
    auto *w = static_cast<uint32_t *>([W contents]);
    for (size_t i = 0; i < [W length] / 4; ++i) w[i] = static_cast<uint32_t>(i * 2654435761u);
    for (size_t i = 0; i < [W length] / 18; ++i) reinterpret_cast<__fp16 *>(static_cast<uint8_t *>([W contents]) + i * 18)[0] = 0.001f;
    for (size_t i = 0; i < [X length] / 4; ++i) static_cast<float *>([X contents])[i] = float(rng() % 2001) / 1000.0f - 1.0f;
    std::vector<uint32_t> ids(M * INK_TOP_K), count(INK_EXPERTS);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> lean(INK_EXPERTS);
    for (float &x : lean) x = std::exp(g(rng));
    std::discrete_distribution<uint32_t> pick(lean.begin(), lean.end());
    for (uint32_t &e : ids) ++count[e = pick(rng)];
    for (uint32_t rows : {32u, 64u}) {
        struct Route { uint32_t row, rank; float weight; };
        struct Tile { uint32_t eid, s0, cnt; };
        std::vector<Route> list;
        std::vector<Tile> tiles;
        for (uint32_t e = 0; e < INK_EXPERTS; ++e) {
            for (uint32_t k = 0; k < count[e]; k += rows) tiles.push_back({e % n_exp, static_cast<uint32_t>(list.size()) + k, std::min(rows, count[e] - k)});
            for (uint32_t i = 0; i < ids.size(); ++i) if (ids[i] == e) list.push_back({i / INK_TOP_K, i % INK_TOP_K, 1.0f});
        }
        id<MTLBuffer> rt = [dev newBufferWithBytes:list.data() length:list.size() * 12 options:0], tl = [dev newBufferWithBytes:tiles.data() length:tiles.size() * 12 options:0];
        InkMoeParams p{M, M * INK_TOP_K, 8.0f, 4.0f, 25.0f, 0, 0, rows};
        const NSUInteger n = tiles.size();
        const std::string name = std::to_string(rows) + " rows, " + std::to_string(n) + " tiles";
        id<MTLComputePipelineState> a = pso(0, "ink_tile_gate_up_iq4_" + std::to_string(rows)), d = pso(0, "ink_tile_down_iq4_" + std::to_string(rows));
        cases.push_back({"gate and up, prompt of " + std::to_string(M), name, [=](id<MTLComputeCommandEncoder> e) {
            set(e, {W, X, rt, tl, inter});
            [e setBytes:&p length:sizeof(p) atIndex:5];
            [e setComputePipelineState:a];
            [e dispatchThreadgroups:MTLSizeMake(INK_FFN / 32, n, 1) threadsPerThreadgroup:MTLSizeMake(4 * rows, 1, 1)];
        }, {}});
        cases.push_back({"down, prompt of " + std::to_string(M), name, [=](id<MTLComputeCommandEncoder> e) {
            set(e, {W, inter, rt, tl, ro});
            [e setComputePipelineState:d];
            [e dispatchThreadgroups:MTLSizeMake(INK_HIDDEN / 64, n, 1) threadsPerThreadgroup:MTLSizeMake(4 * rows, 1, 1)];
        }, {}});
        if (rows == 32 && libs[1]) {
            id<MTLComputePipelineState> a1 = pso(1, "ink_tile_gate_up_iq4"), d1 = pso(1, "ink_tile_down_iq4");
            cases.push_back({"gate and up, prompt of " + std::to_string(M), name + " *", [=](id<MTLComputeCommandEncoder> e) {
                set(e, {W, X, rt, tl, inter});
                [e setBytes:&p length:sizeof(p) atIndex:5];
                [e setComputePipelineState:a1];
                [e dispatchThreadgroups:MTLSizeMake(INK_FFN / 32, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }, {}});
            cases.push_back({"down, prompt of " + std::to_string(M), name + " *", [=](id<MTLComputeCommandEncoder> e) {
                set(e, {W, inter, rt, tl, ro});
                [e setComputePipelineState:d1];
                [e dispatchThreadgroups:MTLSizeMake(INK_HIDDEN / 64, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }, {}});
        }
    }
}

// The experts of a drafted step, with as many distinct experts as real text makes, by kernel shape.
static void expert_steps(uint32_t M, uint32_t distinct) {
    const size_t up = static_cast<size_t>(2) * INK_FFN * INK_HIDDEN / 32 * 18;
    id<MTLBuffer> W = buf(distinct * up), X = buf(M * INK_HIDDEN * 4), inter = buf(static_cast<size_t>(M) * INK_TOP_K * INK_FFN * 4), ro = buf(static_cast<size_t>(M) * INK_TOP_K * INK_HIDDEN * 4), rw = buf(M * INK_TOP_K * 4);
    auto *w = static_cast<uint32_t *>([W contents]);
    for (size_t i = 0; i < [W length] / 4; ++i) w[i] = static_cast<uint32_t>(i * 2654435761u);
    for (size_t i = 0; i < [W length] / 18; ++i) reinterpret_cast<__fp16 *>(static_cast<uint8_t *>([W contents]) + i * 18)[0] = 0.001f;
    for (size_t i = 0; i < [X length] / 4; ++i) static_cast<float *>([X contents])[i] = float(rng() % 2001) / 1000.0f - 1.0f;
    // Every expert once, the other routes to the first few experts more often than to the rest
    std::vector<std::vector<uint32_t>> of(distinct);
    for (uint32_t i = 0; i < M * INK_TOP_K; ++i) {
        uint32_t e = i;
        while (e >= distinct || of[e].size() >= M) e = std::min(rng() % distinct, rng() % distinct);
        of[e].push_back(i);
    }
    struct Few { uint32_t eid, cnt, route[INK_FEW]; };
    struct Route { uint32_t row, rank; float weight; };
    struct Tile { uint32_t eid, s0, cnt; };
    std::vector<Few> few;
    std::vector<Route> list;
    std::vector<Tile> tiles;
    for (uint32_t e = 0; e < distinct; ++e) {
        tiles.push_back({e, static_cast<uint32_t>(list.size()), static_cast<uint32_t>(of[e].size())});
        for (size_t k = 0; k < of[e].size(); ++k) {
            if (k % INK_FEW == 0) few.push_back({e, 0, {}});
            few.back().route[few.back().cnt++] = of[e][k];
            list.push_back({of[e][k] / INK_TOP_K, of[e][k] % INK_TOP_K, 1.0f});
        }
    }
    id<MTLBuffer> fw = [dev newBufferWithBytes:few.data() length:few.size() * sizeof(Few) options:0], rt = [dev newBufferWithBytes:list.data() length:list.size() * 12 options:0], tl = [dev newBufferWithBytes:tiles.data() length:tiles.size() * 12 options:0];
    InkMoeParams p{M, M * INK_TOP_K, 8.0f, 4.0f, 25.0f, 0, 0, 32};
    const std::string of_rows = ", " + std::to_string(M) + " rows with " + std::to_string(distinct) + " experts";
    const auto add = [&](const char *what, const std::string &kernel, NSUInteger x, NSUInteger y, bool is_up, bool mma) {
        id<MTLComputePipelineState> s = pso(0, kernel);
        cases.push_back({what + of_rows, kernel, [=](id<MTLComputeCommandEncoder> e) {
            if (mma) set(e, {W, is_up ? X : inter, rt, tl, is_up ? inter : ro});
            else if (is_up) set(e, {W, X, fw, inter});
            else set(e, {W, inter, fw, rw, ro});
            if (is_up) [e setBytes:&p length:sizeof(p) atIndex:mma ? 5 : 4];
            [e setComputePipelineState:s];
            [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, {}});
    };
    for (uint32_t r : {1u, 2u, 4u}) {
        add("step gate and up", "ink_few_gate_up_iq4_" + std::to_string(r), INK_FFN / (8 * r), few.size(), true, false);
        add("step down", "ink_few_down_iq4_" + std::to_string(r), INK_HIDDEN / (16 * r), few.size(), false, false);
    }
    add("step gate and up", "ink_tile_gate_up_iq4_32", INK_FFN / 32, tiles.size(), true, true);
    add("step down", "ink_tile_down_iq4_32", INK_HIDDEN / 64, tiles.size(), false, true);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        const int rounds = argc > 2 ? std::atoi(argv[2]) : 9;
        const std::string filter = argc > 3 ? argv[3] : "";
        for (int i = 0; i < 2; ++i) {
            const int at = i ? 4 : 1;
            if (argc > at) libs[i] = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[at])] error:nil];
        }
        if (filter.empty() || filter == "attention") {
            for (uint32_t M : {2u, 4u, 8u, 1024u}) attention(INK_KV_CHUNK, 2000, M);
            for (uint32_t start : {2000u, 15000u}) for (uint32_t M : {2u, 4u, 8u, 1024u}) attention(INK_KV_PAGE, start, M);
        }
        if (filter.empty() || filter == "experts") expert_tiles(1024);
        if (filter.empty() || filter == "steps") {
            expert_steps(2, 13);
            expert_steps(4, 20);
            expert_steps(8, 30);
            expert_steps(15, 42);
        }
        std::stable_sort(cases.begin(), cases.end(), [](const Case &a, const Case &b) { return a.group < b.group; });
        for (int r = 0; r < rounds; ++r) {
            for (Case &c : cases) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                // The first run fills the caches. The timed ones repeat, so that the fixed cost of a command buffer does not
                // hide small cases.
                c.encode(e);
                [e endEncoding];
                [cb commit];
                cb = [queue commandBuffer];
                e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (int k = 0; k < 4; ++k) {
                    c.encode(e);
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] == MTLCommandBufferStatusError) {
                    fprintf(stderr, "%s: %s\n", c.name.c_str(), [[[cb error] localizedDescription] UTF8String]);
                    return 1;
                }
                if (r > 0) c.ms.push_back(([cb GPUEndTime] - [cb GPUStartTime]) * 250.0);
            }
        }
        std::string group;
        for (Case &c : cases) {
            if (c.group != group) printf("%s\n", (group = c.group).c_str());
            std::sort(c.ms.begin(), c.ms.end());
            printf("  %8.3f ms (least %.3f)  %s\n", c.ms[c.ms.size() / 2], c.ms[0], c.name.c_str());
        }
    }
    return 0;
}
