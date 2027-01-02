// The drafter's kernels against plain CPU code on random numbers. Needs a GPU, no model:
//   test_draft_kernels <metallib> [time]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr uint32_t W = Q4_DFLASH_WINDOW, D = Q4_DFLASH_HEAD_DIM, kHeads = Q4_DFLASH_Q_HEADS, kKv = Q4_DFLASH_KV_HEADS;

uint16_t to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

float from_bf16(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

} // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "usage: %s <metallib>\n", argv[0]);
            return 2;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        const auto pipeline = [&](NSString *name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:&error] : nil;
        };
        id<MTLComputePipelineState> split = pipeline(@"draft_attention_split"), reduce = pipeline(@"draft_attention_reduce");
        if (!split || !reduce) {
            fprintf(stderr, "kernels missing: %s\n", error ? [[error localizedDescription] UTF8String] : "?");
            return 1;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        const auto buffer = [&](size_t bytes) { return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]; };
        constexpr uint32_t kSlots = 2, kRows = 8, kMostSplits = 12;
        const size_t ring_values = size_t(kSlots) * Q4_DFLASH_LAYERS * W * kKv * D;
        id<MTLBuffer> q = buffer(kRows * 2048 * 4), k = buffer(kRows * 256 * 4), v = buffer(kRows * 256 * 4),
                      rk = buffer(ring_values * 2), rv = buffer(ring_values * 2), so = buffer(size_t(kMostSplits) * 128 * 128 * 4),
                      sm = buffer(kMostSplits * 128 * 8), out = buffer(kRows * 2048 * 4);
        std::mt19937 rng(7);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        const auto fill = [&](id<MTLBuffer> b) {
            float *p = static_cast<float *>([b contents]);
            for (size_t i = 0; i < [b length] / 4; ++i) p[i] = normal(rng);
        };
        fill(q), fill(k), fill(v);
        for (id<MTLBuffer> b : {rk, rv}) {
            uint16_t *p = static_cast<uint16_t *>([b contents]);
            for (size_t i = 0; i < ring_values; ++i) p[i] = to_bf16(normal(rng));
        }
        bool failed = false;
        const std::vector<float> flat(static_cast<const float *>([q contents]), static_cast<const float *>([q contents]) + kRows * 2048);
        for (uint32_t ctx : {0u, 5u, 31u, 300u, 400u, 700u, 1500u, 2040u, 2046u, 2047u, 2048u, 5000u, 13350u}) {
            for (const auto [rows, sharp] : {std::pair(2u, 1.0f), std::pair(5u, 6.0f), std::pair(8u, 1.0f), std::pair(8u, 12.0f)}) {
                // Sharp queries put nearly all weight on one token, which any split may hold.
                for (size_t i = 0; i < flat.size(); ++i) static_cast<float *>([q contents])[i] = flat[i] * sharp;
                Q4DFlashParams p{};
                p.slot_id = 1, p.layer_idx = 3, p.n_rows = rows, p.start_pos = ctx, p.context_len = ctx;
                p.attn_scale = 1.0f / std::sqrt(float(D));
                const uint32_t tokens = std::min(ctx, W - 1u) + rows;
                const uint32_t splits = std::min(kMostSplits, (tokens + 31u) / 32u);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:split];
                NSUInteger at = 0;
                for (id<MTLBuffer> b : {q, k, v, rk, rv, so, sm}) [enc setBuffer:b offset:0 atIndex:at++];
                [enc setBytes:&p length:sizeof(p) atIndex:7];
                [enc setBytes:&splits length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(4, splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:reduce];
                [enc setBuffer:so offset:0 atIndex:0];
                [enc setBuffer:sm offset:0 atIndex:1];
                [enc setBuffer:out offset:0 atIndex:2];
                [enc setBytes:&splits length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(kHeads, rows, 1) threadsPerThreadgroup:MTLSizeMake(D, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                const float *Q = static_cast<const float *>([q contents]), *K = static_cast<const float *>([k contents]),
                            *V = static_cast<const float *>([v contents]), *O = static_cast<const float *>([out contents]);
                const size_t base = (size_t(p.slot_id) * Q4_DFLASH_LAYERS + p.layer_idx) * W * kKv * D;
                const uint16_t *RK = static_cast<const uint16_t *>([rk contents]) + base, *RV = static_cast<const uint16_t *>([rv contents]) + base;
                double worst = 0.0;
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t h = 0; h < kHeads; ++h) {
                        const float *qr = Q + size_t(r) * 2048 + h * D;
                        // The kernel multiplies fp16 numbers. That rounding grows with the scores, so that sharp ones are
                        // compared with the same sums over rounded numbers.
                        const auto as_kernel = [sharp = sharp](float x) { return sharp > 1.0f ? float(__fp16(x)) : x; };
                        const uint32_t kv = h / 8, pos = ctx + r, from = pos >= W - 1u ? pos - (W - 1u) : 0u;
                        std::vector<double> sum(D, 0.0), score;
                        double top = -1e300, weight = 0.0;
                        const auto key = [&](uint32_t t, uint32_t d) {
                            return t < ctx ? from_bf16(RK[(size_t(t % W) * kKv + kv) * D + d]) : as_kernel(K[size_t(t - ctx) * 256 + kv * D + d]);
                        };
                        const auto value = [&](uint32_t t, uint32_t d) {
                            return t < ctx ? from_bf16(RV[(size_t(t % W) * kKv + kv) * D + d]) : as_kernel(V[size_t(t - ctx) * 256 + kv * D + d]);
                        };
                        for (uint32_t t = from; t <= pos; ++t) {
                            double s = 0.0;
                            for (uint32_t d = 0; d < D; ++d) s += double(as_kernel(qr[d])) * key(t, d);
                            score.push_back(s * p.attn_scale);
                            top = std::max(top, score.back());
                        }
                        for (uint32_t t = from; t <= pos; ++t) {
                            const double w = std::exp(score[t - from] - top);
                            weight += w;
                            for (uint32_t d = 0; d < D; ++d) sum[d] += w * value(t, d);
                        }
                        for (uint32_t d = 0; d < D; ++d) worst = std::max(worst, std::fabs(sum[d] / weight - O[size_t(r) * 2048 + h * D + d]));
                    }
                }
                const bool ok = worst < 4e-3;
                failed = failed || !ok;
                printf("%s window attention, %u tokens before %u rows, queries x%.0f, %u splits: off by %.1e at most\n", ok ? "ok  " : "FAIL", ctx, rows, double(sharp), splits, worst);
            }
        }
        // What the kernels take, with "time" after the library: five layers of a draft, the kernel for one head a threadgroup
        // against this one by its splits.
        if (argc > 2 && !failed) {
            id<MTLComputePipelineState> whole = pipeline(@"dflash_sliding_gqa");
            for (uint32_t ctx : {100u, 600u, 2047u, 13000u}) {
                for (uint32_t most : {0u, 1u, 4u, 8u, 12u}) {
                    if (!most && !whole) continue;
                    Q4DFlashParams p{};
                    p.slot_id = 1, p.n_rows = kRows, p.start_pos = ctx, p.context_len = ctx;
                    p.attn_scale = 1.0f / std::sqrt(float(D));
                    const uint32_t splits = std::min(most, (std::min(ctx, W - 1u) + kRows + 31u) / 32u);
                    std::vector<double> ms;
                    for (uint32_t run = 0; run < 30u; ++run) {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (p.layer_idx = 0; p.layer_idx < Q4_DFLASH_LAYERS; ++p.layer_idx) {
                            NSUInteger at = 0;
                            [enc setComputePipelineState:most ? split : whole];
                            for (id<MTLBuffer> b : {q, k, v, rk, rv}) [enc setBuffer:b offset:0 atIndex:at++];
                            if (!most) {
                                [enc setBuffer:out offset:0 atIndex:5];
                                [enc setBytes:&p length:sizeof(p) atIndex:6];
                                [enc dispatchThreadgroups:MTLSizeMake(kHeads, kRows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                continue;
                            }
                            [enc setBuffer:so offset:0 atIndex:5];
                            [enc setBuffer:sm offset:0 atIndex:6];
                            [enc setBytes:&p length:sizeof(p) atIndex:7];
                            [enc setBytes:&splits length:4 atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(4, splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc setComputePipelineState:reduce];
                            [enc setBuffer:so offset:0 atIndex:0];
                            [enc setBuffer:sm offset:0 atIndex:1];
                            [enc setBuffer:out offset:0 atIndex:2];
                            [enc setBytes:&splits length:4 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(kHeads, kRows, 1) threadsPerThreadgroup:MTLSizeMake(D, 1, 1)];
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        ms.push_back(([cb GPUEndTime] - [cb GPUStartTime]) * 1e3);
                    }
                    std::sort(ms.begin(), ms.end());
                    if (most) printf("%5u tokens, %2u splits: %.2f ms\n", ctx, splits, ms[ms.size() / 2]);
                    else printf("%5u tokens, a head a threadgroup: %.2f ms\n", ctx, ms[ms.size() / 2]);
                }
            }
        }
        return failed;
    }
}
