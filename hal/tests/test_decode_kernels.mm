// Unit tests for batched-decode Metal kernels (no model required).
// Verifies Split-K Q8_0/F32 MMA, HC down/up, MoE shared MMA, MoE routed bucketed IQ4_SOA32
// (cnt=1,2,3,4,5 and indirect grid), GDN uint4 BF16 recurrence, and batched DFlash KV store
// against exact CPU reference implementations.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "qwen4_abi.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool cond, const char *name, double err = 0.0, double tol = 0.0) {
    if (!cond) {
        ++g_fail;
        printf("FAIL %-42s (max_err=%.6g tol=%.6g)\n", name, err, tol);
    } else {
        printf("ok   %-42s (max_err=%.6g)\n", name, err);
    }
}

uint16_t f32_to_f16(float x) {
    __fp16 h = (__fp16)x;
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}
float f16_to_f32(uint16_t u) {
    __fp16 h = 0;
    std::memcpy(&h, &u, 2);
    return float(h);
}
uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}
float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0;
    std::memcpy(&f, &u, 4);
    return f;
}
float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplus(float x) { return std::max(x, 0.0f) + std::log(1.0f + std::exp(-std::fabs(x))); }

struct BlockQ8 { uint16_t d; int8_t qs[32]; };
static_assert(sizeof(BlockQ8) == 34, "BlockQ8 size");

struct SortedRoute { uint32_t row, rank; float weight; };

static const int8_t kIQ4[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

void fill_q8(std::mt19937 &rng, std::vector<BlockQ8> &W, uint32_t N, uint32_t K, std::vector<float> &W_ref) {
    uint32_t nb = K / 32u;
    W.resize(size_t(N) * nb);
    W_ref.resize(size_t(N) * K);
    std::uniform_real_distribution<float> ddist(0.002f, 0.012f);
    std::uniform_int_distribution<int> qdist(-60, 60);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t b = 0; b < nb; ++b) {
            uint16_t dh = f32_to_f16(ddist(rng));
            float df = f16_to_f32(dh);
            W[size_t(n) * nb + b].d = dh;
            for (uint32_t i = 0; i < 32u; ++i) {
                int8_t q = int8_t(qdist(rng));
                W[size_t(n) * nb + b].qs[i] = q;
                W_ref[size_t(n) * K + b * 32u + i] = df * float(q);
            }
        }
    }
}

void fill_f32(std::mt19937 &rng, std::vector<float> &v, size_t n, float scale = 0.25f) {
    v.resize(n);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
}

id<MTLComputePipelineState> load_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
    if (!fn) { fprintf(stderr, "missing kernel: %s\n", name); exit(1); }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "pso error %s: %s\n", name, err.localizedDescription.UTF8String); exit(1); }
    return pso;
}

id<MTLBuffer> make_buf(id<MTLDevice> dev, const void *data, size_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (data) std::memcpy(b.contents, data, bytes);
    else std::memset(b.contents, 0, bytes);
    return b;
}

void run_cb(id<MTLCommandQueue> q, void (^fn)(id<MTLComputeCommandEncoder>)) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        fn(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "Metal CB failed: %s\n", cb.error.localizedDescription.UTF8String);
            exit(1);
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char *ml = (argc > 1) ? argv[1] : "build/qwen4.metallib";
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(ml)] error:&err];
        if (!lib) { fprintf(stderr, "load %s failed: %s\n", ml, err.localizedDescription.UTF8String); return 1; }

        std::mt19937 rng(20261229u);

        // 1. Test gemm_q8_0_m8_mma_splitk_bn16 + hc_down_splitk_reduce_silu (M=7, N=260, K=8192, sk=16)
        {
            const uint32_t M = 7, N = 260, K = 8192, sk = 16;
            std::vector<BlockQ8> W; std::vector<float> Wf, X;
            fill_q8(rng, W, N, K, Wf);
            fill_f32(rng, X, M * K, 0.05f);
            auto bW = make_buf(dev, W.data(), W.size() * sizeof(BlockQ8));
            auto bX = make_buf(dev, X.data(), X.size() * 4);
            auto bP = make_buf(dev, nullptr, sk * M * N * 4);
            auto bLow = make_buf(dev, nullptr, M * N * 4);
            auto bWt = make_buf(dev, nullptr, M * 4 * 4);
            Q4MatmulParams p{M, N, K, N, 0, K, 0, 0};
            auto p1 = load_pso(dev, lib, "gemm_q8_0_m8_mma_splitk_bn16");
            auto p2 = load_pso(dev, lib, "hc_down_splitk_reduce_silu");
            run_cb(q, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:p1];
                [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1];
                [enc setBuffer:bP offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc setBytes:&sk length:sizeof(sk) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15)/16, sk, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p2];
                [enc setBuffer:bP offset:0 atIndex:0]; [enc setBuffer:bLow offset:0 atIndex:1];
                [enc setBuffer:bWt offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc setBytes:&sk length:sizeof(sk) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            const float *gotL = (const float *)bLow.contents;
            const float *gotW = (const float *)bWt.contents;
            double max_e = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += double(X[m * K + k]) * double(Wf[size_t(n) * K + k]);
                    float ref = (n < 256u) ? silu(float(acc) * 0.25f) : (2.0f * sigmoid(float(acc) * 0.25f));
                    float got = (n < 256u) ? gotL[m * N + n] : gotW[m * 4u + (n - 256u)];
                    max_e = std::max(max_e, std::fabs(double(ref - got)));
                }
            }
            check(max_e < 1e-2, "hc_down_splitk_bn16 (M=7,N=260,K=8192)", max_e, 1e-2);
        }

        // 2. Test gemm_q8_0_m8_mma_splitk_bn32 + gemm_splitk_reduce (M=5, N=2048, K=4096, sk=2)
        {
            const uint32_t M = 5, N = 2048, K = 4096, sk = 2;
            std::vector<BlockQ8> W; std::vector<float> Wf, X;
            fill_q8(rng, W, N, K, Wf);
            fill_f32(rng, X, M * K, 0.05f);
            auto bW = make_buf(dev, W.data(), W.size() * sizeof(BlockQ8));
            auto bX = make_buf(dev, X.data(), X.size() * 4);
            auto bP = make_buf(dev, nullptr, sk * M * N * 4);
            auto bY = make_buf(dev, nullptr, M * N * 4);
            Q4MatmulParams p{M, N, K, N, 0, K, 0, 0};
            auto p1 = load_pso(dev, lib, "gemm_q8_0_m8_mma_splitk_bn32");
            auto p2 = load_pso(dev, lib, "gemm_splitk_reduce");
            run_cb(q, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:p1];
                [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1];
                [enc setBuffer:bP offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc setBytes:&sk length:sizeof(sk) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N/32, sk, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p2];
                [enc setBuffer:bP offset:0 atIndex:0]; [enc setBuffer:bY offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2]; [enc setBytes:&sk length:sizeof(sk) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 255)/256, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            });
            const float *gotY = (const float *)bY.contents;
            double max_e = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; n += 17) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += double(X[m * K + k]) * double(Wf[size_t(n) * K + k]);
                    max_e = std::max(max_e, std::fabs(acc - double(gotY[m * N + n])));
                }
            }
            check(max_e < 2e-2, "gemm_q8_0_splitk_bn32 (M=5,N=2048,K=4096)", max_e, 2e-2);
        }

        // 3. Test hc_up_mix_q8_0_mma (BN=16, BK=128, M=6, hidden=2048)
        {
            const uint32_t M = 6, H = 2048, S = 4, R = 256, low_stride = 260;
            std::vector<BlockQ8> W; std::vector<float> Wf, Low, Norm;
            fill_q8(rng, W, S * H, R, Wf);
            fill_f32(rng, Low, M * low_stride, 0.2f);
            fill_f32(rng, Norm, M * S * H, 0.5f);
            auto bW = make_buf(dev, W.data(), W.size() * sizeof(BlockQ8));
            auto bL = make_buf(dev, Low.data(), Low.size() * 4);
            auto bN = make_buf(dev, Norm.data(), Norm.size() * 4);
            auto bO = make_buf(dev, nullptr, M * H * 4);
            Q4HcParams hp{M, H, S, R, 0, 1, 0, 0, 1e-6f, 0};
            auto pso = load_pso(dev, lib, "hc_up_mix_q8_0_mma");
            run_cb(q, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bL offset:0 atIndex:1];
                [enc setBuffer:bN offset:0 atIndex:2]; [enc setBuffer:bO offset:0 atIndex:3];
                [enc setBytes:&hp length:sizeof(hp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H/16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            const float *got = (const float *)bO.contents;
            double max_e = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t d = 0; d < H; d += 13) {
                    float o = 0.0f;
                    for (uint32_t s = 0; s < S; ++s) {
                        double g = 0.0;
                        for (uint32_t k = 0; k < R; ++k)
                            g += double(Low[m * low_stride + k]) * double(Wf[size_t(s * H + d) * R + k]);
                        o += Norm[m * (S * H) + s * H + d] * sigmoid(float(g));
                    }
                    max_e = std::max(max_e, std::fabs(double(o * 0.25f - got[m * H + d])));
                }
            }
            check(max_e < 5e-3, "hc_up_mix_q8_0_mma BN=16 BK=128 (M=6)", max_e, 5e-3);
        }

        // 4. Test moe_shared_gate_up_q8_0_mma_splitk + swiglu_reduce + down_add_q8_0_mma_m8 (M=8)
        {
            const uint32_t M = 8, H = 2048, F = 512, sk = 4;
            std::vector<BlockQ8> Wg, Wu, Wd; std::vector<float> Wgf, Wuf, Wdf, X, Gate, Branch;
            fill_q8(rng, Wg, F, H, Wgf);
            fill_q8(rng, Wu, F, H, Wuf);
            fill_q8(rng, Wd, H, F, Wdf);
            fill_f32(rng, X, M * H, 0.08f);
            fill_f32(rng, Gate, M, 0.8f);
            fill_f32(rng, Branch, M * H, 0.3f);
            std::vector<float> BranchRef = Branch;

            auto bWg = make_buf(dev, Wg.data(), Wg.size() * sizeof(BlockQ8));
            auto bWu = make_buf(dev, Wu.data(), Wu.size() * sizeof(BlockQ8));
            auto bWd = make_buf(dev, Wd.data(), Wd.size() * sizeof(BlockQ8));
            auto bX = make_buf(dev, X.data(), X.size() * 4);
            auto bP = make_buf(dev, nullptr, 2 * sk * M * F * 4);
            auto bI = make_buf(dev, nullptr, M * F * 4);
            auto bG = make_buf(dev, Gate.data(), Gate.size() * 4);
            auto bB = make_buf(dev, Branch.data(), Branch.size() * 4);
            Q4MoeParams mp{M, H, F, 256, 8, 0, 0, 0};

            auto p_gu = load_pso(dev, lib, "moe_shared_gate_up_q8_0_mma_splitk");
            auto p_rd = load_pso(dev, lib, "moe_shared_swiglu_reduce");
            auto p_dn = load_pso(dev, lib, "moe_shared_down_add_q8_0_mma_m8");
            run_cb(q, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:p_gu];
                [enc setBuffer:bWg offset:0 atIndex:0]; [enc setBuffer:bWu offset:0 atIndex:1];
                [enc setBuffer:bX offset:0 atIndex:2]; [enc setBuffer:bP offset:0 atIndex:3];
                [enc setBytes:&mp length:sizeof(mp) atIndex:4]; [enc setBytes:&sk length:sizeof(sk) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(F/16, sk, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p_rd];
                [enc setBuffer:bP offset:0 atIndex:0]; [enc setBuffer:bI offset:0 atIndex:1];
                [enc setBytes:&mp length:sizeof(mp) atIndex:2]; [enc setBytes:&sk length:sizeof(sk) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:p_dn];
                [enc setBuffer:bWd offset:0 atIndex:0]; [enc setBuffer:bI offset:0 atIndex:1];
                [enc setBuffer:bG offset:0 atIndex:2]; [enc setBuffer:bB offset:0 atIndex:3];
                [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H/32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            const float *gotB = (const float *)bB.contents;
            std::vector<float> inter(M * F);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t f = 0; f < F; ++f) {
                    double g = 0, u = 0;
                    for (uint32_t k = 0; k < H; ++k) {
                        g += double(X[m * H + k]) * double(Wgf[size_t(f) * H + k]);
                        u += double(X[m * H + k]) * double(Wuf[size_t(f) * H + k]);
                    }
                    inter[m * F + f] = silu(float(g)) * float(u);
                }
            double max_e = 0.0;
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t h = 0; h < H; h += 19) {
                    double d = 0;
                    for (uint32_t f = 0; f < F; ++f) d += double(inter[m * F + f]) * double(Wdf[size_t(h) * F + f]);
                    float ref = BranchRef[m * H + h] + float(d) * Gate[m];
                    max_e = std::max(max_e, std::fabs(double(ref - gotB[m * H + h])));
                }
            check(max_e < 2e-2, "moe_shared_mma_splitk+down_add (M=8)", max_e, 2e-2);
        }

        // 5. Test gemm_q8_0_m8_mma_splitk_bn16 + gemm_splitk_reduce (M=4, N=512, K=2048, sk=4)
        {
            const uint32_t M = 4, N = 512, K = 2048, sk = 4;
            std::vector<BlockQ8> W; std::vector<float> Wf, X;
            fill_q8(rng, W, N, K, Wf);
            fill_f32(rng, X, M * K, 0.08f);
            auto bW = make_buf(dev, W.data(), W.size() * sizeof(BlockQ8));
            auto bX = make_buf(dev, X.data(), X.size() * 4);
            auto bP = make_buf(dev, nullptr, sk * M * N * 4);
            auto bY = make_buf(dev, nullptr, M * N * 4);
            Q4MatmulParams p{M, N, K, N, 0, K, 0, 0};
            auto p1 = load_pso(dev, lib, "gemm_q8_0_m8_mma_splitk_bn16");
            auto p2 = load_pso(dev, lib, "gemm_splitk_reduce");
            run_cb(q, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:p1];
                [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1];
                [enc setBuffer:bP offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc setBytes:&sk length:sizeof(sk) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N/16, sk, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p2];
                [enc setBuffer:bP offset:0 atIndex:0]; [enc setBuffer:bY offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2]; [enc setBytes:&sk length:sizeof(sk) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 255)/256, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            });
            const float *gotY = (const float *)bY.contents;
            double max_e = 0.0;
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t n = 0; n < N; n += 7) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += double(X[m * K + k]) * double(Wf[size_t(n) * K + k]);
                    max_e = std::max(max_e, std::fabs(acc - double(gotY[m * N + n])));
                }
            check(max_e < 1e-2, "gemm_q8_0_splitk_bn16 (M=4,N=512,K=2048)", max_e, 1e-2);
        }

        // 6. Test moe_bucket_sort_compact + moe_batch_gate_up_iq4_soa32 (pad0=512/32, cnt=1,2,3,5!)
        {
            const uint32_t M = 8, H = 2048, F = 512, E = 16, K_top = 8;
            const uint32_t nsb = H / 32u;
            std::vector<uint32_t> gd(size_t(E) * F * nsb * 4u);
            std::vector<uint16_t> gs(size_t(E) * F * nsb);
            std::vector<uint32_t> ud(size_t(E) * F * nsb * 4u);
            std::vector<uint16_t> us(size_t(E) * F * nsb);
            std::uniform_int_distribution<uint32_t> u32d(0, 0xFFFFFFFFu);
            for (auto &v : gd) v = u32d(rng);
            for (auto &v : ud) v = u32d(rng);
            for (auto &v : gs) v = f32_to_f16(0.004f);
            for (auto &v : us) v = f32_to_f16(0.003f);
            std::vector<float> X; fill_f32(rng, X, M * H, 0.1f);
            // Force expert counts 1, 2, 3, 5 across rows!
            std::vector<uint32_t> eids(M * K_top);
            std::vector<float> ewts(M * K_top, 0.125f);
            for (uint32_t m = 0; m < M; ++m) {
                eids[m * 8 + 0] = (m < 5) ? 0u : (8u + m); // eid 0 has cnt=5, max eid=15 < E=16!
                eids[m * 8 + 1] = (m < 3) ? 1u : (10u + (m % 3)); // eid 1 has cnt=3!
                eids[m * 8 + 2] = (m < 2) ? 2u : 3u; // eid 2 has cnt=2, eid 3 has cnt=6!
                eids[m * 8 + 3] = 4u + (m % 8); // cnt=1 each
                for (uint32_t k = 4; k < 8; ++k) eids[m * 8 + k] = (m + k) % E;
            }
            auto bGd = make_buf(dev, gd.data(), gd.size() * 4);
            auto bGs = make_buf(dev, gs.data(), gs.size() * 2);
            auto bUd = make_buf(dev, ud.data(), ud.size() * 4);
            auto bUs = make_buf(dev, us.data(), us.size() * 2);
            auto bX  = make_buf(dev, X.data(), X.size() * 4);
            auto bIds = make_buf(dev, eids.data(), eids.size() * 4);
            auto bWts = make_buf(dev, ewts.data(), ewts.size() * 4);
            auto bOff = make_buf(dev, nullptr, 257 * 4);
            auto bSrt = make_buf(dev, nullptr, M * K_top * sizeof(SortedRoute));
            auto bAct = make_buf(dev, nullptr, 256 * 4);
            auto bInd = make_buf(dev, nullptr, 8 * 4);
            auto bInt = make_buf(dev, nullptr, M * K_top * F * 4);
            Q4MoeParams mp{M, H, F, 256, K_top, F / 32u, H / 64u, 0};
            auto p_srt = load_pso(dev, lib, "moe_bucket_sort_compact");
            auto p_gu  = load_pso(dev, lib, "moe_batch_gate_up_iq4_soa32");
            run_cb(q, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:p_srt];
                [enc setBuffer:bIds offset:0 atIndex:0]; [enc setBuffer:bWts offset:0 atIndex:1];
                [enc setBuffer:bOff offset:0 atIndex:2]; [enc setBuffer:bSrt offset:0 atIndex:3];
                [enc setBuffer:bAct offset:0 atIndex:4]; [enc setBuffer:bInd offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:p_gu];
                [enc setBuffer:bGd offset:0 atIndex:0]; [enc setBuffer:bGs offset:0 atIndex:1];
                [enc setBuffer:bUd offset:0 atIndex:2]; [enc setBuffer:bUs offset:0 atIndex:3];
                [enc setBuffer:bX offset:0 atIndex:4]; [enc setBuffer:bOff offset:0 atIndex:5];
                [enc setBuffer:bSrt offset:0 atIndex:6]; [enc setBuffer:bAct offset:0 atIndex:7];
                [enc setBuffer:bInt offset:0 atIndex:8]; [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                [enc dispatchThreadgroupsWithIndirectBuffer:bInd indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            const uint32_t *ind = (const uint32_t *)bInd.contents;
            check(ind[0] == 16u && ind[4] == 32u, "moe_indirect_grid (pad0=16,pad1=32)", 0.0, 0.0);
            const float *gotI = (const float *)bInt.contents;
            double max_e = 0.0;
            for (uint32_t rt = 0; rt < M * K_top; rt += 3) {
                uint32_t row = rt / K_top, eid = eids[rt];
                for (uint32_t f = 0; f < F; f += 31) {
                    double g = 0, u = 0;
                    for (uint32_t sb = 0; sb < nsb; ++sb) {
                        size_t idx = (size_t(eid) * F + f) * nsb + sb;
                        float dg = f16_to_f32(gs[idx]), du = f16_to_f32(us[idx]);
                        double sg = 0, su = 0;
                        for (uint32_t w = 0; w < 4u; ++w) {
                            uint32_t gw = gd[idx * 4u + w], uw = ud[idx * 4u + w];
                            for (uint32_t b = 0; b < 4u; ++b) {
                                uint8_t gb = (gw >> (b * 8u)) & 0xFFu;
                                uint8_t ub = (uw >> (b * 8u)) & 0xFFu;
                                float xa = X[row * H + sb * 32u + w * 4u + b];
                                float xb = X[row * H + sb * 32u + 16u + w * 4u + b];
                                sg += kIQ4[gb & 0xF] * xa + kIQ4[gb >> 4] * xb;
                                su += kIQ4[ub & 0xF] * xa + kIQ4[ub >> 4] * xb;
                            }
                        }
                        g += dg * sg; u += du * su;
                    }
                    float ref = silu(float(g)) * float(u);
                    max_e = std::max(max_e, std::fabs(double(ref - gotI[rt * F + f])));
                }
            }
            check(max_e < 2e-2, "moe_batch_gate_up_iq4_soa32 (cnt=1,2,3,5)", max_e, 2e-2);
        }

        // 7. Test gdn_recurrence_gate uint4 BF16 state load/store (n_lanes=4, n_tokens=1)
        {
            const uint32_t L = 4;
            std::vector<float> qkv_conv(L * 8192), qkv_gate(L * 12288), ba(L * 64), ssm_a(32), dt_b(32), norm(128);
            fill_f32(rng, qkv_conv, qkv_conv.size(), 0.2f);
            fill_f32(rng, qkv_gate, qkv_gate.size(), 0.2f);
            fill_f32(rng, ba, ba.size(), 0.5f);
            fill_f32(rng, ssm_a, 32, 0.2f); for (auto &v : ssm_a) v = -std::fabs(v) - 0.1f;
            fill_f32(rng, dt_b, 32, 0.1f);
            fill_f32(rng, norm, 128, 0.5f);
            // 4 slots x 1 layer (layer_gdn_idx=0, stride Q4_GDN_LAYERS=30) -> allocate only slot 0..3 with layer 0? Need full stride!
            // Actually slot_id=0..3 uses slot * 30 * 32 * 16384 * 2B = 4 * 30 MB = 120 MB -> use slot_id=0..1 (60 MB)
            const uint32_t slots = 2;
            std::vector<uint16_t> ssm_st(size_t(slots) * 30 * 32 * 128 * 128, 0);
            for (uint32_t s = 0; s < slots; ++s)
                for (uint32_t i = 0; i < 32 * 128 * 128; ++i)
                    ssm_st[size_t(s) * 30 * 32 * 128 * 128 + i] = f32_to_bf16((int(i % 19) - 9) * 0.01f);
            std::vector<uint16_t> ssm_ref = ssm_st;
            Q4LaneDesc descs[2]{};
            for (uint32_t l = 0; l < slots; ++l) {
                descs[l].slot_id = l; descs[l].row_offset = l; descs[l].n_tokens = 1; descs[l].start_pos = 10 + l;
            }
            auto bConv = make_buf(dev, qkv_conv.data(), slots * 8192 * 4);
            auto bGate = make_buf(dev, qkv_gate.data(), slots * 12288 * 4);
            auto bBA   = make_buf(dev, ba.data(), slots * 64 * 4);
            auto bA    = make_buf(dev, ssm_a.data(), 32 * 4);
            auto bDt   = make_buf(dev, dt_b.data(), 32 * 4);
            auto bNrm  = make_buf(dev, norm.data(), 128 * 4);
            auto bSsm  = make_buf(dev, ssm_st.data(), ssm_st.size() * 2);
            auto bOut  = make_buf(dev, nullptr, slots * 4096 * 4);
            auto bTape = make_buf(dev, nullptr, 1024);
            auto bLn   = make_buf(dev, descs, sizeof(descs));
            Q4GdnParams gp{slots, 0, 1, slots, Q4_MAX_SPEC, 1e-6f, 0, 0};
            auto pso = load_pso(dev, lib, "gdn_recurrence_gate");
            run_cb(q, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:bConv offset:0 atIndex:0]; [enc setBuffer:bGate offset:0 atIndex:1];
                [enc setBuffer:bBA offset:0 atIndex:2]; [enc setBuffer:bA offset:0 atIndex:3];
                [enc setBuffer:bDt offset:0 atIndex:4]; [enc setBuffer:bNrm offset:0 atIndex:5];
                [enc setBuffer:bSsm offset:0 atIndex:6]; [enc setBuffer:bOut offset:0 atIndex:7];
                [enc setBuffer:bTape offset:0 atIndex:8]; [enc setBuffer:bLn offset:0 atIndex:9];
                [enc setBytes:&gp length:sizeof(gp) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(32, slots, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            });
            const float *gotO = (const float *)bOut.contents;
            const uint16_t *gotS = (const uint16_t *)bSsm.contents;
            double max_o = 0.0, max_s = 0.0;
            for (uint32_t l = 0; l < slots; ++l) {
                for (uint32_t vh = 0; vh < 32; vh += 7) {
                    uint32_t kh = vh & 15u;
                    float qv[128], kv[128], vv[128], yv[128];
                    double qs = 0, ks = 0;
                    for (int i = 0; i < 128; ++i) {
                        qv[i] = qkv_conv[l * 8192 + kh * 128 + i]; qs += qv[i]*qv[i];
                        kv[i] = qkv_conv[l * 8192 + 2048 + kh * 128 + i]; ks += kv[i]*kv[i];
                        vv[i] = qkv_conv[l * 8192 + 4096 + vh * 128 + i];
                    }
                    float qsc = (1.0f / std::sqrt(float(qs / 128.0) + 1e-6f)) * 0.0078125f;
                    float ksc = (1.0f / std::sqrt(float(ks / 128.0) + 1e-6f)) * 0.08838834765f;
                    for (int i = 0; i < 128; ++i) { qv[i] *= qsc; kv[i] *= ksc; }
                    float beta = sigmoid(ba[l * 64 + vh]);
                    float decay = std::exp(ssm_a[vh] * softplus(ba[l * 64 + 32 + vh] + dt_b[vh]));
                    size_t hoff = (size_t(l) * 30 * 32 + vh) * 128 * 128;
                    for (int r = 0; r < 128; ++r) {
                        float pred = 0, yp = 0;
                        float sr[128];
                        for (int c = 0; c < 128; ++c) { sr[c] = bf16_to_f32(ssm_ref[hoff + r * 128 + c]); pred += sr[c] * kv[c]; }
                        float delta = (vv[r] - decay * pred) * beta;
                        for (int c = 0; c < 128; ++c) {
                            float ns = sr[c] * decay + kv[c] * delta;
                            yp += ns * qv[c];
                            max_s = std::max(max_s, std::fabs(double(bf16_to_f32(f32_to_bf16(ns)) - bf16_to_f32(gotS[hoff + r * 128 + c]))));
                        }
                        yv[r] = yp;
                    }
                    double ys = 0; for (int i = 0; i < 128; ++i) ys += yv[i]*yv[i];
                    float yinv = 1.0f / std::sqrt(float(ys / 128.0) + 1e-6f);
                    for (int i = 0; i < 128; ++i) {
                        float ref = yv[i] * yinv * norm[i] * sigmoid(qkv_gate[l * 12288 + 8192 + vh * 128 + i]);
                        max_o = std::max(max_o, std::fabs(double(ref - gotO[l * 4096 + vh * 128 + i])));
                    }
                }
            }
            check(max_o < 1e-4 && max_s < 1e-3, "gdn_recurrence_gate uint4 BF16", std::max(max_o, max_s), 1e-3);
        }

        // 8. Test dflash_context_kv_store_lanes matches per-lane dflash_context_kv_store bit-for-bit!
        {
            const uint32_t NL = 4;
            std::vector<float> k_raw, v_raw, knorm;
            fill_f32(rng, k_raw, NL * 256, 0.5f);
            fill_f32(rng, v_raw, NL * 256, 0.5f);
            fill_f32(rng, knorm, 128, 1.0f);
            const size_t ring_elems = size_t(NL) * Q4_DFLASH_LAYERS * Q4_DFLASH_WINDOW * 2 * 128;
            auto bK = make_buf(dev, k_raw.data(), k_raw.size() * 4);
            auto bV = make_buf(dev, v_raw.data(), v_raw.size() * 4);
            auto bN = make_buf(dev, knorm.data(), knorm.size() * 4);
            auto bRK1 = make_buf(dev, nullptr, ring_elems * 2);
            auto bRV1 = make_buf(dev, nullptr, ring_elems * 2);
            auto bRK2 = make_buf(dev, nullptr, ring_elems * 2);
            auto bRV2 = make_buf(dev, nullptr, ring_elems * 2);
            Q4LaneDesc descs[4]{};
            std::vector<uint32_t> slots = {2, 0, 3, 1};
            std::vector<uint32_t> poses = {7, 512, 2047, 2050};
            for (uint32_t l = 0; l < NL; ++l) {
                descs[l].slot_id = slots[l]; descs[l].row_offset = l; descs[l].n_tokens = 1; descs[l].start_pos = poses[l];
            }
            const uint32_t *slots_p = slots.data();
            const uint32_t *poses_p = poses.data();
            auto bLn = make_buf(dev, descs, sizeof(descs));
            auto p_one = load_pso(dev, lib, "dflash_context_kv_store");
            auto p_bat = load_pso(dev, lib, "dflash_context_kv_store_lanes");
            run_cb(q, ^(id<MTLComputeCommandEncoder> enc) {
                for (uint32_t l = 0; l < NL; ++l) {
                    Q4DFlashParams dp{}; dp.slot_id = slots_p[l]; dp.layer_idx = 2; dp.n_rows = 1; dp.start_pos = poses_p[l];
                    dp.rms_eps = 1e-6f; dp.rope_theta = 1000000.0f; dp.weight_is_f32 = 1;
                    [enc setComputePipelineState:p_one];
                    [enc setBuffer:bK offset:l * 256 * 4 atIndex:0]; [enc setBuffer:bV offset:l * 256 * 4 atIndex:1];
                    [enc setBuffer:bN offset:0 atIndex:2]; [enc setBuffer:bRK1 offset:0 atIndex:3];
                    [enc setBuffer:bRV1 offset:0 atIndex:4]; [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                Q4DFlashParams dp{}; dp.layer_idx = 2; dp.n_rows = NL;
                dp.rms_eps = 1e-6f; dp.rope_theta = 1000000.0f; dp.weight_is_f32 = 1;
                [enc setComputePipelineState:p_bat];
                [enc setBuffer:bK offset:0 atIndex:0]; [enc setBuffer:bV offset:0 atIndex:1];
                [enc setBuffer:bN offset:0 atIndex:2]; [enc setBuffer:bRK2 offset:0 atIndex:3];
                [enc setBuffer:bRV2 offset:0 atIndex:4]; [enc setBuffer:bLn offset:0 atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(2, NL, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            bool exact = (std::memcmp(bRK1.contents, bRK2.contents, ring_elems * 2) == 0) &&
                         (std::memcmp(bRV1.contents, bRV2.contents, ring_elems * 2) == 0);
            check(exact, "dflash_context_kv_store_lanes bit-exact", exact ? 0.0 : 1.0, 0.0);
        }

        printf("%s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
        return g_fail ? 1 : 0;
    }
}
