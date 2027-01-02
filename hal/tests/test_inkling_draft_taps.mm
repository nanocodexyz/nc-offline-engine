// Runs the DFlash 2 drafter of the Inkling backend on hidden states recorded elsewhere, without the target's layers.
//   test_inkling_draft_taps --model M.gguf --metallib qwen4.metallib --draft DIR --case PREFIX --out FILE
//                           [--from N] [--to N] [--step N] [--chunk 512] [--wait 0|1]
// PREFIX.ids holds the prompt length and then every token, PREFIX.taps [tokens][4][2304] bf16. At every step-th position
// from --from (default: the prompt's end) the drafter proposes what follows. --chunk 512 projects the rows like a
// prompt, --wait 1 lets those after --from wait in the slot like the rows of decode steps. --out receives per position:
// the position, the eight final rows [8][2304] f32 and a q4_draft_lattice_t. Prints how many proposals were right.
// Only the embedding and the head of the GGUF are read, so a cut-down file with those two serves as well.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "inkling_draft.hpp"
#include "inkling_loader.hpp"
#include "sampling.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace q4hal;
using Ref = InkDraft::Ref;

static constexpr uint32_t kTile = 512, H = INK_HIDDEN, B = INK_DRAFT_BLOCK;

static void must(bool ok, const std::string &what) {
    if (ok) return;
    fprintf(stderr, "%s\n", what.c_str());
    exit(1);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        std::map<std::string, std::string> a;
        for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
        const auto number = [&](const char *key, uint32_t fallback) {
            return a.count(key) ? static_cast<uint32_t>(std::atoi(a[key].c_str())) : fallback;
        };
        std::string err;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(a["--metallib"].c_str())] error:&e];
        must(lib != nil, "cannot load the metallib");
        InkStore store;
        must(store.open(a["--model"], err) && store.map((__bridge void *)dev, err), err);
        InkDraft draft;
        must(draft.load(dev, a["--draft"], err) && draft.prepare(dev, lib, kTile, 0, err), err);
        const auto weight = [&](const char *name) {
            const InkTensor *t = store.find(name);
            must(t != nullptr, std::string("no tensor ") + name);
            return Ref{(__bridge id<MTLBuffer>)store.buffers()[t->buf], t->buf_off};
        };
        const Ref embd = weight("token_embd.weight"), embd_norm = weight("token_embd_norm.weight"), head = weight("output.weight");
        const uint32_t vocab = store.config().vocab;

        std::vector<uint32_t> tokens;
        uint32_t n_prompt = 0;
        {
            std::ifstream f(a["--case"] + ".ids");
            f >> n_prompt;
            for (uint32_t t; f >> t;) tokens.push_back(t);
        }
        NSData *taps = [NSData dataWithContentsOfFile:@((a["--case"] + ".taps").c_str()) options:NSDataReadingMappedAlways error:&e];
        const uint32_t n_rows = static_cast<uint32_t>([taps length] / (INK_DRAFT_TAP_DIM * 2u));
        must(n_prompt > 0 && n_rows > 0 && tokens.size() > n_prompt, "no such case");
        const uint32_t from = number("--from", n_prompt), step = std::max(1u, number("--step", 1)), chunk = std::min(number("--chunk", kTile), kTile);
        const uint32_t to = std::min({number("--to", UINT32_MAX), n_rows, static_cast<uint32_t>(tokens.size())});
        const bool wait = number("--wait", 0) != 0;

        const auto buffer = [&](uint64_t bytes) { return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]; };
        const auto pipeline = [&](const char *name) {
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(name)] error:nil];
            must(p != nil, std::string("no kernel ") + name);
            return p;
        };
        id<MTLComputePipelineState> embed = pipeline("embed_q8_0_f32"), norm = pipeline("ink_rms_norm"), mma8 = pipeline("gemm_q8_0_m8_mma"),
                                    topk_blocks = pipeline("logits_topk_blocks"), topk64 = pipeline("logits_topk64");
        id<MTLBuffer> slot = buffer(INK_DRAFT_SLOT_BYTES), x = buffer(uint64_t(kTile) * H * 4), lanes = buffer(sizeof(InkLane)), rows = buffer(kTile * sizeof(InkRow));
        id<MTLBuffer> context = buffer(2ull * kTile * H * 4), kv = buffer(10ull * kTile * INK_DRAFT_KV_DIM * 4), ids = buffer(B * 4), raw = buffer(B * H * 4);
        id<MTLBuffer> out = buffer(B * H * 4), logits = buffer(uint64_t(B) * vocab * 4), keys = buffer(B * Q4_TOPK_MAX_BLOCKS * 4), top = buffer(B * 64 * sizeof(Q4TopKCandidate));
        // Entries nothing has written must not matter.
        std::fill_n(static_cast<uint16_t *>([slot contents]), INK_DRAFT_SLOT_BYTES / 2u, uint16_t(0x7bff));
        *static_cast<InkLane *>([lanes contents]) = InkLane{[slot gpuAddress], 0, 0, 0, 0, 0, 0};
        const InkDraft::Scratch scratch{{context, 0}, {context, uint64_t(kTile) * H * 4}, {kv, 0}};
        const auto run = [&](auto encode) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> c = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            [c useResource:slot usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            encode(c);
            [c endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            must([cb status] == MTLCommandBufferStatusCompleted, "Metal command buffer failed");
            return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        };
        const auto barrier = [](id<MTLComputeCommandEncoder> c) { [c memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        const auto set = [](id<MTLComputeCommandEncoder> c, uint32_t i, Ref r) { [c setBuffer:r.buf offset:r.off atIndex:i]; };
        const auto groups = [](id<MTLComputeCommandEncoder> c, id<MTLComputePipelineState> p, uint32_t gx, uint32_t gy, uint32_t threads) {
            [c setComputePipelineState:p];
            [c dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        };

        const auto *src = static_cast<const uint16_t *>([taps bytes]);
        uint32_t done = 0, waiting = 0; // rows in the rings, and those after them that wait in the slot
        const auto feed = [&](uint32_t end, bool to_slot) {
            while (done + waiting < end) {
                const uint32_t at = done + waiting, n = std::min(to_slot ? 1u + at % 3u : chunk, end - at);
                if (to_slot && waiting + n > INK_DRAFT_PENDING) {
                    run([&](id<MTLComputeCommandEncoder> c) { draft.flush(c, slot, done, waiting, scratch); });
                    done += waiting;
                    waiting = 0;
                }
                for (uint32_t i = 0; i < n; ++i) static_cast<InkRow *>([rows contents])[i] = InkRow{0, i, at + i, 1.0f};
                for (uint32_t w = 0; w < INK_DRAFT_TAPS; ++w) {
                    auto *dst = static_cast<uint32_t *>([x contents]);
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint16_t *s = src + (uint64_t(at + i) * INK_DRAFT_TAPS + w) * H;
                        for (uint32_t d = 0; d < H; ++d) dst[i * H + d] = uint32_t(s[d]) << 16;
                    }
                    run([&](id<MTLComputeCommandEncoder> c) { draft.tap(c, Ref{x}, w, lanes, rows, n, to_slot); });
                }
                if (to_slot) {
                    waiting += n;
                } else {
                    run([&](id<MTLComputeCommandEncoder> c) { draft.ingest(c, at, n, {{slot, n}}, scratch); });
                    done += n;
                }
            }
        };

        FILE *f = a.count("--out") ? fopen(a["--out"].c_str(), "wb") : nullptr;
        uint32_t right[INK_DRAFT_BLOCK] = {}, judged = 0;
        std::vector<double> times;
        for (uint32_t pos = from; pos < to; pos += step) {
            feed(std::min(pos, from), false);
            feed(pos, wait);
            auto *t = static_cast<uint32_t *>([ids contents]);
            t[0] = tokens[pos];
            std::fill(t + 1, t + B, draft.mask_token());
            times.push_back(run([&](id<MTLComputeCommandEncoder> c) {
                if (waiting) draft.flush(c, slot, done, waiting, scratch);
                done += waiting;
                waiting = 0;
                const uint32_t n = B, hidden = H;
                set(c, 0, embd);
                set(c, 1, Ref{ids});
                set(c, 2, Ref{raw});
                [c setBytes:&n length:4 atIndex:3];
                [c setBytes:&hidden length:4 atIndex:4];
                groups(c, embed, B, H / 256u, 256);
                barrier(c);
                const InkNormParams np{B, 1, store.config().rms_eps, 0};
                set(c, 0, Ref{raw});
                set(c, 1, embd_norm);
                set(c, 2, Ref{draft.block()});
                [c setBytes:&np length:sizeof(np) atIndex:3];
                groups(c, norm, B, 1, 64);
                barrier(c);
                draft.forward(c, slot, pos, pos, Ref{out});
                barrier(c);
                const Q4MatmulParams mp{B - 1u, vocab, H, vocab, 0, H, 0, 0};
                set(c, 0, head);
                set(c, 1, Ref{out, H * 4});
                set(c, 2, Ref{logits});
                [c setBytes:&mp length:sizeof(mp) atIndex:3];
                groups(c, mma8, (vocab + 31u) / 32u, 1, 128);
                barrier(c);
                set(c, 0, Ref{logits});
                set(c, 1, Ref{keys});
                [c setBytes:&vocab length:4 atIndex:2];
                const uint32_t n_out = B - 1u;
                groups(c, topk_blocks, (vocab + Q4_TOPK_BLOCK * 256u - 1u) / (Q4_TOPK_BLOCK * 256u), n_out, 256);
                barrier(c);
                set(c, 0, Ref{logits});
                set(c, 1, Ref{top});
                [c setBytes:&n_out length:4 atIndex:2];
                [c setBytes:&vocab length:4 atIndex:3];
                set(c, 4, Ref{keys});
                groups(c, topk64, n_out, 1, 256);
            }));
            static q4_draft_lattice_t l;
            draft.lattice(tokens[pos], static_cast<const InkDraft::Candidate *>([top contents]), 64, B - 1u, &l);
            if (f) {
                fwrite(&pos, 4, 1, f);
                fwrite([out contents], 4, B * H, f);
                fwrite(&l, sizeof(l), 1, f);
            }
            if (pos + B - 1u >= tokens.size()) continue;
            ++judged;
            for (uint32_t p = 0, i = 0; p + 1u < B; ++p) {
                i = static_cast<uint32_t>(std::max_element(l.score[p][i], l.score[p][i] + Q4_DRAFT_CANDIDATES) - l.score[p][i]);
                if (l.token[p][i] != tokens[pos + 1u + p]) break;
                ++right[p];
            }
        }
        if (f) fclose(f);
        std::sort(times.begin(), times.end());
        printf("%s: %u positions, draft %.2f ms on the GPU, first k right:", a["--case"].c_str(), judged, times.empty() ? 0.0 : times[times.size() / 2]);
        double sum = 0.0;
        for (uint32_t p = 0; p + 1u < B; ++p) {
            printf(" %.3f", double(right[p]) / std::max(judged, 1u));
            sum += double(right[p]) / std::max(judged, 1u);
        }
        printf(", accepted %.2f\n", sum);
        return 0;
    }
}
