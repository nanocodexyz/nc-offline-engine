#import <Foundation/Foundation.h>

#include "inkling_draft.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace q4hal {
namespace {

// Attention runs 8 threadgroups per split of the context. A full window in six splits makes 48, an even share for 24
// cores. INK_DRAFT_SPLITS sets another number.
constexpr uint32_t kMaxSplits = 12, kSplitKeys = 342;

uint32_t key_splits(uint32_t context) {
    if (const char *s = std::getenv("INK_DRAFT_SPLITS")) return std::clamp(static_cast<uint32_t>(std::atoi(s)), 1u, kMaxSplits);
    return std::max(1u, (context + kSplitKeys - 1u) / kSplitKeys);
}

uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

void barrier(id<MTLComputeCommandEncoder> e) { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }

void set(id<MTLComputeCommandEncoder> e, uint32_t i, InkDraft::Ref r) { [e setBuffer:r.buf offset:r.off atIndex:i]; }

void groups(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, uint32_t x, uint32_t y, uint32_t z, uint32_t threads) {
    [e setComputePipelineState:p];
    [e dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

void threads(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, uint32_t x, uint32_t y) {
    [e setComputePipelineState:p];
    [e dispatchThreads:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

float dot(const float *a, const float *b) {
#pragma clang fp reassociate(on)
    float sum = 0.0f;
    for (uint32_t i = 0; i < INK_DRAFT_RANK; ++i) sum += a[i] * b[i];
    return sum;
}

} // namespace

bool InkDraft::load(id<MTLDevice> device, const std::string &dir, std::string &err) {
    if (weights_) return true;
    // What the kernels are built for. Other drafters are refused before their weights are read.
    @autoreleasepool {
        const std::string path = dir + "/config.json";
        NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
        NSDictionary *d = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
        NSDictionary *f = [d isKindOfClass:[NSDictionary class]] ? d[@"dflash_config"] : nil;
        if (![f isKindOfClass:[NSDictionary class]]) {
            err = "'" + path + "' does not describe a DFlash 2 drafter";
            return false;
        }
        const auto is = [](NSDictionary *o, NSString *key, double want) {
            return [o[key] isKindOfClass:[NSNumber class]] && [o[key] doubleValue] == want;
        };
        const bool fits = is(d, @"hidden_size", INK_HIDDEN) && is(d, @"intermediate_size", INK_DRAFT_FFN) &&
                          is(d, @"num_hidden_layers", INK_DRAFT_LAYERS) && is(d, @"num_attention_heads", INK_DRAFT_Q_HEADS) &&
                          is(d, @"num_key_value_heads", INK_DRAFT_KV_HEADS) && is(d, @"head_dim", INK_DRAFT_HEAD_DIM) &&
                          is(d, @"sliding_window", INK_DRAFT_WINDOW) && is(d, @"is_causal", 0) && is(f, @"block_size", INK_DRAFT_BLOCK) &&
                          is(f, @"conv_kernel_size", 2) && is(f, @"conv_group_size", 16) && is(f, @"selector_rank", INK_DRAFT_RANK) &&
                          is(f, @"selector_top_k", INK_DRAFT_TOP_K) && [f[@"selector_softcap_mode"] isEqual:@"after_correction"] &&
                          [f[@"target_layer_ids"] isEqual:@[ @5, @23, @41, @(kVisits) ]];
        if (!fits) {
            err = "'" + path + "' is not a drafter for this model";
            return false;
        }
        softcap_ = [f[@"final_logit_softcapping"] floatValue];
        cfg_.rope_theta = [d[@"rope_parameters"][@"rope_theta"] floatValue];
        if (softcap_ <= 0.0f || cfg_.rope_theta <= 1.0f) {
            err = "'" + path + "' lacks the soft cap or the rotation base";
            return false;
        }
    }
    const float theta = cfg_.rope_theta;
    if (!load_dflash_weights((__bridge void *)device, dir, cfg_, tensors_, map_, weights_, err)) return false;
    cfg_.rope_theta = theta;
    for (uint32_t i = 0; i < INK_DRAFT_HEAD_DIM / 2u; ++i) rates_[i] = static_cast<float>(std::pow(double(theta), -2.0 * i / INK_DRAFT_HEAD_DIM));
    const auto need = [&](const DFlashTensorView *&out, const std::string &name, uint32_t rows, uint32_t cols, bool q8) {
        const auto it = tensors_.find(name);
        out = it == tensors_.end() ? nullptr : &it->second;
        if (out && out->rows == rows && out->cols == cols && out->is_q8 == q8) return true;
        err = "the drafter's tensor '" + name + "' is missing or has an unexpected shape";
        return false;
    };
    const uint32_t H = INK_HIDDEN, T = INK_DRAFT_HEAD_DIM;
    bool ok = need(fc_, "fc.weight", H, INK_DRAFT_TAP_DIM, true) && need(context_norm_, "hidden_norm.weight", 1, H, false) &&
              need(final_norm_, "norm.weight", 1, H, false) &&
              need(select_, "candidate_selector.hidden_projection.weight", INK_DRAFT_RANK, H, true);
    for (const char *side : {"predecessor", "successor"}) {
        const DFlashTensorView *&t = *side == 'p' ? before_ : after_;
        const auto it = tensors_.find(std::string("candidate_selector.") + side + "_codebook");
        ok = ok && need(t, std::string("candidate_selector.") + side + "_codebook", it == tensors_.end() ? 0u : it->second.rows, INK_DRAFT_RANK, true);
    }
    for (uint32_t i = 0; i < INK_DRAFT_LAYERS && ok; ++i) {
        LayerWeights &l = layers_[i];
        const std::string b = "layers." + std::to_string(i) + ".";
        ok = need(l.in_norm, b + "input_layernorm.weight", 1, H, false) && need(l.post_norm, b + "post_attention_layernorm.weight", 1, H, false) &&
             need(l.q_norm, b + "self_attn.q_norm.weight", 1, T, false) && need(l.k_norm, b + "self_attn.k_norm.weight", 1, T, false) &&
             need(l.q, b + "self_attn.q_proj.weight", INK_DRAFT_Q_DIM, H, true) && need(l.k, b + "self_attn.k_proj.weight", INK_DRAFT_KV_DIM, H, true) &&
             need(l.v, b + "self_attn.v_proj.weight", INK_DRAFT_KV_DIM, H, true) && need(l.o, b + "self_attn.o_proj.weight", H, INK_DRAFT_Q_DIM, true) &&
             need(l.gate, b + "mlp.gate_proj.weight", INK_DRAFT_FFN, H, true) && need(l.up, b + "mlp.up_proj.weight", INK_DRAFT_FFN, H, true) &&
             need(l.down, b + "mlp.down_proj.weight", H, INK_DRAFT_FFN, true) &&
             need(l.attn_fixed, b + "attention_conv.base_kernel", 4, H, false) && need(l.ffn_fixed, b + "mlp_conv.base_kernel", 4, H, false) &&
             need(l.attn_dyn, b + "attention_conv.kernel_projection.weight", INK_DRAFT_CONV_DIM, H, true) &&
             need(l.ffn_dyn, b + "mlp_conv.kernel_projection.weight", INK_DRAFT_CONV_DIM, H, true);
        if (!ok) break;
        // Attention relies on exp(score) staying finite.
        const auto *base = static_cast<const uint8_t *>([weights() contents]);
        const auto *q = reinterpret_cast<const float *>(base + l.q_norm->metal_offset);
        const auto *k = reinterpret_cast<const float *>(base + l.k_norm->metal_offset);
        float top = 0.0f;
        for (uint32_t d = 0; d < T; ++d) top = std::max(top, std::fabs(q[d] * k[d]));
        if (top * std::sqrt(static_cast<float>(T)) > 70.0f) {
            err = "the drafter's attention scores can overflow in layer " + std::to_string(i);
            ok = false;
        }
    }
    if (!ok) unload();
    return ok;
}

void InkDraft::unload() {
    if (weights_) CFRelease(weights_);
    weights_ = nullptr;
    tensors_.clear();
    map_.close();
}

bool InkDraft::prepare(id<MTLDevice> device, id<MTLLibrary> library, uint32_t tile, uint64_t slot_base, std::string &err) {
    tile_ = tile;
    slot_base_ = slot_base;
    const auto pipeline = [&](const char *name, id<MTLComputePipelineState> __strong &out) {
        NSError *e = nil;
        id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (fn) out = [device newComputePipelineStateWithFunction:fn error:&e];
        if (!out) err = std::string("cannot build Metal kernel ") + name + ": " + (e ? [[e localizedDescription] UTF8String] : "not in the metallib");
        return out != nil;
    };
    const char *suffix[4] = {"_m1", "_m2", "_m4", "_m8"};
    for (int i = 0; i < 4; ++i) {
        if (!pipeline((std::string("matvec_q8_0") + suffix[i]).c_str(), matvec_[i]) ||
            !pipeline((std::string("matvec_q8_0_splitk") + suffix[i]).c_str(), splitk_[i])) {
            return false;
        }
    }
    if (!(pipeline("ink_draft_tap", tap_) && pipeline("ink_draft_pull", pull_) && pipeline("ink_draft_store", store_) &&
          pipeline("ink_draft_heads", heads_) && pipeline("ink_draft_attn", attn_p_) && pipeline("ink_draft_attn_reduce", reduce_) &&
          pipeline("ink_draft_conv", conv_p_) && pipeline("ink_draft_glu", glu_p_) && pipeline("ink_rms_norm", rms_) &&
          pipeline("gemm_q8_0_m8_mma", mma8_) && pipeline("gemm_q8_0_m8_mma_bn16", mma8_narrow_) && pipeline("gemm_q8_0_small_n", small_n_) && pipeline("gemm_q8_0_tiled", tiled_) &&
          pipeline("gemm_q8_0_64x64_128t", wide_))) {
        return false;
    }
    bool ok = true;
    const auto make = [&](id<MTLBuffer> __strong &b, uint64_t rows, uint64_t cols, uint64_t bytes = 4) {
        b = [device newBufferWithLength:rows * cols * bytes options:MTLResourceStorageModeShared];
        ok = ok && b != nil;
    };
    const uint64_t B = INK_DRAFT_BLOCK, H = INK_HIDDEN;
    make(taps_, tile, INK_DRAFT_TAP_DIM);
    make(x_, B, H);
    make(norm_, B, H);
    make(dyn_, B, INK_DRAFT_CONV_DIM);
    make(conv_, B, H);
    make(q_, B, INK_DRAFT_Q_DIM);
    make(k_, B, INK_DRAFT_KV_DIM);
    make(v_, B, INK_DRAFT_KV_DIM);
    make(own_, 2 * B, INK_DRAFT_KV_DIM, 2);
    make(part_o_, kMaxSplits * B, INK_DRAFT_Q_DIM);
    make(part_l_, kMaxSplits * B, INK_DRAFT_Q_HEADS);
    make(attn_, B, INK_DRAFT_Q_DIM);
    make(gate_, B, INK_DRAFT_FFN);
    make(up_, B, INK_DRAFT_FFN);
    make(glu_, B, INK_DRAFT_FFN);
    make(proj_, B, H);
    make(sel_, B, INK_DRAFT_RANK);
    if (!ok) err = "Metal cannot allocate the drafter's buffers";
    return ok;
}

// ------------------------------------------------------------------ encoding

void InkDraft::linear(id<MTLComputeCommandEncoder> e, const DFlashTensorView *w, Ref x, Ref y, uint32_t M) {
    const uint32_t N = w->rows, K = w->cols;
    const Q4MatmulParams p{M, N, K, N, 0, K, 0, 0};
    set(e, 0, ref(w));
    set(e, 1, x);
    set(e, 2, y);
    [e setBytes:&p length:sizeof(p) atIndex:3];
    const uint32_t mb = M <= 1u ? 0u : M == 2u ? 1u : M <= 4u ? 2u : 3u;
    if (M <= 8u) {
        if (N <= 512u) groups(e, splitk_[mb], N, 1, 1, 128);
        else if (M >= 3u && N <= INK_HIDDEN) groups(e, mma8_narrow_, div_up(N, 16), 1, 1, 128); // more threadgroups than cores
        else if (M >= 3u) groups(e, mma8_, div_up(N, 32), 1, 1, 128);
        else groups(e, matvec_[mb], div_up(N, 4), 1, 1, 64);
    } else if (M >= 96u && N >= 1024u) {
        groups(e, wide_, div_up(M, 64), div_up(N, 64), 1, 128);
    } else {
        groups(e, tiled_, div_up(N, 64), div_up(M, 32), 1, 128);
    }
}

void InkDraft::rms(id<MTLComputeCommandEncoder> e, Ref x, const DFlashTensorView *w, Ref out, uint32_t M) {
    const InkNormParams p{M, 1u, cfg_.rms_eps, 0};
    set(e, 0, x);
    set(e, 1, ref(w));
    set(e, 2, out);
    [e setBytes:&p length:sizeof(p) atIndex:3];
    groups(e, rms_, M, 1, 1, 64);
}

void InkDraft::tap(id<MTLComputeCommandEncoder> e, Ref x, uint32_t which, id<MTLBuffer> lanes, id<MTLBuffer> rows, uint32_t M, bool to_slot) {
    InkDraftParams p{};
    p.M = M;
    p.tap = which;
    p.to_slot = to_slot ? 1u : 0u;
    p.slot_base = static_cast<uint32_t>(slot_base_);
    set(e, 0, x);
    set(e, 1, Ref{lanes});
    set(e, 2, Ref{rows});
    set(e, 3, Ref{taps_});
    [e setBytes:&p length:sizeof(p) atIndex:4];
    threads(e, tap_, INK_HIDDEN / 4u, M);
}

void InkDraft::ingest(id<MTLComputeCommandEncoder> e, uint32_t start_pos, uint32_t M, const std::vector<Target> &targets, const Scratch &s) {
    linear(e, fc_, Ref{taps_}, s.context, M);
    barrier(e);
    rms(e, s.context, context_norm_, s.context_norm, M);
    barrier(e);
    const uint64_t part = static_cast<uint64_t>(tile_) * INK_DRAFT_KV_DIM * 4u;
    for (uint32_t i = 0; i < INK_DRAFT_LAYERS; ++i) {
        linear(e, layers_[i].k, s.context_norm, Ref{s.kv.buf, s.kv.off + 2u * i * part}, M);
        linear(e, layers_[i].v, s.context_norm, Ref{s.kv.buf, s.kv.off + (2u * i + 1u) * part}, M);
    }
    barrier(e);
    InkDraftParams p{};
    p.start_pos = start_pos;
    p.stride_rows = tile_;
    p.eps = cfg_.rms_eps;
    std::copy(rates_, rates_ + INK_DRAFT_HEAD_DIM / 2u, p.rate);
    for (uint32_t i = 0; i < INK_DRAFT_LAYERS; ++i) p.k_norm_off[i] = static_cast<uint32_t>(layers_[i].k_norm->metal_offset / 4u);
    for (const Target &t : targets) {
        p.M = t.rows;
        if (t.rows == 0) continue;
        set(e, 0, s.kv);
        set(e, 1, Ref{weights()});
        set(e, 2, Ref{t.slot, slot_base_});
        [e setBytes:&p length:sizeof(p) atIndex:3];
        groups(e, store_, INK_DRAFT_KV_HEADS, t.rows, INK_DRAFT_LAYERS, 32);
    }
    barrier(e);
}

void InkDraft::flush(id<MTLComputeCommandEncoder> e, id<MTLBuffer> slot, uint32_t start_pos, uint32_t n, const Scratch &s) {
    InkDraftParams p{};
    p.M = n;
    p.start_pos = start_pos;
    set(e, 0, Ref{slot, slot_base_ + INK_DRAFT_WAIT_OFF});
    set(e, 1, Ref{taps_});
    [e setBytes:&p length:sizeof(p) atIndex:2];
    threads(e, pull_, INK_DRAFT_TAP_DIM / 4u, n);
    barrier(e);
    ingest(e, start_pos, n, {{slot, n}}, s);
}

void InkDraft::conv(id<MTLComputeCommandEncoder> e, Ref x, const DFlashTensorView *fixed, Ref residual, Ref out, uint32_t stage) {
    InkDraftParams p{};
    p.M = INK_DRAFT_BLOCK;
    p.stage = stage;
    set(e, 0, x);
    set(e, 1, Ref{dyn_});
    set(e, 2, ref(fixed));
    set(e, 3, residual);
    set(e, 4, out);
    [e setBytes:&p length:sizeof(p) atIndex:5];
    threads(e, conv_p_, INK_HIDDEN / 4u, INK_DRAFT_BLOCK);
}

void InkDraft::forward(id<MTLComputeCommandEncoder> e, id<MTLBuffer> slot, uint32_t pos, uint32_t context, Ref out, const Mark &mark) {
    const auto next = [&](const char *stage) {
        barrier(e);
        if (mark) e = mark(stage);
    };
    const uint32_t B = INK_DRAFT_BLOCK;
    InkDraftParams p{};
    p.M = B;
    p.start_pos = pos;
    p.context = std::min(context, INK_DRAFT_CONTEXT);
    p.n_split = key_splits(p.context);
    p.eps = cfg_.rms_eps;
    std::copy(rates_, rates_ + INK_DRAFT_HEAD_DIM / 2u, p.rate);
    const Ref x{x_}, norm{norm_}, conved{conv_}, proj{proj_};
    for (uint32_t i = 0; i < INK_DRAFT_LAYERS; ++i) {
        const LayerWeights &l = layers_[i];
        rms(e, x, l.in_norm, norm, B);
        next("rms");
        linear(e, l.attn_dyn, norm, Ref{dyn_}, B);
        next("dyn");
        conv(e, norm, l.attn_fixed, x, conved, 0);
        next("conv");
        linear(e, l.q, conved, Ref{q_}, B);
        linear(e, l.k, conved, Ref{k_}, B);
        linear(e, l.v, conved, Ref{v_}, B);
        next("qkv");
        set(e, 0, Ref{q_});
        set(e, 1, Ref{k_});
        set(e, 2, Ref{v_});
        set(e, 3, ref(l.q_norm));
        set(e, 4, ref(l.k_norm));
        set(e, 5, Ref{own_});
        [e setBytes:&p length:sizeof(p) atIndex:6];
        groups(e, heads_, INK_DRAFT_Q_HEADS + INK_DRAFT_KV_HEADS, B, 1, 32);
        next("heads");
        set(e, 0, Ref{q_});
        set(e, 1, Ref{own_});
        set(e, 2, Ref{slot, slot_base_ + 2u * static_cast<uint64_t>(i) * INK_DRAFT_RING_BYTES});
        set(e, 3, Ref{part_o_});
        set(e, 4, Ref{part_l_});
        [e setBytes:&p length:sizeof(p) atIndex:5];
        groups(e, attn_p_, INK_DRAFT_KV_HEADS, p.n_split, 1, 128);
        next("attn");
        set(e, 0, Ref{part_o_});
        set(e, 1, Ref{part_l_});
        set(e, 2, Ref{attn_});
        [e setBytes:&p length:sizeof(p) atIndex:3];
        threads(e, reduce_, INK_DRAFT_Q_DIM / 4u, B);
        next("reduce");
        linear(e, l.o, Ref{attn_}, proj, B);
        next("o");
        conv(e, proj, l.attn_fixed, x, x, 1);
        next("conv");
        rms(e, x, l.post_norm, norm, B);
        next("rms");
        linear(e, l.ffn_dyn, norm, Ref{dyn_}, B);
        next("dyn");
        conv(e, norm, l.ffn_fixed, x, conved, 0);
        next("conv");
        linear(e, l.gate, conved, Ref{gate_}, B);
        linear(e, l.up, conved, Ref{up_}, B);
        next("gate_up");
        set(e, 0, Ref{gate_});
        set(e, 1, Ref{up_});
        set(e, 2, Ref{glu_});
        threads(e, glu_p_, INK_DRAFT_FFN / 4u, B);
        next("glu");
        linear(e, l.down, Ref{glu_}, proj, B);
        next("down");
        conv(e, proj, l.ffn_fixed, x, x, 1);
        next("conv");
    }
    rms(e, x, final_norm_, out, B);
    next("rms");
    linear(e, select_, out, Ref{sel_}, B);
}

// ------------------------------------------------------------------ selection

void InkDraft::codebook_row(const DFlashTensorView *t, uint32_t row, float *out) const {
    constexpr uint32_t kBlocks = INK_DRAFT_RANK / 32u, kBytes = 34u;
    const auto *b = static_cast<const uint8_t *>([weights() contents]) + t->metal_offset + static_cast<uint64_t>(row) * kBlocks * kBytes;
    for (uint32_t i = 0; i < kBlocks; ++i, b += kBytes) {
        __fp16 d;
        std::memcpy(&d, b, 2);
        const auto *q = reinterpret_cast<const int8_t *>(b + 2);
        for (uint32_t j = 0; j < 32u; ++j) out[i * 32u + j] = static_cast<float>(d) * q[j];
    }
}

void InkDraft::lattice(uint32_t last, const Candidate *c, uint32_t stride, uint32_t n, q4_draft_lattice_t *out) const {
    constexpr uint32_t R = INK_DRAFT_RANK, K = INK_DRAFT_TOP_K;
    static_assert(K == Q4_DRAFT_CANDIDATES && INK_DRAFT_BLOCK - 1u == Q4_DRAFT_POSITIONS);
    const auto *sel = static_cast<const float *>([sel_ contents]);
    float from[R], to[K][R];
    *out = q4_draft_lattice_t{};
    out->n_positions = n;
    for (uint32_t p = 0; p < n; ++p, c += stride) {
        for (uint32_t j = 0; j < K; ++j) {
            if (c[j].token >= after_->rows || !std::isfinite(c[j].logit)) { // broken scores end the draft
                out->n_positions = p;
                return;
            }
            out->token[p][j] = c[j].token;
            codebook_row(after_, c[j].token, to[j]);
        }
        for (uint32_t i = 0; i < (p ? K : 1u); ++i) {
            codebook_row(before_, p ? out->token[p - 1u][i] : last, from);
            for (uint32_t d = 0; d < R; ++d) from[d] *= sel[(p + 1u) * R + d];
            for (uint32_t j = 0; j < K; ++j) {
                out->score[p][i][j] = softcap_ * std::tanh((c[j].logit + dot(from, to[j])) / softcap_);
            }
        }
    }
}

} // namespace q4hal
