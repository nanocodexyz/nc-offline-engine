#pragma once

#import <Metal/Metal.h>

#include "../include/qwen4_hal.h"
#include "../kernels/inkling_draft_abi.h"
#include "gguf_loader.hpp"

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4hal {

// The DFlash 2 drafter for Inkling 2. One pass over a block of eight rows, the last token and seven masks, proposes
// candidates for the next seven tokens; a selector then picks one path through them. The drafter attends to the
// target's hidden states at four depths, which every forward pass of the target leaves behind: see tap() and ingest().
class InkDraft {
public:
    struct Ref {
        __unsafe_unretained id<MTLBuffer> buf = nil;
        uint64_t off = 0;
    };
    // Scratch of the target that is free between its forward passes. Rows of 2304 and 5 * 2 * 1024 floats.
    struct Scratch {
        Ref context, context_norm, kv;
    };
    struct Target {
        __unsafe_unretained id<MTLBuffer> slot;
        uint32_t rows; // how many of the rows to store
    };

    InkDraft() = default;
    ~InkDraft() { unload(); }
    InkDraft(const InkDraft &) = delete;
    InkDraft &operator=(const InkDraft &) = delete;

    bool load(id<MTLDevice> device, const std::string &dir, std::string &err);
    void unload();
    // Pipelines and buffers; once, after the first load.
    bool prepare(id<MTLDevice> device, id<MTLLibrary> library, uint32_t tile, uint64_t slot_base, std::string &err);
    bool ready() const { return weights_ != nullptr && tap_ != nil; }

    id<MTLBuffer> weights() const { return (__bridge id<MTLBuffer>)weights_; }
    std::vector<id<MTLBuffer>> buffers() const { return {taps_, x_, norm_, dyn_, conv_, q_, k_, v_, own_, part_o_, part_l_, attn_, gate_, up_, glu_, proj_, sel_}; }
    const MappedFile &file() const { return map_; }
    uint32_t mask_token() const { return cfg_.mask_token_id; }

    // Index of the hidden state the target has before layer visit v, or -1.
    static int tap_before(uint32_t v) { return v == 5u ? 0 : v == 23u ? 1 : v == 41u ? 2 : -1; }
    static constexpr uint32_t kVisits = 48; // the last hidden state is the final one, after this many visits

    // Keeps one hidden state of M rows, in the slots (rows wait there for flush()) or in scratch for ingest().
    void tap(id<MTLComputeCommandEncoder> e, Ref x, uint32_t which, id<MTLBuffer> lanes, id<MTLBuffer> rows, uint32_t M, bool to_slot);
    // Projects rows of scratch into the context of the targets.
    void ingest(id<MTLComputeCommandEncoder> e, uint32_t start_pos, uint32_t M, const std::vector<Target> &targets, const Scratch &s);
    // The same for n rows that wait in a slot.
    void flush(id<MTLComputeCommandEncoder> e, id<MTLBuffer> slot, uint32_t start_pos, uint32_t n, const Scratch &s);

    // Input rows of a pass: normalized embeddings of the last token and seven masks.
    id<MTLBuffer> block() const { return x_; }
    // The layers, for a block that starts at pos with context rows before it. Final rows go to out, [8][2304].
    // mark ends a stage and returns the encoder to go on with.
    using Mark = std::function<id<MTLComputeCommandEncoder>(const char *)>;
    void forward(id<MTLComputeCommandEncoder> e, id<MTLBuffer> slot, uint32_t pos, uint32_t context, Ref out, const Mark &mark = nullptr);

    struct Candidate {
        float logit;
        uint32_t token;
    };
    // Scores the candidates of n rows (stride entries per row, best first) after token last: a candidate's logit plus an
    // edge from each candidate of the row before it.
    void lattice(uint32_t last, const Candidate *c, uint32_t stride, uint32_t n, q4_draft_lattice_t *out) const;

private:
    struct LayerWeights {
        const DFlashTensorView *in_norm, *post_norm, *q_norm, *k_norm, *q, *k, *v, *o, *gate, *up, *down;
        const DFlashTensorView *attn_fixed, *attn_dyn, *ffn_fixed, *ffn_dyn;
    };

    Ref ref(const DFlashTensorView *t) const { return Ref{weights(), t->metal_offset}; }
    void linear(id<MTLComputeCommandEncoder> e, const DFlashTensorView *w, Ref x, Ref y, uint32_t M);
    void rms(id<MTLComputeCommandEncoder> e, Ref x, const DFlashTensorView *w, Ref out, uint32_t M);
    void conv(id<MTLComputeCommandEncoder> e, Ref x, const DFlashTensorView *fixed, Ref residual, Ref out, uint32_t stage);
    void codebook_row(const DFlashTensorView *t, uint32_t row, float *out) const;

    DFlashConfig cfg_;
    float rates_[INK_DRAFT_HEAD_DIM / 2u] = {};
    std::unordered_map<std::string, DFlashTensorView> tensors_;
    MappedFile map_;
    void *weights_ = nullptr; // retained id<MTLBuffer>
    LayerWeights layers_[INK_DRAFT_LAYERS] = {};
    const DFlashTensorView *fc_ = nullptr, *context_norm_ = nullptr, *final_norm_ = nullptr;
    const DFlashTensorView *before_ = nullptr, *after_ = nullptr, *select_ = nullptr;
    float softcap_ = 0.0f;

    uint32_t tile_ = 0;
    uint64_t slot_base_ = 0;
    id<MTLComputePipelineState> tap_ = nil, pull_ = nil, store_ = nil, heads_ = nil, attn_p_ = nil, reduce_ = nil, conv_p_ = nil, glu_p_ = nil;
    id<MTLComputePipelineState> rms_ = nil, matvec_[4] = {}, splitk_[4] = {}, mma8_ = nil, mma8_narrow_ = nil, small_n_ = nil, tiled_ = nil, wide_ = nil;
    id<MTLBuffer> taps_ = nil, x_ = nil, norm_ = nil, dyn_ = nil, conv_ = nil, q_ = nil, k_ = nil, v_ = nil, own_ = nil;
    id<MTLBuffer> part_o_ = nil, part_l_ = nil, attn_ = nil, gate_ = nil, up_ = nil, glu_ = nil, proj_ = nil, sel_ = nil;
};

} // namespace q4hal
