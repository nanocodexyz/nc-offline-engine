#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "inkling_engine.hpp"
#include "inkling_loader.hpp"
#include "sampling.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <vector>

namespace q4hal {
namespace {

using Clock = std::chrono::steady_clock;

uint64_t us_since(Clock::time_point t0) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
}

constexpr uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

constexpr uint32_t kTile = 512;                          // most rows in one forward pass
constexpr uint32_t kSpecRows = Q4_MAX_SPEC_TOKENS + 8u;  // rows a speculative step may hold: one long lane, or eight short
constexpr uint32_t kLogitRows = 8;
constexpr uint32_t kMaxSplit = 16;
constexpr uint32_t kStages = 4;
constexpr uint32_t kBucketRows = 16;                     // from here on, experts multiply their rows together
constexpr uint32_t kBlockRows = 16;                      // from here on, attention takes 8 rows at a time
constexpr uint32_t kMaxTiles = kTile * INK_TOP_K / 32u + INK_EXPERTS;

struct Ref {
    __unsafe_unretained id<MTLBuffer> buf = nil;
    uint64_t off = 0;
    Ref at(uint64_t bytes) const { return Ref{buf, off + bytes}; }
};

struct Layer {
    const InkTensor *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *gate = nullptr, *rel = nullptr, *sink = nullptr;
    const InkTensor *q_clip = nullptr, *rel_clip = nullptr, *rel_bias = nullptr;
    const InkTensor *k_conv = nullptr, *v_conv = nullptr, *attn_conv = nullptr, *ffn_conv = nullptr;
    const InkTensor *k_dyn = nullptr, *v_dyn = nullptr;
    const InkTensor *in_norm[3] = {};                    // q, k, v; one shared norm in sliding layers
    const InkTensor *attn_query = nullptr, *ffn_query = nullptr;
    const InkTensor *ffn_norm = nullptr, *router = nullptr, *router_bias = nullptr, *gate_up = nullptr, *down = nullptr;
    const InkTensor *msg_query = nullptr, *ctrl_down[4] = {}, *ctrl_gain[4] = {}, *ctrl_forget[4] = {};
};

// One pass of one stored layer. The states mixed over depth live in six slots: the embedding, the prelude output, and
// two generations each of the first core block's output and of the core output.
struct Visit {
    uint32_t layer = 0;
    uint32_t ip = 0;
    uint32_t index = 0;          // convolution state
    uint32_t kv = 0;             // ring index, or index within a KV page for full attention
    bool full = false;
    bool ctrl = false;           // later passes take messages from the pass before
    int32_t push = -1;           // slot of the state that starts a block here
    bool push_ready = false;     // that slot already holds it
    int32_t save_out = -1;       // slot for the normalized output, after the last core layer
    std::vector<uint32_t> before; // states of the attention mix
    std::vector<uint32_t> after;  // states of the FFN mix
    uint32_t bank[2] = {};
};

enum class Mode { Direct, Chunk, Spec };

struct Batch {
    Mode mode = Mode::Direct;
    uint32_t M = 0;
    uint32_t n_lanes = 0;
    uint32_t max_pos = 0;        // highest position in the batch
    bool checkpoint = false;
    id<MTLBuffer> tokens = nil, rows = nil, lanes = nil, cp_lanes = nil, pages = nil;
};

struct PrefixHeader {
    char magic[8];               // "INKKV001"
    uint32_t version;
    uint32_t loops;
    uint32_t n_kv_pages;
    uint32_t kv_page_bytes;
    uint64_t slot_bytes;
    uint64_t model_bytes;        // size of the GGUF the state belongs to
    uint64_t pad;
};
static_assert(sizeof(PrefixHeader) == 48);

bool write_all(int fd, const uint8_t *p, uint64_t n) {
    while (n > 0) {
        const ssize_t k = ::write(fd, p, static_cast<size_t>(std::min<uint64_t>(n, 32ULL << 20)));
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        p += k;
        n -= static_cast<uint64_t>(k);
    }
    return true;
}

bool read_all(int fd, uint8_t *p, uint64_t n) {
    while (n > 0) {
        const ssize_t k = ::read(fd, p, static_cast<size_t>(std::min<uint64_t>(n, 32ULL << 20)));
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        p += k;
        n -= static_cast<uint64_t>(k);
    }
    return true;
}

} // namespace

struct InklingEngine::Impl {
    mutable std::mutex mu;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    // Kernels shared with the Qwen backend
    id<MTLComputePipelineState> matvec_q8[4] = {}, matvec_q8_splitk[4] = {}, matvec_f32_splitk[4] = {};
    id<MTLComputePipelineState> gemm_q8_tiled = nil, gemm_q8_64 = nil, gemm_q8_small_n = nil, gemm_f32_tiled = nil;
    id<MTLComputePipelineState> embed_q8 = nil, topk_blocks = nil, topk64 = nil;
    // Inkling kernels
    id<MTLComputePipelineState> rms_norm = nil, mix = nil, ctrl_down = nil, ctrl_apply = nil, q_prep = nil, kv_conv = nil;
    id<MTLComputePipelineState> out_conv = nil, conv_mix = nil, conv_commit = nil, ring_commit = nil, attn_row[3] = {}, attn_block[3] = {}, attn_reduce = nil;
    id<MTLComputePipelineState> ctrl_concat = nil, ctrl_finish = nil;
    id<MTLComputePipelineState> route = nil, gate_up_iq4 = nil, gate_up_q8 = nil, down_iq4 = nil, down_q8 = nil;
    id<MTLComputePipelineState> bucket_sort = nil, tile_gate_up_iq4 = nil, tile_gate_up_q8 = nil, tile_down_iq4 = nil, tile_down_q8 = nil;
    id<MTLComputePipelineState> reduce_routes = nil;

    InkStore store;
    Layer layers[INK_LAYERS];
    const InkTensor *tok_embd = nullptr, *tok_norm = nullptr, *output = nullptr, *output_norm = nullptr, *output_query = nullptr;

    uint32_t loops = 0;
    std::vector<Visit> visits;
    std::vector<uint32_t> final_states;
    uint32_t n_full = 0, n_sliding = 0;

    uint32_t max_kv_pages = 0, max_slots = 0;
    uint64_t page_bytes = 0, ring_base = 0, slot_bytes = 0;
    id<MTLBuffer> kv_pool = nil;
    std::vector<id<MTLBuffer>> slots; // allocated on first use

    // Scratch, [kTile rows] unless noted
    id<MTLBuffer> b_cur = nil, b_states = nil, b_msgs = nil, b_in = nil, b_ctl = nil, b_ffn_in = nil, b_gate64 = nil;
    id<MTLBuffer> b_q = nil, b_gate = nil, b_rel = nil, b_sink = nil, b_kdyn = nil, b_vdyn = nil, b_attn = nil;
    id<MTLBuffer> b_part_o = nil, b_part_l = nil, b_router = nil, b_ids = nil, b_weights = nil, b_inter = nil, b_final = nil;
    id<MTLBuffer> b_offsets = nil, b_sorted = nil, b_tiles = nil, b_tile_args = nil, b_route_out = nil; // bucketed experts
    id<MTLBuffer> b_raw = nil;       // convolution inputs: K, V, attention output, FFN output
    id<MTLBuffer> b_chunk = nil;     // K and V of the sliding layers before they enter the ring
    id<MTLBuffer> b_raw_tape = nil;  // the same two for every visit, kept until a speculative step is verified
    id<MTLBuffer> b_chunk_tape = nil;
    id<MTLBuffer> b_logits = nil, b_topk_keys = nil, b_topk = nil;
    id<MTLBuffer> b_rel_pad = nil;   // bias table of every layer between INK_REL_PAD zero rows
    float rel_norm[INK_LAYERS] = {}; // largest row norm of each bias table
    static constexpr uint64_t kRelPadRows = INK_EXTENT + 2u * INK_REL_PAD;
    uint64_t kv_bytes = 0, scratch_bytes = 0;

    struct Stage {
        id<MTLBuffer> tokens = nil, rows = nil, lanes = nil, cp_lanes = nil, pages = nil;
        id<MTLCommandBuffer> cb = nil;
    };
    Stage stages[kStages];
    uint32_t stage_next = 0;
    id<MTLCommandBuffer> last_cb = nil;

    // The next decode step, encoded while the GPU ran the last one. Its tokens, rows, lanes and pages are filled in
    // when it is used. Anything that breaks the run of decode steps throws it away.
    struct Prepared {
        id<MTLCommandBuffer> cb = nil;
        Stage *stage = nullptr;
        std::vector<id<MTLBuffer>> slots;
        uint32_t full_split = 0;
        uint32_t sliding_split = 0;
    };
    Prepared prepared;

    id<MTLResidencySet> state_set = nil, weight_set = nil;
    bool residency_held = false;
    bool weights_loaded = false;
    std::atomic<uint64_t> stat_prefill{0}, stat_decode{0};

    std::string dump_dir; // INK_DUMP: writes every visit's tensors there, for comparison with the reference
    uint32_t dump_seq = 0;
    bool timing = false;   // INK_TIMING: prints GPU, encoding and total time of every decode step
    bool profile = false;  // INK_PROFILE: runs every stage in its own command buffer and prints GPU time per stage
    std::map<std::string, std::pair<double, uint32_t>> stage_ms;

    // ------------------------------------------------------------------ setup

    bool pipeline(const char *name, id<MTLComputePipelineState> __strong &out, std::string &err,
                  MTLFunctionConstantValues *constants = nil) {
        NSError *e = nil;
        NSString *ns = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = constants ? [library newFunctionWithName:ns constantValues:constants error:&e]
                                       : [library newFunctionWithName:ns];
        if (fn) out = [device newComputePipelineStateWithFunction:fn error:&e];
        if (!fn || !out) {
            err = std::string("cannot build Metal kernel ") + name + ": " +
                  (e ? [[e localizedDescription] UTF8String] : "not in the metallib");
            return false;
        }
        return true;
    }

    bool load_pipelines(std::string &err) {
        const char *suffix[4] = {"_m1", "_m2", "_m4", "_m8"};
        for (int i = 0; i < 4; ++i) {
            if (!pipeline((std::string("matvec_q8_0") + suffix[i]).c_str(), matvec_q8[i], err) ||
                !pipeline((std::string("matvec_q8_0_splitk") + suffix[i]).c_str(), matvec_q8_splitk[i], err) ||
                !pipeline((std::string("matvec_f32_splitk") + suffix[i]).c_str(), matvec_f32_splitk[i], err)) {
                return false;
            }
        }
        for (uint32_t m = 0; m < 3; ++m) {
            MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
            [fc setConstantValue:&m type:MTLDataTypeUInt atIndex:0];
            if (!pipeline("ink_attn_row", attn_row[m], err, fc) || !pipeline("ink_attn_block", attn_block[m], err, fc)) return false;
        }
        return pipeline("gemm_q8_0_tiled", gemm_q8_tiled, err) && pipeline("gemm_q8_0_64x64_128t", gemm_q8_64, err) &&
               pipeline("gemm_q8_0_small_n", gemm_q8_small_n, err) && pipeline("gemm_f32_tiled", gemm_f32_tiled, err) &&
               pipeline("embed_q8_0_f32", embed_q8, err) && pipeline("logits_topk_blocks", topk_blocks, err) &&
               pipeline("logits_topk64", topk64, err) && pipeline("ink_rms_norm", rms_norm, err) &&
               pipeline("ink_mix", mix, err) && pipeline("ink_ctrl_down", ctrl_down, err) &&
               pipeline("ink_ctrl_apply", ctrl_apply, err) && pipeline("ink_ctrl_concat", ctrl_concat, err) &&
               pipeline("ink_ctrl_finish", ctrl_finish, err) && pipeline("ink_q_prep", q_prep, err) &&
               pipeline("ink_kv_conv", kv_conv, err) && pipeline("ink_out_conv", out_conv, err) && pipeline("ink_conv_mix", conv_mix, err) &&
               pipeline("ink_conv_commit", conv_commit, err) && pipeline("ink_ring_commit", ring_commit, err) &&
               pipeline("ink_attn_reduce", attn_reduce, err) && pipeline("ink_route", route, err) &&
               pipeline("ink_moe_gate_up_iq4", gate_up_iq4, err) && pipeline("ink_moe_gate_up_q8", gate_up_q8, err) &&
               pipeline("ink_moe_down_iq4", down_iq4, err) && pipeline("ink_moe_down_q8", down_q8, err) &&
               pipeline("moe_bucket_sort_tiles", bucket_sort, err) && pipeline("moe_prefill_reduce_routes", reduce_routes, err) &&
               pipeline("ink_tile_gate_up_iq4", tile_gate_up_iq4, err) && pipeline("ink_tile_gate_up_q8", tile_gate_up_q8, err) &&
               pipeline("ink_tile_down_iq4", tile_down_iq4, err) && pipeline("ink_tile_down_q8", tile_down_q8, err);
    }

    bool resolve_tensors(std::string &err) {
        const auto need = [&](const InkTensor *&out, const std::string &name, std::initializer_list<uint64_t> dims,
                              std::initializer_list<GgmlType> types) {
            out = store.find(name);
            if (!out) {
                err = "missing tensor '" + name + "'";
                return false;
            }
            uint32_t d = 0;
            for (uint64_t want : dims) {
                if (out->dims[d++] != want) {
                    err = "tensor '" + name + "' has an unexpected shape";
                    return false;
                }
            }
            if (std::find(types.begin(), types.end(), out->type) == types.end()) {
                err = "tensor '" + name + "' has an unsupported type";
                return false;
            }
            return true;
        };
        const auto f32 = {GgmlType::F32};
        const auto q8 = {GgmlType::Q8_0};
        const auto experts = {GgmlType::IQ4_NL, GgmlType::Q8_0};
        const uint64_t H = INK_HIDDEN;
        tok_embd = store.find("token_embd.weight");
        const uint64_t padded = tok_embd ? tok_embd->dims[1] : 0;
        if (padded < store.config().vocab || store.config().vocab > Q4_TOPK_BLOCK * Q4_TOPK_MAX_BLOCKS) {
            err = "unsupported vocabulary size";
            return false;
        }
        if (!need(tok_embd, "token_embd.weight", {H, padded}, q8) || !need(tok_norm, "token_embd_norm.weight", {H}, f32) ||
            !need(output, "output.weight", {H, padded}, q8) || !need(output_norm, "output_norm.weight", {H}, f32) ||
            !need(output_query, "output_res_query.weight", {H}, f32)) {
            return false;
        }
        for (uint32_t i = 0; i < INK_LAYERS; ++i) {
            Layer &l = layers[i];
            l = Layer{};
            const std::string b = "blk." + std::to_string(i) + ".";
            const bool full = i % INK_BLOCK == INK_BLOCK - 1u;
            bool ok = need(l.q, b + "attn_q.weight", {H, INK_Q_DIM}, q8) && need(l.k, b + "attn_k.weight", {H, INK_KV_DIM}, q8) &&
                      need(l.v, b + "attn_v.weight", {H, INK_KV_DIM}, q8) && need(l.o, b + "attn_output.weight", {INK_Q_DIM, H}, q8) &&
                      need(l.gate, b + "attn_gate.weight", {H, INK_Q_DIM}, q8) && need(l.rel, b + "attn_rel.weight", {H, INK_REL_DIM}, q8) &&
                      need(l.sink, b + "attn_sink_proj.weight", {H, INK_Q_HEADS}, q8) &&
                      need(l.q_clip, b + "attn_q_clip.weight", {INK_HEAD_DIM, INK_Q_HEADS}, f32) &&
                      need(l.rel_clip, b + "attn_rel_clip.weight", {INK_REL, INK_Q_HEADS}, f32) &&
                      need(l.rel_bias, b + "attn_rel_bias.weight", {INK_REL, INK_EXTENT}, f32) &&
                      need(l.k_conv, b + "attn_k_conv.weight", {INK_CONV_K, INK_KV_DIM}, f32) &&
                      need(l.v_conv, b + "attn_v_conv.weight", {INK_CONV_K, INK_KV_DIM}, f32) &&
                      need(l.attn_conv, b + "attn_post_conv.weight", {INK_CONV_K, H}, f32) &&
                      need(l.ffn_conv, b + "ffn_post_conv.weight", {INK_CONV_K, H}, f32) &&
                      need(l.ffn_query, b + "ffn_res_query.weight", {H}, f32) && need(l.ffn_norm, b + "ffn_norm.weight", {H}, f32) &&
                      need(l.router, b + "ffn_gate_inp.weight", {H, INK_EXPERTS}, f32) &&
                      need(l.router_bias, b + "exp_probs_b.bias", {INK_EXPERTS}, f32) &&
                      need(l.gate_up, b + "ffn_gate_up_exps.weight", {H, 2 * INK_FFN, INK_EXPERTS}, experts) &&
                      need(l.down, b + "ffn_down_exps.weight", {INK_FFN, H, INK_EXPERTS}, experts);
            if (ok && full) {
                ok = need(l.in_norm[0], b + "attn_q_inp_norm.weight", {H}, f32) &&
                     need(l.in_norm[1], b + "attn_k_inp_norm.weight", {H}, f32) &&
                     need(l.in_norm[2], b + "attn_v_inp_norm.weight", {H}, f32) &&
                     need(l.k_dyn, b + "attn_k_conv_proj.weight", {H, INK_CONV_K * INK_KV_HEADS}, q8) &&
                     need(l.v_dyn, b + "attn_v_conv_proj.weight", {H, INK_CONV_K * INK_KV_HEADS}, q8);
            } else if (ok) {
                ok = need(l.in_norm[0], b + "attn_norm.weight", {H}, f32);
                l.in_norm[1] = l.in_norm[2] = l.in_norm[0];
            }
            if (ok && i > 0) ok = need(l.attn_query, b + "attn_res_query.weight", {H, full ? 3u : 1u}, f32);
            if (ok && i >= INK_CORE_START && i < INK_CORE_END) {
                const char *names[4] = {"q", "k", "v", "ffn"};
                ok = need(l.msg_query, b + "loop_msg_query.weight", {H, INK_CTRLS}, f32);
                for (int c = 0; c < 4 && ok; ++c) {
                    const std::string p = b + "loop_" + names[c] + "_ctrl_";
                    ok = need(l.ctrl_down[c], p + "down.weight", {2 * H, INK_GATE_RANK}, f32) &&
                         need(l.ctrl_gain[c], p + "gain.weight", {INK_GATE_RANK, H}, f32) &&
                         need(l.ctrl_forget[c], p + "forget.weight", {INK_GATE_RANK, H}, f32);
                }
            }
            if (!ok) return false;
        }
        return true;
    }

    void plan_visits() {
        visits.clear();
        n_full = n_sliding = 0;
        std::vector<uint32_t> blocks;
        const auto add = [&](uint32_t ip, uint32_t pass) {
            Visit v;
            v.layer = v.ip = ip;
            v.index = static_cast<uint32_t>(visits.size());
            v.full = ip % INK_BLOCK == INK_BLOCK - 1u;
            v.kv = v.full ? n_full++ : n_sliding++;
            v.ctrl = pass > 0;
            if (v.ctrl) {
                v.bank[0] = 2u + ((pass - 1u) & 1u);
                v.bank[1] = 4u + ((pass - 1u) & 1u);
            }
            v.before = blocks;
            if (ip % INK_BLOCK == 0u) {
                const uint32_t last = (loops - 1u) & 1u;
                const uint32_t slot = ip == 0u ? 0u : ip == INK_CORE_START ? 1u : ip == INK_CORE_END ? 4u + last : 2u + (pass & 1u);
                v.push = static_cast<int32_t>(slot);
                v.push_ready = (ip == INK_CORE_START && pass > 0u) || ip == INK_CORE_END;
                blocks.push_back(slot);
                v.before = blocks; // the current state is this block
            }
            v.after = blocks;
            if (ip == INK_CORE_END - 1u) v.save_out = static_cast<int32_t>(4u + (pass & 1u));
            visits.push_back(std::move(v));
        };
        for (uint32_t ip = 0; ip < INK_CORE_START; ++ip) add(ip, 0);
        const std::vector<uint32_t> prelude = blocks;
        for (uint32_t pass = 0; pass < loops; ++pass) {
            blocks = prelude;
            for (uint32_t ip = INK_CORE_START; ip < INK_CORE_END; ++ip) add(ip, pass);
        }
        for (uint32_t ip = INK_CORE_END; ip < INK_LAYERS; ++ip) add(ip, 0);
        final_states = blocks;
    }

    id<MTLBuffer> alloc(uint64_t bytes, uint64_t &total, std::string &err, bool is_private = false) {
        id<MTLBuffer> b = [device newBufferWithLength:std::max<uint64_t>(bytes, 64)
                                              options:is_private ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared];
        if (!b) {
            if (err.empty()) err = "Metal cannot allocate " + std::to_string(bytes) + " bytes";
            return nil;
        }
        total += bytes;
        return b;
    }

    bool alloc_scratch(std::string &err) {
        const uint64_t T = kTile, f = sizeof(float), H = INK_HIDDEN;
        scratch_bytes = 0;
        const auto make = [&](id<MTLBuffer> __strong &b, uint64_t bytes) {
            b = alloc(bytes, scratch_bytes, err);
            return b != nil;
        };
        bool ok = make(b_cur, T * H * f) && make(b_states, 6 * T * H * f) && make(b_msgs, INK_CTRLS * T * H * f) &&
                  make(b_in, 3 * T * H * f) && make(b_ctl, 3 * T * H * f) && make(b_ffn_in, 2 * T * H * f) &&
                  make(b_gate64, INK_CTRLS * T * INK_GATE_RANK * f) && make(b_q, T * INK_Q_DIM * f) && make(b_gate, T * INK_Q_DIM * f) &&
                  make(b_rel, T * INK_REL_DIM * f) && make(b_sink, T * INK_Q_HEADS * f) && make(b_kdyn, T * 32 * f) &&
                  make(b_vdyn, T * 32 * f) && make(b_attn, T * INK_Q_DIM * f) &&
                  make(b_part_o, std::max<uint64_t>(T, 8 * kMaxSplit) * INK_Q_DIM * f) &&
                  make(b_part_l, std::max<uint64_t>(T, 8 * kMaxSplit) * INK_Q_HEADS * f) && make(b_router, T * INK_EXPERTS * f) &&
                  make(b_ids, T * INK_TOP_K * 4) && make(b_weights, T * INK_TOP_K * f) && make(b_inter, T * INK_TOP_K * INK_FFN * f) &&
                  make(b_final, T * H * f) &&
                  make(b_offsets, 257 * 4) && make(b_sorted, T * INK_TOP_K * 12) && make(b_tiles, kMaxTiles * 12) && make(b_tile_args, 32) &&
                  make(b_route_out, T * INK_TOP_K * H * f) && make(b_raw, T * INK_CONV_CH * f) && make(b_chunk, T * 2 * INK_KV_DIM * 2) &&
                  make(b_logits, static_cast<uint64_t>(kLogitRows) * store.config().vocab * f) &&
                  make(b_topk_keys, static_cast<uint64_t>(kLogitRows) * Q4_TOPK_MAX_BLOCKS * 4) &&
                  make(b_topk, static_cast<uint64_t>(kSpecRows) * 64 * sizeof(Q4TopKCandidate));
        ok = ok && make(b_rel_pad, INK_LAYERS * kRelPadRows * INK_REL * f);
        for (uint32_t i = 0; i < INK_LAYERS && ok; ++i) {
            const Ref src = ref(layers[i].rel_bias);
            const auto *t = reinterpret_cast<const float *>(static_cast<const uint8_t *>([src.buf contents]) + src.off);
            std::memcpy(static_cast<float *>([b_rel_pad contents]) + (i * kRelPadRows + INK_REL_PAD) * INK_REL, t, INK_EXTENT * INK_REL * f);
            for (uint32_t d = 0; d < INK_EXTENT; ++d) {
                double n = 0.0;
                for (uint32_t k = 0; k < INK_REL; ++k) n += double(t[d * INK_REL + k]) * t[d * INK_REL + k];
                rel_norm[i] = std::max(rel_norm[i], static_cast<float>(std::sqrt(n)));
            }
        }
        for (Stage &s : stages) {
            ok = ok && make(s.tokens, T * 4) && make(s.rows, T * sizeof(InkRow)) && make(s.lanes, INK_MAX_LANES * sizeof(InkLane)) &&
                 make(s.cp_lanes, INK_MAX_LANES * sizeof(InkLane)) &&
                 make(s.pages, static_cast<uint64_t>(INK_MAX_LANES) * max_kv_pages * 4);
        }
        return ok;
    }

    // The first step with drafts pays for this; many sessions never have one.
    bool alloc_tapes(std::string &err) {
        if (b_raw_tape && b_chunk_tape) return true;
        b_raw_tape = alloc(static_cast<uint64_t>(visits.size()) * kSpecRows * INK_CONV_CH * sizeof(float), scratch_bytes, err);
        b_chunk_tape = alloc(static_cast<uint64_t>(n_sliding) * kSpecRows * 2 * INK_KV_DIM * 2, scratch_bytes, err);
        if (!b_raw_tape || !b_chunk_tape) return false;
        if (state_set) {
            [state_set addAllocation:b_raw_tape];
            [state_set addAllocation:b_chunk_tape];
            [state_set commit];
        }
        return true;
    }

    // ------------------------------------------------------------------ slots and residency

    id<MTLBuffer> slot(uint32_t id, std::string &err) {
        if (!slots[id]) {
            uint64_t unused = 0;
            slots[id] = alloc(slot_bytes, unused, err);
            if (!slots[id]) return nil;
            std::memset([slots[id] contents], 0, static_cast<size_t>(ring_base));
            if (state_set) {
                [state_set addAllocation:slots[id]];
                [state_set commit];
            }
        }
        return slots[id];
    }

    void build_residency_sets() {
        MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
        state_set = [device newResidencySetWithDescriptor:d error:nil];
        weight_set = [device newResidencySetWithDescriptor:d error:nil];
        for (void *p : store.buffers()) [weight_set addAllocation:(__bridge id<MTLBuffer>)p];
        [weight_set commit];
        for (id<MTLBuffer> b : {kv_pool, b_cur, b_states, b_msgs, b_in, b_ctl, b_ffn_in, b_gate64, b_q, b_gate, b_rel, b_sink,
                                b_kdyn, b_vdyn, b_attn, b_part_o, b_part_l, b_router, b_ids, b_weights, b_inter, b_final, b_raw,
                                b_sorted, b_tiles, b_route_out, b_rel_pad,
                                b_chunk, b_raw_tape, b_chunk_tape, b_logits, b_topk_keys, b_topk}) {
            if (b) [state_set addAllocation:b];
        }
        for (id<MTLBuffer> b : slots) {
            if (b) [state_set addAllocation:b];
        }
        [state_set commit];
    }

    void drain() {
        prepared = Prepared{};
        for (Stage &s : stages) {
            if (s.cb) [s.cb waitUntilCompleted];
            s.cb = nil;
        }
        if (last_cb) [last_cb waitUntilCompleted];
        last_cb = nil;
    }

    void unwire() {
        drain();
        if (residency_held) {
            [weight_set endResidency];
            [state_set endResidency];
        }
        residency_held = false;
    }

    void clear_residency_sets() {
        unwire();
        for (id<MTLResidencySet> set : {weight_set, state_set}) {
            [set removeAllAllocations];
            [set commit];
        }
        weight_set = nil;
        state_set = nil;
    }

    // ------------------------------------------------------------------ encoding

    // A concurrent compute encoder. Dispatches between two barriers may overlap.
    struct Enc {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> e = nil;
        const Batch *batch = nullptr;
        std::vector<id<MTLBuffer>> indirect; // slot buffers, reached through addresses in the lane table

        void begin() {
            e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (id<MTLBuffer> b : indirect) [e useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        }
        void end() {
            [e endEncoding];
            e = nil;
        }
        void barrier() { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
        void set(uint32_t i, Ref r) { [e setBuffer:r.buf offset:r.off atIndex:i]; }
        void set(uint32_t i, id<MTLBuffer> b, uint64_t off = 0) { [e setBuffer:b offset:off atIndex:i]; }
        template <typename T> void bytes(uint32_t i, const T &v) { [e setBytes:&v length:sizeof(v) atIndex:i]; }
        void run(id<MTLComputePipelineState> p, uint32_t x, uint32_t y, uint32_t z, uint32_t threads) {
            [e setComputePipelineState:p];
            [e dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }
        void run_indirect(id<MTLComputePipelineState> p, id<MTLBuffer> args, uint64_t off, uint32_t threads) {
            [e setComputePipelineState:p];
            [e dispatchThreadgroupsWithIndirectBuffer:args indirectBufferOffset:off threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }
    };

    Ref ref(const InkTensor *t) const { return Ref{(__bridge id<MTLBuffer>)store.buffers()[t->buf], t->buf_off}; }
    static Ref ref(id<MTLBuffer> b, uint64_t off = 0) { return Ref{b, off}; }

    void linear(Enc &c, const InkTensor *w, Ref x, Ref y, uint32_t M) {
        const uint32_t K = static_cast<uint32_t>(w->dims[0]);
        const uint32_t N = w == output ? store.config().vocab : static_cast<uint32_t>(w->dims[1]);
        Q4MatmulParams p{M, N, K, N, 0, K, 0, 0};
        c.set(0, ref(w));
        c.set(1, x);
        c.set(2, y);
        c.bytes(3, p);
        const uint32_t mb = M <= 1u ? 0u : M == 2u ? 1u : M <= 4u ? 2u : 3u;
        if (w->type == GgmlType::F32) {
            if (M <= 8u) c.run(matvec_f32_splitk[mb], N, 1, 1, 128);
            else c.run(gemm_f32_tiled, div_up(N, 64), div_up(M, 32), 1, 128);
        } else if (M <= 8u) {
            if (N <= 512u) c.run(matvec_q8_splitk[mb], N, 1, 1, 128);
            else c.run(matvec_q8[mb], div_up(N, 4), 1, 1, mb == 3u ? 128 : 64);
        } else if (N <= 512u && M < 256u) {
            c.run(gemm_q8_small_n, div_up(N, 32), div_up(M, 16), 1, 128);
        } else if (N >= 1024u && M >= 96u) {
            c.run(gemm_q8_64, div_up(M, 64), div_up(N, 64), 1, 128);
        } else {
            c.run(gemm_q8_tiled, div_up(N, 64), div_up(M, 32), 1, 128);
        }
    }

    void gemm_f32(Enc &c, Ref w, Ref x, Ref y, uint32_t M, uint32_t N, uint32_t K) {
        Q4MatmulParams p{M, N, K, N, 0, K, 0, 0};
        c.set(0, w);
        c.set(1, x);
        c.set(2, y);
        c.bytes(3, p);
        c.run(gemm_f32_tiled, div_up(N, 64), div_up(M, 32), 1, 128);
    }

    void norm(Enc &c, Ref x, const InkTensor *w, Ref out, uint32_t M) {
        InkNormParams p{M, w ? 1u : 0u, store.config().rms_eps, 0};
        c.set(0, x);
        c.set(1, w ? ref(w) : x);
        c.set(2, out);
        c.bytes(3, p);
        c.run(rms_norm, M, 1, 1, 64);
    }

    // norms: weights applied to the result per query, or nullptr
    void mix_depth(Enc &c, const std::vector<uint32_t> &ids, bool with_cur, const InkTensor *query, uint32_t n_query,
                   const InkTensor *const *norms, Ref out, uint32_t M) {
        InkMixParams p{};
        p.M = M;
        p.stride_rows = kTile;
        p.n_static = static_cast<uint32_t>(ids.size());
        p.n_query = n_query;
        p.has_cur = with_cur ? 1u : 0u;
        p.has_norm = norms ? 1u : 0u;
        for (size_t i = 0; i < ids.size(); ++i) p.ids[i] = ids[i];
        Ref base = ref(query);
        if (norms) {
            base = Ref{ref(norms[0]).buf, 0};
            for (uint32_t i = 0; i < n_query; ++i) p.norm_off[i] = static_cast<uint32_t>(norms[i]->buf_off / 4);
        }
        c.set(0, b_states);
        c.set(1, b_cur);
        c.set(2, ref(query));
        c.set(3, out);
        c.set(4, base);
        c.bytes(5, p);
        c.run(mix, M, n_query, 1, 192);
    }

    // in and tmp: [count][kTile][2304]; with shared_in every controller reads the first one. Returns where the
    // normalized results are: [count][kTile][2304].
    Ref control(Enc &c, const Layer &l, uint32_t first, uint32_t count, bool shared_in, Ref in, Ref tmp, const InkTensor *const *norms, uint32_t M) {
        InkCtrlParams p{};
        p.M = M;
        p.stride_rows = kTile;
        p.first = first;
        p.count = count;
        p.shared_in = shared_in ? 1u : 0u;
        for (uint32_t i = 0; i < INK_CTRLS; ++i) {
            p.down_off[i] = static_cast<uint32_t>(l.ctrl_down[i]->buf_off / 4);
            p.gain_off[i] = static_cast<uint32_t>(l.ctrl_gain[i]->buf_off / 4);
            p.forget_off[i] = static_cast<uint32_t>(l.ctrl_forget[i]->buf_off / 4);
        }
        for (uint32_t i = 0; i < count; ++i) p.norm_off[i] = static_cast<uint32_t>(norms[i]->buf_off / 4);
        const Ref weights{ref(l.ctrl_down[0]).buf, 0};
        const uint64_t stride = static_cast<uint64_t>(kTile) * INK_HIDDEN * sizeof(float);
        const uint64_t gate_stride = static_cast<uint64_t>(kTile) * INK_GATE_RANK * sizeof(float);
        if (M > 8u) {
            // The expert buffers are free at this point: 8 and 4 rows of 2304 per token.
            const Ref wide = ref(b_route_out), gain = ref(b_inter), out = count == 1u ? in : wide;
            c.set(0, in);
            c.set(1, b_msgs);
            c.set(2, wide);
            c.bytes(3, p);
            c.run(ctrl_concat, M, count, 1, 64);
            c.barrier();
            for (uint32_t i = 0; i < count; ++i) {
                gemm_f32(c, ref(l.ctrl_down[first + i]), wide.at(2 * i * stride), ref(b_gate64, i * gate_stride), M, INK_GATE_RANK, 2 * INK_HIDDEN);
            }
            c.barrier();
            for (uint32_t i = 0; i < count; ++i) {
                gemm_f32(c, ref(l.ctrl_gain[first + i]), ref(b_gate64, i * gate_stride), gain.at(i * stride), M, INK_HIDDEN, INK_GATE_RANK);
                gemm_f32(c, ref(l.ctrl_forget[first + i]), ref(b_gate64, i * gate_stride), tmp.at(i * stride), M, INK_HIDDEN, INK_GATE_RANK);
            }
            c.barrier();
            c.set(0, in);
            c.set(1, b_msgs);
            c.set(2, gain);
            c.set(3, tmp);
            c.set(4, weights);
            c.set(5, out);
            c.bytes(6, p);
            c.run(ctrl_finish, M, count, 1, 64);
            return out;
        }
        c.set(0, in);
        c.set(1, b_msgs);
        c.set(2, weights);
        c.set(3, b_gate64);
        c.bytes(4, p);
        c.run(ctrl_down, INK_GATE_RANK / 4u, M, count, 128);
        c.barrier();
        c.set(0, in);
        c.set(1, b_msgs);
        c.set(2, weights);
        c.set(3, b_gate64);
        c.bytes(4, p);
        c.set(5, tmp);
        c.run(ctrl_apply, INK_HIDDEN / 128u, M, count, 128);
        c.barrier();
        for (uint32_t i = 0; i < count; ++i) norm(c, tmp.at(i * stride), norms[i], in.at(i * stride), M);
        return in;
    }

    static uint32_t key_splits(bool full, uint32_t max_pos, uint32_t M) {
        const uint32_t keys = full ? max_pos + 1u : std::min(max_pos + 1u, INK_WINDOW);
        return M <= 8u ? std::clamp(div_up(keys, 256u * M), 1u, kMaxSplit) : 1u;
    }

    InkVisitParams visit_params(const Visit &v, const Batch &b) const {
        InkVisitParams p{};
        p.M = b.M;
        p.n_lanes = b.n_lanes;
        p.visit = v.index;
        p.kv_index = v.kv;
        p.n_kv_visits = n_full;
        p.ring_base = static_cast<uint32_t>(ring_base);
        p.stride_rows = b.mode == Mode::Spec ? kSpecRows : kTile;
        p.kv_mode = v.full ? INK_KV_PAGE : b.mode == Mode::Direct ? INK_KV_RING : INK_KV_CHUNK;
        p.inline_state = b.mode == Mode::Direct ? 1u : 0u;
        p.clip = store.config().qk_clip;
        return p;
    }

    Ref raw_input(const Visit &v, const Batch &b, uint32_t channel_off) const {
        if (b.mode != Mode::Spec) return ref(b_raw, static_cast<uint64_t>(kTile) * channel_off * 4);
        return ref(b_raw_tape, (static_cast<uint64_t>(v.index) * INK_CONV_CH + channel_off) * kSpecRows * 4);
    }

    Ref chunk_kv(const Visit &v, const Batch &b) const {
        if (b.mode != Mode::Spec) return ref(b_chunk);
        return ref(b_chunk_tape, static_cast<uint64_t>(v.kv) * kSpecRows * 2 * INK_KV_DIM * 2);
    }

    void commit_conv(Enc &c, const Visit &v, const Batch &b, uint32_t channel_off, uint32_t channels, id<MTLBuffer> lanes) {
        InkVisitParams p = visit_params(v, b);
        p.channels = channels;
        p.channel_off = channel_off;
        c.set(0, raw_input(v, b, channel_off));
        c.set(1, lanes);
        c.bytes(2, p);
        c.run(conv_commit, div_up(channels, 256), b.n_lanes, 1, 64);
    }

    void commit_ring(Enc &c, const Visit &v, const Batch &b, id<MTLBuffer> lanes) {
        c.set(0, chunk_kv(v, b));
        c.set(1, lanes);
        c.set(2, b.rows);
        c.bytes(3, visit_params(v, b));
        c.run(ring_commit, 2 * INK_KV_HEADS, b.M, 1, 32);
    }

    // Commits what a chunk leaves behind, into the slot and into the checkpoint slot.
    template <typename F> void each_target(const Batch &b, F f) {
        f(b.lanes);
        if (b.checkpoint) f(b.cp_lanes);
    }

    void output_conv(Enc &c, const Visit &v, const Batch &b, const InkTensor *conv, uint32_t channel_off, bool residual) {
        InkVisitParams p = visit_params(v, b);
        p.channels = INK_HIDDEN;
        p.channel_off = channel_off;
        p.add_residual = residual ? 1u : 0u;
        p.scale = 1.0f / std::sqrt(static_cast<float>(INK_CONV_K + 1u));
        c.set(0, raw_input(v, b, channel_off));
        c.set(1, ref(conv));
        c.set(2, b_cur);
        c.set(3, b_cur);
        c.set(4, b.lanes);
        c.set(5, b.rows);
        c.bytes(6, p);
        c.run(out_conv, div_up(INK_HIDDEN, 256), b.M, 1, 64);
    }

    // output_conv followed by a mix of its result with the given states, with one query, into `mixed`.
    void output_conv_mix(Enc &c, const Visit &v, const Batch &b, const InkTensor *conv, uint32_t channel_off, bool residual,
                         const std::vector<uint32_t> &ids, const InkTensor *query, const InkTensor *norm_weight, Ref mixed) {
        InkVisitParams p = visit_params(v, b);
        p.channels = INK_HIDDEN;
        p.channel_off = channel_off;
        p.add_residual = residual ? 1u : 0u;
        p.scale = 1.0f / std::sqrt(static_cast<float>(INK_CONV_K + 1u));
        InkMixParams q{};
        q.M = b.M;
        q.stride_rows = kTile;
        q.n_static = static_cast<uint32_t>(ids.size());
        q.n_query = 1;
        q.has_cur = 1;
        q.has_norm = norm_weight ? 1u : 0u;
        for (size_t i = 0; i < ids.size(); ++i) q.ids[i] = ids[i];
        c.set(0, raw_input(v, b, channel_off));
        c.set(1, ref(conv));
        c.set(2, b_cur);
        c.set(3, b_cur);
        c.set(4, b.lanes);
        c.set(5, b.rows);
        c.bytes(6, p);
        c.set(7, b_states);
        c.set(8, ref(query));
        c.set(9, mixed);
        c.set(10, norm_weight ? ref(norm_weight) : ref(query));
        c.bytes(11, q);
        c.run(conv_mix, b.M, 1, 1, 192);
    }

    // True when the sliding visit after v starts by mixing v's output with one query: v's last kernel then does that too.
    bool mixes_ahead(const Visit &v) const {
        if (v.index + 1u >= visits.size() || v.save_out >= 0) return false;
        const Visit &n = visits[v.index + 1u];
        return n.push < 0 && !n.full;
    }

    void encode_visit(Enc &c, const Visit &v, const Batch &b) {
        const Layer &l = layers[v.layer];
        const uint32_t M = b.M;
        const uint64_t row_stride = static_cast<uint64_t>(kTile) * INK_HIDDEN * sizeof(float);
        const auto state = [&](int32_t s) { return ref(b_states, static_cast<uint64_t>(s) * row_stride); };

        // Inputs of Q, K and V: a mix over depth, then the loop controllers, then the input norms
        if (v.push >= 0 && !v.push_ready) norm(c, ref(b_cur), nullptr, state(v.push), M);
        const bool split = v.full || v.ctrl;
        if (!l.attn_query) {
            norm(c, ref(b_cur), l.in_norm[0], ref(b_in), M);
        } else if (v.index == 0u || !mixes_ahead(visits[v.index - 1u])) {
            if (v.push >= 0 && !v.push_ready) c.barrier();
            mix_depth(c, v.before, v.push < 0, l.attn_query, v.full ? 3 : 1, v.ctrl ? nullptr : l.in_norm, ref(b_in), M);
        }
        if (v.ctrl) mix_depth(c, {v.bank[0], v.bank[1]}, false, l.msg_query, INK_CTRLS, nullptr, ref(b_msgs), M);
        c.barrier();
        mark(c, "mix");
        Ref attn_in = ref(b_in);
        if (v.ctrl) {
            // The sliding layers mix one input; the controllers turn it into three.
            attn_in = control(c, l, 0, 3, !v.full, ref(b_in), ref(b_ctl), l.in_norm, M);
            c.barrier();
            mark(c, "ctrl");
        }
        const Ref q_in = attn_in, k_in = split ? attn_in.at(row_stride) : q_in, v_in = split ? attn_in.at(2 * row_stride) : q_in;

        // Projections
        const Ref raw_k = raw_input(v, b, INK_CONV_OFF_K), raw_v = raw_input(v, b, INK_CONV_OFF_V);
        linear(c, l.q, q_in, ref(b_q), M);
        linear(c, l.gate, q_in, ref(b_gate), M);
        linear(c, l.k, k_in, raw_k, M);
        linear(c, l.v, v_in, raw_v, M);
        linear(c, l.rel, q_in, ref(b_rel), M);
        linear(c, l.sink, q_in, ref(b_sink), M);
        if (v.full) {
            linear(c, l.k_dyn, k_in, ref(b_kdyn), M);
            linear(c, l.v_dyn, v_in, ref(b_vdyn), M);
        }
        c.barrier();
        mark(c, "proj");

        InkVisitParams p = visit_params(v, b);
        const uint32_t is_full = v.full ? 1u : 0u;
        const float rel_clip = store.config().rel_clip;
        c.set(0, b_q);
        c.set(1, b_rel);
        c.set(2, ref(l.q_clip));
        c.set(3, ref(l.rel_clip));
        c.set(4, b.rows);
        c.bytes(5, p);
        c.bytes(6, rel_clip);
        c.bytes(7, is_full);
        c.run(q_prep, INK_Q_HEADS, M, 1, 32);

        p.scale = store.config().rms_eps;
        c.set(0, raw_k);
        c.set(1, raw_v);
        c.set(2, ref(l.k_conv));
        c.set(3, ref(l.v_conv));
        c.set(4, b_kdyn);
        c.set(5, b_vdyn);
        c.set(6, b.lanes);
        c.set(7, b.rows);
        c.set(8, b.pages);
        c.set(9, kv_pool);
        c.set(10, chunk_kv(v, b));
        c.bytes(11, p);
        c.run(kv_conv, INK_KV_HEADS, 2, M, 32);
        c.barrier();
        mark(c, "kv");

        // Attention
        // Few rows leave most cores idle, so their keys are split over more threadgroups.
        p.n_split = key_splits(v.full, b.max_pos, M);
        c.set(0, b_q);
        c.set(1, b_rel);
        c.set(2, b_sink);
        const bool blocks = b.mode == Mode::Chunk && M >= kBlockRows;
        c.set(3, blocks ? ref(b_rel_pad, v.layer * kRelPadRows * INK_REL * sizeof(float)) : ref(l.rel_bias));
        p.scale = rel_norm[v.layer];
        c.set(4, b.lanes);
        c.set(5, b.rows);
        c.set(6, b.pages);
        c.set(7, kv_pool);
        c.set(8, chunk_kv(v, b));
        c.bytes(9, p);
        c.set(10, b_part_o);
        c.set(11, b_part_l);
        c.set(12, b_gate);
        c.set(13, b_attn);
        if (blocks) c.run(attn_block[p.kv_mode], INK_Q_HEADS, div_up(M, 8), 1, 32);
        else c.run(attn_row[p.kv_mode], INK_KV_HEADS, p.n_split, M, 128);
        if (p.n_split > 1u) {
            c.barrier();
            c.set(0, b_part_o);
            c.set(1, b_part_l);
            c.set(2, b_gate);
            c.set(3, b_attn);
            c.bytes(4, p);
            c.run(attn_reduce, INK_Q_HEADS, M, 1, 32);
        }
        if (b.mode == Mode::Chunk) c.barrier();
        if (b.mode == Mode::Chunk) {
            each_target(b, [&](id<MTLBuffer> lanes) {
                if (!v.full) commit_ring(c, v, b, lanes);
                commit_conv(c, v, b, INK_CONV_OFF_K, INK_KV_DIM, lanes);
                commit_conv(c, v, b, INK_CONV_OFF_V, INK_KV_DIM, lanes);
            });
        }
        c.barrier();
        mark(c, v.full ? "attn_full" : "attn_swa");
        linear(c, l.o, ref(b_attn), raw_input(v, b, INK_CONV_OFF_ATTN), M);
        c.barrier();
        mark(c, "proj");
        output_conv_mix(c, v, b, l.attn_conv, INK_CONV_OFF_ATTN, v.push < 0, v.after, l.ffn_query, v.ctrl ? nullptr : l.ffn_norm, ref(b_ffn_in));
        c.barrier();
        if (b.mode == Mode::Chunk) {
            each_target(b, [&](id<MTLBuffer> lanes) { commit_conv(c, v, b, INK_CONV_OFF_ATTN, INK_HIDDEN, lanes); });
        }
        if (!dump_dir.empty()) {
            dump(c, v, "Qcur", b_q, 0, M * INK_Q_DIM);
            dump(c, v, "Rcur", b_rel, 0, M * INK_REL_DIM);
            dump(c, v, "ffn_inp", b_cur, 0, M * INK_HIDDEN);
        }

        mark(c, "conv");
        // Experts
        const InkTensor *ffn_norm = l.ffn_norm;
        Ref ffn_in = ref(b_ffn_in);
        if (v.ctrl) {
            mark(c, "mix");
            ffn_in = control(c, l, 3, 1, true, ref(b_ffn_in), ref(b_ffn_in, row_stride), &ffn_norm, M);
            c.barrier();
            mark(c, "ctrl");
        }
        linear(c, l.router, ffn_in, ref(b_router), M);
        c.barrier();
        const InkConfig &cfg = store.config();
        InkMoeParams mp{M, M * INK_TOP_K, cfg.route_scale, cfg.situ_beta, cfg.situ_linear_beta, 0, 0, 0};
        c.set(0, b_router);
        c.set(1, ref(l.router_bias));
        c.set(2, b_ids);
        c.set(3, b_weights);
        c.bytes(4, mp);
        c.run(route, M, 1, 1, 128);
        c.barrier();
        mark(c, "route");
        const Ref ffn_out = raw_input(v, b, INK_CONV_OFF_FFN);
        const bool up_q8 = l.gate_up->type == GgmlType::Q8_0, down_is_q8 = l.down->type == GgmlType::Q8_0;
        if (M >= kBucketRows) {
            Q4MoeParams sp{M, INK_HIDDEN, INK_FFN, INK_EXPERTS, INK_TOP_K, INK_FFN / 32u, INK_HIDDEN / 64u, 0};
            c.set(0, b_ids);
            c.set(1, b_weights);
            c.set(2, b_offsets);
            c.set(3, b_sorted);
            c.set(4, b_tiles);
            c.set(5, b_tile_args);
            c.bytes(6, sp);
            c.run(bucket_sort, 1, 1, 1, 256);
            c.barrier();
            c.set(0, ref(l.gate_up));
            c.set(1, ffn_in);
            c.set(2, b_sorted);
            c.set(3, b_tiles);
            c.set(4, b_inter);
            c.bytes(5, mp);
            c.run_indirect(up_q8 ? tile_gate_up_q8 : tile_gate_up_iq4, b_tile_args, 0, 128);
            c.barrier();
            mark(c, "gate_up");
            c.set(0, ref(l.down));
            c.set(1, b_inter);
            c.set(2, b_sorted);
            c.set(3, b_tiles);
            c.set(4, b_route_out);
            c.run_indirect(down_is_q8 ? tile_down_q8 : tile_down_iq4, b_tile_args, 16, 128);
            c.barrier();
            mark(c, "down");
            c.set(0, b_route_out);
            c.set(1, ffn_out);
            c.bytes(2, sp);
            c.run(reduce_routes, M, div_up(INK_HIDDEN, 1024), 1, 256);
        } else {
            c.set(0, ref(l.gate_up));
            c.set(1, ffn_in);
            c.set(2, b_ids);
            c.set(3, b_inter);
            c.bytes(4, mp);
            c.run(up_q8 ? gate_up_q8 : gate_up_iq4, INK_FFN / 4u, M * INK_TOP_K, 1, 128);
            c.barrier();
            mark(c, "gate_up");
            c.set(0, ref(l.down));
            c.set(1, b_inter);
            c.set(2, b_ids);
            c.set(3, b_weights);
            c.set(4, ffn_out);
            c.bytes(5, mp);
            c.run(down_is_q8 ? down_q8 : down_iq4, INK_HIDDEN / 8u, M, 1, 128);
        }
        c.barrier();
        mark(c, "down");
        if (mixes_ahead(v)) {
            const Visit &n = visits[v.index + 1u];
            const Layer &nl = layers[n.layer];
            output_conv_mix(c, v, b, l.ffn_conv, INK_CONV_OFF_FFN, true, n.before, nl.attn_query, n.ctrl ? nullptr : nl.in_norm[0], ref(b_in));
        } else {
            output_conv(c, v, b, l.ffn_conv, INK_CONV_OFF_FFN, true);
        }
        c.barrier();
        if (b.mode == Mode::Chunk) {
            each_target(b, [&](id<MTLBuffer> lanes) { commit_conv(c, v, b, INK_CONV_OFF_FFN, INK_HIDDEN, lanes); });
        }
        if (v.save_out >= 0) {
            norm(c, ref(b_cur), nullptr, state(v.save_out), M);
            c.barrier();
        }
        mark(c, "conv");
        if (!dump_dir.empty()) {
            dump(c, v, "ffn_moe_topk", b_ids, 0, M * INK_TOP_K);
            dump(c, v, "l_out", b_cur, 0, M * INK_HIDDEN);
        }
    }

    void encode_forward(Enc &c, const Batch &b) {
        const uint32_t hidden = INK_HIDDEN;
        c.set(0, ref(tok_embd));
        c.set(1, b.tokens);
        c.set(2, b_final);
        c.bytes(3, b.M);
        c.bytes(4, hidden);
        c.run(embed_q8, b.M, INK_HIDDEN / 256u, 1, 256);
        c.barrier();
        norm(c, ref(b_final), tok_norm, ref(b_cur), b.M);
        c.barrier();
        for (const Visit &v : visits) encode_visit(c, v, b);
        const InkTensor *n = output_norm;
        mix_depth(c, final_states, true, output_query, 1, &n, ref(b_final), b.M);
        c.barrier();
        mark(c, "mix");
    }

    // Top 64 logits of rows [first, first + n) of b_final, into rows [out, out + n) of b_topk.
    void encode_logits(Enc &c, uint32_t first, uint32_t n, uint32_t out) {
        const uint32_t vocab = store.config().vocab;
        linear(c, output, ref(b_final, static_cast<uint64_t>(first) * INK_HIDDEN * 4), ref(b_logits), n);
        c.barrier();
        c.set(0, b_logits);
        c.set(1, b_topk_keys);
        c.bytes(2, vocab);
        c.run(topk_blocks, div_up(vocab, Q4_TOPK_BLOCK * 256u), n, 1, 256);
        c.barrier();
        c.set(0, b_logits);
        c.set(1, b_topk, static_cast<uint64_t>(out) * 64 * sizeof(Q4TopKCandidate));
        c.bytes(2, n);
        c.bytes(3, vocab);
        c.set(4, b_topk_keys);
        c.run(topk64, n, 1, 1, 256);
        c.barrier();
        mark(c, "logits");
    }

    static void use_stage(Batch &b, const Stage &s) {
        b.tokens = s.tokens;
        b.rows = s.rows;
        b.lanes = s.lanes;
        b.cp_lanes = s.cp_lanes;
        b.pages = s.pages;
    }

    // Encodes a decode step of b.M rows into c.cb.
    void encode_decode(Enc &c, const Batch &b) {
        c.cb = [queue commandBuffer];
        c.begin();
        encode_forward(c, b);
        for (uint32_t r = 0; r < b.M; r += kLogitRows) encode_logits(c, r, std::min(kLogitRows, b.M - r), r);
        c.end();
    }

    void prepare_next(const Batch &now, const std::vector<id<MTLBuffer>> &slot_bufs) {
        std::string ignored;
        Stage *st = acquire_stage(ignored);
        if (!st) return;
        Batch b = now;
        b.max_pos = now.max_pos + 1u;
        use_stage(b, *st);
        Enc c;
        c.indirect = slot_bufs;
        encode_decode(c, b);
        prepared = Prepared{c.cb, st, slot_bufs, key_splits(true, b.max_pos, b.M), key_splits(false, b.max_pos, b.M)};
    }

    bool prepared_fits(const Batch &b, const std::vector<id<MTLBuffer>> &slot_bufs) const {
        return prepared.cb && b.mode == Mode::Direct && prepared.slots == slot_bufs &&
               prepared.full_split == key_splits(true, b.max_pos, b.M) && prepared.sliding_split == key_splits(false, b.max_pos, b.M);
    }

    // ------------------------------------------------------------------ debugging

    void mark(Enc &c, const char *stage) {
        if (!profile) return;
        c.end();
        [c.cb commit];
        [c.cb waitUntilCompleted];
        auto &t = stage_ms[stage];
        t.first += ([c.cb GPUEndTime] - [c.cb GPUStartTime]) * 1000.0;
        ++t.second;
        c.cb = [queue commandBuffer];
        c.begin();
    }

    void print_profile(const char *what, uint32_t rows) {
        if (!profile) return;
        double total = 0.0;
        for (const auto &t : stage_ms) total += t.second.first;
        fprintf(stderr, "[ink %s, %u rows] %.2f ms:", what, rows, total);
        for (const auto &t : stage_ms) fprintf(stderr, " %s %.2f", t.first.c_str(), t.second.first);
        fprintf(stderr, "\n");
        stage_ms.clear();
    }

    void dump(Enc &c, const Visit &v, const char *name, id<MTLBuffer> buf, uint64_t off, uint64_t count) {
        c.end();
        [c.cb commit];
        [c.cb waitUntilCompleted];
        // The reference numbers the first pass by layer and later passes after all stored layers.
        uint32_t il = v.ip;
        if (v.ctrl) il = INK_LAYERS + (v.index - INK_CORE_END);
        const std::string path = dump_dir + "/" + name + "-" + std::to_string(il) + "." + std::to_string(dump_seq) + ".bin";
        if (FILE *f = std::fopen(path.c_str(), "ab")) {
            std::fwrite(static_cast<const uint8_t *>([buf contents]) + off, 4, count, f);
            std::fclose(f);
        }
        c.cb = [queue commandBuffer];
        c.begin();
    }

    // ------------------------------------------------------------------ running

    Stage *acquire_stage(std::string &err) {
        Stage &s = stages[stage_next];
        stage_next = (stage_next + 1u) % kStages;
        if (s.cb) {
            [s.cb waitUntilCompleted];
            const bool failed = [s.cb status] == MTLCommandBufferStatusError;
            if (failed) err = "Metal command buffer failed: " + std::string([[[s.cb error] localizedDescription] UTF8String]);
            s.cb = nil;
            if (failed) return nullptr;
        }
        return &s;
    }

    bool finish(id<MTLCommandBuffer> cb, std::string &err) {
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusError) return true;
        err = "Metal command buffer failed: " + std::string([[[cb error] localizedDescription] UTF8String]);
        return false;
    }

    float tau(uint32_t pos) const {
        const InkConfig &c = store.config();
        const float x = std::max(1.0f, (static_cast<float>(pos) + 1.0f) / static_cast<float>(c.log_scale_floor));
        return 1.0f + c.log_scale_alpha * std::log(x);
    }

    float softcap(float x) const {
        const float cap = store.config().logit_softcap;
        return cap > 0.0f ? cap * std::tanh(x / cap) : x;
    }

    // The cap is monotonic, so it can wait until 64 candidates are left.
    uint32_t sample(uint32_t row, float temperature, uint32_t top_k, float top_p, uint64_t seed, float &top_logit) const {
        Q4TopKCandidate c[64];
        std::memcpy(c, static_cast<const Q4TopKCandidate *>([b_topk contents]) + row * 64u, sizeof(c));
        for (Q4TopKCandidate &x : c) x.logit = softcap(x.logit);
        return sample_from_topk64(c, top_k, temperature, top_p, seed, top_logit);
    }

    bool check_pages(const uint32_t *pages, uint32_t n, uint32_t end_pos, std::string &err) const {
        if (n > max_kv_pages || (n > 0 && !pages) || static_cast<uint64_t>(n) * INK_PAGE_TOKENS < end_pos) {
            err = "page table does not cover the requested positions";
            return false;
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (pages[i] >= max_kv_pages) {
                err = "kv page " + std::to_string(pages[i]) + " is out of range";
                return false;
            }
        }
        return true;
    }
};

InklingEngine::InklingEngine() : impl_(new Impl()) {}

InklingEngine::~InklingEngine() {
    std::lock_guard<std::mutex> lock(impl_->mu);
    @autoreleasepool {
        impl_->clear_residency_sets();
        impl_->store.unmap();
    }
}

q4_status_t InklingEngine::init(const q4_hal_config_t &cfg, q4_model_info_t *info, std::string &err) {
    Impl &s = *impl_;
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool {
        if (cfg.expert_memory_bytes != 0) {
            err = "an expert memory limit (--expert-memory-gb) is not supported for Inkling models; leave it at 0";
            return Q4_ERR_ARG;
        }
        if (!s.store.open(cfg.gguf_shard1_path, err)) return Q4_ERR_IO;
        s.loops = cfg.loop_count ? cfg.loop_count : s.store.config().loops;
        if (s.loops > INK_MAX_LOOPS) {
            err = "loop_count must be between 1 and " + std::to_string(INK_MAX_LOOPS);
            return Q4_ERR_ARG;
        }
        s.max_kv_pages = cfg.max_kv_pages ? cfg.max_kv_pages : 1024u;
        s.max_slots = cfg.max_state_slots ? cfg.max_state_slots : 8u;
        s.device = MTLCreateSystemDefaultDevice();
        s.queue = [s.device newCommandQueue];
        if (!s.queue) {
            err = "no Metal device";
            return Q4_ERR_METAL;
        }
        NSError *e = nil;
        s.library = [s.device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:cfg.metallib_path]] error:&e];
        if (!s.library) {
            err = std::string("cannot load metallib '") + cfg.metallib_path + "': " + [[e localizedDescription] UTF8String];
            return Q4_ERR_IO;
        }
        if (!s.load_pipelines(err)) return Q4_ERR_METAL;
        if (!s.store.map((__bridge void *)s.device, err)) return Q4_ERR_IO;
        if (!s.resolve_tensors(err)) return Q4_ERR_STATE;
        s.weights_loaded = true;
        s.plan_visits();

        s.page_bytes = static_cast<uint64_t>(s.n_full) * INK_PAGE_VISIT_BYTES;
        s.ring_base = (s.visits.size() * INK_CONV_VISIT_BYTES + 16383u) / 16384u * 16384u;
        s.slot_bytes = s.ring_base + static_cast<uint64_t>(s.n_sliding) * INK_RING_VISIT_BYTES;
        s.slots.assign(s.max_slots, nil);
        s.kv_pool = s.alloc(s.page_bytes * s.max_kv_pages, s.kv_bytes, err, true);
        if (!s.kv_pool || !s.alloc_scratch(err)) return Q4_ERR_OOM;
        {
            // Attention multiplies masked values by zero, so memory it has not written yet must at least be finite.
            id<MTLCommandBuffer> cb = [s.queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit fillBuffer:s.kv_pool range:NSMakeRange(0, [s.kv_pool length]) value:0];
            [blit endEncoding];
            [cb commit];
            s.last_cb = cb;
        }
        if (const char *d = std::getenv("INK_DUMP")) s.dump_dir = d;
        s.profile = std::getenv("INK_PROFILE") != nullptr;
        s.timing = std::getenv("INK_TIMING") != nullptr;

        if (info) {
            const InkConfig &c = s.store.config();
            *info = q4_model_info_t{};
            info->vocab_size = c.vocab;
            info->hidden_size = INK_HIDDEN;
            info->num_layers = static_cast<uint32_t>(s.visits.size());
            info->num_qsa_layers = s.n_full;
            info->num_gdn_layers = s.n_sliding;
            info->max_context = c.max_context;
            info->max_kv_pages = s.max_kv_pages;
            info->max_state_slots = s.max_slots;
            info->eos_token_id = c.eos_token_id;
            info->pad_token_id = c.pad_token_id;
            info->weights_bytes = s.store.file_size();
            info->kv_pool_bytes = s.kv_bytes;
            info->state_pool_bytes = s.slot_bytes * s.max_slots;
            info->total_metal_bytes = info->weights_bytes + info->kv_pool_bytes + info->state_pool_bytes + s.scratch_bytes;
        }
        return Q4_OK;
    }
}

q4_status_t InklingEngine::release_weights(std::string &) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    @autoreleasepool {
        impl_->clear_residency_sets();
        impl_->store.unmap();
        impl_->weights_loaded = false;
        return Q4_OK;
    }
}

q4_status_t InklingEngine::restore_weights(std::string &err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    @autoreleasepool {
        if (!impl_->device) {
            err = "engine not initialized";
            return Q4_ERR_STATE;
        }
        if (!impl_->store.map((__bridge void *)impl_->device, err)) return Q4_ERR_IO;
        impl_->weights_loaded = true;
        return Q4_OK;
    }
}

q4_status_t InklingEngine::acquire_residency(q4_residency_t *out, std::string &err) {
    Impl &s = *impl_;
    std::lock_guard<std::mutex> lock(s.mu);
    *out = q4_residency_t{};
    if (!s.weights_loaded) {
        err = "weights are released";
        return Q4_ERR_STATE;
    }
    @autoreleasepool {
        const auto t0 = Clock::now();
        if (!s.weight_set) s.build_residency_sets();
        [s.state_set requestResidency];
        if (!s.residency_held) {
            const uint64_t size = s.store.file().size;
            out->paged_in_bytes = size - std::min(size, s.store.file().resident_bytes());
            s.store.file().page_in_range(0, size);
            [s.weight_set requestResidency];
        }
        s.residency_held = s.weight_set != nil && s.state_set != nil;
        out->elapsed_us = us_since(t0);
        return Q4_OK;
    }
}

q4_status_t InklingEngine::keep_residency(uint32_t *held) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    int level = 0;
    size_t len = sizeof(level);
    constexpr int kPressureCritical = 4; // DISPATCH_MEMORYPRESSURE_CRITICAL
    if (::sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &len, nullptr, 0) == 0 && level >= kPressureCritical) {
        impl_->unwire();
    }
    if (impl_->residency_held) {
        [impl_->state_set requestResidency];
        [impl_->weight_set requestResidency];
    }
    *held = impl_->residency_held ? 1u : 0u;
    return Q4_OK;
}

q4_status_t InklingEngine::drop_residency() {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->unwire();
    return Q4_OK;
}

q4_status_t InklingEngine::reset_slot(uint32_t slot_id) {
    Impl &s = *impl_;
    std::lock_guard<std::mutex> lock(s.mu);
    if (slot_id >= s.max_slots) return Q4_ERR_ARG;
    s.prepared = Impl::Prepared{};
    if (!s.slots[slot_id]) return Q4_OK; // allocated clear on first use
    @autoreleasepool {
        // The rings need no clearing: attention never reads entries the new sequence has not written.
        id<MTLCommandBuffer> cb = [s.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:s.slots[slot_id] range:NSMakeRange(0, s.ring_base) value:0];
        [blit endEncoding];
        [cb commit];
        s.last_cb = cb;
        return Q4_OK;
    }
}

q4_status_t InklingEngine::copy_slot(uint32_t src_slot, uint32_t dst_slot) {
    Impl &s = *impl_;
    std::lock_guard<std::mutex> lock(s.mu);
    if (src_slot >= s.max_slots || dst_slot >= s.max_slots) return Q4_ERR_ARG;
    if (src_slot == dst_slot) return Q4_OK;
    s.prepared = Impl::Prepared{};
    @autoreleasepool {
        std::string err;
        id<MTLBuffer> src = s.slot(src_slot, err), dst = s.slot(dst_slot, err);
        if (!src || !dst) return Q4_ERR_OOM;
        id<MTLCommandBuffer> cb = [s.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:s.slot_bytes];
        [blit endEncoding];
        [cb commit];
        s.last_cb = cb;
        return Q4_OK;
    }
}

q4_status_t InklingEngine::save_prefix_cache(uint32_t slot_id, const uint32_t *kv_pages, uint32_t n_kv_pages,
                                             const char *file_path, std::string &err) {
    Impl &s = *impl_;
    std::lock_guard<std::mutex> lock(s.mu);
    if (slot_id >= s.max_slots || !file_path || !*file_path) {
        err = "invalid save_prefix_cache arguments";
        return Q4_ERR_ARG;
    }
    if (!s.check_pages(kv_pages, n_kv_pages, 0, err)) return Q4_ERR_ARG;
    s.prepared = Impl::Prepared{};
    @autoreleasepool {
        id<MTLBuffer> slot = s.slot(slot_id, err);
        const uint64_t total = sizeof(PrefixHeader) + n_kv_pages * s.page_bytes + s.slot_bytes;
        id<MTLBuffer> staging = [s.device newBufferWithLength:total options:MTLResourceStorageModeShared];
        if (!slot || !staging) {
            err = "Metal cannot allocate " + std::to_string(total) + " bytes for the prefix cache";
            return Q4_ERR_OOM;
        }
        PrefixHeader h{};
        std::memcpy(h.magic, "INKKV001", 8);
        h.version = 1;
        h.loops = s.loops;
        h.n_kv_pages = n_kv_pages;
        h.kv_page_bytes = static_cast<uint32_t>(s.page_bytes);
        h.slot_bytes = s.slot_bytes;
        h.model_bytes = s.store.file_size();
        std::memcpy([staging contents], &h, sizeof(h));
        id<MTLCommandBuffer> cb = [s.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        uint64_t off = sizeof(h);
        for (uint32_t i = 0; i < n_kv_pages; ++i, off += s.page_bytes) {
            [blit copyFromBuffer:s.kv_pool sourceOffset:kv_pages[i] * s.page_bytes toBuffer:staging destinationOffset:off size:s.page_bytes];
        }
        [blit copyFromBuffer:slot sourceOffset:0 toBuffer:staging destinationOffset:off size:s.slot_bytes];
        [blit endEncoding];
        [cb commit];
        if (!s.finish(cb, err)) return Q4_ERR_METAL;

        const std::string path(file_path), tmp = path + ".tmp";
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        bool ok = fd >= 0 && write_all(fd, static_cast<const uint8_t *>([staging contents]), total);
        if (fd >= 0) ok = ::close(fd) == 0 && ok;
        ok = ok && ::rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) {
            err = "cannot write '" + path + "': " + std::strerror(errno);
            ::unlink(tmp.c_str());
            return Q4_ERR_IO;
        }
        return Q4_OK;
    }
}

q4_status_t InklingEngine::load_prefix_cache(uint32_t slot_id, const uint32_t *kv_pages, uint32_t n_kv_pages,
                                             const char *file_path, std::string &err) {
    Impl &s = *impl_;
    std::lock_guard<std::mutex> lock(s.mu);
    if (slot_id >= s.max_slots || !file_path || !*file_path) {
        err = "invalid load_prefix_cache arguments";
        return Q4_ERR_ARG;
    }
    if (!s.check_pages(kv_pages, n_kv_pages, 0, err)) return Q4_ERR_ARG;
    s.prepared = Impl::Prepared{};
    @autoreleasepool {
        const uint64_t total = sizeof(PrefixHeader) + n_kv_pages * s.page_bytes + s.slot_bytes;
        const int fd = ::open(file_path, O_RDONLY);
        struct stat st{};
        if (fd < 0 || ::fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) != total) {
            err = std::string("'") + file_path + "' is missing or does not match this model and prefix";
            if (fd >= 0) ::close(fd);
            return Q4_ERR_IO;
        }
        id<MTLBuffer> slot = s.slot(slot_id, err);
        id<MTLBuffer> staging = [s.device newBufferWithLength:total options:MTLResourceStorageModeShared];
        if (!slot || !staging) {
            ::close(fd);
            err = "Metal cannot allocate " + std::to_string(total) + " bytes for the prefix cache";
            return Q4_ERR_OOM;
        }
        const bool ok = read_all(fd, static_cast<uint8_t *>([staging contents]), total);
        ::close(fd);
        PrefixHeader h{};
        std::memcpy(&h, [staging contents], sizeof(h));
        if (!ok || std::memcmp(h.magic, "INKKV001", 8) != 0 || h.version != 1 || h.loops != s.loops || h.n_kv_pages != n_kv_pages ||
            h.kv_page_bytes != s.page_bytes || h.slot_bytes != s.slot_bytes || h.model_bytes != s.store.file_size()) {
            err = std::string("'") + file_path + "' does not match this model and prefix";
            return Q4_ERR_IO;
        }
        id<MTLCommandBuffer> cb = [s.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        uint64_t off = sizeof(h);
        for (uint32_t i = 0; i < n_kv_pages; ++i, off += s.page_bytes) {
            [blit copyFromBuffer:staging sourceOffset:off toBuffer:s.kv_pool destinationOffset:kv_pages[i] * s.page_bytes size:s.page_bytes];
        }
        [blit copyFromBuffer:staging sourceOffset:off toBuffer:slot destinationOffset:0 size:s.slot_bytes];
        [blit endEncoding];
        [cb commit];
        return s.finish(cb, err) ? Q4_OK : Q4_ERR_METAL;
    }
}

q4_status_t InklingEngine::prefill(const q4_prefill_req_t &req, q4_prefill_out_t *out, std::string &err) {
    Impl &s = *impl_;
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.weights_loaded) {
        err = "weights are released; call q4_hal_restore_weights first";
        return Q4_ERR_STATE;
    }
    const bool cp = req.checkpoint_offset > 0;
    if (!req.tokens || req.n_tokens == 0 || req.slot_id >= s.max_slots || req.checkpoint_offset > req.n_tokens ||
        (cp && (req.checkpoint_slot_id >= s.max_slots || req.checkpoint_slot_id == req.slot_id))) {
        err = "invalid prefill arguments";
        return Q4_ERR_ARG;
    }
    if (!s.check_pages(req.kv_pages, req.n_kv_pages, req.start_pos + req.n_tokens, err)) return Q4_ERR_ARG;
    @autoreleasepool {
        const auto t0 = Clock::now();
        *out = q4_prefill_out_t{};
        s.prepared = Impl::Prepared{};
        id<MTLBuffer> slot = s.slot(req.slot_id, err);
        id<MTLBuffer> cp_slot = cp ? s.slot(req.checkpoint_slot_id, err) : nil;
        if (!slot || (cp && !cp_slot)) return Q4_ERR_OOM;

        id<MTLCommandBuffer> cb = nil;
        uint32_t tile = kTile;
        if (const char *t = std::getenv("INK_TILE")) tile = std::clamp(static_cast<uint32_t>(std::atoi(t)), 1u, kTile);
        for (uint32_t t = 0; t < req.n_tokens; t += tile) {
            const uint32_t m = std::min(tile, req.n_tokens - t);
            Impl::Stage *st = s.acquire_stage(err);
            if (!st) return Q4_ERR_METAL;
            Batch b;
            b.mode = Mode::Chunk;
            b.M = m;
            b.n_lanes = 1;
            b.max_pos = req.start_pos + t + m - 1u;
            b.checkpoint = cp && req.checkpoint_offset > t && req.checkpoint_offset <= t + m;
            Impl::use_stage(b, *st);
            std::memcpy([b.tokens contents], req.tokens + t, m * 4u);
            std::memcpy([b.pages contents], req.kv_pages, req.n_kv_pages * 4u);
            InkLane lane{};
            lane.state = [slot gpuAddress];
            lane.n_tokens = lane.commit = m;
            lane.start_pos = req.start_pos + t;
            std::memcpy([b.lanes contents], &lane, sizeof(lane));
            if (b.checkpoint) {
                lane.state = [cp_slot gpuAddress];
                lane.commit = req.checkpoint_offset - t;
                std::memcpy([b.cp_lanes contents], &lane, sizeof(lane));
            }
            auto *rows = static_cast<InkRow *>([b.rows contents]);
            for (uint32_t i = 0; i < m; ++i) rows[i] = InkRow{0, i, lane.start_pos + i, s.tau(lane.start_pos + i)};

            cb = [s.queue commandBuffer];
            if (b.checkpoint) {
                // The checkpoint starts as the state before this tile, then takes the rows up to its offset.
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:slot sourceOffset:0 toBuffer:cp_slot destinationOffset:0 size:s.slot_bytes];
                [blit endEncoding];
            }
            Impl::Enc c;
            c.cb = cb;
            c.indirect = {slot};
            if (b.checkpoint) c.indirect.push_back(cp_slot);
            c.begin();
            s.encode_forward(c, b);
            if (req.want_logits && t + m == req.n_tokens) s.encode_logits(c, m - 1u, 1, 0);
            c.end();
            cb = c.cb;
            [cb commit];
            st->cb = cb;
        }
        ++s.dump_seq;
        if (!s.finish(cb, err)) return Q4_ERR_METAL;
        s.print_profile("prefill", req.n_tokens);
        if (req.want_logits) {
            out->next_token = s.sample(0, req.temperature, req.top_k, req.top_p, prefill_sample_seed(req), out->top_logit);
        }
        out->gpu_us = us_since(t0);
        s.stat_prefill.fetch_add(req.n_tokens, std::memory_order_relaxed);
        return Q4_OK;
    }
}

q4_status_t InklingEngine::decode_batch(const q4_decode_lane_t *lanes, uint32_t n_lanes, q4_decode_out_t *out, std::string &err) {
    Impl &s = *impl_;
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.weights_loaded) {
        err = "weights are released; call q4_hal_restore_weights first";
        return Q4_ERR_STATE;
    }
    if (n_lanes == 0 || n_lanes > INK_MAX_LANES) {
        err = "invalid lane count";
        return Q4_ERR_ARG;
    }
    @autoreleasepool {
        const auto t0 = Clock::now();
        std::memset(out, 0, sizeof(*out));
        out->n_lanes = n_lanes;
        Batch b;
        b.n_lanes = n_lanes;
        Impl::Enc c;
        for (uint32_t l = 0; l < n_lanes; ++l) {
            const q4_decode_lane_t &ln = lanes[l];
            if (ln.slot_id >= s.max_slots || ln.n_tokens == 0 || ln.n_tokens > Q4_MAX_SPEC_TOKENS) {
                err = "invalid decode lane";
                return Q4_ERR_ARG;
            }
            for (uint32_t k = 0; k < l; ++k) {
                if (lanes[k].slot_id == ln.slot_id) {
                    err = "two decode lanes share a slot";
                    return Q4_ERR_ARG;
                }
            }
            if (!s.check_pages(ln.kv_pages, ln.n_kv_pages, ln.pos + ln.n_tokens, err)) return Q4_ERR_ARG;
            id<MTLBuffer> slot = s.slot(ln.slot_id, err);
            if (!slot) return Q4_ERR_OOM;
            c.indirect.push_back(slot);
            b.M += ln.n_tokens;
            if (ln.n_tokens > 1) b.mode = Mode::Spec;
            b.max_pos = std::max(b.max_pos, ln.pos + ln.n_tokens - 1u);
        }
        if (b.M > kSpecRows) {
            err = "too many speculative rows in one decode step";
            return Q4_ERR_ARG;
        }
        if (b.mode == Mode::Spec && !s.alloc_tapes(err)) return Q4_ERR_OOM;
        const bool ready = s.prepared_fits(b, c.indirect);
        Impl::Stage *st = ready ? s.prepared.stage : s.acquire_stage(err);
        if (!st) return Q4_ERR_METAL;
        if (ready) c.cb = s.prepared.cb;
        s.prepared = Impl::Prepared{};
        Impl::use_stage(b, *st);
        auto *tokens = static_cast<uint32_t *>([b.tokens contents]);
        auto *rows = static_cast<InkRow *>([b.rows contents]);
        auto *descs = static_cast<InkLane *>([b.lanes contents]);
        auto *pages = static_cast<uint32_t *>([b.pages contents]);
        uint32_t row = 0, page = 0;
        for (uint32_t l = 0; l < n_lanes; ++l) {
            const q4_decode_lane_t &ln = lanes[l];
            descs[l] = InkLane{[c.indirect[l] gpuAddress], row, ln.n_tokens, ln.pos, ln.n_tokens, page, 0};
            std::memcpy(pages + page, ln.kv_pages, ln.n_kv_pages * 4u);
            page += ln.n_kv_pages;
            for (uint32_t i = 0; i < ln.n_tokens; ++i, ++row) {
                tokens[row] = ln.tokens[i];
                rows[row] = InkRow{l, i, ln.pos + i, s.tau(ln.pos + i)};
            }
        }
        const auto t1 = Clock::now();
        if (!ready) s.encode_decode(c, b);
        const uint64_t encode_us = us_since(t1);
        [c.cb commit];
        st->cb = c.cb;
        ++s.dump_seq;
        if (b.mode == Mode::Direct && !s.profile && s.dump_dir.empty()) s.prepare_next(b, c.indirect);
        if (!s.finish(c.cb, err)) return Q4_ERR_METAL;
        st->cb = nil;
        s.print_profile("decode", b.M);
        if (s.timing) {
            fprintf(stderr, "[ink decode, %u rows] GPU %.2f ms, encoding %.2f ms%s, until done %.2f ms\n", b.M,
                    ([c.cb GPUEndTime] - [c.cb GPUStartTime]) * 1000.0, encode_us / 1000.0, ready ? " (prepared)" : "", us_since(t0) / 1000.0);
        }

        uint64_t emitted = 0;
        for (uint32_t l = 0; l < n_lanes; ++l) {
            const q4_decode_lane_t &ln = lanes[l];
            q4_decode_lane_out_t &o = out->lanes[l];
            uint32_t n = 0;
            for (;; ++n) {
                o.emitted_tokens[n] = s.sample(descs[l].row_offset + n, ln.temperature, ln.top_k, ln.top_p, decode_sample_seed(ln, n), o.top_logit);
                if (n + 1u >= ln.n_tokens || o.emitted_tokens[n] != ln.tokens[n + 1u]) break;
            }
            o.accepted_count = n;
            o.emitted_count = n + 1u;
            descs[l].commit = n + 1u; // the anchor and the accepted drafts
            emitted += o.emitted_count;
        }
        if (b.mode == Mode::Spec) {
            Impl::Enc k;
            k.indirect = c.indirect;
            k.cb = [s.queue commandBuffer];
            k.begin();
            for (const Visit &v : s.visits) {
                s.commit_conv(k, v, b, INK_CONV_OFF_K, INK_KV_DIM, b.lanes);
                s.commit_conv(k, v, b, INK_CONV_OFF_V, INK_KV_DIM, b.lanes);
                s.commit_conv(k, v, b, INK_CONV_OFF_ATTN, INK_HIDDEN, b.lanes);
                s.commit_conv(k, v, b, INK_CONV_OFF_FFN, INK_HIDDEN, b.lanes);
                if (!v.full) s.commit_ring(k, v, b, b.lanes);
            }
            k.end();
            [k.cb commit];
            st->cb = k.cb;
        }
        out->gpu_us = us_since(t0);
        s.stat_decode.fetch_add(emitted, std::memory_order_relaxed);
        return Q4_OK;
    }
}

q4_status_t InklingEngine::dflash_draft(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t *, uint32_t *, std::string &err) {
    err = "this model has no DFlash draft";
    return Q4_ERR_STATE;
}

q4_status_t InklingEngine::stats(q4_hal_stats_t *out) const {
    const Impl &s = *impl_;
    std::lock_guard<std::mutex> lock(s.mu);
    *out = q4_hal_stats_t{};
    out->metal_allocated_bytes = s.device ? [s.device currentAllocatedSize] : 0;
    out->metal_recommended_bytes = s.device ? [s.device recommendedMaxWorkingSetSize] : 0;
    out->prefill_tokens_total = s.stat_prefill.load(std::memory_order_relaxed);
    out->decode_tokens_total = s.stat_decode.load(std::memory_order_relaxed);
    out->weights_loaded = s.weights_loaded ? 1u : 0u;
    out->residency_held = s.residency_held ? 1u : 0u;
    out->weights_mapped_bytes = s.store.file().size;
    out->weights_resident_bytes = s.residency_held ? s.store.file().size : s.store.file().resident_bytes();
    return Q4_OK;
}

} // namespace q4hal
