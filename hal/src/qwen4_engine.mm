#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4_engine.hpp"
#include "expert_cache.hpp"
#include "../kernels/qwen4_abi.h"
#include "sampling.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>

namespace q4hal {
namespace {

using Clock = std::chrono::steady_clock;

// Milliseconds on the clock of a command buffer's GPU times.
inline double uptime_ms() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-6; }

inline uint64_t elapsed_us(Clock::time_point t0) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
}

inline uint32_t div_ceil(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

struct LayerViews {
    bool is_qsa = false;
    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;

    // HyperConnections (attn & ffn)
    const TensorView *hc_attn_norm = nullptr;
    const TensorView *hc_attn_down_inject = nullptr;
    const TensorView *hc_attn_up = nullptr;
    const TensorView *hc_ffn_norm = nullptr;
    const TensorView *hc_ffn_down_inject = nullptr;
    const TensorView *hc_ffn_up = nullptr;

    // GDN weights
    const TensorView *attn_qkv_gate = nullptr;
    const TensorView *ssm_beta_alpha = nullptr;
    const TensorView *ssm_conv1d = nullptr;
    const TensorView *ssm_a = nullptr;
    const TensorView *ssm_dt_bias = nullptr;
    const TensorView *ssm_norm = nullptr;
    const TensorView *ssm_out = nullptr;

    // QSA weights
    const TensorView *attn_q = nullptr;
    const TensorView *attn_k = nullptr;
    const TensorView *attn_v = nullptr;
    const TensorView *attn_q_norm = nullptr;
    const TensorView *attn_k_norm = nullptr;
    const TensorView *attn_output = nullptr;
    const TensorView *idx_q_proj = nullptr;
    const TensorView *idx_k_proj = nullptr;
    const TensorView *idx_q_norm = nullptr;
    const TensorView *idx_k_norm = nullptr;

    // MoE weights
    const TensorView *ffn_gate_inp = nullptr;
    const TensorView *ffn_gate_exps = nullptr;
    const TensorView *ffn_up_exps = nullptr;
    const TensorView *ffn_down_exps = nullptr;
    const TensorView *ffn_gate_inp_shexp = nullptr;
    const TensorView *ffn_gate_shexp = nullptr;
    const TensorView *ffn_up_shexp = nullptr;
    const TensorView *ffn_down_shexp = nullptr;

    // Layer 1 PLE weights
    bool has_ple = false;
    const TensorView *ple_key = nullptr;
    const TensorView *ple_value = nullptr;
    const TensorView *ple_norm_key = nullptr;
    const TensorView *ple_norm_query = nullptr;
    const TensorView *ple_norm_conv = nullptr;
    const TensorView *ple_conv1d = nullptr;
};

struct DFlashLayerViews {
    const DFlashTensorView *input_ln = nullptr;
    const DFlashTensorView *post_attn_ln = nullptr;
    const DFlashTensorView *attn_conv_base = nullptr;
    const DFlashTensorView *attn_conv_proj = nullptr;
    const DFlashTensorView *mlp_conv_base = nullptr;
    const DFlashTensorView *mlp_conv_proj = nullptr;
    const DFlashTensorView *q_proj = nullptr;
    const DFlashTensorView *k_proj = nullptr;
    const DFlashTensorView *v_proj = nullptr;
    const DFlashTensorView *o_proj = nullptr;
    const DFlashTensorView *q_norm = nullptr;
    const DFlashTensorView *k_norm = nullptr;
    const DFlashTensorView *gate_proj = nullptr;
    const DFlashTensorView *up_proj = nullptr;
    const DFlashTensorView *down_proj = nullptr;
};

// Steps of up to kRowsLast rows run on the kernels of qwen4_rows.metal, those of 1 and 2 rows on its dot tiles.
constexpr uint32_t kRowsLast = 32u;
constexpr uint32_t kRowsDotLast = 2u;
inline uint32_t rows_tile_idx(uint32_t M) { return M <= 8u ? 0u : (M <= 16u ? 1u : 2u); }

inline uint32_t m_bucket_idx(uint32_t M) {
    if (M <= 1u) return 0u;
    if (M == 2u) return 1u;
    if (M <= 4u) return 2u;
    return 3u;
}

struct Pipelines {
    // quant_dequant (template-specialized M=1,2,4,8)
    id<MTLComputePipelineState> matvec_q8_0[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> matvec_q8_0_splitk[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> matvec_q4_k[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> matvec_q5_k[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> matvec_q6_k[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> matvec_iq4_xs[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> matvec_bf16[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> matvec_f16[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> matvec_f16_splitk[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> matvec_f32[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> matvec_f32_splitk[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> matvec_q5_soa32[4] = {nil, nil, nil, nil};

    id<MTLComputePipelineState> matvec_q8_0_hc_down_silu[2] = {nil, nil};
    id<MTLComputePipelineState> matvec_q8_0_4row_sh_m4 = nil;
    id<MTLComputePipelineState> matvec_q8_0_4row_sh_m8 = nil;
    id<MTLComputePipelineState> gemm_q8_0 = nil;
    id<MTLComputePipelineState> gemm_q8_0_64x64 = nil;
    id<MTLComputePipelineState> gemm_q8_0_128x64 = nil;
    id<MTLComputePipelineState> gemm_q8_0_small_n = nil;
    id<MTLComputePipelineState> gemm_q8_0_m8_mma = nil;
    id<MTLComputePipelineState> gemm_q8_0_m8_mma_bn16 = nil;
    id<MTLComputePipelineState> gemm_q8_0_m8_mma_splitk_bn16 = nil;
    id<MTLComputePipelineState> gemm_q8_0_m8_mma_splitk_bn32 = nil;
    id<MTLComputePipelineState> gemm_splitk_reduce = nil;
    id<MTLComputePipelineState> hc_down_splitk_reduce_silu = nil;
    id<MTLComputePipelineState> gemm_q5_soa32_m8_mma = nil;
    id<MTLComputePipelineState> gemm_q5_soa32_64x64 = nil;
    id<MTLComputePipelineState> gemm_q5_soa32_tiled = nil;
    id<MTLComputePipelineState> matvec_wht_q5_soa32[4] = {};
    id<MTLComputePipelineState> gemm_wht_q5_soa32_m8_mma = nil;
    id<MTLComputePipelineState> gemm_wht_q5_soa32_64x64 = nil;
    id<MTLComputePipelineState> gemm_wht_q5_soa32_tiled = nil;
    id<MTLComputePipelineState> gemm_q8_0_64x64_128t = nil;
    id<MTLComputePipelineState> gemm_q8_0_32x64_hc_down_silu = nil;
    id<MTLComputePipelineState> gemm_q8_0_m8_mma_hc_down_silu = nil;
    id<MTLComputePipelineState> gemm_q4_k = nil;
    id<MTLComputePipelineState> gemm_q5_k = nil;
    id<MTLComputePipelineState> gemm_q6_k = nil;
    id<MTLComputePipelineState> gemm_iq4_xs = nil;
    id<MTLComputePipelineState> gemm_bf16 = nil;
    id<MTLComputePipelineState> gemm_f16_tiled = nil;
    id<MTLComputePipelineState> gemm_f16_small_n = nil;
    id<MTLComputePipelineState> gemm_f32 = nil;

    id<MTLComputePipelineState> embed_q5_k_hc_init = nil;
    id<MTLComputePipelineState> embed_q5_k_f32 = nil;
    id<MTLComputePipelineState> embed_q8_0_hc_init = nil;
    id<MTLComputePipelineState> embed_q8_0_f32 = nil;
    id<MTLComputePipelineState> lm_head_q6_k[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> lm_head_q8_0[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> lm_head_q8_0_mma_m8 = nil;
    id<MTLComputePipelineState> lm_head_q6_soa32[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> lm_head_q6_soa32_mma_m8 = nil;
    id<MTLComputePipelineState> lm_head_argmax_finalize = nil;
    id<MTLComputePipelineState> logits_topk_blocks = nil;
    id<MTLComputePipelineState> logits_topk64 = nil;
    id<MTLComputePipelineState> lm_head_cs_prep = nil;
    id<MTLComputePipelineState> lm_head_cs_wht2_screen_m1 = nil;
    id<MTLComputePipelineState> lm_head_cs_wht2_screen_m2 = nil;
    id<MTLComputePipelineState> lm_head_cs_wht2_screen_mma_m8 = nil;
    id<MTLComputePipelineState> lm_head_cs_seed_verify_q8_0 = nil;
    id<MTLComputePipelineState> lm_head_cs_seed_verify_q6_soa32 = nil;
    id<MTLComputePipelineState> lm_head_cs_scan_ub = nil;
    id<MTLComputePipelineState> lm_head_cs_verify_survivors_q8_0 = nil;
    id<MTLComputePipelineState> lm_head_cs_verify_survivors_q6_soa32 = nil;

    // hc & ple & ane transpose
    id<MTLComputePipelineState> hc_init = nil;
    id<MTLComputePipelineState> hc_combine_norm_inject = nil;
    id<MTLComputePipelineState> hc_combine_norm_streams = nil;
    id<MTLComputePipelineState> hc_low_silu = nil;
    id<MTLComputePipelineState> hc_low_silu_inject = nil;
    id<MTLComputePipelineState> hc_mix = nil;
    id<MTLComputePipelineState> hc_up_mix_q6_k[4] = {};
    id<MTLComputePipelineState> hc_up_mix_q8_0[4] = {};
    id<MTLComputePipelineState> hc_up_mix_q8_0_mma = nil;
    id<MTLComputePipelineState> hc_up_mix_q8_0_prefill = nil;
    id<MTLComputePipelineState> hc_up_mix_q8_0_prefill_64x64 = nil;
    id<MTLComputePipelineState> hc_up_mix_q6_soa32[4] = {};
    id<MTLComputePipelineState> hc_up_mix_q6_soa32_mma = nil;
    id<MTLComputePipelineState> hc_up_mix_q6_soa32_prefill = nil;
    id<MTLComputePipelineState> hc_combine = nil;
    id<MTLComputePipelineState> hc_stream_mean = nil;
    id<MTLComputePipelineState> hc_copy_tap = nil;
    id<MTLComputePipelineState> ple_fp16_to_f32 = nil;
    id<MTLComputePipelineState> ple_raw_to_f32 = nil;
    id<MTLComputePipelineState> ple_gate = nil;
    id<MTLComputePipelineState> ple_dilated_conv1d = nil;
    id<MTLComputePipelineState> ple_commit_history = nil;
    id<MTLComputePipelineState> transpose_row_to_ane_fp16 = nil;
    id<MTLComputePipelineState> transpose_ane_fp16_to_row = nil;

    // gdn
    id<MTLComputePipelineState> gdn_conv_silu = nil;
    id<MTLComputePipelineState> gdn_recurrence_gate = nil;
    id<MTLComputePipelineState> gdn_commit_conv_spec = nil;
    id<MTLComputePipelineState> gdn_commit_ssm_spec = nil;
    id<MTLComputePipelineState> gdn_scan_blocks = nil;
    id<MTLComputePipelineState> gdn_commit_scan_blocks = nil;
    id<MTLComputePipelineState> gdn_prefill_prep = nil;
    id<MTLComputePipelineState> gdn_prefill_recurrence = nil;
    id<MTLComputePipelineState> gdn_prefill_post_gate = nil;

    // qsa
    id<MTLComputePipelineState> qsa_qkv_rope_nvfp4_store = nil;
    id<MTLComputePipelineState> qsa_indexer_pool_blocks = nil;
    id<MTLComputePipelineState> qsa_indexer_select_top512 = nil;
    id<MTLComputePipelineState> qsa_indexer_score_split = nil;
    id<MTLComputePipelineState> qsa_indexer_topk_from_scores = nil;
    id<MTLComputePipelineState> qsa_paged_flash_attention = nil;
    id<MTLComputePipelineState> qsa_prefill_flash_attention_gqa8 = nil;
    id<MTLComputePipelineState> qsa_decode_flash_attention_gqa8_split = nil;
    id<MTLComputePipelineState> qsa_decode_split_reduce = nil;
    id<MTLComputePipelineState> qsa_attention_tiles = nil;

    // moe
    id<MTLComputePipelineState> moe_topk8_and_shexp_gate = nil;
    id<MTLComputePipelineState> moe_decode_gate_up_swiglu_iq4xs = nil;
    id<MTLComputePipelineState> moe_decode_down_weighted_q4k = nil;
    id<MTLComputePipelineState> moe_prefill_bucket_sort = nil;
    id<MTLComputePipelineState> moe_batch_bucket_gate_up_iq4xs = nil;
    id<MTLComputePipelineState> moe_batch_bucket_down_q4k = nil;
    id<MTLComputePipelineState> moe_prefill_mma_gate_up_iq4xs = nil;
    id<MTLComputePipelineState> moe_prefill_mma_down_q4k = nil;
    id<MTLComputePipelineState> moe_decode_gate_up_swiglu_iq4_soa32 = nil;
    id<MTLComputePipelineState> moe_decode_down_weighted_q4_soa32 = nil;
    id<MTLComputePipelineState> moe_decode_down_weighted_iq4_soa32 = nil;
    id<MTLComputePipelineState> moe_bucket_sort_compact = nil;
    id<MTLComputePipelineState> moe_bucket_sort_tiles = nil;
    id<MTLComputePipelineState> moe_batch_gate_up_iq4_soa32 = nil;
    id<MTLComputePipelineState> moe_batch_down_q4_soa32 = nil;
    id<MTLComputePipelineState> moe_batch_down_iq4_soa32 = nil;
    id<MTLComputePipelineState> moe_prefill_gate_up_iq4_soa32 = nil;
    id<MTLComputePipelineState> moe_prefill_down_q4_soa32 = nil;
    id<MTLComputePipelineState> moe_prefill_down_iq4_soa32 = nil;
    id<MTLComputePipelineState> moe_prefill_reduce_routes = nil;
    id<MTLComputePipelineState> moe_shared_gate_up_q8_0[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> moe_shared_down_add_q8_0[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> moe_shared_gate_up_q8_0_mma_splitk = nil;
    id<MTLComputePipelineState> moe_shared_swiglu_reduce = nil;
    id<MTLComputePipelineState> moe_shared_down_add_q8_0_mma_m8 = nil;
    id<MTLComputePipelineState> moe_shared_gate_up_q8_0_prefill = nil;
    id<MTLComputePipelineState> moe_shared_down_add_q8_0_prefill = nil;
    id<MTLComputePipelineState> moe_shared_scale_add = nil;

    // qwen4_rows.metal: dot tiles by rows (1, 2), matrix tiles by the groups of 8 rows they take (1, 2, 4)
    struct RowsPair {
        id<MTLComputePipelineState> dot[2] = {};
        id<MTLComputePipelineState> tile[3] = {};
    };
    RowsPair rows_linear_q5_soa32, rows_linear_q8_0, rows_linear_f16, rows_linear_f32;
    RowsPair rows_hc_down_q8_0, rows_hc_up_mix_q6_soa32, rows_hc_up_mix_q8_0;
    RowsPair rows_shared_gate_up, rows_shared_down_add;
    id<MTLComputePipelineState> rows_expert_gate_up = nil;
    id<MTLComputePipelineState> rows_expert_down_q4_soa32 = nil;
    id<MTLComputePipelineState> rows_expert_down_iq4_soa32 = nil;
    id<MTLComputePipelineState> rows_single_gate_up = nil;
    id<MTLComputePipelineState> rows_single_down_q4_soa32 = nil;
    id<MTLComputePipelineState> rows_single_down_iq4_soa32 = nil;
    id<MTLComputePipelineState> rows_head_q6_soa32 = nil;
    id<MTLComputePipelineState> rows_head_q8_0 = nil;
    id<MTLComputePipelineState> rows_prompt_linear_q5_soa32 = nil;
    id<MTLComputePipelineState> rows_prompt_linear_q8_0 = nil;
    id<MTLComputePipelineState> rows_prompt_hc_down_q8_0 = nil;
    id<MTLComputePipelineState> rows_prompt_hc_up_mix_q6_soa32 = nil;
    id<MTLComputePipelineState> rows_prompt_hc_up_mix_q8_0 = nil;
    id<MTLComputePipelineState> rows_prompt_shared_gate_up = nil;
    id<MTLComputePipelineState> rows_prompt_shared_down_add = nil;
    id<MTLComputePipelineState> rows_prompt_expert_gate_up = nil;
    id<MTLComputePipelineState> rows_prompt_expert_down_q4_soa32 = nil;
    id<MTLComputePipelineState> rows_prompt_expert_down_iq4_soa32 = nil;

    // dflash
    id<MTLComputePipelineState> dflash_rmsnorm = nil;
    id<MTLComputePipelineState> dflash_conv_stage = nil;
    id<MTLComputePipelineState> dflash_context_kv_store = nil;
    id<MTLComputePipelineState> dflash_context_kv_store_lanes = nil;
    id<MTLComputePipelineState> dflash_qkv_prepare = nil;
    id<MTLComputePipelineState> draft_attention_split = nil;
    id<MTLComputePipelineState> draft_attention_reduce = nil;
    id<MTLComputePipelineState> dflash_gate_up_swiglu_q8_0_m8 = nil;
    id<MTLComputePipelineState> dflash_swiglu = nil;
};

// Exact top-64 of each logits row [M, vocab] -> out [M, 64], best first (higher logit, then lower token id).
// scratch holds [M, Q4_TOPK_MAX_BLOCKS] u32. The encoder is serial, so each dispatch sees the one before.
inline void encode_logits_topk64(id<MTLComputeCommandEncoder> enc, const Pipelines &pso,
                                 id<MTLBuffer> logits, id<MTLBuffer> scratch, id<MTLBuffer> out,
                                 uint32_t M, uint32_t vocab) {
    [enc setComputePipelineState:pso.logits_topk_blocks];
    [enc setBuffer:logits offset:0 atIndex:0];
    [enc setBuffer:scratch offset:0 atIndex:1];
    [enc setBytes:&vocab length:sizeof(vocab) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(div_ceil(vocab, Q4_TOPK_BLOCK * 256u), M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:pso.logits_topk64];
    [enc setBuffer:logits offset:0 atIndex:0];
    [enc setBuffer:out offset:0 atIndex:1];
    [enc setBytes:&M length:sizeof(M) atIndex:2];
    [enc setBytes:&vocab length:sizeof(vocab) atIndex:3];
    [enc setBuffer:scratch offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

} // namespace

struct Qwen4Engine::Impl {
    std::mutex mu;

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    Pipelines pso;

    GgufStore store;
    AnePrefillEngine ane;

    q4_hal_config_t cfg{};
    std::string shard1_path;
    std::string shard2_path;
    std::string draft_dir_path;
    std::string metallib_path;

    uint32_t max_kv_pages = 0;
    uint32_t max_state_slots = 0;
    static constexpr uint32_t kMaxM = 1024u;
    uint32_t max_prefill_tile = kMaxM; // 1024 for GPU prefill (ANE uses kBucketS=256)
    uint32_t max_decode_rows = Q4_MAX_LANES * Q4_MAX_SPEC;  // 72
    uint32_t max_score_blocks = 0;

    // Pre-resolved views
    LayerViews layers[40];
    const TensorView *tv_token_embd = nullptr;
    const TensorView *tv_output_hc_norm = nullptr;
    const TensorView *tv_output_hc_down = nullptr;
    const TensorView *tv_output_hc_up = nullptr;
    const TensorView *tv_output_weight = nullptr;
    const TensorView *tv_output_cs2 = nullptr;

    const DFlashTensorView *df_fc = nullptr;
    const DFlashTensorView *df_hidden_norm = nullptr;
    const DFlashTensorView *df_final_norm = nullptr;
    const DFlashTensorView *df_select_hidden = nullptr; // [256, 2048]
    const DFlashTensorView *df_select_prev = nullptr;   // [vocab, 256], a row per token before the position
    const DFlashTensorView *df_select_next = nullptr;   // [vocab, 256], a row per candidate
    DFlashLayerViews df_layers[Q4_DFLASH_LAYERS];

    // Persistent pools (KV + per-slot states)
    id<MTLBuffer> kv_pool = nil;         // [max_kv_pages * Q4_KV_PAGE_BYTES]
    id<MTLBuffer> idx_pool = nil;        // [max_kv_pages * Q4_IDX_PAGE_BYTES]
    id<MTLBuffer> gdn_conv_state = nil;  // [max_slots, 30, 3, 8192] BF16
    id<MTLBuffer> gdn_ssm_state = nil;   // [max_slots, 30, 32, 128, 128] BF16
    id<MTLBuffer> ple_history = nil;     // [max_slots, 9, 8192] BF16
    id<MTLBuffer> qsa_pending_k = nil;   // [max_slots, 10, 3, 128] FP32
    id<MTLBuffer> df_ring_k = nil;       // [max_slots, 5, 2048, 2, 128] BF16
    id<MTLBuffer> df_ring_v = nil;       // [max_slots, 5, 2048, 2, 128] BF16
    std::vector<uint32_t> slot_df_ctx_len;
    std::vector<uint32_t> slot_whole_vocab_until; // up to this position a draft takes the whole head

    // Reusable scratch buffers (sized for kMaxM=1024 via placement MTLHeap aliasing!)
    id<MTLHeap>   scratch_heap = nil;
    struct StageSlot {
        id<MTLBuffer> token_ids = nil;    // [kMaxM] u32
        id<MTLBuffer> lanes = nil;        // [Q4_MAX_LANES] Q4LaneDesc
        id<MTLBuffer> page_tables = nil;  // [Q4_MAX_LANES * max_kv_pages] u32
        id<MTLBuffer> ple_fp16 = nil;     // [kMaxM, 2048] f16
        id<MTLBuffer> ple_raw = nil;      // [kMaxM, 16, 72] raw Q4_0/IQ4_NL
        id<MTLCommandBuffer> in_flight_head_cb = nil;
        id<MTLCommandBuffer> in_flight_cb = nil;
    };
    StageSlot stage_slots[2];
    uint32_t stage_cur = 0;
    id<MTLBuffer> buf_lanes_spec_commit = nil; // [Q4_MAX_LANES] Q4LaneDesc
    id<MTLCommandBuffer> spec_commit_cb = nil;
    id<MTLCommandBuffer> last_async_cb = nil;

    struct PreencodedDecode {
        bool valid = false;
        uint32_t stage_idx = 0;
        uint32_t total_M = 0;
        uint32_t n_lanes = 0;
        uint32_t max_lane_toks = 0;
        bool use_sparse = false;
        bool commit_direct = false;
        bool any_stochastic = false;
        id<MTLCommandBuffer> cb_head = nil;
        id<MTLCommandBuffer> cb_body = nil;
    };
    PreencodedDecode pre_dec;

    id<MTLBuffer> buf_token_ids = nil;    // alias to active stage_slots[s].token_ids
    id<MTLBuffer> buf_lanes = nil;        // alias to active stage_slots[s].lanes
    id<MTLBuffer> buf_page_tables = nil;  // alias to active stage_slots[s].page_tables
    id<MTLBuffer> buf_streams = nil;      // [kMaxM, 8192] f32
    id<MTLBuffer> buf_hc_norm = nil;      // [kMaxM, 8192] f32
    id<MTLBuffer> buf_hc_low = nil;       // [kMaxM, 256] f32
    id<MTLBuffer> buf_hc_gate = nil;      // [kMaxM, 8192] f32
    id<MTLBuffer> buf_hc_weights = nil;   // [kMaxM, 4] f32
    id<MTLBuffer> buf_mixed = nil;        // [kMaxM, 2048] f32
    id<MTLBuffer> buf_branch = nil;       // [kMaxM, 2048] f32
    id<MTLBuffer> buf_splitk_part = nil;  // [16, 8, 2048] f32 (1 MiB) for M=3..8 Split-K MMA

    // PLE scratch
    id<MTLBuffer> buf_ple_fp16 = nil;     // [kMaxM, 2048] f16 (decode)
    id<MTLBuffer> buf_ple_raw = nil;      // [kMaxM, 16, 72] raw Q4_0/IQ4_NL (prefill)
    dispatch_queue_t ple_bg_queue = nil;
    dispatch_group_t ple_bg_group = nil;
    std::vector<uint32_t> ple_pf_tokens;
    uint32_t ple_pf_prev2 = 0u;
    uint32_t ple_pf_prev1 = 0u;
    std::vector<uint8_t> ple_pf_raw;
    bool ple_pf_valid = false;
    id<MTLBuffer> buf_ple_f32 = nil;      // [kMaxM, 2048] f32
    id<MTLBuffer> buf_ple_key = nil;      // [kMaxM, 8192] f32
    id<MTLBuffer> buf_ple_val = nil;      // [kMaxM, 2048] f32
    id<MTLBuffer> buf_ple_gated = nil;    // [kMaxM, 8192] f32
    id<MTLBuffer> buf_ple_conv_in = nil;  // [kMaxM, 8192] f32

    // GDN & QSA mixer scratch
    id<MTLBuffer> buf_qkv_gate = nil;     // [kMaxM, 12288] f32 (also QSA q_raw [kMaxM, 8192])
    id<MTLBuffer> buf_qkv_conv = nil;     // [kMaxM, 8192] f32 (also QSA q_normed [kMaxM, 4096])
    id<MTLBuffer> buf_beta_alpha = nil;   // [kMaxM, 64] f32
    id<MTLBuffer> buf_qsa_k = nil;        // [kMaxM, 512] f32
    id<MTLBuffer> buf_qsa_v = nil;        // [kMaxM, 512] f32
    id<MTLBuffer> buf_mixer_out = nil;    // [kMaxM, 4096] f32
    id<MTLBuffer> buf_idx_q = nil;        // [kMaxM, 512] f32
    id<MTLBuffer> buf_idx_k = nil;        // [kMaxM, 128] f32
    id<MTLBuffer> buf_idx_scores = nil;   // [kMaxM, max_score_blocks] f32
    id<MTLBuffer> buf_idx_sel = nil;      // [kMaxM, 512] u32
    id<MTLBuffer> buf_idx_cnt = nil;      // [kMaxM] u32
    id<MTLBuffer> buf_qsa_split_o = nil;  // [16, 8, 16, 256] f32 (2 MiB)
    id<MTLBuffer> buf_qsa_split_ml = nil; // [16, 8, 16] float2 (16 KiB)

    // Speculative verify tapes (only sized for 8 lanes * 9 spec tokens!)
    id<MTLBuffer> buf_gdn_conv_tape = nil; // [30, 8, 9, 8192] f32 (~70 MiB -> let's use per-layer only? No, 30*72*8192*4=70MB!)
    id<MTLBuffer> buf_gdn_ssm_tape = nil;  // [30, 8, 32, 9, 258] f32 (~71 MiB)
    id<MTLBuffer> buf_qsa_idxk_tape = nil; // [10, 72, 128] f32 (360 KiB)

    // MoE scratch
    id<MTLBuffer> buf_exp_ids = nil;       // [kMaxM, 8] u32
    id<MTLBuffer> buf_exp_weights = nil;   // [kMaxM, 8] f32
    id<MTLBuffer> buf_shexp_gate = nil;    // [kMaxM] f32
    id<MTLBuffer> buf_moe_inter = nil;     // [kMaxM * 8, 512] f32 (4 MiB)
    id<MTLBuffer> buf_moe_route_out = nil; // [kMaxM * 8, 2048] f32 (16 MiB)
    id<MTLBuffer> buf_moe_sh_inter = nil;  // [kMaxM, 512] f32
    id<MTLBuffer> buf_moe_offsets = nil;   // [257] u32
    id<MTLBuffer> buf_moe_sorted = nil;    // [kMaxM * 8] Q4SortedRoute (12B each)
    id<MTLBuffer> buf_moe_active = nil;    // [256] u32 compacted non-empty expert IDs
    id<MTLBuffer> buf_moe_tiles = nil;     // [512] Q4MoeTile (12B each: eid, s0, cnt)
    id<MTLBuffer> buf_moe_indirect = nil;  // [8] u32 (2 x 16B-aligned indirect dispatch args)

    // LM head & sampling scratch
    id<MTLBuffer> buf_logits = nil;        // [Q4_MAX_SPEC, vocab] f32 (~9 MiB; also UB[M, V] in CS2 greedy mode!)
    id<MTLBuffer> buf_argmax_part = nil;   // [Q4_MAX_SPEC, 4096] Q4ArgmaxPair
    id<MTLBuffer> buf_argmax_out = nil;    // [Q4_MAX_SPEC] Q4ArgmaxPair
    id<MTLBuffer> buf_topk_out = nil;      // [Q4_MAX_SPEC, 64] Q4TopKCandidate
    id<MTLBuffer> buf_cs_xh = nil;         // [Q4_MAX_SPEC, 2048] f16
    id<MTLBuffer> buf_cs_xbias = nil;      // [Q4_MAX_SPEC, 64] f32
    id<MTLBuffer> buf_cs_xnorm = nil;      // [Q4_MAX_SPEC] f32
    id<MTLBuffer> buf_cs_wbar_dot = nil;   // [Q4_MAX_SPEC] f32
    id<MTLBuffer> buf_cs_tau = nil;        // [Q4_MAX_SPEC] Q4ArgmaxPair
    id<MTLBuffer> buf_cs_surv_cnt = nil;   // [Q4_MAX_SPEC] u32 (shared for diagnostics)
    id<MTLBuffer> buf_cs_surv_ids = nil;   // [Q4_MAX_SPEC, 16384] u32
    id<MTLBuffer> buf_cs_ref_out = nil;    // [Q4_MAX_SPEC] Q4ArgmaxPair (shared for Q4_CS2_VERIFY=1)

    // DFlash2 scratch
    static constexpr uint32_t kDraftSplits = 12u; // threadgroups that share the window of a draft's attention, times 4
    // Q4_DRAFT_SPLITS: fewer of them, should a GPU prefer that.
    const uint32_t draft_splits = std::getenv("Q4_DRAFT_SPLITS")
        ? std::clamp<uint32_t>(uint32_t(std::atoi(std::getenv("Q4_DRAFT_SPLITS"))), 1u, kDraftSplits) : kDraftSplits;
    id<MTLBuffer> buf_df_taps = nil;       // [kMaxM, 5 * 2048] f32 (10 MiB)
    id<MTLBuffer> buf_df_ctx_proj = nil;   // [kMaxM, 2048] f32
    id<MTLBuffer> buf_df_ctx_hid = nil;    // [kMaxM, 2048] f32
    id<MTLBuffer> buf_df_x0 = nil;         // [8, 2048] f32
    id<MTLBuffer> buf_df_x1 = nil;         // [8, 2048] f32
    id<MTLBuffer> buf_df_norm = nil;       // [8, 2048] f32
    id<MTLBuffer> buf_df_dyn = nil;        // [8, 512] f32
    id<MTLBuffer> buf_df_conv = nil;       // [8, 2048] f32
    id<MTLBuffer> buf_df_q = nil;          // [8, 2048] f32
    id<MTLBuffer> buf_df_k = nil;          // [kMaxM, 256] f32
    id<MTLBuffer> buf_df_v = nil;          // [kMaxM, 256] f32
    id<MTLBuffer> buf_df_attn = nil;       // [8, 2048] f32
    id<MTLBuffer> buf_df_split_o = nil;    // [kDraftSplits, 16, 8, 128] f32
    id<MTLBuffer> buf_df_split_ml = nil;   // [kDraftSplits, 16, 8] f32 x 2
    id<MTLBuffer> buf_df_proj = nil;       // [8, 2048] f32
    id<MTLBuffer> buf_df_gate = nil;       // [8, 6144] f32
    id<MTLBuffer> buf_df_up = nil;         // [8, 6144] f32
    id<MTLBuffer> buf_df_inter = nil;      // [8, 6144] f32
    id<MTLBuffer> buf_df_select = nil;     // [8, 256] f32 (shared: the CPU scores the candidates)

    // Accounting & stats
    uint64_t kv_pool_bytes = 0;
    uint64_t state_pool_bytes = 0;
    uint64_t scratch_bytes = 0;
    id<MTLResidencySet> state_set = nil;  // KV pages, lane state, scratch: anonymous memory
    id<MTLResidencySet> weight_set = nil; // clean file pages; nil until first use or when unsupported
    id<MTLResidencySet> core_set = nil;   // non-MoE core buffers wired early during cold streaming
    bool residency_held = false;

    // Cold-start selective / layer-pipelined streaming state + background full wiring
    static constexpr uint32_t kColdCompactMaxExperts = 160u;
    id<MTLBuffer> cold_embd_buf = nil;
    id<MTLBuffer> cold_moe_scratch = nil;
    uint32_t cold_moe_scratch_cap_experts = 0;

    // --expert-memory-gb: every pass is a cold pass, and each layer keeps its recently used experts in a buffer.
    static constexpr uint32_t kLayers = 40u;
    static constexpr uint64_t kExpertBytes = 3ULL * 524288ULL + 2ULL * 65536ULL + 131072ULL;
    uint32_t expert_slots = 0; // per layer; 0 = all experts are loaded
    ExpertCache expert_cache;
    std::vector<id<MTLBuffer>> expert_pool; // one per layer, allocated on first use
    std::vector<uint32_t> expert_missing;   // scratch for one layer
    std::atomic<bool> cold_streaming_mode{false};
    std::atomic<bool> weight_set_partial{false};
    std::atomic<bool> core_prefetch_cancel{false};
    std::atomic<bool> core_prefetch_active{false};
    std::atomic<bool> core_prefetch_full{false};
    std::atomic<bool> core_full_done{false};
    std::atomic<int32_t> core_layer_ready{-1};
    std::atomic<bool> core_tail_ready{false};
    std::mutex core_cv_mu;
    std::condition_variable core_cv;
    std::thread core_prefetch_thread;

    std::atomic<bool> bg_wire_cancel{false};
    std::atomic<bool> bg_wire_running{false};
    std::atomic<bool> bg_wire_done{false};
    std::thread bg_wire_thread;
    bool weights_loaded = false;
    bool ane_loaded = false;
    bool ane_requested = false;
    bool dflash_ready = false;
    bool profile_enabled = false;
    double trace_last_end = 0.0;
    bool trace_steps = false; // Q4_STEP_TRACE: where the time of every step goes, on stderr
    bool profiled_m1 = false;
    bool profiled_m8 = false;
    bool profiled_prefill = false;
    bool profiled_draft = false;
    bool cs2_disabled = false;
    bool cs2_verify = false;
    uint64_t cs2_verify_rows = 0;
    uint64_t cs2_verify_mismatches = 0;
    uint64_t cs2_verify_logit_mismatches = 0;
    uint64_t cs2_verify_total_surv = 0;
    uint32_t cs2_verify_max_surv = 0;
    double   cs2_verify_max_logit_diff = 0.0;

    double run_timed_cb(void (^encode_fn)(id<MTLComputeCommandEncoder>)) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_fn(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double dt = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return (dt > 0.0) ? dt : 0.0;
    }

    void print_tensor_summary() {
        auto tname = [](GgmlType t) -> const char* {
            switch (t) {
                case GgmlType::F32: return "F32";
                case GgmlType::F16: return "F16";
                case GgmlType::BF16: return "BF16";
                case GgmlType::Q8_0: return "Q8_0";
                case GgmlType::Q4_K: return "Q4_K";
                case GgmlType::Q5_K: return "Q5_K";
                case GgmlType::Q6_K: return "Q6_K";
                case GgmlType::IQ4_XS: return "IQ4_XS";
                case GgmlType::IQ4_SOA32: return "IQ4SOA";
                case GgmlType::Q4_SOA32: return "Q4SOA";
                case GgmlType::Q5_SOA32: return "Q5SOA";
                case GgmlType::Q6_SOA32: return "Q6SOA";
                case GgmlType::WHT_Q5_SOA32: return "WHTQ5";
                case GgmlType::WHT_CS2_SOA32: return "CS2";
                default: return "OTHER";
            }
        };
        auto show = [&](const char *label, const TensorView *tv) {
            if (!tv) return;
            fprintf(stderr, "  %-26s type=%-6s bytes=%7.2f MB\n", label, tname(tv->type), tv->byte_size / 1048576.0);
        };
        fprintf(stderr, "[Q4_PROFILE] Tensor types (L0 GDN, L3 QSA, Global):\n");
        show("token_embd", tv_token_embd);
        show("output.weight (LM head)", tv_output_weight);
        show("output.weight.cs2 (CS2)", tv_output_cs2);
        show("L0.hc_attn_down_inject", layers[0].hc_attn_down_inject);
        show("L0.hc_attn_up", layers[0].hc_attn_up);
        show("L0.attn_qkv_gate", layers[0].attn_qkv_gate);
        show("L0.ssm_beta_alpha", layers[0].ssm_beta_alpha);
        show("L0.ssm_out", layers[0].ssm_out);
        show("L0.ffn_gate_exps", layers[0].ffn_gate_exps);
        show("L0.ffn_up_exps", layers[0].ffn_up_exps);
        show("L0.ffn_down_exps", layers[0].ffn_down_exps);
        show("L0.ffn_gate_shexp", layers[0].ffn_gate_shexp);
        show("L0.ffn_down_shexp", layers[0].ffn_down_shexp);
        show("L3.attn_q", layers[3].attn_q);
        show("L3.attn_k", layers[3].attn_k);
        show("L3.attn_v", layers[3].attn_v);
        show("L3.attn_output", layers[3].attn_output);
        show("L3.idx_k_proj", layers[3].idx_k_proj);
        show("L3.idx_q_proj", layers[3].idx_q_proj);
        show("L1.ple_key", layers[1].ple_key);
        show("L1.ple_value", layers[1].ple_value);
        // Check if types vary across layers
        int q8_cnt=0, q4k_cnt=0, q5k_cnt=0, q6k_cnt=0, iq4_cnt=0;
        for (int L = 0; L < 40; ++L) {
            auto count_t = [&](const TensorView *tv) {
                if (!tv) return;
                if (tv->type == GgmlType::Q8_0) q8_cnt++;
                else if (tv->type == GgmlType::Q4_K) q4k_cnt++;
                else if (tv->type == GgmlType::Q5_K) q5k_cnt++;
                else if (tv->type == GgmlType::Q6_K) q6k_cnt++;
                else if (tv->type == GgmlType::IQ4_XS) iq4_cnt++;
            };
            count_t(layers[L].attn_qkv_gate);
            count_t(layers[L].ssm_out);
            count_t(layers[L].attn_q);
            count_t(layers[L].attn_output);
        }
        fprintf(stderr, "  Dense mixer counts across 40L: Q8_0=%d Q4_K=%d Q5_K=%d Q6_K=%d IQ4_XS=%d\n",
                q8_cnt, q4k_cnt, q5k_cnt, q6k_cnt, iq4_cnt);
    }

    void profile_40_layers(const char *tag, uint32_t M, uint32_t n_lanes, uint32_t max_lane_toks,
                           bool use_sparse, bool commit_direct, bool run_lm_head, uint32_t lm_row_start, uint32_t lm_M) {
        double ms_embed=0, ms_ple=0, ms_hc=0, ms_gdn_lin=0, ms_gdn_core=0;
        double ms_qsa_lin=0, ms_qsa_core=0, ms_moe_route=0, ms_moe_routed=0, ms_moe_shared=0;
        double ms_outhc=0, ms_lmhead=0;

        ms_embed = run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
            encode_embed_hc_init(enc, M);
        });

        for (uint32_t L = 0; L < 40u; ++L) {
            const LayerViews &lv = layers[L];
            if (lv.has_ple) {
                ms_ple += run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                    encode_ple_layer(enc, lv, M, n_lanes, max_lane_toks, commit_direct);
                });
            }
            const bool fuse_prev_ffn = (L > 0u && !lv.has_ple);
            ms_hc += run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                encode_hc_mix(enc, lv.hc_attn_norm, lv.hc_attn_down_inject, lv.hc_attn_up,
                              M, fuse_prev_ffn, true, buf_mixed);
            });
            if (!lv.is_qsa) {
                ms_gdn_lin += run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                    encode_linear(enc, lv.attn_qkv_gate, buf_mixed, 0, buf_qkv_gate, 0, M, 12288u, Q4_HIDDEN);
                    encode_linear(enc, lv.ssm_beta_alpha, buf_mixed, 0, buf_beta_alpha, 0, M, 64u, Q4_HIDDEN);
                });
                ms_gdn_core += run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                    encode_gdn_mixer_core(enc, lv, M, n_lanes, max_lane_toks, commit_direct);
                });
                ms_gdn_lin += run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                    encode_linear(enc, lv.ssm_out, buf_mixer_out, 0, buf_branch, 0, M, Q4_HIDDEN, 4096u);
                });
            } else {
                ms_qsa_lin += run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                    encode_linear(enc, lv.attn_q, buf_mixed, 0, buf_qkv_gate, 0, M, 8192u, Q4_HIDDEN);
                    encode_linear(enc, lv.attn_k, buf_mixed, 0, buf_qsa_k, 0, M, 512u, Q4_HIDDEN);
                    encode_linear(enc, lv.attn_v, buf_mixed, 0, buf_qsa_v, 0, M, 512u, Q4_HIDDEN);
                    id<MTLBuffer> idx_k_buf = commit_direct ? buf_idx_k : buf_qsa_idxk_tape;
                    uint64_t idx_k_off = commit_direct ? 0 : (static_cast<uint64_t>(lv.qsa_idx) * max_decode_rows * Q4_INDEXER_DIM * sizeof(float));
                    encode_linear(enc, lv.idx_k_proj, buf_mixed, 0, idx_k_buf, idx_k_off, M, Q4_INDEXER_DIM, Q4_HIDDEN);
                    if (use_sparse) {
                        encode_linear(enc, lv.idx_q_proj, buf_mixed, 0, buf_idx_q, 0, M, Q4_INDEXER_HEADS * Q4_INDEXER_DIM, Q4_HIDDEN);
                    }
                });
                ms_qsa_core += run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                    encode_qsa_mixer_core(enc, lv, M, n_lanes, use_sparse, commit_direct);
                });
                ms_qsa_lin += run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                    encode_linear(enc, lv.attn_output, buf_mixer_out, 0, buf_branch, 0, M, Q4_HIDDEN, 4096u);
                });
            }
            ms_hc += run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                encode_hc_mix(enc, lv.hc_ffn_norm, lv.hc_ffn_down_inject, lv.hc_ffn_up,
                              M, true, true, buf_mixed);
            });
            ms_moe_route  += run_timed_cb(^(id<MTLComputeCommandEncoder> enc) { encode_moe_route(enc, lv, M); });
            if (L == 0u && M >= 16u && lv.ffn_gate_exps->type == GgmlType::IQ4_SOA32) {
                Q4MoeParams mp{M, Q4_HIDDEN, Q4_EXPERT_FFN, Q4_EXPERTS, Q4_TOP_K, Q4_EXPERT_FFN / 32u, Q4_HIDDEN / 64u, 0};
                double t_s = run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pso.moe_bucket_sort_tiles];
                    [enc setBuffer:buf_exp_ids offset:0 atIndex:0]; [enc setBuffer:buf_exp_weights offset:0 atIndex:1];
                    [enc setBuffer:buf_moe_offsets offset:0 atIndex:2]; [enc setBuffer:buf_moe_sorted offset:0 atIndex:3];
                    [enc setBuffer:buf_moe_tiles offset:0 atIndex:4]; [enc setBuffer:buf_moe_indirect offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                double t_gu = run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                    id<MTLBuffer> gbuf = tv_buf(lv.ffn_gate_exps), ubuf = tv_buf(lv.ffn_up_exps);
                [enc setComputePipelineState:pso.moe_prefill_gate_up_iq4_soa32];
                    [enc setBuffer:gbuf offset:lv.ffn_gate_exps->metal_offset atIndex:0]; [enc setBuffer:gbuf offset:lv.ffn_gate_exps->scale_offset atIndex:1];
                    [enc setBuffer:ubuf offset:lv.ffn_up_exps->metal_offset atIndex:2]; [enc setBuffer:ubuf offset:lv.ffn_up_exps->scale_offset atIndex:3];
                    [enc setBuffer:buf_mixed offset:0 atIndex:4]; [enc setBuffer:buf_moe_sorted offset:0 atIndex:5];
                    [enc setBuffer:buf_moe_tiles offset:0 atIndex:6]; [enc setBuffer:buf_moe_inter offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_moe_indirect indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
                double t_dn = run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                    id<MTLBuffer> dbuf = tv_buf(lv.ffn_down_exps);
                    id<MTLComputePipelineState> dn_pso = (lv.ffn_down_exps->type == GgmlType::IQ4_SOA32)
                        ? pso.moe_prefill_down_iq4_soa32 : pso.moe_prefill_down_q4_soa32;
                    [enc setComputePipelineState:dn_pso];
                    [enc setBuffer:dbuf offset:lv.ffn_down_exps->metal_offset atIndex:0]; [enc setBuffer:dbuf offset:lv.ffn_down_exps->scale_offset atIndex:1];
                    [enc setBuffer:buf_moe_inter offset:0 atIndex:2]; [enc setBuffer:buf_moe_sorted offset:0 atIndex:3];
                    [enc setBuffer:buf_moe_tiles offset:0 atIndex:4]; [enc setBuffer:buf_moe_route_out offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_moe_indirect indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
                double t_rd = run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pso.moe_prefill_reduce_routes];
                    [enc setBuffer:buf_moe_route_out offset:0 atIndex:0]; [enc setBuffer:buf_branch offset:0 atIndex:1];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 2u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                fprintf(stderr, "  [L0 MoE M=%u split] sort=%.3fms gate_up=%.3fms (x40=%.1f) down=%.3fms (x40=%.1f) reduce=%.3fms\n",
                        M, t_s, t_gu, t_gu * 40.0, t_dn, t_dn * 40.0, t_rd);
                ms_moe_routed += (t_s + t_gu + t_dn + t_rd);
            } else {
                ms_moe_routed += run_timed_cb(^(id<MTLComputeCommandEncoder> enc) { encode_moe_routed(enc, lv, M); });
            }
            ms_moe_shared += run_timed_cb(^(id<MTLComputeCommandEncoder> enc) { encode_moe_shared(enc, lv, M); });
            if (L == 0u || L == 39u) {
                ms_hc += run_timed_cb(^(id<MTLComputeCommandEncoder> enc) { encode_hc_combine(enc, M); });
            }
        }
        if (run_lm_head) {
            ms_outhc = run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                encode_hc_mix(enc, tv_output_hc_norm, tv_output_hc_down, tv_output_hc_up, M, false, false, buf_mixed);
            });
            ms_lmhead = run_timed_cb(^(id<MTLComputeCommandEncoder> enc) {
                encode_lm_head_chunk(enc, buf_mixed, lm_row_start, lm_M, false);
            });
        }
        double tot = ms_embed + ms_ple + ms_hc + ms_gdn_lin + ms_gdn_core + ms_qsa_lin + ms_qsa_core +
                     ms_moe_route + ms_moe_routed + ms_moe_shared + ms_outhc + ms_lmhead;
        fprintf(stderr,
            "[Q4_PROFILE %s M=%u] TOTAL=%.2fms | embed=%.2f ple=%.2f hc=%.2f gdn_lin=%.2f gdn_core=%.2f "
            "qsa_lin=%.2f qsa_core=%.2f moe_route=%.2f moe_routed=%.2f moe_shared=%.2f outhc=%.2f lmhead=%.2f\n",
            tag, M, tot, ms_embed, ms_ple, ms_hc, ms_gdn_lin, ms_gdn_core,
            ms_qsa_lin, ms_qsa_core, ms_moe_route, ms_moe_routed, ms_moe_shared, ms_outhc, ms_lmhead);
    }

    // Rebuilt whenever weights are loaded. Sets retain their allocations, so clear them before weights are freed.
    void build_residency_sets() {
        MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
        NSError *nserr = nil;
        state_set = [device newResidencySetWithDescriptor:desc error:&nserr];
        weight_set = [device newResidencySetWithDescriptor:desc error:&nserr];
        core_set = [device newResidencySetWithDescriptor:desc error:&nserr];
        for (void *p : store.all_buffers()) [weight_set addAllocation:(__bridge id<MTLBuffer>)p];
        [weight_set commit];
        const id<MTLAllocation> state[] = {kv_pool, idx_pool, gdn_conv_state, gdn_ssm_state, ple_history,
                                           qsa_pending_k, df_ring_k, df_ring_v, scratch_heap, buf_exp_ids,
                                           buf_splitk_part};
        for (id<MTLAllocation> a : state) {
            if (a) [state_set addAllocation:a];
        }
        [state_set commit];
    }

    void bind_stage_slot(uint32_t s) {
        buf_token_ids = stage_slots[s].token_ids;
        buf_lanes = stage_slots[s].lanes;
        buf_page_tables = stage_slots[s].page_tables;
        buf_ple_fp16 = stage_slots[s].ple_fp16;
        buf_ple_raw = stage_slots[s].ple_raw;
    }

    bool acquire_stage_slot(uint32_t s, std::string &err) {
        id<MTLCommandBuffer> prev_head = stage_slots[s].in_flight_head_cb;
        id<MTLCommandBuffer> prev = stage_slots[s].in_flight_cb;
        stage_slots[s].in_flight_head_cb = nil;
        stage_slots[s].in_flight_cb = nil;
        if (prev) {
            [prev waitUntilCompleted];
            if ((prev_head && [prev_head status] == MTLCommandBufferStatusError) ||
                [prev status] == MTLCommandBufferStatusError) {
                id<MTLCommandBuffer> bad = (prev_head && [prev_head status] == MTLCommandBufferStatusError) ? prev_head : prev;
                err = "Previous Metal command buffer failed: " +
                      std::string([[[bad error] localizedDescription] UTF8String]);
                return false;
            }
        }
        bind_stage_slot(s);
        return true;
    }

    void discard_preencoded() {
        pre_dec.valid = false;
        pre_dec.cb_head = nil;
        pre_dec.cb_body = nil;
    }

    void drain_async() {
        discard_preencoded();
        for (uint32_t i = 0; i < 2u; ++i) {
            stage_slots[i].in_flight_head_cb = nil;
            if (stage_slots[i].in_flight_cb) {
                [stage_slots[i].in_flight_cb waitUntilCompleted];
                stage_slots[i].in_flight_cb = nil;
            }
        }
        if (spec_commit_cb) {
            [spec_commit_cb waitUntilCompleted];
            spec_commit_cb = nil;
        }
        if (last_async_cb) {
            [last_async_cb waitUntilCompleted];
            last_async_cb = nil;
        }
    }

    void stop_core_prefetch() {
        core_prefetch_cancel.store(true, std::memory_order_release);
        core_cv.notify_all();
        if (core_prefetch_thread.joinable()) {
            core_prefetch_thread.join();
        }
        core_prefetch_active.store(false, std::memory_order_release);
        core_prefetch_cancel.store(false, std::memory_order_release);
    }

    void ensure_weight_set_complete() {
        if (!weight_set || !weight_set_partial.load(std::memory_order_acquire)) return;
        drain_async();
        [weight_set removeAllAllocations];
        for (void *p : store.all_buffers()) {
            [weight_set addAllocation:(__bridge id<MTLBuffer>)p];
        }
        [weight_set commit];
        weight_set_partial.store(false, std::memory_order_release);
    }

    void start_core_prefetch(bool full_layers) {
        stop_core_prefetch();
        discard_preencoded();
        core_prefetch_full.store(full_layers, std::memory_order_release);
        core_full_done.store(false, std::memory_order_release);
        core_layer_ready.store(-1, std::memory_order_release);
        core_tail_ready.store(false, std::memory_order_release);
        core_prefetch_cancel.store(false, std::memory_order_release);
        core_prefetch_active.store(true, std::memory_order_release);
        const bool wire_full_ws = (full_layers && weight_set != nil && !bg_wire_running.load(std::memory_order_acquire));
        if (wire_full_ws) {
            drain_async();
            release_cold_scratch();
            if (core_set) {
                [core_set endResidency];
                [core_set removeAllAllocations];
                [core_set commit];
            }
            [weight_set removeAllAllocations];
            [weight_set commit];
            weight_set_partial.store(true, std::memory_order_release);
        } else if (!full_layers && core_set) {
            [core_set removeAllAllocations];
        }
        core_prefetch_thread = std::thread([this, full_layers, wire_full_ws]() {
            @autoreleasepool {
                const uint32_t nl = store.dims().num_layers;
                const auto &spans = store.weight_spans();
                auto wire_core_layers = [&](uint32_t l_lo, uint32_t l_hi, bool add_tail) {
                    if (!core_set || core_prefetch_cancel.load(std::memory_order_acquire)) return;
                    for (size_t i = 0; i < spans.size(); ++i) {
                        const auto &sp = spans[i];
                        const bool is_layer_core = (!sp.is_moe && sp.layer >= static_cast<int32_t>(l_lo) &&
                                                    sp.layer <= static_cast<int32_t>(l_hi));
                        const bool is_tail_core = (add_tail && sp.layer == -1 && !sp.is_token_embd);
                        if (is_layer_core || is_tail_core) {
                            void *p = store.metal_buffer(static_cast<uint32_t>(i));
                            if (p) [core_set addAllocation:(__bridge id<MTLBuffer>)p];
                        }
                    }
                    if (add_tail && store.dflash_buffer()) {
                        [core_set addAllocation:(__bridge id<MTLBuffer>)store.dflash_buffer()];
                    }
                    [core_set commit];
                    [core_set requestResidency];
                };
                auto wire_ws_layers = [&](uint32_t l_lo, uint32_t l_hi) {
                    if (!wire_full_ws || core_prefetch_cancel.load(std::memory_order_acquire)) return;
                    for (size_t i = 0; i < spans.size(); ++i) {
                        const auto &sp = spans[i];
                        if (sp.layer >= static_cast<int32_t>(l_lo) && sp.layer <= static_cast<int32_t>(l_hi)) {
                            void *p = store.metal_buffer(static_cast<uint32_t>(i));
                            if (p) [weight_set addAllocation:(__bridge id<MTLBuffer>)p];
                        }
                    }
                    [weight_set commit];
                    [weight_set requestResidency];
                };

                uint32_t batch_start = 0u;
                for (uint32_t L = 0; L < nl; ++L) {
                    if (core_prefetch_cancel.load(std::memory_order_acquire)) break;
                    if (full_layers) {
                        store.page_in_layer_full(L, &core_prefetch_cancel);
                        // Wire full layers incrementally directly into weight_set so GPU prefill runs on
                        // wired buffers with zero AGX per-CB re-wiring and no post-prefill bg_wire pass.
                        if (L == 0u || ((L + 1u) % 4u == 0u) || L == nl - 1u) {
                            wire_ws_layers(batch_start, L);
                            batch_start = L + 1u;
                            {
                                std::lock_guard<std::mutex> lk(core_cv_mu);
                                core_layer_ready.store(static_cast<int32_t>(L), std::memory_order_release);
                            }
                            core_cv.notify_all();
                        }
                    } else {
                        store.page_in_layer_non_moe(L, &core_prefetch_cancel);
                        // Wire non-MoE core layers into core_set BEFORE signaling them ready so AGX never
                        // re-wires non-MoE buffers across the 41 command buffers or cold decode steps.
                        if (L == 0u || L == 7u || L == 15u || L == 23u || L == 31u || L == nl - 1u) {
                            wire_core_layers(batch_start, L, false);
                            batch_start = L + 1u;
                            {
                                std::lock_guard<std::mutex> lk(core_cv_mu);
                                core_layer_ready.store(static_cast<int32_t>(L), std::memory_order_release);
                            }
                            core_cv.notify_all();
                        }
                    }
                }
                if (!core_prefetch_cancel.load(std::memory_order_acquire)) {
                    store.page_in_tail(true, &core_prefetch_cancel);
                    if (wire_full_ws && !core_prefetch_cancel.load(std::memory_order_acquire)) {
                        for (size_t i = 0; i < spans.size(); ++i) {
                            const auto &sp = spans[i];
                            if (sp.layer == -1 && !sp.is_token_embd) {
                                void *p = store.metal_buffer(static_cast<uint32_t>(i));
                                if (p) [weight_set addAllocation:(__bridge id<MTLBuffer>)p];
                            }
                        }
                        if (store.dflash_buffer()) {
                            [weight_set addAllocation:(__bridge id<MTLBuffer>)store.dflash_buffer()];
                        }
                        [weight_set commit];
                        [weight_set requestResidency];
                    } else if (!full_layers) {
                        wire_core_layers(batch_start, nl - 1u, true);
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(core_cv_mu);
                    core_tail_ready.store(true, std::memory_order_release);
                }
                core_cv.notify_all();
                // Finish wiring token_embd into weight_set while the GPU computes the tail/LM head,
                // so subsequent prefill chunks and decode run immediately on the warm 1-CB path.
                if (wire_full_ws && !core_prefetch_cancel.load(std::memory_order_acquire)) {
                    for (size_t i = 0; i < spans.size(); ++i) {
                        if (core_prefetch_cancel.load(std::memory_order_acquire)) break;
                        const auto &sp = spans[i];
                        if (sp.layer == -1 && sp.is_token_embd) {
                            store.weight_map().page_in_range(sp.file_off, sp.len, &core_prefetch_cancel, 8u, false);
                        }
                    }
                    if (!core_prefetch_cancel.load(std::memory_order_acquire)) {
                        for (size_t i = 0; i < spans.size(); ++i) {
                            const auto &sp = spans[i];
                            if (sp.layer == -1 && sp.is_token_embd) {
                                void *p = store.metal_buffer(static_cast<uint32_t>(i));
                                if (p) [weight_set addAllocation:(__bridge id<MTLBuffer>)p];
                            }
                        }
                        [weight_set commit];
                        [weight_set requestResidency];
                        weight_set_partial.store(false, std::memory_order_release);
                        cold_streaming_mode.store(false, std::memory_order_release);
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(core_cv_mu);
                    if (full_layers && !core_prefetch_cancel.load(std::memory_order_acquire)) {
                        core_full_done.store(true, std::memory_order_release);
                    }
                    core_prefetch_active.store(false, std::memory_order_release);
                }
                core_cv.notify_all();
            }
        });
    }

    void wait_core_layer(int32_t L) {
        if (core_layer_ready.load(std::memory_order_acquire) >= L) return;
        std::unique_lock<std::mutex> lk(core_cv_mu);
        core_cv.wait(lk, [&]() {
            return core_layer_ready.load(std::memory_order_acquire) >= L ||
                   !core_prefetch_active.load(std::memory_order_acquire);
        });
    }

    void wait_core_tail() {
        if (core_tail_ready.load(std::memory_order_acquire)) return;
        std::unique_lock<std::mutex> lk(core_cv_mu);
        core_cv.wait(lk, [&]() {
            return core_tail_ready.load(std::memory_order_acquire) ||
                   !core_prefetch_active.load(std::memory_order_acquire);
        });
    }

    void release_cold_scratch() {
        if (cold_moe_scratch && state_set) {
            [state_set removeAllocation:cold_moe_scratch];
            [state_set commit];
        }
        cold_moe_scratch = nil;
        cold_moe_scratch_cap_experts = 0;
    }

    void reap_bg_wire() {
        if (bg_wire_done.load(std::memory_order_acquire)) {
            if (bg_wire_thread.joinable()) bg_wire_thread.join();
            bg_wire_done.store(false, std::memory_order_release);
            if (!cold_streaming_mode.load(std::memory_order_acquire)) {
                discard_preencoded();
                release_cold_scratch();
                cold_embd_buf = nil;
                if (core_set) {
                    [core_set endResidency];
                    [core_set removeAllAllocations];
                    [core_set commit];
                }
            }
        }
    }

    void stop_bg_wire() {
        bg_wire_cancel.store(true, std::memory_order_release);
        if (bg_wire_thread.joinable()) {
            bg_wire_thread.join();
        }
        bg_wire_running.store(false, std::memory_order_release);
        bg_wire_done.store(false, std::memory_order_release);
        bg_wire_cancel.store(false, std::memory_order_release);
        stop_core_prefetch();
        cold_streaming_mode.store(false, std::memory_order_release);
        core_full_done.store(false, std::memory_order_release);
        release_cold_scratch();
        cold_embd_buf = nil;
    }

    void start_bg_wire() {
        reap_bg_wire();
        if (expert_slots > 0u) return; // the experts do not all fit: stay in cold mode
        if (bg_wire_running.load(std::memory_order_acquire) ||
            !cold_streaming_mode.load(std::memory_order_acquire) ||
            !weight_set) {
            return;
        }
        discard_preencoded();
        stop_core_prefetch();
        ensure_weight_set_complete();
        // Drop the large prefill scratch buffer before wiring 22 GB so anonymous memory stays minimal (0 swapouts).
        release_cold_scratch();
        bg_wire_cancel.store(false, std::memory_order_release);
        bg_wire_done.store(false, std::memory_order_release);
        bg_wire_running.store(true, std::memory_order_release);
        void *dev_ptr = (__bridge void *)device;
        void *ws_ptr = (__bridge void *)weight_set;
        bg_wire_thread = std::thread([this, dev_ptr, ws_ptr]() {
            const bool ok = store.wire_cancellable(dev_ptr, ws_ptr, bg_wire_cancel, 8u, false);
            if (ok) {
                cold_streaming_mode.store(false, std::memory_order_release);
            }
            bg_wire_running.store(false, std::memory_order_release);
            bg_wire_done.store(true, std::memory_order_release);
        });
    }

    id<MTLBuffer> ensure_cold_embd_buf() {
        if (!cold_embd_buf) {
            const uint64_t bytes = static_cast<uint64_t>(max_prefill_tile) * 2176ULL;
            cold_embd_buf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        }
        return cold_embd_buf;
    }

    id<MTLBuffer> ensure_cold_moe_scratch(uint32_t need_experts) {
        const uint32_t target = std::min(max_scratch_experts(), ((need_experts + 15u) & ~15u));
        if (!cold_moe_scratch || cold_moe_scratch_cap_experts < target) {
            if (cold_moe_scratch && state_set) {
                [state_set removeAllocation:cold_moe_scratch];
            }
            const uint64_t kE = std::max(16u, target);
            const uint64_t bytes = kE * kExpertBytes;
            cold_moe_scratch = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            cold_moe_scratch_cap_experts = cold_moe_scratch ? static_cast<uint32_t>(kE) : 0u;
            if (cold_moe_scratch && state_set) {
                [state_set addAllocation:cold_moe_scratch];
                [state_set commit];
                [state_set requestResidency];
            }
        }
        return cold_moe_scratch;
    }

    // A long prompt uses nearly every expert of a layer. Without room for all of them they go through the scratch
    // buffer one layer at a time.
    uint32_t max_scratch_experts() const { return expert_slots > 0u ? ExpertCache::kExperts : kColdCompactMaxExperts; }

    // Turns a memory limit into slots per layer. A limit with room for every expert is no limit.
    bool configure_expert_memory(uint64_t bytes, std::string &err) {
        expert_slots = 0;
        const uint64_t slots = bytes / (kLayers * kExpertBytes);
        if (bytes == 0 || slots >= ExpertCache::kExperts) return true;
        if (slots < Q4_TOP_K) {
            err = "expert memory is too small: one token needs " + std::to_string(Q4_TOP_K) + " experts of every layer";
            return false;
        }
        if (!store.has_granular_buffers()) {
            err = "an expert memory limit needs the repacked weight cache, which could not be mapped";
            return false;
        }
        for (const LayerViews &lv : layers) {
            const bool repacked = lv.ffn_gate_exps->type == GgmlType::IQ4_SOA32 &&
                                  lv.ffn_up_exps->type == GgmlType::IQ4_SOA32 &&
                                  (lv.ffn_down_exps->type == GgmlType::Q4_SOA32 ||
                                   lv.ffn_down_exps->type == GgmlType::IQ4_SOA32);
            if (!repacked) {
                err = "an expert memory limit needs experts in IQ4_XS (down projections also in Q4_K)";
                return false;
            }
        }
        expert_slots = static_cast<uint32_t>(slots);
        expert_cache.reset(kLayers, expert_slots);
        return true;
    }

    // Weights in memory while serving: all of them, or with a limit the experts' slots, the scratch buffer and the rest.
    uint64_t served_weights_bytes() const {
        if (expert_slots == 0u) return store.metal_bytes();
        uint64_t experts = 0;
        for (const auto &sp : store.weight_spans()) {
            if (sp.is_moe) experts += sp.len;
        }
        return store.metal_bytes() - std::min(store.metal_bytes(), experts) +
               (kLayers * expert_slots + ExpertCache::kExperts) * kExpertBytes;
    }

    id<MTLBuffer> ensure_expert_pool(uint32_t L) {
        if (expert_pool.empty()) expert_pool.resize(kLayers);
        if (!expert_pool[L]) {
            expert_pool[L] = [device newBufferWithLength:expert_slots * kExpertBytes
                                                 options:MTLResourceStorageModeShared];
            if (expert_pool[L] && state_set) {
                [state_set addAllocation:expert_pool[L]];
                [state_set commit];
                [state_set requestResidency];
            }
        }
        return expert_pool[L];
    }

    void release_expert_pool() {
        if (expert_pool.empty()) return;
        if (state_set) {
            for (id<MTLBuffer> b : expert_pool) {
                if (b) [state_set removeAllocation:b];
            }
            [state_set commit];
        }
        expert_pool.clear();
        expert_cache.reset(kLayers, expert_slots);
    }

    void unwire() {
        drain_async();
        stop_bg_wire();
        if (core_set) {
            [core_set endResidency];
            [core_set removeAllAllocations];
            [core_set commit];
        }
        if (residency_held) {
            [weight_set endResidency];
            [state_set endResidency];
        }
        ensure_weight_set_complete();
        release_expert_pool();
        residency_held = false;
    }

    void clear_residency_sets() {
        unwire();
        for (id<MTLResidencySet> set : {weight_set, state_set, core_set}) {
            [set removeAllAllocations];
            [set commit];
        }
        weight_set = nil;
        state_set = nil;
        core_set = nil;
    }

    std::atomic<uint64_t> stat_ane_calls{0};
    std::atomic<uint64_t> stat_ane_faults{0};
    std::atomic<uint64_t> stat_prefill_tokens{0};
    std::atomic<uint64_t> stat_decode_tokens{0};
    std::atomic<uint64_t> stat_dflash_drafts{0};
    std::atomic<uint64_t> stat_dflash_accepted{0};

    id<MTLBuffer> alloc_shared(uint64_t bytes, uint64_t &counter, std::string &err, const char *label) {
        if (bytes == 0) bytes = 64;
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) {
            err = std::string("Metal OOM allocating ") + label + " (" + std::to_string(bytes) + " bytes)";
            return nil;
        }
        std::memset([b contents], 0, static_cast<size_t>(bytes));
        counter += bytes;
        return b;
    }

    id<MTLBuffer> alloc_private(uint64_t bytes, uint64_t &counter, std::string &err, const char *label) {
        if (bytes == 0) bytes = 64;
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!b) {
            err = std::string("Metal OOM allocating ") + label + " (" + std::to_string(bytes) + " bytes)";
            return nil;
        }
        counter += bytes;
        return b;
    }

    bool load_pso(const char *fn_name, id<MTLComputePipelineState> __strong &out_pso, std::string &err) {
        NSString *ns = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [library newFunctionWithName:ns];
        if (!fn) {
            err = std::string("Missing Metal kernel function in metallib: ") + fn_name;
            return false;
        }
        NSError *nserr = nil;
        out_pso = [device newComputePipelineStateWithFunction:fn error:&nserr];
        if (!out_pso) {
            err = std::string("Failed to create pipeline for ") + fn_name + ": " +
                  (nserr ? [[nserr localizedDescription] UTF8String] : "unknown");
            return false;
        }
        return true;
    }

    bool load_all_pipelines(std::string &err) {
        #define LOAD_K(field, name) if (!load_pso(name, pso.field, err)) return false;
        #define LOAD_K4(arr, prefix)             if (!load_pso(prefix "_m1", pso.arr[0], err)) return false;             if (!load_pso(prefix "_m2", pso.arr[1], err)) return false;             if (!load_pso(prefix "_m4", pso.arr[2], err)) return false;             if (!load_pso(prefix "_m8", pso.arr[3], err)) return false;

        #define LOAD_K_ROWS(pair, op)                                                                            \
            LOAD_K(pair.dot[0], "rows_dot_" op "_r1") LOAD_K(pair.dot[1], "rows_dot_" op "_r2")                  \
            LOAD_K(pair.tile[0], "rows_tile_" op "_t1") LOAD_K(pair.tile[1], "rows_tile_" op "_t2")              \
            LOAD_K(pair.tile[2], "rows_tile_" op "_t4")
        LOAD_K_ROWS(rows_linear_q5_soa32, "linear_q5_soa32");
        LOAD_K_ROWS(rows_linear_q8_0, "linear_q8_0");
        LOAD_K_ROWS(rows_linear_f16, "linear_f16");
        LOAD_K_ROWS(rows_linear_f32, "linear_f32");
        LOAD_K_ROWS(rows_hc_down_q8_0, "hc_down_q8_0");
        LOAD_K_ROWS(rows_hc_up_mix_q6_soa32, "hc_up_mix_q6_soa32");
        LOAD_K_ROWS(rows_hc_up_mix_q8_0, "hc_up_mix_q8_0");
        LOAD_K_ROWS(rows_shared_gate_up, "shared_gate_up");
        LOAD_K_ROWS(rows_shared_down_add, "shared_down_add");
        LOAD_K(rows_expert_gate_up, "rows_expert_gate_up");
        LOAD_K(rows_expert_down_q4_soa32, "rows_expert_down_q4_soa32");
        LOAD_K(rows_expert_down_iq4_soa32, "rows_expert_down_iq4_soa32");
        LOAD_K(rows_single_gate_up, "rows_single_gate_up");
        LOAD_K(rows_single_down_q4_soa32, "rows_single_down_q4_soa32");
        LOAD_K(rows_single_down_iq4_soa32, "rows_single_down_iq4_soa32");
        LOAD_K(rows_head_q6_soa32, "rows_head_q6_soa32");
        LOAD_K(rows_head_q8_0, "rows_head_q8_0");
        LOAD_K(rows_prompt_linear_q5_soa32, "rows_prompt_linear_q5_soa32");
        LOAD_K(rows_prompt_linear_q8_0, "rows_prompt_linear_q8_0");
        LOAD_K(rows_prompt_hc_down_q8_0, "rows_prompt_hc_down_q8_0");
        LOAD_K(rows_prompt_hc_up_mix_q6_soa32, "rows_prompt_hc_up_mix_q6_soa32");
        LOAD_K(rows_prompt_hc_up_mix_q8_0, "rows_prompt_hc_up_mix_q8_0");
        LOAD_K(rows_prompt_shared_gate_up, "rows_prompt_shared_gate_up");
        LOAD_K(rows_prompt_shared_down_add, "rows_prompt_shared_down_add");
        LOAD_K(rows_prompt_expert_gate_up, "rows_prompt_expert_gate_up");
        LOAD_K(rows_prompt_expert_down_q4_soa32, "rows_prompt_expert_down_q4_soa32");
        LOAD_K(rows_prompt_expert_down_iq4_soa32, "rows_prompt_expert_down_iq4_soa32");

        LOAD_K4(matvec_q8_0,        "matvec_q8_0");
        LOAD_K4(matvec_q8_0_splitk, "matvec_q8_0_splitk");
        LOAD_K4(matvec_q4_k,        "matvec_q4_k");
        LOAD_K4(matvec_q5_k,        "matvec_q5_k");
        LOAD_K4(matvec_q6_k,        "matvec_q6_k");
        LOAD_K4(matvec_iq4_xs,      "matvec_iq4_xs");
        LOAD_K4(matvec_bf16,        "matvec_bf16");
        LOAD_K4(matvec_f16,         "matvec_f16");
        LOAD_K4(matvec_f16_splitk,  "matvec_f16_splitk");
        LOAD_K4(matvec_f32,         "matvec_f32");
        LOAD_K4(matvec_f32_splitk,  "matvec_f32_splitk");
        LOAD_K4(matvec_q5_soa32,    "matvec_q5_soa32");

        LOAD_K(matvec_q8_0_hc_down_silu[0], "matvec_q8_0_hc_down_silu_m1");
        LOAD_K(matvec_q8_0_hc_down_silu[1], "matvec_q8_0_hc_down_silu_m2");
        LOAD_K(matvec_q8_0_4row_sh_m4, "matvec_q8_0_4row_sh_m4");
        LOAD_K(matvec_q8_0_4row_sh_m8, "matvec_q8_0_4row_sh_m8");
        LOAD_K(gemm_q8_0, "gemm_q8_0_tiled");
        LOAD_K(gemm_q8_0_64x64, "gemm_q8_0_64x64");
        LOAD_K(gemm_q8_0_128x64, "gemm_q8_0_128x64");
        LOAD_K(gemm_q8_0_small_n, "gemm_q8_0_small_n");
        LOAD_K(gemm_q8_0_m8_mma, "gemm_q8_0_m8_mma");
        LOAD_K(gemm_q8_0_m8_mma_bn16, "gemm_q8_0_m8_mma_bn16");
        LOAD_K(gemm_q8_0_m8_mma_splitk_bn16, "gemm_q8_0_m8_mma_splitk_bn16");
        LOAD_K(gemm_q8_0_m8_mma_splitk_bn32, "gemm_q8_0_m8_mma_splitk_bn32");
        LOAD_K(gemm_splitk_reduce, "gemm_splitk_reduce");
        LOAD_K(hc_down_splitk_reduce_silu, "hc_down_splitk_reduce_silu");
        LOAD_K(gemm_q5_soa32_m8_mma, "gemm_q5_soa32_m8_mma");
        LOAD_K(gemm_q5_soa32_64x64, "gemm_q5_soa32_64x64");
        LOAD_K(gemm_q5_soa32_tiled, "gemm_q5_soa32_tiled");
        LOAD_K4(matvec_wht_q5_soa32, "matvec_wht_q5_soa32");
        LOAD_K(gemm_wht_q5_soa32_m8_mma, "gemm_wht_q5_soa32_m8_mma");
        LOAD_K(gemm_wht_q5_soa32_64x64, "gemm_wht_q5_soa32_64x64");
        LOAD_K(gemm_wht_q5_soa32_tiled, "gemm_wht_q5_soa32_tiled");
        LOAD_K(gemm_q8_0_64x64_128t, "gemm_q8_0_64x64_128t");
        LOAD_K(gemm_q8_0_32x64_hc_down_silu, "gemm_q8_0_32x64_hc_down_silu");
        LOAD_K(gemm_q8_0_m8_mma_hc_down_silu, "gemm_q8_0_m8_mma_hc_down_silu");
        LOAD_K(gemm_q4_k, "gemm_q4_k_tiled");
        LOAD_K(gemm_q5_k, "gemm_q5_k_tiled");
        LOAD_K(gemm_q6_k, "gemm_q6_k_tiled");
        LOAD_K(gemm_iq4_xs, "gemm_iq4_xs_tiled");
        LOAD_K(gemm_bf16, "gemm_bf16_tiled");
        LOAD_K(gemm_f16_tiled, "gemm_f16_tiled");
        LOAD_K(gemm_f16_small_n, "gemm_f16_small_n");
        LOAD_K(gemm_f32, "gemm_f32_tiled");

        LOAD_K(embed_q5_k_hc_init, "embed_q5_k_hc_init");
        LOAD_K(embed_q5_k_f32, "embed_q5_k_f32");
        LOAD_K(embed_q8_0_hc_init, "embed_q8_0_hc_init");
        LOAD_K(embed_q8_0_f32, "embed_q8_0_f32");
        LOAD_K4(lm_head_q6_k, "lm_head_q6_k");
        LOAD_K4(lm_head_q8_0, "lm_head_q8_0");
        LOAD_K(lm_head_q8_0_mma_m8, "lm_head_q8_0_mma_m8");
        LOAD_K4(lm_head_q6_soa32, "lm_head_q6_soa32");
        LOAD_K(lm_head_q6_soa32_mma_m8, "lm_head_q6_soa32_mma_m8");
        LOAD_K(lm_head_argmax_finalize, "lm_head_argmax_finalize");
        LOAD_K(logits_topk_blocks, "logits_topk_blocks");
        LOAD_K(logits_topk64, "logits_topk64");
        LOAD_K(lm_head_cs_prep, "lm_head_cs_prep");
        LOAD_K(lm_head_cs_wht2_screen_m1, "lm_head_cs_wht2_screen_m1");
        LOAD_K(lm_head_cs_wht2_screen_m2, "lm_head_cs_wht2_screen_m2");
        LOAD_K(lm_head_cs_wht2_screen_mma_m8, "lm_head_cs_wht2_screen_mma_m8");
        LOAD_K(lm_head_cs_seed_verify_q8_0, "lm_head_cs_seed_verify_q8_0");
        LOAD_K(lm_head_cs_seed_verify_q6_soa32, "lm_head_cs_seed_verify_q6_soa32");
        LOAD_K(lm_head_cs_scan_ub, "lm_head_cs_scan_ub");
        LOAD_K(lm_head_cs_verify_survivors_q8_0, "lm_head_cs_verify_survivors_q8_0");
        LOAD_K(lm_head_cs_verify_survivors_q6_soa32, "lm_head_cs_verify_survivors_q6_soa32");

        LOAD_K(hc_init, "hc_init");
        LOAD_K(hc_combine_norm_inject, "hc_combine_norm_inject");
        LOAD_K(hc_combine_norm_streams, "hc_combine_norm_streams");
        LOAD_K(hc_low_silu, "hc_low_silu");
        LOAD_K(hc_low_silu_inject, "hc_low_silu_inject");
        LOAD_K(hc_mix, "hc_mix");
        LOAD_K4(hc_up_mix_q6_k, "hc_up_mix_q6_k");
        LOAD_K4(hc_up_mix_q8_0, "hc_up_mix_q8_0");
        LOAD_K(hc_up_mix_q8_0_mma, "hc_up_mix_q8_0_mma");
        LOAD_K(hc_up_mix_q8_0_prefill, "hc_up_mix_q8_0_prefill");
        LOAD_K(hc_up_mix_q8_0_prefill_64x64, "hc_up_mix_q8_0_prefill_64x64");
        LOAD_K4(hc_up_mix_q6_soa32, "hc_up_mix_q6_soa32");
        LOAD_K(hc_up_mix_q6_soa32_mma, "hc_up_mix_q6_soa32_mma");
        LOAD_K(hc_up_mix_q6_soa32_prefill, "hc_up_mix_q6_soa32_prefill");
        LOAD_K(hc_combine, "hc_combine");
        LOAD_K(hc_stream_mean, "hc_stream_mean");
        LOAD_K(hc_copy_tap, "hc_copy_tap");
        LOAD_K(ple_fp16_to_f32, "ple_fp16_to_f32");
        LOAD_K(ple_raw_to_f32, "ple_raw_to_f32");
        LOAD_K(ple_gate, "ple_gate");
        LOAD_K(ple_dilated_conv1d, "ple_dilated_conv1d");
        LOAD_K(ple_commit_history, "ple_commit_history");
        LOAD_K(transpose_row_to_ane_fp16, "transpose_row_to_ane_fp16");
        LOAD_K(transpose_ane_fp16_to_row, "transpose_ane_fp16_to_row");

        LOAD_K(gdn_conv_silu, "gdn_conv_silu");
        LOAD_K(gdn_recurrence_gate, "gdn_recurrence_gate");
        LOAD_K(gdn_commit_conv_spec, "gdn_commit_conv_spec");
        LOAD_K(gdn_commit_ssm_spec, "gdn_commit_ssm_spec");
        LOAD_K(gdn_scan_blocks, "gdn_scan_blocks");
        LOAD_K(gdn_commit_scan_blocks, "gdn_commit_scan_blocks");
        LOAD_K(gdn_prefill_prep, "gdn_prefill_prep");
        LOAD_K(gdn_prefill_recurrence, "gdn_prefill_recurrence");
        LOAD_K(gdn_prefill_post_gate, "gdn_prefill_post_gate");

        LOAD_K(qsa_qkv_rope_nvfp4_store, "qsa_qkv_rope_nvfp4_store");
        LOAD_K(qsa_indexer_pool_blocks, "qsa_indexer_pool_blocks");
        LOAD_K(qsa_indexer_select_top512, "qsa_indexer_select_top512");
        LOAD_K(qsa_indexer_score_split, "qsa_indexer_score_split");
        LOAD_K(qsa_indexer_topk_from_scores, "qsa_indexer_topk_from_scores");
        LOAD_K(qsa_paged_flash_attention, "qsa_paged_flash_attention");
        LOAD_K(qsa_prefill_flash_attention_gqa8, "qsa_prefill_flash_attention_gqa8");
        LOAD_K(qsa_decode_flash_attention_gqa8_split, "qsa_decode_flash_attention_gqa8_split");
        LOAD_K(qsa_decode_split_reduce, "qsa_decode_split_reduce");
        LOAD_K(qsa_attention_tiles, "qsa_attention_tiles");

        LOAD_K(moe_topk8_and_shexp_gate, "moe_topk8_and_shexp_gate");
        LOAD_K(moe_decode_gate_up_swiglu_iq4xs, "moe_decode_gate_up_swiglu_iq4xs");
        LOAD_K(moe_decode_down_weighted_q4k, "moe_decode_down_weighted_q4k");
        LOAD_K(moe_prefill_bucket_sort, "moe_prefill_bucket_sort");
        LOAD_K(moe_batch_bucket_gate_up_iq4xs, "moe_batch_bucket_gate_up_iq4xs");
        LOAD_K(moe_batch_bucket_down_q4k, "moe_batch_bucket_down_q4k");
        LOAD_K(moe_prefill_mma_gate_up_iq4xs, "moe_prefill_mma_gate_up_iq4xs");
        LOAD_K(moe_prefill_mma_down_q4k, "moe_prefill_mma_down_q4k");
        LOAD_K(moe_decode_gate_up_swiglu_iq4_soa32, "moe_decode_gate_up_swiglu_iq4_soa32");
        LOAD_K(moe_decode_down_weighted_q4_soa32, "moe_decode_down_weighted_q4_soa32");
        LOAD_K(moe_decode_down_weighted_iq4_soa32, "moe_decode_down_weighted_iq4_soa32");
        LOAD_K(moe_bucket_sort_compact, "moe_bucket_sort_compact");
        LOAD_K(moe_bucket_sort_tiles, "moe_bucket_sort_tiles");
        LOAD_K(moe_batch_gate_up_iq4_soa32, "moe_batch_gate_up_iq4_soa32");
        LOAD_K(moe_batch_down_q4_soa32, "moe_batch_down_q4_soa32");
        LOAD_K(moe_batch_down_iq4_soa32, "moe_batch_down_iq4_soa32");
        LOAD_K(moe_prefill_gate_up_iq4_soa32, "moe_prefill_gate_up_iq4_soa32");
        LOAD_K(moe_prefill_down_q4_soa32, "moe_prefill_down_q4_soa32");
        LOAD_K(moe_prefill_down_iq4_soa32, "moe_prefill_down_iq4_soa32");
        LOAD_K(moe_prefill_reduce_routes, "moe_prefill_reduce_routes");
        LOAD_K4(moe_shared_gate_up_q8_0, "moe_shared_gate_up_q8_0");
        LOAD_K4(moe_shared_down_add_q8_0, "moe_shared_down_add_q8_0");
        LOAD_K(moe_shared_gate_up_q8_0_mma_splitk, "moe_shared_gate_up_q8_0_mma_splitk");
        LOAD_K(moe_shared_swiglu_reduce, "moe_shared_swiglu_reduce");
        LOAD_K(moe_shared_down_add_q8_0_mma_m8, "moe_shared_down_add_q8_0_mma_m8");
        LOAD_K(moe_shared_gate_up_q8_0_prefill, "moe_shared_gate_up_q8_0_prefill");
        LOAD_K(moe_shared_down_add_q8_0_prefill, "moe_shared_down_add_q8_0_prefill");
        LOAD_K(moe_shared_scale_add, "moe_shared_scale_add");

        LOAD_K(dflash_rmsnorm, "dflash_rmsnorm");
        LOAD_K(dflash_conv_stage, "dflash_conv_stage");
        LOAD_K(dflash_context_kv_store, "dflash_context_kv_store");
        LOAD_K(dflash_context_kv_store_lanes, "dflash_context_kv_store_lanes");
        LOAD_K(dflash_qkv_prepare, "dflash_qkv_prepare");
        LOAD_K(draft_attention_split, "draft_attention_split");
        LOAD_K(draft_attention_reduce, "draft_attention_reduce");
        LOAD_K(dflash_gate_up_swiglu_q8_0_m8, "dflash_gate_up_swiglu_q8_0_m8");
        LOAD_K(dflash_swiglu, "dflash_swiglu");
        #undef LOAD_K4
        #undef LOAD_K
        return true;
    }

    bool resolve_tensor_views(std::string &err) {
        auto req_tv = [&](const std::string &name, const TensorView *&dst) -> bool {
            dst = store.find(name);
            if (!dst) {
                err = "Missing required GGUF tensor: " + name;
                return false;
            }
            return true;
        };

        if (!req_tv("token_embd.weight", tv_token_embd)) return false;
        if (!req_tv("output_hc_norm.weight", tv_output_hc_norm)) return false;
        if (!req_tv("output_hc_down.weight", tv_output_hc_down)) return false;
        if (!req_tv("output_hc_up.weight", tv_output_hc_up)) return false;
        if (!req_tv("output.weight", tv_output_weight)) return false;
        tv_output_cs2 = store.find("output.weight.cs2");

        // For tests: a file with only the first layers of the model serves all 40, each group of them over and over.
        uint32_t file_layers = 40u;
        if (std::getenv("Q4_REPEAT_LAYERS") != nullptr && store.dims().num_layers < 40u) {
            file_layers = store.dims().num_layers;
            if (file_layers == 0u || file_layers % 4u != 0u) {
                err = "Q4_REPEAT_LAYERS needs a multiple of 4 layers, not " + std::to_string(file_layers);
                return false;
            }
        }
        uint32_t gdn_i = 0, qsa_i = 0;
        for (uint32_t L = 0; L < 40; ++L) {
            LayerViews &lv = layers[L];
            lv = LayerViews{};
            std::string p = "blk." + std::to_string(L % file_layers) + ".";
            lv.is_qsa = ((L % 4u) == 3u);

            if (!req_tv(p + "hc_attn_norm.weight", lv.hc_attn_norm)) return false;
            if (!req_tv(p + "hc_attn_down_inject.weight", lv.hc_attn_down_inject)) return false;
            if (!req_tv(p + "hc_attn_up.weight", lv.hc_attn_up)) return false;
            if (!req_tv(p + "hc_ffn_norm.weight", lv.hc_ffn_norm)) return false;
            if (!req_tv(p + "hc_ffn_down_inject.weight", lv.hc_ffn_down_inject)) return false;
            if (!req_tv(p + "hc_ffn_up.weight", lv.hc_ffn_up)) return false;

            if (lv.is_qsa) {
                lv.qsa_idx = qsa_i++;
                if (!req_tv(p + "attn_q.weight", lv.attn_q)) return false;
                if (!req_tv(p + "attn_k.weight", lv.attn_k)) return false;
                if (!req_tv(p + "attn_v.weight", lv.attn_v)) return false;
                if (!req_tv(p + "attn_q_norm.weight", lv.attn_q_norm)) return false;
                if (!req_tv(p + "attn_k_norm.weight", lv.attn_k_norm)) return false;
                if (!req_tv(p + "attn_output.weight", lv.attn_output)) return false;
                if (!req_tv(p + "indexer.q_proj.weight", lv.idx_q_proj)) return false;
                if (!req_tv(p + "indexer.k_proj.weight", lv.idx_k_proj)) return false;
                if (!req_tv(p + "indexer.q_norm.weight", lv.idx_q_norm)) return false;
                if (!req_tv(p + "indexer.k_norm.weight", lv.idx_k_norm)) return false;
            } else {
                lv.gdn_idx = gdn_i++;
                if (!req_tv(p + "attn_qkv_gate.weight", lv.attn_qkv_gate)) return false;
                if (!req_tv(p + "ssm_beta_alpha.weight", lv.ssm_beta_alpha)) return false;
                if (!req_tv(p + "ssm_conv1d.weight", lv.ssm_conv1d)) return false;
                if (!req_tv(p + "ssm_a", lv.ssm_a)) return false;
                if (!req_tv(p + "ssm_dt.bias", lv.ssm_dt_bias)) return false;
                if (!req_tv(p + "ssm_norm.weight", lv.ssm_norm)) return false;
                if (!req_tv(p + "ssm_out.weight", lv.ssm_out)) return false;
            }

            if (!req_tv(p + "ffn_gate_inp.weight", lv.ffn_gate_inp)) return false;
            if (!req_tv(p + "ffn_gate_exps.weight", lv.ffn_gate_exps)) return false;
            if (!req_tv(p + "ffn_up_exps.weight", lv.ffn_up_exps)) return false;
            if (!req_tv(p + "ffn_down_exps.weight", lv.ffn_down_exps)) return false;
            if (!req_tv(p + "ffn_gate_inp_shexp.weight", lv.ffn_gate_inp_shexp)) return false;
            if (!req_tv(p + "ffn_gate_shexp.weight", lv.ffn_gate_shexp)) return false;
            if (!req_tv(p + "ffn_up_shexp.weight", lv.ffn_up_shexp)) return false;
            if (!req_tv(p + "ffn_down_shexp.weight", lv.ffn_down_shexp)) return false;

            if (L == store.dims().ple.layer) {
                lv.has_ple = true;
                if (!req_tv(p + "ple_key.weight", lv.ple_key)) return false;
                if (!req_tv(p + "ple_value.weight", lv.ple_value)) return false;
                if (!req_tv(p + "ple_norm_key.weight", lv.ple_norm_key)) return false;
                if (!req_tv(p + "ple_norm_query.weight", lv.ple_norm_query)) return false;
                if (!req_tv(p + "ple_norm_conv.weight", lv.ple_norm_conv)) return false;
                if (!req_tv(p + "ple_conv1d.weight", lv.ple_conv1d)) return false;
            }
        }

        dflash_ready = false;
        if (store.dflash_cfg().loaded && store.dflash_buffer() != nullptr) {
            auto req_df = [&](const std::string &name, const DFlashTensorView *&dst) -> bool {
                dst = store.find_dflash(name);
                return dst != nullptr;
            };
            bool ok = req_df("fc.weight", df_fc) &&
                      req_df("hidden_norm.weight", df_hidden_norm) &&
                      req_df("norm.weight", df_final_norm) &&
                      req_df("candidate_selector.hidden_projection.weight", df_select_hidden) &&
                      req_df("candidate_selector.predecessor_codebook", df_select_prev) &&
                      req_df("candidate_selector.successor_codebook", df_select_next);
            for (uint32_t l = 0; ok && l < Q4_DFLASH_LAYERS; ++l) {
                std::string p = "layers." + std::to_string(l) + ".";
                DFlashLayerViews &dl = df_layers[l];
                ok = ok && req_df(p + "input_layernorm.weight", dl.input_ln);
                ok = ok && req_df(p + "post_attention_layernorm.weight", dl.post_attn_ln);
                ok = ok && req_df(p + "attention_conv.base_kernel", dl.attn_conv_base);
                ok = ok && req_df(p + "attention_conv.kernel_projection.weight", dl.attn_conv_proj);
                ok = ok && req_df(p + "mlp_conv.base_kernel", dl.mlp_conv_base);
                ok = ok && req_df(p + "mlp_conv.kernel_projection.weight", dl.mlp_conv_proj);
                ok = ok && req_df(p + "self_attn.q_proj.weight", dl.q_proj);
                ok = ok && req_df(p + "self_attn.k_proj.weight", dl.k_proj);
                ok = ok && req_df(p + "self_attn.v_proj.weight", dl.v_proj);
                ok = ok && req_df(p + "self_attn.o_proj.weight", dl.o_proj);
                ok = ok && req_df(p + "self_attn.q_norm.weight", dl.q_norm);
                ok = ok && req_df(p + "self_attn.k_norm.weight", dl.k_norm);
                ok = ok && req_df(p + "mlp.gate_proj.weight", dl.gate_proj);
                ok = ok && req_df(p + "mlp.up_proj.weight", dl.up_proj);
                ok = ok && req_df(p + "mlp.down_proj.weight", dl.down_proj);
            }
            dflash_ready = ok;
        }
        return true;
    }

    inline id<MTLBuffer> tv_buf(const TensorView *tv) const {
        return (__bridge id<MTLBuffer>)store.metal_buffer(tv->buffer_idx);
    }

    inline id<MTLBuffer> df_buf() const {
        return (__bridge id<MTLBuffer>)store.dflash_buffer();
    }

    void encode_embed_hc_init(id<MTLComputeCommandEncoder> enc, uint32_t M,
                              id<MTLBuffer> custom_embd = nil, uint64_t custom_off = 0) {
        uint32_t hidden = Q4_HIDDEN;
        id<MTLComputePipelineState> st = (tv_token_embd->type == GgmlType::Q8_0)
            ? pso.embed_q8_0_hc_init : pso.embed_q5_k_hc_init;
        [enc setComputePipelineState:st];
        [enc setBuffer:(custom_embd ? custom_embd : tv_buf(tv_token_embd))
                offset:(custom_embd ? custom_off : tv_token_embd->metal_offset) atIndex:0];
        [enc setBuffer:buf_token_ids offset:0 atIndex:1];
        [enc setBuffer:buf_streams offset:0 atIndex:2];
        [enc setBytes:&M length:sizeof(M) atIndex:3];
        [enc setBytes:&hidden length:sizeof(hidden) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, Q4_HIDDEN / 256u, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_embed_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> dst_buf, uint32_t M,
                          id<MTLBuffer> custom_embd = nil, uint64_t custom_off = 0) {
        uint32_t hidden = Q4_HIDDEN;
        id<MTLComputePipelineState> st = (tv_token_embd->type == GgmlType::Q8_0)
            ? pso.embed_q8_0_f32 : pso.embed_q5_k_f32;
        [enc setComputePipelineState:st];
        [enc setBuffer:(custom_embd ? custom_embd : tv_buf(tv_token_embd))
                offset:(custom_embd ? custom_off : tv_token_embd->metal_offset) atIndex:0];
        [enc setBuffer:buf_token_ids offset:0 atIndex:1];
        [enc setBuffer:dst_buf offset:0 atIndex:2];
        [enc setBytes:&M length:sizeof(M) atIndex:3];
        [enc setBytes:&hidden length:sizeof(hidden) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, Q4_HIDDEN / 256u, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Parts of a step that take the kernels of qwen4_rows.metal. Q4_ROWS=<sum of these> leaves the others on the older ones.
    enum RowsStage : uint32_t {
        kRowsLinear = 1u,   // projections to more than 512 outputs
        kRowsSmall = 2u,    // the others
        kRowsHc = 4u,
        kRowsShared = 8u,
        kRowsExperts = 16u,
        kRowsHead = 32u,
        kRowsSerial = 64u,  // steps of one row too: 6% slower than without on an M1 Max, so off
        kRowsPrompt = 128u, // more than kRowsLast rows
        kRowsScan = 256u,   // the GDN scan in blocks of 8 tokens, for steps of 3 rows a lane and more and for prompts
        kRowsAttention = 512u, // qsa_attention_tiles, and more parts of the history at once
    };
    uint32_t rows_stages = std::getenv("Q4_ROWS") ? uint32_t(std::strtoul(std::getenv("Q4_ROWS"), nullptr, 0)) : ~uint32_t(kRowsSerial);
    bool use_rows(uint32_t stage, uint32_t M) const {
        if ((rows_stages & stage) == 0u) return false;
        return M == 1u ? (rows_stages & kRowsSerial) != 0u : (M <= kRowsLast || (rows_stages & kRowsPrompt) != 0u);
    }
    static id<MTLComputePipelineState> rows_pso(const Pipelines::RowsPair &pair, uint32_t M) {
        return M <= kRowsDotLast ? pair.dot[M - 1u] : pair.tile[rows_tile_idx(M)];
    }

    // Most simdgroups of a projection on the matrix tile. An M1 Max has about 16 of them on each of its 24 cores at once.
    static constexpr uint32_t kRowsSimdgroups = 1536u;

    bool encode_rows_prompt_linear(id<MTLComputeCommandEncoder> enc, const TensorView *w, id<MTLBuffer> x_buf, uint64_t x_off,
                                   id<MTLBuffer> y_buf, uint64_t y_off, const Q4MatmulParams &p, id<MTLBuffer> weights_buf) {
        id<MTLComputePipelineState> st = nil;
        if (w->type == GgmlType::Q5_SOA32) st = pso.rows_prompt_linear_q5_soa32;
        if (w->type == GgmlType::Q8_0) st = weights_buf ? pso.rows_prompt_hc_down_q8_0 : pso.rows_prompt_linear_q8_0;
        if (!st) return false;
        id<MTLBuffer> wbuf = tv_buf(w);
        [enc setComputePipelineState:st];
        [enc setBuffer:wbuf offset:w->metal_offset atIndex:0];
        [enc setBuffer:wbuf offset:(w->type == GgmlType::Q5_SOA32 ? w->scale_offset : w->metal_offset) atIndex:1];
        [enc setBuffer:wbuf offset:w->metal_offset atIndex:2];
        [enc setBuffer:x_buf offset:x_off atIndex:3];
        [enc setBuffer:y_buf offset:y_off atIndex:4];
        [enc setBuffer:(weights_buf ? weights_buf : y_buf) offset:(weights_buf ? 0u : y_off) atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_ceil(p.N, 64u), div_ceil(p.M, 32u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    // Y = X W' for a step's rows; false where there is no kernel for the weights. With weights_buf: a hyper-connection's
    // low-rank half and stream weights.
    bool encode_rows_linear(id<MTLComputeCommandEncoder> enc, const TensorView *w, id<MTLBuffer> x_buf, uint64_t x_off,
                            id<MTLBuffer> y_buf, uint64_t y_off, const Q4MatmulParams &p, id<MTLBuffer> weights_buf = nil) {
        if (p.K % 512u != 0u || p.K > 8192u || p.in_stride % 4u != 0u || p.in_offset % 4u != 0u || p.add_to_out != 0u) return false;
        const Pipelines::RowsPair *pair = nullptr;
        switch (w->type) {
            case GgmlType::Q5_SOA32: pair = weights_buf ? nullptr : &pso.rows_linear_q5_soa32; break;
            case GgmlType::Q8_0:     pair = weights_buf ? &pso.rows_hc_down_q8_0 : &pso.rows_linear_q8_0; break;
            case GgmlType::F16:      pair = weights_buf ? nullptr : &pso.rows_linear_f16; break;
            case GgmlType::F32:      pair = weights_buf ? nullptr : &pso.rows_linear_f32; break;
            default: break;
        }
        if (!pair) return false;
        if (p.M > kRowsLast) return encode_rows_prompt_linear(enc, w, x_buf, x_off, y_buf, y_off, p, weights_buf);
        id<MTLComputePipelineState> st = rows_pso(*pair, p.M);
        uint32_t last = 0u, sgs = 0u, groups = 0u, shared = 0u;
        if (p.M <= kRowsDotLast) {
            // last: weight rows of a threadgroup, whose simdgroups have 1024 or 512 inputs each.
            sgs = p.M == 1u ? std::max(1u, p.K / 1024u) : p.K / 512u;
            if (p.M == 1u && p.K < 1024u) return false;
            last = weights_buf ? 4u : 8u;
            groups = div_ceil(p.N, last);
            shared = sgs * last * p.M * 4u;
        } else {
            const uint32_t rows = w->type == GgmlType::Q5_SOA32 && p.M <= 8u ? 16u : 8u;
            // last: simdgroups that share a tile's weight rows, each with a part of its inputs, so that a small grid
            // still fills the GPU.
            const uint32_t tiles = div_ceil(p.N, rows);
            last = 1u;
            while (last < 16u && tiles * last * 2u <= kRowsSimdgroups && p.K / (last * 2u) >= 128u) last *= 2u;
            sgs = std::max(last, 4u);
            groups = div_ceil(tiles * last, sgs);
            shared = sgs * (rows / 8u) * (1u << rows_tile_idx(p.M)) * 256u;
            if (shared > 32768u) return false;
        }
        id<MTLBuffer> wbuf = tv_buf(w);
        [enc setComputePipelineState:st];
        [enc setBuffer:wbuf offset:w->metal_offset atIndex:0];
        [enc setBuffer:wbuf offset:(w->type == GgmlType::Q5_SOA32 ? w->scale_offset : w->metal_offset) atIndex:1];
        [enc setBuffer:wbuf offset:w->metal_offset atIndex:2];
        [enc setBuffer:x_buf offset:x_off atIndex:3];
        [enc setBuffer:y_buf offset:y_off atIndex:4];
        [enc setBuffer:(weights_buf ? weights_buf : y_buf) offset:(weights_buf ? 0u : y_off) atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc setBytes:&last length:sizeof(last) atIndex:7];
        [enc setThreadgroupMemoryLength:((shared + 15u) & ~15u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32u * sgs, 1, 1)];
        return true;
    }

    // Dispatch linear projection Y = X @ W^T for any GGUF TensorView (auto-selects
    // register-shared batched matvec for M <= 9, or Apple7 simdgroup_float8x8 tiled GEMM for M > 9!)
    void encode_linear(id<MTLComputeCommandEncoder> enc, const TensorView *w,
                       id<MTLBuffer> x_buf, uint64_t x_off,
                       id<MTLBuffer> y_buf, uint64_t y_off,
                       uint32_t M, uint32_t N, uint32_t K,
                       uint32_t row_stride = 0, uint32_t col_offset = 0,
                       uint32_t in_stride = 0, uint32_t in_offset = 0,
                       uint32_t add_to_out = 0, uint64_t w_extra_off = 0) {
        Q4MatmulParams p{};
        p.M = M;
        p.N = N;
        p.K = K;
        p.row_stride = row_stride ? row_stride : N;
        p.col_offset = col_offset;
        p.in_stride = in_stride ? in_stride : K;
        p.in_offset = in_offset;
        p.add_to_out = add_to_out;

        if (w_extra_off == 0u && use_rows(N <= 512u ? kRowsSmall : kRowsLinear, M) &&
            encode_rows_linear(enc, w, x_buf, x_off, y_buf, y_off, p)) {
            return;
        }
        id<MTLBuffer> wbuf = tv_buf(w);
        if (w->type == GgmlType::Q5_SOA32) {
            // w_extra_off for Q5_SOA32 is interpreted as starting row index (0 or 8192 for ANE horizontal split)
            const uint64_t row_off = w_extra_off;
            const uint64_t sb_off  = row_off * (K / 32ULL);
            const uint64_t ql_off  = w->metal_offset + sb_off * 16ULL;
            const uint64_t mt_off  = w->scale_offset + sb_off * 8ULL;
            if (M <= 8u) {
                if (M >= 3u && N > 512u) {
                    [enc setComputePipelineState:pso.gemm_q5_soa32_m8_mma];
                    [enc setBuffer:wbuf offset:ql_off atIndex:0];
                    [enc setBuffer:wbuf offset:mt_off atIndex:1];
                    [enc setBuffer:x_buf offset:x_off atIndex:2];
                    [enc setBuffer:y_buf offset:y_off atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 32u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
                const uint32_t mb = m_bucket_idx(M);
                [enc setComputePipelineState:pso.matvec_q5_soa32[mb]];
                [enc setBuffer:wbuf offset:ql_off atIndex:0];
                [enc setBuffer:wbuf offset:mt_off atIndex:1];
                [enc setBuffer:x_buf offset:x_off atIndex:2];
                [enc setBuffer:y_buf offset:y_off atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                const uint32_t rows_per_tg = (mb == 0u && K == 2048u) ? 16u : 8u;
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, rows_per_tg), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (M >= 64u && N >= 2048u) {
                [enc setComputePipelineState:pso.gemm_q5_soa32_64x64];
                [enc setBuffer:wbuf offset:ql_off atIndex:0];
                [enc setBuffer:wbuf offset:mt_off atIndex:1];
                [enc setBuffer:x_buf offset:x_off atIndex:2];
                [enc setBuffer:y_buf offset:y_off atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 64u), div_ceil(M, 64u), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            [enc setComputePipelineState:pso.gemm_q5_soa32_tiled];
            [enc setBuffer:wbuf offset:ql_off atIndex:0];
            [enc setBuffer:wbuf offset:mt_off atIndex:1];
            [enc setBuffer:x_buf offset:x_off atIndex:2];
            [enc setBuffer:y_buf offset:y_off atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 64u), div_ceil(M, 32u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (w->type == GgmlType::WHT_Q5_SOA32) {
            const uint64_t row_off = w_extra_off;
            const uint64_t sb_off  = row_off * (K / 32ULL);
            const uint64_t ql_off  = w->metal_offset + sb_off * 16ULL;
            const uint64_t qh_off  = w->scale_offset + sb_off * 4ULL;
            const uint64_t sc_off  = w->aux_offset   + sb_off * 2ULL;
            if (M <= 8u) {
                if (M >= 3u && N > 512u) {
                    [enc setComputePipelineState:pso.gemm_wht_q5_soa32_m8_mma];
                    [enc setBuffer:wbuf offset:ql_off atIndex:0];
                    [enc setBuffer:wbuf offset:qh_off atIndex:1];
                    [enc setBuffer:wbuf offset:sc_off atIndex:2];
                    [enc setBuffer:x_buf offset:x_off atIndex:3];
                    [enc setBuffer:y_buf offset:y_off atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 32u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
                const uint32_t mb = m_bucket_idx(M);
                [enc setComputePipelineState:pso.matvec_wht_q5_soa32[mb]];
                [enc setBuffer:wbuf offset:ql_off atIndex:0];
                [enc setBuffer:wbuf offset:qh_off atIndex:1];
                [enc setBuffer:wbuf offset:sc_off atIndex:2];
                [enc setBuffer:x_buf offset:x_off atIndex:3];
                [enc setBuffer:y_buf offset:y_off atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                const uint32_t rows_per_tg = (mb == 0u && K <= 4096u) ? 16u : 8u;
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, rows_per_tg), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (M >= 64u && N >= 2048u) {
                [enc setComputePipelineState:pso.gemm_wht_q5_soa32_64x64];
                [enc setBuffer:wbuf offset:ql_off atIndex:0];
                [enc setBuffer:wbuf offset:qh_off atIndex:1];
                [enc setBuffer:wbuf offset:sc_off atIndex:2];
                [enc setBuffer:x_buf offset:x_off atIndex:3];
                [enc setBuffer:y_buf offset:y_off atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 64u), div_ceil(M, 64u), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            [enc setComputePipelineState:pso.gemm_wht_q5_soa32_tiled];
            [enc setBuffer:wbuf offset:ql_off atIndex:0];
            [enc setBuffer:wbuf offset:qh_off atIndex:1];
            [enc setBuffer:wbuf offset:sc_off atIndex:2];
            [enc setBuffer:x_buf offset:x_off atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 64u), div_ceil(M, 32u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        const uint64_t w_off = w->metal_offset + w_extra_off;
        if (M <= 8u) {
            const uint32_t mb = m_bucket_idx(M);
            if (w->type == GgmlType::Q8_0 && M >= 3u && N > 512u) {
                if (N <= 2048u && K >= 4096u && (K % 128u) == 0u && buf_splitk_part != nil) {
                    const uint32_t sk = 2u;
                    [enc setComputePipelineState:pso.gemm_q8_0_m8_mma_splitk_bn32];
                    [enc setBuffer:wbuf offset:w_off atIndex:0];
                    [enc setBuffer:x_buf offset:x_off atIndex:1];
                    [enc setBuffer:buf_splitk_part offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc setBytes:&sk length:sizeof(sk) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 32u), sk, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso.gemm_splitk_reduce];
                    [enc setBuffer:buf_splitk_part offset:0 atIndex:0];
                    [enc setBuffer:y_buf offset:y_off atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc setBytes:&sk length:sizeof(sk) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 256u), M, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    return;
                }
                [enc setComputePipelineState:pso.gemm_q8_0_m8_mma];
                [enc setBuffer:wbuf offset:w_off atIndex:0];
                [enc setBuffer:x_buf offset:x_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 32u), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (w->type == GgmlType::Q8_0 && M >= 3u && N >= 128u && N <= 512u && K >= 2048u && (K % 256u) == 0u && buf_splitk_part != nil) {
                const uint32_t sk = 4u;
                [enc setComputePipelineState:pso.gemm_q8_0_m8_mma_splitk_bn16];
                [enc setBuffer:wbuf offset:w_off atIndex:0];
                [enc setBuffer:x_buf offset:x_off atIndex:1];
                [enc setBuffer:buf_splitk_part offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc setBytes:&sk length:sizeof(sk) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 16u), sk, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso.gemm_splitk_reduce];
                [enc setBuffer:buf_splitk_part offset:0 atIndex:0];
                [enc setBuffer:y_buf offset:y_off atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc setBytes:&sk length:sizeof(sk) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 256u), M, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                return;
            }
            if (w->type == GgmlType::Q8_0 && N <= 512u && K >= 1024u) {
                [enc setComputePipelineState:pso.matvec_q8_0_splitk[mb]];
                [enc setBuffer:wbuf offset:w_off atIndex:0];
                [enc setBuffer:x_buf offset:x_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (w->type == GgmlType::F16 && N <= 512u && K >= 1024u) {
                [enc setComputePipelineState:pso.matvec_f16_splitk[mb]];
                [enc setBuffer:wbuf offset:w_off atIndex:0];
                [enc setBuffer:x_buf offset:x_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (w->type == GgmlType::F32 && N <= 512u && K >= 1024u) {
                [enc setComputePipelineState:pso.matvec_f32_splitk[mb]];
                [enc setBuffer:wbuf offset:w_off atIndex:0];
                [enc setBuffer:x_buf offset:x_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            id<MTLComputePipelineState> st = nil;
            switch (w->type) {
                case GgmlType::Q8_0:   st = pso.matvec_q8_0[mb]; break;
                case GgmlType::Q4_K:   st = pso.matvec_q4_k[mb]; break;
                case GgmlType::Q5_K:   st = pso.matvec_q5_k[mb]; break;
                case GgmlType::Q6_K:   st = pso.matvec_q6_k[mb]; break;
                case GgmlType::IQ4_XS: st = pso.matvec_iq4_xs[mb]; break;
                case GgmlType::BF16:   st = pso.matvec_bf16[mb]; break;
                case GgmlType::F16:    st = pso.matvec_f16[mb]; break;
                default:               st = pso.matvec_f32[mb]; break;
            }
            [enc setComputePipelineState:st];
            [enc setBuffer:wbuf offset:w_off atIndex:0];
            [enc setBuffer:x_buf offset:x_off atIndex:1];
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            const uint32_t tg_thr = (w->type == GgmlType::Q8_0 && mb == 3u) ? 128u : 64u;
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 4u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
        } else {
            if (w->type == GgmlType::F16 && N <= 512u && K >= 1024u) {
                [enc setComputePipelineState:pso.gemm_f16_small_n];
                [enc setBuffer:wbuf offset:w_off atIndex:0];
                [enc setBuffer:x_buf offset:x_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 32u), div_ceil(M, 16u), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (w->type == GgmlType::Q8_0 && N <= 512u && K >= 2048u && M < 256u) {
                [enc setComputePipelineState:pso.gemm_q8_0_small_n];
                [enc setBuffer:wbuf offset:w_off atIndex:0];
                [enc setBuffer:x_buf offset:x_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 32u), div_ceil(M, 16u), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (w->type == GgmlType::Q8_0 && M >= 96u && N >= 1024u) {
                [enc setComputePipelineState:pso.gemm_q8_0_64x64_128t];
                [enc setBuffer:wbuf offset:w_off atIndex:0];
                [enc setBuffer:x_buf offset:x_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(M, 64u), div_ceil(N, 64u), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (w->type == GgmlType::Q8_0 && M >= 64u && N >= 2048u) {
                [enc setComputePipelineState:pso.gemm_q8_0_64x64];
                [enc setBuffer:wbuf offset:w_off atIndex:0];
                [enc setBuffer:x_buf offset:x_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 64u), div_ceil(M, 64u), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            id<MTLComputePipelineState> st = nil;
            switch (w->type) {
                case GgmlType::Q8_0:   st = pso.gemm_q8_0; break;
                case GgmlType::Q4_K:   st = pso.gemm_q4_k; break;
                case GgmlType::Q5_K:   st = pso.gemm_q5_k; break;
                case GgmlType::Q6_K:   st = pso.gemm_q6_k; break;
                case GgmlType::IQ4_XS: st = pso.gemm_iq4_xs; break;
                case GgmlType::BF16:   st = pso.gemm_bf16; break;
                case GgmlType::F16:    st = pso.gemm_f16_tiled; break;
                default:               st = pso.gemm_f32; break;
            }
            [enc setComputePipelineState:st];
            [enc setBuffer:wbuf offset:w_off atIndex:0];
            [enc setBuffer:x_buf offset:x_off atIndex:1];
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(N, 64u), div_ceil(M, 32u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // Dispatch DFlash2 Q8_0 / F32 linear projection
    void encode_dflash_linear(id<MTLComputeCommandEncoder> enc, const DFlashTensorView *w,
                              id<MTLBuffer> x_buf, uint64_t x_off,
                              id<MTLBuffer> y_buf, uint64_t y_off, uint32_t M) {
        Q4MatmulParams p{};
        p.M = M;
        p.N = w->rows;
        p.K = w->cols;
        p.row_stride = w->rows;
        p.col_offset = 0;
        p.in_stride = w->cols;
        p.in_offset = 0;
        p.add_to_out = 0;

        id<MTLBuffer> wbuf = df_buf();
        if (M <= 8u) {
            const uint32_t mb = m_bucket_idx(M);
            if (w->is_q8 && p.N <= 512u && p.K >= 1024u) {
                [enc setComputePipelineState:pso.matvec_q8_0_splitk[mb]];
                [enc setBuffer:wbuf offset:w->metal_offset atIndex:0];
                [enc setBuffer:x_buf offset:x_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(p.N, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (w->is_q8 && M >= 3u && p.N > 512u) {
                [enc setComputePipelineState:pso.gemm_q8_0_m8_mma];
                [enc setBuffer:wbuf offset:w->metal_offset atIndex:0];
                [enc setBuffer:x_buf offset:x_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(p.N, 32u), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            [enc setComputePipelineState:(w->is_q8 ? pso.matvec_q8_0[mb] : pso.matvec_f32[mb])];
            [enc setBuffer:wbuf offset:w->metal_offset atIndex:0];
            [enc setBuffer:x_buf offset:x_off atIndex:1];
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            const uint32_t tg_thr = (w->is_q8 && mb == 3u) ? 128u : 64u;
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(p.N, 4u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
        } else {
            [enc setComputePipelineState:(w->is_q8 ? pso.gemm_q8_0 : pso.gemm_f32)];
            [enc setBuffer:wbuf offset:w->metal_offset atIndex:0];
            [enc setBuffer:x_buf offset:x_off atIndex:1];
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(p.N, 64u), div_ceil(M, 32u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // Encode HyperConnection mix (optional fused combine of previous branch -> norm + inject -> down -> silu -> up -> mix)
    void encode_hc_mix(id<MTLComputeCommandEncoder> enc,
                       const TensorView *tv_norm, const TensorView *tv_down_inj,
                       const TensorView *tv_up, uint32_t M, bool combines, bool inject,
                       id<MTLBuffer> dst_mixed) {
        Q4HcParams hp{};
        hp.M = M;
        hp.hidden = Q4_HIDDEN;
        hp.streams = Q4_HC_STREAMS;
        hp.rank = Q4_HC_RANK;
        hp.combines = combines ? 1u : 0u;
        hp.inject = inject ? 1u : 0u;
        hp.rms_eps = store.dims().rms_eps;

        const bool rows = use_rows(kRowsHc, M) && tv_down_inj->type == GgmlType::Q8_0 &&
                          (tv_up->type == GgmlType::Q6_SOA32 || tv_up->type == GgmlType::Q8_0);
        [enc setComputePipelineState:pso.hc_combine_norm_streams];
        [enc setBuffer:buf_streams offset:0 atIndex:0];
        [enc setBuffer:tv_buf(tv_norm) offset:tv_norm->metal_offset atIndex:1];
        [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
        [enc setBuffer:buf_hc_weights offset:0 atIndex:3];
        [enc setBuffer:buf_branch offset:0 atIndex:4];
        [enc setBytes:&hp length:sizeof(hp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_STREAMS, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Compute ALL 260 rows (256 low + 4 inject); for M<=2 Q8_0 fuse silu + inject weights directly!
        const uint32_t down_n = inject ? (Q4_HC_RANK + Q4_HC_STREAMS) : Q4_HC_RANK;
        if (rows) {
            Q4MatmulParams dp{};
            dp.M = M;
            dp.N = down_n;
            dp.K = Q4_STREAM_WIDTH;
            dp.row_stride = down_n;
            dp.in_stride = Q4_STREAM_WIDTH;
            if (encode_rows_linear(enc, tv_down_inj, buf_hc_norm, 0, buf_hc_low, 0, dp, buf_hc_weights)) {
                const bool q6 = tv_up->type == GgmlType::Q6_SOA32;
                id<MTLBuffer> ubuf = tv_buf(tv_up);
                const bool prompt = M > kRowsLast;
                [enc setComputePipelineState:(!prompt ? rows_pso(q6 ? pso.rows_hc_up_mix_q6_soa32 : pso.rows_hc_up_mix_q8_0, M)
                                              : q6    ? pso.rows_prompt_hc_up_mix_q6_soa32 : pso.rows_prompt_hc_up_mix_q8_0)];
                [enc setBuffer:ubuf offset:tv_up->metal_offset atIndex:0];
                [enc setBuffer:ubuf offset:(q6 ? tv_up->scale_offset : tv_up->metal_offset) atIndex:1];
                [enc setBuffer:ubuf offset:(q6 ? tv_up->aux_offset : tv_up->metal_offset) atIndex:2];
                [enc setBuffer:buf_hc_low offset:0 atIndex:3];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:4];
                [enc setBuffer:dst_mixed offset:0 atIndex:5];
                [enc setBytes:&hp length:sizeof(hp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / (M <= kRowsDotLast ? 16u : 32u), prompt ? div_ceil(M, 32u) : 1u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
        if (M <= 2u && tv_down_inj->type == GgmlType::Q8_0) {
            Q4MatmulParams dp{};
            dp.M = M;
            dp.N = down_n;
            dp.K = Q4_STREAM_WIDTH;
            dp.row_stride = down_n;
            dp.in_stride = Q4_STREAM_WIDTH;
            [enc setComputePipelineState:pso.matvec_q8_0_hc_down_silu[M - 1u]];
            [enc setBuffer:tv_buf(tv_down_inj) offset:tv_down_inj->metal_offset atIndex:0];
            [enc setBuffer:buf_hc_norm offset:0 atIndex:1];
            [enc setBuffer:buf_hc_low offset:0 atIndex:2];
            [enc setBuffer:buf_hc_weights offset:0 atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(down_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M >= 3u && M <= 8u && tv_down_inj->type == GgmlType::Q8_0) {
            Q4MatmulParams dp{};
            dp.M = M;
            dp.N = down_n;
            dp.K = Q4_STREAM_WIDTH;
            dp.row_stride = down_n;
            dp.in_stride = Q4_STREAM_WIDTH;
            const uint32_t sk = 16u;
            [enc setComputePipelineState:pso.gemm_q8_0_m8_mma_splitk_bn16];
            [enc setBuffer:tv_buf(tv_down_inj) offset:tv_down_inj->metal_offset atIndex:0];
            [enc setBuffer:buf_hc_norm offset:0 atIndex:1];
            [enc setBuffer:buf_splitk_part offset:0 atIndex:2];
            [enc setBytes:&dp length:sizeof(dp) atIndex:3];
            [enc setBytes:&sk length:sizeof(sk) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(down_n, 16u), sk, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso.hc_down_splitk_reduce_silu];
            [enc setBuffer:buf_splitk_part offset:0 atIndex:0];
            [enc setBuffer:buf_hc_low offset:0 atIndex:1];
            [enc setBuffer:buf_hc_weights offset:0 atIndex:2];
            [enc setBytes:&dp length:sizeof(dp) atIndex:3];
            [enc setBytes:&sk length:sizeof(sk) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M >= 256u && tv_down_inj->type == GgmlType::Q8_0) {
            Q4MatmulParams dp{};
            dp.M = M;
            dp.N = down_n;
            dp.K = Q4_STREAM_WIDTH;
            dp.row_stride = down_n;
            dp.in_stride = Q4_STREAM_WIDTH;
            [enc setComputePipelineState:pso.gemm_q8_0_32x64_hc_down_silu];
            [enc setBuffer:tv_buf(tv_down_inj) offset:tv_down_inj->metal_offset atIndex:0];
            [enc setBuffer:buf_hc_norm offset:0 atIndex:1];
            [enc setBuffer:buf_hc_low offset:0 atIndex:2];
            [enc setBuffer:buf_hc_weights offset:0 atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(M, 32u), div_ceil(down_n, 64u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            encode_linear(enc, tv_down_inj, buf_hc_norm, 0, buf_hc_low, 0, M, down_n, Q4_STREAM_WIDTH, down_n);

            // Fused silu(low/4) + weights = 2 * sigmoid(inject/4)
            [enc setComputePipelineState:pso.hc_low_silu_inject];
            [enc setBuffer:buf_hc_low offset:0 atIndex:0];
            [enc setBuffer:buf_hc_weights offset:0 atIndex:1];
            [enc setBytes:&hp length:sizeof(hp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (tv_up->type == GgmlType::Q6_SOA32) {
            id<MTLBuffer> ubuf = tv_buf(tv_up);
            if (M > 8u) {
                [enc setComputePipelineState:pso.hc_up_mix_q6_soa32_prefill];
                [enc setBuffer:ubuf offset:tv_up->metal_offset atIndex:0];
                [enc setBuffer:ubuf offset:tv_up->scale_offset atIndex:1];
                [enc setBuffer:ubuf offset:tv_up->aux_offset atIndex:2];
                [enc setBuffer:buf_hc_low offset:0 atIndex:3];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:4];
                [enc setBuffer:dst_mixed offset:0 atIndex:5];
                [enc setBytes:&hp length:sizeof(hp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 64u, div_ceil(M, 32u), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (M >= 3u) {
                [enc setComputePipelineState:pso.hc_up_mix_q6_soa32_mma];
                [enc setBuffer:ubuf offset:tv_up->metal_offset atIndex:0];
                [enc setBuffer:ubuf offset:tv_up->scale_offset atIndex:1];
                [enc setBuffer:ubuf offset:tv_up->aux_offset atIndex:2];
                [enc setBuffer:buf_hc_low offset:0 atIndex:3];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:4];
                [enc setBuffer:dst_mixed offset:0 atIndex:5];
                [enc setBytes:&hp length:sizeof(hp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 16u, div_ceil(M, 16u), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                const uint32_t mb = m_bucket_idx(M);
                [enc setComputePipelineState:pso.hc_up_mix_q6_soa32[mb]];
                [enc setBuffer:ubuf offset:tv_up->metal_offset atIndex:0];
                [enc setBuffer:ubuf offset:tv_up->scale_offset atIndex:1];
                [enc setBuffer:ubuf offset:tv_up->aux_offset atIndex:2];
                [enc setBuffer:buf_hc_low offset:0 atIndex:3];
                [enc setBuffer:buf_hc_norm offset:0 atIndex:4];
                [enc setBuffer:dst_mixed offset:0 atIndex:5];
                [enc setBytes:&hp length:sizeof(hp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 16u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else if (tv_up->type == GgmlType::Q8_0 && M >= 256u) {
            [enc setComputePipelineState:pso.hc_up_mix_q8_0_prefill_64x64];
            [enc setBuffer:tv_buf(tv_up) offset:tv_up->metal_offset atIndex:0];
            [enc setBuffer:buf_hc_low offset:0 atIndex:1];
            [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
            [enc setBuffer:dst_mixed offset:0 atIndex:3];
            [enc setBytes:&hp length:sizeof(hp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(M, 64u), Q4_HIDDEN / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (tv_up->type == GgmlType::Q8_0 && M > 8u) {
            [enc setComputePipelineState:pso.hc_up_mix_q8_0_prefill];
            [enc setBuffer:tv_buf(tv_up) offset:tv_up->metal_offset atIndex:0];
            [enc setBuffer:buf_hc_low offset:0 atIndex:1];
            [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
            [enc setBuffer:dst_mixed offset:0 atIndex:3];
            [enc setBytes:&hp length:sizeof(hp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 64u, div_ceil(M, 32u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (tv_up->type == GgmlType::Q8_0 && M >= 3u) {
            [enc setComputePipelineState:pso.hc_up_mix_q8_0_mma];
            [enc setBuffer:tv_buf(tv_up) offset:tv_up->metal_offset atIndex:0];
            [enc setBuffer:buf_hc_low offset:0 atIndex:1];
            [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
            [enc setBuffer:dst_mixed offset:0 atIndex:3];
            [enc setBytes:&hp length:sizeof(hp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 16u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 8u && (tv_up->type == GgmlType::Q8_0 || tv_up->type == GgmlType::Q6_K)) {
            const uint32_t mb = m_bucket_idx(M);
            [enc setComputePipelineState:(tv_up->type == GgmlType::Q8_0 ? pso.hc_up_mix_q8_0[mb] : pso.hc_up_mix_q6_k[mb])];
            [enc setBuffer:tv_buf(tv_up) offset:tv_up->metal_offset atIndex:0];
            [enc setBuffer:buf_hc_low offset:0 atIndex:1];
            [enc setBuffer:buf_hc_norm offset:0 atIndex:2];
            [enc setBuffer:dst_mixed offset:0 atIndex:3];
            [enc setBytes:&hp length:sizeof(hp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            encode_linear(enc, tv_up, buf_hc_low, 0, buf_hc_gate, 0, M, Q4_STREAM_WIDTH, Q4_HC_RANK,
                          Q4_STREAM_WIDTH, 0, down_n, 0, 0);
            [enc setComputePipelineState:pso.hc_mix];
            [enc setBuffer:buf_hc_norm offset:0 atIndex:0];
            [enc setBuffer:buf_hc_gate offset:0 atIndex:1];
            [enc setBuffer:dst_mixed offset:0 atIndex:2];
            [enc setBytes:&hp length:sizeof(hp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, Q4_HIDDEN / 256u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_hc_combine(id<MTLComputeCommandEncoder> enc, uint32_t M) {
        Q4HcParams hp{};
        hp.M = M;
        hp.hidden = Q4_HIDDEN;
        hp.streams = Q4_HC_STREAMS;
        hp.rank = Q4_HC_RANK;
        [enc setComputePipelineState:pso.hc_combine];
        [enc setBuffer:buf_streams offset:0 atIndex:0];
        [enc setBuffer:buf_branch offset:0 atIndex:1];
        [enc setBuffer:buf_hc_weights offset:0 atIndex:2];
        [enc setBytes:&hp length:sizeof(hp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, Q4_HIDDEN / 256u, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void wait_ple_bg() {
        if (ple_bg_group) {
            dispatch_group_wait(ple_bg_group, DISPATCH_TIME_FOREVER);
        }
    }

    void launch_ple_prefetch(const uint32_t *toks, uint32_t n, uint32_t p2, uint32_t p1) {
        if (!toks || n == 0u || n > kMaxM || !ple_bg_queue || !ple_bg_group) return;
        wait_ple_bg();
        ple_pf_tokens.assign(toks, toks + n);
        ple_pf_prev2 = p2;
        ple_pf_prev1 = p1;
        ple_pf_raw.resize(static_cast<size_t>(n) * 16ULL * 72ULL);
        ple_pf_valid = true;
        GgufStore *store_ptr = &store;
        const uint32_t *tptr = ple_pf_tokens.data();
        uint8_t *rptr = ple_pf_raw.data();
        dispatch_group_async(ple_bg_group, ple_bg_queue, ^{
            store_ptr->gather_ple_raw(tptr, n, p2, p1, rptr);
        });
    }

    bool consume_ple_prefetch(const uint32_t *toks, uint32_t n, uint32_t p2, uint32_t p1, uint8_t *dst) {
        if (!ple_pf_valid) return false;
        const bool match = (ple_pf_tokens.size() == n && ple_pf_prev2 == p2 && ple_pf_prev1 == p1 &&
                            std::memcmp(ple_pf_tokens.data(), toks, static_cast<size_t>(n) * sizeof(uint32_t)) == 0);
        wait_ple_bg();
        ple_pf_valid = false;
        if (match) {
            std::memcpy(dst, ple_pf_raw.data(), ple_pf_raw.size());
            return true;
        }
        return false;
    }

    void encode_ple_layer(id<MTLComputeCommandEncoder> enc, const LayerViews &lv,
                          uint32_t M, uint32_t n_lanes, uint32_t max_lane_toks, bool write_history,
                          bool use_raw_ple = false, uint32_t cp_slot_id = 0u, uint32_t cp_offset = 0u) {
        if (use_raw_ple) {
            uint32_t is_q4_0 = (static_cast<GgmlType>(store.dims().ple.ple_type) == GgmlType::Q4_0) ? 1u : 0u;
            [enc setComputePipelineState:pso.ple_raw_to_f32];
            [enc setBuffer:buf_ple_raw offset:0 atIndex:0];
            [enc setBuffer:buf_ple_f32 offset:0 atIndex:1];
            [enc setBytes:&M length:sizeof(M) atIndex:2];
            [enc setBytes:&is_q4_0 length:sizeof(is_q4_0) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(M * 1024u, 256u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            // Widen CPU-gathered FP16 PLE embeddings -> FP32
            uint32_t n_elems = M * Q4_HIDDEN;
            [enc setComputePipelineState:pso.ple_fp16_to_f32];
            [enc setBuffer:buf_ple_fp16 offset:0 atIndex:0];
            [enc setBuffer:buf_ple_f32 offset:0 atIndex:1];
            [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(n_elems, 256u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // ple_key (2048 -> 8192) & ple_value (2048 -> 2048)
        encode_linear(enc, lv.ple_key, buf_ple_f32, 0, buf_ple_key, 0, M, Q4_STREAM_WIDTH, Q4_HIDDEN);
        encode_linear(enc, lv.ple_value, buf_ple_f32, 0, buf_ple_val, 0, M, Q4_HIDDEN, Q4_HIDDEN);

        Q4PleParams pp{};
        pp.M = M;
        pp.hidden = Q4_HIDDEN;
        pp.streams = Q4_HC_STREAMS;
        pp.taps = Q4_PLE_TAPS;
        pp.dilation = Q4_PLE_DILATION;
        pp.history_len = Q4_PLE_HISTORY;
        pp.n_lanes = n_lanes;
        pp.write_history = write_history ? 1u : 0u;
        pp.rms_eps = store.dims().rms_eps;
        pp.cp_slot_id = cp_slot_id;
        pp.cp_offset = cp_offset;

        // ple_gate
        [enc setComputePipelineState:pso.ple_gate];
        [enc setBuffer:buf_ple_key offset:0 atIndex:0];
        [enc setBuffer:buf_ple_val offset:0 atIndex:1];
        [enc setBuffer:buf_streams offset:0 atIndex:2];
        [enc setBuffer:tv_buf(lv.ple_norm_key) offset:lv.ple_norm_key->metal_offset atIndex:3];
        [enc setBuffer:tv_buf(lv.ple_norm_query) offset:lv.ple_norm_query->metal_offset atIndex:4];
        [enc setBuffer:tv_buf(lv.ple_norm_conv) offset:lv.ple_norm_conv->metal_offset atIndex:5];
        [enc setBuffer:buf_ple_gated offset:0 atIndex:6];
        [enc setBuffer:buf_ple_conv_in offset:0 atIndex:7];
        [enc setBytes:&pp length:sizeof(pp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // ple_dilated_conv1d
        [enc setComputePipelineState:pso.ple_dilated_conv1d];
        [enc setBuffer:buf_ple_conv_in offset:0 atIndex:0];
        [enc setBuffer:tv_buf(lv.ple_conv1d) offset:lv.ple_conv1d->metal_offset atIndex:1];
        [enc setBuffer:buf_ple_gated offset:0 atIndex:2];
        [enc setBuffer:buf_streams offset:0 atIndex:3];
        [enc setBuffer:ple_history offset:0 atIndex:4];
        [enc setBuffer:buf_lanes offset:0 atIndex:5];
        [enc setBytes:&pp length:sizeof(pp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(max_lane_toks, Q4_STREAM_WIDTH / 256u, n_lanes)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (write_history) {
            [enc setComputePipelineState:pso.ple_commit_history];
            [enc setBuffer:buf_ple_conv_in offset:0 atIndex:0];
            [enc setBuffer:ple_history offset:0 atIndex:1];
            [enc setBuffer:buf_lanes offset:0 atIndex:2];
            [enc setBytes:&pp length:sizeof(pp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_STREAM_WIDTH / 256u, n_lanes, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // Whether a step leaves its tape for gdn_commit_scan_blocks. The commit has to ask the same.
    bool scan_in_blocks(uint32_t max_lane_toks) const { return (rows_stages & kRowsScan) != 0u && max_lane_toks >= 3u; }

    void encode_gdn_mixer_core(id<MTLComputeCommandEncoder> enc, const LayerViews &lv,
                               uint32_t M, uint32_t n_lanes, uint32_t max_lane_toks, bool commit_direct,
                               uint32_t cp_slot_id = 0u, uint32_t cp_offset = 0u) {
        Q4GdnParams gp{};
        gp.n_lanes = n_lanes;
        gp.layer_gdn_idx = lv.gdn_idx;
        gp.commit_direct = commit_direct ? 1u : 0u;
        gp.total_rows = M;
        gp.max_spec_rows = max_lane_toks;
        gp.rms_eps = store.dims().rms_eps;
        gp.cp_slot_id = cp_slot_id;
        gp.cp_offset = cp_offset;

        const uint64_t conv_tape_off = static_cast<uint64_t>(lv.gdn_idx) * Q4_MAX_LANES * Q4_MAX_SPEC * Q4_GDN_CONV_DIM * sizeof(float);
        const uint64_t ssm_tape_off  = static_cast<uint64_t>(lv.gdn_idx) * Q4_MAX_LANES * Q4_GDN_V_HEADS * Q4_MAX_SPEC * 258ULL * sizeof(float);

        [enc setComputePipelineState:pso.gdn_conv_silu];
        [enc setBuffer:buf_qkv_gate offset:0 atIndex:0];
        [enc setBuffer:tv_buf(lv.ssm_conv1d) offset:lv.ssm_conv1d->metal_offset atIndex:1];
        [enc setBuffer:gdn_conv_state offset:0 atIndex:2];
        [enc setBuffer:buf_qkv_conv offset:0 atIndex:3];
        [enc setBuffer:buf_lanes offset:0 atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc setBuffer:buf_gdn_conv_tape offset:(commit_direct ? 0 : conv_tape_off) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_CONV_DIM / 256u, n_lanes, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const bool prompt = commit_direct && n_lanes == 1u && max_lane_toks >= 16u;
        if (scan_in_blocks(max_lane_toks) && (prompt || !commit_direct)) {
            const uint32_t sgs = prompt ? 4u : 16u;
            [enc setComputePipelineState:pso.gdn_scan_blocks];
            [enc setBuffer:buf_qkv_conv offset:0 atIndex:0];
            [enc setBuffer:buf_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:buf_beta_alpha offset:0 atIndex:2];
            [enc setBuffer:tv_buf(lv.ssm_a) offset:lv.ssm_a->metal_offset atIndex:3];
            [enc setBuffer:tv_buf(lv.ssm_dt_bias) offset:lv.ssm_dt_bias->metal_offset atIndex:4];
            [enc setBuffer:tv_buf(lv.ssm_norm) offset:lv.ssm_norm->metal_offset atIndex:5];
            [enc setBuffer:gdn_ssm_state offset:0 atIndex:6];
            [enc setBuffer:buf_mixer_out offset:0 atIndex:7];
            [enc setBuffer:buf_gdn_ssm_tape offset:(commit_direct ? 0 : ssm_tape_off) atIndex:8];
            [enc setBuffer:buf_lanes offset:0 atIndex:9];
            [enc setBytes:&gp length:sizeof(gp) atIndex:10];
            [enc setThreadgroupMemoryLength:sgs * 1024u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, 16u / sgs, n_lanes)
                threadsPerThreadgroup:MTLSizeMake(32u * sgs, 1, 1)];
        } else if (prompt) {
            [enc setComputePipelineState:pso.gdn_prefill_prep];
            [enc setBuffer:buf_qkv_conv offset:0 atIndex:0];
            [enc setBuffer:buf_beta_alpha offset:0 atIndex:1];
            [enc setBuffer:tv_buf(lv.ssm_a) offset:lv.ssm_a->metal_offset atIndex:2];
            [enc setBuffer:tv_buf(lv.ssm_dt_bias) offset:lv.ssm_dt_bias->metal_offset atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_K_HEADS, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso.gdn_prefill_recurrence];
            [enc setBuffer:buf_qkv_conv offset:0 atIndex:0];
            [enc setBuffer:buf_beta_alpha offset:0 atIndex:1];
            [enc setBuffer:gdn_ssm_state offset:0 atIndex:2];
            [enc setBuffer:buf_mixer_out offset:0 atIndex:3];
            [enc setBuffer:buf_lanes offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, 4u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso.gdn_recurrence_gate];
            [enc setBuffer:buf_qkv_conv offset:0 atIndex:0];
            [enc setBuffer:buf_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:buf_beta_alpha offset:0 atIndex:2];
            [enc setBuffer:tv_buf(lv.ssm_a) offset:lv.ssm_a->metal_offset atIndex:3];
            [enc setBuffer:tv_buf(lv.ssm_dt_bias) offset:lv.ssm_dt_bias->metal_offset atIndex:4];
            [enc setBuffer:tv_buf(lv.ssm_norm) offset:lv.ssm_norm->metal_offset atIndex:5];
            [enc setBuffer:gdn_ssm_state offset:0 atIndex:6];
            [enc setBuffer:buf_mixer_out offset:0 atIndex:7];
            [enc setBuffer:buf_gdn_ssm_tape offset:(commit_direct ? 0 : ssm_tape_off) atIndex:8];
            [enc setBuffer:buf_lanes offset:0 atIndex:9];
            [enc setBytes:&gp length:sizeof(gp) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, n_lanes, 1)
                threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        }
        if (prompt) {
            [enc setComputePipelineState:pso.gdn_prefill_post_gate];
            [enc setBuffer:buf_mixer_out offset:0 atIndex:0];
            [enc setBuffer:buf_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:tv_buf(lv.ssm_norm) offset:lv.ssm_norm->metal_offset atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_qsa_mixer_core(id<MTLComputeCommandEncoder> enc, const LayerViews &lv,
                               uint32_t M, uint32_t n_lanes, bool use_sparse, bool commit_direct) {
        Q4QsaParams qp{};
        qp.n_lanes = n_lanes;
        qp.qsa_layer_idx = lv.qsa_idx;
        qp.total_rows = M;
        qp.use_sparse = use_sparse ? 1u : 0u;
        qp.top_blocks = Q4_INDEXER_TOP_BLKS;
        qp.rms_eps = store.dims().rms_eps;
        qp.rope_theta = store.dims().rope_theta;
        qp.attn_scale = 1.0f / std::sqrt(static_cast<float>(Q4_QSA_HEAD_DIM)); // 0.0625

        // 1. Q/K RMSNorm + partial NeoX RoPE + NVFP4 paged KV store
        [enc setComputePipelineState:pso.qsa_qkv_rope_nvfp4_store];
        [enc setBuffer:buf_qkv_gate offset:0 atIndex:0]; // q_raw [M, 8192]
        [enc setBuffer:buf_qsa_k offset:0 atIndex:1];    // k_raw [M, 512]
        [enc setBuffer:buf_qsa_v offset:0 atIndex:2];    // v_raw [M, 512]
        [enc setBuffer:tv_buf(lv.attn_q_norm) offset:lv.attn_q_norm->metal_offset atIndex:3];
        [enc setBuffer:tv_buf(lv.attn_k_norm) offset:lv.attn_k_norm->metal_offset atIndex:4];
        [enc setBuffer:buf_qkv_conv offset:0 atIndex:5]; // q_normed [M, 4096]
        [enc setBuffer:kv_pool offset:0 atIndex:6];
        [enc setBuffer:buf_page_tables offset:0 atIndex:7];
        [enc setBuffer:buf_lanes offset:0 atIndex:8];
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(18, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2. Pool completed block-4 indexer keys (and save raw idx_k to spec tape if !commit_direct)
        id<MTLBuffer> idx_k_buf = commit_direct ? buf_idx_k : buf_qsa_idxk_tape;
        uint64_t idx_k_off = commit_direct ? 0 : (static_cast<uint64_t>(lv.qsa_idx) * max_decode_rows * Q4_INDEXER_DIM * sizeof(float));

        uint32_t pool_mode = commit_direct ? 1u : 0u;
        [enc setComputePipelineState:pso.qsa_indexer_pool_blocks];
        [enc setBuffer:idx_k_buf offset:idx_k_off atIndex:0];
        [enc setBuffer:tv_buf(lv.idx_k_norm) offset:lv.idx_k_norm->metal_offset atIndex:1];
        [enc setBuffer:idx_pool offset:0 atIndex:2];
        [enc setBuffer:qsa_pending_k offset:0 atIndex:3];
        [enc setBuffer:buf_page_tables offset:0 atIndex:4];
        [enc setBuffer:buf_lanes offset:0 atIndex:5];
        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
        [enc setBytes:&pool_mode length:sizeof(pool_mode) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_lanes, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 3. Top-512 block selection only when use_sparse != 0 (seq_len > 2048)
        if (use_sparse) {
            if (M <= 16u) {
                // Split scoring across 16 TGs/row -> saturates all 24 GPU cores for O(1) constant-time 2K-64K decode!
                const uint32_t num_splits = 16u;
                [enc setComputePipelineState:pso.qsa_indexer_score_split];
                [enc setBuffer:buf_idx_q offset:0 atIndex:0];
                [enc setBuffer:tv_buf(lv.idx_q_norm) offset:lv.idx_q_norm->metal_offset atIndex:1];
                [enc setBuffer:idx_pool offset:0 atIndex:2];
                [enc setBuffer:buf_idx_scores offset:0 atIndex:3];
                [enc setBuffer:buf_idx_cnt offset:0 atIndex:4];
                [enc setBuffer:buf_page_tables offset:0 atIndex:5];
                [enc setBuffer:buf_lanes offset:0 atIndex:6];
                [enc setBytes:&qp length:sizeof(qp) atIndex:7];
                [enc setBytes:&max_score_blocks length:sizeof(max_score_blocks) atIndex:8];
                [enc setBytes:&num_splits length:sizeof(num_splits) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(num_splits, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso.qsa_indexer_topk_from_scores];
                [enc setBuffer:buf_idx_scores offset:0 atIndex:0];
                [enc setBuffer:buf_idx_sel offset:0 atIndex:1];
                [enc setBuffer:buf_idx_cnt offset:0 atIndex:2];
                [enc setBuffer:buf_lanes offset:0 atIndex:3];
                [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                [enc setBytes:&max_score_blocks length:sizeof(max_score_blocks) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:pso.qsa_indexer_select_top512];
                [enc setBuffer:buf_idx_q offset:0 atIndex:0];
                [enc setBuffer:tv_buf(lv.idx_q_norm) offset:lv.idx_q_norm->metal_offset atIndex:1];
                [enc setBuffer:idx_pool offset:0 atIndex:2];
                [enc setBuffer:buf_idx_scores offset:0 atIndex:3];
                [enc setBuffer:buf_idx_sel offset:0 atIndex:4];
                [enc setBuffer:buf_idx_cnt offset:0 atIndex:5];
                [enc setBuffer:buf_page_tables offset:0 atIndex:6];
                [enc setBuffer:buf_lanes offset:0 atIndex:7];
                [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                [enc setBytes:&max_score_blocks length:sizeof(max_score_blocks) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }

        // 4. Paged FlashAttention (NVFP4 on-the-fly dequant, 16Q/2KV GQA, * sigmoid(gate))
        const bool tiles = (rows_stages & kRowsAttention) != 0u;
        if (M >= 16u && !tiles) {
            [enc setComputePipelineState:pso.qsa_prefill_flash_attention_gqa8];
            [enc setBuffer:buf_qkv_conv offset:0 atIndex:0];
            [enc setBuffer:buf_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:kv_pool offset:0 atIndex:2];
            [enc setBuffer:buf_page_tables offset:0 atIndex:3];
            [enc setBuffer:buf_lanes offset:0 atIndex:4];
            [enc setBuffer:buf_idx_sel offset:0 atIndex:5];
            [enc setBuffer:buf_idx_cnt offset:0 atIndex:6];
            [enc setBuffer:buf_mixer_out offset:0 atIndex:7];
            [enc setBytes:&qp length:sizeof(qp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_KV_HEADS, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            // Parts of the history that run at once. About 96 threadgroups of 4 simdgroups keep the 24 cores of an M1 Max busy.
            const uint32_t num_splits = tiles ? std::min(16u, std::max(1u, 48u / M)) : (M <= 2u) ? 8u : ((M <= 4u) ? 4u : 2u);
            [enc setComputePipelineState:(tiles ? pso.qsa_attention_tiles : pso.qsa_decode_flash_attention_gqa8_split)];
            [enc setBuffer:buf_qkv_conv offset:0 atIndex:0];
            [enc setBuffer:kv_pool offset:0 atIndex:1];
            [enc setBuffer:buf_page_tables offset:0 atIndex:2];
            [enc setBuffer:buf_lanes offset:0 atIndex:3];
            [enc setBuffer:buf_idx_sel offset:0 atIndex:4];
            [enc setBuffer:buf_idx_cnt offset:0 atIndex:5];
            [enc setBuffer:buf_qsa_split_o offset:0 atIndex:6];
            [enc setBuffer:buf_qsa_split_ml offset:0 atIndex:7];
            [enc setBytes:&qp length:sizeof(qp) atIndex:8];
            [enc setBytes:&num_splits length:sizeof(num_splits) atIndex:9];
            if (tiles) {
                [enc setBuffer:buf_qkv_gate offset:0 atIndex:10];
                [enc setBuffer:buf_mixer_out offset:0 atIndex:11];
            }
            [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_KV_HEADS, num_splits, M) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (tiles && num_splits == 1u) return;

            [enc setComputePipelineState:pso.qsa_decode_split_reduce];
            [enc setBuffer:buf_qsa_split_o offset:0 atIndex:0];
            [enc setBuffer:buf_qsa_split_ml offset:0 atIndex:1];
            [enc setBuffer:buf_qkv_gate offset:0 atIndex:2];
            [enc setBuffer:buf_mixer_out offset:0 atIndex:3];
            [enc setBytes:&qp length:sizeof(qp) atIndex:4];
            [enc setBytes:&num_splits length:sizeof(num_splits) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_moe_route(id<MTLComputeCommandEncoder> enc, const LayerViews &lv, uint32_t M) {
        Q4MoeParams mp{};
        mp.M = M;
        mp.hidden = Q4_HIDDEN;
        mp.ffn_dim = Q4_EXPERT_FFN;
        mp.num_experts = Q4_EXPERTS;
        mp.top_k = Q4_TOP_K;

        // 1. Router matmul [M, 2048] x [256, 2048]^T -> buf_moe_route_out [M, 256]
        //    (Split-K F32 for M<=8 -> 256 TGs, FP32-exact! FP16 MMA GEMM for M>8!)
        encode_linear(enc, lv.ffn_gate_inp, buf_mixed, 0, buf_moe_route_out, 0, M, Q4_EXPERTS, Q4_HIDDEN);

        // 2. Top-8 softmax + shared expert scalar gate
        [enc setComputePipelineState:pso.moe_topk8_and_shexp_gate];
        [enc setBuffer:buf_mixed offset:0 atIndex:0];
        [enc setBuffer:buf_moe_route_out offset:0 atIndex:1];
        [enc setBuffer:tv_buf(lv.ffn_gate_inp_shexp) offset:lv.ffn_gate_inp_shexp->metal_offset atIndex:2];
        [enc setBuffer:buf_exp_ids offset:0 atIndex:3];
        [enc setBuffer:buf_exp_weights offset:0 atIndex:4];
        [enc setBuffer:buf_shexp_gate offset:0 atIndex:5];
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    static bool routed_soa(const LayerViews &lv) {
        return lv.ffn_gate_exps->type == GgmlType::IQ4_SOA32 && lv.ffn_up_exps->type == GgmlType::IQ4_SOA32 &&
               (lv.ffn_down_exps->type == GgmlType::Q4_SOA32 || lv.ffn_down_exps->type == GgmlType::IQ4_SOA32);
    }

    void encode_moe_routed(id<MTLComputeCommandEncoder> enc, const LayerViews &lv, uint32_t M,
                           id<MTLBuffer> custom_scratch = nil,
                           uint64_t cg_doff = 0, uint64_t cg_soff = 0,
                           uint64_t cu_doff = 0, uint64_t cu_soff = 0,
                           uint64_t cd_doff = 0, uint64_t cd_soff = 0) {
        Q4MoeParams mp{};
        mp.M = M;
        mp.hidden = Q4_HIDDEN;
        mp.ffn_dim = Q4_EXPERT_FFN;
        mp.num_experts = Q4_EXPERTS;
        mp.top_k = Q4_TOP_K;

        const bool down_is_iq4 = (lv.ffn_down_exps->type == GgmlType::IQ4_SOA32);
        const bool use_soa = routed_soa(lv);
        if (use_soa) {
            id<MTLBuffer> gbuf = custom_scratch ? custom_scratch : tv_buf(lv.ffn_gate_exps);
            id<MTLBuffer> ubuf = custom_scratch ? custom_scratch : tv_buf(lv.ffn_up_exps);
            id<MTLBuffer> dbuf = custom_scratch ? custom_scratch : tv_buf(lv.ffn_down_exps);
            const uint64_t g_doff = custom_scratch ? cg_doff : lv.ffn_gate_exps->metal_offset;
            const uint64_t g_soff = custom_scratch ? cg_soff : lv.ffn_gate_exps->scale_offset;
            const uint64_t u_doff = custom_scratch ? cu_doff : lv.ffn_up_exps->metal_offset;
            const uint64_t u_soff = custom_scratch ? cu_soff : lv.ffn_up_exps->scale_offset;
            const uint64_t d_doff = custom_scratch ? cd_doff : lv.ffn_down_exps->metal_offset;
            const uint64_t d_soff = custom_scratch ? cd_soff : lv.ffn_down_exps->scale_offset;
            if (M == 1u && use_rows(kRowsExperts, M)) {
                [enc setComputePipelineState:pso.rows_single_gate_up];
                [enc setBuffer:gbuf offset:g_doff atIndex:0];
                [enc setBuffer:gbuf offset:g_soff atIndex:1];
                [enc setBuffer:ubuf offset:u_doff atIndex:2];
                [enc setBuffer:ubuf offset:u_soff atIndex:3];
                [enc setBuffer:buf_mixed offset:0 atIndex:4];
                [enc setBuffer:buf_exp_ids offset:0 atIndex:5];
                [enc setBuffer:buf_moe_inter offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_EXPERT_FFN / 8u, Q4_TOP_K, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(down_is_iq4 ? pso.rows_single_down_iq4_soa32 : pso.rows_single_down_q4_soa32)];
                [enc setBuffer:dbuf offset:d_doff atIndex:0];
                [enc setBuffer:dbuf offset:d_soff atIndex:1];
                [enc setBuffer:buf_moe_inter offset:0 atIndex:2];
                [enc setBuffer:buf_exp_ids offset:0 atIndex:3];
                [enc setBuffer:buf_exp_weights offset:0 atIndex:4];
                [enc setBuffer:buf_branch offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 16u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32u * Q4_TOP_K, 1, 1)];
                return;
            }
            if (M == 1u) {
                [enc setComputePipelineState:pso.moe_decode_gate_up_swiglu_iq4_soa32];
                [enc setBuffer:gbuf offset:g_doff atIndex:0];
                [enc setBuffer:gbuf offset:g_soff atIndex:1];
                [enc setBuffer:ubuf offset:u_doff atIndex:2];
                [enc setBuffer:ubuf offset:u_soff atIndex:3];
                [enc setBuffer:buf_mixed offset:0 atIndex:4];
                [enc setBuffer:buf_exp_ids offset:0 atIndex:5];
                [enc setBuffer:buf_moe_inter offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_EXPERT_FFN / 8u, M * Q4_TOP_K, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(down_is_iq4 ? pso.moe_decode_down_weighted_iq4_soa32
                                                          : pso.moe_decode_down_weighted_q4_soa32)];
                [enc setBuffer:dbuf offset:d_doff atIndex:0];
                [enc setBuffer:dbuf offset:d_soff atIndex:1];
                [enc setBuffer:buf_moe_inter offset:0 atIndex:2];
                [enc setBuffer:buf_exp_ids offset:0 atIndex:3];
                [enc setBuffer:buf_exp_weights offset:0 atIndex:4];
                [enc setBuffer:buf_branch offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 8u, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }

            if (M <= kRowsLast && use_rows(kRowsExperts, M)) {
                mp.pad0 = Q4_EXPERT_FFN / 16u;
                mp.pad1 = Q4_HIDDEN / 64u;
                mp.pad2 = 4u; // routes of a tile, all that rows_expert_gate_up takes

                [enc setComputePipelineState:pso.moe_bucket_sort_tiles];
                [enc setBuffer:buf_exp_ids offset:0 atIndex:0];
                [enc setBuffer:buf_exp_weights offset:0 atIndex:1];
                [enc setBuffer:buf_moe_offsets offset:0 atIndex:2];
                [enc setBuffer:buf_moe_sorted offset:0 atIndex:3];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:4];
                [enc setBuffer:buf_moe_indirect offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso.rows_expert_gate_up];
                [enc setBuffer:gbuf offset:g_doff atIndex:0];
                [enc setBuffer:gbuf offset:g_soff atIndex:1];
                [enc setBuffer:ubuf offset:u_doff atIndex:2];
                [enc setBuffer:ubuf offset:u_soff atIndex:3];
                [enc setBuffer:buf_mixed offset:0 atIndex:4];
                [enc setBuffer:buf_moe_sorted offset:0 atIndex:5];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:6];
                [enc setBuffer:buf_moe_inter offset:0 atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_moe_indirect indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(down_is_iq4 ? pso.rows_expert_down_iq4_soa32 : pso.rows_expert_down_q4_soa32)];
                [enc setBuffer:dbuf offset:d_doff atIndex:0];
                [enc setBuffer:dbuf offset:d_soff atIndex:1];
                [enc setBuffer:buf_moe_inter offset:0 atIndex:2];
                [enc setBuffer:buf_moe_sorted offset:0 atIndex:3];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:4];
                [enc setBuffer:buf_moe_route_out offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_moe_indirect indirectBufferOffset:16
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (M < 16u) {
                mp.pad0 = Q4_EXPERT_FFN / 32u;
                mp.pad1 = Q4_HIDDEN / 64u;

                [enc setComputePipelineState:pso.moe_bucket_sort_compact];
                [enc setBuffer:buf_exp_ids offset:0 atIndex:0];
                [enc setBuffer:buf_exp_weights offset:0 atIndex:1];
                [enc setBuffer:buf_moe_offsets offset:0 atIndex:2];
                [enc setBuffer:buf_moe_sorted offset:0 atIndex:3];
                [enc setBuffer:buf_moe_active offset:0 atIndex:4];
                [enc setBuffer:buf_moe_indirect offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso.moe_batch_gate_up_iq4_soa32];
                [enc setBuffer:gbuf offset:g_doff atIndex:0];
                [enc setBuffer:gbuf offset:g_soff atIndex:1];
                [enc setBuffer:ubuf offset:u_doff atIndex:2];
                [enc setBuffer:ubuf offset:u_soff atIndex:3];
                [enc setBuffer:buf_mixed offset:0 atIndex:4];
                [enc setBuffer:buf_moe_offsets offset:0 atIndex:5];
                [enc setBuffer:buf_moe_sorted offset:0 atIndex:6];
                [enc setBuffer:buf_moe_active offset:0 atIndex:7];
                [enc setBuffer:buf_moe_inter offset:0 atIndex:8];
                [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_moe_indirect
                                       indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(down_is_iq4 ? pso.moe_batch_down_iq4_soa32
                                                          : pso.moe_batch_down_q4_soa32)];
                [enc setBuffer:dbuf offset:d_doff atIndex:0];
                [enc setBuffer:dbuf offset:d_soff atIndex:1];
                [enc setBuffer:buf_moe_inter offset:0 atIndex:2];
                [enc setBuffer:buf_moe_offsets offset:0 atIndex:3];
                [enc setBuffer:buf_moe_sorted offset:0 atIndex:4];
                [enc setBuffer:buf_moe_active offset:0 atIndex:5];
                [enc setBuffer:buf_moe_route_out offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_moe_indirect
                                       indirectBufferOffset:16
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                mp.pad0 = Q4_EXPERT_FFN / 32u;
                mp.pad1 = Q4_HIDDEN / 64u;

                [enc setComputePipelineState:pso.moe_bucket_sort_tiles];
                [enc setBuffer:buf_exp_ids offset:0 atIndex:0];
                [enc setBuffer:buf_exp_weights offset:0 atIndex:1];
                [enc setBuffer:buf_moe_offsets offset:0 atIndex:2];
                [enc setBuffer:buf_moe_sorted offset:0 atIndex:3];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:4];
                [enc setBuffer:buf_moe_indirect offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                const bool rows = use_rows(kRowsExperts, M);
                [enc setComputePipelineState:(rows ? pso.rows_prompt_expert_gate_up : pso.moe_prefill_gate_up_iq4_soa32)];
                [enc setBuffer:gbuf offset:g_doff atIndex:0];
                [enc setBuffer:gbuf offset:g_soff atIndex:1];
                [enc setBuffer:ubuf offset:u_doff atIndex:2];
                [enc setBuffer:ubuf offset:u_soff atIndex:3];
                [enc setBuffer:buf_mixed offset:0 atIndex:4];
                [enc setBuffer:buf_moe_sorted offset:0 atIndex:5];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:6];
                [enc setBuffer:buf_moe_inter offset:0 atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_moe_indirect
                                       indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(rows ? (down_is_iq4 ? pso.rows_prompt_expert_down_iq4_soa32 : pso.rows_prompt_expert_down_q4_soa32)
                                                   : (down_is_iq4 ? pso.moe_prefill_down_iq4_soa32 : pso.moe_prefill_down_q4_soa32))];
                [enc setBuffer:dbuf offset:d_doff atIndex:0];
                [enc setBuffer:dbuf offset:d_soff atIndex:1];
                [enc setBuffer:buf_moe_inter offset:0 atIndex:2];
                [enc setBuffer:buf_moe_sorted offset:0 atIndex:3];
                [enc setBuffer:buf_moe_tiles offset:0 atIndex:4];
                [enc setBuffer:buf_moe_route_out offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:buf_moe_indirect
                                       indirectBufferOffset:16
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // The shared expert adds up the routes along with its own output.
            if (M <= kRowsLast && use_rows(kRowsExperts, M) && shared_on_rows(lv, M)) return;

            [enc setComputePipelineState:pso.moe_prefill_reduce_routes];
            [enc setBuffer:buf_moe_route_out offset:0 atIndex:0];
            [enc setBuffer:buf_branch offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M, 2u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }

        if (M == 1u) {
            [enc setComputePipelineState:pso.moe_decode_gate_up_swiglu_iq4xs];
            [enc setBuffer:tv_buf(lv.ffn_gate_exps) offset:lv.ffn_gate_exps->metal_offset atIndex:0];
            [enc setBuffer:tv_buf(lv.ffn_up_exps) offset:lv.ffn_up_exps->metal_offset atIndex:1];
            [enc setBuffer:buf_mixed offset:0 atIndex:2];
            [enc setBuffer:buf_exp_ids offset:0 atIndex:3];
            [enc setBuffer:buf_moe_inter offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_EXPERT_FFN / 4u, M * Q4_TOP_K, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pso.moe_decode_down_weighted_q4k];
            [enc setBuffer:tv_buf(lv.ffn_down_exps) offset:lv.ffn_down_exps->metal_offset atIndex:0];
            [enc setBuffer:buf_moe_inter offset:0 atIndex:1];
            [enc setBuffer:buf_exp_ids offset:0 atIndex:2];
            [enc setBuffer:buf_exp_weights offset:0 atIndex:3];
            [enc setBuffer:buf_branch offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 4u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (M < 16u) {
            // Deduplicated zero-spill bucketed MoE for B=2, B=4, and DFlash2 M=8 verify!
            [enc setComputePipelineState:pso.moe_prefill_bucket_sort];
            [enc setBuffer:buf_exp_ids offset:0 atIndex:0];
            [enc setBuffer:buf_exp_weights offset:0 atIndex:1];
            [enc setBuffer:buf_moe_offsets offset:0 atIndex:2];
            [enc setBuffer:buf_moe_sorted offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso.moe_batch_bucket_gate_up_iq4xs];
            [enc setBuffer:tv_buf(lv.ffn_gate_exps) offset:lv.ffn_gate_exps->metal_offset atIndex:0];
            [enc setBuffer:tv_buf(lv.ffn_up_exps) offset:lv.ffn_up_exps->metal_offset atIndex:1];
            [enc setBuffer:buf_mixed offset:0 atIndex:2];
            [enc setBuffer:buf_moe_offsets offset:0 atIndex:3];
            [enc setBuffer:buf_moe_sorted offset:0 atIndex:4];
            [enc setBuffer:buf_moe_inter offset:0 atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_EXPERT_FFN / 4u, Q4_EXPERTS, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pso.moe_batch_bucket_down_q4k];
            [enc setBuffer:tv_buf(lv.ffn_down_exps) offset:lv.ffn_down_exps->metal_offset atIndex:0];
            [enc setBuffer:buf_moe_inter offset:0 atIndex:1];
            [enc setBuffer:buf_moe_offsets offset:0 atIndex:2];
            [enc setBuffer:buf_moe_sorted offset:0 atIndex:3];
            [enc setBuffer:buf_moe_route_out offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 4u, Q4_EXPERTS, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pso.moe_prefill_reduce_routes];
            [enc setBuffer:buf_moe_route_out offset:0 atIndex:0];
            [enc setBuffer:buf_branch offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M, 2u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            // Hardware FP16 MMA Bucketed Prefill MoE (BM=16, BN=64, BK=32)!
            [enc setComputePipelineState:pso.moe_prefill_bucket_sort];
            [enc setBuffer:buf_exp_ids offset:0 atIndex:0];
            [enc setBuffer:buf_exp_weights offset:0 atIndex:1];
            [enc setBuffer:buf_moe_offsets offset:0 atIndex:2];
            [enc setBuffer:buf_moe_sorted offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso.moe_prefill_mma_gate_up_iq4xs];
            [enc setBuffer:tv_buf(lv.ffn_gate_exps) offset:lv.ffn_gate_exps->metal_offset atIndex:0];
            [enc setBuffer:tv_buf(lv.ffn_up_exps) offset:lv.ffn_up_exps->metal_offset atIndex:1];
            [enc setBuffer:buf_mixed offset:0 atIndex:2];
            [enc setBuffer:buf_moe_offsets offset:0 atIndex:3];
            [enc setBuffer:buf_moe_sorted offset:0 atIndex:4];
            [enc setBuffer:buf_moe_inter offset:0 atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_EXPERT_FFN / 64u, Q4_EXPERTS, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso.moe_prefill_mma_down_q4k];
            [enc setBuffer:tv_buf(lv.ffn_down_exps) offset:lv.ffn_down_exps->metal_offset atIndex:0];
            [enc setBuffer:buf_moe_inter offset:0 atIndex:1];
            [enc setBuffer:buf_moe_offsets offset:0 atIndex:2];
            [enc setBuffer:buf_moe_sorted offset:0 atIndex:3];
            [enc setBuffer:buf_moe_route_out offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 64u, Q4_EXPERTS, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso.moe_prefill_reduce_routes];
            [enc setBuffer:buf_moe_route_out offset:0 atIndex:0];
            [enc setBuffer:buf_branch offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M, 2u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    bool shared_on_rows(const LayerViews &lv, uint32_t M) const {
        return use_rows(kRowsShared, M) && lv.ffn_gate_shexp->type == GgmlType::Q8_0 && lv.ffn_up_shexp->type == GgmlType::Q8_0 &&
               lv.ffn_down_shexp->type == GgmlType::Q8_0;
    }

    void encode_moe_shared(id<MTLComputeCommandEncoder> enc, const LayerViews &lv, uint32_t M) {
        Q4MoeParams mp{};
        mp.M = M;
        mp.hidden = Q4_HIDDEN;
        mp.ffn_dim = Q4_EXPERT_FFN;
        mp.num_experts = Q4_EXPERTS;
        mp.top_k = Q4_TOP_K;

        if (shared_on_rows(lv, M)) {
            // See encode_moe_routed: a step of several rows has left its routes' outputs apart.
            mp.pad0 = M > 1u && M <= kRowsLast && use_rows(kRowsExperts, M) && routed_soa(lv) ? 1u : 0u;
            const bool prompt = M > kRowsLast;
            const uint32_t tiles = prompt ? div_ceil(M, 32u) : 1u;
            [enc setComputePipelineState:(prompt ? pso.rows_prompt_shared_gate_up : rows_pso(pso.rows_shared_gate_up, M))];
            [enc setBuffer:tv_buf(lv.ffn_gate_shexp) offset:lv.ffn_gate_shexp->metal_offset atIndex:0];
            [enc setBuffer:tv_buf(lv.ffn_up_shexp) offset:lv.ffn_up_shexp->metal_offset atIndex:1];
            [enc setBuffer:buf_mixed offset:0 atIndex:2];
            [enc setBuffer:buf_moe_sh_inter offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_EXPERT_FFN / (prompt ? 32u : M <= kRowsDotLast ? 4u : 8u), tiles, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(prompt ? pso.rows_prompt_shared_down_add : rows_pso(pso.rows_shared_down_add, M))];
            [enc setBuffer:tv_buf(lv.ffn_down_shexp) offset:lv.ffn_down_shexp->metal_offset atIndex:0];
            [enc setBuffer:buf_moe_sh_inter offset:0 atIndex:1];
            [enc setBuffer:buf_shexp_gate offset:0 atIndex:2];
            [enc setBuffer:buf_branch offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc setBuffer:buf_moe_route_out offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / (prompt ? 64u : M <= kRowsDotLast ? 16u : 32u), tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M >= 5u && M <= 8u && buf_splitk_part != nil) {
            const uint32_t sk = 4u;
            [enc setComputePipelineState:pso.moe_shared_gate_up_q8_0_mma_splitk];
            [enc setBuffer:tv_buf(lv.ffn_gate_shexp) offset:lv.ffn_gate_shexp->metal_offset atIndex:0];
            [enc setBuffer:tv_buf(lv.ffn_up_shexp) offset:lv.ffn_up_shexp->metal_offset atIndex:1];
            [enc setBuffer:buf_mixed offset:0 atIndex:2];
            [enc setBuffer:buf_splitk_part offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc setBytes:&sk length:sizeof(sk) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_EXPERT_FFN / 16u, sk, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso.moe_shared_swiglu_reduce];
            [enc setBuffer:buf_splitk_part offset:0 atIndex:0];
            [enc setBuffer:buf_moe_sh_inter offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc setBytes:&sk length:sizeof(sk) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso.moe_shared_down_add_q8_0_mma_m8];
            [enc setBuffer:tv_buf(lv.ffn_down_shexp) offset:lv.ffn_down_shexp->metal_offset atIndex:0];
            [enc setBuffer:buf_moe_sh_inter offset:0 atIndex:1];
            [enc setBuffer:buf_shexp_gate offset:0 atIndex:2];
            [enc setBuffer:buf_branch offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 32u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 8u) {
            const uint32_t mb = m_bucket_idx(M);
            [enc setComputePipelineState:pso.moe_shared_gate_up_q8_0[mb]];
            [enc setBuffer:tv_buf(lv.ffn_gate_shexp) offset:lv.ffn_gate_shexp->metal_offset atIndex:0];
            [enc setBuffer:tv_buf(lv.ffn_up_shexp) offset:lv.ffn_up_shexp->metal_offset atIndex:1];
            [enc setBuffer:buf_mixed offset:0 atIndex:2];
            [enc setBuffer:buf_moe_sh_inter offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_EXPERT_FFN / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso.moe_shared_down_add_q8_0[mb]];
            [enc setBuffer:tv_buf(lv.ffn_down_shexp) offset:lv.ffn_down_shexp->metal_offset atIndex:0];
            [enc setBuffer:buf_moe_sh_inter offset:0 atIndex:1];
            [enc setBuffer:buf_shexp_gate offset:0 atIndex:2];
            [enc setBuffer:buf_branch offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            const uint32_t dn_rows_tg = (mb == 3u) ? 4u : 8u;
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / dn_rows_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M >= 128u && lv.ffn_gate_shexp->type == GgmlType::Q8_0 &&
                   lv.ffn_up_shexp->type == GgmlType::Q8_0 && lv.ffn_down_shexp->type == GgmlType::Q8_0) {
            // Fused 2-kernel Q8_0 shared expert prefill (Gate+Up+SwiGLU + Down+Scale+Add)
            [enc setComputePipelineState:pso.moe_shared_gate_up_q8_0_prefill];
            [enc setBuffer:tv_buf(lv.ffn_gate_shexp) offset:lv.ffn_gate_shexp->metal_offset atIndex:0];
            [enc setBuffer:tv_buf(lv.ffn_up_shexp) offset:lv.ffn_up_shexp->metal_offset atIndex:1];
            [enc setBuffer:buf_mixed offset:0 atIndex:2];
            [enc setBuffer:buf_moe_sh_inter offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(M, 64u), Q4_EXPERT_FFN / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso.moe_shared_down_add_q8_0_prefill];
            [enc setBuffer:tv_buf(lv.ffn_down_shexp) offset:lv.ffn_down_shexp->metal_offset atIndex:0];
            [enc setBuffer:buf_moe_sh_inter offset:0 atIndex:1];
            [enc setBuffer:buf_shexp_gate offset:0 atIndex:2];
            [enc setBuffer:buf_branch offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(M, 64u), Q4_HIDDEN / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            // Fast FP16 MMA GEMM for shared expert on prefill!
            const uint64_t up_off = static_cast<uint64_t>(M) * Q4_EXPERT_FFN * sizeof(float);
            encode_linear(enc, lv.ffn_gate_shexp, buf_mixed, 0, buf_moe_inter, 0, M, Q4_EXPERT_FFN, Q4_HIDDEN);
            encode_linear(enc, lv.ffn_up_shexp,   buf_mixed, 0, buf_moe_inter, up_off, M, Q4_EXPERT_FFN, Q4_HIDDEN);

            uint32_t cnt = M * Q4_EXPERT_FFN;
            [enc setComputePipelineState:pso.dflash_swiglu];
            [enc setBuffer:buf_moe_inter offset:0 atIndex:0];
            [enc setBuffer:buf_moe_inter offset:up_off atIndex:1];
            [enc setBuffer:buf_moe_sh_inter offset:0 atIndex:2];
            [enc setBytes:&cnt length:sizeof(cnt) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(cnt, 256u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear(enc, lv.ffn_down_shexp, buf_moe_sh_inter, 0, buf_moe_route_out, 0, M, Q4_HIDDEN, Q4_EXPERT_FFN);

            [enc setComputePipelineState:pso.moe_shared_scale_add];
            [enc setBuffer:buf_moe_route_out offset:0 atIndex:0];
            [enc setBuffer:buf_shexp_gate offset:0 atIndex:1];
            [enc setBuffer:buf_branch offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 2u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_moe_ffn(id<MTLComputeCommandEncoder> enc, const LayerViews &lv, uint32_t M) {
        encode_moe_route(enc, lv, M);
        encode_moe_routed(enc, lv, M);
        encode_moe_shared(enc, lv, M);
    }

    bool can_use_cs2() const {
        return !cs2_disabled && tv_output_cs2 != nullptr &&
               (tv_output_weight->type == GgmlType::Q8_0 || tv_output_weight->type == GgmlType::Q6_SOA32);
    }

    // Full exact LM-head reference path (used for temperature > 0, fallback, or Q4_CS2_VERIFY=1 parity check)
    void encode_lm_head_full(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> hidden_buf,
                             uint32_t row_start, uint32_t M_chunk, bool need_topk,
                             id<MTLBuffer> argmax_dst, bool force_fp32_exact = false) {
        const uint32_t vocab = store.dims().vocab_size;
        const uint32_t num_tgs = div_ceil(vocab, 64u);

        Q4MatmulParams p{};
        p.M = M_chunk;
        p.N = vocab;
        p.K = Q4_HIDDEN;
        p.row_stride = vocab;
        p.col_offset = 0;
        p.in_stride = Q4_HIDDEN;
        p.in_offset = 0;
        p.add_to_out = need_topk ? 1u : 0u;

        const uint32_t lm_mb = m_bucket_idx(M_chunk);
        const bool rows_q6 = tv_output_weight->type == GgmlType::Q6_SOA32;
        if (!force_fp32_exact && M_chunk > kRowsDotLast && (rows_stages & kRowsHead) != 0u &&
            (rows_q6 || tv_output_weight->type == GgmlType::Q8_0)) {
            id<MTLBuffer> wbuf = tv_buf(tv_output_weight);
            [enc setComputePipelineState:(rows_q6 ? pso.rows_head_q6_soa32 : pso.rows_head_q8_0)];
            [enc setBuffer:wbuf offset:tv_output_weight->metal_offset atIndex:0];
            [enc setBuffer:wbuf offset:(rows_q6 ? tv_output_weight->scale_offset : tv_output_weight->metal_offset) atIndex:1];
            [enc setBuffer:wbuf offset:(rows_q6 ? tv_output_weight->aux_offset : tv_output_weight->metal_offset) atIndex:2];
            [enc setBuffer:hidden_buf offset:(static_cast<uint64_t>(row_start) * Q4_HIDDEN * sizeof(float)) atIndex:3];
            [enc setBuffer:buf_logits offset:0 atIndex:4];
            [enc setBuffer:buf_argmax_part offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (rows_q6) {
            id<MTLBuffer> wbuf = tv_buf(tv_output_weight);
            id<MTLComputePipelineState> lm_pso = (!force_fp32_exact && M_chunk >= 3u)
                ? pso.lm_head_q6_soa32_mma_m8 : pso.lm_head_q6_soa32[lm_mb];
            [enc setComputePipelineState:lm_pso];
            [enc setBuffer:wbuf offset:tv_output_weight->metal_offset atIndex:0];
            [enc setBuffer:wbuf offset:tv_output_weight->scale_offset atIndex:1];
            [enc setBuffer:wbuf offset:tv_output_weight->aux_offset atIndex:2];
            [enc setBuffer:hidden_buf offset:(static_cast<uint64_t>(row_start) * Q4_HIDDEN * sizeof(float)) atIndex:3];
            [enc setBuffer:buf_logits offset:0 atIndex:4];
            [enc setBuffer:buf_argmax_part offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            id<MTLComputePipelineState> lm_pso = nil;
            if (tv_output_weight->type == GgmlType::Q8_0) {
                lm_pso = (!force_fp32_exact && M_chunk >= 3u) ? pso.lm_head_q8_0_mma_m8 : pso.lm_head_q8_0[lm_mb];
            } else {
                lm_pso = pso.lm_head_q6_k[lm_mb];
            }
            [enc setComputePipelineState:lm_pso];
            [enc setBuffer:tv_buf(tv_output_weight) offset:tv_output_weight->metal_offset atIndex:0];
            [enc setBuffer:hidden_buf offset:(static_cast<uint64_t>(row_start) * Q4_HIDDEN * sizeof(float)) atIndex:1];
            [enc setBuffer:buf_logits offset:0 atIndex:2];
            [enc setBuffer:buf_argmax_part offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        if (need_topk) {
            encode_logits_topk64(enc, pso, buf_logits, buf_argmax_part, buf_topk_out, M_chunk, vocab);
        } else {
            [enc setComputePipelineState:pso.lm_head_argmax_finalize];
            [enc setBuffer:buf_argmax_part offset:0 atIndex:0];
            [enc setBuffer:argmax_dst offset:0 atIndex:1];
            [enc setBytes:&M_chunk length:sizeof(M_chunk) atIndex:2];
            [enc setBytes:&num_tgs length:sizeof(num_tgs) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M_chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // Encode LM head for M_chunk <= 8 rows starting at row_start of hidden_buf.
    // Uses Exact Cauchy-Schwarz 2-bit WHT_32 pruning when greedy (!need_topk) and output.weight.cs2 is loaded!
    void encode_lm_head_chunk(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> hidden_buf,
                              uint32_t row_start, uint32_t M_chunk, bool need_topk) {
        if (need_topk || !can_use_cs2() || M_chunk > 2u) {
            encode_lm_head_full(enc, hidden_buf, row_start, M_chunk, need_topk, buf_argmax_out, false);
            return;
        }

        const uint32_t vocab = store.dims().vocab_size;
        const uint32_t num_tgs = div_ceil(vocab, 64u);
        const uint64_t x_off = static_cast<uint64_t>(row_start) * Q4_HIDDEN * sizeof(float);
        id<MTLBuffer> cs_buf = tv_buf(tv_output_cs2);
        id<MTLBuffer> w_buf = tv_buf(tv_output_weight);

        const uint64_t wbar_off = tv_output_cs2->aux_offset + ((static_cast<uint64_t>(vocab) * 2ULL + 255ULL) & ~255ULL);

        // Stage A: X_h = H_32(X), X_bias = -7.5*sum(X_h), X_norm, Wbar_dot = <w_bar, X>
        [enc setComputePipelineState:pso.lm_head_cs_prep];
        [enc setBuffer:hidden_buf offset:x_off atIndex:0];
        [enc setBuffer:buf_cs_xh offset:0 atIndex:1];
        [enc setBuffer:buf_cs_xbias offset:0 atIndex:2];
        [enc setBuffer:buf_cs_xnorm offset:0 atIndex:3];
        [enc setBuffer:cs_buf offset:wbar_off atIndex:4];
        [enc setBuffer:buf_cs_wbar_dot offset:0 atIndex:5];
        [enc setBytes:&M_chunk length:sizeof(M_chunk) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M_chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Stage B: 4-bit mean-centered WHT_32 CS4 screen -> UB[M, V] + per-TG approx argmax
        Q4MatmulParams p{};
        p.M = M_chunk;
        p.N = vocab;
        p.K = Q4_HIDDEN;
        p.row_stride = vocab;
        p.in_stride = Q4_HIDDEN;
        id<MTLComputePipelineState> screen_pso = (M_chunk == 1u)
            ? pso.lm_head_cs_wht2_screen_m1
            : ((M_chunk == 2u) ? pso.lm_head_cs_wht2_screen_m2 : pso.lm_head_cs_wht2_screen_mma_m8);
        [enc setComputePipelineState:screen_pso];
        [enc setBuffer:cs_buf offset:tv_output_cs2->metal_offset atIndex:0];
        [enc setBuffer:cs_buf offset:tv_output_cs2->scale_offset atIndex:1];
        [enc setBuffer:cs_buf offset:tv_output_cs2->aux_offset atIndex:2];
        [enc setBuffer:buf_cs_xh offset:0 atIndex:3];
        [enc setBuffer:buf_cs_xbias offset:0 atIndex:4];
        [enc setBuffer:buf_cs_xnorm offset:0 atIndex:5];
        [enc setBuffer:buf_cs_wbar_dot offset:0 atIndex:6];
        [enc setBuffer:buf_logits offset:0 atIndex:7];
        [enc setBuffer:buf_argmax_part offset:0 atIndex:8];
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Stage C: Top-16 seed exact verification -> exact lower bound tau[m]
        if (tv_output_weight->type == GgmlType::Q8_0) {
            [enc setComputePipelineState:pso.lm_head_cs_seed_verify_q8_0];
            [enc setBuffer:w_buf offset:tv_output_weight->metal_offset atIndex:0];
            [enc setBuffer:hidden_buf offset:x_off atIndex:1];
            [enc setBuffer:buf_argmax_part offset:0 atIndex:2];
            [enc setBuffer:buf_cs_tau offset:0 atIndex:3];
            [enc setBuffer:buf_cs_surv_cnt offset:0 atIndex:4];
            [enc setBytes:&M_chunk length:sizeof(M_chunk) atIndex:5];
            [enc setBytes:&num_tgs length:sizeof(num_tgs) atIndex:6];
        } else {
            [enc setComputePipelineState:pso.lm_head_cs_seed_verify_q6_soa32];
            [enc setBuffer:w_buf offset:tv_output_weight->metal_offset atIndex:0];
            [enc setBuffer:w_buf offset:tv_output_weight->scale_offset atIndex:1];
            [enc setBuffer:w_buf offset:tv_output_weight->aux_offset atIndex:2];
            [enc setBuffer:hidden_buf offset:x_off atIndex:3];
            [enc setBuffer:buf_argmax_part offset:0 atIndex:4];
            [enc setBuffer:buf_cs_tau offset:0 atIndex:5];
            [enc setBuffer:buf_cs_surv_cnt offset:0 atIndex:6];
            [enc setBytes:&M_chunk length:sizeof(M_chunk) atIndex:7];
            [enc setBytes:&num_tgs length:sizeof(num_tgs) atIndex:8];
        }
        [enc dispatchThreadgroups:MTLSizeMake(M_chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Stage D: Scan UB[M, V] and compact survivors with ub > tau
        [enc setComputePipelineState:pso.lm_head_cs_scan_ub];
        [enc setBuffer:buf_logits offset:0 atIndex:0];
        [enc setBuffer:buf_cs_tau offset:0 atIndex:1];
        [enc setBuffer:buf_cs_surv_cnt offset:0 atIndex:2];
        [enc setBuffer:buf_cs_surv_ids offset:0 atIndex:3];
        [enc setBytes:&vocab length:sizeof(vocab) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(128u, M_chunk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Stage E: Exact verification on all survivors -> 65 partials/row (64 sgs + tau)
        if (tv_output_weight->type == GgmlType::Q8_0) {
            [enc setComputePipelineState:pso.lm_head_cs_verify_survivors_q8_0];
            [enc setBuffer:w_buf offset:tv_output_weight->metal_offset atIndex:0];
            [enc setBuffer:hidden_buf offset:x_off atIndex:1];
            [enc setBuffer:buf_logits offset:0 atIndex:2];
            [enc setBuffer:buf_cs_tau offset:0 atIndex:3];
            [enc setBuffer:buf_cs_surv_cnt offset:0 atIndex:4];
            [enc setBuffer:buf_cs_surv_ids offset:0 atIndex:5];
            [enc setBuffer:buf_argmax_part offset:0 atIndex:6];
            [enc setBytes:&vocab length:sizeof(vocab) atIndex:7];
        } else {
            [enc setComputePipelineState:pso.lm_head_cs_verify_survivors_q6_soa32];
            [enc setBuffer:w_buf offset:tv_output_weight->metal_offset atIndex:0];
            [enc setBuffer:w_buf offset:tv_output_weight->scale_offset atIndex:1];
            [enc setBuffer:w_buf offset:tv_output_weight->aux_offset atIndex:2];
            [enc setBuffer:hidden_buf offset:x_off atIndex:3];
            [enc setBuffer:buf_logits offset:0 atIndex:4];
            [enc setBuffer:buf_cs_tau offset:0 atIndex:5];
            [enc setBuffer:buf_cs_surv_cnt offset:0 atIndex:6];
            [enc setBuffer:buf_cs_surv_ids offset:0 atIndex:7];
            [enc setBuffer:buf_argmax_part offset:0 atIndex:8];
            [enc setBytes:&vocab length:sizeof(vocab) atIndex:9];
        }
        [enc dispatchThreadgroups:MTLSizeMake(64u, M_chunk, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Stage F: Finalize 257 exact partials -> buf_argmax_out[0..M_chunk-1]
        const uint32_t surv_parts = 257u;
        [enc setComputePipelineState:pso.lm_head_argmax_finalize];
        [enc setBuffer:buf_argmax_part offset:0 atIndex:0];
        [enc setBuffer:buf_argmax_out offset:0 atIndex:1];
        [enc setBytes:&M_chunk length:sizeof(M_chunk) atIndex:2];
        [enc setBytes:&surv_parts length:sizeof(surv_parts) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M_chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void verify_cs2_against_full(id<MTLBuffer> hidden_buf, uint32_t row_start, uint32_t M_chunk) {
        if (!cs2_verify || !can_use_cs2() || M_chunk == 0u || M_chunk > 8u) return;
        const uint32_t *scnt = static_cast<const uint32_t *>([buf_cs_surv_cnt contents]);
        Q4ArgmaxPair cs_res[8];
        std::memcpy(cs_res, [buf_argmax_out contents], M_chunk * sizeof(Q4ArgmaxPair));
        uint32_t row_surv[8];
        for (uint32_t r = 0; r < M_chunk; ++r) row_surv[r] = scnt[r];

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_lm_head_full(enc, hidden_buf, row_start, M_chunk, false, buf_cs_ref_out, true);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const Q4ArgmaxPair *ref = static_cast<const Q4ArgmaxPair *>([buf_cs_ref_out contents]);
        const float *xnorms = static_cast<const float *>([buf_cs_xnorm contents]);
        const Q4ArgmaxPair *taus = static_cast<const Q4ArgmaxPair *>([buf_cs_tau contents]);
        for (uint32_t r = 0; r < M_chunk; ++r) {
            if (cs2_verify_rows < 8 || (M_chunk >= 4u && row_surv[r] > 10000u && cs2_verify_rows < 200)) {
                fprintf(stderr, "[Q4_CS2_DBG] step=%llu M=%u r=%u x_norm=%.3f tau=(%u, %.3f) ref=(%u, %.3f) surv=%u\n",
                        (unsigned long long)cs2_verify_rows, M_chunk, r, xnorms[r],
                        taus[r].idx, taus[r].val, ref[r].idx, ref[r].val, row_surv[r]);
            }
            cs2_verify_rows++;
            cs2_verify_total_surv += row_surv[r];
            if (row_surv[r] > cs2_verify_max_surv) cs2_verify_max_surv = row_surv[r];
            double diff = std::fabs(double(cs_res[r].val) - double(ref[r].val));
            if (diff > cs2_verify_max_logit_diff) cs2_verify_max_logit_diff = diff;
            if (cs_res[r].idx != ref[r].idx) {
                cs2_verify_mismatches++;
                fprintf(stderr, "[Q4_CS2_VERIFY] MISMATCH row=%u M=%u surv=%u: cs2=(%u, %.6f) ref=(%u, %.6f)\n",
                        r, M_chunk, row_surv[r], cs_res[r].idx, cs_res[r].val, ref[r].idx, ref[r].val);
            }
            if (std::memcmp(&cs_res[r].val, &ref[r].val, sizeof(float)) != 0) {
                cs2_verify_logit_mismatches++;
            }
        }
    }

    // The first tokens of the vocabulary, which its byte pair encoding orders by frequency: the drafter proposes from
    // these alone while the last kDraftVocabMemory tokens of its request lie in them, for 39% of the head's cost.
    static constexpr uint32_t kDraftVocab = 96u * 1024u;
    static constexpr uint32_t kDraftVocabMemory = 64u;

    void note_token(uint32_t slot, uint32_t token, uint32_t pos) {
        if (token >= kDraftVocab && token < store.dims().pad_token_id) slot_whole_vocab_until[slot] = pos + kDraftVocabMemory;
    }

    // Candidates for M_chunk rows of hidden_buf among the first n_vocab tokens, a multiple of 64 or the whole vocabulary.
    void encode_draft_head(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> hidden_buf, uint32_t row_start,
                           uint32_t M_chunk, uint32_t n_vocab) {
        const TensorView *w = tv_output_weight;
        const bool soa = w->type == GgmlType::Q6_SOA32;
        if (n_vocab >= store.dims().vocab_size || (!soa && w->type != GgmlType::Q8_0) || M_chunk < 3u) {
            encode_lm_head_full(enc, hidden_buf, row_start, M_chunk, true, buf_argmax_out, false);
            return;
        }
        Q4MatmulParams p{};
        p.M = M_chunk;
        p.N = n_vocab;
        p.K = Q4_HIDDEN;
        p.row_stride = n_vocab;
        p.in_stride = Q4_HIDDEN;
        p.add_to_out = 1u;
        NSUInteger at = 0;
        // The kernels of qwen4_rows.metal take three planes of any weights.
        const bool rows = (rows_stages & kRowsHead) != 0u;
        if (rows) [enc setComputePipelineState:soa ? pso.rows_head_q6_soa32 : pso.rows_head_q8_0];
        else [enc setComputePipelineState:soa ? pso.lm_head_q6_soa32_mma_m8 : pso.lm_head_q8_0_mma_m8];
        [enc setBuffer:tv_buf(w) offset:w->metal_offset atIndex:at++];
        if (soa || rows) {
            [enc setBuffer:tv_buf(w) offset:(soa ? w->scale_offset : w->metal_offset) atIndex:at++];
            [enc setBuffer:tv_buf(w) offset:(soa ? w->aux_offset : w->metal_offset) atIndex:at++];
        }
        [enc setBuffer:hidden_buf offset:static_cast<uint64_t>(row_start) * Q4_HIDDEN * sizeof(float) atIndex:at++];
        [enc setBuffer:buf_logits offset:0 atIndex:at++];
        [enc setBuffer:buf_argmax_part offset:0 atIndex:at++];
        [enc setBytes:&p length:sizeof(p) atIndex:at++];
        [enc dispatchThreadgroups:MTLSizeMake(n_vocab / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        encode_logits_topk64(enc, pso, buf_logits, buf_argmax_part, buf_topk_out, M_chunk, n_vocab);
    }

    // One row of a Q8_0 codebook as floats.
    void read_codebook_row(const DFlashTensorView &book, uint32_t row, float *dst) const {
        const uint32_t blocks = book.cols / 32u;
        const uint8_t *src = static_cast<const uint8_t *>([df_buf() contents]) + book.metal_offset +
                             static_cast<uint64_t>(std::min(row, book.rows - 1u)) * blocks * 34ULL;
        for (uint32_t b = 0; b < blocks; ++b, src += 34u) {
            __fp16 scale;
            std::memcpy(&scale, src, sizeof(scale));
            const int8_t *q = reinterpret_cast<const int8_t *>(src + 2u);
            for (uint32_t i = 0; i < 32u; ++i) dst[b * 32u + i] = static_cast<float>(scale) * static_cast<float>(q[i]);
        }
    }

    // Completes the drafter's head: candidate j after candidate i scores logit(j) + sum(prev(i) * hidden * next(j)).
    void score_candidates(uint32_t anchor, uint32_t n_positions, q4_draft_lattice_t &out) const {
        constexpr uint32_t K = Q4_DRAFT_CANDIDATES, R = 256u;
        const auto *top = static_cast<const Q4TopKCandidate *>([buf_topk_out contents]);
        const float *hidden = static_cast<const float *>([buf_df_select contents]);
        float prev[K][R], next[K][R];
        out.n_positions = n_positions;
        read_codebook_row(*df_select_prev, anchor, prev[0]);
        for (uint32_t p = 0; p < n_positions; ++p) {
            const Q4TopKCandidate *cands = top + p * 64u;
            const float *h = hidden + p * R;
            for (uint32_t j = 0; j < K; ++j) {
                out.token[p][j] = cands[j].token_id;
                read_codebook_row(*df_select_next, cands[j].token_id, next[j]);
            }
            const uint32_t n_prev = p ? K : 1u;
            std::memset(out.score[p], 0, sizeof(out.score[p]));
            for (uint32_t i = 0; i < n_prev; ++i) {
                float ctx[R];
                for (uint32_t d = 0; d < R; ++d) ctx[d] = prev[i][d] * h[d];
                for (uint32_t j = 0; j < K; ++j) {
                    #pragma clang fp reassociate(on)
                    float edge = 0.0f;
                    for (uint32_t d = 0; d < R; ++d) edge += ctx[d] * next[j][d];
                    out.score[p][i][j] = cands[j].logit + edge;
                }
            }
            for (uint32_t j = 0; j < K; ++j) read_codebook_row(*df_select_prev, cands[j].token_id, prev[j]);
        }
    }

    // Encode DFlash2 context KV ring ingestion for [row_start .. row_start + n_rows) from buf_df_taps
    void encode_dflash_context_ingest(id<MTLComputeCommandEncoder> enc, uint32_t slot_id,
                                      uint32_t start_pos, uint32_t row_start, uint32_t n_rows) {
        if (!dflash_ready || n_rows == 0) return;
        const uint64_t tap_off = static_cast<uint64_t>(row_start) * (5u * Q4_HIDDEN) * sizeof(float);

        // fc.weight: [2048, 10240]
        encode_dflash_linear(enc, df_fc, buf_df_taps, tap_off, buf_df_ctx_proj, 0, n_rows);

        Q4DFlashParams dp{};
        dp.slot_id = slot_id;
        dp.n_rows = n_rows;
        dp.start_pos = start_pos;
        dp.hidden = Q4_DFLASH_HEAD_DIM * Q4_DFLASH_Q_HEADS; // 2048
        dp.ffn_dim = Q4_DFLASH_FFN;
        dp.rms_eps = store.dflash_cfg().rms_eps;
        dp.rope_theta = store.dflash_cfg().rope_theta;
        dp.attn_scale = 1.0f / std::sqrt(static_cast<float>(Q4_DFLASH_HEAD_DIM));
        dp.weight_is_f32 = 1u;

        // hidden_norm
        [enc setComputePipelineState:pso.dflash_rmsnorm];
        [enc setBuffer:buf_df_ctx_proj offset:0 atIndex:0];
        [enc setBuffer:df_buf() offset:df_hidden_norm->metal_offset atIndex:1];
        [enc setBuffer:buf_df_ctx_hid offset:0 atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Project context K & V into all 5 draft layers' sliding-window rings
        for (uint32_t dl = 0; dl < Q4_DFLASH_LAYERS; ++dl) {
            dp.layer_idx = dl;
            encode_dflash_linear(enc, df_layers[dl].k_proj, buf_df_ctx_hid, 0, buf_df_k, 0, n_rows);
            encode_dflash_linear(enc, df_layers[dl].v_proj, buf_df_ctx_hid, 0, buf_df_v, 0, n_rows);

            [enc setComputePipelineState:pso.dflash_context_kv_store];
            [enc setBuffer:buf_df_k offset:0 atIndex:0];
            [enc setBuffer:buf_df_v offset:0 atIndex:1];
            [enc setBuffer:df_buf() offset:df_layers[dl].k_norm->metal_offset atIndex:2];
            [enc setBuffer:df_ring_k offset:0 atIndex:3];
            [enc setBuffer:df_ring_v offset:0 atIndex:4];
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_DFLASH_KV_HEADS, n_rows, 1)
                threadsPerThreadgroup:MTLSizeMake(Q4_DFLASH_HEAD_DIM, 1, 1)];
        }
    }

    // encode_dflash_context_ingest for the rows of a step (at most 64) on a concurrent encoder: the layers, which share
    // nothing but their input, run side by side.
    void encode_draft_context(id<MTLComputeCommandEncoder> enc, uint32_t slot_id, uint32_t start_pos,
                              uint32_t row_start, uint32_t n_rows) {
        if (!dflash_ready || n_rows == 0u) return;
        Q4DFlashParams dp{};
        dp.slot_id = slot_id;
        dp.n_rows = n_rows;
        dp.start_pos = start_pos;
        dp.hidden = Q4_HIDDEN;
        dp.ffn_dim = Q4_DFLASH_FFN;
        dp.rms_eps = store.dflash_cfg().rms_eps;
        dp.rope_theta = store.dflash_cfg().rope_theta;
        dp.attn_scale = 1.0f / std::sqrt(static_cast<float>(Q4_DFLASH_HEAD_DIM));
        dp.weight_is_f32 = 1u;
        const auto kv_off = [](uint32_t layer) { return static_cast<uint64_t>(layer) * Q4_MAX_SPEC_TOKENS * 256ULL * sizeof(float); };

        encode_dflash_linear(enc, df_fc, buf_df_taps, static_cast<uint64_t>(row_start) * (5u * Q4_HIDDEN) * sizeof(float),
                             buf_df_ctx_proj, 0, n_rows);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:pso.dflash_rmsnorm];
        [enc setBuffer:buf_df_ctx_proj offset:0 atIndex:0];
        [enc setBuffer:df_buf() offset:df_hidden_norm->metal_offset atIndex:1];
        [enc setBuffer:buf_df_ctx_hid offset:0 atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        for (uint32_t dl = 0; dl < Q4_DFLASH_LAYERS; ++dl) {
            encode_dflash_linear(enc, df_layers[dl].k_proj, buf_df_ctx_hid, 0, buf_df_k, kv_off(dl), n_rows);
            encode_dflash_linear(enc, df_layers[dl].v_proj, buf_df_ctx_hid, 0, buf_df_v, kv_off(dl), n_rows);
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        for (uint32_t dl = 0; dl < Q4_DFLASH_LAYERS; ++dl) {
            dp.layer_idx = dl;
            [enc setComputePipelineState:pso.dflash_context_kv_store];
            [enc setBuffer:buf_df_k offset:kv_off(dl) atIndex:0];
            [enc setBuffer:buf_df_v offset:kv_off(dl) atIndex:1];
            [enc setBuffer:df_buf() offset:df_layers[dl].k_norm->metal_offset atIndex:2];
            [enc setBuffer:df_ring_k offset:0 atIndex:3];
            [enc setBuffer:df_ring_v offset:0 atIndex:4];
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_DFLASH_KV_HEADS, n_rows, 1)
                threadsPerThreadgroup:MTLSizeMake(Q4_DFLASH_HEAD_DIM, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; // the next lane uses the same scratch
    }

    // Batched DFlash2 context KV ring ingestion for n_lanes non-spec decode lanes (1 token/lane, rows 0..n_lanes-1)
    void encode_dflash_context_ingest_lanes(id<MTLComputeCommandEncoder> enc, uint32_t n_lanes) {
        if (!dflash_ready || n_lanes == 0) return;

        // fc.weight: [2048, 10240] read ONCE for all n_lanes!
        encode_dflash_linear(enc, df_fc, buf_df_taps, 0, buf_df_ctx_proj, 0, n_lanes);

        Q4DFlashParams dp{};
        dp.slot_id = 0u;
        dp.n_rows = n_lanes;
        dp.start_pos = 0u;
        dp.hidden = Q4_DFLASH_HEAD_DIM * Q4_DFLASH_Q_HEADS;
        dp.ffn_dim = Q4_DFLASH_FFN;
        dp.rms_eps = store.dflash_cfg().rms_eps;
        dp.rope_theta = store.dflash_cfg().rope_theta;
        dp.attn_scale = 1.0f / std::sqrt(static_cast<float>(Q4_DFLASH_HEAD_DIM));
        dp.weight_is_f32 = 1u;

        [enc setComputePipelineState:pso.dflash_rmsnorm];
        [enc setBuffer:buf_df_ctx_proj offset:0 atIndex:0];
        [enc setBuffer:df_buf() offset:df_hidden_norm->metal_offset atIndex:1];
        [enc setBuffer:buf_df_ctx_hid offset:0 atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_lanes, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (uint32_t dl = 0; dl < Q4_DFLASH_LAYERS; ++dl) {
            dp.layer_idx = dl;
            encode_dflash_linear(enc, df_layers[dl].k_proj, buf_df_ctx_hid, 0, buf_df_k, 0, n_lanes);
            encode_dflash_linear(enc, df_layers[dl].v_proj, buf_df_ctx_hid, 0, buf_df_v, 0, n_lanes);

            [enc setComputePipelineState:pso.dflash_context_kv_store_lanes];
            [enc setBuffer:buf_df_k offset:0 atIndex:0];
            [enc setBuffer:buf_df_v offset:0 atIndex:1];
            [enc setBuffer:df_buf() offset:df_layers[dl].k_norm->metal_offset atIndex:2];
            [enc setBuffer:df_ring_k offset:0 atIndex:3];
            [enc setBuffer:df_ring_v offset:0 atIndex:4];
            [enc setBuffer:buf_lanes offset:0 atIndex:5];
            [enc setBytes:&dp length:sizeof(dp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_DFLASH_KV_HEADS, n_lanes, 1)
                threadsPerThreadgroup:MTLSizeMake(Q4_DFLASH_HEAD_DIM, 1, 1)];
        }
    }

    // First half of layer L: PLE + HC attn + GDN/QSA mixer + HC ffn + MoE router (touches only non-MoE weights).
    void encode_layer_pre_moe(id<MTLComputeCommandEncoder> enc, uint32_t L, uint32_t M,
                              uint32_t n_lanes, uint32_t max_lane_toks,
                              bool use_sparse, bool commit_direct, bool use_raw_ple = false,
                              uint32_t cp_slot_id = 0u, uint32_t cp_offset = 0u) {
        const LayerViews &lv = layers[L];

        if (lv.has_ple) {
            encode_ple_layer(enc, lv, M, n_lanes, max_lane_toks, commit_direct, use_raw_ple, cp_slot_id, cp_offset);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        const bool fuse_prev_ffn = (L > 0u && !lv.has_ple);
        encode_hc_mix(enc, lv.hc_attn_norm, lv.hc_attn_down_inject, lv.hc_attn_up,
                      M, fuse_prev_ffn, true, buf_mixed);

        if (dflash_ready && (L == 20u || L == 24u || L == 28u || L == 32u || L == 36u)) {
            Q4HcParams tp{};
            tp.M = M;
            tp.hidden = Q4_HIDDEN;
            tp.dst_stride = 5u * Q4_HIDDEN;
            tp.dst_col = ((L - 20u) / 4u) * Q4_HIDDEN;
            [enc setComputePipelineState:pso.hc_copy_tap];
            [enc setBuffer:buf_mixed offset:0 atIndex:0];
            [enc setBuffer:buf_df_taps offset:0 atIndex:1];
            [enc setBytes:&tp length:sizeof(tp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M, Q4_HIDDEN / 256u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (!lv.is_qsa) {
            encode_linear(enc, lv.attn_qkv_gate, buf_mixed, 0, buf_qkv_gate, 0, M, 12288u, Q4_HIDDEN);
            encode_linear(enc, lv.ssm_beta_alpha, buf_mixed, 0, buf_beta_alpha, 0, M, 64u, Q4_HIDDEN);
            // GDN conv + recurrence + RMSNorm*sigmoid(z)
            encode_gdn_mixer_core(enc, lv, M, n_lanes, max_lane_toks, commit_direct, cp_slot_id, cp_offset);
            // GDN output projection
            encode_linear(enc, lv.ssm_out, buf_mixer_out, 0, buf_branch, 0, M, Q4_HIDDEN, 4096u);
        } else {
            encode_linear(enc, lv.attn_q, buf_mixed, 0, buf_qkv_gate, 0, M, 8192u, Q4_HIDDEN);
            encode_linear(enc, lv.attn_k, buf_mixed, 0, buf_qsa_k, 0, M, 512u, Q4_HIDDEN);
            encode_linear(enc, lv.attn_v, buf_mixed, 0, buf_qsa_v, 0, M, 512u, Q4_HIDDEN);
            id<MTLBuffer> idx_k_buf = commit_direct ? buf_idx_k : buf_qsa_idxk_tape;
            uint64_t idx_k_off = commit_direct ? 0 : (static_cast<uint64_t>(lv.qsa_idx) * max_decode_rows * Q4_INDEXER_DIM * sizeof(float));
            encode_linear(enc, lv.idx_k_proj, buf_mixed, 0, idx_k_buf, idx_k_off, M, Q4_INDEXER_DIM, Q4_HIDDEN);
            if (use_sparse) {
                encode_linear(enc, lv.idx_q_proj, buf_mixed, 0, buf_idx_q, 0, M, Q4_INDEXER_HEADS * Q4_INDEXER_DIM, Q4_HIDDEN);
            }
            encode_qsa_mixer_core(enc, lv, M, n_lanes, use_sparse, commit_direct);
            encode_linear(enc, lv.attn_output, buf_mixer_out, 0, buf_branch, 0, M, Q4_HIDDEN, 4096u);
        }

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_hc_mix(enc, lv.hc_ffn_norm, lv.hc_ffn_down_inject, lv.hc_ffn_up,
                      M, true, true, buf_mixed);
        encode_moe_route(enc, lv, M);
    }

    // Second half of layer L: MoE routed + shared expert + optional L=0/39 combine.
    void encode_layer_post_moe(id<MTLComputeCommandEncoder> enc, uint32_t L, uint32_t M,
                               id<MTLBuffer> custom_scratch = nil,
                               uint64_t cg_doff = 0, uint64_t cg_soff = 0,
                               uint64_t cu_doff = 0, uint64_t cu_soff = 0,
                               uint64_t cd_doff = 0, uint64_t cd_soff = 0) {
        const LayerViews &lv = layers[L];
        encode_moe_routed(enc, lv, M, custom_scratch, cg_doff, cg_soff, cu_doff, cu_soff, cd_doff, cd_soff);
        encode_moe_shared(enc, lv, M);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (L == 0u || L == 39u) {
            encode_hc_combine(enc, M);
        }
    }

    // Encode a single full GPU-only layer L (used by both decode_batch and GPU prefill path)
    void encode_layer_gpu(id<MTLComputeCommandEncoder> enc, uint32_t L, uint32_t M,
                          uint32_t n_lanes, uint32_t max_lane_toks,
                          bool use_sparse, bool commit_direct, bool use_raw_ple = false,
                          uint32_t cp_slot_id = 0u, uint32_t cp_offset = 0u) {
        encode_layer_pre_moe(enc, L, M, n_lanes, max_lane_toks, use_sparse, commit_direct,
                             use_raw_ple, cp_slot_id, cp_offset);
        encode_layer_post_moe(enc, L, M);
    }

    // Cold-start forward pass (shared by prefill and decode while full weight_set is not yet wired):
    // - M < 128: expert-selective pass that reads only non-MoE weights + the K active experts per layer.
    // - M >= 128: full layer-order pipelined streaming that incrementally wires weight_set.
    // With an expert memory limit every pass is the expert-selective one: a layer's experts come from its slots when
    // they fit there, and through the scratch buffer when they do not (long prompts, which so leave the slots alone).
    bool run_cold_forward(uint32_t M, uint32_t n_lanes, uint32_t max_lane_toks,
                          bool use_sparse, bool commit_direct,
                          bool use_raw_ple, uint32_t cp_slot_id, uint32_t cp_offset,
                          const std::function<void(id<MTLCommandBuffer>, __strong id<MTLComputeCommandEncoder> &)> &encode_tail,
                          std::string &err) {
        drain_async();
        const auto t_all0 = Clock::now();
        id<MTLBuffer> embd_buf = ensure_cold_embd_buf();
        uint32_t *tok_ids = static_cast<uint32_t *>([buf_token_ids contents]);
        const bool gathered_embd = embd_buf != nil &&
            store.gather_token_embd_rows(tv_token_embd, tok_ids, M,
                                         static_cast<uint8_t *>([embd_buf contents]), [embd_buf length]);
        if (gathered_embd) {
            for (uint32_t i = 0; i < M; ++i) tok_ids[i] = i;
        } else {
            const auto &sp = store.weight_spans()[tv_token_embd->buffer_idx];
            store.weight_map().page_in_range(sp.file_off, sp.len);
        }

        // Long tiles (M >= 128) activate nearly all 256 experts per layer: pipeline 4-layer batches with incremental weight_set wiring!
        if (M >= 128u && expert_slots == 0u) {
            if (!core_full_done.load(std::memory_order_acquire)) {
                if (!core_prefetch_active.load(std::memory_order_acquire) ||
                    !core_prefetch_full.load(std::memory_order_acquire)) {
                    start_core_prefetch(true);
                }
            }
            id<MTLCommandBuffer> last_cb = nil;
            for (uint32_t b_start = 0u; b_start < 40u; ) {
                const uint32_t b_end = (b_start == 0u) ? 0u : std::min(39u, ((b_start / 4u) + 1u) * 4u - 1u);
                if (!core_full_done.load(std::memory_order_acquire)) {
                    wait_core_layer(static_cast<int32_t>(b_end));
                }
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (b_start == 0u) {
                    encode_embed_hc_init(enc, M, gathered_embd ? embd_buf : nil, 0);
                }
                for (uint32_t L = b_start; L <= b_end; ++L) {
                    encode_layer_gpu(enc, L, M, n_lanes, max_lane_toks, use_sparse, commit_direct,
                                     use_raw_ple, cp_slot_id, cp_offset);
                }
                if (b_end == 39u) {
                    if (!core_full_done.load(std::memory_order_acquire)) {
                        wait_core_tail();
                    }
                    encode_tail(cb, enc);
                }
                [enc endEncoding];
                [cb commit];
                last_cb = cb;
                b_start = b_end + 1u;
            }
            [last_cb waitUntilCompleted];
            if ([last_cb status] == MTLCommandBufferStatusError) {
                err = "Metal cold pipelined forward failed: " +
                      std::string([[[last_cb error] localizedDescription] UTF8String]);
                return false;
            }
            if (core_prefetch_full.load(std::memory_order_acquire) &&
                core_prefetch_active.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(core_cv_mu);
                core_cv.wait(lk, [&]() { return !core_prefetch_active.load(std::memory_order_acquire); });
            }
            if (!cold_streaming_mode.load(std::memory_order_acquire)) {
                cold_embd_buf = nil;
            }
            if (profile_enabled) {
                const double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_all0).count();
                fprintf(stderr, "[Q4_COLD_FWD mode=pipelined M=%u] total=%.1fms\n", M, tot_ms);
            }
            return true;
        }

        // Short/medium tiles (M < 128): expert-selective fused 41-CB pass!
        if (!core_tail_ready.load(std::memory_order_acquire) &&
            !core_prefetch_active.load(std::memory_order_acquire)) {
            start_core_prefetch(false);
        }
        uint64_t total_k = 0;
        uint64_t total_read = 0;
        uint64_t total_adv_bytes = 0;
        double io_ms = 0.0;
        double gpu_ms = 0.0;

        wait_core_layer(0);
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_embed_hc_init(enc, M, gathered_embd ? embd_buf : nil, 0);
            encode_layer_pre_moe(enc, 0u, M, n_lanes, max_lane_toks, use_sparse, commit_direct,
                                 use_raw_ple, cp_slot_id, cp_offset);
            [enc endEncoding];
            const auto tg0 = Clock::now();
            [cb commit];
            [cb waitUntilCompleted];
            gpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - tg0).count();
            if ([cb status] == MTLCommandBufferStatusError) {
                err = "Metal cold selective CB0 failed: " +
                      std::string([[[cb error] localizedDescription] UTF8String]);
                return false;
            }
        }

        uint32_t uniq[256];
        uint32_t remap[256];
        uint32_t slots[256];
        const uint32_t n_routes = M * Q4_TOP_K;

        for (uint32_t L = 0; L < 40u; ++L) {
            const LayerViews &lv = layers[L];
            const bool down_is_iq4 = (lv.ffn_down_exps->type == GgmlType::IQ4_SOA32);
            const bool use_soa = (lv.ffn_gate_exps->type == GgmlType::IQ4_SOA32 &&
                                  lv.ffn_up_exps->type == GgmlType::IQ4_SOA32 &&
                                  (lv.ffn_down_exps->type == GgmlType::Q4_SOA32 || down_is_iq4));

            uint32_t *eids = static_cast<uint32_t *>([buf_exp_ids contents]);
            uint8_t seen[256] = {};
            for (uint32_t i = 0; i < n_routes; ++i) {
                const uint32_t e = eids[i];
                if (e < 256u) seen[e] = 1u;
            }
            uint32_t K = 0u;
            for (uint32_t e = 0; e < 256u; ++e) {
                if (seen[e]) {
                    remap[e] = K;
                    uniq[K++] = e;
                }
            }
            total_k += K;

            id<MTLBuffer> use_scratch = nil;
            uint64_t g_doff = 0, g_soff = 0, u_doff = 0, u_soff = 0, d_doff = 0, d_soff = 0;
            const auto tio0 = Clock::now();
            const bool in_slots = expert_slots > 0u && expert_cache.place(L, uniq, K, slots, expert_missing);
            const uint32_t places = in_slots ? expert_slots : K; // experts per plane of the buffer
            id<MTLBuffer> moe_scratch = nil;
            if (use_soa && K > 0u && (in_slots || K <= max_scratch_experts())) {
                moe_scratch = in_slots ? ensure_expert_pool(L) : ensure_cold_moe_scratch(K);
            }
            if (expert_slots > 0u && moe_scratch == nil) {
                err = "no memory for the experts of layer " + std::to_string(L);
                expert_cache.forget_layer(L);
                return false;
            }
            if (moe_scratch != nil) {
                const uint64_t exp_elems = lv.ffn_gate_exps->dims[0] * lv.ffn_gate_exps->dims[1];
                const uint64_t d_sz = exp_elems / 2ULL;
                const uint64_t iq4_s_sz = (exp_elems / 32ULL) * 2ULL;
                g_doff = 0;
                g_soff = g_doff + static_cast<uint64_t>(places) * d_sz;
                u_doff = g_soff + static_cast<uint64_t>(places) * iq4_s_sz;
                u_soff = u_doff + static_cast<uint64_t>(places) * d_sz;
                d_doff = u_soff + static_cast<uint64_t>(places) * iq4_s_sz;
                d_soff = d_doff + static_cast<uint64_t>(places) * d_sz;

                uint32_t read_ids[256];
                uint32_t read_to[256];
                uint32_t n_read = 0u;
                if (in_slots) {
                    for (const uint32_t i : expert_missing) {
                        read_ids[n_read] = uniq[i];
                        read_to[n_read++] = slots[i];
                    }
                    for (uint32_t i = 0; i < K; ++i) remap[uniq[i]] = slots[i];
                } else {
                    for (; n_read < K; ++n_read) {
                        read_ids[n_read] = uniq[n_read];
                        read_to[n_read] = n_read;
                    }
                }
                total_read += n_read;
                if (n_read > 0u) {
                    const uint64_t got = store.gather_moe_experts(
                        lv.ffn_gate_exps, lv.ffn_up_exps, lv.ffn_down_exps,
                        read_ids, n_read, static_cast<uint8_t *>([moe_scratch contents]),
                        g_doff, g_soff, u_doff, u_soff, d_doff, d_soff, read_to);
                    if (got == 0u) {
                        err = "failed to read the experts of layer " + std::to_string(L);
                        if (in_slots) expert_cache.forget_layer(L);
                        return false;
                    }
                    total_adv_bytes += got;
                }
                for (uint32_t i = 0; i < n_routes; ++i) {
                    const uint32_t e = eids[i];
                    if (e < 256u) eids[i] = remap[e];
                }
                use_scratch = moe_scratch;
            } else {
                store.page_in_layer_full(L);
            }
            io_ms += std::chrono::duration<double, std::milli>(Clock::now() - tio0).count();

            if (L + 1u < 40u) {
                wait_core_layer(static_cast<int32_t>(L + 1u));
            } else {
                wait_core_tail();
            }

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_layer_post_moe(enc, L, M, use_scratch, g_doff, g_soff, u_doff, u_soff, d_doff, d_soff);
            if (L + 1u < 40u) {
                encode_layer_pre_moe(enc, L + 1u, M, n_lanes, max_lane_toks, use_sparse, commit_direct,
                                     use_raw_ple, cp_slot_id, cp_offset);
            } else {
                encode_tail(cb, enc);
            }
            [enc endEncoding];
            const auto tg0 = Clock::now();
            [cb commit];
            [cb waitUntilCompleted];
            gpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - tg0).count();
            if ([cb status] == MTLCommandBufferStatusError) {
                err = "Metal cold selective layer CB failed at L=" + std::to_string(L) + ": " +
                      std::string([[[cb error] localizedDescription] UTF8String]);
                return false;
            }
        }

        if (profile_enabled) {
            const double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_all0).count();
            fprintf(stderr, "[Q4_COLD_FWD mode=selective M=%u] total=%.1fms io=%.1fms gpu=%.1fms avg_K=%.1f/256 read=%llu/%llu adv_mb=%.1f\n",
                    M, tot_ms, io_ms, gpu_ms, static_cast<double>(total_k) / 40.0,
                    static_cast<unsigned long long>(total_read), static_cast<unsigned long long>(total_k),
                    static_cast<double>(total_adv_bytes) / 1e6);
        }
        return true;
    }

    // Encode transpose helpers for zero-copy ANE IOSurface <-> Metal
    void encode_to_ane(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src_row,
                       uint32_t ane_slot, uint32_t S, uint32_t channels) {
        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)ane.input_mtl_buffer(ane_slot);
        Q4AneTransposeParams tp{};
        tp.n_tokens = S;
        tp.bucket_s = AnePrefillEngine::kBucketS;
        tp.channels = channels;
        tp.src_stride = channels;
        [enc setComputePipelineState:pso.transpose_row_to_ane_fp16];
        [enc setBuffer:src_row offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof(tp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(tp.bucket_s, channels, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }

    void encode_from_ane(id<MTLComputeCommandEncoder> enc, uint32_t ane_slot,
                         id<MTLBuffer> dst_row, uint32_t S, uint32_t channels,
                         uint32_t src_ch_off = 0, uint32_t dst_stride = 0, uint32_t dst_col_off = 0) {
        id<MTLBuffer> src = (__bridge id<MTLBuffer>)ane.output_mtl_buffer(ane_slot);
        Q4AneTransposeParams tp{};
        tp.n_tokens = S;
        tp.bucket_s = AnePrefillEngine::kBucketS;
        tp.channels = channels;
        tp.dst_stride = dst_stride ? dst_stride : channels;
        tp.dst_col_off = dst_col_off;
        tp.src_ch_off = src_ch_off;
        [enc setComputePipelineState:pso.transpose_ane_fp16_to_row];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst_row offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof(tp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(S, channels, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
};

Qwen4Engine::Qwen4Engine() : impl_(new Impl()) {}
Qwen4Engine::~Qwen4Engine() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

q4_status_t Qwen4Engine::init(const q4_hal_config_t &cfg, q4_model_info_t *info, std::string &err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    @autoreleasepool {
        if (!cfg.gguf_shard1_path || !cfg.metallib_path) {
            err = "q4_hal_create: gguf_shard1_path and metallib_path are required";
            return Q4_ERR_ARG;
        }
        impl_->cfg = cfg;
        impl_->shard1_path = cfg.gguf_shard1_path;
        impl_->shard2_path = cfg.gguf_shard2_path ? cfg.gguf_shard2_path : "";
        impl_->draft_dir_path = cfg.draft_dir_path ? cfg.draft_dir_path : "";
        impl_->metallib_path = cfg.metallib_path;
        impl_->max_kv_pages = cfg.max_kv_pages ? cfg.max_kv_pages : 1024u;
        impl_->max_state_slots = cfg.max_state_slots ? cfg.max_state_slots : 8u;
        impl_->max_score_blocks = impl_->max_kv_pages * Q4_IDX_PAGE_BLOCKS;
        impl_->ane_requested = (cfg.enable_ane != 0u);

        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            err = "MTLCreateSystemDefaultDevice returned nil";
            return Q4_ERR_METAL;
        }
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            err = "Failed to create MTLCommandQueue";
            return Q4_ERR_METAL;
        }

        // Load compiled metallib
        NSError *nserr = nil;
        NSURL *libURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:impl_->metallib_path.c_str()]];
        impl_->library = [impl_->device newLibraryWithURL:libURL error:&nserr];
        if (!impl_->library) {
            err = std::string("Failed to load metallib '") + impl_->metallib_path + "': " +
                  (nserr ? [[nserr localizedDescription] UTF8String] : "unknown");
            return Q4_ERR_IO;
        }

        if (!impl_->load_all_pipelines(err)) {
            return Q4_ERR_METAL;
        }

        // Load GGUF shard 1 (+ mmap shard 2 PLE + optional DFlash2 draft)
        if (!impl_->store.load((__bridge void *)impl_->device, impl_->shard1_path, impl_->shard2_path,
                               impl_->draft_dir_path, cfg.enable_dflash != 0u, err)) {
            return Q4_ERR_IO;
        }
        impl_->weights_loaded = true;

        if (!impl_->resolve_tensor_views(err)) {
            return Q4_ERR_STATE;
        }
        if (!impl_->configure_expert_memory(cfg.expert_memory_bytes, err)) {
            return Q4_ERR_ARG;
        }
        impl_->profile_enabled = (std::getenv("Q4_PROFILE") != nullptr);
        impl_->trace_steps = (std::getenv("Q4_STEP_TRACE") != nullptr);
        impl_->cs2_disabled = (std::getenv("Q4_CS2_DISABLE") != nullptr);
        impl_->cs2_verify = (std::getenv("Q4_CS2_VERIFY") != nullptr);
        if (impl_->profile_enabled) {
            impl_->print_tensor_summary();
        }

        // Optionally initialize Direct ANE Prefill accelerator (non-fatal fallback to GPU on error!)
        if (impl_->ane_requested) {
            std::string ane_err;
            if (impl_->ane.init((__bridge void *)impl_->device, impl_->store, cfg.enable_fp16_ane != 0u, ane_err)) {
                impl_->ane_loaded = impl_->ane.is_ready();
            } else {
                impl_->ane_loaded = false;
                impl_->stat_ane_faults.fetch_add(1, std::memory_order_relaxed);
            }
        }

        // Allocate KV pool & Block-4 indexer pool
        impl_->kv_pool_bytes = 0;
        impl_->kv_pool = impl_->alloc_private(static_cast<uint64_t>(impl_->max_kv_pages) * Q4_KV_PAGE_BYTES,
                                              impl_->kv_pool_bytes, err, "kv_pool");
        if (!impl_->kv_pool) return Q4_ERR_OOM;
        impl_->idx_pool = impl_->alloc_private(static_cast<uint64_t>(impl_->max_kv_pages) * Q4_IDX_PAGE_BYTES,
                                               impl_->kv_pool_bytes, err, "idx_pool");
        if (!impl_->idx_pool) return Q4_ERR_OOM;

        // Allocate per-slot state pools
        impl_->state_pool_bytes = 0;
        const uint64_t slots = impl_->max_state_slots;
        impl_->gdn_conv_state = impl_->alloc_private(slots * Q4_GDN_LAYERS * 3ULL * Q4_GDN_CONV_DIM * 2ULL,
                                                     impl_->state_pool_bytes, err, "gdn_conv_state");
        if (!impl_->gdn_conv_state) return Q4_ERR_OOM;
        impl_->gdn_ssm_state = impl_->alloc_private(slots * Q4_GDN_LAYERS * Q4_GDN_V_HEADS * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * 2ULL,
                                                    impl_->state_pool_bytes, err, "gdn_ssm_state");
        if (!impl_->gdn_ssm_state) return Q4_ERR_OOM;
        impl_->ple_history = impl_->alloc_private(slots * Q4_PLE_HISTORY * Q4_STREAM_WIDTH * 2ULL,
                                                  impl_->state_pool_bytes, err, "ple_history");
        if (!impl_->ple_history) return Q4_ERR_OOM;
        impl_->qsa_pending_k = impl_->alloc_private(slots * Q4_QSA_LAYERS * 3ULL * Q4_INDEXER_DIM * sizeof(float),
                                                    impl_->state_pool_bytes, err, "qsa_pending_k");
        if (!impl_->qsa_pending_k) return Q4_ERR_OOM;

        if (impl_->dflash_ready) {
            const uint64_t ring_bytes = slots * Q4_DFLASH_LAYERS * Q4_DFLASH_WINDOW * Q4_DFLASH_KV_HEADS * Q4_DFLASH_HEAD_DIM * 2ULL;
            impl_->df_ring_k = impl_->alloc_private(ring_bytes, impl_->state_pool_bytes, err, "df_ring_k");
            if (!impl_->df_ring_k) return Q4_ERR_OOM;
            impl_->df_ring_v = impl_->alloc_private(ring_bytes, impl_->state_pool_bytes, err, "df_ring_v");
            if (!impl_->df_ring_v) return Q4_ERR_OOM;
        }
        impl_->slot_df_ctx_len.assign(impl_->max_state_slots, 0u);
        impl_->slot_whole_vocab_until.assign(impl_->max_state_slots, 0u);

        // Zero all private state pools once via blit encoder
        {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit fillBuffer:impl_->gdn_conv_state range:NSMakeRange(0, [impl_->gdn_conv_state length]) value:0];
            [blit fillBuffer:impl_->gdn_ssm_state range:NSMakeRange(0, [impl_->gdn_ssm_state length]) value:0];
            [blit fillBuffer:impl_->ple_history range:NSMakeRange(0, [impl_->ple_history length]) value:0];
            [blit fillBuffer:impl_->qsa_pending_k range:NSMakeRange(0, [impl_->qsa_pending_k length]) value:0];
            if (impl_->df_ring_k) {
                [blit fillBuffer:impl_->df_ring_k range:NSMakeRange(0, [impl_->df_ring_k length]) value:0];
                [blit fillBuffer:impl_->df_ring_v range:NSMakeRange(0, [impl_->df_ring_v length]) value:0];
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Allocate reusable scratch buffers + placement-aliased MTLHeap for kMaxM = 1024!
        impl_->scratch_bytes = 0;
        const uint64_t kM = Impl::kMaxM;
        auto align_up_4k = [](uint64_t v) -> uint64_t { return (v + 4095ULL) & ~4095ULL; };
        #define ALLOC_S(field, bytes)             impl_->field = impl_->alloc_shared((bytes), impl_->scratch_bytes, err, #field);             if (!impl_->field) return Q4_ERR_OOM;
        #define ALLOC_P(field, bytes)             impl_->field = impl_->alloc_private((bytes), impl_->scratch_bytes, err, #field);             if (!impl_->field) return Q4_ERR_OOM;

        // Double-buffered CPU-to-GPU staging slots for async overlap & pre-encoding
        for (uint32_t s = 0; s < 2u; ++s) {
            impl_->stage_slots[s].token_ids = impl_->alloc_shared(kM * sizeof(uint32_t), impl_->scratch_bytes, err, "stage.token_ids");
            if (!impl_->stage_slots[s].token_ids) return Q4_ERR_OOM;
            impl_->stage_slots[s].lanes = impl_->alloc_shared(Q4_MAX_LANES * sizeof(Q4LaneDesc), impl_->scratch_bytes, err, "stage.lanes");
            if (!impl_->stage_slots[s].lanes) return Q4_ERR_OOM;
            impl_->stage_slots[s].page_tables = impl_->alloc_shared(Q4_MAX_LANES * impl_->max_kv_pages * sizeof(uint32_t), impl_->scratch_bytes, err, "stage.page_tables");
            if (!impl_->stage_slots[s].page_tables) return Q4_ERR_OOM;
            impl_->stage_slots[s].ple_fp16 = impl_->alloc_shared(kM * Q4_HIDDEN * sizeof(uint16_t), impl_->scratch_bytes, err, "stage.ple_fp16");
            if (!impl_->stage_slots[s].ple_fp16) return Q4_ERR_OOM;
            impl_->stage_slots[s].ple_raw = impl_->alloc_shared(kM * 16ULL * 72ULL, impl_->scratch_bytes, err, "stage.ple_raw");
            if (!impl_->stage_slots[s].ple_raw) return Q4_ERR_OOM;
        }
        ALLOC_S(buf_lanes_spec_commit, Q4_MAX_LANES * sizeof(Q4LaneDesc));
        impl_->stage_cur = 0;
        impl_->bind_stage_slot(0);

        ALLOC_P(buf_streams, kM * Q4_STREAM_WIDTH * sizeof(float));
        ALLOC_P(buf_hc_norm, kM * Q4_STREAM_WIDTH * sizeof(float));
        ALLOC_P(buf_hc_low, kM * (Q4_HC_RANK + Q4_HC_STREAMS) * sizeof(float));
        ALLOC_P(buf_hc_weights, kM * Q4_HC_STREAMS * sizeof(float));
        ALLOC_P(buf_mixed, kM * Q4_HIDDEN * sizeof(float));
        ALLOC_P(buf_branch, kM * Q4_HIDDEN * sizeof(float));
        ALLOC_P(buf_splitk_part, 16ULL * 8ULL * Q4_HIDDEN * sizeof(float));

        // buf_ple_fp16 and buf_ple_raw are aliased to stage_slots[s].{ple_fp16, ple_raw} (allocated above)
        impl_->ple_bg_queue = dispatch_queue_create("q4.ple.prefetch", DISPATCH_QUEUE_SERIAL);
        impl_->ple_bg_group = dispatch_group_create();
        ALLOC_P(buf_ple_conv_in, kM * Q4_STREAM_WIDTH * sizeof(float));

        ALLOC_P(buf_qsa_split_o, 16ULL * 8ULL * Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * sizeof(float));
        ALLOC_P(buf_qsa_split_ml, 16ULL * 8ULL * Q4_QSA_Q_HEADS * 2ULL * sizeof(float));

        // Speculative verify tapes (only sized for 8 lanes * 9 spec tokens)
        ALLOC_P(buf_gdn_conv_tape, static_cast<uint64_t>(Q4_GDN_LAYERS) * Q4_MAX_LANES * Q4_MAX_SPEC * Q4_GDN_CONV_DIM * sizeof(float));
        ALLOC_P(buf_gdn_ssm_tape,  static_cast<uint64_t>(Q4_GDN_LAYERS) * Q4_MAX_LANES * Q4_GDN_V_HEADS * Q4_MAX_SPEC * 258ULL * sizeof(float));
        ALLOC_P(buf_qsa_idxk_tape, static_cast<uint64_t>(Q4_QSA_LAYERS) * impl_->max_decode_rows * Q4_INDEXER_DIM * sizeof(float));

        // Small MoE metadata buffers (1024 tiles supports M=1024 * top8 = 8192 routes with 2x headroom!)
        ALLOC_P(buf_moe_offsets, 257ULL * sizeof(uint32_t));
        ALLOC_P(buf_moe_active, 256ULL * sizeof(uint32_t));
        ALLOC_P(buf_moe_tiles, 1024ULL * 12ULL);
        ALLOC_P(buf_moe_indirect, 8ULL * sizeof(uint32_t));

        // LM head & sampling scratch
        if (impl_->store.dims().vocab_size > Q4_TOPK_BLOCK * Q4_TOPK_MAX_BLOCKS) {
            err = "Vocabulary of " + std::to_string(impl_->store.dims().vocab_size) + " tokens is over the LM-head limit of 262144";
            return Q4_ERR_ARG;
        }
        ALLOC_P(buf_logits, static_cast<uint64_t>(Q4_MAX_SPEC) * impl_->store.dims().vocab_size * sizeof(float));
        ALLOC_P(buf_argmax_part, static_cast<uint64_t>(Q4_MAX_SPEC) * 4096ULL * sizeof(Q4ArgmaxPair));
        ALLOC_S(buf_argmax_out, static_cast<uint64_t>(Q4_MAX_SPEC) * sizeof(Q4ArgmaxPair));
        ALLOC_S(buf_topk_out, static_cast<uint64_t>(Q4_MAX_SPEC) * 64ULL * sizeof(Q4TopKCandidate));
        ALLOC_P(buf_cs_xh, static_cast<uint64_t>(Q4_MAX_SPEC) * Q4_HIDDEN * sizeof(uint16_t));
        ALLOC_P(buf_cs_xbias, static_cast<uint64_t>(Q4_MAX_SPEC) * (Q4_HIDDEN / 32u) * sizeof(float));
        ALLOC_S(buf_cs_xnorm, static_cast<uint64_t>(Q4_MAX_SPEC) * sizeof(float));
        ALLOC_P(buf_cs_wbar_dot, static_cast<uint64_t>(Q4_MAX_SPEC) * sizeof(float));
        ALLOC_S(buf_cs_tau, static_cast<uint64_t>(Q4_MAX_SPEC) * sizeof(Q4ArgmaxPair));
        ALLOC_S(buf_cs_surv_cnt, static_cast<uint64_t>(Q4_MAX_SPEC) * sizeof(uint32_t));
        ALLOC_P(buf_cs_surv_ids, static_cast<uint64_t>(Q4_MAX_SPEC) * 16384ULL * sizeof(uint32_t));
        ALLOC_S(buf_cs_ref_out, static_cast<uint64_t>(Q4_MAX_SPEC) * sizeof(Q4ArgmaxPair));

        // DFlash2 taps (live layers 20..36 -> end of tile) + tiny 8-row draft scratch
        ALLOC_P(buf_df_taps, kM * 5ULL * Q4_HIDDEN * sizeof(float));
        ALLOC_P(buf_df_x0, Q4_DFLASH_BLOCK * Q4_HIDDEN * sizeof(float));
        ALLOC_P(buf_df_x1, Q4_DFLASH_BLOCK * Q4_HIDDEN * sizeof(float));
        ALLOC_P(buf_df_norm, Q4_DFLASH_BLOCK * Q4_HIDDEN * sizeof(float));
        ALLOC_P(buf_df_dyn, Q4_DFLASH_BLOCK * 512ULL * sizeof(float));
        ALLOC_P(buf_df_conv, Q4_DFLASH_BLOCK * Q4_HIDDEN * sizeof(float));
        ALLOC_P(buf_df_q, Q4_DFLASH_BLOCK * Q4_HIDDEN * sizeof(float));
        ALLOC_P(buf_df_attn, Q4_DFLASH_BLOCK * Q4_HIDDEN * sizeof(float));
        ALLOC_P(buf_df_split_o, static_cast<uint64_t>(Impl::kDraftSplits) * 128ULL * 128ULL * sizeof(float));
        ALLOC_P(buf_df_split_ml, static_cast<uint64_t>(Impl::kDraftSplits) * 128ULL * 2ULL * sizeof(float));
        ALLOC_P(buf_df_proj, Q4_DFLASH_BLOCK * Q4_HIDDEN * sizeof(float));
        ALLOC_P(buf_df_gate, Q4_DFLASH_BLOCK * Q4_DFLASH_FFN * sizeof(float));
        ALLOC_P(buf_df_up, Q4_DFLASH_BLOCK * Q4_DFLASH_FFN * sizeof(float));
        ALLOC_P(buf_df_inter, Q4_DFLASH_BLOCK * Q4_DFLASH_FFN * sizeof(float));
        ALLOC_S(buf_df_select, Q4_DFLASH_BLOCK * 256ULL * sizeof(float));

        // Placement MTLHeap aliasing mutually exclusive phase scratch (PLE || GDN/QSA || MoE || HC-fallback || DFlash-ingest)
        auto plan_off = [&](uint64_t &cursor, uint64_t sz) -> uint64_t {
            MTLSizeAndAlign sa = [impl_->device heapBufferSizeAndAlignWithLength:sz options:MTLResourceStorageModePrivate];
            uint64_t al = std::max<uint64_t>(4096ULL, sa.align);
            uint64_t off = (cursor + al - 1ULL) & ~(al - 1ULL);
            cursor = off + std::max<uint64_t>(sz, sa.size);
            return off;
        };

        // Phase A: PLE
        uint64_t cur_a = 0;
        const uint64_t o_ple_f32   = plan_off(cur_a, kM * Q4_HIDDEN * sizeof(float));
        const uint64_t o_ple_key   = plan_off(cur_a, kM * Q4_STREAM_WIDTH * sizeof(float));
        const uint64_t o_ple_val   = plan_off(cur_a, kM * Q4_HIDDEN * sizeof(float));
        const uint64_t o_ple_gated = plan_off(cur_a, kM * Q4_STREAM_WIDTH * sizeof(float));

        // Phase B: Mixer (GDN & QSA share qkv_gate/qkv_conv/mixer_out; beta_alpha is GDN-only; qsa_*/idx_* are QSA-only)
        uint64_t cur_b = 0;
        const uint64_t o_qkv_gate   = plan_off(cur_b, kM * 12288ULL * sizeof(float));
        const uint64_t o_qkv_conv   = plan_off(cur_b, kM * 8192ULL * sizeof(float));
        const uint64_t o_mixer_out  = plan_off(cur_b, kM * 4096ULL * sizeof(float));
        uint64_t cur_b_gdn = cur_b;
        const uint64_t o_beta_alpha = plan_off(cur_b_gdn, kM * 64ULL * sizeof(float));
        uint64_t cur_b_qsa = cur_b;
        const uint64_t o_qsa_k      = plan_off(cur_b_qsa, kM * 512ULL * sizeof(float));
        const uint64_t o_qsa_v      = plan_off(cur_b_qsa, kM * 512ULL * sizeof(float));
        const uint64_t o_idx_q      = plan_off(cur_b_qsa, kM * 512ULL * sizeof(float));
        const uint64_t o_idx_k      = plan_off(cur_b_qsa, kM * 128ULL * sizeof(float));
        const uint64_t o_idx_sel    = plan_off(cur_b_qsa, kM * Q4_INDEXER_TOP_BLKS * sizeof(uint32_t));
        const uint64_t o_idx_cnt    = plan_off(cur_b_qsa, kM * sizeof(uint32_t));
        const uint64_t o_idx_scores = plan_off(cur_b_qsa, kM * impl_->max_score_blocks * sizeof(float));

        // Phase C: MoE FFN
        uint64_t cur_c = 0;
        const uint64_t o_moe_route_out = plan_off(cur_c, kM * Q4_TOP_K * Q4_HIDDEN * sizeof(float));
        const uint64_t o_moe_inter     = plan_off(cur_c, kM * Q4_TOP_K * Q4_EXPERT_FFN * sizeof(float));
        const uint64_t o_moe_sh_inter  = plan_off(cur_c, kM * Q4_EXPERT_FFN * sizeof(float));
        // buf_exp_ids is allocated as a small shared buffer (32 KiB) so cold selective loading reads active experts with zero blit.
        const uint64_t o_exp_weights   = plan_off(cur_c, kM * Q4_TOP_K * sizeof(float));
        const uint64_t o_shexp_gate    = plan_off(cur_c, kM * sizeof(float));
        const uint64_t o_moe_sorted    = plan_off(cur_c, kM * Q4_TOP_K * 12ULL);

        // Phase D1: HC fallback gate | Phase D2: DFlash2 context ingest
        uint64_t cur_d1 = 0;
        const uint64_t o_hc_gate = plan_off(cur_d1, kM * Q4_STREAM_WIDTH * sizeof(float));
        uint64_t cur_d2 = 0;
        const uint64_t o_df_ctx_proj = plan_off(cur_d2, kM * Q4_HIDDEN * sizeof(float));
        const uint64_t o_df_ctx_hid  = plan_off(cur_d2, kM * Q4_HIDDEN * sizeof(float));
        const uint64_t o_df_k        = plan_off(cur_d2, kM * 256ULL * sizeof(float));
        const uint64_t o_df_v        = plan_off(cur_d2, kM * 256ULL * sizeof(float));

        const uint64_t heap_size = align_up_4k(std::max({cur_a, cur_b_gdn, cur_b_qsa, cur_c, cur_d1, cur_d2}) + 65536ULL);
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypePlacement;
        hd.storageMode = MTLStorageModePrivate;
        hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
        hd.size = heap_size;
        impl_->scratch_heap = [impl_->device newHeapWithDescriptor:hd];
        if (!impl_->scratch_heap) {
            err = "Metal OOM allocating aliased scratch MTLHeap (" + std::to_string(heap_size) + " bytes)";
            return Q4_ERR_OOM;
        }
        impl_->scratch_bytes += heap_size;

        #define ALLOC_H(field, sz, off)             impl_->field = [impl_->scratch_heap newBufferWithLength:(sz) options:MTLResourceStorageModePrivate offset:(off)];             if (!impl_->field) { err = std::string("Metal placement alloc failed for ") + #field; return Q4_ERR_OOM; }

        ALLOC_H(buf_ple_f32, kM * Q4_HIDDEN * sizeof(float), o_ple_f32);
        ALLOC_H(buf_ple_key, kM * Q4_STREAM_WIDTH * sizeof(float), o_ple_key);
        ALLOC_H(buf_ple_val, kM * Q4_HIDDEN * sizeof(float), o_ple_val);
        ALLOC_H(buf_ple_gated, kM * Q4_STREAM_WIDTH * sizeof(float), o_ple_gated);

        ALLOC_H(buf_qkv_gate, kM * 12288ULL * sizeof(float), o_qkv_gate);
        ALLOC_H(buf_qkv_conv, kM * 8192ULL * sizeof(float), o_qkv_conv);
        ALLOC_H(buf_mixer_out, kM * 4096ULL * sizeof(float), o_mixer_out);
        ALLOC_H(buf_beta_alpha, kM * 64ULL * sizeof(float), o_beta_alpha);
        ALLOC_H(buf_qsa_k, kM * 512ULL * sizeof(float), o_qsa_k);
        ALLOC_H(buf_qsa_v, kM * 512ULL * sizeof(float), o_qsa_v);
        ALLOC_H(buf_idx_q, kM * 512ULL * sizeof(float), o_idx_q);
        ALLOC_H(buf_idx_k, kM * 128ULL * sizeof(float), o_idx_k);
        ALLOC_H(buf_idx_sel, kM * Q4_INDEXER_TOP_BLKS * sizeof(uint32_t), o_idx_sel);
        ALLOC_H(buf_idx_cnt, kM * sizeof(uint32_t), o_idx_cnt);
        ALLOC_H(buf_idx_scores, kM * impl_->max_score_blocks * sizeof(float), o_idx_scores);

        ALLOC_H(buf_moe_route_out, kM * Q4_TOP_K * Q4_HIDDEN * sizeof(float), o_moe_route_out);
        ALLOC_H(buf_moe_inter, kM * Q4_TOP_K * Q4_EXPERT_FFN * sizeof(float), o_moe_inter);
        ALLOC_H(buf_moe_sh_inter, kM * Q4_EXPERT_FFN * sizeof(float), o_moe_sh_inter);
        ALLOC_S(buf_exp_ids, kM * Q4_TOP_K * sizeof(uint32_t));
        ALLOC_H(buf_exp_weights, kM * Q4_TOP_K * sizeof(float), o_exp_weights);
        ALLOC_H(buf_shexp_gate, kM * sizeof(float), o_shexp_gate);
        ALLOC_H(buf_moe_sorted, kM * Q4_TOP_K * 12ULL, o_moe_sorted);

        ALLOC_H(buf_hc_gate, kM * Q4_STREAM_WIDTH * sizeof(float), o_hc_gate);
        ALLOC_H(buf_df_ctx_proj, kM * Q4_HIDDEN * sizeof(float), o_df_ctx_proj);
        ALLOC_H(buf_df_ctx_hid, kM * Q4_HIDDEN * sizeof(float), o_df_ctx_hid);
        ALLOC_H(buf_df_k, kM * 256ULL * sizeof(float), o_df_k);
        ALLOC_H(buf_df_v, kM * 256ULL * sizeof(float), o_df_v);
        #undef ALLOC_H
        #undef ALLOC_S
        #undef ALLOC_P

        if (info) {
            std::memset(info, 0, sizeof(*info));
            const ModelDims &d = impl_->store.dims();
            info->vocab_size = d.vocab_size;
            info->hidden_size = d.hidden_size;
            info->num_layers = d.num_layers;
            info->num_qsa_layers = Q4_QSA_LAYERS;
            info->num_gdn_layers = Q4_GDN_LAYERS;
            info->max_context = d.max_context;
            info->max_kv_pages = impl_->max_kv_pages;
            info->max_state_slots = impl_->max_state_slots;
            info->eos_token_id = d.eos_token_id;
            info->pad_token_id = d.pad_token_id;
            info->ane_ready = impl_->ane_loaded ? 1u : 0u;
            info->dflash_ready = impl_->dflash_ready ? 1u : 0u;
            info->weights_bytes = impl_->served_weights_bytes();
            info->kv_pool_bytes = impl_->kv_pool_bytes;
            info->state_pool_bytes = impl_->state_pool_bytes;
            info->ane_weights_bytes = impl_->ane_loaded ? impl_->ane.weight_bytes() : 0ULL;
            info->total_metal_bytes = info->weights_bytes + impl_->kv_pool_bytes +
                                      impl_->state_pool_bytes + impl_->scratch_bytes;
        }
        // Weights fault in on demand unless the caller acquires residency first; optional eager warmup via Q4_EAGER_WARMUP=1.
        if (std::getenv("Q4_EAGER_WARMUP") != nullptr) {
            uint32_t warm_tok = impl_->store.dims().pad_token_id;
            uint32_t warm_page = 0u;
            q4_prefill_req_t wreq{};
            wreq.slot_id = 0u;
            wreq.start_pos = 0u;
            wreq.n_tokens = 1u;
            wreq.tokens = &warm_tok;
            wreq.n_kv_pages = 1u;
            wreq.kv_pages = &warm_page;
            wreq.use_ane = 0u;
            wreq.want_logits = 1u;
            wreq.prev_token_1 = warm_tok;
            wreq.prev_token_2 = warm_tok;
            q4_prefill_out_t wout{};
            std::string werr;
            impl_->mu.unlock();
            (void)prefill(wreq, &wout, werr);
            (void)reset_slot(0u);
            impl_->mu.lock();
            impl_->stat_prefill_tokens.store(0, std::memory_order_relaxed);
        }
        return Q4_OK;
    }
}

void Qwen4Engine::shutdown() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->cs2_verify && impl_->cs2_verify_rows > 0) {
        fprintf(stderr,
                "[Q4_CS2_VERIFY] rows=%llu token_mismatches=%llu logit_bit_mismatches=%llu max_logit_diff=%.2e avg_survivors=%.2f max_survivors=%u\n",
                (unsigned long long)impl_->cs2_verify_rows,
                (unsigned long long)impl_->cs2_verify_mismatches,
                (unsigned long long)impl_->cs2_verify_logit_mismatches,
                impl_->cs2_verify_max_logit_diff,
                double(impl_->cs2_verify_total_surv) / double(impl_->cs2_verify_rows),
                impl_->cs2_verify_max_surv);
    }
    @autoreleasepool {
        impl_->wait_ple_bg();
        impl_->ple_pf_valid = false;
        impl_->clear_residency_sets();
        impl_->ane.unload();
        impl_->store.unload_metal();
        impl_->weights_loaded = false;
        impl_->ane_loaded = false;
    }
}

q4_status_t Qwen4Engine::release_weights(std::string &err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    (void)err;
    @autoreleasepool {
        impl_->wait_ple_bg();
        impl_->ple_pf_valid = false;
        impl_->clear_residency_sets();
        impl_->ane.unload();
        impl_->store.unload_metal();
        impl_->weights_loaded = false;
        impl_->ane_loaded = false;
        impl_->dflash_ready = false;
        return Q4_OK;
    }
}

q4_status_t Qwen4Engine::restore_weights(std::string &err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    @autoreleasepool {
        if (!impl_->device) {
            err = "Engine not initialized";
            return Q4_ERR_STATE;
        }
        impl_->discard_preencoded();
        if (!impl_->weights_loaded) {
            if (!impl_->store.reload_metal((__bridge void *)impl_->device, err)) {
                return Q4_ERR_IO;
            }
            impl_->weights_loaded = true;
            if (!impl_->resolve_tensor_views(err)) {
                return Q4_ERR_STATE;
            }
        }
        if (impl_->ane_requested && !impl_->ane_loaded) {
            std::string ane_err;
            if (impl_->ane.reload(ane_err) ||
                impl_->ane.init((__bridge void *)impl_->device, impl_->store, impl_->cfg.enable_fp16_ane != 0u, ane_err)) {
                impl_->ane_loaded = impl_->ane.is_ready();
            } else {
                impl_->ane_loaded = false;
                impl_->stat_ane_faults.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return Q4_OK;
    }
}

q4_status_t Qwen4Engine::acquire_residency(q4_residency_t *out, std::string &err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    *out = q4_residency_t{};
    if (!impl_->weights_loaded) {
        err = "weights are released";
        return Q4_ERR_STATE;
    }
    @autoreleasepool {
        impl_->discard_preencoded();
        impl_->reap_bg_wire();
        const auto t0 = Clock::now();
        if (!impl_->weight_set) impl_->build_residency_sets();
        // State first: reading weights would otherwise push it into the compressor just before it is needed.
        [impl_->state_set requestResidency];
        if (!impl_->residency_held) {
            const uint64_t mapped = impl_->store.mapped_bytes();
            const uint64_t missing = mapped - std::min(mapped, impl_->store.resident_bytes());
            out->paged_in_bytes = missing;
            if (impl_->expert_slots > 0u ||
                (mapped > 0 && missing > (256ULL << 20) && impl_->store.has_granular_buffers() &&
                 std::getenv("Q4_DISABLE_COLD_STREAM") == nullptr)) {
                // Start prefetching non-MoE layer weights immediately while prefill runs selectively;
                // full weight_set wiring finishes asynchronously after the first token is emitted.
                impl_->cold_streaming_mode.store(true, std::memory_order_release);
                impl_->start_core_prefetch(false);
            } else {
                impl_->ensure_weight_set_complete();
                impl_->cold_streaming_mode.store(false, std::memory_order_release);
                impl_->store.wire((__bridge void *)impl_->device, (__bridge void *)impl_->weight_set);
            }
        }
        impl_->residency_held = impl_->weight_set != nil && impl_->state_set != nil;
        out->elapsed_us = elapsed_us(t0);
        return Q4_OK;
    }
}

q4_status_t Qwen4Engine::keep_residency(uint32_t *held) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->reap_bg_wire();
    int level = 0;
    size_t len = sizeof(level);
    constexpr int kPressureCritical = 4; // DISPATCH_MEMORYPRESSURE_CRITICAL
    if (::sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &len, nullptr, 0) == 0 && level >= kPressureCritical) {
        impl_->unwire();
    }
    if (impl_->residency_held) {
        [impl_->state_set requestResidency];
        if (!impl_->bg_wire_running.load(std::memory_order_acquire) &&
            !impl_->cold_streaming_mode.load(std::memory_order_acquire)) {
            [impl_->weight_set requestResidency];
        } else if (impl_->expert_slots > 0u && !impl_->core_prefetch_active.load(std::memory_order_acquire)) {
            [impl_->core_set requestResidency];
        }
    }
    *held = impl_->residency_held ? 1u : 0u;
    return Q4_OK;
}

q4_status_t Qwen4Engine::drop_residency() {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->unwire();
    return Q4_OK;
}

q4_status_t Qwen4Engine::reset_slot(uint32_t slot_id) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (slot_id >= impl_->max_state_slots) return Q4_ERR_ARG;
    @autoreleasepool {
        impl_->discard_preencoded();
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];

        const uint64_t gdn_conv_stride = static_cast<uint64_t>(Q4_GDN_LAYERS) * 3ULL * Q4_GDN_CONV_DIM * 2ULL;
        const uint64_t gdn_ssm_stride  = static_cast<uint64_t>(Q4_GDN_LAYERS) * Q4_GDN_V_HEADS * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * 2ULL;
        const uint64_t ple_stride      = static_cast<uint64_t>(Q4_PLE_HISTORY) * Q4_STREAM_WIDTH * 2ULL;
        const uint64_t qsa_pend_stride = static_cast<uint64_t>(Q4_QSA_LAYERS) * 3ULL * Q4_INDEXER_DIM * sizeof(float);

        [blit fillBuffer:impl_->gdn_conv_state range:NSMakeRange(slot_id * gdn_conv_stride, gdn_conv_stride) value:0];
        [blit fillBuffer:impl_->gdn_ssm_state  range:NSMakeRange(slot_id * gdn_ssm_stride, gdn_ssm_stride) value:0];
        [blit fillBuffer:impl_->ple_history    range:NSMakeRange(slot_id * ple_stride, ple_stride) value:0];
        [blit fillBuffer:impl_->qsa_pending_k  range:NSMakeRange(slot_id * qsa_pend_stride, qsa_pend_stride) value:0];

        if (impl_->df_ring_k) {
            const uint64_t df_stride = static_cast<uint64_t>(Q4_DFLASH_LAYERS) * Q4_DFLASH_WINDOW * Q4_DFLASH_KV_HEADS * Q4_DFLASH_HEAD_DIM * 2ULL;
            [blit fillBuffer:impl_->df_ring_k range:NSMakeRange(slot_id * df_stride, df_stride) value:0];
            [blit fillBuffer:impl_->df_ring_v range:NSMakeRange(slot_id * df_stride, df_stride) value:0];
        }
        [blit endEncoding];
        [cb commit];
        impl_->last_async_cb = cb;
        impl_->slot_df_ctx_len[slot_id] = 0u;
        impl_->slot_whole_vocab_until[slot_id] = 0u;
        return Q4_OK;
    }
}

q4_status_t Qwen4Engine::copy_slot(uint32_t src_slot, uint32_t dst_slot) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (src_slot >= impl_->max_state_slots || dst_slot >= impl_->max_state_slots) return Q4_ERR_ARG;
    if (src_slot == dst_slot) return Q4_OK;
    @autoreleasepool {
        impl_->discard_preencoded();
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];

        const uint64_t gdn_conv_stride = static_cast<uint64_t>(Q4_GDN_LAYERS) * 3ULL * Q4_GDN_CONV_DIM * 2ULL;
        const uint64_t gdn_ssm_stride  = static_cast<uint64_t>(Q4_GDN_LAYERS) * Q4_GDN_V_HEADS * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * 2ULL;
        const uint64_t ple_stride      = static_cast<uint64_t>(Q4_PLE_HISTORY) * Q4_STREAM_WIDTH * 2ULL;
        const uint64_t qsa_pend_stride = static_cast<uint64_t>(Q4_QSA_LAYERS) * 3ULL * Q4_INDEXER_DIM * sizeof(float);

        [blit copyFromBuffer:impl_->gdn_conv_state sourceOffset:src_slot * gdn_conv_stride
                    toBuffer:impl_->gdn_conv_state destinationOffset:dst_slot * gdn_conv_stride size:gdn_conv_stride];
        [blit copyFromBuffer:impl_->gdn_ssm_state sourceOffset:src_slot * gdn_ssm_stride
                    toBuffer:impl_->gdn_ssm_state destinationOffset:dst_slot * gdn_ssm_stride size:gdn_ssm_stride];
        [blit copyFromBuffer:impl_->ple_history sourceOffset:src_slot * ple_stride
                    toBuffer:impl_->ple_history destinationOffset:dst_slot * ple_stride size:ple_stride];
        [blit copyFromBuffer:impl_->qsa_pending_k sourceOffset:src_slot * qsa_pend_stride
                    toBuffer:impl_->qsa_pending_k destinationOffset:dst_slot * qsa_pend_stride size:qsa_pend_stride];

        if (impl_->df_ring_k) {
            const uint64_t df_stride = static_cast<uint64_t>(Q4_DFLASH_LAYERS) * Q4_DFLASH_WINDOW * Q4_DFLASH_KV_HEADS * Q4_DFLASH_HEAD_DIM * 2ULL;
            [blit copyFromBuffer:impl_->df_ring_k sourceOffset:src_slot * df_stride
                        toBuffer:impl_->df_ring_k destinationOffset:dst_slot * df_stride size:df_stride];
            [blit copyFromBuffer:impl_->df_ring_v sourceOffset:src_slot * df_stride
                        toBuffer:impl_->df_ring_v destinationOffset:dst_slot * df_stride size:df_stride];
        }
        [blit endEncoding];
        [cb commit];
        impl_->last_async_cb = cb;
        impl_->slot_df_ctx_len[dst_slot] = impl_->slot_df_ctx_len[src_slot];
        impl_->slot_whole_vocab_until[dst_slot] = impl_->slot_whole_vocab_until[src_slot];
        return Q4_OK;
    }
}

namespace {

struct PrefixCacheHeader {
    char magic[8];           // "Q4KV0001"
    uint32_t version;        // 1
    uint32_t n_kv_pages;
    uint32_t kv_page_bytes;
    uint32_t idx_page_bytes;
    uint32_t has_dflash;
    uint32_t slot_df_ctx_len;
    uint64_t gdn_conv_bytes;
    uint64_t gdn_ssm_bytes;
    uint64_t ple_bytes;
    uint64_t qsa_pend_bytes;
    uint64_t df_ring_bytes;
    uint64_t reserved;       // pad to 80 bytes (16B aligned for Metal blit)
};
static_assert(sizeof(PrefixCacheHeader) == 80, "PrefixCacheHeader must be 16B aligned");

bool write_all_fd(int fd, const uint8_t *buf, uint64_t len, std::string &err) {
    constexpr uint64_t kChunk = 32ULL << 20;
    uint64_t done = 0;
    while (done < len) {
        size_t req = static_cast<size_t>(std::min<uint64_t>(len - done, kChunk));
        ssize_t n = ::write(fd, buf + done, req);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = "write failed: " + std::string(std::strerror(errno));
            return false;
        }
        done += static_cast<uint64_t>(n);
    }
    return true;
}

bool read_all_fd(int fd, uint8_t *buf, uint64_t len, std::string &err) {
    constexpr uint64_t kChunk = 32ULL << 20;
    uint64_t done = 0;
    while (done < len) {
        size_t req = static_cast<size_t>(std::min<uint64_t>(len - done, kChunk));
        ssize_t n = ::read(fd, buf + done, req);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = "read failed: " + std::string(std::strerror(errno));
            return false;
        }
        if (n == 0) {
            err = "unexpected EOF while reading prefix cache";
            return false;
        }
        done += static_cast<uint64_t>(n);
    }
    return true;
}

} // namespace

q4_status_t Qwen4Engine::save_prefix_cache(uint32_t slot_id, const uint32_t *kv_pages, uint32_t n_kv_pages,
                                           const char *file_path, std::string &err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->discard_preencoded();
    if (!impl_->device || !impl_->queue || !impl_->kv_pool) {
        err = "Engine not initialized";
        return Q4_ERR_STATE;
    }
    if (slot_id >= impl_->max_state_slots || !file_path || file_path[0] == '\0') {
        err = "Invalid save_prefix_cache arguments";
        return Q4_ERR_ARG;
    }
    if (n_kv_pages > 0 && !kv_pages) {
        err = "Null kv_pages with n_kv_pages > 0";
        return Q4_ERR_ARG;
    }
    for (uint32_t i = 0; i < n_kv_pages; ++i) {
        if (kv_pages[i] >= impl_->max_kv_pages) {
            err = "kv_pages[" + std::to_string(i) + "] out of range";
            return Q4_ERR_ARG;
        }
    }

    @autoreleasepool {
        const uint64_t kv_pg_bytes     = Q4_KV_PAGE_BYTES;
        const uint64_t idx_pg_bytes    = Q4_IDX_PAGE_BYTES;
        const uint64_t gdn_conv_bytes  = static_cast<uint64_t>(Q4_GDN_LAYERS) * 3ULL * Q4_GDN_CONV_DIM * 2ULL;
        const uint64_t gdn_ssm_bytes   = static_cast<uint64_t>(Q4_GDN_LAYERS) * Q4_GDN_V_HEADS * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * 2ULL;
        const uint64_t ple_bytes       = static_cast<uint64_t>(Q4_PLE_HISTORY) * Q4_STREAM_WIDTH * 2ULL;
        const uint64_t qsa_pend_bytes  = static_cast<uint64_t>(Q4_QSA_LAYERS) * 3ULL * Q4_INDEXER_DIM * sizeof(float);
        const bool has_dflash          = (impl_->df_ring_k != nil && impl_->df_ring_v != nil);
        const uint64_t df_ring_bytes   = has_dflash
            ? (static_cast<uint64_t>(Q4_DFLASH_LAYERS) * Q4_DFLASH_WINDOW * Q4_DFLASH_KV_HEADS * Q4_DFLASH_HEAD_DIM * 2ULL)
            : 0ULL;

        const uint64_t total_bytes = sizeof(PrefixCacheHeader) +
            static_cast<uint64_t>(n_kv_pages) * (kv_pg_bytes + idx_pg_bytes) +
            gdn_conv_bytes + gdn_ssm_bytes + ple_bytes + qsa_pend_bytes +
            (has_dflash ? (2ULL * df_ring_bytes) : 0ULL);

        id<MTLBuffer> staging = [impl_->device newBufferWithLength:total_bytes options:MTLResourceStorageModeShared];
        if (!staging) {
            err = "Metal OOM allocating prefix cache staging buffer (" + std::to_string(total_bytes) + " bytes)";
            return Q4_ERR_OOM;
        }

        PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "Q4KV0001", 8);
        hdr.version = 1u;
        hdr.n_kv_pages = n_kv_pages;
        hdr.kv_page_bytes = static_cast<uint32_t>(kv_pg_bytes);
        hdr.idx_page_bytes = static_cast<uint32_t>(idx_pg_bytes);
        hdr.has_dflash = has_dflash ? 1u : 0u;
        hdr.slot_df_ctx_len = impl_->slot_df_ctx_len[slot_id];
        hdr.gdn_conv_bytes = gdn_conv_bytes;
        hdr.gdn_ssm_bytes = gdn_ssm_bytes;
        hdr.ple_bytes = ple_bytes;
        hdr.qsa_pend_bytes = qsa_pend_bytes;
        hdr.df_ring_bytes = df_ring_bytes;
        hdr.reserved = 0ULL;
        std::memcpy([staging contents], &hdr, sizeof(hdr));

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        uint64_t off = sizeof(PrefixCacheHeader);

        // Coalesce contiguous page runs for kv_pool
        for (uint32_t i = 0; i < n_kv_pages; ) {
            uint32_t run = 1u;
            while (i + run < n_kv_pages && kv_pages[i + run] == kv_pages[i] + run) ++run;
            const uint64_t sz = static_cast<uint64_t>(run) * kv_pg_bytes;
            [blit copyFromBuffer:impl_->kv_pool sourceOffset:static_cast<uint64_t>(kv_pages[i]) * kv_pg_bytes
                        toBuffer:staging destinationOffset:off size:sz];
            off += sz;
            i += run;
        }
        // Coalesce contiguous page runs for idx_pool
        for (uint32_t i = 0; i < n_kv_pages; ) {
            uint32_t run = 1u;
            while (i + run < n_kv_pages && kv_pages[i + run] == kv_pages[i] + run) ++run;
            const uint64_t sz = static_cast<uint64_t>(run) * idx_pg_bytes;
            [blit copyFromBuffer:impl_->idx_pool sourceOffset:static_cast<uint64_t>(kv_pages[i]) * idx_pg_bytes
                        toBuffer:staging destinationOffset:off size:sz];
            off += sz;
            i += run;
        }

        [blit copyFromBuffer:impl_->gdn_conv_state sourceOffset:slot_id * gdn_conv_bytes
                    toBuffer:staging destinationOffset:off size:gdn_conv_bytes];
        off += gdn_conv_bytes;
        [blit copyFromBuffer:impl_->gdn_ssm_state sourceOffset:slot_id * gdn_ssm_bytes
                    toBuffer:staging destinationOffset:off size:gdn_ssm_bytes];
        off += gdn_ssm_bytes;
        [blit copyFromBuffer:impl_->ple_history sourceOffset:slot_id * ple_bytes
                    toBuffer:staging destinationOffset:off size:ple_bytes];
        off += ple_bytes;
        [blit copyFromBuffer:impl_->qsa_pending_k sourceOffset:slot_id * qsa_pend_bytes
                    toBuffer:staging destinationOffset:off size:qsa_pend_bytes];
        off += qsa_pend_bytes;
        if (has_dflash) {
            [blit copyFromBuffer:impl_->df_ring_k sourceOffset:slot_id * df_ring_bytes
                        toBuffer:staging destinationOffset:off size:df_ring_bytes];
            off += df_ring_bytes;
            [blit copyFromBuffer:impl_->df_ring_v sourceOffset:slot_id * df_ring_bytes
                        toBuffer:staging destinationOffset:off size:df_ring_bytes];
            off += df_ring_bytes;
        }

        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            err = "Metal save_prefix_cache blit failed: " +
                  std::string([[[cb error] localizedDescription] UTF8String]);
            return Q4_ERR_METAL;
        }

        const std::string final_path(file_path);
        const std::string tmp_path = final_path + ".tmp";
        int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            err = "open '" + tmp_path + "' failed: " + std::strerror(errno);
            return Q4_ERR_IO;
        }
        bool ok = write_all_fd(fd, static_cast<const uint8_t *>([staging contents]), total_bytes, err);
        ::close(fd);
        if (!ok) {
            ::unlink(tmp_path.c_str());
            return Q4_ERR_IO;
        }
        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            err = "rename '" + tmp_path + "' -> '" + final_path + "' failed: " + std::strerror(errno);
            ::unlink(tmp_path.c_str());
            return Q4_ERR_IO;
        }
        return Q4_OK;
    }
}

q4_status_t Qwen4Engine::load_prefix_cache(uint32_t slot_id, const uint32_t *kv_pages, uint32_t n_kv_pages,
                                           const char *file_path, std::string &err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->discard_preencoded();
    if (!impl_->device || !impl_->queue || !impl_->kv_pool) {
        err = "Engine not initialized";
        return Q4_ERR_STATE;
    }
    if (slot_id >= impl_->max_state_slots || !file_path || file_path[0] == '\0') {
        err = "Invalid load_prefix_cache arguments";
        return Q4_ERR_ARG;
    }
    if (n_kv_pages > 0 && !kv_pages) {
        err = "Null kv_pages with n_kv_pages > 0";
        return Q4_ERR_ARG;
    }
    for (uint32_t i = 0; i < n_kv_pages; ++i) {
        if (kv_pages[i] >= impl_->max_kv_pages) {
            err = "kv_pages[" + std::to_string(i) + "] out of range";
            return Q4_ERR_ARG;
        }
    }

    @autoreleasepool {
        int fd = ::open(file_path, O_RDONLY);
        if (fd < 0) {
            err = "open '" + std::string(file_path) + "' failed: " + std::strerror(errno);
            return Q4_ERR_IO;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) < sizeof(PrefixCacheHeader)) {
            err = "invalid prefix cache file size for '" + std::string(file_path) + "'";
            ::close(fd);
            return Q4_ERR_IO;
        }
        const uint64_t file_size = static_cast<uint64_t>(st.st_size);

        id<MTLBuffer> staging = [impl_->device newBufferWithLength:file_size options:MTLResourceStorageModeShared];
        if (!staging) {
            ::close(fd);
            err = "Metal OOM allocating prefix cache load staging buffer (" + std::to_string(file_size) + " bytes)";
            return Q4_ERR_OOM;
        }
        bool rd_ok = read_all_fd(fd, static_cast<uint8_t *>([staging contents]), file_size, err);
        ::close(fd);
        if (!rd_ok) return Q4_ERR_IO;

        PrefixCacheHeader hdr{};
        std::memcpy(&hdr, [staging contents], sizeof(hdr));

        const uint64_t kv_pg_bytes     = Q4_KV_PAGE_BYTES;
        const uint64_t idx_pg_bytes    = Q4_IDX_PAGE_BYTES;
        const uint64_t gdn_conv_bytes  = static_cast<uint64_t>(Q4_GDN_LAYERS) * 3ULL * Q4_GDN_CONV_DIM * 2ULL;
        const uint64_t gdn_ssm_bytes   = static_cast<uint64_t>(Q4_GDN_LAYERS) * Q4_GDN_V_HEADS * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * 2ULL;
        const uint64_t ple_bytes       = static_cast<uint64_t>(Q4_PLE_HISTORY) * Q4_STREAM_WIDTH * 2ULL;
        const uint64_t qsa_pend_bytes  = static_cast<uint64_t>(Q4_QSA_LAYERS) * 3ULL * Q4_INDEXER_DIM * sizeof(float);
        const uint64_t exp_df_bytes    = static_cast<uint64_t>(Q4_DFLASH_LAYERS) * Q4_DFLASH_WINDOW * Q4_DFLASH_KV_HEADS * Q4_DFLASH_HEAD_DIM * 2ULL;

        if (std::memcmp(hdr.magic, "Q4KV0001", 8) != 0 ||
            hdr.version != 1u ||
            hdr.n_kv_pages != n_kv_pages ||
            hdr.kv_page_bytes != kv_pg_bytes ||
            hdr.idx_page_bytes != idx_pg_bytes ||
            hdr.gdn_conv_bytes != gdn_conv_bytes ||
            hdr.gdn_ssm_bytes != gdn_ssm_bytes ||
            hdr.ple_bytes != ple_bytes ||
            hdr.qsa_pend_bytes != qsa_pend_bytes ||
            (hdr.has_dflash != 0u && hdr.df_ring_bytes != exp_df_bytes)) {
            err = "prefix cache header validation failed for '" + std::string(file_path) + "'";
            return Q4_ERR_IO;
        }
        const uint64_t expected_size = sizeof(PrefixCacheHeader) +
            static_cast<uint64_t>(n_kv_pages) * (kv_pg_bytes + idx_pg_bytes) +
            gdn_conv_bytes + gdn_ssm_bytes + ple_bytes + qsa_pend_bytes +
            (hdr.has_dflash ? (2ULL * hdr.df_ring_bytes) : 0ULL);
        if (file_size != expected_size) {
            err = "prefix cache file size mismatch: expected " + std::to_string(expected_size) +
                  ", got " + std::to_string(file_size);
            return Q4_ERR_IO;
        }

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        uint64_t off = sizeof(PrefixCacheHeader);

        for (uint32_t i = 0; i < n_kv_pages; ) {
            uint32_t run = 1u;
            while (i + run < n_kv_pages && kv_pages[i + run] == kv_pages[i] + run) ++run;
            const uint64_t sz = static_cast<uint64_t>(run) * kv_pg_bytes;
            [blit copyFromBuffer:staging sourceOffset:off
                        toBuffer:impl_->kv_pool destinationOffset:static_cast<uint64_t>(kv_pages[i]) * kv_pg_bytes size:sz];
            off += sz;
            i += run;
        }
        for (uint32_t i = 0; i < n_kv_pages; ) {
            uint32_t run = 1u;
            while (i + run < n_kv_pages && kv_pages[i + run] == kv_pages[i] + run) ++run;
            const uint64_t sz = static_cast<uint64_t>(run) * idx_pg_bytes;
            [blit copyFromBuffer:staging sourceOffset:off
                        toBuffer:impl_->idx_pool destinationOffset:static_cast<uint64_t>(kv_pages[i]) * idx_pg_bytes size:sz];
            off += sz;
            i += run;
        }

        [blit copyFromBuffer:staging sourceOffset:off
                    toBuffer:impl_->gdn_conv_state destinationOffset:slot_id * gdn_conv_bytes size:gdn_conv_bytes];
        off += gdn_conv_bytes;
        [blit copyFromBuffer:staging sourceOffset:off
                    toBuffer:impl_->gdn_ssm_state destinationOffset:slot_id * gdn_ssm_bytes size:gdn_ssm_bytes];
        off += gdn_ssm_bytes;
        [blit copyFromBuffer:staging sourceOffset:off
                    toBuffer:impl_->ple_history destinationOffset:slot_id * ple_bytes size:ple_bytes];
        off += ple_bytes;
        [blit copyFromBuffer:staging sourceOffset:off
                    toBuffer:impl_->qsa_pending_k destinationOffset:slot_id * qsa_pend_bytes size:qsa_pend_bytes];
        off += qsa_pend_bytes;

        const bool engine_has_dflash = (impl_->df_ring_k != nil && impl_->df_ring_v != nil);
        if (hdr.has_dflash != 0u && engine_has_dflash) {
            [blit copyFromBuffer:staging sourceOffset:off
                        toBuffer:impl_->df_ring_k destinationOffset:slot_id * exp_df_bytes size:exp_df_bytes];
            off += exp_df_bytes;
            [blit copyFromBuffer:staging sourceOffset:off
                        toBuffer:impl_->df_ring_v destinationOffset:slot_id * exp_df_bytes size:exp_df_bytes];
            off += exp_df_bytes;
            impl_->slot_df_ctx_len[slot_id] = hdr.slot_df_ctx_len;
        } else if (engine_has_dflash) {
            [blit fillBuffer:impl_->df_ring_k range:NSMakeRange(slot_id * exp_df_bytes, exp_df_bytes) value:0];
            [blit fillBuffer:impl_->df_ring_v range:NSMakeRange(slot_id * exp_df_bytes, exp_df_bytes) value:0];
            impl_->slot_df_ctx_len[slot_id] = 0u;
        } else {
            impl_->slot_df_ctx_len[slot_id] = 0u;
        }

        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            err = "Metal load_prefix_cache blit failed: " +
                  std::string([[[cb error] localizedDescription] UTF8String]);
            return Q4_ERR_METAL;
        }
        return Q4_OK;
    }
}

q4_status_t Qwen4Engine::prefill(const q4_prefill_req_t &req, q4_prefill_out_t *out, std::string &err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->weights_loaded) {
        err = "Weights are released; call q4_hal_restore_weights first";
        return Q4_ERR_STATE;
    }
    if (!out || !req.tokens || req.n_tokens == 0 || req.slot_id >= impl_->max_state_slots) {
        err = "Invalid prefill request arguments";
        return Q4_ERR_ARG;
    }
    if (req.n_kv_pages > impl_->max_kv_pages || (!req.kv_pages && req.n_kv_pages > 0)) {
        err = "Invalid KV page table in prefill request";
        return Q4_ERR_ARG;
    }
    if (req.checkpoint_offset > 0u &&
        (req.checkpoint_offset >= req.n_tokens || req.checkpoint_slot_id >= impl_->max_state_slots ||
         req.checkpoint_slot_id == req.slot_id)) {
        err = "Invalid inline checkpoint arguments in prefill request";
        return Q4_ERR_ARG;
    }

    @autoreleasepool {
        std::memset(out, 0, sizeof(*out));
        const auto t_total0 = Clock::now();
        uint64_t ane_us_total = 0;
        bool ane_used = false;
        bool ane_faulted = false;

        impl_->discard_preencoded();

        uint32_t prev2 = req.prev_token_2;
        uint32_t prev1 = req.prev_token_1;
        const uint32_t ane_min = impl_->cfg.ane_min_tokens ? impl_->cfg.ane_min_tokens : 64u;
        const bool want_logits = (req.want_logits != 0u);

        uint32_t processed = 0;
        while (processed < req.n_tokens) {
            const uint32_t stage_s = impl_->stage_cur ^ 1u;
            if (!impl_->acquire_stage_slot(stage_s, err)) return Q4_ERR_METAL;
            impl_->stage_cur = stage_s;

            if (req.n_kv_pages > 0) {
                std::memcpy([impl_->buf_page_tables contents], req.kv_pages, req.n_kv_pages * sizeof(uint32_t));
            }

            const bool cold_tile = impl_->cold_streaming_mode.load(std::memory_order_acquire) &&
                                   !impl_->core_full_done.load(std::memory_order_acquire);
            const bool want_ane = !cold_tile && (req.use_ane != 0u) && (req.checkpoint_offset == 0u) &&
                                  impl_->ane_loaded && !ane_faulted &&
                                  ((req.n_tokens - processed) >= ane_min);
            const uint32_t tile_cap = want_ane ? AnePrefillEngine::kBucketS : impl_->max_prefill_tile;
            const uint32_t tile_n = std::min(tile_cap, req.n_tokens - processed);
            const uint32_t tile_pos = req.start_pos + processed;
            const bool is_last_tile = (processed + tile_n == req.n_tokens);
            const bool use_sparse = ((tile_pos + tile_n) > 2048u);
            const uint32_t tile_cp_off =
                (req.checkpoint_offset > processed && req.checkpoint_offset <= processed + tile_n)
                    ? (req.checkpoint_offset - processed)
                    : 0u;
            const uint32_t tile_cp_slot = tile_cp_off ? req.checkpoint_slot_id : 0u;

            // Upload token IDs & lane descriptor
            std::memcpy([impl_->buf_token_ids contents], req.tokens + processed, tile_n * sizeof(uint32_t));
            Q4LaneDesc ld{};
            ld.slot_id = req.slot_id;
            ld.row_offset = 0u;
            ld.n_tokens = tile_n;
            ld.start_pos = tile_pos;
            ld.n_kv_pages = req.n_kv_pages;
            ld.page_offset = 0u;
            ld.accepted = tile_n;
            std::memcpy([impl_->buf_lanes contents], &ld, sizeof(ld));

            const uint32_t tile_prev2 = prev2;
            const uint32_t tile_prev1 = prev1;
            if (tile_n >= 2u) {
                prev2 = req.tokens[processed + tile_n - 2u];
                prev1 = req.tokens[processed + tile_n - 1u];
            } else {
                prev2 = prev1;
                prev1 = req.tokens[processed];
            }

            const bool try_ane = !cold_tile && (req.use_ane != 0u) && (req.checkpoint_offset == 0u) && impl_->ane_loaded && !ane_faulted && (tile_n >= ane_min);
            auto kickoff_next_ple_prefetch = [&]() {
                const uint32_t next_off = processed + tile_n;
                if (next_off < req.n_tokens) {
                    const uint32_t next_n = std::min(impl_->max_prefill_tile, req.n_tokens - next_off);
                    impl_->launch_ple_prefetch(req.tokens + next_off, next_n, prev2, prev1);
                } else if (is_last_tile && req.next_tokens && req.next_n_tokens > 0u) {
                    const uint32_t next_n = std::min(impl_->max_prefill_tile, req.next_n_tokens);
                    impl_->launch_ple_prefetch(req.next_tokens, next_n, prev2, prev1);
                }
            };

            if (!try_ane) {
                impl_->reap_bg_wire();
                const auto t_ple0 = Clock::now();
                // stage_slots[stage_s].ple_raw is idle (acquire_stage_slot waited for any prior CB on stage_s).
                uint8_t *raw_dst = static_cast<uint8_t *>([impl_->buf_ple_raw contents]);
                const bool pf_hit = impl_->consume_ple_prefetch(
                    req.tokens + processed, tile_n, tile_prev2, tile_prev1, raw_dst);

                auto encode_dflash_and_tail = [&](id<MTLCommandBuffer> cb, __strong id<MTLComputeCommandEncoder> &enc) {
                    if (impl_->dflash_ready && tile_cp_off > 0u) {
                        impl_->encode_dflash_context_ingest(enc, req.slot_id, tile_pos, 0u, tile_cp_off);
                        [enc endEncoding];
                        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                        const uint64_t df_stride = static_cast<uint64_t>(Q4_DFLASH_LAYERS) * Q4_DFLASH_WINDOW * Q4_DFLASH_KV_HEADS * Q4_DFLASH_HEAD_DIM * 2ULL;
                        [blit copyFromBuffer:impl_->df_ring_k sourceOffset:req.slot_id * df_stride
                                    toBuffer:impl_->df_ring_k destinationOffset:tile_cp_slot * df_stride size:df_stride];
                        [blit copyFromBuffer:impl_->df_ring_v sourceOffset:req.slot_id * df_stride
                                    toBuffer:impl_->df_ring_v destinationOffset:tile_cp_slot * df_stride size:df_stride];
                        [blit endEncoding];
                        impl_->slot_df_ctx_len[tile_cp_slot] = tile_pos + tile_cp_off;
                        enc = [cb computeCommandEncoder];
                        impl_->encode_dflash_context_ingest(enc, req.slot_id, tile_pos + tile_cp_off, tile_cp_off, tile_n - tile_cp_off);
                    } else if (impl_->dflash_ready) {
                        impl_->encode_dflash_context_ingest(enc, req.slot_id, tile_pos, 0u, tile_n);
                    }
                    if (is_last_tile && want_logits) {
                        impl_->encode_hc_mix(enc, impl_->tv_output_hc_norm, impl_->tv_output_hc_down,
                                             impl_->tv_output_hc_up, tile_n, false, false, impl_->buf_mixed);
                        const bool need_topk = (req.temperature > 0.0f);
                        impl_->encode_lm_head_chunk(enc, impl_->buf_mixed, tile_n - 1u, 1u, need_topk);
                    }
                };

                if (impl_->cold_streaming_mode.load(std::memory_order_acquire) &&
                    !impl_->core_full_done.load(std::memory_order_acquire)) {
                    if (!pf_hit) {
                        impl_->store.gather_ple_raw(req.tokens + processed, tile_n, tile_prev2, tile_prev1, raw_dst);
                    }
                    if (!impl_->run_cold_forward(tile_n, 1u, tile_n, use_sparse, true,
                                                 true, tile_cp_slot, tile_cp_off, encode_dflash_and_tail, err)) {
                        return Q4_ERR_METAL;
                    }
                    kickoff_next_ple_prefetch();
                    if (is_last_tile || impl_->core_full_done.load(std::memory_order_acquire)) {
                        impl_->start_bg_wire();
                    }
                } else {
                    const bool need_profile = (impl_->profile_enabled && !impl_->profiled_prefill && tile_n >= 256u);
                    const bool overlap_l0 = (!pf_hit && !need_profile && !impl_->layers[0].has_ple &&
                                             impl_->ple_bg_queue && impl_->ple_bg_group);
                    double ple_ms = 0.0;
                    id<MTLCommandBuffer> cb_head = nil;
                    id<MTLCommandBuffer> cb_body = nil;
                    const auto t_gpu0 = Clock::now();

                    if (overlap_l0) {
                        // Overlap cold raw PLE reads with Embed + Layer 0 encoding & GPU execution (PLE is only read at Layer 1).
                        GgufStore *store_ptr = &impl_->store;
                        const uint32_t *tptr = req.tokens + processed;
                        dispatch_group_async(impl_->ple_bg_group, impl_->ple_bg_queue, ^{
                            store_ptr->gather_ple_raw(tptr, tile_n, tile_prev2, tile_prev1, raw_dst);
                        });

                        cb_head = [impl_->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc0 = [cb_head computeCommandEncoder];
                        impl_->encode_embed_hc_init(enc0, tile_n);
                        impl_->encode_layer_gpu(enc0, 0u, tile_n, 1u, tile_n, use_sparse, true, true, tile_cp_slot, tile_cp_off);
                        [enc0 endEncoding];
                        [cb_head commit];

                        // Wait for PLE raw gather into stage_slots[stage_s].ple_raw before committing Layer 1..39.
                        impl_->wait_ple_bg();
                        ple_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ple0).count();

                        cb_body = [impl_->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb_body computeCommandEncoder];
                        for (uint32_t L = 1u; L < 40u; ++L) {
                            impl_->encode_layer_gpu(enc, L, tile_n, 1u, tile_n, use_sparse, true, true, tile_cp_slot, tile_cp_off);
                        }
                        encode_dflash_and_tail(cb_body, enc);
                        [enc endEncoding];
                        [cb_body commit];
                    } else {
                        if (!pf_hit) {
                            impl_->store.gather_ple_raw(req.tokens + processed, tile_n, tile_prev2, tile_prev1, raw_dst);
                        }
                        ple_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ple0).count();

                        if (need_profile) {
                            impl_->drain_async();
                            impl_->profiled_prefill = true;
                            char ptag[48];
                            std::snprintf(ptag, sizeof(ptag), "PREFILL_%u_GPU", tile_n);
                            impl_->store.gather_ple_fp16(req.tokens + processed, tile_n, tile_prev2, tile_prev1,
                                                         static_cast<uint16_t *>([impl_->buf_ple_fp16 contents]));
                            impl_->profile_40_layers(ptag, tile_n, 1u, tile_n, use_sparse, true, false, 0, 0);
                        }

                        cb_body = [impl_->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb_body computeCommandEncoder];
                        impl_->encode_embed_hc_init(enc, tile_n);
                        for (uint32_t L = 0u; L < 40u; ++L) {
                            impl_->encode_layer_gpu(enc, L, tile_n, 1u, tile_n, use_sparse, true, true, tile_cp_slot, tile_cp_off);
                        }
                        encode_dflash_and_tail(cb_body, enc);
                        [enc endEncoding];
                        [cb_body commit];
                    }

                    impl_->stage_slots[stage_s].in_flight_head_cb = cb_head;
                    impl_->stage_slots[stage_s].in_flight_cb = cb_body;
                    impl_->last_async_cb = cb_body;
                    kickoff_next_ple_prefetch();

                    const bool must_wait = (is_last_tile && want_logits) || impl_->profile_enabled;
                    if (must_wait) {
                        [cb_body waitUntilCompleted];
                        impl_->stage_slots[stage_s].in_flight_head_cb = nil;
                        impl_->stage_slots[stage_s].in_flight_cb = nil;
                        const double gpu_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_gpu0).count();
                        if (impl_->profile_enabled) {
                            const double hw0 = cb_head ? ([cb_head GPUEndTime] - [cb_head GPUStartTime]) * 1000.0 : 0.0;
                            const double hw1 = ([cb_body GPUEndTime] - [cb_body GPUStartTime]) * 1000.0;
                            fprintf(stderr, "[Q4_PF_TILE] pos=%u n=%u ple=%.2fms (%s) gpu=%.2fms gpu_hw=%.2fms\n",
                                    tile_pos, tile_n, ple_ms, overlap_l0 ? "ovl" : (pf_hit ? "pfhit" : "sync"),
                                    gpu_wall_ms, hw0 + hw1);
                        }
                        if ((cb_head && [cb_head status] == MTLCommandBufferStatusError) ||
                            [cb_body status] == MTLCommandBufferStatusError) {
                            id<MTLCommandBuffer> bad = (cb_head && [cb_head status] == MTLCommandBufferStatusError) ? cb_head : cb_body;
                            err = "Metal prefill command buffer failed: " +
                                  std::string([[[bad error] localizedDescription] UTF8String]);
                            return Q4_ERR_METAL;
                        }
                    }
                }
            } else {
                impl_->drain_async();
                impl_->wait_ple_bg();
                impl_->ple_pf_valid = false;
                impl_->store.gather_ple_fp16(req.tokens + processed, tile_n, tile_prev2, tile_prev1,
                                             static_cast<uint16_t *>([impl_->buf_ple_fp16 contents]));
                // ================================================================
                // Concurrent ANE || GPU Prefill Pipeline (256-token tile)
                // ================================================================
                ane_used = true;

                // TRUE HORIZONTAL ANE || GPU Prefill across ALL 40 layers:
                //   ANE computes uniform 2048->8192 (GDN QKV rows 0..8191, or QSA Q 8192) in 1.96ms/L,
                //   while GPU concurrently computes GDN Z (rows 8192..12287) + beta_alpha, OR QSA K+V+indexer!
                auto encode_pre_layer = [&](id<MTLComputeCommandEncoder> enc, uint32_t L) {
                    const LayerViews &lv = impl_->layers[L];
                    if (lv.has_ple) impl_->encode_ple_layer(enc, lv, tile_n, 1u, tile_n, true);
                    const bool fuse_prev_ffn = (L > 0u && !lv.has_ple);
                    impl_->encode_hc_mix(enc, lv.hc_attn_norm, lv.hc_attn_down_inject, lv.hc_attn_up,
                                         tile_n, fuse_prev_ffn, true, impl_->buf_mixed);
                    if (impl_->dflash_ready && (L == 20u || L == 24u || L == 28u || L == 32u || L == 36u)) {
                        Q4HcParams tp{};
                        tp.M = tile_n; tp.hidden = Q4_HIDDEN;
                        tp.dst_stride = 5u * Q4_HIDDEN; tp.dst_col = ((L - 20u) / 4u) * Q4_HIDDEN;
                        [enc setComputePipelineState:impl_->pso.hc_copy_tap];
                        [enc setBuffer:impl_->buf_mixed offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_df_taps offset:0 atIndex:1];
                        [enc setBytes:&tp length:sizeof(tp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(tile_n, Q4_HIDDEN / 256u, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    impl_->encode_to_ane(enc, impl_->buf_mixed, 0u, tile_n, Q4_HIDDEN);
                };

                // Initial CB: embedding + L0 pre-layer -> ANE in[0]
                {
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    impl_->encode_embed_hc_init(enc, tile_n);
                    encode_pre_layer(enc, 0u);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }

                constexpr uint64_t kGdnZByteOffQ8 = 8192ULL * (Q4_HIDDEN / 32ULL) * 34ULL;

                for (uint32_t L = 0; L < 40u; ++L) {
                    const LayerViews &lv = impl_->layers[L];

                    // 1. Launch ANE horizontal 2048 -> 8192 (GDN QKV or QSA Q) asynchronously!
                    std::string ane_err;
                    bool in_ok = !ane_faulted && impl_->ane.launch_layer_qkv_async(L, 0u, ane_err);
                    if (!ane_faulted) impl_->stat_ane_calls.fetch_add(1, std::memory_order_relaxed);

                    // 2. AT THE EXACT SAME TIME ON GPU (zero dependency on ANE output!):
                    id<MTLCommandBuffer> gpu_par_cb = [impl_->queue commandBuffer];
                    {
                        id<MTLComputeCommandEncoder> enc = [gpu_par_cb computeCommandEncoder];
                        if (!lv.is_qsa) {
                            if (lv.attn_qkv_gate->type == GgmlType::Q5_SOA32 || lv.attn_qkv_gate->type == GgmlType::WHT_Q5_SOA32) {
                                impl_->encode_linear(enc, lv.attn_qkv_gate, impl_->buf_mixed, 0,
                                                     impl_->buf_qkv_gate, 0, tile_n, 4096u, Q4_HIDDEN,
                                                     12288u, 8192u, Q4_HIDDEN, 0u, 0u, 8192ULL);
                            } else if (lv.attn_qkv_gate->type == GgmlType::Q8_0) {
                                impl_->encode_linear(enc, lv.attn_qkv_gate, impl_->buf_mixed, 0,
                                                     impl_->buf_qkv_gate, 0, tile_n, 4096u, Q4_HIDDEN,
                                                     12288u, 8192u, Q4_HIDDEN, 0u, 0u, kGdnZByteOffQ8);
                            }
                            impl_->encode_linear(enc, lv.ssm_beta_alpha, impl_->buf_mixed, 0,
                                                 impl_->buf_beta_alpha, 0, tile_n, 64u, Q4_HIDDEN);
                        } else {
                            impl_->encode_linear(enc, lv.attn_k, impl_->buf_mixed, 0, impl_->buf_qsa_k, 0, tile_n, 512u, Q4_HIDDEN);
                            impl_->encode_linear(enc, lv.attn_v, impl_->buf_mixed, 0, impl_->buf_qsa_v, 0, tile_n, 512u, Q4_HIDDEN);
                            impl_->encode_linear(enc, lv.idx_k_proj, impl_->buf_mixed, 0, impl_->buf_idx_k, 0, tile_n, Q4_INDEXER_DIM, Q4_HIDDEN);
                            if (use_sparse) {
                                impl_->encode_linear(enc, lv.idx_q_proj, impl_->buf_mixed, 0, impl_->buf_idx_q, 0,
                                                     tile_n, Q4_INDEXER_HEADS * Q4_INDEXER_DIM, Q4_HIDDEN);
                            }
                        }
                        [enc endEncoding];
                        [gpu_par_cb commit];
                    }

                    // 3. Synchronize ANE + concurrent GPU CB
                    uint64_t in_us = 0;
                    if (in_ok) {
                        in_ok = impl_->ane.wait_async(0u, &in_us, ane_err);
                        ane_us_total += in_us;
                    }
                    [gpu_par_cb waitUntilCompleted];
                    if (!in_ok && !ane_faulted) {
                        ane_faulted = true;
                        impl_->stat_ane_faults.fetch_add(1, std::memory_order_relaxed);
                    }

                    // 4. ONE merged GPU CB: unpack ANE 8192 -> mixer core + L_out + FFN HC + MoE + next layer prep!
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (!lv.is_qsa) {
                        if (in_ok && (lv.attn_qkv_gate->type == GgmlType::Q5_SOA32 || lv.attn_qkv_gate->type == GgmlType::WHT_Q5_SOA32 || lv.attn_qkv_gate->type == GgmlType::Q8_0)) {
                            impl_->encode_from_ane(enc, 0u, impl_->buf_qkv_gate, tile_n, 8192u, 0u, 12288u, 0u);
                        } else {
                            impl_->encode_linear(enc, lv.attn_qkv_gate, impl_->buf_mixed, 0,
                                                 impl_->buf_qkv_gate, 0, tile_n, 12288u, Q4_HIDDEN);
                        }
                        impl_->encode_gdn_mixer_core(enc, lv, tile_n, 1u, tile_n, true);
                        impl_->encode_linear(enc, lv.ssm_out, impl_->buf_mixer_out, 0,
                                             impl_->buf_branch, 0, tile_n, Q4_HIDDEN, 4096u);
                    } else {
                        if (in_ok) {
                            impl_->encode_from_ane(enc, 0u, impl_->buf_qkv_gate, tile_n, 8192u, 0u, 8192u, 0u);
                        } else {
                            impl_->encode_linear(enc, lv.attn_q, impl_->buf_mixed, 0,
                                                 impl_->buf_qkv_gate, 0, tile_n, 8192u, Q4_HIDDEN);
                        }
                        impl_->encode_qsa_mixer_core(enc, lv, tile_n, 1u, use_sparse, true);
                        impl_->encode_linear(enc, lv.attn_output, impl_->buf_mixer_out, 0,
                                             impl_->buf_branch, 0, tile_n, Q4_HIDDEN, 4096u);
                    }

                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    impl_->encode_hc_mix(enc, lv.hc_ffn_norm, lv.hc_ffn_down_inject, lv.hc_ffn_up,
                                         tile_n, true, true, impl_->buf_mixed);
                    impl_->encode_moe_ffn(enc, lv, tile_n);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    if (L == 0u || L == 39u) impl_->encode_hc_combine(enc, tile_n);

                    if (ane_faulted) {
                        for (uint32_t remL = L + 1u; remL < 40u; ++remL) {
                            impl_->encode_layer_gpu(enc, remL, tile_n, 1u, tile_n, use_sparse, true);
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        break;
                    }
                    if (L + 1u < 40u) {
                        encode_pre_layer(enc, L + 1u);
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }

                // Tile tail: DFlash2 context KV ingest + final LM head on last tile
                if (impl_->dflash_ready || (is_last_tile && want_logits)) {
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (impl_->dflash_ready) {
                        impl_->encode_dflash_context_ingest(enc, req.slot_id, tile_pos, 0u, tile_n);
                    }
                    if (is_last_tile && want_logits) {
                        impl_->encode_hc_mix(enc, impl_->tv_output_hc_norm, impl_->tv_output_hc_down,
                                             impl_->tv_output_hc_up, tile_n, false, false, impl_->buf_mixed);
                        const bool need_topk = (req.temperature > 0.0f);
                        impl_->encode_lm_head_chunk(enc, impl_->buf_mixed, tile_n - 1u, 1u, need_topk);
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
            }

            if (impl_->dflash_ready) {
                impl_->slot_df_ctx_len[req.slot_id] = tile_pos + tile_n;
                for (uint32_t t = tile_n > Impl::kDraftVocabMemory ? tile_n - Impl::kDraftVocabMemory : 0u; t < tile_n; ++t) {
                    impl_->note_token(req.slot_id, req.tokens[tile_pos - req.start_pos + t], tile_pos + t);
                }
            }
            processed += tile_n;
        }

        // Read sampled next token for last row when logits were requested
        float top_logit = 0.0f;
        uint32_t next_tok = 0u;
        if (want_logits) {
            if (req.temperature > 0.0f) {
                const auto *cands = static_cast<const Q4TopKCandidate *>([impl_->buf_topk_out contents]);
                next_tok = sample_from_topk64(cands, req.top_k, req.temperature, req.top_p,
                                              prefill_sample_seed(req), top_logit);
            } else {
                const auto *pr = static_cast<const Q4ArgmaxPair *>([impl_->buf_argmax_out contents]);
                next_tok = pr[0].idx;
                top_logit = pr[0].val;
            }
        }

        const uint64_t total_us = elapsed_us(t_total0);
        out->next_token = next_tok;
        out->ane_used = ane_used ? 1u : 0u;
        out->ane_faulted = ane_faulted ? 1u : 0u;
        out->ane_us = ane_us_total;
        out->gpu_us = (total_us > ane_us_total) ? (total_us - ane_us_total) : total_us;
        out->top_logit = top_logit;

        impl_->stat_prefill_tokens.fetch_add(req.n_tokens, std::memory_order_relaxed);
        return Q4_OK;
    }
}

q4_status_t Qwen4Engine::decode_batch(const q4_decode_lane_t *lanes, uint32_t n_lanes,
                                      q4_decode_out_t *out, std::string &err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->weights_loaded) {
        err = "Weights are released; call q4_hal_restore_weights first";
        return Q4_ERR_STATE;
    }
    if (!lanes || !out || n_lanes == 0 || n_lanes > Q4_MAX_LANES) {
        err = "Invalid decode_batch arguments";
        return Q4_ERR_ARG;
    }

    @autoreleasepool {
        const auto t0 = Clock::now();
        std::memset(out, 0, sizeof(*out));
        out->n_lanes = n_lanes;

        Q4LaneDesc descs[Q4_MAX_LANES];
        GgufStore::PleLaneSpan ple_spans[Q4_MAX_LANES];

        uint32_t total_M = 0u;
        uint32_t pt_cursor = 0u;
        uint32_t max_lane_toks = 1u;
        bool has_spec = false;
        bool use_sparse = false;
        bool next_use_sparse = false;
        bool any_stochastic = false;

        for (uint32_t l = 0; l < n_lanes; ++l) {
            const q4_decode_lane_t &ln = lanes[l];
            if (ln.slot_id >= impl_->max_state_slots || ln.n_tokens == 0 || ln.n_tokens > Q4_MAX_SPEC_TOKENS) {
                err = "Invalid lane slot_id or n_tokens in decode_batch";
                return Q4_ERR_ARG;
            }
            if (ln.n_kv_pages > impl_->max_kv_pages || (!ln.kv_pages && ln.n_kv_pages > 0)) {
                err = "Invalid lane page table in decode_batch";
                return Q4_ERR_ARG;
            }
            descs[l] = Q4LaneDesc{};
            descs[l].slot_id = ln.slot_id;
            descs[l].row_offset = total_M;
            descs[l].n_tokens = ln.n_tokens;
            descs[l].start_pos = ln.pos;
            descs[l].n_kv_pages = ln.n_kv_pages;
            descs[l].page_offset = pt_cursor;
            descs[l].accepted = ln.n_tokens;

            pt_cursor += ln.n_kv_pages;
            if (ln.n_tokens > 1u) has_spec = true;
            if (ln.n_tokens > max_lane_toks) max_lane_toks = ln.n_tokens;
            if ((ln.pos + ln.n_tokens) > 2048u) use_sparse = true;
            if ((ln.pos + ln.n_tokens + 1u) > 2048u) next_use_sparse = true;
            if (ln.temperature > 0.0f) any_stochastic = true;
            total_M += ln.n_tokens;
        }
        if (n_lanes * max_lane_toks > impl_->max_decode_rows) {
            err = "Decode batch speculative tape rows exceed max_decode_rows";
            return Q4_ERR_ARG;
        }

        impl_->reap_bg_wire();
        const bool is_cold_stream = impl_->cold_streaming_mode.load(std::memory_order_acquire) &&
                                    !impl_->core_full_done.load(std::memory_order_acquire);
        const bool residency_stable = !is_cold_stream &&
                                      !impl_->cold_streaming_mode.load(std::memory_order_acquire) &&
                                      !impl_->bg_wire_running.load(std::memory_order_acquire) &&
                                      !impl_->core_prefetch_active.load(std::memory_order_acquire) &&
                                      !impl_->weight_set_partial.load(std::memory_order_acquire);
        const bool commit_direct = !has_spec;
        const bool overlap_l0 = !impl_->layers[0].has_ple;
        const bool can_use_pre = residency_stable && overlap_l0 && total_M <= 8u && !impl_->profile_enabled &&
                                 impl_->pre_dec.valid &&
                                 impl_->pre_dec.total_M == total_M &&
                                 impl_->pre_dec.n_lanes == n_lanes &&
                                 impl_->pre_dec.max_lane_toks == max_lane_toks &&
                                 impl_->pre_dec.use_sparse == use_sparse &&
                                 impl_->pre_dec.commit_direct == commit_direct &&
                                 impl_->pre_dec.any_stochastic == any_stochastic;

        uint32_t stage_s = 0u;
        id<MTLCommandBuffer> cb_head = nil;
        id<MTLCommandBuffer> cb_body = nil;
        std::vector<id<MTLCommandBuffer>> parts; // of the layers before cb_body
        const double trace_t0 = impl_->trace_steps ? uptime_ms() : 0.0;
        if (can_use_pre) {
            stage_s = impl_->pre_dec.stage_idx;
            cb_head = impl_->pre_dec.cb_head;
            cb_body = impl_->pre_dec.cb_body;
            impl_->discard_preencoded();
        } else {
            impl_->discard_preencoded();
            stage_s = impl_->stage_cur ^ 1u;
        }
        if (!impl_->acquire_stage_slot(stage_s, err)) return Q4_ERR_METAL;
        impl_->stage_cur = stage_s;

        uint32_t *tok_dst = static_cast<uint32_t *>([impl_->buf_token_ids contents]);
        uint32_t *pt_dst  = static_cast<uint32_t *>([impl_->buf_page_tables contents]);
        uint16_t *ple_dst = static_cast<uint16_t *>([impl_->buf_ple_fp16 contents]);
        for (uint32_t l = 0; l < n_lanes; ++l) {
            const q4_decode_lane_t &ln = lanes[l];
            std::memcpy(tok_dst + descs[l].row_offset, ln.tokens, ln.n_tokens * sizeof(uint32_t));
            if (ln.n_kv_pages > 0) {
                std::memcpy(pt_dst + descs[l].page_offset, ln.kv_pages, ln.n_kv_pages * sizeof(uint32_t));
            }
            ple_spans[l] = GgufStore::PleLaneSpan{
                ln.tokens, ln.n_tokens, ln.prev_token_2, ln.prev_token_1,
                ple_dst + static_cast<size_t>(descs[l].row_offset) * Q4_HIDDEN
            };
        }
        std::memcpy([impl_->buf_lanes contents], descs, n_lanes * sizeof(Q4LaneDesc));

        if (impl_->profile_enabled && total_M == 1u && !impl_->profiled_m1) {
            impl_->drain_async();
            impl_->store.gather_ple_fp16_batch(ple_spans, n_lanes);
            impl_->profiled_m1 = true;
            impl_->profile_40_layers("DECODE_M1", 1u, 1u, 1u, use_sparse, false, true, 0, 1u);
        } else if (impl_->profile_enabled && total_M == 8u && has_spec && !impl_->profiled_m8) {
            impl_->drain_async();
            impl_->store.gather_ple_fp16_batch(ple_spans, n_lanes);
            impl_->profiled_m8 = true;
            impl_->profile_40_layers("VERIFY_M8", 8u, 1u, 8u, use_sparse, false, true, 0, 8u);
        }
        if (is_cold_stream) {
            impl_->store.gather_ple_fp16_batch(ple_spans, n_lanes);
            const bool fused_df_ingest = (!has_spec && impl_->dflash_ready);
            const auto tail_fn = [&](id<MTLCommandBuffer> /*cb*/, __strong id<MTLComputeCommandEncoder> &enc) {
                impl_->encode_hc_mix(enc, impl_->tv_output_hc_norm, impl_->tv_output_hc_down,
                                     impl_->tv_output_hc_up, total_M, false, false, impl_->buf_mixed);
                if (total_M <= 8u) {
                    impl_->encode_lm_head_chunk(enc, impl_->buf_mixed, 0u, total_M, any_stochastic);
                }
                if (fused_df_ingest) {
                    if (n_lanes > 1u) {
                        impl_->encode_dflash_context_ingest_lanes(enc, n_lanes);
                        for (uint32_t l = 0; l < n_lanes; ++l) {
                            impl_->slot_df_ctx_len[lanes[l].slot_id] = lanes[l].pos + descs[l].n_tokens;
                        }
                    } else {
                        impl_->encode_dflash_context_ingest(enc, lanes[0].slot_id, lanes[0].pos,
                                                            descs[0].row_offset, descs[0].n_tokens);
                        impl_->slot_df_ctx_len[lanes[0].slot_id] = lanes[0].pos + descs[0].n_tokens;
                    }
                }
            };
            if (!impl_->run_cold_forward(total_M, n_lanes, max_lane_toks, use_sparse, commit_direct,
                                         false, 0u, 0u, tail_fn, err)) {
                return Q4_ERR_METAL;
            }
        } else {
            // ====================================================================
            // Overlapped Batched Decode / Speculative Verify:
            //   1. Commit Embed + Layer 0 (pre-encoded when steady-state!)
            //   2. Gather PLE across all lanes in one parallel NVMe batch while GPU runs L0
            //   3. Commit Layers 1..39 + output_hc + LM head (pre-encoded!)
            //   4. Commit non-spec DFlash context ingest asynchronously (no wait!)
            //   5. While GPU runs Layers 1..39, pre-encode the NEXT step's CBs!
            // ====================================================================
            if (can_use_pre) {
                [cb_head commit];
                impl_->store.gather_ple_fp16_batch(ple_spans, n_lanes);
                [cb_body commit];
            } else if (overlap_l0) {
                cb_head = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc0 = [cb_head computeCommandEncoder];
                impl_->encode_embed_hc_init(enc0, total_M);
                impl_->encode_layer_gpu(enc0, 0u, total_M, n_lanes, max_lane_toks, use_sparse, commit_direct);
                [enc0 endEncoding];
                [cb_head commit];

                impl_->store.gather_ple_fp16_batch(ple_spans, n_lanes);

                cb_body = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb_body computeCommandEncoder];
                for (uint32_t L = 1u; L < 40u; ++L) {
                    // Hand the layers over in parts, so that the GPU does not wait for the last one to be encoded.
                    if (L == 2u || (L % 8u) == 0u) {
                        [enc endEncoding];
                        [cb_body commit];
                        parts.push_back(cb_body);
                        cb_body = [impl_->queue commandBuffer];
                        enc = [cb_body computeCommandEncoder];
                    }
                    impl_->encode_layer_gpu(enc, L, total_M, n_lanes, max_lane_toks, use_sparse, commit_direct);
                }
                impl_->encode_hc_mix(enc, impl_->tv_output_hc_norm, impl_->tv_output_hc_down,
                                     impl_->tv_output_hc_up, total_M, false, false, impl_->buf_mixed);
                if (total_M <= 8u) {
                    impl_->encode_lm_head_chunk(enc, impl_->buf_mixed, 0u, total_M, any_stochastic);
                }

                [enc endEncoding];
                [cb_body commit];
            } else {
                impl_->store.gather_ple_fp16_batch(ple_spans, n_lanes);
                cb_body = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb_body computeCommandEncoder];
                impl_->encode_embed_hc_init(enc, total_M);
                for (uint32_t L = 0u; L < 40u; ++L) {
                    impl_->encode_layer_gpu(enc, L, total_M, n_lanes, max_lane_toks, use_sparse, commit_direct);
                }
                impl_->encode_hc_mix(enc, impl_->tv_output_hc_norm, impl_->tv_output_hc_down,
                                     impl_->tv_output_hc_up, total_M, false, false, impl_->buf_mixed);
                if (total_M <= 8u) {
                    impl_->encode_lm_head_chunk(enc, impl_->buf_mixed, 0u, total_M, any_stochastic);
                }
                [enc endEncoding];
                [cb_body commit];
            }

            // Submit non-spec DFlash context ingest asynchronously right after LM head so GPU stays
            // busy while CPU wakes from cb_body, runs scheduler, and commits next step's Layer 0!
            const bool async_df_ingest = (!has_spec && impl_->dflash_ready);
            if (async_df_ingest) {
                id<MTLCommandBuffer> cb_df = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc_df = [cb_df computeCommandEncoder];
                if (n_lanes > 1u) {
                    impl_->encode_dflash_context_ingest_lanes(enc_df, n_lanes);
                    for (uint32_t l = 0; l < n_lanes; ++l) {
                        impl_->slot_df_ctx_len[lanes[l].slot_id] = lanes[l].pos + descs[l].n_tokens;
                    }
                } else {
                    impl_->encode_dflash_context_ingest(enc_df, lanes[0].slot_id, lanes[0].pos,
                                                        descs[0].row_offset, descs[0].n_tokens);
                    impl_->slot_df_ctx_len[lanes[0].slot_id] = lanes[0].pos + descs[0].n_tokens;
                }
                [enc_df endEncoding];
                [cb_df commit];
                impl_->stage_slots[stage_s].in_flight_cb = cb_df;
                impl_->last_async_cb = cb_df;
            } else {
                impl_->stage_slots[stage_s].in_flight_cb = cb_body;
            }

            // While GPU runs Layers 1..39 + LM head, pre-encode the next steady-state decode step
            // referencing the alternate staging slot (without mutating its contents yet).
            if (residency_stable && !has_spec && total_M <= 8u && overlap_l0 && !impl_->profile_enabled) {
                const uint32_t next_s = stage_s ^ 1u;
                impl_->bind_stage_slot(next_s);

                id<MTLCommandBuffer> next_head = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> nenc0 = [next_head computeCommandEncoder];
                impl_->encode_embed_hc_init(nenc0, total_M);
                impl_->encode_layer_gpu(nenc0, 0u, total_M, n_lanes, max_lane_toks, next_use_sparse, true);
                [nenc0 endEncoding];

                id<MTLCommandBuffer> next_body = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> nenc = [next_body computeCommandEncoder];
                for (uint32_t L = 1u; L < 40u; ++L) {
                    impl_->encode_layer_gpu(nenc, L, total_M, n_lanes, max_lane_toks, next_use_sparse, true);
                }
                impl_->encode_hc_mix(nenc, impl_->tv_output_hc_norm, impl_->tv_output_hc_down,
                                     impl_->tv_output_hc_up, total_M, false, false, impl_->buf_mixed);
                impl_->encode_lm_head_chunk(nenc, impl_->buf_mixed, 0u, total_M, any_stochastic);
                [nenc endEncoding];

                impl_->bind_stage_slot(stage_s);
                impl_->pre_dec.valid = true;
                impl_->pre_dec.stage_idx = next_s;
                impl_->pre_dec.total_M = total_M;
                impl_->pre_dec.n_lanes = n_lanes;
                impl_->pre_dec.max_lane_toks = max_lane_toks;
                impl_->pre_dec.use_sparse = next_use_sparse;
                impl_->pre_dec.commit_direct = true;
                impl_->pre_dec.any_stochastic = any_stochastic;
                impl_->pre_dec.cb_head = next_head;
                impl_->pre_dec.cb_body = next_body;
            }

            const double trace_t1 = impl_->trace_steps ? uptime_ms() : 0.0;
            [cb_body waitUntilCompleted];
            if (impl_->trace_steps) {
                const double start = [cb_head GPUStartTime] * 1e3, end = [cb_body GPUEndTime] * 1e3;
                double busy = ([cb_head GPUEndTime] - [cb_head GPUStartTime] + [cb_body GPUEndTime] - [cb_body GPUStartTime]) * 1e3;
                for (id<MTLCommandBuffer> part : parts) busy += ([part GPUEndTime] - [part GPUStartTime]) * 1e3;
                fprintf(stderr, "[step M=%u] gap before %.2f, to GPU start %.2f, encoded %.2f, GPU %.2f (busy %.2f), wake %.2f ms\n",
                        total_M, start - impl_->trace_last_end, start - trace_t0, trace_t1 - trace_t0, end - start, busy,
                        uptime_ms() - end);
                impl_->trace_last_end = end;
            }
            if (!async_df_ingest) {
                impl_->stage_slots[stage_s].in_flight_cb = nil;
            }
            for (id<MTLCommandBuffer> part : parts) {
                if ([part status] != MTLCommandBufferStatusError) continue;
                err = "Metal decode_batch command buffer failed: " +
                      std::string([[[part error] localizedDescription] UTF8String]);
                return Q4_ERR_METAL;
            }
            if ((cb_head && [cb_head status] == MTLCommandBufferStatusError) ||
                [cb_body status] == MTLCommandBufferStatusError) {
                id<MTLCommandBuffer> bad = (cb_head && [cb_head status] == MTLCommandBufferStatusError) ? cb_head : cb_body;
                err = "Metal decode_batch command buffer failed: " +
                      std::string([[[bad error] localizedDescription] UTF8String]);
                return Q4_ERR_METAL;
            }
        }

        // Collect sampled tokens for every row (chunking LM head by 8 if total_M > 8)
        uint32_t sampled_tokens[Q4_MAX_LANES * Q4_MAX_SPEC];
        float sampled_top_logits[Q4_MAX_LANES * Q4_MAX_SPEC];

        // Token for batch row r, whose LM-head result sits at row k of the output buffers.
        const auto collect_row = [&](uint32_t r, uint32_t k) {
            uint32_t owner = 0u;
            for (uint32_t l = 0; l < n_lanes; ++l) {
                if (r >= descs[l].row_offset && r < descs[l].row_offset + descs[l].n_tokens) {
                    owner = l; break;
                }
            }
            const q4_decode_lane_t &ln = lanes[owner];
            if (any_stochastic) {
                const auto *cands = static_cast<const Q4TopKCandidate *>([impl_->buf_topk_out contents]) + k * 64u;
                sampled_tokens[r] = sample_from_topk64(cands, ln.top_k, ln.temperature, ln.top_p,
                                                       decode_sample_seed(ln, r - descs[owner].row_offset),
                                                       sampled_top_logits[r]);
            } else {
                const auto *pr = static_cast<const Q4ArgmaxPair *>([impl_->buf_argmax_out contents]);
                sampled_tokens[r] = pr[k].idx;
                sampled_top_logits[r] = pr[k].val;
            }
        };

        if (total_M <= 8u) {
            if (!any_stochastic && impl_->cs2_verify) {
                impl_->verify_cs2_against_full(impl_->buf_mixed, 0u, total_M);
            }
            for (uint32_t r = 0; r < total_M; ++r) collect_row(r, r);
        } else {
            for (uint32_t r0 = 0; r0 < total_M; r0 += 8u) {
                uint32_t chunk = std::min(8u, total_M - r0);
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                impl_->encode_lm_head_chunk(enc, impl_->buf_mixed, r0, chunk, any_stochastic);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] == MTLCommandBufferStatusError) {
                    err = "Metal decode_batch LM-head command buffer failed: " +
                          std::string([[[cb error] localizedDescription] UTF8String]);
                    return Q4_ERR_METAL;
                }
                for (uint32_t k = 0; k < chunk; ++k) collect_row(r0 + k, k);
            }
        }

        // Exact speculative verification per lane
        uint64_t total_emitted = 0;
        for (uint32_t l = 0; l < n_lanes; ++l) {
            const q4_decode_lane_t &ln = lanes[l];
            q4_decode_lane_out_t &lo = out->lanes[l];
            const uint32_t r0 = descs[l].row_offset;

            if (ln.n_tokens == 1u) {
                lo.accepted_count = 0u;
                lo.emitted_count = 1u;
                lo.emitted_tokens[0] = sampled_tokens[r0];
                lo.top_logit = sampled_top_logits[r0];
                descs[l].accepted = 1u;
            } else {
                uint32_t acc = 0u;
                while (acc < ln.n_tokens - 1u) {
                    if (sampled_tokens[r0 + acc] == ln.tokens[acc + 1u]) {
                        lo.emitted_tokens[acc] = sampled_tokens[r0 + acc];
                        ++acc;
                    } else {
                        break;
                    }
                }
                // Bonus / correction token at index acc
                lo.emitted_tokens[acc] = sampled_tokens[r0 + acc];
                lo.accepted_count = acc;
                lo.emitted_count = acc + 1u;
                lo.top_logit = sampled_top_logits[r0 + acc];
                descs[l].accepted = acc + 1u; // anchor + acc accepted draft tokens are committed!
                impl_->stat_dflash_accepted.fetch_add(acc, std::memory_order_relaxed);
            }
            total_emitted += lo.emitted_count;
            for (uint32_t i = 0; i < lo.emitted_count; ++i) impl_->note_token(ln.slot_id, lo.emitted_tokens[i], ln.pos + 1u + i);
        }

        // Commit exact accepted state for speculative lanes + ingest DFlash2 context KV rings asynchronously!
        if (has_spec) {
            if (impl_->spec_commit_cb) {
                [impl_->spec_commit_cb waitUntilCompleted];
                impl_->spec_commit_cb = nil;
            }
            std::memcpy([impl_->buf_lanes_spec_commit contents], descs, n_lanes * sizeof(Q4LaneDesc));
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            // Every layer's state is its own, so the commits run side by side.
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            // Commit PLE history
            Q4PleParams pp{};
            pp.M = total_M;
            pp.hidden = Q4_HIDDEN;
            pp.streams = Q4_HC_STREAMS;
            pp.taps = Q4_PLE_TAPS;
            pp.dilation = Q4_PLE_DILATION;
            pp.history_len = Q4_PLE_HISTORY;
            pp.n_lanes = n_lanes;
            pp.write_history = 0u; // use lane.accepted
            [enc setComputePipelineState:impl_->pso.ple_commit_history];
            [enc setBuffer:impl_->buf_ple_conv_in offset:0 atIndex:0];
            [enc setBuffer:impl_->ple_history offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_lanes_spec_commit offset:0 atIndex:2];
            [enc setBytes:&pp length:sizeof(pp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_STREAM_WIDTH / 256u, n_lanes, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Commit GDN conv & SSM states for all 30 GDN layers
            for (uint32_t g = 0; g < Q4_GDN_LAYERS; ++g) {
                Q4GdnParams gp{};
                gp.n_lanes = n_lanes;
                gp.layer_gdn_idx = g;
                gp.commit_direct = 0u;
                gp.total_rows = total_M;
                gp.max_spec_rows = max_lane_toks;
                gp.rms_eps = impl_->store.dims().rms_eps;

                const uint64_t conv_tape_off = static_cast<uint64_t>(g) * Q4_MAX_LANES * Q4_MAX_SPEC * Q4_GDN_CONV_DIM * sizeof(float);
                const uint64_t ssm_tape_off  = static_cast<uint64_t>(g) * Q4_MAX_LANES * Q4_GDN_V_HEADS * Q4_MAX_SPEC * 258ULL * sizeof(float);

                [enc setComputePipelineState:impl_->pso.gdn_commit_conv_spec];
                [enc setBuffer:impl_->buf_gdn_conv_tape offset:conv_tape_off atIndex:0];
                [enc setBuffer:impl_->gdn_conv_state offset:0 atIndex:1];
                [enc setBuffer:impl_->buf_lanes_spec_commit offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_CONV_DIM / 256u, n_lanes, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                const bool blocks = impl_->scan_in_blocks(max_lane_toks);
                [enc setComputePipelineState:(blocks ? impl_->pso.gdn_commit_scan_blocks : impl_->pso.gdn_commit_ssm_spec)];
                [enc setBuffer:impl_->buf_gdn_ssm_tape offset:ssm_tape_off atIndex:0];
                [enc setBuffer:impl_->gdn_ssm_state offset:0 atIndex:1];
                [enc setBuffer:impl_->buf_lanes_spec_commit offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                if (blocks) {
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, 4u, n_lanes) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, n_lanes, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                }
            }

            // Commit QSA pending indexer K for all 10 QSA layers (mode = 2)
            uint32_t pool_mode = 2u;
            for (uint32_t L = 0; L < 40u; ++L) {
                const LayerViews &lv = impl_->layers[L];
                if (!lv.is_qsa) continue;
                Q4QsaParams qp{};
                qp.n_lanes = n_lanes;
                qp.qsa_layer_idx = lv.qsa_idx;
                qp.total_rows = total_M;
                qp.rms_eps = impl_->store.dims().rms_eps;
                qp.rope_theta = impl_->store.dims().rope_theta;
                const uint64_t idx_k_off = static_cast<uint64_t>(lv.qsa_idx) * impl_->max_decode_rows * Q4_INDEXER_DIM * sizeof(float);

                [enc setComputePipelineState:impl_->pso.qsa_indexer_pool_blocks];
                [enc setBuffer:impl_->buf_qsa_idxk_tape offset:idx_k_off atIndex:0];
                [enc setBuffer:impl_->tv_buf(lv.idx_k_norm) offset:lv.idx_k_norm->metal_offset atIndex:1];
                [enc setBuffer:impl_->idx_pool offset:0 atIndex:2];
                [enc setBuffer:impl_->qsa_pending_k offset:0 atIndex:3];
                [enc setBuffer:impl_->buf_page_tables offset:0 atIndex:4];
                [enc setBuffer:impl_->buf_lanes_spec_commit offset:0 atIndex:5];
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc setBytes:&pool_mode length:sizeof(pool_mode) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(n_lanes, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            if (impl_->dflash_ready) {
                for (uint32_t l = 0; l < n_lanes; ++l) {
                    impl_->encode_draft_context(enc, lanes[l].slot_id, lanes[l].pos,
                                                descs[l].row_offset, descs[l].accepted);
                    impl_->slot_df_ctx_len[lanes[l].slot_id] = lanes[l].pos + descs[l].accepted;
                }
            }

            [enc endEncoding];
            [cb commit];
            impl_->spec_commit_cb = cb;
            impl_->stage_slots[stage_s].in_flight_cb = cb;
            impl_->last_async_cb = cb;
        }

        if (is_cold_stream) {
            impl_->start_bg_wire();
        }

        out->gpu_us = elapsed_us(t0);
        impl_->stat_decode_tokens.fetch_add(total_emitted, std::memory_order_relaxed);
        return Q4_OK;
    }
}

q4_status_t Qwen4Engine::dflash_draft(uint32_t slot_id, uint32_t last_token, uint32_t pos,
                                      uint32_t block_size, uint32_t *draft_out, uint32_t *n_draft_out,
                                      std::string &err) {
    if (!draft_out || !n_draft_out) {
        err = "Invalid dflash_draft arguments";
        return Q4_ERR_ARG;
    }
    q4_draft_lattice_t lattice;
    const q4_status_t st = draft_lattice(slot_id, last_token, pos, block_size, &lattice, err);
    if (st != Q4_OK) return st;
    // The best candidate at each position after the one chosen before it.
    uint32_t prev = 0u;
    for (uint32_t p = 0; p < lattice.n_positions; ++p) {
        const float *row = lattice.score[p][prev];
        prev = static_cast<uint32_t>(std::max_element(row, row + Q4_DRAFT_CANDIDATES) - row);
        draft_out[p] = lattice.token[p][prev];
    }
    *n_draft_out = lattice.n_positions;
    return Q4_OK;
}

q4_status_t Qwen4Engine::draft_lattice(uint32_t slot_id, uint32_t last_token, uint32_t pos, uint32_t block_size,
                                       q4_draft_lattice_t *out, std::string &err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->weights_loaded || !impl_->dflash_ready) {
        err = "DFlash2 draft model is not ready";
        return Q4_ERR_STATE;
    }
    if (slot_id >= impl_->max_state_slots || !out) {
        err = "Invalid draft_lattice arguments";
        return Q4_ERR_ARG;
    }
    if (block_size < 2u) block_size = 2u;
    if (block_size > Q4_DFLASH_BLOCK) block_size = Q4_DFLASH_BLOCK;

    @autoreleasepool {
        impl_->discard_preencoded();
        impl_->reap_bg_wire();
        if (impl_->cold_streaming_mode.load(std::memory_order_acquire) &&
            !impl_->core_full_done.load(std::memory_order_acquire)) {
            impl_->wait_core_tail();
        }
        const uint32_t stage_s = impl_->stage_cur ^ 1u;
        if (!impl_->acquire_stage_slot(stage_s, err)) return Q4_ERR_METAL;
        impl_->stage_cur = stage_s;
        // Build block tokens: [last_token, mask_token, mask_token, ...]
        uint32_t *toks = static_cast<uint32_t *>([impl_->buf_token_ids contents]);
        toks[0] = last_token;
        const uint32_t mask_id = impl_->store.dflash_cfg().mask_token_id;
        for (uint32_t i = 1u; i < block_size; ++i) toks[i] = mask_id;

        const uint32_t ctx_len = std::min(pos, impl_->slot_df_ctx_len[slot_id]);
        const uint32_t n_prop = block_size - 1u;
        const double trace_t0 = impl_->trace_steps ? uptime_ms() : 0.0;

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Embed draft block tokens via target token_embd (Q5_K or Q8_0) -> buf_df_x0
        id<MTLBuffer> draft_embd = nil;
        if (impl_->cold_streaming_mode.load(std::memory_order_acquire)) {
            id<MTLBuffer> eb = impl_->ensure_cold_embd_buf();
            if (eb && impl_->store.gather_token_embd_rows(
                    impl_->tv_token_embd, toks, block_size,
                    static_cast<uint8_t *>([eb contents]), [eb length])) {
                for (uint32_t i = 0; i < block_size; ++i) toks[i] = i;
                draft_embd = eb;
            } else {
                const auto &sp = impl_->store.weight_spans()[impl_->tv_token_embd->buffer_idx];
                impl_->store.weight_map().page_in_range(sp.file_off, sp.len);
            }
        }
        impl_->encode_embed_f32(enc, impl_->buf_df_x0, block_size, draft_embd, 0);

        Q4DFlashParams dp{};
        dp.slot_id = slot_id;
        dp.n_rows = block_size;
        dp.start_pos = pos;
        dp.context_len = ctx_len;
        dp.hidden = Q4_HIDDEN;
        dp.ffn_dim = Q4_DFLASH_FFN;
        dp.rms_eps = impl_->store.dflash_cfg().rms_eps;
        dp.rope_theta = impl_->store.dflash_cfg().rope_theta;
        dp.attn_scale = 1.0f / std::sqrt(static_cast<float>(Q4_DFLASH_HEAD_DIM));
        dp.weight_is_f32 = 1u;

        const uint32_t conv_elems = block_size * Q4_HIDDEN;
        const uint32_t ffn_elems = block_size * Q4_DFLASH_FFN;

        // 2. Run 5 DFlash2 sliding-window GQA layers
        id<MTLBuffer> x_cur = impl_->buf_df_x0;
        id<MTLBuffer> x_nxt = impl_->buf_df_x1;

        for (uint32_t l = 0; l < Q4_DFLASH_LAYERS; ++l) {
            dp.layer_idx = l;
            const DFlashLayerViews &dl = impl_->df_layers[l];

            // input_layernorm
            [enc setComputePipelineState:impl_->pso.dflash_rmsnorm];
            [enc setBuffer:x_cur offset:0 atIndex:0];
            [enc setBuffer:impl_->df_buf() offset:dl.input_ln->metal_offset atIndex:1];
            [enc setBuffer:impl_->buf_df_norm offset:0 atIndex:2];
            [enc setBytes:&dp length:sizeof(dp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(block_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // attention_conv dynamic kernel projection + prepare stage 0
            impl_->encode_dflash_linear(enc, dl.attn_conv_proj, impl_->buf_df_norm, 0, impl_->buf_df_dyn, 0, block_size);
            dp.stage = 0u;
            [enc setComputePipelineState:impl_->pso.dflash_conv_stage];
            [enc setBuffer:impl_->buf_df_norm offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_df_dyn offset:0 atIndex:1];
            [enc setBuffer:impl_->df_buf() offset:dl.attn_conv_base->metal_offset atIndex:2];
            [enc setBuffer:x_cur offset:0 atIndex:3];
            [enc setBuffer:impl_->buf_df_conv offset:0 atIndex:4];
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(conv_elems, 256u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Q, K, V projections
            impl_->encode_dflash_linear(enc, dl.q_proj, impl_->buf_df_conv, 0, impl_->buf_df_q, 0, block_size);
            impl_->encode_dflash_linear(enc, dl.k_proj, impl_->buf_df_conv, 0, impl_->buf_df_k, 0, block_size);
            impl_->encode_dflash_linear(enc, dl.v_proj, impl_->buf_df_conv, 0, impl_->buf_df_v, 0, block_size);

            // Q/K norm + full NeoX RoPE (64 pairs)
            [enc setComputePipelineState:impl_->pso.dflash_qkv_prepare];
            [enc setBuffer:impl_->buf_df_q offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_df_k offset:0 atIndex:1];
            [enc setBuffer:impl_->df_buf() offset:dl.q_norm->metal_offset atIndex:2];
            [enc setBuffer:impl_->df_buf() offset:dl.k_norm->metal_offset atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(18, block_size, 1)
                threadsPerThreadgroup:MTLSizeMake(Q4_DFLASH_HEAD_DIM, 1, 1)];

            // Causal sliding-window attention over the context ring and the block
            const uint32_t window_tokens = std::min(ctx_len, Q4_DFLASH_WINDOW - 1u) + block_size;
            const uint32_t splits = std::min(impl_->draft_splits, div_ceil(window_tokens, 32u));
            [enc setComputePipelineState:impl_->pso.draft_attention_split];
            [enc setBuffer:impl_->buf_df_q offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_df_k offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_df_v offset:0 atIndex:2];
            [enc setBuffer:impl_->df_ring_k offset:0 atIndex:3];
            [enc setBuffer:impl_->df_ring_v offset:0 atIndex:4];
            [enc setBuffer:impl_->buf_df_split_o offset:0 atIndex:5];
            [enc setBuffer:impl_->buf_df_split_ml offset:0 atIndex:6];
            [enc setBytes:&dp length:sizeof(dp) atIndex:7];
            [enc setBytes:&splits length:sizeof(splits) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(4, splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:impl_->pso.draft_attention_reduce];
            [enc setBuffer:impl_->buf_df_split_o offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_df_split_ml offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_df_attn offset:0 atIndex:2];
            [enc setBytes:&splits length:sizeof(splits) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_DFLASH_Q_HEADS, block_size, 1)
                threadsPerThreadgroup:MTLSizeMake(Q4_DFLASH_HEAD_DIM, 1, 1)];

            // o_proj + attention_conv finish stage 1 + residual -> x_nxt
            impl_->encode_dflash_linear(enc, dl.o_proj, impl_->buf_df_attn, 0, impl_->buf_df_proj, 0, block_size);
            dp.stage = 1u;
            [enc setComputePipelineState:impl_->pso.dflash_conv_stage];
            [enc setBuffer:impl_->buf_df_proj offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_df_dyn offset:0 atIndex:1];
            [enc setBuffer:impl_->df_buf() offset:dl.attn_conv_base->metal_offset atIndex:2];
            [enc setBuffer:x_cur offset:0 atIndex:3];
            [enc setBuffer:x_nxt offset:0 atIndex:4];
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(conv_elems, 256u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // post_attention_layernorm
            [enc setComputePipelineState:impl_->pso.dflash_rmsnorm];
            [enc setBuffer:x_nxt offset:0 atIndex:0];
            [enc setBuffer:impl_->df_buf() offset:dl.post_attn_ln->metal_offset atIndex:1];
            [enc setBuffer:impl_->buf_df_norm offset:0 atIndex:2];
            [enc setBytes:&dp length:sizeof(dp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(block_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // mlp_conv dynamic projection + prepare stage 0
            impl_->encode_dflash_linear(enc, dl.mlp_conv_proj, impl_->buf_df_norm, 0, impl_->buf_df_dyn, 0, block_size);
            dp.stage = 0u;
            [enc setComputePipelineState:impl_->pso.dflash_conv_stage];
            [enc setBuffer:impl_->buf_df_norm offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_df_dyn offset:0 atIndex:1];
            [enc setBuffer:impl_->df_buf() offset:dl.mlp_conv_base->metal_offset atIndex:2];
            [enc setBuffer:x_nxt offset:0 atIndex:3];
            [enc setBuffer:impl_->buf_df_conv offset:0 atIndex:4];
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(conv_elems, 256u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Fused SwiGLU MLP (gate + up + silu*up in ONE kernel!)
            if (dl.gate_proj->is_q8 && dl.up_proj->is_q8 && block_size <= 8u) {
                Q4MoeParams dmp{};
                dmp.M = block_size;
                dmp.hidden = Q4_HIDDEN;
                dmp.ffn_dim = Q4_DFLASH_FFN;
                [enc setComputePipelineState:impl_->pso.moe_shared_gate_up_q8_0[m_bucket_idx(block_size)]];
                [enc setBuffer:impl_->df_buf() offset:dl.gate_proj->metal_offset atIndex:0];
                [enc setBuffer:impl_->df_buf() offset:dl.up_proj->metal_offset atIndex:1];
                [enc setBuffer:impl_->buf_df_conv offset:0 atIndex:2];
                [enc setBuffer:impl_->buf_df_inter offset:0 atIndex:3];
                [enc setBytes:&dmp length:sizeof(dmp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(Q4_DFLASH_FFN, 4u), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                impl_->encode_dflash_linear(enc, dl.gate_proj, impl_->buf_df_conv, 0, impl_->buf_df_gate, 0, block_size);
                impl_->encode_dflash_linear(enc, dl.up_proj, impl_->buf_df_conv, 0, impl_->buf_df_up, 0, block_size);

                [enc setComputePipelineState:impl_->pso.dflash_swiglu];
                [enc setBuffer:impl_->buf_df_gate offset:0 atIndex:0];
                [enc setBuffer:impl_->buf_df_up offset:0 atIndex:1];
                [enc setBuffer:impl_->buf_df_inter offset:0 atIndex:2];
                [enc setBytes:&ffn_elems length:sizeof(ffn_elems) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(div_ceil(ffn_elems, 256u), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            impl_->encode_dflash_linear(enc, dl.down_proj, impl_->buf_df_inter, 0, impl_->buf_df_proj, 0, block_size);

            // mlp_conv finish stage 1 + residual -> x_cur (ready for next layer!)
            dp.stage = 1u;
            [enc setComputePipelineState:impl_->pso.dflash_conv_stage];
            [enc setBuffer:impl_->buf_df_proj offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_df_dyn offset:0 atIndex:1];
            [enc setBuffer:impl_->df_buf() offset:dl.mlp_conv_base->metal_offset atIndex:2];
            [enc setBuffer:x_nxt offset:0 atIndex:3];
            [enc setBuffer:x_cur offset:0 atIndex:4];
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(div_ceil(conv_elems, 256u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 3. Final norm + target LM head on proposal rows 1 .. block_size-1: the best candidates and what their scores need
        [enc setComputePipelineState:impl_->pso.dflash_rmsnorm];
        [enc setBuffer:x_cur offset:0 atIndex:0];
        [enc setBuffer:impl_->df_buf() offset:impl_->df_final_norm->metal_offset atIndex:1];
        [enc setBuffer:impl_->buf_df_norm offset:0 atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(block_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const bool whole_vocab = pos < impl_->slot_whole_vocab_until[slot_id];
        impl_->encode_draft_head(enc, impl_->buf_df_norm, 1u, n_prop, whole_vocab ? UINT32_MAX : Impl::kDraftVocab);
        impl_->encode_dflash_linear(enc, impl_->df_select_hidden, impl_->buf_df_norm, Q4_HIDDEN * sizeof(float),
                                    impl_->buf_df_select, 0, n_prop);

        [enc endEncoding];
        [cb commit];
        const double trace_t1 = impl_->trace_steps ? uptime_ms() : 0.0;
        [cb waitUntilCompleted];
        if (impl_->trace_steps) {
            const double start = [cb GPUStartTime] * 1e3, end = [cb GPUEndTime] * 1e3;
            double commit_ms = 0.0;
            if (impl_->spec_commit_cb) commit_ms = ([impl_->spec_commit_cb GPUEndTime] - [impl_->spec_commit_cb GPUStartTime]) * 1e3;
            fprintf(stderr, "[draft %u] gap before %.2f (state commit in it %.2f), encoded %.2f, GPU %.2f, wake %.2f ms\n", block_size,
                    start - impl_->trace_last_end, commit_ms, trace_t1 - trace_t0, end - start, uptime_ms() - end);
            impl_->trace_last_end = end;
        }
        if ([cb status] == MTLCommandBufferStatusError) {
            err = "Metal dflash_draft command buffer failed: " +
                  std::string([[[cb error] localizedDescription] UTF8String]);
            return Q4_ERR_METAL;
        }

        if (impl_->profile_enabled && !impl_->profiled_draft) {
            impl_->profiled_draft = true;
            fprintf(stderr, "[Q4_PROFILE DFLASH_DRAFT block=%u] GPU=%.2fms\n",
                    block_size, ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0);
        }
        impl_->score_candidates(last_token, n_prop, *out);
        impl_->stat_dflash_drafts.fetch_add(n_prop, std::memory_order_relaxed);
        return Q4_OK;
    }
}

q4_status_t Qwen4Engine::stats(q4_hal_stats_t *out) const {
    if (!out) return Q4_ERR_ARG;
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::memset(out, 0, sizeof(*out));
    out->metal_allocated_bytes = impl_->device ? [impl_->device currentAllocatedSize] : 0ULL;
    out->metal_recommended_bytes = impl_->device ? [impl_->device recommendedMaxWorkingSetSize] : 0ULL;
    out->ane_calls = impl_->stat_ane_calls.load(std::memory_order_relaxed);
    out->ane_faults = impl_->stat_ane_faults.load(std::memory_order_relaxed);
    out->prefill_tokens_total = impl_->stat_prefill_tokens.load(std::memory_order_relaxed);
    out->decode_tokens_total = impl_->stat_decode_tokens.load(std::memory_order_relaxed);
    out->dflash_drafts_total = impl_->stat_dflash_drafts.load(std::memory_order_relaxed);
    out->dflash_accepted_total = impl_->stat_dflash_accepted.load(std::memory_order_relaxed);
    out->weights_loaded = impl_->weights_loaded ? 1u : 0u;
    out->ane_loaded = impl_->ane_loaded ? 1u : 0u;
    out->residency_held = impl_->residency_held ? 1u : 0u;
    out->weights_mapped_bytes = impl_->store.mapped_bytes();
    out->weights_resident_bytes = (impl_->residency_held && !impl_->cold_streaming_mode.load(std::memory_order_acquire))
                                      ? out->weights_mapped_bytes
                                      : impl_->store.resident_bytes();
    return Q4_OK;
}

} // namespace q4hal
