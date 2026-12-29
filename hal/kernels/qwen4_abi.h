#ifndef QWEN4_ABI_H
#define QWEN4_ABI_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define Q4_ALIGN(n)
#else
#include <stdint.h>
#define Q4_ALIGN(n)
#endif

// Quantization type IDs matching gguf_loader.hpp GgmlType
#define Q4_GGML_F32     0u
#define Q4_GGML_F16     1u
#define Q4_GGML_Q8_0    8u
#define Q4_GGML_Q4_K    12u
#define Q4_GGML_Q5_K    13u
#define Q4_GGML_Q6_K    14u
#define Q4_GGML_IQ4_NL  20u
#define Q4_GGML_IQ4_XS  23u
#define Q4_GGML_BF16    30u
#define Q4_GGML_IQ4_SOA32 101u
#define Q4_GGML_Q4_SOA32  102u
#define Q4_GGML_Q5_SOA32      103u
#define Q4_GGML_Q6_SOA32      104u
#define Q4_GGML_WHT_Q5_SOA32  105u
#define Q4_GGML_WHT_CS2_SOA32 106u

#define Q4_MAX_LANES          8u
#define Q4_MAX_SPEC           9u
#define Q4_KV_PAGE_TOKS       32u
#define Q4_QSA_LAYERS         10u
#define Q4_GDN_LAYERS         30u
#define Q4_QSA_KV_HEADS       2u
#define Q4_QSA_Q_HEADS        16u
#define Q4_QSA_HEAD_DIM       256u
#define Q4_GDN_K_HEADS        16u
#define Q4_GDN_V_HEADS        32u
#define Q4_GDN_HEAD_DIM       128u
#define Q4_GDN_CONV_DIM       8192u
#define Q4_GDN_CONV_K         4u
#define Q4_HC_STREAMS         4u
#define Q4_HC_RANK            256u
#define Q4_HIDDEN             2048u
#define Q4_STREAM_WIDTH       8192u
#define Q4_EXPERTS            256u
#define Q4_TOP_K              8u
#define Q4_EXPERT_FFN         512u
#define Q4_INDEXER_HEADS      4u
#define Q4_INDEXER_DIM        128u
#define Q4_INDEXER_BLK_TOKS   4u
#define Q4_INDEXER_TOP_BLKS   512u
#define Q4_PLE_TAPS           4u
#define Q4_PLE_DILATION       3u
#define Q4_PLE_HISTORY        9u
#define Q4_DFLASH_LAYERS      5u
#define Q4_DFLASH_WINDOW      2048u
#define Q4_DFLASH_Q_HEADS     16u
#define Q4_DFLASH_KV_HEADS    2u
#define Q4_DFLASH_HEAD_DIM    128u
#define Q4_DFLASH_FFN         6144u
#define Q4_DFLASH_BLOCK       8u

// NVFP4 per-token KV storage sizes (16 elems/block -> 8 code bytes + 1 E4M3 scale byte = 9 bytes/16 elems)
// For head_dim=256: 16 blocks -> 128 code bytes + 16 scale bytes = 144 bytes per vector
#define Q4_NVFP4_CODE_BYTES   128u
#define Q4_NVFP4_SCALE_BYTES  16u
#define Q4_NVFP4_VEC_BYTES    144u
// Per token per QSA layer (2 KV heads * (K + V)): 2 * 2 * 144 = 576 bytes
#define Q4_KV_TOK_LAYER_BYTES 576u
// Per page (32 tokens * 10 QSA layers * 576): 184320 bytes
#define Q4_KV_PAGE_BYTES      (Q4_KV_PAGE_TOKS * Q4_QSA_LAYERS * Q4_KV_TOK_LAYER_BYTES)

// Per page block-4 indexer K storage: (32/4)=8 blocks * 10 QSA layers * 128 * 2B(bf16) = 20480 bytes
#define Q4_IDX_PAGE_BLOCKS    8u
#define Q4_IDX_PAGE_BYTES     (Q4_IDX_PAGE_BLOCKS * Q4_QSA_LAYERS * Q4_INDEXER_DIM * 2u)

struct Q4MatmulParams {
    uint32_t M;          // number of rows (tokens)
    uint32_t N;          // output dim (weight rows)
    uint32_t K;          // input dim (weight cols)
    uint32_t row_stride; // output row stride (usually N, or larger when writing a slice)
    uint32_t col_offset; // output column offset
    uint32_t in_stride;  // input row stride (usually K)
    uint32_t in_offset;  // input column offset
    uint32_t add_to_out; // 0 = overwrite, 1 = accumulate into out
};

struct Q4ArgmaxPair {
    float val;
    uint32_t idx;
};

// logits_topk64 works on blocks of 64 tokens and handles at most 4096 * 64 = 262144 tokens
#define Q4_TOPK_BLOCK         64u
#define Q4_TOPK_MAX_BLOCKS    4096u

struct Q4TopKCandidate {
    float logit;
    uint32_t token_id;
};

struct Q4HcParams {
    uint32_t M;
    uint32_t hidden;
    uint32_t streams;
    uint32_t rank;
    uint32_t combines;      // 1 = combine branch with prev weights before norm
    uint32_t inject;        // 1 = compute new inject weights from Q8_0 rows [rank..rank+streams-1]
    uint32_t dst_stride;    // for stream_mean / copy_tap
    uint32_t dst_col;       // for stream_mean / copy_tap
    float rms_eps;
    uint32_t pad0;
};

struct Q4PleParams {
    uint32_t M;
    uint32_t hidden;
    uint32_t streams;
    uint32_t taps;
    uint32_t dilation;
    uint32_t history_len;
    uint32_t n_lanes;
    uint32_t write_history; // 1 = directly update slot history (prefill / B=1); 0 = defer to commit
    float rms_eps;
    uint32_t cp_slot_id;    // inline checkpoint destination slot (when cp_offset > 0)
    uint32_t cp_offset;     // snapshot history after cp_offset tokens (0 = disabled)
    uint32_t pad0;
};

struct Q4LaneDesc {
    uint32_t slot_id;
    uint32_t row_offset;   // start row in flat M batch
    uint32_t n_tokens;     // number of tokens for this lane (1..9 in decode, up to tile size in prefill)
    uint32_t start_pos;    // sequence position of row_offset
    uint32_t n_kv_pages;   // number of pages in page_table
    uint32_t page_offset;  // offset into flat page_table_ids buffer
    uint32_t accepted;     // used on commit: exact number of committed tokens (1..n_tokens)
    uint32_t pad0;
};

struct Q4AneTransposeParams {
    uint32_t n_tokens;     // actual tokens S <= 256
    uint32_t bucket_s;     // 256
    uint32_t channels;     // K or N
    uint32_t src_stride;
    uint32_t dst_stride;
    uint32_t dst_col_off;
    uint32_t src_ch_off;   // channel offset in ANE output buffer (for QSA Q|K|V split)
    uint32_t pad1;
};

struct Q4GdnParams {
    uint32_t n_lanes;
    uint32_t layer_gdn_idx; // 0..29
    uint32_t commit_direct; // 1 = write final conv & ssm state directly to slot; 0 = record tape for commit
    uint32_t total_rows;    // sum of n_tokens across lanes
    uint32_t max_spec_rows; // tape stride per lane
    float rms_eps;
    uint32_t cp_slot_id;    // inline checkpoint destination slot (when cp_offset > 0)
    uint32_t cp_offset;     // snapshot conv & ssm state after cp_offset tokens (0 = disabled)
};

struct Q4QsaParams {
    uint32_t n_lanes;
    uint32_t qsa_layer_idx; // 0..9
    uint32_t total_rows;
    uint32_t use_sparse;    // 1 if any lane has seq_len > 2048
    uint32_t top_blocks;    // 512
    float rms_eps;
    float rope_theta;
    float attn_scale;       // 1 / sqrt(256) = 0.0625
};

struct Q4MoeParams {
    uint32_t M;
    uint32_t hidden;
    uint32_t ffn_dim;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct Q4DFlashParams {
    uint32_t slot_id;
    uint32_t layer_idx;     // 0..4
    uint32_t n_rows;        // block_size (<=8) or context rows
    uint32_t start_pos;     // position in sequence
    uint32_t context_len;   // number of valid tokens in sliding window ring before start_pos
    uint32_t hidden;        // 2048
    uint32_t ffn_dim;       // 6144
    uint32_t stage;         // 0 = prepare conv, 1 = finish conv + residual
    float rms_eps;
    float rope_theta;
    float attn_scale;       // 1 / sqrt(128)
    uint32_t weight_is_f32; // 0 = bf16, 1 = f32 (for norms / base_kernel)
};

#endif // QWEN4_ABI_H
