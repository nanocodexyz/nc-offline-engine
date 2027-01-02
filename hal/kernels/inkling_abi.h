#ifndef INKLING_ABI_H
#define INKLING_ABI_H

// Shapes and parameter blocks shared by inkling.metal and inkling_engine.mm. The loader checks the GGUF against these.

#include "qwen4_abi.h"

#define INK_LAYERS        24u
#define INK_CORE_START    6u
#define INK_CORE_END      18u
#define INK_BLOCK         6u
#define INK_MAX_LOOPS     6u
#define INK_HIDDEN        2304u
#define INK_Q_HEADS       24u
#define INK_KV_HEADS      8u
#define INK_Q_PER_KV      3u
#define INK_HEAD_DIM      128u
#define INK_Q_DIM         3072u  // 24 * 128
#define INK_KV_DIM        1024u  // 8 * 128
#define INK_REL           16u    // learned relative-position features per head
#define INK_REL_DIM       384u   // 24 * 16
#define INK_WINDOW        1024u  // sliding window, and the ring length: position p lives at entry p % 1024
#define INK_EXTENT        1024u  // distances at or past this have no relative bias
#define INK_REL_PAD       64u    // zero rows around the bias table in the copy the prompt kernel reads
#define INK_CONV_K        4u
#define INK_CONV_HIST     3u
#define INK_CONV_CH       6656u  // K 1024 | V 1024 | attention output 2304 | FFN output 2304
#define INK_CONV_OFF_K    0u
#define INK_CONV_OFF_V    1024u
#define INK_CONV_OFF_ATTN 2048u
#define INK_CONV_OFF_FFN  4352u
#define INK_FFN           1152u
#define INK_EXPERTS       128u
#define INK_TOP_K         8u
#define INK_GATE_RANK     64u
#define INK_CTRLS         4u     // q, k, v, ffn
#define INK_MAX_LANES     8u
#define INK_PAGE_TOKENS   32u
#define INK_STATIC_MAX    4u
#define INK_FEW_ROWS      15u    // decode steps of 2 to this many rows read each expert once for all its routes
#define INK_FEW           4u     // routes per tile of such a step
#define INK_FEW_UP        1u     // outputs per half simdgroup, and per quarter for the down projection
#define INK_FEW_DOWN      2u

// One full-attention visit in a KV page: K then V, each [8 heads][32 tokens][128] f16.
#define INK_PAGE_KV_BYTES    (INK_KV_HEADS * INK_PAGE_TOKENS * INK_HEAD_DIM * 2u)   // 65536
#define INK_PAGE_VISIT_BYTES (2u * INK_PAGE_KV_BYTES)                               // 131072
// One sliding-window visit in a slot: K then V, each [8 heads][1024 entries][128] f16.
#define INK_RING_KV_BYTES    (INK_KV_HEADS * INK_WINDOW * INK_HEAD_DIM * 2u)        // 2 MiB
#define INK_RING_VISIT_BYTES (2u * INK_RING_KV_BYTES)                               // 4 MiB
// Convolution history of one visit in a slot: [6656 channels][3] f32, oldest first.
#define INK_CONV_VISIT_BYTES (INK_CONV_CH * INK_CONV_HIST * 4u)

struct InkLane {
#ifdef __METAL_VERSION__
    device uchar *state;     // slot buffer: conv history of every visit, then the rings
#else
    uint64_t state;
#endif
    uint32_t row_offset;     // first row of this lane in the batch
    uint32_t n_tokens;
    uint32_t start_pos;      // position of the first row
    uint32_t commit;         // rows to keep when state is committed after the forward pass
    uint32_t page_offset;    // into the flat page table
    uint32_t pad0;
};

struct InkRow {
    uint32_t lane;
    uint32_t idx;            // row index within the lane
    uint32_t pos;
    float tau;               // log-scaled position factor of the full-attention layers
};

struct InkNormParams {
    uint32_t M;
    uint32_t has_weight;
    float eps;
    uint32_t pad0;
};

struct InkMixParams {
    uint32_t M;
    uint32_t stride_rows;    // rows per state slot and per output query
    uint32_t n_static;       // normalized states taken from the state buffer
    uint32_t n_query;
    uint32_t has_cur;        // 1: mix in cur too, normalizing it here
    uint32_t has_norm;       // 1: RMS-normalize the result with the weights at norm_off
    uint32_t pad0;
    uint32_t pad1;
    uint32_t ids[INK_STATIC_MAX];
    uint32_t norm_off[INK_CTRLS]; // float offsets of the per-query norm weights
};

struct InkCtrlParams {
    uint32_t M;
    uint32_t stride_rows;
    uint32_t first;          // first controller: 0 = q (then k, v), 3 = ffn
    uint32_t count;
    uint32_t shared_in;      // 1: every controller reads the first input
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    uint32_t down_off[INK_CTRLS];   // element offsets into the layer's controller weights
    uint32_t gain_off[INK_CTRLS];
    uint32_t forget_off[INK_CTRLS];
    uint32_t norm_off[INK_CTRLS];   // per output, not per controller
};

struct InkVisitParams {
    uint32_t M;
    uint32_t n_lanes;
    uint32_t visit;          // conv state index
    uint32_t kv_index;       // ring index (sliding) or index within a page (full)
    uint32_t n_kv_visits;    // full visits per page
    uint32_t ring_base;      // byte offset of the rings in a slot buffer
    uint32_t stride_rows;    // rows per head in the chunk K/V scratch
    uint32_t kv_mode;        // INK_KV_*
    uint32_t inline_state;   // 1: one row per lane, update the history in the same dispatch
    uint32_t channels;
    uint32_t channel_off;
    uint32_t add_residual;
    uint32_t n_split;
    uint32_t pad0;
    float scale;
    float clip;
};

#define INK_KV_RING  0u  // sliding: write straight into the ring (one token per lane)
#define INK_KV_PAGE  1u  // full attention: write into KV pages
#define INK_KV_CHUNK 2u  // sliding: write to scratch, commit to the ring after attention

#define INK_PROJ_PARTS 8u

// Several projections of the same input width in one dispatch.
struct InkProjParams {
    uint32_t M;
    uint32_t stride_rows;                 // rows per input
    uint32_t has_norm;                    // 1: RMS-normalize the input with the weights at norm_off first
    uint32_t n_parts;
    uint32_t first[INK_PROJ_PARTS + 1u];  // threadgroups before each part; the last entry is the sum
    uint32_t width[INK_PROJ_PARTS];       // outputs
    uint32_t w_off[INK_PROJ_PARTS];       // Q8_0 weights, in units of 32 bytes
    uint32_t input[INK_PROJ_PARTS];
    uint32_t norm_off[3];                 // per input, in floats
    float eps;
    uint32_t inputs;                      // width of an input
    uint32_t pad0;
};

struct InkMoeParams {
    uint32_t M;
    uint32_t n_routes;
    float route_scale;
    float situ_beta;
    float situ_linear_beta;
    uint32_t grid_up;        // threadgroups per tile, written into the indirect grids
    uint32_t grid_down;
    uint32_t tile_rows;      // most routes of a prompt tile: 32 or 64
};

#endif
