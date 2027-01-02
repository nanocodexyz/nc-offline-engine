#ifndef INKLING_DRAFT_ABI_H
#define INKLING_DRAFT_ABI_H

// Shapes and parameters of the DFlash 2 drafter for Inkling 2, shared by inkling_draft.metal and inkling_draft.mm.

#include "inkling_abi.h"

#define INK_DRAFT_LAYERS      5u
#define INK_DRAFT_BLOCK       8u     // rows of a pass: the last token, then seven masks
#define INK_DRAFT_WINDOW      2048u  // ring length: position p lives at entry p % 2048
#define INK_DRAFT_CONTEXT     2047u  // most positions a block reads; row i reads those less than 2048 before its own
#define INK_DRAFT_Q_HEADS     32u
#define INK_DRAFT_KV_HEADS    8u
#define INK_DRAFT_Q_PER_KV    4u
#define INK_DRAFT_HEAD_DIM    128u
#define INK_DRAFT_Q_DIM       4096u
#define INK_DRAFT_KV_DIM      1024u
#define INK_DRAFT_FFN         6912u
#define INK_DRAFT_TAPS        4u     // hidden states of the target that make one context row
#define INK_DRAFT_TAP_DIM     9216u  // 4 * 2304
#define INK_DRAFT_RANK        256u
#define INK_DRAFT_TOP_K       16u
#define INK_DRAFT_CONV_GROUPS 144u   // groups of 16 channels
#define INK_DRAFT_CONV_DIM    576u   // 2 stages * 2 taps * 144 groups
#define INK_DRAFT_PENDING     128u   // context rows a slot can hold before they are projected

// The drafter's part of a slot: K then V of every layer, each [8 heads][2048 entries][128] f16, then the rows that wait
// for their projection, [128 entries][9216] bf16, position p at entry p % 128.
#define INK_DRAFT_RING_BYTES  (INK_DRAFT_KV_HEADS * INK_DRAFT_WINDOW * INK_DRAFT_HEAD_DIM * 2u)  // 4 MiB
#define INK_DRAFT_WAIT_OFF    (2u * INK_DRAFT_LAYERS * INK_DRAFT_RING_BYTES)
#define INK_DRAFT_SLOT_BYTES  (INK_DRAFT_WAIT_OFF + INK_DRAFT_PENDING * INK_DRAFT_TAP_DIM * 2u)

struct InkDraftParams {
    uint32_t M;
    uint32_t start_pos;
    uint32_t context;       // positions before start_pos in the ring
    uint32_t layer;
    uint32_t tap;
    uint32_t to_slot;       // ink_draft_tap: 1 writes to the slots' waiting rows, 0 to scratch
    uint32_t stage;         // convolution before (0) or after (1) the sublayer
    uint32_t n_split;
    uint32_t stride_rows;
    uint32_t slot_base;     // byte offset of the drafter's part of a slot
    float eps;
    float pad;
#ifdef __METAL_VERSION__
    float4 rate[INK_DRAFT_HEAD_DIM / 8]; // of the rotary angles, theta^(-2i / INK_DRAFT_HEAD_DIM)
#else
    alignas(16) float rate[INK_DRAFT_HEAD_DIM / 2];
#endif
    uint32_t k_norm_off[INK_DRAFT_LAYERS]; // float offsets into the weights
};

#endif
