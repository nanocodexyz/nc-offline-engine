#include "qwen4_common.h"

// ============================================================================
// Qwen4 QSA (Query-Sparse Attention) Metal Kernels (Apple7 M1 Max)
// - 10 QSA layers (layer % 4 == 3: 3,7,11,15,19,23,27,31,35,39)
// - Interleaved attn_q [Q_h(256), gate_h(256)] x 16
// - Per-head Q/K RMSNorm (256, eps=1e-6) + partial NeoX RoPE (first 64 dims, theta=1e7)
// - Exact NVFP4 (E2M1 + E4M3 scale/16) Paged KV Cache (32 tokens/page)
// - Block-4 Indexer (mean-4 raw K -> k_norm -> RoPE -> BF16 page index;
//   dense fast-path when seq_len <= 2048; top-512 block selection when > 2048!)
// - Paged FlashAttention (16Q / 2KV GQA 8:1, head_dim=256) * sigmoid(gate)
// ============================================================================

// Helper: find lane index for flat row (n_lanes <= 8)
inline uint find_lane_for_row(device const Q4LaneDesc *lanes, uint n_lanes, uint row) {
    for (uint l = 0u; l < n_lanes; ++l) {
        if (row >= lanes[l].row_offset && row < lanes[l].row_offset + lanes[l].n_tokens) {
            return l;
        }
    }
    return 0u;
}

// Helper: byte offset of NVFP4 K or V vector (144B: 128 code bytes + 16 scale bytes) in paged KV pool
// Pool layout: [page_id][qsa_layer_idx][tok_in_page][kv_head][is_v (0=K, 1=V)][144 bytes]
inline ulong kv_vec_byte_offset(uint page_id, uint qsa_layer_idx, uint tok_in_page, uint kv_head, uint is_v) {
    return ulong(page_id) * Q4_KV_PAGE_BYTES
         + ulong(qsa_layer_idx) * (Q4_KV_PAGE_TOKS * Q4_KV_TOK_LAYER_BYTES)
         + ulong(tok_in_page) * Q4_KV_TOK_LAYER_BYTES
         + ulong(kv_head * 2u + is_v) * Q4_NVFP4_VEC_BYTES;
}

// Helper: ushort offset of block-4 pooled indexer K in paged indexer pool
// Pool layout: [page_id][qsa_layer_idx][blk_in_page (0..7)][128 bf16]
inline ulong idx_blk_bf16_offset(uint page_id, uint qsa_layer_idx, uint blk_in_page) {
    return (ulong(page_id) * Q4_QSA_LAYERS + qsa_layer_idx) * (Q4_IDX_PAGE_BLOCKS * Q4_INDEXER_DIM)
         + ulong(blk_in_page) * Q4_INDEXER_DIM;
}

// Helper: dequantize one element 'd' (0..255) from a 144-byte NVFP4 vector
inline float nvfp4_read_elem(device const uchar *vec, uint d) {
    uchar packed = vec[d >> 1];
    uchar code = (d & 1u) ? (packed >> 4) : (packed & 0x0Fu);
    uchar sb = vec[Q4_NVFP4_CODE_BYTES + (d >> 4)];
    return kNvfp4Table[code] * q4_nvfp4_scale_from_byte(sb);
}

// ----------------------------------------------------------------------------
// 1. qsa_qkv_rope_nvfp4_store:
//    Grid: (18, total_rows) TGs of 256 threads (h = 0..15 -> Q, h = 16..17 -> K+V)
//    Input q_raw: [total_rows, 8192] interleaved [Q_h(256), gate_h(256)] x 16
//    Input k_raw: [total_rows, 512], v_raw: [total_rows, 512]
//    Output q_normed: [total_rows, 4096]
//    Writes NVFP4 K and V into paged KV pool!
// ----------------------------------------------------------------------------
kernel void qsa_qkv_rope_nvfp4_store(
    device const float *q_raw [[buffer(0)]],
    device const float *k_raw [[buffer(1)]],
    device const float *v_raw [[buffer(2)]],
    device const float *q_norm_w [[buffer(3)]],
    device const float *k_norm_w [[buffer(4)]],
    device float *q_normed [[buffer(5)]],
    device uchar *kv_pool [[buffer(6)]],
    device const uint32_t *page_tables [[buffer(7)]],
    device const Q4LaneDesc *lanes [[buffer(8)]],
    constant Q4QsaParams &p [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tg_id.x;
    const uint row = tg_id.y;
    if (h >= 18u || row >= p.total_rows) return;

    const uint lane_idx = find_lane_for_row(lanes, p.n_lanes, row);
    const Q4LaneDesc ld = lanes[lane_idx];
    const uint pos = ld.start_pos + (row - ld.row_offset);

    const bool is_q = (h < Q4_QSA_Q_HEADS);
    const uint head = is_q ? h : (h - Q4_QSA_Q_HEADS);

    float x = is_q
        ? q_raw[ulong(row) * 8192u + head * 512u + tid]
        : k_raw[ulong(row) * 512u + head * 256u + tid];
    float v_val = is_q ? 0.0f : v_raw[ulong(row) * 512u + head * 256u + tid];

    // Per-head RMSNorm (256 dims, 8 simdgroups)
    threadgroup float red[8];
    float s = simd_sum(x * x);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float inv_rms = rsqrt(total * (1.0f / 256.0f) + p.rms_eps);
    float nw = is_q ? q_norm_w[tid] : k_norm_w[tid];

    threadgroup float norm_buf[256];
    norm_buf[tid] = x * inv_rms * nw;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Partial NeoX RoPE on first 64 dims (32 pairs: i and i + 32)
    float out_val = norm_buf[tid];
    if (tid < 64u) {
        uint pair = tid & 31u;
        float freq = fast::powr(p.rope_theta, -float(2u * pair) * (1.0f / 64.0f));
        float angle = float(pos) * freq;
        float cs = fast::cos(angle);
        float sn = fast::sin(angle);
        float f0 = norm_buf[pair];
        float f1 = norm_buf[pair + 32u];
        out_val = (tid < 32u) ? (f0 * cs - f1 * sn) : (f1 * cs + f0 * sn);
    }

    if (is_q) {
        q_normed[ulong(row) * 4096u + head * 256u + tid] = out_val;
        return;
    }

    // Store K and V into paged NVFP4 KV cache
    uint page_idx = pos / Q4_KV_PAGE_TOKS;
    uint tok_in_page = pos % Q4_KV_PAGE_TOKS;
    if (page_idx >= ld.n_kv_pages) return;
    uint phys_page = page_tables[ld.page_offset + page_idx];

    // Quantize K and V in 16-lane blocks using exact NVFP4
    Q4Nvfp4Lane kq = q4_nvfp4_quantize_16(out_val);
    Q4Nvfp4Lane vq = q4_nvfp4_quantize_16(v_val);

    // Pack pairs (even lane = low nibble, odd lane = high nibble) via simd_shuffle_xor(1)
    uchar k_hi = simd_shuffle_xor(kq.code, 1);
    uchar v_hi = simd_shuffle_xor(vq.code, 1);

    device uchar *k_dst = kv_pool + kv_vec_byte_offset(phys_page, p.qsa_layer_idx, tok_in_page, head, 0u);
    device uchar *v_dst = kv_pool + kv_vec_byte_offset(phys_page, p.qsa_layer_idx, tok_in_page, head, 1u);

    if ((tid & 1u) == 0u) {
        k_dst[tid >> 1] = (kq.code & 0x0Fu) | ((k_hi & 0x0Fu) << 4);
        v_dst[tid >> 1] = (vq.code & 0x0Fu) | ((v_hi & 0x0Fu) << 4);
    }
    if ((tid & 15u) == 0u) {
        k_dst[Q4_NVFP4_CODE_BYTES + (tid >> 4)] = kq.scale_byte;
        v_dst[Q4_NVFP4_CODE_BYTES + (tid >> 4)] = vq.scale_byte;
    }
}

// ----------------------------------------------------------------------------
// 2. qsa_indexer_pool_blocks:
//    Pools completed 4-token blocks of raw indexer K into the paged block index
//    (mean of 4 raw K -> k_norm -> partial NeoX RoPE at block's first pos -> BF16).
//    Also updates per-slot pending buffer [max_slots, 10, 3, 128] when commit_direct=1!
//    Grid: n_lanes TGs of 128 threads
// ----------------------------------------------------------------------------
kernel void qsa_indexer_pool_blocks(
    device const float *idx_k_raw [[buffer(0)]],   // [total_rows, 128]
    device const float *idx_k_norm [[buffer(1)]],  // [128]
    device ushort *idx_pool [[buffer(2)]],         // paged [max_pages, 10, 8, 128] BF16
    device float *pending_k [[buffer(3)]],         // [max_slots, 10, 3, 128] FP32
    device const uint32_t *page_tables [[buffer(4)]],
    device const Q4LaneDesc *lanes [[buffer(5)]],
    constant Q4QsaParams &p [[buffer(6)]],
    constant uint32_t &pool_mode [[buffer(7)]], // 0 = spec-fwd (no pending write), 1 = direct, 2 = spec-commit
    uint lane_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (lane_idx >= p.n_lanes) return;
    Q4LaneDesc ld = lanes[lane_idx];
    uint count = (pool_mode == 2u) ? ld.accepted : ld.n_tokens;
    if (count == 0u) return;

    device float *pend = pending_k + (ulong(ld.slot_id) * Q4_QSA_LAYERS + p.qsa_layer_idx) * (3u * Q4_INDEXER_DIM);
    device const float *seq = idx_k_raw + ulong(ld.row_offset) * Q4_INDEXER_DIM;

    uint start_pos = ld.start_pos;
    uint end_pos = start_pos + count;
    uint first_blk = start_pos / Q4_INDEXER_BLK_TOKS;
    uint last_complete_blk = end_pos / Q4_INDEXER_BLK_TOKS;

    threadgroup float red[4];
    threadgroup float buf[128];

    for (uint blk = first_blk; blk < last_complete_blk; ++blk) {
        uint blk_start = blk * Q4_INDEXER_BLK_TOKS;
        float sum = 0.0f;
        for (uint t = 0u; t < Q4_INDEXER_BLK_TOKS; ++t) {
            uint pos = blk_start + t;
            if (pos < start_pos) {
                sum += pend[ulong(t) * Q4_INDEXER_DIM + tid];
            } else {
                sum += seq[ulong(pos - start_pos) * Q4_INDEXER_DIM + tid];
            }
        }
        float mean_val = sum * 0.25f;

        float sq = simd_sum(mean_val * mean_val);
        if (lane == 0u) red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float total = red[0] + red[1] + red[2] + red[3];
        float inv_rms = rsqrt(total * (1.0f / 128.0f) + p.rms_eps);
        buf[tid] = mean_val * inv_rms * idx_k_norm[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rot = buf[tid];
        if (tid < 64u) {
            uint pair = tid & 31u;
            float freq = fast::powr(p.rope_theta, -float(2u * pair) * (1.0f / 64.0f));
            float angle = float(blk_start) * freq;
            float cs = fast::cos(angle);
            float sn = fast::sin(angle);
            float f0 = buf[pair];
            float f1 = buf[pair + 32u];
            rot = (tid < 32u) ? (f0 * cs - f1 * sn) : (f1 * cs + f0 * sn);
        }

        uint page_idx = blk_start / Q4_KV_PAGE_TOKS;
        uint blk_in_page = (blk_start % Q4_KV_PAGE_TOKS) / Q4_INDEXER_BLK_TOKS;
        if (page_idx < ld.n_kv_pages) {
            uint phys_page = page_tables[ld.page_offset + page_idx];
            idx_pool[idx_blk_bf16_offset(phys_page, p.qsa_layer_idx, blk_in_page) + tid] = q4_f32_to_bf16(rot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Update pending buffer with tail tokens of the incomplete final block (modes 1 and 2 only)
    if (pool_mode != 0u) {
        uint tail_start = last_complete_blk * Q4_INDEXER_BLK_TOKS;
        uint tail_cnt = end_pos - tail_start; // 0..3
        float new_p[3];
        for (uint t = 0u; t < tail_cnt; ++t) {
            uint pos = tail_start + t;
            new_p[t] = (pos < start_pos)
                ? pend[ulong(t) * Q4_INDEXER_DIM + tid]
                : seq[ulong(pos - start_pos) * Q4_INDEXER_DIM + tid];
        }
        for (uint t = 0u; t < tail_cnt; ++t) {
            pend[ulong(t) * Q4_INDEXER_DIM + tid] = new_p[t];
        }
    }
}

// ----------------------------------------------------------------------------
// 3. qsa_indexer_select_top512:
//    Only runs when use_sparse == 1 (seq_len > 2048).
//    Normalizes & rotates indexer Q (4 x 128), scores all complete blocks < pos/4:
//      score(b) = sum_{h=0..3} max(0.0f, dot(q_h, k_b)) / sqrt(128.0f)
//    Selects top-512 block indices into selected_blocks[row, 512] + selected_counts[row].
//    Grid: total_rows TGs of 128 threads
// ----------------------------------------------------------------------------
kernel void qsa_indexer_select_top512(
    device const float *idx_q_raw [[buffer(0)]],   // [total_rows, 512]
    device const float *idx_q_norm [[buffer(1)]],  // [128]
    device const ushort *idx_pool [[buffer(2)]],   // paged [max_pages, 10, 8, 128] BF16
    device float *score_scratch [[buffer(3)]],     // [total_rows, max_blocks] FP32
    device uint32_t *sel_blocks [[buffer(4)]],     // [total_rows, 512]
    device uint32_t *sel_counts [[buffer(5)]],     // [total_rows]
    device const uint32_t *page_tables [[buffer(6)]],
    device const Q4LaneDesc *lanes [[buffer(7)]],
    constant Q4QsaParams &p [[buffer(8)]],
    constant uint32_t &max_score_blocks [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.total_rows) return;
    const uint lane_idx = find_lane_for_row(lanes, p.n_lanes, row);
    const Q4LaneDesc ld = lanes[lane_idx];
    const uint pos = ld.start_pos + (row - ld.row_offset);
    const uint num_complete = pos / Q4_INDEXER_BLK_TOKS;

    if (num_complete <= p.top_blocks) {
        // Dense fast-path for this row!
        if (tid == 0u) sel_counts[row] = 0u; // 0 signals dense mode
        return;
    }

    const uint n_blocks = min(num_complete, max_score_blocks);
    threadgroup float q_rot[Q4_INDEXER_HEADS * Q4_INDEXER_DIM]; // 512 floats = 2 KB
    threadgroup float red[4];

    // Normalize & RoPE each of the 4 indexer query heads
    for (uint h = 0u; h < Q4_INDEXER_HEADS; ++h) {
        float x = idx_q_raw[ulong(row) * 512u + h * 128u + tid];
        float sq = simd_sum(x * x);
        if (lane == 0u) red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / 128.0f) + p.rms_eps);
        float nv = x * inv_rms * idx_q_norm[tid];
        q_rot[h * 128u + tid] = nv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rv = nv;
        if (tid < 64u) {
            uint pair = tid & 31u;
            float freq = fast::powr(p.rope_theta, -float(2u * pair) * (1.0f / 64.0f));
            float angle = float(pos) * freq;
            float cs = fast::cos(angle);
            float sn = fast::sin(angle);
            float f0 = q_rot[h * 128u + pair];
            float f1 = q_rot[h * 128u + pair + 32u];
            rv = (tid < 32u) ? (f0 * cs - f1 * sn) : (f1 * cs + f0 * sn);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q_rot[h * 128u + tid] = rv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Score all n_blocks complete blocks: 4 simdgroups score 4 blocks in parallel with ZERO barriers!
    // Each 32-lane simdgroup covers all 128 dims (4 dims/lane) via coalesced ushort4 loads.
    device float *row_scores = score_scratch + ulong(row) * max_score_blocks;
    const float inv_sqrt_d = 0.08838834765f; // 1 / sqrt(128)
    const uint d4 = lane * 4u;
    float4 qr0 = *reinterpret_cast<threadgroup const float4 *>(q_rot + 0u * 128u + d4);
    float4 qr1 = *reinterpret_cast<threadgroup const float4 *>(q_rot + 1u * 128u + d4);
    float4 qr2 = *reinterpret_cast<threadgroup const float4 *>(q_rot + 2u * 128u + d4);
    float4 qr3 = *reinterpret_cast<threadgroup const float4 *>(q_rot + 3u * 128u + d4);

    float local_max = 0.0f;
    for (uint b = sg; b < n_blocks; b += 4u) {
        uint page_idx = b / Q4_IDX_PAGE_BLOCKS;
        uint blk_in_page = b % Q4_IDX_PAGE_BLOCKS;
        uint phys_page = page_tables[ld.page_offset + page_idx];
        ushort4 kb = *reinterpret_cast<device const ushort4 *>(
            idx_pool + idx_blk_bf16_offset(phys_page, p.qsa_layer_idx, blk_in_page) + d4);
        float4 kv = float4(q4_bf16_to_f32(kb.x), q4_bf16_to_f32(kb.y),
                           q4_bf16_to_f32(kb.z), q4_bf16_to_f32(kb.w));
        float d0 = simd_sum(dot(qr0, kv));
        float d1 = simd_sum(dot(qr1, kv));
        float d2 = simd_sum(dot(qr2, kv));
        float d3 = simd_sum(dot(qr3, kv));
        if (lane == 0u) {
            float sc = (max(0.0f, d0) + max(0.0f, d1) + max(0.0f, d2) + max(0.0f, d3)) * inv_sqrt_d;
            row_scores[b] = sc;
            local_max = max(local_max, sc);
        }
    }
    if (lane == 0u) red[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Select top-512 blocks via 2-pass 256-bin histogram + 4-step refinement (2^20 precision in 6 passes vs 21!)
    threadgroup float s_lo, s_hi;
    threadgroup atomic_uint hist[256];
    threadgroup uint sg_cnt[4];
    if (tid == 0u) {
        s_hi = max(max(red[0], red[1]), max(red[2], red[3]));
        s_lo = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 2u; ++pass) {
        float lo_v = s_lo;
        float hi_v = s_hi;
        float span = hi_v - lo_v;
        if (span <= 1e-7f) break;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&hist[tid + 128u], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_span = 256.0f / span;
        uint above_cnt = 0u;
        for (uint b = tid; b < n_blocks; b += 128u) {
            float sc = row_scores[b];
            if (sc > hi_v) {
                ++above_cnt;
            } else if (sc >= lo_v) {
                uint bin = min(255u, uint((sc - lo_v) * inv_span));
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        uint sa = simd_sum(above_cnt);
        if (lane == 0u) red[sg] = float(sa);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint acc = uint(red[0]) + uint(red[1]) + uint(red[2]) + uint(red[3]);
            uint cut = 0u;
            for (int bi = 255; bi >= 0; --bi) {
                acc += atomic_load_explicit(&hist[bi], memory_order_relaxed);
                if (acc > p.top_blocks) {
                    cut = uint(bi);
                    break;
                }
            }
            float bw = span * (1.0f / 256.0f);
            float new_lo = lo_v + float(cut) * bw;
            float new_hi = min(hi_v, new_lo + bw);
            s_lo = new_lo;
            s_hi = new_hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint iter = 0u; iter < 4u; ++iter) {
        float mid = 0.5f * (s_lo + s_hi);
        uint cnt = 0u;
        for (uint b = tid; b < n_blocks; b += 128u) {
            if (row_scores[b] > mid) ++cnt;
        }
        uint sc = simd_sum(cnt);
        if (lane == 0u) red[sg] = float(sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint total_gt = uint(red[0]) + uint(red[1]) + uint(red[2]) + uint(red[3]);
            if (total_gt > p.top_blocks) s_lo = mid;
            else s_hi = mid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float thresh = s_hi;
    device uint32_t *dst = sel_blocks + ulong(row) * p.top_blocks;
    uint out_written = 0u;

    // Pass 1: collect strictly > thresh in deterministic ascending block order (no atomics)
    for (uint base = 0u; base < n_blocks && out_written < p.top_blocks; base += 128u) {
        uint b = base + tid;
        uint take = (b < n_blocks && row_scores[b] > thresh) ? 1u : 0u;
        uint sg_off = simd_prefix_exclusive_sum(take);
        uint sg_tot = simd_sum(take);
        if (lane == 0u) sg_cnt[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_base = 0u;
        for (uint s = 0u; s < sg; ++s) sg_base += sg_cnt[s];
        uint chunk_tot = sg_cnt[0] + sg_cnt[1] + sg_cnt[2] + sg_cnt[3];
        if (take) {
            uint slot = out_written + sg_base + sg_off;
            if (slot < p.top_blocks) dst[slot] = b;
        }
        out_written += chunk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 2: fill ties (<= thresh && >= s_lo) deterministically up to top_blocks
    for (uint base = 0u; base < n_blocks && out_written < p.top_blocks; base += 128u) {
        uint b = base + tid;
        uint take = (b < n_blocks && row_scores[b] <= thresh && row_scores[b] >= s_lo) ? 1u : 0u;
        uint sg_off = simd_prefix_exclusive_sum(take);
        uint sg_tot = simd_sum(take);
        if (lane == 0u) sg_cnt[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_base = 0u;
        for (uint s = 0u; s < sg; ++s) sg_base += sg_cnt[s];
        uint chunk_tot = sg_cnt[0] + sg_cnt[1] + sg_cnt[2] + sg_cnt[3];
        if (take) {
            uint slot = out_written + sg_base + sg_off;
            if (slot < p.top_blocks) dst[slot] = b;
        }
        out_written += chunk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        sel_counts[row] = min(out_written, p.top_blocks);
    }
}


// ----------------------------------------------------------------------------
// 3b. Split-Block Parallel Indexer Scoring + Top-512 Selection (M <= 16, sparse):
//     Splits scoring of n_blocks across num_splits=16 TGs per row -> saturates ALL 24 GPU cores!
//     Stage 1: Grid (num_splits, total_rows, 1) TGs of 128 threads
//     Stage 2: Grid (total_rows, 1, 1) TGs of 256 threads
// ----------------------------------------------------------------------------
kernel void qsa_indexer_score_split(
    device const float *idx_q_raw [[buffer(0)]],   // [total_rows, 512]
    device const float *idx_q_norm [[buffer(1)]],  // [128]
    device const ushort *idx_pool [[buffer(2)]],   // paged [max_pages, 10, 8, 128] BF16
    device float *score_scratch [[buffer(3)]],     // [total_rows, max_blocks] FP32
    device uint32_t *sel_counts [[buffer(4)]],     // [total_rows]
    device const uint32_t *page_tables [[buffer(5)]],
    device const Q4LaneDesc *lanes [[buffer(6)]],
    constant Q4QsaParams &p [[buffer(7)]],
    constant uint32_t &max_score_blocks [[buffer(8)]],
    constant uint32_t &num_splits [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint split_id = tg_id.x;
    const uint row      = tg_id.y;
    if (split_id >= num_splits || row >= p.total_rows) return;

    const uint lane_idx = find_lane_for_row(lanes, p.n_lanes, row);
    const Q4LaneDesc ld = lanes[lane_idx];
    const uint pos = ld.start_pos + (row - ld.row_offset);
    const uint num_complete = pos / Q4_INDEXER_BLK_TOKS;

    if (num_complete <= p.top_blocks) {
        if (split_id == 0u && tid == 0u) sel_counts[row] = 0u;
        return;
    }

    const uint n_blocks = min(num_complete, max_score_blocks);
    const uint b_start = (split_id * n_blocks) / num_splits;
    const uint b_end   = ((split_id + 1u) * n_blocks) / num_splits;
    if (b_start >= b_end) return;

    threadgroup float q_rot[Q4_INDEXER_HEADS * Q4_INDEXER_DIM];
    threadgroup float red[4];

    for (uint h = 0u; h < Q4_INDEXER_HEADS; ++h) {
        float x = idx_q_raw[ulong(row) * 512u + h * 128u + tid];
        float sq = simd_sum(x * x);
        if (lane == 0u) red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / 128.0f) + p.rms_eps);
        float nv = x * inv_rms * idx_q_norm[tid];
        q_rot[h * 128u + tid] = nv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rv = nv;
        if (tid < 64u) {
            uint pair = tid & 31u;
            float freq = fast::powr(p.rope_theta, -float(2u * pair) * (1.0f / 64.0f));
            float angle = float(pos) * freq;
            float cs = fast::cos(angle);
            float sn = fast::sin(angle);
            float f0 = q_rot[h * 128u + pair];
            float f1 = q_rot[h * 128u + pair + 32u];
            rv = (tid < 32u) ? (f0 * cs - f1 * sn) : (f1 * cs + f0 * sn);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q_rot[h * 128u + tid] = rv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *row_scores = score_scratch + ulong(row) * max_score_blocks;
    const float inv_sqrt_d = 0.08838834765f;
    const uint d4 = lane * 4u;
    float4 qr0 = *reinterpret_cast<threadgroup const float4 *>(q_rot + 0u * 128u + d4);
    float4 qr1 = *reinterpret_cast<threadgroup const float4 *>(q_rot + 1u * 128u + d4);
    float4 qr2 = *reinterpret_cast<threadgroup const float4 *>(q_rot + 2u * 128u + d4);
    float4 qr3 = *reinterpret_cast<threadgroup const float4 *>(q_rot + 3u * 128u + d4);

    for (uint b = b_start + sg; b < b_end; b += 4u) {
        uint page_idx = b / Q4_IDX_PAGE_BLOCKS;
        uint blk_in_page = b % Q4_IDX_PAGE_BLOCKS;
        uint phys_page = page_tables[ld.page_offset + page_idx];
        ushort4 kb = *reinterpret_cast<device const ushort4 *>(
            idx_pool + idx_blk_bf16_offset(phys_page, p.qsa_layer_idx, blk_in_page) + d4);
        float4 kv = float4(q4_bf16_to_f32(kb.x), q4_bf16_to_f32(kb.y),
                           q4_bf16_to_f32(kb.z), q4_bf16_to_f32(kb.w));
        float d0 = simd_sum(dot(qr0, kv));
        float d1 = simd_sum(dot(qr1, kv));
        float d2 = simd_sum(dot(qr2, kv));
        float d3 = simd_sum(dot(qr3, kv));
        if (lane == 0u) {
            row_scores[b] = (max(0.0f, d0) + max(0.0f, d1) + max(0.0f, d2) + max(0.0f, d3)) * inv_sqrt_d;
        }
    }
}

kernel void qsa_indexer_topk_from_scores(
    device const float *score_scratch [[buffer(0)]],
    device uint32_t *sel_blocks [[buffer(1)]],
    device uint32_t *sel_counts [[buffer(2)]],
    device const Q4LaneDesc *lanes [[buffer(3)]],
    constant Q4QsaParams &p [[buffer(4)]],
    constant uint32_t &max_score_blocks [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.total_rows) return;
    const uint lane_idx = find_lane_for_row(lanes, p.n_lanes, row);
    const Q4LaneDesc ld = lanes[lane_idx];
    const uint pos = ld.start_pos + (row - ld.row_offset);
    const uint num_complete = pos / Q4_INDEXER_BLK_TOKS;

    if (num_complete <= p.top_blocks) {
        if (tid == 0u) sel_counts[row] = 0u;
        return;
    }

    const uint n_blocks = min(num_complete, max_score_blocks);
    device const float *row_scores = score_scratch + ulong(row) * max_score_blocks;
    threadgroup float red[8];
    threadgroup float s_lo, s_hi;
    threadgroup uint sg_cnt[8];

    float local_max = -INFINITY;
    for (uint b = tid; b < n_blocks; b += 256u) local_max = max(local_max, row_scores[b]);
    float smax = simd_max(local_max);
    if (lane == 0u) red[sg] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m0 = max(max(red[0], red[1]), max(red[2], red[3]));
        float m1 = max(max(red[4], red[5]), max(red[6], red[7]));
        s_hi = max(m0, m1);
        s_lo = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint iter = 0u; iter < 20u; ++iter) {
        float mid = 0.5f * (s_lo + s_hi);
        uint cnt = 0u;
        for (uint b = tid; b < n_blocks; b += 256u) {
            if (row_scores[b] > mid) ++cnt;
        }
        uint sc = simd_sum(cnt);
        if (lane == 0u) red[sg] = float(sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint total_gt = uint(red[0]) + uint(red[1]) + uint(red[2]) + uint(red[3])
                          + uint(red[4]) + uint(red[5]) + uint(red[6]) + uint(red[7]);
            if (total_gt > p.top_blocks) s_lo = mid;
            else s_hi = mid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float thresh = s_hi;
    device uint32_t *dst = sel_blocks + ulong(row) * p.top_blocks;
    uint out_written = 0u;

    for (uint base = 0u; base < n_blocks && out_written < p.top_blocks; base += 256u) {
        uint b = base + tid;
        uint take = (b < n_blocks && row_scores[b] > thresh) ? 1u : 0u;
        uint sg_off = simd_prefix_exclusive_sum(take);
        uint sg_tot = simd_sum(take);
        if (lane == 0u) sg_cnt[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_base = 0u;
        for (uint s = 0u; s < sg; ++s) sg_base += sg_cnt[s];
        uint chunk_tot = sg_cnt[0] + sg_cnt[1] + sg_cnt[2] + sg_cnt[3]
                       + sg_cnt[4] + sg_cnt[5] + sg_cnt[6] + sg_cnt[7];
        if (take) {
            uint slot = out_written + sg_base + sg_off;
            if (slot < p.top_blocks) dst[slot] = b;
        }
        out_written += chunk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint base = 0u; base < n_blocks && out_written < p.top_blocks; base += 256u) {
        uint b = base + tid;
        uint take = (b < n_blocks && row_scores[b] <= thresh && row_scores[b] >= s_lo) ? 1u : 0u;
        uint sg_off = simd_prefix_exclusive_sum(take);
        uint sg_tot = simd_sum(take);
        if (lane == 0u) sg_cnt[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_base = 0u;
        for (uint s = 0u; s < sg; ++s) sg_base += sg_cnt[s];
        uint chunk_tot = sg_cnt[0] + sg_cnt[1] + sg_cnt[2] + sg_cnt[3]
                       + sg_cnt[4] + sg_cnt[5] + sg_cnt[6] + sg_cnt[7];
        if (take) {
            uint slot = out_written + sg_base + sg_off;
            if (slot < p.top_blocks) dst[slot] = b;
        }
        out_written += chunk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        sel_counts[row] = min(out_written, p.top_blocks);
    }
}

// ----------------------------------------------------------------------------
// 4. qsa_paged_flash_attention:
//    Online-softmax Paged FlashAttention with on-the-fly NVFP4 KV dequantization,
//    8:1 GQA (16Q / 2KV), head_dim=256, and fused output gate * sigmoid(gate)!
//    Processes 4 KV tokens per barrier to keep Apple7 memory pipeline saturated!
//    Grid: (16, total_rows) TGs of 256 threads
// ----------------------------------------------------------------------------
kernel void qsa_paged_flash_attention(
    device const float *q_normed [[buffer(0)]],      // [total_rows, 4096]
    device const float *q_raw_gates [[buffer(1)]],   // [total_rows, 8192] (gate at qh*512 + 256)
    device const uchar *kv_pool [[buffer(2)]],       // NVFP4 paged KV pool
    device const uint32_t *page_tables [[buffer(3)]],
    device const Q4LaneDesc *lanes [[buffer(4)]],
    device const uint32_t *sel_blocks [[buffer(5)]], // [total_rows, 512] (if sparse)
    device const uint32_t *sel_counts [[buffer(6)]], // [total_rows] (0 = dense)
    device float *attn_out [[buffer(7)]],            // [total_rows, 4096]
    constant Q4QsaParams &p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint qh = tg_id.x;
    const uint row = tg_id.y;
    if (qh >= Q4_QSA_Q_HEADS || row >= p.total_rows) return;

    const uint lane_idx = find_lane_for_row(lanes, p.n_lanes, row);
    const Q4LaneDesc ld = lanes[lane_idx];
    const uint pos = ld.start_pos + (row - ld.row_offset);
    const uint kv_len = pos + 1u;
    const uint kvh = qh >> 3; // 16 / 2 = 8 query heads per KV head

    const float qv = q_normed[ulong(row) * 4096u + qh * 256u + tid];
    const float gate_v = q_raw_gates[ulong(row) * 8192u + qh * 512u + 256u + tid];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_i = 0.0f;

    threadgroup float red[8 * 4]; // 8 simdgroups x 4 tokens per batch!

    const uint sparse_cnt = p.use_sparse ? sel_counts[row] : 0u;

    if (sparse_cnt == 0u) {
        // Dense causal FlashAttention over tokens 0 .. pos (4 tokens per barrier!)
        for (uint t0 = 0u; t0 < kv_len; t0 += 4u) {
            uint rem = min(4u, kv_len - t0);
            float vs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float dot_part = 0.0f;
                if (j < rem) {
                    uint t = t0 + j;
                    uint phys_page = page_tables[ld.page_offset + (t / Q4_KV_PAGE_TOKS)];
                    uint tok_in_p = t % Q4_KV_PAGE_TOKS;
                    device const uchar *k_vec = kv_pool + kv_vec_byte_offset(phys_page, p.qsa_layer_idx, tok_in_p, kvh, 0u);
                    device const uchar *v_vec = kv_pool + kv_vec_byte_offset(phys_page, p.qsa_layer_idx, tok_in_p, kvh, 1u);
                    dot_part = qv * nvfp4_read_elem(k_vec, tid);
                    vs[j] = nvfp4_read_elem(v_vec, tid);
                }
                float sp = simd_sum(dot_part);
                if (lane == 0u) red[j * 8u + sg] = sp;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if (j < rem) {
                    uint b = j * 8u;
                    float score = (red[b] + red[b+1] + red[b+2] + red[b+3] + red[b+4] + red[b+5] + red[b+6] + red[b+7])
                                  * p.attn_scale;
                    float m_new = max(m_i, score);
                    float alpha = fast::exp(m_i - m_new);
                    float prob = fast::exp(score - m_new);
                    l_i = fma(l_i, alpha, prob);
                    o_i = fma(o_i, alpha, prob * vs[j]);
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        // Sparse QSA: attend to selected top-512 blocks (4 tokens each) + tail tokens in current block
        device const uint32_t *blks = sel_blocks + ulong(row) * p.top_blocks;
        for (uint bi = 0u; bi < sparse_cnt; ++bi) {
            uint blk = blks[bi];
            uint t0 = blk * Q4_INDEXER_BLK_TOKS;
            uint phys_page = page_tables[ld.page_offset + (t0 / Q4_KV_PAGE_TOKS)];
            uint tok_base = t0 % Q4_KV_PAGE_TOKS;

            float vs[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                device const uchar *k_vec = kv_pool + kv_vec_byte_offset(phys_page, p.qsa_layer_idx, tok_base + j, kvh, 0u);
                device const uchar *v_vec = kv_pool + kv_vec_byte_offset(phys_page, p.qsa_layer_idx, tok_base + j, kvh, 1u);
                float sp = simd_sum(qv * nvfp4_read_elem(k_vec, tid));
                vs[j] = nvfp4_read_elem(v_vec, tid);
                if (lane == 0u) red[j * 8u + sg] = sp;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint b = j * 8u;
                float score = (red[b] + red[b+1] + red[b+2] + red[b+3] + red[b+4] + red[b+5] + red[b+6] + red[b+7])
                              * p.attn_scale;
                float m_new = max(m_i, score);
                float alpha = fast::exp(m_i - m_new);
                float prob = fast::exp(score - m_new);
                l_i = fma(l_i, alpha, prob);
                o_i = fma(o_i, alpha, prob * vs[j]);
                m_i = m_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Attend to current incomplete tail block [tail0 .. pos] (1..4 tokens)
        uint tail0 = (pos / Q4_INDEXER_BLK_TOKS) * Q4_INDEXER_BLK_TOKS;
        uint rem = kv_len - tail0;
        if (rem > 0u) {
            uint phys_page = page_tables[ld.page_offset + (tail0 / Q4_KV_PAGE_TOKS)];
            uint tok_base = tail0 % Q4_KV_PAGE_TOKS;
            float vs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float dot_part = 0.0f;
                if (j < rem) {
                    device const uchar *k_vec = kv_pool + kv_vec_byte_offset(phys_page, p.qsa_layer_idx, tok_base + j, kvh, 0u);
                    device const uchar *v_vec = kv_pool + kv_vec_byte_offset(phys_page, p.qsa_layer_idx, tok_base + j, kvh, 1u);
                    dot_part = qv * nvfp4_read_elem(k_vec, tid);
                    vs[j] = nvfp4_read_elem(v_vec, tid);
                }
                float sp = simd_sum(dot_part);
                if (lane == 0u) red[j * 8u + sg] = sp;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if (j < rem) {
                    uint b = j * 8u;
                    float score = (red[b] + red[b+1] + red[b+2] + red[b+3] + red[b+4] + red[b+5] + red[b+6] + red[b+7])
                                  * p.attn_scale;
                    float m_new = max(m_i, score);
                    float alpha = fast::exp(m_i - m_new);
                    float prob = fast::exp(score - m_new);
                    l_i = fma(l_i, alpha, prob);
                    o_i = fma(o_i, alpha, prob * vs[j]);
                    m_i = m_new;
                }
            }
        }
    }

    float res = (l_i > 0.0f) ? (o_i / l_i) : 0.0f;
    attn_out[ulong(row) * 4096u + qh * 256u + tid] = res * q4_sigmoid(gate_v);
}

// ----------------------------------------------------------------------------
// 5. Ultra-Fast GQA-8 Hardware FP16 MMA Paged FlashAttention (Prefill M >= 16):
//    1 TG computes ALL 8 Q heads of one KV head simultaneously (BM=8, BN=16, D=256)!
//    -> 8x FEWER NVFP4 KV reads & vectorized uint4 NVFP4 dequant!
//    -> 16 KV tokens/barrier (4x fewer barriers!) + Hardware simdgroup_half8x8 MMA!
//    Works identically for BOTH dense (S<=2048) AND sparse top-512 (S>2048)!
//    Grid: (2 KV heads, total_rows) TGs of 128 threads
// ----------------------------------------------------------------------------
constant half kNvfp4Table_h[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

inline half q4_nvfp4_scale_h(uchar byte) {
    if (byte == kNvfp4NanScale) return half(as_type<float>(0x7FC00000u));
    return half(float(as_type<half>(ushort((uint(byte) & 0x7Fu) << 7))) * 256.0f);
}

// Dequantize 16 NVFP4 elems (8 packed bytes + 1 scale byte) -> 4 half4s into dst16
inline void nvfp4_dequant16_to_tg(device const uchar *code8, uchar scale_b, threadgroup half *dst16) {
    half sc = q4_nvfp4_scale_h(scale_b);
    uint2 u = *reinterpret_cast<device const uint2 *>(code8);
    uchar4 b0 = as_type<uchar4>(u.x);
    uchar4 b1 = as_type<uchar4>(u.y);
    *reinterpret_cast<threadgroup half4 *>(dst16 +  0u) = half4(kNvfp4Table_h[b0.x & 0xFu], kNvfp4Table_h[b0.x >> 4],
                                                                kNvfp4Table_h[b0.y & 0xFu], kNvfp4Table_h[b0.y >> 4]) * sc;
    *reinterpret_cast<threadgroup half4 *>(dst16 +  4u) = half4(kNvfp4Table_h[b0.z & 0xFu], kNvfp4Table_h[b0.z >> 4],
                                                                kNvfp4Table_h[b0.w & 0xFu], kNvfp4Table_h[b0.w >> 4]) * sc;
    *reinterpret_cast<threadgroup half4 *>(dst16 +  8u) = half4(kNvfp4Table_h[b1.x & 0xFu], kNvfp4Table_h[b1.x >> 4],
                                                                kNvfp4Table_h[b1.y & 0xFu], kNvfp4Table_h[b1.y >> 4]) * sc;
    *reinterpret_cast<threadgroup half4 *>(dst16 + 12u) = half4(kNvfp4Table_h[b1.z & 0xFu], kNvfp4Table_h[b1.z >> 4],
                                                                kNvfp4Table_h[b1.w & 0xFu], kNvfp4Table_h[b1.w >> 4]) * sc;
}

inline float qsa_half16_max(float v) {
    v = max(v, simd_shuffle_xor(v, 8));
    v = max(v, simd_shuffle_xor(v, 4));
    v = max(v, simd_shuffle_xor(v, 2));
    v = max(v, simd_shuffle_xor(v, 1));
    return v;
}

inline float qsa_half16_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

kernel void qsa_prefill_flash_attention_gqa8(
    device const float *q_normed [[buffer(0)]],
    device const float *q_raw_gates [[buffer(1)]],
    device const uchar *kv_pool [[buffer(2)]],
    device const uint32_t *page_tables [[buffer(3)]],
    device const Q4LaneDesc *lanes [[buffer(4)]],
    device const uint32_t *sel_blocks [[buffer(5)]],
    device const uint32_t *sel_counts [[buffer(6)]],
    device float *attn_out [[buffer(7)]],
    constant Q4QsaParams &p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint kvh = tg_id.x;
    const uint row = tg_id.y;
    if (kvh >= Q4_QSA_KV_HEADS || row >= p.total_rows) return;

    const uint lane_idx = find_lane_for_row(lanes, p.n_lanes, row);
    const Q4LaneDesc ld = lanes[lane_idx];
    const uint pos = ld.start_pos + (row - ld.row_offset);
    const uint kv_len = pos + 1u;
    const uint qh_base = kvh * 8u;
    const uint sparse_cnt = p.use_sparse ? sel_counts[row] : 0u;

    // SMEM total = 4224 + 8448 + 2048 + 256 + 256 + 128 = 15360 B (<=16KB -> 2 TGs/core on Apple7!)
    threadgroup half  Q_tile[8u * 264u];
    threadgroup half  KV_tile[16u * 264u];
    threadgroup float tmp_buf[4u * 8u * 16u]; // 512 floats (S_part[4][8][16] & final O store staging)
    threadgroup half  P_tile[8u * 16u];
    threadgroup float D_alpha[64];
    threadgroup float m_sh[8];
    threadgroup float l_sh[8];
    threadgroup uint  tok_sh[16];

    // Each simdgroup permanently owns 64 cols of O[8, 256] in registers (8x8x8 = 16 floats/thread)!
    simdgroup_float8x8 o_acc[8];
    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
        o_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Load Q[8][256] once (128 threads x 4 float4s = 512 float4s = 2048 floats)
    device const float *q_base = q_normed + ulong(row) * 4096u + qh_base * 256u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        uint f4 = i * 128u + tid; // 0..511
        uint h = f4 >> 6;         // 0..7
        uint d = (f4 & 63u) * 4u; // 0,4,..,252
        *reinterpret_cast<threadgroup half4 *>(Q_tile + h * 264u + d) =
            half4(*reinterpret_cast<device const float4 *>(q_base + h * 256u + d));
    }
    if (tid < 8u) {
        m_sh[tid] = -INFINITY;
        l_sh[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Helper mapping for loading 16 KV tokens x 256 dims with 128 threads:
    //   each thread loads 1 token (kt = tid >> 3, 0..15) x 32 dims (kb = tid & 7, 0..7 -> 2 NVFP4 blocks of 16)
    const uint kt = tid >> 3;         // 0..15
    const uint kb = tid & 7u;         // 0..7 (dims kb*32 .. kb*32+31)
    const uint sg_d = sg * 64u;       // 0, 64, 128, 192
    const uint sm_h = tid >> 4;       // 0..7 (for softmax: 8 heads x 16 KV tokens!)
    const uint sm_j = tid & 15u;      // 0..15

    // Total number of 16-token KV tiles to process (dense or sparse!)
    const uint tail0 = (pos / Q4_INDEXER_BLK_TOKS) * Q4_INDEXER_BLK_TOKS;
    const uint tail_rem = kv_len - tail0;
    const uint n_sparse_tiles = (sparse_cnt + 3u) / 4u; // 4 blocks of 4 toks = 16 toks/tile
    const uint total_tiles = (sparse_cnt == 0u)
        ? ((kv_len + 15u) >> 4)
        : (n_sparse_tiles + ((tail_rem > 0u) ? 1u : 0u));

    device const uint32_t *blks = sel_blocks + ulong(row) * p.top_blocks;

    for (uint tile = 0u; tile < total_tiles; ++tile) {
        uint rem = 0u;
        if (sparse_cnt == 0u) {
            uint t0 = tile * 16u;
            rem = min(16u, kv_len - t0);
            if (tid < 16u) tok_sh[tid] = (tid < rem) ? (t0 + tid) : 0u;
        } else if (tile < n_sparse_tiles) {
            uint b0 = tile * 4u;
            uint nb = min(4u, sparse_cnt - b0);
            rem = nb * 4u;
            if (tid < 16u) {
                uint bi = tid >> 2;
                tok_sh[tid] = (bi < nb) ? (blks[b0 + bi] * 4u + (tid & 3u)) : 0u;
            }
        } else {
            rem = tail_rem;
            if (tid < 16u) tok_sh[tid] = (tid < rem) ? (tail0 + tid) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. Dequantize K[0..rem-1][256] into KV_tile[16][264]
        threadgroup half *k_dst = KV_tile + kt * 264u + kb * 32u;
        if (kt < rem) {
            uint t = tok_sh[kt];
            uint phys_page = page_tables[ld.page_offset + (t / Q4_KV_PAGE_TOKS)];
            uint tok_in_p = t % Q4_KV_PAGE_TOKS;
            device const uchar *k_vec = kv_pool + kv_vec_byte_offset(phys_page, p.qsa_layer_idx, tok_in_p, kvh, 0u);
            nvfp4_dequant16_to_tg(k_vec + kb * 16u + 0u, k_vec[Q4_NVFP4_CODE_BYTES + kb * 2u + 0u], k_dst +  0u);
            nvfp4_dequant16_to_tg(k_vec + kb * 16u + 8u, k_vec[Q4_NVFP4_CODE_BYTES + kb * 2u + 1u], k_dst + 16u);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) *reinterpret_cast<threadgroup half4 *>(k_dst + i * 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Hardware FP16 MMA: S_part[sg] = Q[8, sg_d..+63] @ K[16, sg_d..+63]^T
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kd = 0u; kd < 64u; kd += 8u) {
            simdgroup_half8x8 qm, km0, km1;
            simdgroup_load(qm,  Q_tile  + sg_d + kd, 264u);
            simdgroup_load(km0, KV_tile + 0u * 264u + sg_d + kd, 264u, ulong2(0u, 0u), true);
            simdgroup_load(km1, KV_tile + 8u * 264u + sg_d + kd, 264u, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(s0, qm, km0, s0);
            simdgroup_multiply_accumulate(s1, qm, km1, s1);
        }
        simdgroup_store(s0, tmp_buf + sg * 128u + 0u, 16u);
        simdgroup_store(s1, tmp_buf + sg * 128u + 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax across all 8 heads x 16 KV tokens simultaneously (128 threads!)
        {
            uint idx = sm_h * 16u + sm_j;
            float score = (sm_j < rem)
                ? ((tmp_buf[0u * 128u + idx] + tmp_buf[1u * 128u + idx]
                  + tmp_buf[2u * 128u + idx] + tmp_buf[3u * 128u + idx]) * p.attn_scale)
                : -INFINITY;
            float m_tile = qsa_half16_max(score);
            float m_old = m_sh[sm_h];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old > -1e30f) ? fast::exp(m_old - m_new) : 0.0f;
            float prob = (sm_j < rem) ? fast::exp(score - m_new) : 0.0f;
            float l_tile = qsa_half16_sum(prob);
            P_tile[idx] = half(prob);
            if (sm_j < 8u) {
                D_alpha[sm_h * 8u + sm_j] = (sm_j == sm_h) ? alpha : 0.0f;
            }
            if (sm_j == 0u) {
                m_sh[sm_h] = m_new;
                l_sh[sm_h] = fma(l_sh[sm_h], alpha, l_tile);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Dequantize V[0..rem-1][256] into KV_tile[16][264]
        if (kt < rem) {
            uint t = tok_sh[kt];
            uint phys_page = page_tables[ld.page_offset + (t / Q4_KV_PAGE_TOKS)];
            uint tok_in_p = t % Q4_KV_PAGE_TOKS;
            device const uchar *v_vec = kv_pool + kv_vec_byte_offset(phys_page, p.qsa_layer_idx, tok_in_p, kvh, 1u);
            nvfp4_dequant16_to_tg(v_vec + kb * 16u + 0u, v_vec[Q4_NVFP4_CODE_BYTES + kb * 2u + 0u], k_dst +  0u);
            nvfp4_dequant16_to_tg(v_vec + kb * 16u + 8u, v_vec[Q4_NVFP4_CODE_BYTES + kb * 2u + 1u], k_dst + 16u);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) *reinterpret_cast<threadgroup half4 *>(k_dst + i * 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Register-resident MMA: O = diag(alpha) @ O + P[8,16] @ V[16,256] (ZERO barriers inside!)
        simdgroup_half8x8 pm0, pm1;
        simdgroup_load(pm0, P_tile + 0u, 16u);
        simdgroup_load(pm1, P_tile + 8u, 16u);
        simdgroup_float8x8 da;
        simdgroup_load(da, D_alpha, 8u);

        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            simdgroup_float8x8 scaled;
            simdgroup_multiply(scaled, da, o_acc[c]);
            simdgroup_half8x8 v0, v1;
            simdgroup_load(v0, KV_tile + 0u * 264u + sg_d + c * 8u, 264u);
            simdgroup_load(v1, KV_tile + 8u * 264u + sg_d + c * 8u, 264u);
            simdgroup_multiply_accumulate(scaled, pm0, v0, scaled);
            simdgroup_multiply_accumulate(o_acc[c], pm1, v1, scaled);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Finalize: stage o_acc[0..7] through tmp_buf (4 passes of 2 tiles), normalize & fuse * sigmoid(gate)
    const uint out_s = tid >> 5;
    const uint out_l = tid & 31u;
    const uint out_h = out_l >> 2;
    const uint out_c4 = (out_l & 3u) * 4u;
    const float inv_l = (l_sh[out_h] > 0.0f) ? (1.0f / l_sh[out_h]) : 0.0f;
    #pragma unroll
    for (uint c2 = 0u; c2 < 4u; ++c2) {
        simdgroup_store(o_acc[c2 * 2u + 0u], tmp_buf + sg * 128u + 0u, 16u);
        simdgroup_store(o_acc[c2 * 2u + 1u], tmp_buf + sg * 128u + 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint d = out_s * 64u + c2 * 16u + out_c4;
        float4 ov = (*reinterpret_cast<threadgroup const float4 *>(tmp_buf + out_s * 128u + out_h * 16u + out_c4)) * inv_l;
        float4 gv = *reinterpret_cast<device const float4 *>(q_raw_gates + ulong(row) * 8192u + (qh_base + out_h) * 512u + 256u + d);
        float4 outv = float4(ov.x * q4_sigmoid(gv.x), ov.y * q4_sigmoid(gv.y),
                             ov.z * q4_sigmoid(gv.z), ov.w * q4_sigmoid(gv.w));
        *reinterpret_cast<device float4 *>(attn_out + ulong(row) * 4096u + (qh_base + out_h) * 256u + d) = outv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 6. Ultra-Fast Split-KV GQA-8 Hardware FP16 MMA Decode FlashAttention (M < 16):
//    Splits KV tiles across num_splits TGs to saturate all 24 M1 Max GPU cores
//    even at B=1..8 and 4K..32K context, with 8x fewer KV reads + uint2 NVFP4!
//    Grid: (2 KV heads, num_splits, M) TGs of 128 threads
// ----------------------------------------------------------------------------
kernel void qsa_decode_flash_attention_gqa8_split(
    device const float *q_normed [[buffer(0)]],
    device const uchar *kv_pool [[buffer(1)]],
    device const uint32_t *page_tables [[buffer(2)]],
    device const Q4LaneDesc *lanes [[buffer(3)]],
    device const uint32_t *sel_blocks [[buffer(4)]],
    device const uint32_t *sel_counts [[buffer(5)]],
    device float *split_o [[buffer(6)]],      // [M, num_splits, 16, 256]
    device float2 *split_ml [[buffer(7)]],    // [M, num_splits, 16] (m, l)
    constant Q4QsaParams &p [[buffer(8)]],
    constant uint32_t &num_splits [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint kvh = tg_id.x;
    const uint split_id = tg_id.y;
    const uint row = tg_id.z;
    if (kvh >= Q4_QSA_KV_HEADS || split_id >= num_splits || row >= p.total_rows) return;

    const uint lane_idx = find_lane_for_row(lanes, p.n_lanes, row);
    const Q4LaneDesc ld = lanes[lane_idx];
    const uint pos = ld.start_pos + (row - ld.row_offset);
    const uint kv_len = pos + 1u;
    const uint qh_base = kvh * 8u;
    const uint sparse_cnt = p.use_sparse ? sel_counts[row] : 0u;

    const uint tail0 = (pos / Q4_INDEXER_BLK_TOKS) * Q4_INDEXER_BLK_TOKS;
    const uint tail_rem = kv_len - tail0;
    const uint n_sparse_tiles = (sparse_cnt + 3u) / 4u;
    const uint total_tiles = (sparse_cnt == 0u)
        ? ((kv_len + 15u) >> 4)
        : (n_sparse_tiles + ((tail_rem > 0u) ? 1u : 0u));

    const uint tiles_per_split = (total_tiles + num_splits - 1u) / num_splits;
    const uint tile_begin = split_id * tiles_per_split;
    const uint tile_end = min(total_tiles, tile_begin + tiles_per_split);

    const ulong ml_base = (ulong(row) * num_splits + split_id) * Q4_QSA_Q_HEADS + qh_base;
    const ulong o_base = ml_base * 256u;

    if (tile_begin >= tile_end) {
        if (tid < 8u) split_ml[ml_base + tid] = float2(-INFINITY, 0.0f);
        return;
    }

    threadgroup half  Q_tile[8u * 264u];
    threadgroup half  KV_tile[16u * 264u];
    threadgroup float tmp_buf[4u * 8u * 16u];
    threadgroup half  P_tile[8u * 16u];
    threadgroup float D_alpha[64];
    threadgroup float m_sh[8];
    threadgroup float l_sh[8];
    threadgroup uint  tok_sh[16];

    simdgroup_float8x8 o_acc[8];
    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
        o_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    device const float *q_base = q_normed + ulong(row) * 4096u + qh_base * 256u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        uint f4 = i * 128u + tid;
        uint h = f4 >> 6;
        uint d = (f4 & 63u) * 4u;
        *reinterpret_cast<threadgroup half4 *>(Q_tile + h * 264u + d) =
            half4(*reinterpret_cast<device const float4 *>(q_base + h * 256u + d));
    }
    if (tid < 8u) {
        m_sh[tid] = -INFINITY;
        l_sh[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kt = tid >> 3;
    const uint kb = tid & 7u;
    const uint sg_d = sg * 64u;
    const uint sm_h = tid >> 4;
    const uint sm_j = tid & 15u;

    device const uint32_t *blks = sel_blocks + ulong(row) * p.top_blocks;

    for (uint tile = tile_begin; tile < tile_end; ++tile) {
        uint rem = 0u;
        if (sparse_cnt == 0u) {
            uint t0 = tile * 16u;
            rem = min(16u, kv_len - t0);
            if (tid < 16u) tok_sh[tid] = (tid < rem) ? (t0 + tid) : 0u;
        } else if (tile < n_sparse_tiles) {
            uint b0 = tile * 4u;
            uint nb = min(4u, sparse_cnt - b0);
            rem = nb * 4u;
            if (tid < 16u) {
                uint bi = tid >> 2;
                tok_sh[tid] = (bi < nb) ? (blks[b0 + bi] * 4u + (tid & 3u)) : 0u;
            }
        } else {
            rem = tail_rem;
            if (tid < 16u) tok_sh[tid] = (tid < rem) ? (tail0 + tid) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half *k_dst = KV_tile + kt * 264u + kb * 32u;
        if (kt < rem) {
            uint t = tok_sh[kt];
            uint phys_page = page_tables[ld.page_offset + (t / Q4_KV_PAGE_TOKS)];
            uint tok_in_p = t % Q4_KV_PAGE_TOKS;
            device const uchar *k_vec = kv_pool + kv_vec_byte_offset(phys_page, p.qsa_layer_idx, tok_in_p, kvh, 0u);
            nvfp4_dequant16_to_tg(k_vec + kb * 16u + 0u, k_vec[Q4_NVFP4_CODE_BYTES + kb * 2u + 0u], k_dst +  0u);
            nvfp4_dequant16_to_tg(k_vec + kb * 16u + 8u, k_vec[Q4_NVFP4_CODE_BYTES + kb * 2u + 1u], k_dst + 16u);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) *reinterpret_cast<threadgroup half4 *>(k_dst + i * 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kd = 0u; kd < 64u; kd += 8u) {
            simdgroup_half8x8 qm, km0, km1;
            simdgroup_load(qm,  Q_tile  + sg_d + kd, 264u);
            simdgroup_load(km0, KV_tile + 0u * 264u + sg_d + kd, 264u, ulong2(0u, 0u), true);
            simdgroup_load(km1, KV_tile + 8u * 264u + sg_d + kd, 264u, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(s0, qm, km0, s0);
            simdgroup_multiply_accumulate(s1, qm, km1, s1);
        }
        simdgroup_store(s0, tmp_buf + sg * 128u + 0u, 16u);
        simdgroup_store(s1, tmp_buf + sg * 128u + 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint idx = sm_h * 16u + sm_j;
            float score = (sm_j < rem)
                ? ((tmp_buf[0u * 128u + idx] + tmp_buf[1u * 128u + idx]
                  + tmp_buf[2u * 128u + idx] + tmp_buf[3u * 128u + idx]) * p.attn_scale)
                : -INFINITY;
            float m_tile = qsa_half16_max(score);
            float m_old = m_sh[sm_h];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old > -1e30f) ? fast::exp(m_old - m_new) : 0.0f;
            float prob = (sm_j < rem) ? fast::exp(score - m_new) : 0.0f;
            float l_tile = qsa_half16_sum(prob);
            P_tile[idx] = half(prob);
            if (sm_j < 8u) {
                D_alpha[sm_h * 8u + sm_j] = (sm_j == sm_h) ? alpha : 0.0f;
            }
            if (sm_j == 0u) {
                m_sh[sm_h] = m_new;
                l_sh[sm_h] = fma(l_sh[sm_h], alpha, l_tile);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kt < rem) {
            uint t = tok_sh[kt];
            uint phys_page = page_tables[ld.page_offset + (t / Q4_KV_PAGE_TOKS)];
            uint tok_in_p = t % Q4_KV_PAGE_TOKS;
            device const uchar *v_vec = kv_pool + kv_vec_byte_offset(phys_page, p.qsa_layer_idx, tok_in_p, kvh, 1u);
            nvfp4_dequant16_to_tg(v_vec + kb * 16u + 0u, v_vec[Q4_NVFP4_CODE_BYTES + kb * 2u + 0u], k_dst +  0u);
            nvfp4_dequant16_to_tg(v_vec + kb * 16u + 8u, v_vec[Q4_NVFP4_CODE_BYTES + kb * 2u + 1u], k_dst + 16u);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) *reinterpret_cast<threadgroup half4 *>(k_dst + i * 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 pm0, pm1;
        simdgroup_load(pm0, P_tile + 0u, 16u);
        simdgroup_load(pm1, P_tile + 8u, 16u);
        simdgroup_float8x8 da;
        simdgroup_load(da, D_alpha, 8u);

        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            simdgroup_float8x8 scaled;
            simdgroup_multiply(scaled, da, o_acc[c]);
            simdgroup_half8x8 v0, v1;
            simdgroup_load(v0, KV_tile + 0u * 264u + sg_d + c * 8u, 264u);
            simdgroup_load(v1, KV_tile + 8u * 264u + sg_d + c * 8u, 264u);
            simdgroup_multiply_accumulate(scaled, pm0, v0, scaled);
            simdgroup_multiply_accumulate(o_acc[c], pm1, v1, scaled);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 8u) {
        split_ml[ml_base + tid] = float2(m_sh[tid], l_sh[tid]);
    }
    const uint out_s = tid >> 5;
    const uint out_l = tid & 31u;
    const uint out_h = out_l >> 2;
    const uint out_c4 = (out_l & 3u) * 4u;
    #pragma unroll
    for (uint c2 = 0u; c2 < 4u; ++c2) {
        simdgroup_store(o_acc[c2 * 2u + 0u], tmp_buf + sg * 128u + 0u, 16u);
        simdgroup_store(o_acc[c2 * 2u + 1u], tmp_buf + sg * 128u + 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint d = out_s * 64u + c2 * 16u + out_c4;
        *reinterpret_cast<device float4 *>(split_o + o_base + out_h * 256u + d) =
            *reinterpret_cast<threadgroup const float4 *>(tmp_buf + out_s * 128u + out_h * 16u + out_c4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 7. qsa_decode_split_reduce:
//    Merges Split-KV partials with exact log-sum-exp and fuses * sigmoid(gate)!
//    Grid: (16 Q heads, M) TGs of 256 threads
// ----------------------------------------------------------------------------
kernel void qsa_decode_split_reduce(
    device const float *split_o [[buffer(0)]],
    device const float2 *split_ml [[buffer(1)]],
    device const float *q_raw_gates [[buffer(2)]],
    device float *attn_out [[buffer(3)]],
    constant Q4QsaParams &p [[buffer(4)]],
    constant uint32_t &num_splits [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint qh = tg_id.x;
    const uint row = tg_id.y;
    if (qh >= Q4_QSA_Q_HEADS || row >= p.total_rows) return;

    float m_max = -INFINITY;
    for (uint s = 0u; s < num_splits; ++s) {
        float2 ml = split_ml[(ulong(row) * num_splits + s) * Q4_QSA_Q_HEADS + qh];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (uint s = 0u; s < num_splits; ++s) {
        ulong idx = (ulong(row) * num_splits + s) * Q4_QSA_Q_HEADS + qh;
        float2 ml = split_ml[idx];
        if (ml.y > 0.0f) {
            float w = fast::exp(ml.x - m_max);
            l_tot = fma(ml.y, w, l_tot);
            o_tot = fma(split_o[idx * 256u + tid], w, o_tot);
        }
    }
    float res = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    float gate_v = q_raw_gates[ulong(row) * 8192u + qh * 512u + 256u + tid];
    attn_out[ulong(row) * 4096u + qh * 256u + tid] = res * q4_sigmoid(gate_v);
}

// ----------------------------------------------------------------------------
// 8. qsa_attention_tiles: attention of one row and one KV head, its 8 query heads over tiles of 16 tokens
//
// Keys and values go from the KV pages straight into registers: keys as the left operand of keys x queries, values as the
// right one of weights x values. Only the four simdgroups' shares of the scores (64 dimensions each) meet in threadgroup
// memory, with one barrier a tile. Sums are in fp32.
//
// Lane (fm, fn) has token fm and dimensions 16 j + 2 s + i, j = fn / 2, in step s: a byte of codes and its scale.
// Grid: (2 KV heads, num_splits, rows) threadgroups of 4 simdgroups. With one split the gated output is written at once,
// else qsa_decode_split_reduce puts the splits together.
// ----------------------------------------------------------------------------
#define QSA_UNROLL _Pragma("clang loop unroll(full)")

inline float2 qsa_mac(float2 acc, float2 a, float2 b) {
    simdgroup_float8x8 ma, mb, mc, md;
    reinterpret_cast<thread float2 &>(ma.thread_elements()) = a;
    reinterpret_cast<thread float2 &>(mb.thread_elements()) = b;
    reinterpret_cast<thread float2 &>(mc.thread_elements()) = acc;
    simdgroup_multiply_accumulate(md, ma, mb, mc);
    return reinterpret_cast<thread float2 &>(md.thread_elements());
}

// A lane's 16 values of a stored vector.
struct QsaCodes {
    ushort4 c[2];
    float scale;
    static QsaCodes load(device const uchar *vec, uint group) {
        device const packed_uchar4 *c = reinterpret_cast<device const packed_uchar4 *>(vec) + group * 2u;
        return QsaCodes{{ushort4(c[0]), ushort4(c[1])}, q4_nvfp4_scale_from_byte(vec[Q4_NVFP4_CODE_BYTES + group])};
    }
    float2 value(threadgroup const half2 *table, uint s) const thread { return float2(table[c[s >> 2][s & 3u]]) * scale; }
};

[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_attention_tiles(
    device const float *q_normed [[buffer(0)]],    // [M, 16, 256]
    device const uchar *kv_pool [[buffer(1)]],
    device const uint32_t *page_tables [[buffer(2)]],
    device const Q4LaneDesc *lanes [[buffer(3)]],
    device const uint32_t *sel_blocks [[buffer(4)]],
    device const uint32_t *sel_counts [[buffer(5)]],
    device float *split_o [[buffer(6)]],           // [M, num_splits, 16, 256]
    device float2 *split_ml [[buffer(7)]],         // [M, num_splits, 16]: largest score, sum of exp(score - largest)
    constant Q4QsaParams &p [[buffer(8)]],
    constant uint32_t &num_splits [[buffer(9)]],
    device const float *q_raw_gates [[buffer(10)]], // [M, 16, 512], gates at 256
    device float *attn_out [[buffer(11)]],          // [M, 16, 256]
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint kvh = tg.x, split = tg.y, row = tg.z;
    const Q4LaneDesc ld = lanes[find_lane_for_row(lanes, p.n_lanes, row)];
    const uint pos = ld.start_pos + (row - ld.row_offset), kv_len = pos + 1u;
    const uint sparse = p.use_sparse ? sel_counts[row] : 0u;
    // The selected blocks come first, then the tokens of the block that is not complete.
    const uint tail0 = (pos / Q4_INDEXER_BLK_TOKS) * Q4_INDEXER_BLK_TOKS, sparse_tiles = (sparse + 3u) / 4u;
    const uint total = sparse == 0u ? (kv_len + 15u) >> 4 : sparse_tiles + 1u;
    const uint each = (total + num_splits - 1u) / num_splits, begin = split * each, end = min(total, begin + each);

    const uint fm = ((lane >> 2) & 4u) | ((lane >> 1) & 3u), fn = ((lane >> 1) & 4u) | ((lane & 1u) << 1), group = sg * 4u + (fn >> 1);
    const uint ml = (row * num_splits + split) * Q4_QSA_Q_HEADS + kvh * 8u;
    if (begin >= end) {
        if (tid < 8) split_ml[ml + tid] = float2(-INFINITY, 0.0f);
        return;
    }

    threadgroup half2 table[256]; // both values of a byte of codes
    threadgroup float parts[2][4][2][8][8]; // [tile parity, simdgroup, half of the tile, token, head]
    for (uint c = tid; c < 256u; c += 128u) table[c] = half2(half(kNvfp4Table[c & 15u]), half(kNvfp4Table[c >> 4]));

    // Queries fn and fn + 1 at the dimensions of inner index fm.
    float2 q[8];
    device const float *own = q_normed + row * 4096u + (kvh * 8u + fn) * 256u + sg * 64u + 16u * (fm >> 1) + (fm & 1u);
    QSA_UNROLL
    for (uint s = 0u; s < 8u; ++s) q[s] = float2(own[2u * s], own[256u + 2u * s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 out[8];
    QSA_UNROLL
    for (uint s = 0u; s < 8u; ++s) out[s] = float2(0.0f);
    float top = -1e30f, sum = 0.0f; // of head fm
    for (uint tile = begin; tile < end; ++tile) {
        // The lane's token in each half of the tile; past the last one it reads the last one, without weight.
        uint count, token[2];
        if (sparse == 0u) {
            count = min(16u, kv_len - tile * 16u);
            QSA_UNROLL
            for (uint u = 0u; u < 2u; ++u) token[u] = tile * 16u + min(u * 8u + fm, count - 1u);
        } else if (tile < sparse_tiles) {
            const uint blocks = min(4u, sparse - tile * 4u);
            count = blocks * 4u;
            QSA_UNROLL
            for (uint u = 0u; u < 2u; ++u)
                token[u] = sel_blocks[row * p.top_blocks + tile * 4u + min(u * 2u + (fm >> 2), blocks - 1u)] * 4u + (fm & 3u);
        } else {
            count = kv_len - tail0;
            QSA_UNROLL
            for (uint u = 0u; u < 2u; ++u) token[u] = tail0 + min(u * 8u + fm, count - 1u);
        }
        device const uchar *vec[2];
        QSA_UNROLL
        for (uint u = 0u; u < 2u; ++u)
            vec[u] = kv_pool + kv_vec_byte_offset(page_tables[ld.page_offset + token[u] / Q4_KV_PAGE_TOKS], p.qsa_layer_idx,
                                                  token[u] % Q4_KV_PAGE_TOKS, kvh, 0u);

        threadgroup float (&mine)[2][8][8] = parts[tile & 1u][sg];
        QsaCodes k[2];
        QSA_UNROLL
        for (uint u = 0u; u < 2u; ++u) k[u] = QsaCodes::load(vec[u], group);
        QSA_UNROLL
        for (uint u = 0u; u < 2u; ++u) {
            float2 acc = float2(0.0f);
            QSA_UNROLL
            for (uint s = 0u; s < 8u; ++s) acc = qsa_mac(acc, k[u].value(table, s), q[s]);
            mine[u][fm][fn] = acc.x;
            mine[u][fm][fn + 1u] = acc.y;
        }
        QSA_UNROLL
        for (uint u = 0u; u < 2u; ++u) k[u] = QsaCodes::load(vec[u] + Q4_NVFP4_VEC_BYTES, group); // the values
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Scores of head fm and tokens fn, fn + 1 of each half.
        threadgroup const float (&all)[4][2][8][8] = parts[tile & 1u];
        float2 score[2];
        QSA_UNROLL
        for (uint u = 0u; u < 2u; ++u)
            QSA_UNROLL
            for (uint i = 0u; i < 2u; ++i) {
                const uint t = fn + i;
                const float v = (all[0][u][t][fm] + all[1][u][t][fm]) + (all[2][u][t][fm] + all[3][u][t][fm]);
                score[u][i] = u * 8u + t < count ? v * p.attn_scale : -1e30f;
            }
        float most = max(max(score[0].x, score[0].y), max(score[1].x, score[1].y));
        most = max(most, simd_shuffle_xor(most, ushort(1)));
        most = max(most, simd_shuffle_xor(most, ushort(8)));
        most = max(most, top);
        const float keep = top > -1e29f ? fast::exp(top - most) : 0.0f;
        float2 weight[2];
        QSA_UNROLL
        for (uint u = 0u; u < 2u; ++u)
            QSA_UNROLL
            for (uint i = 0u; i < 2u; ++i) weight[u][i] = score[u][i] > -1e29f ? fast::exp(score[u][i] - most) : 0.0f;
        float added = (weight[0].x + weight[0].y) + (weight[1].x + weight[1].y);
        added += simd_shuffle_xor(added, ushort(1));
        added += simd_shuffle_xor(added, ushort(8));
        sum = fma(sum, keep, added);
        top = most;

        QSA_UNROLL
        for (uint s = 0u; s < 8u; ++s) {
            float2 acc = out[s] * keep;
            QSA_UNROLL
            for (uint u = 0u; u < 2u; ++u) acc = qsa_mac(acc, weight[u], k[u].value(table, s));
            out[s] = acc;
        }
    }

    const uint at = fm * 256u + group * 16u;
    if (num_splits == 1u) {
        device const float *gate = q_raw_gates + row * 8192u + (kvh * 8u + fm) * 512u + 256u + group * 16u;
        device float *to = attn_out + row * 4096u + kvh * 8u * 256u + at;
        const float scale = 1.0f / sum;
        QSA_UNROLL
        for (uint s = 0u; s < 8u; ++s)
            QSA_UNROLL
            for (uint i = 0u; i < 2u; ++i) to[2u * s + i] = out[s][i] * scale * q4_sigmoid(gate[2u * s + i]);
        return;
    }
    if (sg == 0 && fn == 0u) split_ml[ml + fm] = float2(top, sum);
    device float *to = split_o + ml * 256u + at;
    QSA_UNROLL
    for (uint s = 0u; s < 8u; ++s)
        QSA_UNROLL
        for (uint i = 0u; i < 2u; ++i) to[2u * s + i] = out[s][i];
}
