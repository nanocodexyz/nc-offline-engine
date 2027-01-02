#include "qwen4_common.h"

// ============================================================================
// DFlash2 drafter: sliding-window attention of a drafted block, split over the window
// ============================================================================

constant constexpr uint kDraftTile = 32u;    // tokens a step of the loop
constant constexpr uint kDraftQueries = 32u; // 4 query heads x 8 rows of a threadgroup, one head a simdgroup

// Each split adds up its share of the tokens: first those in the ring, oldest first, then the block's own.
// Grid: (4, splits) TGs of 128 threads.
kernel void draft_attention_split(
    device const float *q_buf [[buffer(0)]],   // [rows, 2048]
    device const float *k_buf [[buffer(1)]],   // [rows, 256]
    device const float *v_buf [[buffer(2)]],   // [rows, 256]
    device const ushort *ring_k [[buffer(3)]], // [slots, 5, 2048, 2, 128] BF16
    device const ushort *ring_v [[buffer(4)]],
    device float *split_o [[buffer(5)]],       // [splits, 16 heads, 8 rows, 128]
    device float2 *split_ml [[buffer(6)]],     // [splits, 16 heads, 8 rows]: largest score, sum of exp(score - largest)
    constant Q4DFlashParams &p [[buffer(7)]],
    constant uint &splits [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint D = Q4_DFLASH_HEAD_DIM, W = Q4_DFLASH_WINDOW;
    const uint qh = tg_id.x * 4u + sg, split = tg_id.y, kvh = tg_id.x >> 1;
    const uint first = (p.context_len >= W - 1u) ? (p.context_len - (W - 1u)) : 0u;
    const uint n_ctx = p.context_len - first, n_tokens = n_ctx + p.n_rows;
    const uint tiles = (n_tokens + kDraftTile - 1u) / kDraftTile;
    const ulong ring_base = (ulong(p.slot_id) * Q4_DFLASH_LAYERS + p.layer_idx) * (W * Q4_DFLASH_KV_HEADS * D);

    threadgroup half Q[kDraftQueries * D];
    threadgroup half KV[kDraftTile * D];
    threadgroup float P[kDraftQueries * kDraftTile];
    threadgroup float A[4u * 64u];

    for (uint i = tid; i < kDraftQueries * D; i += 128u) {
        const uint query = i / D, row = query & 7u, head = tg_id.x * 4u + (query >> 3);
        Q[i] = (row < p.n_rows) ? half(q_buf[ulong(row) * 2048u + head * D + (i % D)]) : 0.0h;
    }

    float m[8], l[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) { m[r] = -INFINITY; l[r] = 0.0f; }
    simdgroup_float8x8 o[16];
    #pragma unroll
    for (uint c = 0u; c < 16u; ++c) o[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half *own_q = Q + sg * 8u * D;
    threadgroup float *own_p = P + sg * 8u * kDraftTile;
    threadgroup float *own_a = A + sg * 64u;

    for (uint tile = split; tile < tiles; tile += splits) {
        const uint t0 = tile * kDraftTile;
        for (uint pass = 0u; pass < 2u; ++pass) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint t = t0 + (tid >> 2), d0 = (tid & 3u) * 32u;
            threadgroup half *dst = KV + (tid >> 2) * D + d0;
            if (t < n_ctx) {
                device const ushort *ring = pass ? ring_v : ring_k;
                device const uint *src = reinterpret_cast<device const uint *>(
                    ring + ring_base + (ulong((first + t) % W) * Q4_DFLASH_KV_HEADS + kvh) * D + d0);
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    const uint v = src[i];
                    dst[2u * i] = half(as_type<float>(v << 16));
                    dst[2u * i + 1u] = half(as_type<float>(v & 0xFFFF0000u));
                }
            } else {
                device const float *src = (pass ? v_buf : k_buf) + ulong(min(t, n_tokens - 1u) - n_ctx) * 256u + kvh * D + d0;
                #pragma unroll
                for (uint i = 0u; i < 32u; ++i) dst[i] = (t < n_tokens) ? half(src[i]) : 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (pass == 0u) {
                simdgroup_float8x8 s[4];
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) s[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (uint d = 0u; d < D; d += 8u) {
                    simdgroup_half8x8 qm;
                    simdgroup_load(qm, own_q + d, D);
                    #pragma unroll
                    for (uint b = 0u; b < 4u; ++b) {
                        simdgroup_half8x8 km;
                        simdgroup_load(km, KV + b * 8u * D + d, D, ulong2(0u, 0u), true);
                        simdgroup_multiply_accumulate(s[b], qm, km, s[b]);
                    }
                }
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) simdgroup_store(s[b], own_p + b * 8u, kDraftTile);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                // A lane takes a token. A row sees itself, the rows before it and the window's tokens before those.
                const uint at = first + t0 + lane;
                float alpha[8];
                bool rescale = false;
                for (uint r = 0u; r < 8u; ++r) {
                    const uint pos = p.context_len + r;
                    const bool seen = t0 + lane < n_tokens && at <= pos && at + (W - 1u) >= pos;
                    const float score = seen ? own_p[r * kDraftTile + lane] * p.attn_scale : -INFINITY;
                    const float top = max(m[r], simd_max(score));
                    const bool none = (top == -INFINITY);
                    const float w = (seen && !none) ? fast::exp(score - top) : 0.0f;
                    alpha[r] = (m[r] == -INFINITY) ? 1.0f : fast::exp(m[r] - top);
                    rescale = rescale || (alpha[r] != 1.0f);
                    own_p[r * kDraftTile + lane] = w;
                    l[r] = fma(l[r], alpha[r], simd_sum(w));
                    m[r] = top;
                }
                if (rescale) {
                    own_a[lane] = 0.0f;
                    own_a[32u + lane] = 0.0f;
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    // By constant index: alpha[lane] came out wrong on an M1 Max.
                    #pragma unroll
                    for (uint r = 0u; r < 8u; ++r) {
                        if (lane == r) own_a[r * 9u] = alpha[r];
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_float8x8 da;
                    simdgroup_load(da, own_a, 8u);
                    #pragma unroll
                    for (uint c = 0u; c < 16u; ++c) {
                        simdgroup_float8x8 scaled;
                        simdgroup_multiply(scaled, da, o[c]);
                        o[c] = scaled;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    simdgroup_float8x8 pm;
                    simdgroup_load(pm, own_p + b * 8u, kDraftTile);
                    #pragma unroll
                    for (uint c = 0u; c < 16u; ++c) {
                        simdgroup_half8x8 vm;
                        simdgroup_load(vm, KV + (b * 8u * D + c * 8u), D);
                        simdgroup_multiply_accumulate(o[c], pm, vm, o[c]);
                    }
                }
            }
        }
    }

    const ulong base = (ulong(split) * Q4_DFLASH_Q_HEADS + qh) * 8u;
    if (lane < 8u) split_ml[base + lane] = float2(m[lane], l[lane]);
    #pragma unroll
    for (uint c = 0u; c < 16u; ++c) simdgroup_store(o[c], split_o + base * D + c * 8u, D);
}

// Adds the splits up. Grid: (16 heads, rows) TGs of 128 threads.
kernel void draft_attention_reduce(
    device const float *split_o [[buffer(0)]],
    device const float2 *split_ml [[buffer(1)]],
    device float *attn_out [[buffer(2)]],      // [rows, 2048]
    constant uint &splits [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint query = tg_id.x * 8u + tg_id.y;
    float top = -INFINITY;
    for (uint s = 0u; s < splits; ++s) top = max(top, split_ml[s * 128u + query].x);
    float weight = 0.0f, sum = 0.0f;
    for (uint s = 0u; s < splits; ++s) {
        const float2 ml = split_ml[s * 128u + query];
        if (ml.y > 0.0f) {
            const float w = fast::exp(ml.x - top);
            weight = fma(ml.y, w, weight);
            sum = fma(split_o[(ulong(s) * 128u + query) * 128u + tid], w, sum);
        }
    }
    attn_out[ulong(tg_id.y) * 2048u + tg_id.x * 128u + tid] = (weight > 0.0f) ? sum / weight : 0.0f;
}
