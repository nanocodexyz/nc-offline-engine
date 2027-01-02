#include "qwen4_common.h"

// ============================================================================
// Turbo Apple7 Qwen4 MoE (256 experts, top-8, IQ4_XS gate+up / Q4_K down,
// Q8_0 shared expert) AND DFlash2 5-Layer Sliding-Window Draft Model Kernels
// - Fast router split (GEMM/SplitK-MatVec + top8/shexp_gate)
// - Parallel O(N/256) atomic+SIMD bucket sort
// - Zero-spill vectorized decode (M=1) & deduplicated batched (M=2..15) MoE
// - Hardware FP16 MMA bucketed prefill MoE (BM=16, BN=64, BK=32)
// - Template-specialized Q8_0 shared expert & fused DFlash2 SwiGLU + 4-tok GQA
// ============================================================================

struct Q4SortedRoute {
    uint32_t row;
    uint32_t rank;
    float weight;
};

inline float moe_dot4(float4 a, float4 b) {
    return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, a.w * b.w)));
}

inline float4 moe_iq4_lookup4(uchar4 idx) {
    return float4(float(kValuesIQ4NL[idx.x]), float(kValuesIQ4NL[idx.y]),
                  float(kValuesIQ4NL[idx.z]), float(kValuesIQ4NL[idx.w]));
}

inline half4 moe_iq4_lookup4_h(uchar4 idx) {
    return half4(half(kValuesIQ4NL[idx.x]), half(kValuesIQ4NL[idx.y]),
                 half(kValuesIQ4NL[idx.z]), half(kValuesIQ4NL[idx.w]));
}

// ----------------------------------------------------------------------------
// 1. moe_topk8_and_shexp_gate:
//    Takes precomputed router logits [M, 256] (from fast SplitK-MatVec or MMA GEMM)
//    and computes top-8 softmax renorm + shared expert gate sigmoid(dot(X, shexp_gate_w)).
//    Grid: M TGs of 256 threads
// ----------------------------------------------------------------------------
kernel void moe_topk8_and_shexp_gate(
    device const float *X [[buffer(0)]],             // [M, 2048]
    device const float *router_logits [[buffer(1)]], // [M, 256]
    device const float *shexp_gate_w [[buffer(2)]],  // [2048] F32
    device uint32_t *expert_ids [[buffer(3)]],       // [M, 8]
    device float *expert_weights [[buffer(4)]],      // [M, 8]
    device float *shexp_gate_out [[buffer(5)]],      // [M]
    constant Q4MoeParams &p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.M) return;

    // 1. Shared expert scalar gate via vectorized float4 (2048 / 4 = 512 float4s -> 2/thread!)
    device const float4 *xr4 = reinterpret_cast<device const float4 *>(X + ulong(row) * p.hidden);
    device const float4 *gw4 = reinterpret_cast<device const float4 *>(shexp_gate_w);
    float sh_dot = moe_dot4(xr4[tid], gw4[tid]) + moe_dot4(xr4[tid + 256u], gw4[tid + 256u]);
    float sg_sh = simd_sum(sh_dot);
    threadgroup float sh_red[8];
    if (lane == 0u) sh_red[sg] = sg_sh;

    // Load router logits into threadgroup memory simultaneously
    threadgroup float scores[256];
    scores[tid] = router_logits[ulong(row) * 256u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = (sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3])
                    + (sh_red[4] + sh_red[5] + sh_red[6] + sh_red[7]);
        shexp_gate_out[row] = q4_sigmoid(total);
    }

    // 2. Simdgroup 0 selects top-8 descending (tie-break: lowest expert id) + softmax renorm
    if (sg == 0u) {
        float lane_s[8];
        #pragma unroll
        for (uint slot = 0u; slot < 8u; ++slot) lane_s[slot] = scores[lane + 32u * slot];

        threadgroup float top_s[8];
        device uint32_t *dst_id = expert_ids + ulong(row) * p.top_k;
        device float *dst_w = expert_weights + ulong(row) * p.top_k;

        #pragma unroll
        for (uint rank = 0u; rank < 8u; ++rank) {
            float best = -INFINITY;
            uint best_slot = 0u;
            #pragma unroll
            for (uint slot = 0u; slot < 8u; ++slot) {
                if (lane_s[slot] > best) { best = lane_s[slot]; best_slot = slot; }
            }
            float row_best = simd_max(best);
            uint cand = (best == row_best) ? (lane + 32u * best_slot) : 0xFFFFFFFFu;
            uint winner = simd_min(cand);
            if (cand == winner) lane_s[best_slot] = -INFINITY;
            if (lane == 0u) {
                top_s[rank] = row_best;
                dst_id[rank] = winner;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float max_s = top_s[0];
        float my_e = (lane < 8u) ? fast::exp(top_s[lane] - max_s) : 0.0f;
        float denom = simd_sum(my_e);
        if (lane < 8u) {
            dst_w[lane] = my_e / denom;
        }
    }
}

// ----------------------------------------------------------------------------
// 2. M=1 Decode Routed MoE (Vectorized, 2 out_c rows/simdgroup, 64 threads/TG!)
//    Stage A: Fused IQ4_XS Gate + Up + SwiGLU
//    Grid: (512 / 4, M * 8) TGs of 64 threads
// ----------------------------------------------------------------------------
kernel void moe_decode_gate_up_swiglu_iq4xs(
    device const uchar *gate_exps [[buffer(0)]],     // IQ4_XS [256, 512, 2048]
    device const uchar *up_exps [[buffer(1)]],       // IQ4_XS [256, 512, 2048]
    device const float *X [[buffer(2)]],             // [M, 2048]
    device const uint32_t *expert_ids [[buffer(3)]], // [M, 8]
    device float *inter [[buffer(4)]],               // [M * 8, 512]
    constant Q4MoeParams &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint out0 = tg_id.x * 4u + sg * 2u;
    const uint route = tg_id.y;
    if (out0 >= p.ffn_dim || route >= p.M * p.top_k) return;

    const uint row = route / p.top_k;
    const uint eid = expert_ids[route];
    const uint nb = p.hidden / 256u; // 8
    const ulong base_off = (ulong(eid) * p.ffn_dim + out0) * nb;

    device const BlockIQ4_XS *gw0 = reinterpret_cast<device const BlockIQ4_XS *>(gate_exps) + base_off;
    device const BlockIQ4_XS *uw0 = reinterpret_cast<device const BlockIQ4_XS *>(up_exps) + base_off;
    device const BlockIQ4_XS *gw1 = gw0 + nb;
    device const BlockIQ4_XS *uw1 = uw0 + nb;
    device const float *xr = X + ulong(row) * p.hidden;

    const uint ib = lane >> 2;        // 0..7
    const uint j = (lane & 3u) * 4u;  // 0, 4, 8, 12
    const uint sl_idx = ib >> 1;
    const uint sl_sh = 4u * (ib & 1u);
    const uint sh_sh = 2u * ib;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint c0 = b * 256u + ib * 32u + j;
        float4 xa  = *reinterpret_cast<device const float4 *>(xr + c0);
        float4 xbb = *reinterpret_cast<device const float4 *>(xr + c0 + 16u);

        // Row 0 Gate + Up
        {
            device const BlockIQ4_XS &gb = gw0[b];
            uint gls = ((gb.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((gb.scales_h >> sh_sh) & 3u) << 4);
            float gdl = float(gb.d) * float(int(gls) - 32);
            uchar4 gq = *reinterpret_cast<device const uchar4 *>(gb.qs + ib * 16u + j);
            g0 = fma(gdl, moe_dot4(moe_iq4_lookup4(gq & 0x0Fu), xa) + moe_dot4(moe_iq4_lookup4(gq >> 4), xbb), g0);

            device const BlockIQ4_XS &ub = uw0[b];
            uint uls = ((ub.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((ub.scales_h >> sh_sh) & 3u) << 4);
            float udl = float(ub.d) * float(int(uls) - 32);
            uchar4 uq = *reinterpret_cast<device const uchar4 *>(ub.qs + ib * 16u + j);
            u0 = fma(udl, moe_dot4(moe_iq4_lookup4(uq & 0x0Fu), xa) + moe_dot4(moe_iq4_lookup4(uq >> 4), xbb), u0);
        }
        // Row 1 Gate + Up (reusing xa, xbb in registers!)
        {
            device const BlockIQ4_XS &gb = gw1[b];
            uint gls = ((gb.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((gb.scales_h >> sh_sh) & 3u) << 4);
            float gdl = float(gb.d) * float(int(gls) - 32);
            uchar4 gq = *reinterpret_cast<device const uchar4 *>(gb.qs + ib * 16u + j);
            g1 = fma(gdl, moe_dot4(moe_iq4_lookup4(gq & 0x0Fu), xa) + moe_dot4(moe_iq4_lookup4(gq >> 4), xbb), g1);

            device const BlockIQ4_XS &ub = uw1[b];
            uint uls = ((ub.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((ub.scales_h >> sh_sh) & 3u) << 4);
            float udl = float(ub.d) * float(int(uls) - 32);
            uchar4 uq = *reinterpret_cast<device const uchar4 *>(ub.qs + ib * 16u + j);
            u1 = fma(udl, moe_dot4(moe_iq4_lookup4(uq & 0x0Fu), xa) + moe_dot4(moe_iq4_lookup4(uq >> 4), xbb), u1);
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0u) {
        ulong dst = ulong(route) * p.ffn_dim + out0;
        inter[dst]      = q4_silu(g0) * u0;
        inter[dst + 1u] = q4_silu(g1) * u1;
    }
}

// Stage B (M=1): Q4_K Down + Weighted Sum across 8 experts (2 rows/sg, 64 threads/TG!)
// Grid: (2048 / 4, M) TGs of 64 threads
kernel void moe_decode_down_weighted_q4k(
    device const uchar *down_exps [[buffer(0)]],      // Q4_K [256, 2048, 512]
    device const float *inter [[buffer(1)]],          // [M * 8, 512]
    device const uint32_t *expert_ids [[buffer(2)]],  // [M, 8]
    device const float *expert_weights [[buffer(3)]], // [M, 8]
    device float *branch [[buffer(4)]],               // [M, 2048]
    constant Q4MoeParams &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint out0 = tg_id.x * 4u + sg * 2u;
    const uint row = tg_id.y;
    if (out0 >= p.hidden || row >= p.M) return;

    const uint nb = p.ffn_dim / 256u; // 2
    const uint chunk = lane >> 3;
    const uint l = (lane & 7u) * 4u;

    float tot0 = 0.0f, tot1 = 0.0f;

    for (uint rank = 0u; rank < p.top_k; ++rank) {
        uint route = row * p.top_k + rank;
        uint eid = expert_ids[route];
        float rw = expert_weights[route];
        device const BlockQ4_K *dw0 = reinterpret_cast<device const BlockQ4_K *>(down_exps)
                                      + (ulong(eid) * p.hidden + out0) * nb;
        device const BlockQ4_K *dw1 = dw0 + nb;
        device const float *ir = inter + ulong(route) * p.ffn_dim;

        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (uint b = 0u; b < 2u; ++b) {
            uint c0 = b * 256u + chunk * 64u + l;
            float4 xa  = *reinterpret_cast<device const float4 *>(ir + c0);
            float4 xbb = *reinterpret_cast<device const float4 *>(ir + c0 + 32u);

            {
                device const BlockQ4_K &blk = dw0[b];
                uchar sc0, m0, sc1, m1;
                q4_get_scale_min_k4(2u * chunk, blk.scales, sc0, m0);
                q4_get_scale_min_k4(2u * chunk + 1u, blk.scales, sc1, m1);
                uchar4 qb = *reinterpret_cast<device const uchar4 *>(blk.qs + chunk * 32u + l);
                float4 w0 = fma(float4(qb & 0x0Fu), float(blk.d) * float(sc0), -float(blk.dmin) * float(m0));
                float4 w1 = fma(float4(qb >> 4),    float(blk.d) * float(sc1), -float(blk.dmin) * float(m1));
                acc0 += moe_dot4(w0, xa) + moe_dot4(w1, xbb);
            }
            {
                device const BlockQ4_K &blk = dw1[b];
                uchar sc0, m0, sc1, m1;
                q4_get_scale_min_k4(2u * chunk, blk.scales, sc0, m0);
                q4_get_scale_min_k4(2u * chunk + 1u, blk.scales, sc1, m1);
                uchar4 qb = *reinterpret_cast<device const uchar4 *>(blk.qs + chunk * 32u + l);
                float4 w0 = fma(float4(qb & 0x0Fu), float(blk.d) * float(sc0), -float(blk.dmin) * float(m0));
                float4 w1 = fma(float4(qb >> 4),    float(blk.d) * float(sc1), -float(blk.dmin) * float(m1));
                acc1 += moe_dot4(w0, xa) + moe_dot4(w1, xbb);
            }
        }
        tot0 = fma(rw, simd_sum(acc0), tot0);
        tot1 = fma(rw, simd_sum(acc1), tot1);
    }
    if (lane == 0u) {
        ulong dst = ulong(row) * p.hidden + out0;
        branch[dst]      = tot0;
        branch[dst + 1u] = tot1;
    }
}

// ----------------------------------------------------------------------------
// 3. Parallel O(N/256) Bucket Sort (for BOTH Batched M=2..15 AND Prefill M>=16!)
//    Grid: 1 TG of 256 threads
// ----------------------------------------------------------------------------
kernel void moe_prefill_bucket_sort(
    device const uint32_t *expert_ids [[buffer(0)]],
    device const float *expert_weights [[buffer(1)]],
    device uint32_t *expert_offsets [[buffer(2)]],
    device Q4SortedRoute *sorted_routes [[buffer(3)]],
    constant Q4MoeParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint total_routes = p.M * p.top_k;
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint sg_sums[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_routes; i += 256u) {
        uint e = expert_ids[i];
        atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel SIMD prefix sum across 256 bins (8 simdgroups x 32 lanes)
    uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    uint local_off = simd_prefix_exclusive_sum(c);
    if (lane == 31u) sg_sums[sg] = local_off + c;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint s = (lane < 8u) ? sg_sums[lane] : 0u;
        uint ps = simd_prefix_exclusive_sum(s);
        if (lane < 8u) sg_sums[lane] = ps;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off = sg_sums[sg] + local_off;
    expert_offsets[tid] = off;
    if (tid == 255u) expert_offsets[256u] = off + c;
    atomic_store_explicit(&cursors[tid], off, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel scatter into sorted_routes
    for (uint i = tid; i < total_routes; i += 256u) {
        uint e = expert_ids[i];
        uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_routes[pos] = Q4SortedRoute{i / p.top_k, i % p.top_k, expert_weights[i]};
    }
}

// ----------------------------------------------------------------------------
// 4. Zero-Spill Deduplicated Batched MoE (for M = 2..15: B=2, B=4, DFlash2 M=8!)
//    Each unique active expert is read ONCE across all tokens routed to it!
//    Pure scalar register accumulators (cnt=1, cnt=2, and unrolled 4-token chunks).
// ----------------------------------------------------------------------------
kernel void moe_batch_bucket_gate_up_iq4xs(
    device const uchar *gate_exps [[buffer(0)]],
    device const uchar *up_exps [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device const uint32_t *expert_offsets [[buffer(3)]],
    device const Q4SortedRoute *sorted_routes [[buffer(4)]],
    device float *inter [[buffer(5)]],
    constant Q4MoeParams &p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint out0 = tg_id.x * 4u + sg * 2u;
    const uint eid = tg_id.y;
    if (out0 >= p.ffn_dim || eid >= p.num_experts) return;

    const uint beg = expert_offsets[eid];
    const uint end = expert_offsets[eid + 1u];
    if (beg == end) return;

    const uint nb = p.hidden / 256u; // 8
    const ulong base_off = (ulong(eid) * p.ffn_dim + out0) * nb;
    device const BlockIQ4_XS *gw0 = reinterpret_cast<device const BlockIQ4_XS *>(gate_exps) + base_off;
    device const BlockIQ4_XS *uw0 = reinterpret_cast<device const BlockIQ4_XS *>(up_exps) + base_off;
    device const BlockIQ4_XS *gw1 = gw0 + nb;
    device const BlockIQ4_XS *uw1 = uw0 + nb;

    const uint ib = lane >> 2;
    const uint j = (lane & 3u) * 4u;
    const uint sl_idx = ib >> 1;
    const uint sl_sh = 4u * (ib & 1u);
    const uint sh_sh = 2u * ib;

    const uint total_cnt = end - beg;
    if (total_cnt == 1u) {
        Q4SortedRoute sr0 = sorted_routes[beg];
        device const float *xr = X + ulong(sr0.row) * p.hidden;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        for (uint b = 0u; b < nb; ++b) {
            uint c0 = b * 256u + ib * 32u + j;
            float4 xa  = *reinterpret_cast<device const float4 *>(xr + c0);
            float4 xbb = *reinterpret_cast<device const float4 *>(xr + c0 + 16u);
            device const BlockIQ4_XS &gb0 = gw0[b];
            float gdl0 = float(gb0.d) * float(int(((gb0.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((gb0.scales_h >> sh_sh) & 3u) << 4)) - 32);
            uchar4 gq0 = *reinterpret_cast<device const uchar4 *>(gb0.qs + ib * 16u + j);
            g0 = fma(gdl0, moe_dot4(moe_iq4_lookup4(gq0 & 0x0Fu), xa) + moe_dot4(moe_iq4_lookup4(gq0 >> 4), xbb), g0);

            device const BlockIQ4_XS &ub0 = uw0[b];
            float udl0 = float(ub0.d) * float(int(((ub0.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((ub0.scales_h >> sh_sh) & 3u) << 4)) - 32);
            uchar4 uq0 = *reinterpret_cast<device const uchar4 *>(ub0.qs + ib * 16u + j);
            u0 = fma(udl0, moe_dot4(moe_iq4_lookup4(uq0 & 0x0Fu), xa) + moe_dot4(moe_iq4_lookup4(uq0 >> 4), xbb), u0);

            device const BlockIQ4_XS &gb1 = gw1[b];
            float gdl1 = float(gb1.d) * float(int(((gb1.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((gb1.scales_h >> sh_sh) & 3u) << 4)) - 32);
            uchar4 gq1 = *reinterpret_cast<device const uchar4 *>(gb1.qs + ib * 16u + j);
            g1 = fma(gdl1, moe_dot4(moe_iq4_lookup4(gq1 & 0x0Fu), xa) + moe_dot4(moe_iq4_lookup4(gq1 >> 4), xbb), g1);

            device const BlockIQ4_XS &ub1 = uw1[b];
            float udl1 = float(ub1.d) * float(int(((ub1.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((ub1.scales_h >> sh_sh) & 3u) << 4)) - 32);
            uchar4 uq1 = *reinterpret_cast<device const uchar4 *>(ub1.qs + ib * 16u + j);
            u1 = fma(udl1, moe_dot4(moe_iq4_lookup4(uq1 & 0x0Fu), xa) + moe_dot4(moe_iq4_lookup4(uq1 >> 4), xbb), u1);
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0u) {
            ulong dst = ulong(sr0.row * p.top_k + sr0.rank) * p.ffn_dim + out0;
            inter[dst]      = q4_silu(g0) * u0;
            inter[dst + 1u] = q4_silu(g1) * u1;
        }
        return;
    }

    // General multi-token bucket: unrolled 4-token chunks with pure register accumulators!
    for (uint s0 = beg; s0 < end; s0 += 4u) {
        uint cnt = min(4u, end - s0);
        uint r0 = sorted_routes[s0].row;
        uint r1 = sorted_routes[s0 + min(1u, cnt - 1u)].row;
        uint r2 = sorted_routes[s0 + min(2u, cnt - 1u)].row;
        uint r3 = sorted_routes[s0 + min(3u, cnt - 1u)].row;
        uint o0 = sorted_routes[s0].row * p.top_k + sorted_routes[s0].rank;
        uint o1 = (cnt > 1u) ? (sorted_routes[s0 + 1u].row * p.top_k + sorted_routes[s0 + 1u].rank) : 0u;
        uint o2 = (cnt > 2u) ? (sorted_routes[s0 + 2u].row * p.top_k + sorted_routes[s0 + 2u].rank) : 0u;
        uint o3 = (cnt > 3u) ? (sorted_routes[s0 + 3u].row * p.top_k + sorted_routes[s0 + 3u].rank) : 0u;

        float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
        float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f, ua3 = 0.0f;
        float gb0_a = 0.0f, gb1_a = 0.0f, gb2_a = 0.0f, gb3_a = 0.0f;
        float ub0_a = 0.0f, ub1_a = 0.0f, ub2_a = 0.0f, ub3_a = 0.0f;

        for (uint b = 0u; b < nb; ++b) {
            device const BlockIQ4_XS &gblk0 = gw0[b];
            float gdl0 = float(gblk0.d) * float(int(((gblk0.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((gblk0.scales_h >> sh_sh) & 3u) << 4)) - 32);
            uchar4 gq0 = *reinterpret_cast<device const uchar4 *>(gblk0.qs + ib * 16u + j);
            float4 gw0a = moe_iq4_lookup4(gq0 & 0x0Fu) * gdl0, gw0b = moe_iq4_lookup4(gq0 >> 4) * gdl0;

            device const BlockIQ4_XS &ublk0 = uw0[b];
            float udl0 = float(ublk0.d) * float(int(((ublk0.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((ublk0.scales_h >> sh_sh) & 3u) << 4)) - 32);
            uchar4 uq0 = *reinterpret_cast<device const uchar4 *>(ublk0.qs + ib * 16u + j);
            float4 uw0a = moe_iq4_lookup4(uq0 & 0x0Fu) * udl0, uw0b = moe_iq4_lookup4(uq0 >> 4) * udl0;

            device const BlockIQ4_XS &gblk1 = gw1[b];
            float gdl1 = float(gblk1.d) * float(int(((gblk1.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((gblk1.scales_h >> sh_sh) & 3u) << 4)) - 32);
            uchar4 gq1 = *reinterpret_cast<device const uchar4 *>(gblk1.qs + ib * 16u + j);
            float4 gw1a = moe_iq4_lookup4(gq1 & 0x0Fu) * gdl1, gw1b = moe_iq4_lookup4(gq1 >> 4) * gdl1;

            device const BlockIQ4_XS &ublk1 = uw1[b];
            float udl1 = float(ublk1.d) * float(int(((ublk1.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((ublk1.scales_h >> sh_sh) & 3u) << 4)) - 32);
            uchar4 uq1 = *reinterpret_cast<device const uchar4 *>(ublk1.qs + ib * 16u + j);
            float4 uw1a = moe_iq4_lookup4(uq1 & 0x0Fu) * udl1, uw1b = moe_iq4_lookup4(uq1 >> 4) * udl1;

            uint c0 = b * 256u + ib * 32u + j;
            {
                float4 xa = *reinterpret_cast<device const float4 *>(X + ulong(r0) * p.hidden + c0);
                float4 xb = *reinterpret_cast<device const float4 *>(X + ulong(r0) * p.hidden + c0 + 16u);
                ga0   += moe_dot4(gw0a, xa) + moe_dot4(gw0b, xb);
                ua0   += moe_dot4(uw0a, xa) + moe_dot4(uw0b, xb);
                gb0_a += moe_dot4(gw1a, xa) + moe_dot4(gw1b, xb);
                ub0_a += moe_dot4(uw1a, xa) + moe_dot4(uw1b, xb);
            }
            {
                float4 xa = *reinterpret_cast<device const float4 *>(X + ulong(r1) * p.hidden + c0);
                float4 xb = *reinterpret_cast<device const float4 *>(X + ulong(r1) * p.hidden + c0 + 16u);
                ga1   += moe_dot4(gw0a, xa) + moe_dot4(gw0b, xb);
                ua1   += moe_dot4(uw0a, xa) + moe_dot4(uw0b, xb);
                gb1_a += moe_dot4(gw1a, xa) + moe_dot4(gw1b, xb);
                ub1_a += moe_dot4(uw1a, xa) + moe_dot4(uw1b, xb);
            }
            if (cnt > 2u) {
                float4 xa = *reinterpret_cast<device const float4 *>(X + ulong(r2) * p.hidden + c0);
                float4 xb = *reinterpret_cast<device const float4 *>(X + ulong(r2) * p.hidden + c0 + 16u);
                ga2   += moe_dot4(gw0a, xa) + moe_dot4(gw0b, xb);
                ua2   += moe_dot4(uw0a, xa) + moe_dot4(uw0b, xb);
                gb2_a += moe_dot4(gw1a, xa) + moe_dot4(gw1b, xb);
                ub2_a += moe_dot4(uw1a, xa) + moe_dot4(uw1b, xb);
            }
            if (cnt > 3u) {
                float4 xa = *reinterpret_cast<device const float4 *>(X + ulong(r3) * p.hidden + c0);
                float4 xb = *reinterpret_cast<device const float4 *>(X + ulong(r3) * p.hidden + c0 + 16u);
                ga3   += moe_dot4(gw0a, xa) + moe_dot4(gw0b, xb);
                ua3   += moe_dot4(uw0a, xa) + moe_dot4(uw0b, xb);
                gb3_a += moe_dot4(gw1a, xa) + moe_dot4(gw1b, xb);
                ub3_a += moe_dot4(uw1a, xa) + moe_dot4(uw1b, xb);
            }
        }

        ga0 = simd_sum(ga0); ua0 = simd_sum(ua0); gb0_a = simd_sum(gb0_a); ub0_a = simd_sum(ub0_a);
        ga1 = simd_sum(ga1); ua1 = simd_sum(ua1); gb1_a = simd_sum(gb1_a); ub1_a = simd_sum(ub1_a);
        if (lane == 0u) {
            inter[ulong(o0) * p.ffn_dim + out0]      = q4_silu(ga0) * ua0;
            inter[ulong(o0) * p.ffn_dim + out0 + 1u] = q4_silu(gb0_a) * ub0_a;
            if (cnt > 1u) {
                inter[ulong(o1) * p.ffn_dim + out0]      = q4_silu(ga1) * ua1;
                inter[ulong(o1) * p.ffn_dim + out0 + 1u] = q4_silu(gb1_a) * ub1_a;
            }
        }
        if (cnt > 2u) {
            ga2 = simd_sum(ga2); ua2 = simd_sum(ua2); gb2_a = simd_sum(gb2_a); ub2_a = simd_sum(ub2_a);
            if (lane == 0u) {
                inter[ulong(o2) * p.ffn_dim + out0]      = q4_silu(ga2) * ua2;
                inter[ulong(o2) * p.ffn_dim + out0 + 1u] = q4_silu(gb2_a) * ub2_a;
            }
        }
        if (cnt > 3u) {
            ga3 = simd_sum(ga3); ua3 = simd_sum(ua3); gb3_a = simd_sum(gb3_a); ub3_a = simd_sum(ub3_a);
            if (lane == 0u) {
                inter[ulong(o3) * p.ffn_dim + out0]      = q4_silu(ga3) * ua3;
                inter[ulong(o3) * p.ffn_dim + out0 + 1u] = q4_silu(gb3_a) * ub3_a;
            }
        }
    }
}

kernel void moe_batch_bucket_down_q4k(
    device const uchar *down_exps [[buffer(0)]],
    device const float *inter [[buffer(1)]],
    device const uint32_t *expert_offsets [[buffer(2)]],
    device const Q4SortedRoute *sorted_routes [[buffer(3)]],
    device float *route_out [[buffer(4)]],
    constant Q4MoeParams &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint out0 = tg_id.x * 4u + sg * 2u;
    const uint eid = tg_id.y;
    if (out0 >= p.hidden || eid >= p.num_experts) return;

    const uint beg = expert_offsets[eid];
    const uint end = expert_offsets[eid + 1u];
    if (beg == end) return;

    const uint nb = p.ffn_dim / 256u; // 2
    device const BlockQ4_K *dw0 = reinterpret_cast<device const BlockQ4_K *>(down_exps) + (ulong(eid) * p.hidden + out0) * nb;
    device const BlockQ4_K *dw1 = dw0 + nb;

    const uint chunk = lane >> 3;
    const uint l = (lane & 7u) * 4u;

    // Pre-unpack ALL weights for this expert's 2 output rows across both blocks (K=512 -> only 2 blocks!)
    // Reuse across ALL tokens in the bucket -> read expert weights ONCE!
    float4 w0_b0a, w0_b0b, w0_b1a, w0_b1b;
    float4 w1_b0a, w1_b0b, w1_b1a, w1_b1b;
    {
        uchar sc0, m0, sc1, m1;
        device const BlockQ4_K &blk00 = dw0[0];
        q4_get_scale_min_k4(2u * chunk, blk00.scales, sc0, m0);
        q4_get_scale_min_k4(2u * chunk + 1u, blk00.scales, sc1, m1);
        uchar4 q00 = *reinterpret_cast<device const uchar4 *>(blk00.qs + chunk * 32u + l);
        w0_b0a = fma(float4(q00 & 0x0Fu), float(blk00.d) * float(sc0), -float(blk00.dmin) * float(m0));
        w0_b0b = fma(float4(q00 >> 4),    float(blk00.d) * float(sc1), -float(blk00.dmin) * float(m1));

        device const BlockQ4_K &blk01 = dw0[1];
        q4_get_scale_min_k4(2u * chunk, blk01.scales, sc0, m0);
        q4_get_scale_min_k4(2u * chunk + 1u, blk01.scales, sc1, m1);
        uchar4 q01 = *reinterpret_cast<device const uchar4 *>(blk01.qs + chunk * 32u + l);
        w0_b1a = fma(float4(q01 & 0x0Fu), float(blk01.d) * float(sc0), -float(blk01.dmin) * float(m0));
        w0_b1b = fma(float4(q01 >> 4),    float(blk01.d) * float(sc1), -float(blk01.dmin) * float(m1));

        device const BlockQ4_K &blk10 = dw1[0];
        q4_get_scale_min_k4(2u * chunk, blk10.scales, sc0, m0);
        q4_get_scale_min_k4(2u * chunk + 1u, blk10.scales, sc1, m1);
        uchar4 q10 = *reinterpret_cast<device const uchar4 *>(blk10.qs + chunk * 32u + l);
        w1_b0a = fma(float4(q10 & 0x0Fu), float(blk10.d) * float(sc0), -float(blk10.dmin) * float(m0));
        w1_b0b = fma(float4(q10 >> 4),    float(blk10.d) * float(sc1), -float(blk10.dmin) * float(m1));

        device const BlockQ4_K &blk11 = dw1[1];
        q4_get_scale_min_k4(2u * chunk, blk11.scales, sc0, m0);
        q4_get_scale_min_k4(2u * chunk + 1u, blk11.scales, sc1, m1);
        uchar4 q11 = *reinterpret_cast<device const uchar4 *>(blk11.qs + chunk * 32u + l);
        w1_b1a = fma(float4(q11 & 0x0Fu), float(blk11.d) * float(sc0), -float(blk11.dmin) * float(m0));
        w1_b1b = fma(float4(q11 >> 4),    float(blk11.d) * float(sc1), -float(blk11.dmin) * float(m1));
    }

    const uint c0 = chunk * 64u + l;
    for (uint s = beg; s < end; ++s) {
        Q4SortedRoute sr = sorted_routes[s];
        uint orig = sr.row * p.top_k + sr.rank;
        device const float *ir = inter + ulong(orig) * p.ffn_dim;
        float4 x0a = *reinterpret_cast<device const float4 *>(ir + c0);
        float4 x0b = *reinterpret_cast<device const float4 *>(ir + c0 + 32u);
        float4 x1a = *reinterpret_cast<device const float4 *>(ir + 256u + c0);
        float4 x1b = *reinterpret_cast<device const float4 *>(ir + 256u + c0 + 32u);

        float v0 = simd_sum(moe_dot4(w0_b0a, x0a) + moe_dot4(w0_b0b, x0b) + moe_dot4(w0_b1a, x1a) + moe_dot4(w0_b1b, x1b));
        float v1 = simd_sum(moe_dot4(w1_b0a, x0a) + moe_dot4(w1_b0b, x0b) + moe_dot4(w1_b1a, x1a) + moe_dot4(w1_b1b, x1b));
        if (lane == 0u) {
            ulong dst = ulong(orig) * p.hidden + out0;
            route_out[dst]      = v0 * sr.weight;
            route_out[dst + 1u] = v1 * sr.weight;
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Hardware FP16 MMA Bucketed Prefill MoE (M >= 16)!
//    Tile: BM = 16, BN = 64, BK = 32. 4 simdgroups (128 threads/TG):
//    each simdgroup owns 16x16 (2x2 of 8x8 MMA tiles).
//    Total TG memory = ONLY 8 KB (A+B overlaid with C staging)!
// ----------------------------------------------------------------------------
kernel void moe_prefill_mma_gate_up_iq4xs(
    device const uchar *gate_exps [[buffer(0)]],
    device const uchar *up_exps [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device const uint32_t *expert_offsets [[buffer(3)]],
    device const Q4SortedRoute *sorted_routes [[buffer(4)]],
    device float *inter [[buffer(5)]],
    constant Q4MoeParams &p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id.x * 64u;
    const uint eid = tg_id.y;
    if (n0 >= p.ffn_dim || eid >= p.num_experts) return;

    const uint beg = expert_offsets[eid];
    const uint end = expert_offsets[eid + 1u];
    if (beg == end) return;

    // 11.5 KB overlaid shared memory (fits 2 TGs/core on Apple7, halves barrier count 4->2!):
    //   K-loop:   A_tile[16][40] (1280 B) + Bg[64][40] (5120 B) + Bu[64][40] (5120 B) = 11520 B
    //   Epilogue: C_g[16][64] (4096 B) + C_u[16][64] (4096 B) = 8192 B
    threadgroup uint smem[2880];
    threadgroup uint rows_tg[16];
    threadgroup uint orig_tg[16];

    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *Bg_tile = A_tile + (16u * 40u);
    threadgroup half *Bu_tile = Bg_tile + (64u * 40u);
    threadgroup float *C_g = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *C_u = C_g + (16u * 64u);

    const uint nb = p.hidden / 256u; // 8
    const uint sg_n = sg * 16u;      // 0, 16, 32, 48

    const uint a_r = tid >> 3;        // 0..15
    const uint a_c = (tid & 7u) * 4u; // 0,4,..,28
    // 4 contiguous lanes per row -> 32 rows/pass x 2 passes -> 100% coalesced 16B qs loads, ZERO duplicate reads!
    const uint b_r0 = tid >> 2;       // 0..31
    const uint b_c  = (tid & 3u) * 4u;// 0, 4, 8, 12
    const ulong exp_base = ulong(eid) * p.ffn_dim + n0;
    device const BlockIQ4_XS *gw_base = reinterpret_cast<device const BlockIQ4_XS *>(gate_exps) + exp_base * nb;
    device const BlockIQ4_XS *uw_base = reinterpret_cast<device const BlockIQ4_XS *>(up_exps) + exp_base * nb;

    for (uint s0 = beg; s0 < end; s0 += 16u) {
        const uint cnt = min(16u, end - s0);
        if (tid < 16u) {
            if (tid < cnt) {
                Q4SortedRoute sr = sorted_routes[s0 + tid];
                rows_tg[tid] = sr.row;
                orig_tg[tid] = sr.row * p.top_k + sr.rank;
            } else {
                rows_tg[tid] = 0u;
                orig_tg[tid] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 g_acc[2][2], u_acc[2][2];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                g_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                u_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }

        for (uint k0 = 0u; k0 < p.hidden; k0 += 32u) {
            if (a_r < cnt) {
                float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(rows_tg[a_r]) * p.hidden + k0 + a_c);
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c) = half4(xv);
            } else {
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c) = half4(0.0h);
            }

            uint blk_idx = k0 >> 8;
            uint ib = (k0 >> 5) & 7u;
            uint sl_idx = ib >> 1;
            uint sl_sh = 4u * (ib & 1u);
            uint sh_sh = 2u * ib;
            uint qs_off = ib * 16u + b_c;

            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint r = b_r0 + pass * 32u;
                ulong row_blk = ulong(r) * nb + blk_idx;
                device const BlockIQ4_XS &gb = gw_base[row_blk];
                uint gls = ((gb.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((gb.scales_h >> sh_sh) & 3u) << 4);
                half gdl = half(float(gb.d) * float(int(gls) - 32));
                uchar4 gq = *reinterpret_cast<device const uchar4 *>(gb.qs + qs_off);
                threadgroup half *gdst = Bg_tile + r * 40u + b_c;
                *reinterpret_cast<threadgroup half4 *>(gdst)       = moe_iq4_lookup4_h(gq & 0x0Fu) * gdl;
                *reinterpret_cast<threadgroup half4 *>(gdst + 16u) = moe_iq4_lookup4_h(gq >> 4)    * gdl;

                device const BlockIQ4_XS &ub = uw_base[row_blk];
                uint uls = ((ub.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((ub.scales_h >> sh_sh) & 3u) << 4);
                half udl = half(float(ub.d) * float(int(uls) - 32));
                uchar4 uq = *reinterpret_cast<device const uchar4 *>(ub.qs + qs_off);
                threadgroup half *udst = Bu_tile + r * 40u + b_c;
                *reinterpret_cast<threadgroup half4 *>(udst)       = moe_iq4_lookup4_h(uq & 0x0Fu) * udl;
                *reinterpret_cast<threadgroup half4 *>(udst + 16u) = moe_iq4_lookup4_h(uq >> 4)    * udl;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, bg0, bg1, bu0, bu1;
                simdgroup_load(a0,  A_tile  + 0u * 40u + ks, 40u);
                simdgroup_load(a1,  A_tile  + 8u * 40u + ks, 40u);
                simdgroup_load(bg0, Bg_tile + (sg_n + 0u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                simdgroup_load(bg1, Bg_tile + (sg_n + 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(g_acc[0][0], a0, bg0, g_acc[0][0]);
                simdgroup_multiply_accumulate(g_acc[0][1], a0, bg1, g_acc[0][1]);
                simdgroup_multiply_accumulate(g_acc[1][0], a1, bg0, g_acc[1][0]);
                simdgroup_multiply_accumulate(g_acc[1][1], a1, bg1, g_acc[1][1]);

                simdgroup_load(bu0, Bu_tile + (sg_n + 0u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                simdgroup_load(bu1, Bu_tile + (sg_n + 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(u_acc[0][0], a0, bu0, u_acc[0][0]);
                simdgroup_multiply_accumulate(u_acc[0][1], a0, bu1, u_acc[0][1]);
                simdgroup_multiply_accumulate(u_acc[1][0], a1, bu0, u_acc[1][0]);
                simdgroup_multiply_accumulate(u_acc[1][1], a1, bu1, u_acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Epilogue: store C_g and C_u, compute SwiGLU, write float4 to inter!
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_store(g_acc[i][j], C_g + (i * 8u) * 64u + (sg_n + j * 8u), 64u);
                simdgroup_store(u_acc[i][j], C_u + (i * 8u) * 64u + (sg_n + j * 8u), 64u);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 128 threads x 8 floats = 1024 floats (16 x 64)
        const uint cr = tid >> 3;        // 0..15
        const uint cc = (tid & 7u) * 8u; // 0, 8, .., 56
        if (cr < cnt) {
            ulong dst_base = ulong(orig_tg[cr]) * p.ffn_dim + n0 + cc;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                float4 gv = *reinterpret_cast<threadgroup const float4 *>(C_g + cr * 64u + cc + i * 4u);
                float4 uv = *reinterpret_cast<threadgroup const float4 *>(C_u + cr * 64u + cc + i * 4u);
                float4 outv = float4(q4_silu(gv.x) * uv.x, q4_silu(gv.y) * uv.y,
                                     q4_silu(gv.z) * uv.z, q4_silu(gv.w) * uv.w);
                *reinterpret_cast<device float4 *>(inter + dst_base + i * 4u) = outv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_prefill_mma_down_q4k(
    device const uchar *down_exps [[buffer(0)]],
    device const float *inter [[buffer(1)]],
    device const uint32_t *expert_offsets [[buffer(2)]],
    device const Q4SortedRoute *sorted_routes [[buffer(3)]],
    device float *route_out [[buffer(4)]],
    constant Q4MoeParams &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id.x * 64u;
    const uint eid = tg_id.y;
    if (n0 >= p.hidden || eid >= p.num_experts) return;

    const uint beg = expert_offsets[eid];
    const uint end = expert_offsets[eid + 1u];
    if (beg == end) return;

    threadgroup uint smem[1600]; // 6400 B (A:1280 + B:5120 = 6400 B; C: 16*64*4 = 4096 B)
    threadgroup uint orig_tg[16];
    threadgroup float w_tg[16];

    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (16u * 40u);
    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);

    const uint nb = p.ffn_dim / 256u; // 2
    const uint sg_n = sg * 16u;

    const uint a_r = tid >> 3;
    const uint a_c = (tid & 7u) * 4u;
    // 8 contiguous lanes per row -> 16 rows/pass x 4 passes -> 100% coalesced 32-byte qs loads!
    const uint b_r0 = tid >> 3;       // 0..15
    const uint b_c  = (tid & 7u) * 4u;// 0, 4, .., 28
    device const BlockQ4_K *dw_base = reinterpret_cast<device const BlockQ4_K *>(down_exps)
                                      + (ulong(eid) * p.hidden + n0) * nb;

    for (uint s0 = beg; s0 < end; s0 += 16u) {
        const uint cnt = min(16u, end - s0);
        if (tid < 16u) {
            if (tid < cnt) {
                Q4SortedRoute sr = sorted_routes[s0 + tid];
                orig_tg[tid] = sr.row * p.top_k + sr.rank;
                w_tg[tid] = sr.weight;
            } else {
                orig_tg[tid] = 0u;
                w_tg[tid] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc[2][2];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.ffn_dim; k0 += 32u) {
            if (a_r < cnt) {
                float4 xv = *reinterpret_cast<device const float4 *>(inter + ulong(orig_tg[a_r]) * p.ffn_dim + k0 + a_c);
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c) = half4(xv);
            } else {
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c) = half4(0.0h);
            }

            uint blk_idx = k0 >> 8;
            uint chunk = (k0 >> 6) & 3u;
            uint sub = (k0 >> 5) & 1u;
            uint qs_off = chunk * 32u + b_c;
            #pragma unroll
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint r = b_r0 + pass * 16u;
                device const BlockQ4_K &blk = dw_base[ulong(r) * nb + blk_idx];
                uchar sc, mn;
                q4_get_scale_min_k4(chunk * 2u + sub, blk.scales, sc, mn);
                half ds = half(float(blk.d) * float(sc));
                half dm = half(-float(blk.dmin) * float(mn));
                uchar4 qb = *reinterpret_cast<device const uchar4 *>(blk.qs + qs_off);
                uchar4 q4 = sub ? (qb >> 4) : (qb & 0x0Fu);
                *reinterpret_cast<threadgroup half4 *>(B_tile + r * 40u + b_c) = fma(half4(q4), ds, dm);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, A_tile + 0u * 40u + ks, 40u);
                simdgroup_load(a1, A_tile + 8u * 40u + ks, 40u);
                simdgroup_load(b0, B_tile + (sg_n + 0u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                simdgroup_load(b1, B_tile + (sg_n + 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j)
                simdgroup_store(acc[i][j], C_tile + (i * 8u) * 64u + (sg_n + j * 8u), 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cr = tid >> 3;
        const uint cc = (tid & 7u) * 8u;
        if (cr < cnt) {
            float rw = w_tg[cr];
            ulong dst_base = ulong(orig_tg[cr]) * p.hidden + n0 + cc;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                float4 v = *reinterpret_cast<threadgroup const float4 *>(C_tile + cr * 64u + cc + i * 4u);
                *reinterpret_cast<device float4 *>(route_out + dst_base + i * 4u) = v * rw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 5b. 128-bit Coalesced IQ4_SOA32 & Q4_SOA32 MoE Kernels
//     - Decode M=1 (zero-barrier uint4 coalesced, 16-lane half-sg for K=512 down)
//     - Compacted Active-Expert Bucket Sort + Indirect Dispatch Args
//     - Batched M=2..15 (zero-spill 1 row/sg gate+up, single-pass down)
//     - Prefill M>=16 (conflict-free 9KB FP16 SRAM staging + half4 FMA at 15.6 TF)
// ============================================================================

constant float kValuesIQ4NL_f[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

constant half kValuesIQ4NL_h[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
};

inline float4 iq4_soa_lut4_f(uchar4 idx) {
    return float4(kValuesIQ4NL_f[idx.x], kValuesIQ4NL_f[idx.y],
                  kValuesIQ4NL_f[idx.z], kValuesIQ4NL_f[idx.w]);
}

inline half4 iq4_soa_lut4_h(uchar4 idx) {
    return half4(kValuesIQ4NL_h[idx.x], kValuesIQ4NL_h[idx.y],
                 kValuesIQ4NL_h[idx.z], kValuesIQ4NL_h[idx.w]);
}

inline float moe_sum4(float4 a) {
    return (a.x + a.y) + (a.z + a.w);
}

inline float half_simd_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float4 iq4_tg_lut4(threadgroup const float *lut, uchar4 idx) {
    return float4(lut[idx.x], lut[idx.y], lut[idx.z], lut[idx.w]);
}

// ----------------------------------------------------------------------------
// M=1 Decode Gate+Up+SwiGLU (IQ4_SOA32):
//   128-bit coalesced uint4 loads (512B/sg!) + conflict-free 9KB TG SRAM X staging
//   + TG SRAM LUT! 4 sgs/TG (128 threads), 2 rows/sg processed sequentially (8 rows/TG)
//   -> ~24 regs, ZERO L1 thrashing, ONLY 1 barrier, hits ~300+ GB/s!
//   Grid: (512 / 8, M * 8) = (64, 8) TGs of 128 threads
// ----------------------------------------------------------------------------
kernel void moe_decode_gate_up_swiglu_iq4_soa32(
    device const uint4 *gate_data [[buffer(0)]],
    device const half *gate_scales [[buffer(1)]],
    device const uint4 *up_data [[buffer(2)]],
    device const half *up_scales [[buffer(3)]],
    device const float *X [[buffer(4)]],
    device const uint32_t *expert_ids [[buffer(5)]],
    device float *inter [[buffer(6)]],
    constant Q4MoeParams &p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint out0 = tg_id.x * 8u + sg * 2u;
    const uint route = tg_id.y;
    if (out0 >= p.ffn_dim || route >= p.M * p.top_k) return;

    const uint row = route / p.top_k;
    const uint eid = expert_ids[route];
    const uint nsb = p.hidden >> 5; // 64

    // Stage X[row][2048] with conflict-free 36-float sub-block stride (9216 B) + 64B LUT!
    threadgroup float x_sh[64u * 36u];
    threadgroup float lut_sh[16];
    if (tid < 16u) lut_sh[tid] = kValuesIQ4NL_f[tid];
    {
        device const float *xr = X + ulong(row) * p.hidden;
        // 128 threads x 4 float4s = 512 float4s = 2048 floats (100% coalesced!)
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint f4_idx = i * 128u + tid;
            uint sb_i = f4_idx >> 3;
            uint c_i  = (f4_idx & 7u) * 4u;
            *reinterpret_cast<threadgroup float4 *>(x_sh + sb_i * 36u + c_i) =
                *reinterpret_cast<device const float4 *>(xr + f4_idx * 4u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Process row 0, then row 1 sequentially (keeps live uint4s to 2 = <24 regs!)
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const ulong base = (ulong(eid) * p.ffn_dim + out0 + r) * nsb;
        float g = 0.0f, u = 0.0f;
        #pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint sb = pass * 32u + lane;
            ulong idx = base + sb;
            uint4 gq = gate_data[idx]; float gd = float(gate_scales[idx]);
            uint4 uq = up_data[idx];   float ud = float(up_scales[idx]);
            threadgroup const float *xp = x_sh + sb * 36u;
            float sg_a = 0.0f, su_a = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint off = w * 4u;
                float4 xa = *reinterpret_cast<threadgroup const float4 *>(xp + off);
                float4 xb = *reinterpret_cast<threadgroup const float4 *>(xp + off + 16u);
                uchar4 cg = as_type<uchar4>(gq[w]);
                uchar4 cu = as_type<uchar4>(uq[w]);
                sg_a += moe_dot4(iq4_tg_lut4(lut_sh, cg & 0x0Fu), xa) + moe_dot4(iq4_tg_lut4(lut_sh, cg >> 4), xb);
                su_a += moe_dot4(iq4_tg_lut4(lut_sh, cu & 0x0Fu), xa) + moe_dot4(iq4_tg_lut4(lut_sh, cu >> 4), xb);
            }
            g = fma(gd, sg_a, g);
            u = fma(ud, su_a, u);
        }
        g = simd_sum(g);
        u = simd_sum(u);
        if (lane == 0u) {
            inter[ulong(route) * p.ffn_dim + out0 + r] = q4_silu(g) * u;
        }
    }
}

// ----------------------------------------------------------------------------
// M=1 Decode Down+Weighted Sum (Q4_SOA32):
//   16 lanes/row -> ONE 128-bit uint4 load covers entire K=512 (512B/sg coalesced!)
//   4 sgs/TG (128 threads), 2 rows/sg = 8 rows/TG!
//   Stages 4 experts' inter[512] in 9KB conflict-free TG SRAM -> ONLY 2 barriers TOTAL!
//   Grid: (2048 / 8, M) = (256, M) TGs of 128 threads
// ----------------------------------------------------------------------------
kernel void moe_decode_down_weighted_q4_soa32(
    device const uint4 *down_data [[buffer(0)]],
    device const half2 *down_scales [[buffer(1)]],
    device const float *inter [[buffer(2)]],
    device const uint32_t *expert_ids [[buffer(3)]],
    device const float *expert_weights [[buffer(4)]],
    device float *branch [[buffer(5)]],
    constant Q4MoeParams &p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint half_sg = lane >> 4;
    const uint sb = lane & 15u;
    const uint out_r = tg_id.x * 8u + sg * 2u + half_sg;
    const uint row = tg_id.y;
    if (out_r >= p.hidden || row >= p.M) return;

    const uint nsb = p.ffn_dim >> 5; // 16
    threadgroup float inter_sh[4u * 16u * 36u]; // 9216 B (zero bank conflicts!)
    const uint l_sb = tid >> 3;        // 0..15
    const uint l_c  = (tid & 7u) * 4u; // 0,4,..,28

    float tot = 0.0f;

    #pragma unroll
    for (uint grp = 0u; grp < 2u; ++grp) {
        const uint r_base = grp * 4u;
        // Stage 4 experts' inter[512] (1 float4/thread/expert = 100% coalesced!)
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint route = row * p.top_k + r_base + k;
            *reinterpret_cast<threadgroup float4 *>(inter_sh + (k * 16u + l_sb) * 36u + l_c) =
                *reinterpret_cast<device const float4 *>(inter + ulong(route) * p.ffn_dim + l_sb * 32u + l_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint route = row * p.top_k + r_base + k;
            uint eid = expert_ids[route];
            float rw = expert_weights[route];
            ulong idx = (ulong(eid) * p.hidden + out_r) * nsb + sb;
            uint4 qv = down_data[idx];
            half2 dm = down_scales[idx];
            threadgroup const float *xp = inter_sh + (k * 16u + sb) * 36u;

            float dq = 0.0f, sumx = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint off = w * 4u;
                float4 xa = *reinterpret_cast<threadgroup const float4 *>(xp + off);
                float4 xb = *reinterpret_cast<threadgroup const float4 *>(xp + off + 16u);
                sumx += moe_sum4(xa + xb);
                uchar4 c = as_type<uchar4>(qv[w]);
                dq += moe_dot4(float4(c & 0x0Fu), xa) + moe_dot4(float4(c >> 4), xb);
            }
            float v = fma(float(dm.x), dq, float(dm.y) * sumx);
            tot = fma(rw, half_simd_sum(v), tot);
        }
        if (grp == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sb == 0u) {
        branch[ulong(row) * p.hidden + out_r] = tot;
    }
}

// M=1 Decode Down+Weighted Sum (IQ4_SOA32, e.g. Spellbreaker v2 ffn_down_exps = IQ4_XS):
// Grid: (2048 / 8, M) = (256, M) TGs of 128 threads
kernel void moe_decode_down_weighted_iq4_soa32(
    device const uint4 *down_data [[buffer(0)]],
    device const half *down_scales [[buffer(1)]],
    device const float *inter [[buffer(2)]],
    device const uint32_t *expert_ids [[buffer(3)]],
    device const float *expert_weights [[buffer(4)]],
    device float *branch [[buffer(5)]],
    constant Q4MoeParams &p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint half_sg = lane >> 4;
    const uint sb = lane & 15u;
    const uint out_r = tg_id.x * 8u + sg * 2u + half_sg;
    const uint row = tg_id.y;
    if (out_r >= p.hidden || row >= p.M) return;

    const uint nsb = p.ffn_dim >> 5; // 16
    threadgroup float inter_sh[4u * 16u * 36u]; // 9216 B (zero bank conflicts!)
    threadgroup float lut_sh[16];
    if (tid < 16u) lut_sh[tid] = kValuesIQ4NL_f[tid];
    const uint l_sb = tid >> 3;        // 0..15
    const uint l_c  = (tid & 7u) * 4u; // 0,4,..,28

    float tot = 0.0f;

    #pragma unroll
    for (uint grp = 0u; grp < 2u; ++grp) {
        const uint r_base = grp * 4u;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint route = row * p.top_k + r_base + k;
            *reinterpret_cast<threadgroup float4 *>(inter_sh + (k * 16u + l_sb) * 36u + l_c) =
                *reinterpret_cast<device const float4 *>(inter + ulong(route) * p.ffn_dim + l_sb * 32u + l_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint route = row * p.top_k + r_base + k;
            uint eid = expert_ids[route];
            float rw = expert_weights[route];
            ulong idx = (ulong(eid) * p.hidden + out_r) * nsb + sb;
            uint4 qv = down_data[idx];
            float dl = float(down_scales[idx]);
            threadgroup const float *xp = inter_sh + (k * 16u + sb) * 36u;

            float dq = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint off = w * 4u;
                float4 xa = *reinterpret_cast<threadgroup const float4 *>(xp + off);
                float4 xb = *reinterpret_cast<threadgroup const float4 *>(xp + off + 16u);
                uchar4 c = as_type<uchar4>(qv[w]);
                dq += moe_dot4(iq4_tg_lut4(lut_sh, c & 0x0Fu), xa) + moe_dot4(iq4_tg_lut4(lut_sh, c >> 4), xb);
            }
            tot = fma(rw, half_simd_sum(dl * dq), tot);
        }
        if (grp == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sb == 0u) {
        branch[ulong(row) * p.hidden + out_r] = tot;
    }
}

// ----------------------------------------------------------------------------
// Compacted Bucket Sort + Indirect Dispatch Args (M >= 2)
//   p.pad0 = grid_x for gate+up, p.pad1 = grid_x for down.
//   Writes indirect_args[0..2] (offset 0) and indirect_args[4..6] (offset 16B).
//   Grid: 1 TG of 256 threads
// ----------------------------------------------------------------------------
kernel void moe_bucket_sort_compact(
    device const uint32_t *expert_ids [[buffer(0)]],
    device const float *expert_weights [[buffer(1)]],
    device uint32_t *expert_offsets [[buffer(2)]],
    device Q4SortedRoute *sorted_routes [[buffer(3)]],
    device uint32_t *active_experts [[buffer(4)]],
    device uint32_t *indirect_args [[buffer(5)]],
    constant Q4MoeParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint total_routes = p.M * p.top_k;
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint sg_sums[8];
    threadgroup uint sg_act[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_routes; i += 256u) {
        uint e = expert_ids[i];
        atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    uint is_act = (c > 0u) ? 1u : 0u;
    uint local_off = simd_prefix_exclusive_sum(c);
    uint local_act = simd_prefix_exclusive_sum(is_act);
    if (lane == 31u) {
        sg_sums[sg] = local_off + c;
        sg_act[sg]  = local_act + is_act;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint s = (lane < 8u) ? sg_sums[lane] : 0u;
        uint a = (lane < 8u) ? sg_act[lane] : 0u;
        uint ps = simd_prefix_exclusive_sum(s);
        uint pa = simd_prefix_exclusive_sum(a);
        if (lane < 8u) {
            sg_sums[lane] = ps;
            sg_act[lane]  = pa;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off = sg_sums[sg] + local_off;
    uint act_idx = sg_act[sg] + local_act;
    expert_offsets[tid] = off;
    if (is_act) active_experts[act_idx] = tid;
    if (tid == 255u) {
        expert_offsets[256u] = off + c;
        uint num_active = act_idx + is_act;
        indirect_args[0] = p.pad0;
        indirect_args[1] = num_active;
        indirect_args[2] = 1u;
        indirect_args[3] = 0u;
        indirect_args[4] = p.pad1;
        indirect_args[5] = num_active;
        indirect_args[6] = 1u;
        indirect_args[7] = 0u;
    }
    atomic_store_explicit(&cursors[tid], off, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_routes; i += 256u) {
        uint e = expert_ids[i];
        uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_routes[pos] = Q4SortedRoute{i / p.top_k, i % p.top_k, expert_weights[i]};
    }
}

// ----------------------------------------------------------------------------
inline half moe_hdot4(half4 a, half4 b) {
    return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, a.w * b.w)));
}

inline half4 iq4_tg_lut4_h(threadgroup const half *lut, uchar4 idx) {
    return half4(lut[idx.x], lut[idx.y], lut[idx.z], lut[idx.w]);
}

// ----------------------------------------------------------------------------
// Turbo Compacted Batched Gate+Up+SwiGLU (IQ4_SOA32, M=2..15):
//   32 rows/TG (4x fewer TGs -> 4x less X staging traffic!), FP16 x_sh & LUT!
//   - total_cnt == 1 (~75% of M<=8 buckets): 1 barrier, 4.35KB SMEM, 8 rows/sg!
//   - total_cnt == 2 (~18% of M<=8 buckets): 1 barrier (FULL K=2048 for BOTH tokens in 8.7KB!), 8 rows/sg!
//   - total_cnt > 2: ONLY 2 passes of 1024 elems in 8.7KB SMEM (half barriers!), 4-token chunks!
//   Indirect Grid: (512 / 32, num_active, 1) = (16, num_active, 1) TGs of 128 threads
// ----------------------------------------------------------------------------
kernel void moe_batch_gate_up_iq4_soa32(
    device const uint4 *gate_data [[buffer(0)]],
    device const half *gate_scales [[buffer(1)]],
    device const uint4 *up_data [[buffer(2)]],
    device const half *up_scales [[buffer(3)]],
    device const float *X [[buffer(4)]],
    device const uint32_t *expert_offsets [[buffer(5)]],
    device const Q4SortedRoute *sorted_routes [[buffer(6)]],
    device const uint32_t *active_experts [[buffer(7)]],
    device float *inter [[buffer(8)]],
    constant Q4MoeParams &p [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id.x * 32u;
    if (n0 >= p.ffn_dim) return;

    const uint eid = active_experts[tg_id.y];
    const uint beg = expert_offsets[eid];
    const uint end = expert_offsets[eid + 1u];
    const uint total_cnt = end - beg;
    if (total_cnt == 0u) return;

    const uint nsb = p.hidden >> 5; // 64
    threadgroup half x_sh[128u * 34u]; // 8704 B: holds 2x2048 conflict-free FP16!
    threadgroup half lut_sh[16];
    if (tid < 16u) lut_sh[tid] = kValuesIQ4NL_h[tid];

    if (total_cnt == 1u) {
        Q4SortedRoute sr0 = sorted_routes[beg];
        device const float *xr = X + ulong(sr0.row) * p.hidden;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint f4_idx = i * 128u + tid;
            *reinterpret_cast<threadgroup half4 *>(x_sh + (f4_idx >> 3) * 34u + (f4_idx & 7u) * 4u) =
                half4(*reinterpret_cast<device const float4 *>(xr + f4_idx * 4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint out0 = n0 + sg * 8u;
        const ulong dst_base = ulong(sr0.row * p.top_k + sr0.rank) * p.ffn_dim + out0;
        for (uint r = 0u; r < 8u; ++r) {
            const ulong base = (ulong(eid) * p.ffn_dim + out0 + r) * nsb;
            float g = 0.0f, u = 0.0f;
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint sb = pass * 32u + lane;
                ulong idx = base + sb;
                uint4 gq = gate_data[idx]; float gd = float(gate_scales[idx]);
                uint4 uq = up_data[idx];   float ud = float(up_scales[idx]);
                threadgroup const half *xp = x_sh + sb * 34u;
                half sg_a = 0.0h, su_a = 0.0h;
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    uint off = w * 4u;
                    half4 xa = *reinterpret_cast<threadgroup const half4 *>(xp + off);
                    half4 xb = *reinterpret_cast<threadgroup const half4 *>(xp + off + 16u);
                    uchar4 cg = as_type<uchar4>(gq[w]);
                    uchar4 cu = as_type<uchar4>(uq[w]);
                    sg_a += moe_hdot4(iq4_tg_lut4_h(lut_sh, cg & 0x0Fu), xa) + moe_hdot4(iq4_tg_lut4_h(lut_sh, cg >> 4), xb);
                    su_a += moe_hdot4(iq4_tg_lut4_h(lut_sh, cu & 0x0Fu), xa) + moe_hdot4(iq4_tg_lut4_h(lut_sh, cu >> 4), xb);
                }
                g = fma(gd, float(sg_a), g);
                u = fma(ud, float(su_a), u);
            }
            g = simd_sum(g); u = simd_sum(u);
            if (lane == 0u) inter[dst_base + r] = q4_silu(g) * u;
        }
        return;
    }

    if (total_cnt == 2u) {
        Q4SortedRoute sr0 = sorted_routes[beg];
        Q4SortedRoute sr1 = sorted_routes[beg + 1u];
        device const float *xr0 = X + ulong(sr0.row) * p.hidden;
        device const float *xr1 = X + ulong(sr1.row) * p.hidden;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint f4_idx = i * 128u + tid;
            uint sbi = f4_idx >> 3;
            uint ci  = (f4_idx & 7u) * 4u;
            *reinterpret_cast<threadgroup half4 *>(x_sh + sbi * 34u + ci) =
                half4(*reinterpret_cast<device const float4 *>(xr0 + f4_idx * 4u));
            *reinterpret_cast<threadgroup half4 *>(x_sh + (64u + sbi) * 34u + ci) =
                half4(*reinterpret_cast<device const float4 *>(xr1 + f4_idx * 4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint out0 = n0 + sg * 8u;
        const ulong dst0 = ulong(sr0.row * p.top_k + sr0.rank) * p.ffn_dim + out0;
        const ulong dst1 = ulong(sr1.row * p.top_k + sr1.rank) * p.ffn_dim + out0;
        for (uint r = 0u; r < 8u; ++r) {
            const ulong base = (ulong(eid) * p.ffn_dim + out0 + r) * nsb;
            float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint sb = pass * 32u + lane;
                ulong idx = base + sb;
                uint4 gq = gate_data[idx]; float gd = float(gate_scales[idx]);
                uint4 uq = up_data[idx];   float ud = float(up_scales[idx]);
                threadgroup const half *xp0 = x_sh + sb * 34u;
                threadgroup const half *xp1 = x_sh + (64u + sb) * 34u;
                half sg0 = 0.0h, su0 = 0.0h, sg1 = 0.0h, su1 = 0.0h;
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    uint off = w * 4u;
                    uchar4 cg = as_type<uchar4>(gq[w]);
                    uchar4 cu = as_type<uchar4>(uq[w]);
                    half4 gwa = iq4_tg_lut4_h(lut_sh, cg & 0x0Fu), gwb = iq4_tg_lut4_h(lut_sh, cg >> 4);
                    half4 uwa = iq4_tg_lut4_h(lut_sh, cu & 0x0Fu), uwb = iq4_tg_lut4_h(lut_sh, cu >> 4);
                    half4 x0a = *reinterpret_cast<threadgroup const half4 *>(xp0 + off);
                    half4 x0b = *reinterpret_cast<threadgroup const half4 *>(xp0 + off + 16u);
                    sg0 += moe_hdot4(gwa, x0a) + moe_hdot4(gwb, x0b);
                    su0 += moe_hdot4(uwa, x0a) + moe_hdot4(uwb, x0b);
                    half4 x1a = *reinterpret_cast<threadgroup const half4 *>(xp1 + off);
                    half4 x1b = *reinterpret_cast<threadgroup const half4 *>(xp1 + off + 16u);
                    sg1 += moe_hdot4(gwa, x1a) + moe_hdot4(gwb, x1b);
                    su1 += moe_hdot4(uwa, x1a) + moe_hdot4(uwb, x1b);
                }
                g0 = fma(gd, float(sg0), g0); u0 = fma(ud, float(su0), u0);
                g1 = fma(gd, float(sg1), g1); u1 = fma(ud, float(su1), u1);
            }
            g0 = simd_sum(g0); u0 = simd_sum(u0);
            g1 = simd_sum(g1); u1 = simd_sum(u1);
            if (lane == 0u) {
                inter[dst0 + r] = q4_silu(g0) * u0;
                inter[dst1 + r] = q4_silu(g1) * u1;
            }
        }
        return;
    }

    // Multi-token buckets (total_cnt >= 3): 2-token full-K=2048 chunks in 8.7KB FP16 SMEM
    // Keeps ONLY 4 scalar float accumulators (ZERO register spills!) and preserves exact fma+simd_sum order!
    const uint out0 = n0 + sg * 8u;
    for (uint s0 = beg; s0 < end; s0 += 2u) {
        const uint cnt = min(2u, end - s0);
        Q4SortedRoute sr0 = sorted_routes[s0];
        Q4SortedRoute sr1 = (cnt > 1u) ? sorted_routes[s0 + 1u] : sr0;
        device const float *xr0 = X + ulong(sr0.row) * p.hidden;
        device const float *xr1 = X + ulong(sr1.row) * p.hidden;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint f4_idx = i * 128u + tid;
            uint sbi = f4_idx >> 3;
            uint ci  = (f4_idx & 7u) * 4u;
            *reinterpret_cast<threadgroup half4 *>(x_sh + sbi * 34u + ci) =
                half4(*reinterpret_cast<device const float4 *>(xr0 + f4_idx * 4u));
            if (cnt > 1u) {
                *reinterpret_cast<threadgroup half4 *>(x_sh + (64u + sbi) * 34u + ci) =
                    half4(*reinterpret_cast<device const float4 *>(xr1 + f4_idx * 4u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong dst0 = ulong(sr0.row * p.top_k + sr0.rank) * p.ffn_dim + out0;
        const ulong dst1 = ulong(sr1.row * p.top_k + sr1.rank) * p.ffn_dim + out0;
        for (uint r = 0u; r < 8u; ++r) {
            const ulong base = (ulong(eid) * p.ffn_dim + out0 + r) * nsb;
            float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint sb = pass * 32u + lane;
                ulong idx = base + sb;
                uint4 gq = gate_data[idx]; float gd = float(gate_scales[idx]);
                uint4 uq = up_data[idx];   float ud = float(up_scales[idx]);
                threadgroup const half *xp0 = x_sh + sb * 34u;
                threadgroup const half *xp1 = x_sh + (64u + sb) * 34u;
                half sg0 = 0.0h, su0 = 0.0h, sg1 = 0.0h, su1 = 0.0h;
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    uint off = w * 4u;
                    uchar4 cg = as_type<uchar4>(gq[w]);
                    uchar4 cu = as_type<uchar4>(uq[w]);
                    half4 gwa = iq4_tg_lut4_h(lut_sh, cg & 0x0Fu), gwb = iq4_tg_lut4_h(lut_sh, cg >> 4);
                    half4 uwa = iq4_tg_lut4_h(lut_sh, cu & 0x0Fu), uwb = iq4_tg_lut4_h(lut_sh, cu >> 4);
                    half4 x0a = *reinterpret_cast<threadgroup const half4 *>(xp0 + off);
                    half4 x0b = *reinterpret_cast<threadgroup const half4 *>(xp0 + off + 16u);
                    sg0 += moe_hdot4(gwa, x0a) + moe_hdot4(gwb, x0b);
                    su0 += moe_hdot4(uwa, x0a) + moe_hdot4(uwb, x0b);
                    if (cnt > 1u) {
                        half4 x1a = *reinterpret_cast<threadgroup const half4 *>(xp1 + off);
                        half4 x1b = *reinterpret_cast<threadgroup const half4 *>(xp1 + off + 16u);
                        sg1 += moe_hdot4(gwa, x1a) + moe_hdot4(gwb, x1b);
                        su1 += moe_hdot4(uwa, x1a) + moe_hdot4(uwb, x1b);
                    }
                }
                g0 = fma(gd, float(sg0), g0); u0 = fma(ud, float(su0), u0);
                if (cnt > 1u) {
                    g1 = fma(gd, float(sg1), g1); u1 = fma(ud, float(su1), u1);
                }
            }
            g0 = simd_sum(g0); u0 = simd_sum(u0);
            if (cnt > 1u) { g1 = simd_sum(g1); u1 = simd_sum(u1); }
            if (lane == 0u) {
                inter[dst0 + r] = q4_silu(g0) * u0;
                if (cnt > 1u) inter[dst1 + r] = q4_silu(g1) * u1;
            }
        }
        if (s0 + 2u < end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ----------------------------------------------------------------------------
// Turbo Compacted Batched Down (Q4_SOA32, M=2..15):
//   64 rows/TG (8x fewer TGs -> 8x less inter traffic!), FP16 inter_sh (4.35KB!) + fast cnt==1!
//   Indirect Grid: (2048 / 64, num_active, 1) = (32, num_active, 1) TGs of 128 threads
// ----------------------------------------------------------------------------
kernel void moe_batch_down_q4_soa32(
    device const uint4 *down_data [[buffer(0)]],
    device const half2 *down_scales [[buffer(1)]],
    device const float *inter [[buffer(2)]],
    device const uint32_t *expert_offsets [[buffer(3)]],
    device const Q4SortedRoute *sorted_routes [[buffer(4)]],
    device const uint32_t *active_experts [[buffer(5)]],
    device float *route_out [[buffer(6)]],
    constant Q4MoeParams &p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id.x * 64u;
    if (n0 >= p.hidden) return;

    const uint eid = active_experts[tg_id.y];
    const uint beg = expert_offsets[eid];
    const uint end = expert_offsets[eid + 1u];
    const uint total_cnt = end - beg;
    if (total_cnt == 0u) return;

    const uint half_sg = lane >> 4;
    const uint sb = lane & 15u;
    const uint nsb = p.ffn_dim >> 5; // 16
    const uint row_start = n0 + sg * 16u + half_sg * 8u;

    threadgroup half  inter_sh[4u * 16u * 34u]; // 4352 B
    threadgroup float sum_sh[4u * 16u];         // 256 B
    const uint l_sb = tid >> 3;
    const uint l_c  = (tid & 7u) * 4u;

    for (uint s0 = beg; s0 < end; s0 += 4u) {
        const uint cnt = min(4u, end - s0);
        for (uint k = 0u; k < cnt; ++k) {
            Q4SortedRoute sr = sorted_routes[s0 + k];
            uint orig = sr.row * p.top_k + sr.rank;
            *reinterpret_cast<threadgroup half4 *>(inter_sh + (k * 16u + l_sb) * 34u + l_c) =
                half4(*reinterpret_cast<device const float4 *>(inter + ulong(orig) * p.ffn_dim + l_sb * 32u + l_c));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < cnt * 16u) {
            threadgroup const half *xp = inter_sh + tid * 34u;
            float s = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                half4 v = *reinterpret_cast<threadgroup const half4 *>(xp + i * 4u);
                s += float(v.x + v.y) + float(v.z + v.w);
            }
            sum_sh[tid] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        Q4SortedRoute sr0 = sorted_routes[s0];
        Q4SortedRoute sr1 = (cnt > 1u) ? sorted_routes[s0 + 1u] : sr0;
        Q4SortedRoute sr2 = (cnt > 2u) ? sorted_routes[s0 + 2u] : sr0;
        Q4SortedRoute sr3 = (cnt > 3u) ? sorted_routes[s0 + 3u] : sr0;
        uint o0 = sr0.row * p.top_k + sr0.rank;
        uint o1 = sr1.row * p.top_k + sr1.rank;
        uint o2 = sr2.row * p.top_k + sr2.rank;
        uint o3 = sr3.row * p.top_k + sr3.rank;

        for (uint r = 0u; r < 8u; ++r) {
            const uint out_r = row_start + r;
            const ulong idx = (ulong(eid) * p.hidden + out_r) * nsb + sb;
            const uint4 qv = down_data[idx];
            const half2 dm = down_scales[idx];
            const float d_s = float(dm.x), d_m = float(dm.y);

            half dq0 = 0.0h, dq1 = 0.0h, dq2 = 0.0h, dq3 = 0.0h;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint off = w * 4u;
                uchar4 c = as_type<uchar4>(qv[w]);
                half4 wa = half4(c & 0x0Fu), wb = half4(c >> 4);
                {
                    threadgroup const half *xp = inter_sh + (0u * 16u + sb) * 34u + off;
                    dq0 += moe_hdot4(wa, *reinterpret_cast<threadgroup const half4 *>(xp))
                         + moe_hdot4(wb, *reinterpret_cast<threadgroup const half4 *>(xp + 16u));
                }
                if (cnt > 1u) {
                    threadgroup const half *xp = inter_sh + (1u * 16u + sb) * 34u + off;
                    dq1 += moe_hdot4(wa, *reinterpret_cast<threadgroup const half4 *>(xp))
                         + moe_hdot4(wb, *reinterpret_cast<threadgroup const half4 *>(xp + 16u));
                }
                if (cnt > 2u) {
                    threadgroup const half *xp = inter_sh + (2u * 16u + sb) * 34u + off;
                    dq2 += moe_hdot4(wa, *reinterpret_cast<threadgroup const half4 *>(xp))
                         + moe_hdot4(wb, *reinterpret_cast<threadgroup const half4 *>(xp + 16u));
                }
                if (cnt > 3u) {
                    threadgroup const half *xp = inter_sh + (3u * 16u + sb) * 34u + off;
                    dq3 += moe_hdot4(wa, *reinterpret_cast<threadgroup const half4 *>(xp))
                         + moe_hdot4(wb, *reinterpret_cast<threadgroup const half4 *>(xp + 16u));
                }
            }
            float v0 = half_simd_sum(fma(d_s, float(dq0), d_m * sum_sh[0u * 16u + sb]));
            float v1 = (cnt > 1u) ? half_simd_sum(fma(d_s, float(dq1), d_m * sum_sh[1u * 16u + sb])) : 0.0f;
            float v2 = (cnt > 2u) ? half_simd_sum(fma(d_s, float(dq2), d_m * sum_sh[2u * 16u + sb])) : 0.0f;
            float v3 = (cnt > 3u) ? half_simd_sum(fma(d_s, float(dq3), d_m * sum_sh[3u * 16u + sb])) : 0.0f;
            if (sb == 0u) {
                route_out[ulong(o0) * p.hidden + out_r] = v0 * sr0.weight;
                if (cnt > 1u) route_out[ulong(o1) * p.hidden + out_r] = v1 * sr1.weight;
                if (cnt > 2u) route_out[ulong(o2) * p.hidden + out_r] = v2 * sr2.weight;
                if (cnt > 3u) route_out[ulong(o3) * p.hidden + out_r] = v3 * sr3.weight;
            }
        }
        if (s0 + 4u < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// Turbo Compacted Batched Down (IQ4_SOA32, M=2..15):
//   64 rows/TG (8x fewer TGs -> 8x less inter traffic!), FP16 inter_sh + LUT, fast cnt==1!
//   Indirect Grid: (2048 / 64, num_active, 1) = (32, num_active, 1) TGs of 128 threads
// ----------------------------------------------------------------------------
kernel void moe_batch_down_iq4_soa32(
    device const uint4 *down_data [[buffer(0)]],
    device const half *down_scales [[buffer(1)]],
    device const float *inter [[buffer(2)]],
    device const uint32_t *expert_offsets [[buffer(3)]],
    device const Q4SortedRoute *sorted_routes [[buffer(4)]],
    device const uint32_t *active_experts [[buffer(5)]],
    device float *route_out [[buffer(6)]],
    constant Q4MoeParams &p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id.x * 64u;
    if (n0 >= p.hidden) return;

    const uint eid = active_experts[tg_id.y];
    const uint beg = expert_offsets[eid];
    const uint end = expert_offsets[eid + 1u];
    const uint total_cnt = end - beg;
    if (total_cnt == 0u) return;

    const uint half_sg = lane >> 4;
    const uint sb = lane & 15u;
    const uint nsb = p.ffn_dim >> 5; // 16
    const uint row_start = n0 + sg * 16u + half_sg * 8u;

    threadgroup half inter_sh[4u * 16u * 34u]; // 4352 B -> 2x occupancy!
    threadgroup half lut_sh[16];
    if (tid < 16u) lut_sh[tid] = kValuesIQ4NL_h[tid];
    const uint l_sb = tid >> 3;
    const uint l_c  = (tid & 7u) * 4u;

    if (total_cnt == 1u) {
        Q4SortedRoute sr0 = sorted_routes[beg];
        const uint orig = sr0.row * p.top_k + sr0.rank;
        const float rw = sr0.weight;
        *reinterpret_cast<threadgroup half4 *>(inter_sh + l_sb * 34u + l_c) =
            half4(*reinterpret_cast<device const float4 *>(inter + ulong(orig) * p.ffn_dim + l_sb * 32u + l_c));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *xp = inter_sh + sb * 34u;
        half4 x0a = *reinterpret_cast<threadgroup const half4 *>(xp +  0u);
        half4 x0b = *reinterpret_cast<threadgroup const half4 *>(xp + 16u);
        half4 x1a = *reinterpret_cast<threadgroup const half4 *>(xp +  4u);
        half4 x1b = *reinterpret_cast<threadgroup const half4 *>(xp + 20u);
        half4 x2a = *reinterpret_cast<threadgroup const half4 *>(xp +  8u);
        half4 x2b = *reinterpret_cast<threadgroup const half4 *>(xp + 24u);
        half4 x3a = *reinterpret_cast<threadgroup const half4 *>(xp + 12u);
        half4 x3b = *reinterpret_cast<threadgroup const half4 *>(xp + 28u);

        const ulong dst_base = ulong(orig) * p.hidden + row_start;
        for (uint r = 0u; r < 8u; ++r) {
            const ulong idx = (ulong(eid) * p.hidden + row_start + r) * nsb + sb;
            const uint4 qv = down_data[idx];
            const float dl = float(down_scales[idx]);
            uchar4 c0 = as_type<uchar4>(qv.x);
            uchar4 c1 = as_type<uchar4>(qv.y);
            uchar4 c2 = as_type<uchar4>(qv.z);
            uchar4 c3 = as_type<uchar4>(qv.w);
            half dq = moe_hdot4(iq4_tg_lut4_h(lut_sh, c0 & 0x0Fu), x0a) + moe_hdot4(iq4_tg_lut4_h(lut_sh, c0 >> 4), x0b)
                    + moe_hdot4(iq4_tg_lut4_h(lut_sh, c1 & 0x0Fu), x1a) + moe_hdot4(iq4_tg_lut4_h(lut_sh, c1 >> 4), x1b)
                    + moe_hdot4(iq4_tg_lut4_h(lut_sh, c2 & 0x0Fu), x2a) + moe_hdot4(iq4_tg_lut4_h(lut_sh, c2 >> 4), x2b)
                    + moe_hdot4(iq4_tg_lut4_h(lut_sh, c3 & 0x0Fu), x3a) + moe_hdot4(iq4_tg_lut4_h(lut_sh, c3 >> 4), x3b);
            float val = half_simd_sum(dl * float(dq));
            if (sb == 0u) route_out[dst_base + r] = val * rw;
        }
        return;
    }

    for (uint s0 = beg; s0 < end; s0 += 4u) {
        const uint cnt = min(4u, end - s0);
        for (uint k = 0u; k < cnt; ++k) {
            Q4SortedRoute sr = sorted_routes[s0 + k];
            uint orig = sr.row * p.top_k + sr.rank;
            *reinterpret_cast<threadgroup half4 *>(inter_sh + (k * 16u + l_sb) * 34u + l_c) =
                half4(*reinterpret_cast<device const float4 *>(inter + ulong(orig) * p.ffn_dim + l_sb * 32u + l_c));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        Q4SortedRoute sr0 = sorted_routes[s0];
        Q4SortedRoute sr1 = (cnt > 1u) ? sorted_routes[s0 + 1u] : sr0;
        Q4SortedRoute sr2 = (cnt > 2u) ? sorted_routes[s0 + 2u] : sr0;
        Q4SortedRoute sr3 = (cnt > 3u) ? sorted_routes[s0 + 3u] : sr0;
        uint o0 = sr0.row * p.top_k + sr0.rank;
        uint o1 = sr1.row * p.top_k + sr1.rank;
        uint o2 = sr2.row * p.top_k + sr2.rank;
        uint o3 = sr3.row * p.top_k + sr3.rank;

        for (uint r = 0u; r < 8u; ++r) {
            const uint out_r = row_start + r;
            const ulong idx = (ulong(eid) * p.hidden + out_r) * nsb + sb;
            const uint4 qv = down_data[idx];
            const float dl = float(down_scales[idx]);
            half dq0 = 0.0h, dq1 = 0.0h, dq2 = 0.0h, dq3 = 0.0h;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint off = w * 4u;
                uchar4 c = as_type<uchar4>(qv[w]);
                half4 wa = iq4_tg_lut4_h(lut_sh, c & 0x0Fu), wb = iq4_tg_lut4_h(lut_sh, c >> 4);
                {
                    threadgroup const half *xp = inter_sh + (0u * 16u + sb) * 34u + off;
                    dq0 += moe_hdot4(wa, *reinterpret_cast<threadgroup const half4 *>(xp))
                         + moe_hdot4(wb, *reinterpret_cast<threadgroup const half4 *>(xp + 16u));
                }
                if (cnt > 1u) {
                    threadgroup const half *xp = inter_sh + (1u * 16u + sb) * 34u + off;
                    dq1 += moe_hdot4(wa, *reinterpret_cast<threadgroup const half4 *>(xp))
                         + moe_hdot4(wb, *reinterpret_cast<threadgroup const half4 *>(xp + 16u));
                }
                if (cnt > 2u) {
                    threadgroup const half *xp = inter_sh + (2u * 16u + sb) * 34u + off;
                    dq2 += moe_hdot4(wa, *reinterpret_cast<threadgroup const half4 *>(xp))
                         + moe_hdot4(wb, *reinterpret_cast<threadgroup const half4 *>(xp + 16u));
                }
                if (cnt > 3u) {
                    threadgroup const half *xp = inter_sh + (3u * 16u + sb) * 34u + off;
                    dq3 += moe_hdot4(wa, *reinterpret_cast<threadgroup const half4 *>(xp))
                         + moe_hdot4(wb, *reinterpret_cast<threadgroup const half4 *>(xp + 16u));
                }
            }
            float v0 = half_simd_sum(dl * float(dq0));
            float v1 = (cnt > 1u) ? half_simd_sum(dl * float(dq1)) : 0.0f;
            float v2 = (cnt > 2u) ? half_simd_sum(dl * float(dq2)) : 0.0f;
            float v3 = (cnt > 3u) ? half_simd_sum(dl * float(dq3)) : 0.0f;
            if (sb == 0u) {
                route_out[ulong(o0) * p.hidden + out_r] = v0 * sr0.weight;
                if (cnt > 1u) route_out[ulong(o1) * p.hidden + out_r] = v1 * sr1.weight;
                if (cnt > 2u) route_out[ulong(o2) * p.hidden + out_r] = v2 * sr2.weight;
                if (cnt > 3u) route_out[ulong(o3) * p.hidden + out_r] = v3 * sr3.weight;
            }
        }
        if (s0 + 4u < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct Q4MoeTile {
    uint32_t eid;
    uint32_t s0;
    uint32_t cnt;
};

// Work-splitting bucket sort: splits any expert with more than p.pad2 (0: 32) tokens
// into parallel <=32-token M-tiles -> ZERO GPU core stragglers + full 32x64x32 MMA!
kernel void moe_bucket_sort_tiles(
    device const uint32_t *expert_ids [[buffer(0)]],
    device const float *expert_weights [[buffer(1)]],
    device uint32_t *expert_offsets [[buffer(2)]],
    device Q4SortedRoute *sorted_routes [[buffer(3)]],
    device Q4MoeTile *tiles_out [[buffer(4)]],
    device uint32_t *indirect_args [[buffer(5)]],
    constant Q4MoeParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint total_routes = p.M * p.top_k;
    const uint tile_rows = p.pad2 ? p.pad2 : 32u;
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint sg_sums[8];
    threadgroup uint sg_tiles[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_routes; i += 256u) {
        uint e = expert_ids[i];
        atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    uint n_tiles = (c + tile_rows - 1u) / tile_rows;
    uint local_off = simd_prefix_exclusive_sum(c);
    uint local_t   = simd_prefix_exclusive_sum(n_tiles);
    if (lane == 31u) {
        sg_sums[sg]  = local_off + c;
        sg_tiles[sg] = local_t + n_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint s = (lane < 8u) ? sg_sums[lane] : 0u;
        uint t = (lane < 8u) ? sg_tiles[lane] : 0u;
        uint ps = simd_prefix_exclusive_sum(s);
        uint pt = simd_prefix_exclusive_sum(t);
        if (lane < 8u) {
            sg_sums[lane]  = ps;
            sg_tiles[lane] = pt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off = sg_sums[sg] + local_off;
    uint t_off = sg_tiles[sg] + local_t;
    expert_offsets[tid] = off;
    for (uint k = 0u; k < n_tiles; ++k) {
        uint s0 = off + k * tile_rows;
        uint cnt = min(tile_rows, (off + c) - s0);
        tiles_out[t_off + k] = Q4MoeTile{tid, s0, cnt};
    }
    if (tid == 255u) {
        expert_offsets[256u] = off + c;
        uint total_tiles = t_off + n_tiles;
        indirect_args[0] = p.pad0;
        indirect_args[1] = total_tiles;
        indirect_args[2] = 1u;
        indirect_args[3] = 0u;
        indirect_args[4] = p.pad1;
        indirect_args[5] = total_tiles;
        indirect_args[6] = 1u;
        indirect_args[7] = 0u;
    }
    atomic_store_explicit(&cursors[tid], off, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_routes; i += 256u) {
        uint e = expert_ids[i];
        uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_routes[pos] = Q4SortedRoute{i / p.top_k, i % p.top_k, expert_weights[i]};
    }
}

// ----------------------------------------------------------------------------
// Ultra-Fast 8KB Zero-Spill Work-Split FP16 MMA Prefill Gate+Up+SwiGLU (IQ4_SOA32):
//   Tile: BM <= 32 (dynamic 8/16/32!), BN = 32, BK = 32!
//   SMEM = ONLY 8 KB (A[32][40]=2560B + Bg[32][40]=2560B + Bu[32][40]=2560B = 7680B)
//   -> 4 TGs/CORE (16 sgs/core!), EXACTLY 8 MMA accumulators/sg (ZERO spills!),
//   2 threads/sub-block (uint2 -> half the LUT work/thread!), single-pass epilogue!
//   Indirect Grid: (512 / 32, total_tiles, 1) = (16, total_tiles, 1) TGs of 128 threads
// ----------------------------------------------------------------------------
kernel void moe_prefill_gate_up_iq4_soa32(
    device const uint2 *gate_data [[buffer(0)]],
    device const half *gate_scales [[buffer(1)]],
    device const uint2 *up_data [[buffer(2)]],
    device const half *up_scales [[buffer(3)]],
    device const float *X [[buffer(4)]],
    device const Q4SortedRoute *sorted_routes [[buffer(5)]],
    device const Q4MoeTile *tiles [[buffer(6)]],
    device float *inter [[buffer(7)]],
    constant Q4MoeParams &p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id.x * 32u;
    if (n0 >= p.ffn_dim) return;

    const Q4MoeTile tile = tiles[tg_id.y];
    const uint eid = tile.eid;
    const uint s0  = tile.s0;
    const uint cnt = tile.cnt;
    if (cnt == 0u) return;

    // 8192 B overlaid: A[32][40] + Bg[32][40] + Bu[32][40] = 7680B; C_g[32][32] + C_u[32][32] = 8192B!
    threadgroup uint smem[2048];
    threadgroup uint rows_tg[32];
    threadgroup uint orig_tg[32];
    threadgroup half lut_sh[16];

    if (tid < 16u) lut_sh[tid] = kValuesIQ4NL_h[tid];
    if (tid < 32u) {
        if (tid < cnt) {
            Q4SortedRoute sr = sorted_routes[s0 + tid];
            rows_tg[tid] = sr.row;
            orig_tg[tid] = sr.row * p.top_k + sr.rank;
        } else {
            rows_tg[tid] = 0u;
            orig_tg[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half *A_tile  = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *Bg_tile = A_tile + (32u * 40u);
    threadgroup half *Bu_tile = Bg_tile + (32u * 40u);

    const uint nsb = p.hidden >> 5; // 64
    const ulong exp_n0 = ulong(eid) * p.ffn_dim + n0;

    // A load: 128 threads -> 32 rows x 4 threads/row (8 elems = 2 float4/thread)
    const uint a_r = tid >> 2;
    const uint a_c = (tid & 3u) * 8u;
    // B load: tid 0..63 -> Bg[32][32] (2 thr/row, 1 uint2/thr!), tid 64..127 -> Bu[32][32]
    const bool is_up = (tid >= 64u);
    const uint b_tid = tid & 63u;
    const uint b_r   = b_tid >> 1;  // 0..31
    const uint b_h   = b_tid & 1u;  // 0 or 1 (first/second 8B of sub-block)
    const ulong b_row_sb = (exp_n0 + b_r) * nsb;
    threadgroup half *b_dst = (is_up ? Bu_tile : Bg_tile) + b_r * 40u + b_h * 8u;

    const bool bm16 = (cnt <= 16u);
    const bool bm8  = (cnt <= 8u);

    if (bm16) {
        // 4 sgs split N=32 (sg_n = sg * 8 -> 2x1 for bm16, 1x1 for bm8, Gate+Up = 2..4 accs/sg!)
        const uint sg_n = sg * 8u;
        simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.hidden; k0 += 32u) {
            if (a_r < cnt) {
                device const float *xp = X + ulong(rows_tg[a_r]) * p.hidden + k0 + a_c;
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
            } else if (a_r < (bm8 ? 8u : 16u)) {
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
            }

            const ulong si = b_row_sb + (k0 >> 5);
            uint2 qv = is_up ? up_data[si * 2u + b_h] : gate_data[si * 2u + b_h];
            half dl  = is_up ? up_scales[si] : gate_scales[si];
            uchar4 c0 = as_type<uchar4>(qv.x), c1 = as_type<uchar4>(qv.y);
            *reinterpret_cast<threadgroup half4 *>(b_dst +  0u) = iq4_tg_lut4_h(lut_sh, c0 & 0x0Fu) * dl;
            *reinterpret_cast<threadgroup half4 *>(b_dst + 16u) = iq4_tg_lut4_h(lut_sh, c0 >> 4)    * dl;
            *reinterpret_cast<threadgroup half4 *>(b_dst +  4u) = iq4_tg_lut4_h(lut_sh, c1 & 0x0Fu) * dl;
            *reinterpret_cast<threadgroup half4 *>(b_dst + 20u) = iq4_tg_lut4_h(lut_sh, c1 >> 4)    * dl;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (bm8) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, bg, bu;
                    simdgroup_load(a0, A_tile + ks, 40u);
                    simdgroup_load(bg, Bg_tile + sg_n * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_load(bu, Bu_tile + sg_n * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(g0, a0, bg, g0);
                    simdgroup_multiply_accumulate(u0, a0, bu, u0);
                }
            } else {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, a1, bg, bu;
                    simdgroup_load(a0, A_tile + 0u * 40u + ks, 40u);
                    simdgroup_load(a1, A_tile + 8u * 40u + ks, 40u);
                    simdgroup_load(bg, Bg_tile + sg_n * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_load(bu, Bu_tile + sg_n * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(g0, a0, bg, g0);
                    simdgroup_multiply_accumulate(g1, a1, bg, g1);
                    simdgroup_multiply_accumulate(u0, a0, bu, u0);
                    simdgroup_multiply_accumulate(u1, a1, bu, u1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float *C_g = reinterpret_cast<threadgroup float *>(smem);
        threadgroup float *C_u = C_g + (16u * 32u);
        simdgroup_store(g0, C_g + sg_n, 32u);
        simdgroup_store(u0, C_u + sg_n, 32u);
        if (!bm8) {
            simdgroup_store(g1, C_g + 8u * 32u + sg_n, 32u);
            simdgroup_store(u1, C_u + 8u * 32u + sg_n, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cr = tid >> 3;        // 0..15
        const uint cc = (tid & 7u) * 4u; // 0, 4, .., 28
        if (cr < cnt) {
            float4 gv = *reinterpret_cast<threadgroup const float4 *>(C_g + cr * 32u + cc);
            float4 uv = *reinterpret_cast<threadgroup const float4 *>(C_u + cr * 32u + cc);
            *reinterpret_cast<device float4 *>(inter + ulong(orig_tg[cr]) * p.ffn_dim + n0 + cc) =
                float4(q4_silu(gv.x) * uv.x, q4_silu(gv.y) * uv.y, q4_silu(gv.z) * uv.z, q4_silu(gv.w) * uv.w);
        }
        return;
    }

    // Full BM = 32, BN = 32, BK = 32 (4 sgs in 2x2 grid: each sg owns 16x16 for Gate & Up = 8 accs TOTAL -> ZERO SPILLS!)
    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 16u;
    simdgroup_float8x8 g_acc[2][2], u_acc[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            g_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            u_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    for (uint k0 = 0u; k0 < p.hidden; k0 += 32u) {
        if (a_r < cnt) {
            device const float *xp = X + ulong(rows_tg[a_r]) * p.hidden + k0 + a_c;
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
        }

        const ulong si = b_row_sb + (k0 >> 5);
        uint2 qv = is_up ? up_data[si * 2u + b_h] : gate_data[si * 2u + b_h];
        half dl  = is_up ? up_scales[si] : gate_scales[si];
        uchar4 c0 = as_type<uchar4>(qv.x), c1 = as_type<uchar4>(qv.y);
        *reinterpret_cast<threadgroup half4 *>(b_dst +  0u) = iq4_tg_lut4_h(lut_sh, c0 & 0x0Fu) * dl;
        *reinterpret_cast<threadgroup half4 *>(b_dst + 16u) = iq4_tg_lut4_h(lut_sh, c0 >> 4)    * dl;
        *reinterpret_cast<threadgroup half4 *>(b_dst +  4u) = iq4_tg_lut4_h(lut_sh, c1 & 0x0Fu) * dl;
        *reinterpret_cast<threadgroup half4 *>(b_dst + 20u) = iq4_tg_lut4_h(lut_sh, c1 >> 4)    * dl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, A_tile + (sg_m + 0u) * 40u + ks, 40u);
            simdgroup_load(a1, A_tile + (sg_m + 8u) * 40u + ks, 40u);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_half8x8 bg, bu;
                simdgroup_load(bg, Bg_tile + (sg_n + j * 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(g_acc[0][j], a0, bg, g_acc[0][j]);
                simdgroup_multiply_accumulate(g_acc[1][j], a1, bg, g_acc[1][j]);
                simdgroup_load(bu, Bu_tile + (sg_n + j * 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(u_acc[0][j], a0, bu, u_acc[0][j]);
                simdgroup_multiply_accumulate(u_acc[1][j], a1, bu, u_acc[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Single-pass epilogue: C_g[32][32] (4096B) + C_u[32][32] (4096B) = 8192B!
    threadgroup float *C_g = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *C_u = C_g + (32u * 32u);
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(g_acc[i][j], C_g + (sg_m + i * 8u) * 32u + (sg_n + j * 8u), 32u);
            simdgroup_store(u_acc[i][j], C_u + (sg_m + i * 8u) * 32u + (sg_n + j * 8u), 32u);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads x 8 floats (2 float4s) = 1024 floats (32 x 32)
    const uint cr = tid >> 2;        // 0..31
    const uint cc = (tid & 3u) * 8u; // 0, 8, 16, 24
    if (cr < cnt) {
        ulong dst_base = ulong(orig_tg[cr]) * p.ffn_dim + n0 + cc;
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            float4 gv = *reinterpret_cast<threadgroup const float4 *>(C_g + cr * 32u + cc + i * 4u);
            float4 uv = *reinterpret_cast<threadgroup const float4 *>(C_u + cr * 32u + cc + i * 4u);
            *reinterpret_cast<device float4 *>(inter + dst_base + i * 4u) =
                float4(q4_silu(gv.x) * uv.x, q4_silu(gv.y) * uv.y, q4_silu(gv.z) * uv.z, q4_silu(gv.w) * uv.w);
        }
    }
}

// ----------------------------------------------------------------------------
// Ultra-Fast Work-Split Hardware FP16 MMA Prefill Down (Q4_SOA32):
//   Tile: BM <= 32 (dynamic 8/16/32!), BN = 64, BK = 32!
//   SMEM = ONLY 8 KB (A[32][40]+B[64][40] = 7680 B, overlaid with C[32][64] = 8192 B)
//   -> 4 TGs/CORE MAX OCCUPANCY, IDENTICAL 4.92-TF TILE TO gemm_q8_0_tiled!
//   Indirect Grid: (2048 / 64, total_tiles, 1) = (32, total_tiles, 1) TGs of 128 threads
// ----------------------------------------------------------------------------
kernel void moe_prefill_down_q4_soa32(
    device const uint2 *down_data [[buffer(0)]],
    device const half2 *down_scales [[buffer(1)]],
    device const float *inter [[buffer(2)]],
    device const Q4SortedRoute *sorted_routes [[buffer(3)]],
    device const Q4MoeTile *tiles [[buffer(4)]],
    device float *route_out [[buffer(5)]],
    constant Q4MoeParams &p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id.x * 64u;
    if (n0 >= p.hidden) return;

    const Q4MoeTile tile = tiles[tg_id.y];
    const uint eid = tile.eid;
    const uint s0  = tile.s0;
    const uint cnt = tile.cnt;
    if (cnt == 0u) return;

    threadgroup uint smem[2048]; // 8192 B -> 4 TGs/core!
    threadgroup uint orig_tg[32];
    threadgroup float w_tg[32];

    if (tid < 32u) {
        if (tid < cnt) {
            Q4SortedRoute sr = sorted_routes[s0 + tid];
            orig_tg[tid] = sr.row * p.top_k + sr.rank;
            w_tg[tid] = sr.weight;
        } else {
            orig_tg[tid] = 0u;
            w_tg[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half *A_tile  = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile  = A_tile + (32u * 40u);
    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);

    const uint nsb = p.ffn_dim >> 5; // 16
    const ulong exp_n0 = ulong(eid) * p.hidden + n0;

    // A load: 128 threads -> 32 rows x 4 threads/row (8 elems = 2 float4/thread)
    const uint a_r = tid >> 2;
    const uint a_c = (tid & 3u) * 8u;
    // B load: 128 threads -> 64 rows x 2 threads/row (1 uint2 = 8B = 16 elems/thread!)
    const uint b_r = tid >> 1;
    const uint b_h = tid & 1u;
    const ulong b_row_sb = (exp_n0 + b_r) * nsb;
    threadgroup half *b_dst = B_tile + b_r * 40u + b_h * 8u;

    const bool bm16 = (cnt <= 16u);
    const bool bm8  = (cnt <= 8u);

    if (bm16) {
        const uint sg_n = sg * 16u;
        simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.ffn_dim; k0 += 32u) {
            if (a_r < cnt) {
                device const float *xp = inter + ulong(orig_tg[a_r]) * p.ffn_dim + k0 + a_c;
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
            } else if (a_r < (bm8 ? 8u : 16u)) {
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
            }

            const ulong si = b_row_sb + (k0 >> 5);
            uint2 qv = down_data[si * 2u + b_h];
            half2 dm = down_scales[si];
            half ds = dm.x, dmin = dm.y;
            uchar4 c0 = as_type<uchar4>(qv.x), c1 = as_type<uchar4>(qv.y);
            *reinterpret_cast<threadgroup half4 *>(b_dst +  0u) = fma(half4(c0 & 0x0Fu), ds, dmin);
            *reinterpret_cast<threadgroup half4 *>(b_dst + 16u) = fma(half4(c0 >> 4),    ds, dmin);
            *reinterpret_cast<threadgroup half4 *>(b_dst +  4u) = fma(half4(c1 & 0x0Fu), ds, dmin);
            *reinterpret_cast<threadgroup half4 *>(b_dst + 20u) = fma(half4(c1 >> 4),    ds, dmin);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (bm8) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 ma0, mb0, mb1;
                    simdgroup_load(ma0, A_tile + ks, 40u);
                    simdgroup_load(mb0, B_tile + (sg_n + 0u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_load(mb1, B_tile + (sg_n + 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
                    simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
                }
            } else {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 ma0, ma1, mb0, mb1;
                    simdgroup_load(ma0, A_tile + 0u * 40u + ks, 40u);
                    simdgroup_load(ma1, A_tile + 8u * 40u + ks, 40u);
                    simdgroup_load(mb0, B_tile + (sg_n + 0u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_load(mb1, B_tile + (sg_n + 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
                    simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
                    simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
                    simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(a00, C_tile + sg_n + 0u, 64u);
        simdgroup_store(a01, C_tile + sg_n + 8u, 64u);
        if (!bm8) {
            simdgroup_store(a10, C_tile + 8u * 64u + sg_n + 0u, 64u);
            simdgroup_store(a11, C_tile + 8u * 64u + sg_n + 8u, 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cr = tid >> 3;
        const uint cc = (tid & 7u) * 8u;
        if (cr < cnt) {
            float rw = w_tg[cr];
            ulong dst_base = ulong(orig_tg[cr]) * p.hidden + n0 + cc;
            *reinterpret_cast<device float4 *>(route_out + dst_base + 0u) =
                (*reinterpret_cast<threadgroup const float4 *>(C_tile + cr * 64u + cc + 0u)) * rw;
            *reinterpret_cast<device float4 *>(route_out + dst_base + 4u) =
                (*reinterpret_cast<threadgroup const float4 *>(C_tile + cr * 64u + cc + 4u)) * rw;
        }
        return;
    }

    // Full BM = 32, BN = 64, BK = 32 (4.92-TF tile!)
    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.ffn_dim; k0 += 32u) {
        if (a_r < cnt) {
            device const float *xp = inter + ulong(orig_tg[a_r]) * p.ffn_dim + k0 + a_c;
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
        }

        const ulong si = b_row_sb + (k0 >> 5);
        uint2 qv = down_data[si * 2u + b_h];
        half2 dm = down_scales[si];
        half ds = dm.x, dmin = dm.y;
        uchar4 c0 = as_type<uchar4>(qv.x), c1 = as_type<uchar4>(qv.y);
        *reinterpret_cast<threadgroup half4 *>(b_dst +  0u) = fma(half4(c0 & 0x0Fu), ds, dmin);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 16u) = fma(half4(c0 >> 4),    ds, dmin);
        *reinterpret_cast<threadgroup half4 *>(b_dst +  4u) = fma(half4(c1 & 0x0Fu), ds, dmin);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 20u) = fma(half4(c1 >> 4),    ds, dmin);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, A_tile + (sg_m + 0u) * 40u + ks, 40u);
            simdgroup_load(ma1, A_tile + (sg_m + 8u) * 40u + ks, 40u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, B_tile + (sg_n + j * 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc[0][j], ma0, mb, acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], ma1, mb, acc[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], C_tile + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads store 32 x 64 = 2048 floats (4 float4/thread!)
    const uint c_r = tid >> 2;
    const uint c_col0 = (tid & 3u) * 16u;
    if (c_r < cnt) {
        float rw = w_tg[c_r];
        ulong dst_base = ulong(orig_tg[c_r]) * p.hidden + n0 + c_col0;
        threadgroup const float *src = C_tile + c_r * 64u + c_col0;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            *reinterpret_cast<device float4 *>(route_out + dst_base + i * 4u) =
                (*reinterpret_cast<threadgroup const float4 *>(src + i * 4u)) * rw;
        }
    }
}

// Work-Split Hardware FP16 MMA Prefill Down (IQ4_SOA32):
// Indirect Grid: (2048 / 64, total_tiles, 1) = (32, total_tiles, 1) TGs of 128 threads
kernel void moe_prefill_down_iq4_soa32(
    device const uint2 *down_data [[buffer(0)]],
    device const half *down_scales [[buffer(1)]],
    device const float *inter [[buffer(2)]],
    device const Q4SortedRoute *sorted_routes [[buffer(3)]],
    device const Q4MoeTile *tiles [[buffer(4)]],
    device float *route_out [[buffer(5)]],
    constant Q4MoeParams &p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id.x * 64u;
    if (n0 >= p.hidden) return;

    const Q4MoeTile tile = tiles[tg_id.y];
    const uint eid = tile.eid;
    const uint s0  = tile.s0;
    const uint cnt = tile.cnt;
    if (cnt == 0u) return;

    threadgroup uint smem[2048]; // 8192 B -> 4 TGs/core!
    threadgroup uint orig_tg[32];
    threadgroup float w_tg[32];
    threadgroup half lut_sh[16];

    if (tid < 16u) lut_sh[tid] = kValuesIQ4NL_h[tid];
    if (tid < 32u) {
        if (tid < cnt) {
            Q4SortedRoute sr = sorted_routes[s0 + tid];
            orig_tg[tid] = sr.row * p.top_k + sr.rank;
            w_tg[tid] = sr.weight;
        } else {
            orig_tg[tid] = 0u;
            w_tg[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half *A_tile  = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile  = A_tile + (32u * 40u);
    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);

    const uint nsb = p.ffn_dim >> 5; // 16
    const ulong exp_n0 = ulong(eid) * p.hidden + n0;

    const uint a_r = tid >> 2;
    const uint a_c = (tid & 3u) * 8u;
    const uint b_r = tid >> 1;
    const uint b_h = tid & 1u;
    const ulong b_row_sb = (exp_n0 + b_r) * nsb;
    threadgroup half *b_dst = B_tile + b_r * 40u + b_h * 8u;

    const bool bm16 = (cnt <= 16u);
    const bool bm8  = (cnt <= 8u);

    if (bm16) {
        const uint sg_n = sg * 16u;
        simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.ffn_dim; k0 += 32u) {
            if (a_r < cnt) {
                device const float *xp = inter + ulong(orig_tg[a_r]) * p.ffn_dim + k0 + a_c;
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
            } else if (a_r < (bm8 ? 8u : 16u)) {
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
            }

            const ulong si = b_row_sb + (k0 >> 5);
            uint2 qv = down_data[si * 2u + b_h];
            half dl  = down_scales[si];
            uchar4 c0 = as_type<uchar4>(qv.x), c1 = as_type<uchar4>(qv.y);
            *reinterpret_cast<threadgroup half4 *>(b_dst +  0u) = iq4_tg_lut4_h(lut_sh, c0 & 0x0Fu) * dl;
            *reinterpret_cast<threadgroup half4 *>(b_dst + 16u) = iq4_tg_lut4_h(lut_sh, c0 >> 4)    * dl;
            *reinterpret_cast<threadgroup half4 *>(b_dst +  4u) = iq4_tg_lut4_h(lut_sh, c1 & 0x0Fu) * dl;
            *reinterpret_cast<threadgroup half4 *>(b_dst + 20u) = iq4_tg_lut4_h(lut_sh, c1 >> 4)    * dl;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (bm8) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 ma0, mb0, mb1;
                    simdgroup_load(ma0, A_tile + ks, 40u);
                    simdgroup_load(mb0, B_tile + (sg_n + 0u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_load(mb1, B_tile + (sg_n + 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
                    simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
                }
            } else {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 ma0, ma1, mb0, mb1;
                    simdgroup_load(ma0, A_tile + 0u * 40u + ks, 40u);
                    simdgroup_load(ma1, A_tile + 8u * 40u + ks, 40u);
                    simdgroup_load(mb0, B_tile + (sg_n + 0u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_load(mb1, B_tile + (sg_n + 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
                    simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
                    simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
                    simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(a00, C_tile + sg_n + 0u, 64u);
        simdgroup_store(a01, C_tile + sg_n + 8u, 64u);
        if (!bm8) {
            simdgroup_store(a10, C_tile + 8u * 64u + sg_n + 0u, 64u);
            simdgroup_store(a11, C_tile + 8u * 64u + sg_n + 8u, 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cr = tid >> 3;
        const uint cc = (tid & 7u) * 8u;
        if (cr < cnt) {
            float rw = w_tg[cr];
            ulong dst_base = ulong(orig_tg[cr]) * p.hidden + n0 + cc;
            *reinterpret_cast<device float4 *>(route_out + dst_base + 0u) =
                (*reinterpret_cast<threadgroup const float4 *>(C_tile + cr * 64u + cc + 0u)) * rw;
            *reinterpret_cast<device float4 *>(route_out + dst_base + 4u) =
                (*reinterpret_cast<threadgroup const float4 *>(C_tile + cr * 64u + cc + 4u)) * rw;
        }
        return;
    }

    // Full BM = 32, BN = 64, BK = 32
    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.ffn_dim; k0 += 32u) {
        if (a_r < cnt) {
            device const float *xp = inter + ulong(orig_tg[a_r]) * p.ffn_dim + k0 + a_c;
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
        }

        const ulong si = b_row_sb + (k0 >> 5);
        uint2 qv = down_data[si * 2u + b_h];
        half dl  = down_scales[si];
        uchar4 c0 = as_type<uchar4>(qv.x), c1 = as_type<uchar4>(qv.y);
        *reinterpret_cast<threadgroup half4 *>(b_dst +  0u) = iq4_tg_lut4_h(lut_sh, c0 & 0x0Fu) * dl;
        *reinterpret_cast<threadgroup half4 *>(b_dst + 16u) = iq4_tg_lut4_h(lut_sh, c0 >> 4)    * dl;
        *reinterpret_cast<threadgroup half4 *>(b_dst +  4u) = iq4_tg_lut4_h(lut_sh, c1 & 0x0Fu) * dl;
        *reinterpret_cast<threadgroup half4 *>(b_dst + 20u) = iq4_tg_lut4_h(lut_sh, c1 >> 4)    * dl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, A_tile + (sg_m + 0u) * 40u + ks, 40u);
            simdgroup_load(ma1, A_tile + (sg_m + 8u) * 40u + ks, 40u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, B_tile + (sg_n + j * 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc[0][j], ma0, mb, acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], ma1, mb, acc[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], C_tile + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_r = tid >> 2;
    const uint c_col0 = (tid & 3u) * 16u;
    if (c_r < cnt) {
        float rw = w_tg[c_r];
        ulong dst_base = ulong(orig_tg[c_r]) * p.hidden + n0 + c_col0;
        threadgroup const float *src = C_tile + c_r * 64u + c_col0;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            *reinterpret_cast<device float4 *>(route_out + dst_base + i * 4u) =
                (*reinterpret_cast<threadgroup const float4 *>(src + i * 4u)) * rw;
        }
    }
}

// Deterministic vectorized float4 reduction of 8 weighted routes -> branch[M, 2048]
// Grid: (M, 2) TGs of 256 threads (2 * 256 * 4 = 2048!)
kernel void moe_prefill_reduce_routes(
    device const float *route_out [[buffer(0)]],
    device float *branch [[buffer(1)]],
    constant Q4MoeParams &p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tg_id.x;
    uint d4 = tg_id.y * 256u + tid; // float4 index (0..511)
    if (row >= p.M || d4 >= (p.hidden >> 2)) return;
    uint stride4 = p.hidden >> 2;
    device const float4 *ro4 = reinterpret_cast<device const float4 *>(route_out);
    float4 sum = float4(0.0f);
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        sum += ro4[ulong(row * 8u + r) * stride4 + d4];
    }
    reinterpret_cast<device float4 *>(branch)[ulong(row) * stride4 + d4] = sum;
}

// ----------------------------------------------------------------------------
// 6. Shared Expert (Q8_0):
//    - Small M (1..8): template-specialized zero-spill vectorized kernels
//    - Prefill (M >= 9): gemm_q8_0_tiled + dflash_swiglu + moe_shared_scale_add
// ----------------------------------------------------------------------------
template <uint M_T>
inline void moe_shared_gate_up_impl(
    device const uchar *gate_w, device const uchar *up_w,
    device const float *X, device float *sh_inter,
    constant Q4MoeParams &p, uint tg_id, uint lane, uint sg
) {
    const uint nb = p.hidden >> 5;
    const uint g = lane >> 2;         // 0..7 (8 blocks/iter = 272B coalesced!)
    const uint l = (lane & 3u) * 8u;  // 0, 8, 16, 24

    if (M_T == 8u) {
        // 4 sgs/TG (128 threads), 1 row/sg -> ZERO register spills!
        const uint out0 = tg_id * 4u + sg;
        if (out0 >= p.ffn_dim) return;
        device const BlockQ8_0 *gw0 = reinterpret_cast<device const BlockQ8_0 *>(gate_w) + ulong(out0) * nb;
        device const BlockQ8_0 *uw0 = reinterpret_cast<device const BlockQ8_0 *>(up_w) + ulong(out0) * nb;
        float g0[8] = {0,0,0,0,0,0,0,0}, u0[8] = {0,0,0,0,0,0,0,0};
        for (uint b = g; b < nb; b += 8u) {
            uint col = b * 32u + l;
            float dg = float(gw0[b].d), du = float(uw0[b].d);
            float4 gqa = float4(*reinterpret_cast<device const packed_char4 *>(gw0[b].qs + l));
            float4 gqb = float4(*reinterpret_cast<device const packed_char4 *>(gw0[b].qs + l + 4u));
            float4 uqa = float4(*reinterpret_cast<device const packed_char4 *>(uw0[b].qs + l));
            float4 uqb = float4(*reinterpret_cast<device const packed_char4 *>(uw0[b].qs + l + 4u));
            #pragma unroll
            for (uint m = 0u; m < 8u; ++m) {
                uint rm = min(m, p.M - 1u);
                device const float *xp = X + ulong(rm) * p.hidden + col;
                float4 xa = *reinterpret_cast<device const float4 *>(xp);
                float4 xb = *reinterpret_cast<device const float4 *>(xp + 4u);
                g0[m] = fma(dg, moe_dot4(gqa, xa) + moe_dot4(gqb, xb), g0[m]);
                u0[m] = fma(du, moe_dot4(uqa, xa) + moe_dot4(uqb, xb), u0[m]);
            }
        }
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
            float vg = simd_sum(g0[m]), vu = simd_sum(u0[m]);
            if (lane == 0u && m < p.M) sh_inter[ulong(m) * p.ffn_dim + out0] = q4_silu(vg) * vu;
        }
        return;
    }

    // M_T=1,2,4: 4 sgs/TG (128 threads), 1 row/sg = 4 rows/TG -> 128 TGs (full 24-core occupancy, <24 regs!)
    const uint out0 = tg_id * 4u + sg;
    if (out0 >= p.ffn_dim) return;
    device const BlockQ8_0 *gw0 = reinterpret_cast<device const BlockQ8_0 *>(gate_w) + ulong(out0) * nb;
    device const BlockQ8_0 *uw0 = reinterpret_cast<device const BlockQ8_0 *>(up_w) + ulong(out0) * nb;

    float g0[M_T], u0[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) { g0[m] = 0.0f; u0[m] = 0.0f; }

    for (uint b = g; b < nb; b += 8u) {
        uint col = b * 32u + l;
        float dg = float(gw0[b].d), du = float(uw0[b].d);
        float4 gqa = float4(*reinterpret_cast<device const packed_char4 *>(gw0[b].qs + l));
        float4 gqb = float4(*reinterpret_cast<device const packed_char4 *>(gw0[b].qs + l + 4u));
        float4 uqa = float4(*reinterpret_cast<device const packed_char4 *>(uw0[b].qs + l));
        float4 uqb = float4(*reinterpret_cast<device const packed_char4 *>(uw0[b].qs + l + 4u));
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            device const float *xp = X + ulong(rm) * p.hidden + col;
            float4 xa = *reinterpret_cast<device const float4 *>(xp);
            float4 xb = *reinterpret_cast<device const float4 *>(xp + 4u);
            g0[m] = fma(dg, moe_dot4(gqa, xa) + moe_dot4(gqb, xb), g0[m]);
            u0[m] = fma(du, moe_dot4(uqa, xa) + moe_dot4(uqb, xb), u0[m]);
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) {
        float vg = simd_sum(g0[m]), vu = simd_sum(u0[m]);
        if (lane == 0u && m < p.M) sh_inter[ulong(m) * p.ffn_dim + out0] = q4_silu(vg) * vu;
    }
}

template <uint M_T>
inline void moe_shared_down_add_impl(
    device const uchar *down_w, device const float *sh_inter,
    device const float *shexp_gate, device float *branch,
    constant Q4MoeParams &p, uint tg_id, uint lane, uint sg
) {
    // 4 sgs/TG (128 threads), 2 rows/sg = 8 rows/TG (M<=4) or 1 row/sg = 4 rows/TG (M=8)
    // 8 blocks/iter -> ONLY 2 ITERATIONS for K=512 (nb=16)!
    const uint nb = p.ffn_dim >> 5; // 16
    const uint g = lane >> 2;
    const uint l = (lane & 3u) * 8u;

    if (M_T == 8u) {
        const uint out0 = tg_id * 4u + sg;
        if (out0 >= p.hidden) return;
        device const BlockQ8_0 *dw0 = reinterpret_cast<device const BlockQ8_0 *>(down_w) + ulong(out0) * nb;
        float a0[8] = {0,0,0,0,0,0,0,0};
        for (uint b = g; b < nb; b += 8u) {
            uint col = b * 32u + l;
            float dd = float(dw0[b].d);
            float4 qa = float4(*reinterpret_cast<device const packed_char4 *>(dw0[b].qs + l));
            float4 qb = float4(*reinterpret_cast<device const packed_char4 *>(dw0[b].qs + l + 4u));
            #pragma unroll
            for (uint m = 0u; m < 8u; ++m) {
                uint rm = min(m, p.M - 1u);
                device const float *xp = sh_inter + ulong(rm) * p.ffn_dim + col;
                float4 xa = *reinterpret_cast<device const float4 *>(xp);
                float4 xb = *reinterpret_cast<device const float4 *>(xp + 4u);
                a0[m] = fma(dd, moe_dot4(qa, xa) + moe_dot4(qb, xb), a0[m]);
            }
        }
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
            float v = simd_sum(a0[m]);
            if (lane == 0u && m < p.M) {
                ulong dst = ulong(m) * p.hidden + out0;
                branch[dst] = fma(v, shexp_gate[m], branch[dst]);
            }
        }
        return;
    }

    const uint out0 = tg_id * 8u + sg * 2u;
    if (out0 >= p.hidden) return;
    device const BlockQ8_0 *dw0 = reinterpret_cast<device const BlockQ8_0 *>(down_w) + ulong(out0) * nb;
    device const BlockQ8_0 *dw1 = dw0 + nb;

    float a0[M_T], a1[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (uint b = g; b < nb; b += 8u) {
        uint col = b * 32u + l;
        float d0 = float(dw0[b].d), d1 = float(dw1[b].d);
        float4 q0a = float4(*reinterpret_cast<device const packed_char4 *>(dw0[b].qs + l));
        float4 q0b = float4(*reinterpret_cast<device const packed_char4 *>(dw0[b].qs + l + 4u));
        float4 q1a = float4(*reinterpret_cast<device const packed_char4 *>(dw1[b].qs + l));
        float4 q1b = float4(*reinterpret_cast<device const packed_char4 *>(dw1[b].qs + l + 4u));
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            device const float *xp = sh_inter + ulong(rm) * p.ffn_dim + col;
            float4 xa = *reinterpret_cast<device const float4 *>(xp);
            float4 xb = *reinterpret_cast<device const float4 *>(xp + 4u);
            a0[m] = fma(d0, moe_dot4(q0a, xa) + moe_dot4(q0b, xb), a0[m]);
            a1[m] = fma(d1, moe_dot4(q1a, xa) + moe_dot4(q1b, xb), a1[m]);
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) {
        float v0 = simd_sum(a0[m]);
        float v1 = simd_sum(a1[m]);
        if (lane == 0u && m < p.M) {
            float g_s = shexp_gate[m];
            ulong dst = ulong(m) * p.hidden + out0;
            branch[dst]      = fma(v0, g_s, branch[dst]);
            branch[dst + 1u] = fma(v1, g_s, branch[dst + 1u]);
        }
    }
}

#define DEFINE_SHARED_MOE(M_VAL) kernel void moe_shared_gate_up_q8_0_m##M_VAL(device const uchar *gw [[buffer(0)]], device const uchar *uw [[buffer(1)]], device const float *X [[buffer(2)]], device float *sh_inter [[buffer(3)]], constant Q4MoeParams &p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { moe_shared_gate_up_impl<M_VAL##u>(gw, uw, X, sh_inter, p, tg, lane, sg); } kernel void moe_shared_down_add_q8_0_m##M_VAL(device const uchar *dw [[buffer(0)]], device const float *sh_inter [[buffer(1)]], device const float *shexp_gate [[buffer(2)]], device float *branch [[buffer(3)]], constant Q4MoeParams &p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { moe_shared_down_add_impl<M_VAL##u>(dw, sh_inter, shexp_gate, branch, p, tg, lane, sg); }

DEFINE_SHARED_MOE(1)
DEFINE_SHARED_MOE(2)
DEFINE_SHARED_MOE(4)
DEFINE_SHARED_MOE(8)

// Batched M=3..8 Shared Expert Gate+Up Split-K MMA (BM=8, BN=16, BK=64, 5.7 KB SMEM)
// Grid: (512/16, split_k, 1) of 128 threads -> 2 sgs gate, 2 sgs up sharing A_tile!
kernel void moe_shared_gate_up_q8_0_mma_splitk(
    device const uchar *gate_w [[buffer(0)]],
    device const uchar *up_w [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *part [[buffer(3)]], // [2, split_k, M, 512] (0=gate, 1=up)
    constant Q4MoeParams &p [[buffer(4)]],
    constant uint32_t &split_k [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id.x * 16u;
    const uint sk = tg_id.y;
    if (n0 >= p.ffn_dim || sk >= split_k) return;

    const uint k_per = p.hidden / split_k;
    const uint k_beg = sk * k_per;
    const uint k_end = k_beg + k_per;

    threadgroup uint smem[1440]; // A[8][72] + Bg[16][72] + Bu[16][72] = 5760 B
    threadgroup half *A_tile  = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *Bg_tile = A_tile + (8u * 72u);
    threadgroup half *Bu_tile = Bg_tile + (16u * 72u);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint is_up = sg >> 1;
    const uint sg_n = (sg & 1u) * 8u;
    const uint a_r = tid >> 4;
    const uint a_c = (tid & 15u) * 4u;
    const uint ht = tid & 63u;
    const uint b_r = ht >> 2;
    const uint b_k = (ht >> 1) & 1u;
    const uint b_h = ht & 1u;
    const uint gn_b = n0 + b_r;
    const uint nb = p.hidden >> 5;
    device const BlockQ8_0 *Wsrc = reinterpret_cast<device const BlockQ8_0 *>((tid < 64u) ? gate_w : up_w);
    threadgroup half *Bdst = ((tid < 64u) ? Bg_tile : Bu_tile) + b_r * 72u + b_k * 32u + b_h * 16u;

    for (uint k0 = k_beg; k0 < k_end; k0 += 64u) {
        if (a_r < p.M) {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) =
                half4(*reinterpret_cast<device const float4 *>(X + ulong(a_r) * p.hidden + k0 + a_c));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(0.0h);
        }
        if (gn_b < p.ffn_dim) {
            device const BlockQ8_0 &blk = Wsrc[ulong(gn_b) * nb + (k0 >> 5) + b_k];
            half d = blk.d;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                packed_char4 q = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_h * 16u + i * 4u);
                *reinterpret_cast<threadgroup half4 *>(Bdst + i * 4u) = half4(q) * d;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half *Bmine = is_up ? Bu_tile : Bg_tile;
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, b0;
            simdgroup_load(a0, A_tile + ks, 72u);
            simdgroup_load(b0, Bmine + sg_n * 72u + ks, 72u, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(acc, a0, b0, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *Cg = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *Cu = Cg + 128u;
    simdgroup_store(acc, (is_up ? Cu : Cg) + sg_n, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const uint c_r = tid >> 2;
        const uint c_c = (tid & 3u) * 4u;
        if (c_r < p.M && n0 + c_c + 4u <= p.ffn_dim) {
            const ulong plane = ulong(split_k) * p.M * p.ffn_dim;
            const ulong off = (ulong(sk) * p.M + c_r) * p.ffn_dim + n0 + c_c;
            *reinterpret_cast<device float4 *>(part + off)         = *reinterpret_cast<threadgroup const float4 *>(Cg + c_r * 16u + c_c);
            *reinterpret_cast<device float4 *>(part + plane + off) = *reinterpret_cast<threadgroup const float4 *>(Cu + c_r * 16u + c_c);
        }
    }
}

// Grid: (M, 1, 1) of 256 threads -> reduces split_k gate+up partials and applies SwiGLU
kernel void moe_shared_swiglu_reduce(
    device const float *part [[buffer(0)]],
    device float *sh_inter [[buffer(1)]],
    constant Q4MoeParams &p [[buffer(2)]],
    constant uint32_t &split_k [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (m >= p.M) return;
    const ulong stride = ulong(p.M) * p.ffn_dim;
    const ulong plane = ulong(split_k) * stride;
    for (uint col = tid; col < p.ffn_dim; col += 256u) {
        float g = 0.0f, u = 0.0f;
        for (uint sk = 0u; sk < split_k; ++sk) {
            ulong idx = ulong(sk) * stride + ulong(m) * p.ffn_dim + col;
            g += part[idx];
            u += part[plane + idx];
        }
        sh_inter[ulong(m) * p.ffn_dim + col] = q4_silu(g) * u;
    }
}

// Batched M=3..8 Shared Expert Down + Scaled Add MMA (BM=8, BN=32, BK=64, 5.7 KB SMEM)
// Grid: (2048/32, 1, 1) = 64 TGs of 128 threads -> fuses * shexp_gate[m] + branch[m, d]!
kernel void moe_shared_down_add_q8_0_mma_m8(
    device const uchar *down_w [[buffer(0)]],
    device const float *sh_inter [[buffer(1)]],
    device const float *shexp_gate [[buffer(2)]],
    device float *branch [[buffer(3)]],
    constant Q4MoeParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id * 32u;
    if (n0 >= p.hidden) return;

    threadgroup uint smem[1440];
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (8u * 72u);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_n = sg * 8u;
    const uint a_r = tid >> 4;
    const uint a_c = (tid & 15u) * 4u;
    const uint b_r = tid >> 2;
    const uint b_k = (tid >> 1) & 1u;
    const uint b_h = tid & 1u;
    const uint gn_b = n0 + b_r;
    const uint nb = p.ffn_dim >> 5;
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(down_w);

    for (uint k0 = 0u; k0 < p.ffn_dim; k0 += 64u) {
        if (a_r < p.M) {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) =
                half4(*reinterpret_cast<device const float4 *>(sh_inter + ulong(a_r) * p.ffn_dim + k0 + a_c));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 72u + b_k * 32u + b_h * 16u;
        if (gn_b < p.hidden) {
            device const BlockQ8_0 &blk = W_blk[ulong(gn_b) * nb + (k0 >> 5) + b_k];
            half d = blk.d;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                packed_char4 q = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_h * 16u + i * 4u);
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(q) * d;
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, b0;
            simdgroup_load(a0, A_tile + ks, 72u);
            simdgroup_load(b0, B_tile + sg_n * 72u + ks, 72u, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(acc, a0, b0, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    simdgroup_store(acc, C_tile + sg_n, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const uint c_r = tid >> 3;
        const uint c_c = (tid & 7u) * 4u;
        if (c_r < p.M && n0 + c_c + 4u <= p.hidden) {
            float g = shexp_gate[c_r];
            float4 v = *reinterpret_cast<threadgroup const float4 *>(C_tile + c_r * 32u + c_c);
            device float4 *dst = reinterpret_cast<device float4 *>(branch + ulong(c_r) * p.hidden + n0 + c_c);
            *dst = fma(v, g, *dst);
        }
    }
}

// Prefill helper: branch[row, d] += sh_down[row, d] * shexp_gate[row]

// Fused Shared Expert Gate+Up+SwiGLU for Prefill (Q8_0, BM=64, BN=32, 128 threads, FP32 acc):
// Reads X ONCE for both Gate & Up and fuses SwiGLU -> eliminates 2 kernel launches + intermediate buffers!
// Grid: (ceil(M / 64), 512 / 32) TGs of 128 threads
kernel void moe_shared_gate_up_q8_0_prefill(
    device const uchar *gate_w [[buffer(0)]],
    device const uchar *up_w [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *sh_inter [[buffer(3)]],
    constant Q4MoeParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.x * 64u, n0 = tg_id.y * 32u;
    if (m0 >= p.M || n0 >= p.ffn_dim) return;

    threadgroup uint smem[2304]; // 9216 B: A[64][36] + Bg[32][36] + Bu[32][36]
    threadgroup half *A  = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *Bg = A + 64u * 36u;
    threadgroup half *Bu = Bg + 32u * 36u;

    simdgroup_float8x8 ga[4][2], ua[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            ga[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ua[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 16u;
    const uint a_r = tid >> 1, a_c = (tid & 1u) * 16u;
    const bool is_up = (tid >= 64u);
    const uint bt = tid & 63u;
    const uint b_r = bt >> 1, b_c = (bt & 1u) * 16u;
    const uint gm = m0 + a_r, gn = n0 + b_r;
    const uint nb = p.hidden >> 5;
    device const BlockQ8_0 *Wb = reinterpret_cast<device const BlockQ8_0 *>(is_up ? up_w : gate_w);
    threadgroup half *bd = (is_up ? Bu : Bg) + b_r * 36u + b_c;

    for (uint k0 = 0u; k0 < p.hidden; k0 += 32u) {
        if (gm < p.M) {
            device const float *xp = X + ulong(gm) * p.hidden + k0 + a_c;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                *reinterpret_cast<threadgroup half4 *>(A + a_r * 36u + a_c + i * 4u) =
                    half4(*reinterpret_cast<device const float4 *>(xp + i * 4u));
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) *reinterpret_cast<threadgroup half4 *>(A + a_r * 36u + a_c + i * 4u) = half4(0.0h);
        }
        if (gn < p.ffn_dim) {
            device const BlockQ8_0 &blk = Wb[ulong(gn) * nb + (k0 >> 5)];
            half d = blk.d;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                packed_char4 q = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_c + i * 4u);
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(q) * d;
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3;
            simdgroup_load(a0, A + (sg_m +  0u) * 36u + ks, 36u);
            simdgroup_load(a1, A + (sg_m +  8u) * 36u + ks, 36u);
            simdgroup_load(a2, A + (sg_m + 16u) * 36u + ks, 36u);
            simdgroup_load(a3, A + (sg_m + 24u) * 36u + ks, 36u);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_half8x8 bg, bu;
                simdgroup_load(bg, Bg + (sg_n + j * 8u) * 36u + ks, 36u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(ga[0][j], a0, bg, ga[0][j]);
                simdgroup_multiply_accumulate(ga[1][j], a1, bg, ga[1][j]);
                simdgroup_multiply_accumulate(ga[2][j], a2, bg, ga[2][j]);
                simdgroup_multiply_accumulate(ga[3][j], a3, bg, ga[3][j]);
                simdgroup_load(bu, Bu + (sg_n + j * 8u) * 36u + ks, 36u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(ua[0][j], a0, bu, ua[0][j]);
                simdgroup_multiply_accumulate(ua[1][j], a1, bu, ua[1][j]);
                simdgroup_multiply_accumulate(ua[2][j], a2, bu, ua[2][j]);
                simdgroup_multiply_accumulate(ua[3][j], a3, bu, ua[3][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *Cg = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *Cu = Cg + 32u * 32u;
    const uint cr = tid >> 2, cc = (tid & 3u) * 8u;
    #pragma unroll
    for (uint hm = 0u; hm < 2u; ++hm) {
        if ((sg >> 1) == hm) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_store(ga[i][j], Cg + (i * 8u) * 32u + (sg_n + j * 8u), 32u);
                    simdgroup_store(ua[i][j], Cu + (i * 8u) * 32u + (sg_n + j * 8u), 32u);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gm_c = m0 + hm * 32u + cr;
        if (gm_c < p.M) {
            ulong db = ulong(gm_c) * p.ffn_dim + n0 + cc;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                float4 gv = *reinterpret_cast<threadgroup const float4 *>(Cg + cr * 32u + cc + i * 4u);
                float4 uv = *reinterpret_cast<threadgroup const float4 *>(Cu + cr * 32u + cc + i * 4u);
                *reinterpret_cast<device float4 *>(sh_inter + db + i * 4u) =
                    float4(q4_silu(gv.x) * uv.x, q4_silu(gv.y) * uv.y, q4_silu(gv.z) * uv.z, q4_silu(gv.w) * uv.w);
            }
        }
        if (hm == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused Shared Expert Down + Scale + Add to branch for Prefill (Q8_0, BM=64, BN=64, 128 threads, FP32 acc):
// Eliminates moe_shared_scale_add + buf_moe_route_out round-trip!
// Grid: (ceil(M / 64), 2048 / 64) TGs of 128 threads
kernel void moe_shared_down_add_q8_0_prefill(
    device const uchar *down_w [[buffer(0)]],
    device const float *sh_inter [[buffer(1)]],
    device const float *shexp_gate [[buffer(2)]],
    device float *branch [[buffer(3)]],
    constant Q4MoeParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.x * 64u, n0 = tg_id.y * 64u;
    if (m0 >= p.M || n0 >= p.hidden) return;

    threadgroup uint smem[2304]; // 9216 B: A[64][36] + B[64][36]
    threadgroup half *A = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B = A + 64u * 36u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
    const uint r = tid >> 1, c = (tid & 1u) * 16u;
    const uint gm = m0 + r, gn = n0 + r;
    const uint nb = p.ffn_dim >> 5;
    device const BlockQ8_0 *Wb = reinterpret_cast<device const BlockQ8_0 *>(down_w);

    for (uint k0 = 0u; k0 < p.ffn_dim; k0 += 32u) {
        if (gm < p.M) {
            device const float *xp = sh_inter + ulong(gm) * p.ffn_dim + k0 + c;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                *reinterpret_cast<threadgroup half4 *>(A + r * 36u + c + i * 4u) =
                    half4(*reinterpret_cast<device const float4 *>(xp + i * 4u));
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) *reinterpret_cast<threadgroup half4 *>(A + r * 36u + c + i * 4u) = half4(0.0h);
        }
        threadgroup half *bd = B + r * 36u + c;
        if (gn < p.hidden) {
            device const BlockQ8_0 &blk = Wb[ulong(gn) * nb + (k0 >> 5)];
            half d = blk.d;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                packed_char4 q = *reinterpret_cast<device const packed_char4 *>(blk.qs + c + i * 4u);
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(q) * d;
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3;
            simdgroup_load(a0, A + (sg_m +  0u) * 36u + ks, 36u);
            simdgroup_load(a1, A + (sg_m +  8u) * 36u + ks, 36u);
            simdgroup_load(a2, A + (sg_m + 16u) * 36u + ks, 36u);
            simdgroup_load(a3, A + (sg_m + 24u) * 36u + ks, 36u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, B + (sg_n + j * 8u) * 36u + ks, 36u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc[0][j], a0, bj, acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], a1, bj, acc[1][j]);
                simdgroup_multiply_accumulate(acc[2][j], a2, bj, acc[2][j]);
                simdgroup_multiply_accumulate(acc[3][j], a3, bj, acc[3][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C = reinterpret_cast<threadgroup float *>(smem);
    const uint c_r = tid >> 2, c_col0 = (tid & 3u) * 16u;
    #pragma unroll
    for (uint hm = 0u; hm < 2u; ++hm) {
        if ((sg >> 1) == hm) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], C + (i * 8u) * 64u + (sg_n + j * 8u), 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gm_c = m0 + hm * 32u + c_r;
        if (gm_c < p.M) {
            float g = shexp_gate[gm_c];
            ulong rb = ulong(gm_c) * p.hidden + n0 + c_col0;
            threadgroup const float4 *src = reinterpret_cast<threadgroup const float4 *>(C + c_r * 64u + c_col0);
            device float4 *dst = reinterpret_cast<device float4 *>(branch + rb);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                dst[i] = fma(src[i], g, dst[i]);
            }
        }
        if (hm == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_shared_scale_add(
    device const float *sh_down [[buffer(0)]],
    device const float *shexp_gate [[buffer(1)]],
    device float *branch [[buffer(2)]],
    constant Q4MoeParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tg_id.x;
    uint d4 = tg_id.y * 256u + tid;
    uint stride4 = p.hidden >> 2;
    if (row >= p.M || d4 >= stride4) return;
    float g = shexp_gate[row];
    ulong idx = ulong(row) * stride4 + d4;
    reinterpret_cast<device float4 *>(branch)[idx] =
        fma(reinterpret_cast<device const float4 *>(sh_down)[idx], g,
            reinterpret_cast<device float4 *>(branch)[idx]);
}

// ============================================================================
// DFlash2 5-Layer Sliding-Window GQA Draft Model Kernels
// ============================================================================

inline float read_dflash_scalar(device const uchar *buf, uint idx, uint is_f32) {
    if (is_f32) return reinterpret_cast<device const float *>(buf)[idx];
    return q4_bf16_to_f32(reinterpret_cast<device const ushort *>(buf)[idx]);
}

kernel void dflash_rmsnorm(
    device const float *src [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant Q4DFlashParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.n_rows) return;
    device const float *sr = src + ulong(row) * p.hidden;
    device float *dr = dst + ulong(row) * p.hidden;

    float sq = 0.0f;
    for (uint d = tid; d < p.hidden; d += 256u) {
        float v = sr[d];
        sq = fma(v, v, sq);
    }
    threadgroup float red[8];
    float s = simd_sum(sq);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (red[0] + red[1] + red[2] + red[3]) + (red[4] + red[5] + red[6] + red[7]);
    float inv = rsqrt(total / float(p.hidden) + p.rms_eps);

    for (uint d = tid; d < p.hidden; d += 256u) {
        dr[d] = sr[d] * inv * read_dflash_scalar(weight, d, p.weight_is_f32);
    }
}

kernel void dflash_conv_stage(
    device const float *input [[buffer(0)]],
    device const float *dynamic [[buffer(1)]],
    device const uchar *base_kernel [[buffer(2)]],
    device const float *residual [[buffer(3)]],
    device float *output [[buffer(4)]],
    constant Q4DFlashParams &p [[buffer(5)]],
    uint elem [[thread_position_in_grid]]
) {
    if (elem >= p.n_rows * p.hidden) return;
    const uint row = elem / p.hidden;
    const uint ch = elem % p.hidden;
    const uint conv_groups = p.hidden / 16u;
    const uint dyn_width = 4u * conv_groups;
    const uint cg = ch / 16u;
    const uint kind = p.stage ? 1u : 0u;

    float w0 = read_dflash_scalar(base_kernel, (kind * 2u + 0u) * p.hidden + ch, p.weight_is_f32)
             + dynamic[ulong(row) * dyn_width + (kind * 2u + 0u) * conv_groups + cg];
    float val = input[elem] * w0;

    if (row > 0u) {
        float w1 = read_dflash_scalar(base_kernel, (kind * 2u + 1u) * p.hidden + ch, p.weight_is_f32)
                 + dynamic[ulong(row) * dyn_width + (kind * 2u + 1u) * conv_groups + cg];
        val = fma(input[(row - 1u) * p.hidden + ch], w1, val);
    }
    if (p.stage) {
        val += residual[elem];
    }
    output[elem] = val;
}

kernel void dflash_context_kv_store(
    device const float *k_raw [[buffer(0)]],
    device const float *v_raw [[buffer(1)]],
    device const uchar *k_norm [[buffer(2)]],
    device ushort *ring_k [[buffer(3)]],
    device ushort *ring_v [[buffer(4)]],
    constant Q4DFlashParams &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint kvh = tg_id.x;
    const uint r = tg_id.y;
    if (kvh >= Q4_DFLASH_KV_HEADS || r >= p.n_rows) return;

    const uint pos = p.start_pos + r;
    const uint ring_pos = pos % Q4_DFLASH_WINDOW;
    float x = k_raw[ulong(r) * 256u + kvh * 128u + tid];
    float vv = v_raw[ulong(r) * 256u + kvh * 128u + tid];

    threadgroup float red[4];
    float s = simd_sum(x * x);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / 128.0f) + p.rms_eps);

    threadgroup float buf[128];
    buf[tid] = x * inv * read_dflash_scalar(k_norm, tid, p.weight_is_f32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pair = tid & 63u;
    float freq = fast::powr(p.rope_theta, -float(2u * pair) * (1.0f / 128.0f));
    float angle = float(pos) * freq;
    float cs = fast::cos(angle);
    float sn = fast::sin(angle);
    float f0 = buf[pair];
    float f1 = buf[pair + 64u];
    float rot = (tid < 64u) ? (f0 * cs - f1 * sn) : (f1 * cs + f0 * sn);

    ulong dst_off = (((ulong(p.slot_id) * Q4_DFLASH_LAYERS + p.layer_idx) * Q4_DFLASH_WINDOW + ring_pos)
                     * Q4_DFLASH_KV_HEADS + kvh) * Q4_DFLASH_HEAD_DIM + tid;
    ring_k[dst_off] = q4_f32_to_bf16(rot);
    ring_v[dst_off] = q4_f32_to_bf16(vv);
}

kernel void dflash_context_kv_store_lanes(
    device const float *k_raw [[buffer(0)]],
    device const float *v_raw [[buffer(1)]],
    device const uchar *k_norm [[buffer(2)]],
    device ushort *ring_k [[buffer(3)]],
    device ushort *ring_v [[buffer(4)]],
    device const Q4LaneDesc *lanes [[buffer(5)]],
    constant Q4DFlashParams &p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint kvh = tg_id.x;
    const uint r = tg_id.y;
    if (kvh >= Q4_DFLASH_KV_HEADS || r >= p.n_rows) return;

    const Q4LaneDesc ld = lanes[r];
    const uint pos = ld.start_pos;
    const uint ring_pos = pos % Q4_DFLASH_WINDOW;
    float x = k_raw[ulong(r) * 256u + kvh * 128u + tid];
    float vv = v_raw[ulong(r) * 256u + kvh * 128u + tid];

    threadgroup float red[4];
    float s = simd_sum(x * x);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / 128.0f) + p.rms_eps);

    threadgroup float buf[128];
    buf[tid] = x * inv * read_dflash_scalar(k_norm, tid, p.weight_is_f32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pair = tid & 63u;
    float freq = fast::powr(p.rope_theta, -float(2u * pair) * (1.0f / 128.0f));
    float angle = float(pos) * freq;
    float cs = fast::cos(angle);
    float sn = fast::sin(angle);
    float f0 = buf[pair];
    float f1 = buf[pair + 64u];
    float rot = (tid < 64u) ? (f0 * cs - f1 * sn) : (f1 * cs + f0 * sn);

    ulong dst_off = (((ulong(ld.slot_id) * Q4_DFLASH_LAYERS + p.layer_idx) * Q4_DFLASH_WINDOW + ring_pos)
                     * Q4_DFLASH_KV_HEADS + kvh) * Q4_DFLASH_HEAD_DIM + tid;
    ring_k[dst_off] = q4_f32_to_bf16(rot);
    ring_v[dst_off] = q4_f32_to_bf16(vv);
}

kernel void dflash_qkv_prepare(
    device float *q_buf [[buffer(0)]],
    device float *k_buf [[buffer(1)]],
    device const uchar *q_norm [[buffer(2)]],
    device const uchar *k_norm [[buffer(3)]],
    constant Q4DFlashParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tg_id.x;
    const uint r = tg_id.y;
    if (h >= 18u || r >= p.n_rows) return;

    const bool is_q = (h < Q4_DFLASH_Q_HEADS);
    const uint head = is_q ? h : (h - Q4_DFLASH_Q_HEADS);
    const uint pos = p.start_pos + r;

    device float *vec = is_q
        ? (q_buf + ulong(r) * 2048u + head * 128u)
        : (k_buf + ulong(r) * 256u + head * 128u);
    device const uchar *nw = is_q ? q_norm : k_norm;

    float x = vec[tid];
    threadgroup float red[4];
    float s = simd_sum(x * x);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / 128.0f) + p.rms_eps);

    threadgroup float buf[128];
    buf[tid] = x * inv * read_dflash_scalar(nw, tid, p.weight_is_f32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pair = tid & 63u;
    float freq = fast::powr(p.rope_theta, -float(2u * pair) * (1.0f / 128.0f));
    float angle = float(pos) * freq;
    float cs = fast::cos(angle);
    float sn = fast::sin(angle);
    float f0 = buf[pair];
    float f1 = buf[pair + 64u];
    vec[tid] = (tid < 64u) ? (f0 * cs - f1 * sn) : (f1 * cs + f0 * sn);
}

// 4-token-per-barrier causal sliding-window FlashAttention for DFlash2!
kernel void dflash_sliding_gqa(
    device const float *q_buf [[buffer(0)]],
    device const float *k_buf [[buffer(1)]],
    device const float *v_buf [[buffer(2)]],
    device const ushort *ring_k [[buffer(3)]],
    device const ushort *ring_v [[buffer(4)]],
    device float *attn_out [[buffer(5)]],
    constant Q4DFlashParams &p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint qh = tg_id.x;
    const uint r = tg_id.y;
    if (qh >= Q4_DFLASH_Q_HEADS || r >= p.n_rows) return;

    const uint kvh = qh >> 3;
    const float qv = q_buf[ulong(r) * 2048u + qh * 128u + tid];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_i = 0.0f;
    threadgroup float red[4 * 4]; // 4 sgs x 4 tokens

    const ulong ring_layer_base = (ulong(p.slot_id) * Q4_DFLASH_LAYERS + p.layer_idx)
                                  * Q4_DFLASH_WINDOW * Q4_DFLASH_KV_HEADS * Q4_DFLASH_HEAD_DIM;

    const uint win_start = (p.context_len >= Q4_DFLASH_WINDOW - 1u)
                           ? (p.context_len - (Q4_DFLASH_WINDOW - 1u)) : 0u;
    for (uint t0 = win_start; t0 < p.context_len; t0 += 4u) {
        uint rem = min(4u, p.context_len - t0);
        float vs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            float dp = 0.0f;
            if (j < rem) {
                uint rp = (t0 + j) % Q4_DFLASH_WINDOW;
                ulong off = ring_layer_base + (ulong(rp) * Q4_DFLASH_KV_HEADS + kvh) * Q4_DFLASH_HEAD_DIM + tid;
                dp = qv * q4_bf16_to_f32(ring_k[off]);
                vs[j] = q4_bf16_to_f32(ring_v[off]);
            }
            float sp = simd_sum(dp);
            if (lane == 0u) red[j * 4u + sg] = sp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (j < rem) {
                uint b = j * 4u;
                float score = (red[b] + red[b+1] + red[b+2] + red[b+3]) * p.attn_scale;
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

    for (uint j = 0u; j <= r; ++j) {
        ulong off = ulong(j) * 256u + kvh * 128u + tid;
        float sp = simd_sum(qv * k_buf[off]);
        float vv = v_buf[off];
        if (lane == 0u) red[sg] = sp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (red[0] + red[1] + red[2] + red[3]) * p.attn_scale;
        float m_new = max(m_i, score);
        float alpha = fast::exp(m_i - m_new);
        float prob = fast::exp(score - m_new);
        l_i = fma(l_i, alpha, prob);
        o_i = fma(o_i, alpha, prob * vv);
        m_i = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    attn_out[ulong(r) * 2048u + qh * 128u + tid] = (l_i > 0.0f) ? (o_i / l_i) : 0.0f;
}

// Fused DFlash2 Q8_0 Gate + Up + SwiGLU for block_size <= 8 (reads buf_df_conv ONCE!)
// Grid: (6144 / 4) TGs of 64 threads (2 sgs/TG, 2 rows/sg = 4 rows/TG)
kernel void dflash_gate_up_swiglu_q8_0_m8(
    device const uchar *gate_w [[buffer(0)]],
    device const uchar *up_w [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Q4MoeParams &p [[buffer(4)]], // M=block_size, hidden=2048, ffn_dim=6144
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    moe_shared_gate_up_impl<8u>(gate_w, up_w, X, out, p, tg_id, lane, sg);
}

kernel void dflash_swiglu(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint32_t &count [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < count) out[idx] = q4_silu(gate[idx]) * up[idx];
}
