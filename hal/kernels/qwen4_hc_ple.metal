#include "qwen4_common.h"

// ============================================================================
// Qwen4 4-Stream HyperConnections, 3-gram PLE (Layer 1), and ANE IOSurface
// Zero-Copy FP16 Channel-First Transpose Helpers
// ============================================================================

// Helper: reduce 4 stream floats across 256 threads (8 simdgroups)
inline void reduce_4_streams(thread float (&vals)[4], threadgroup float *scratch,
                             uint lane, uint sg) {
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        float v = simd_sum(vals[s]);
        if (lane == 0u) scratch[sg * 4u + s] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        float sum = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) sum += scratch[g * 4u + s];
        vals[s] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ----------------------------------------------------------------------------
// 1. hc_init: broadcast [M, 2048] embedding into 4 FP32 streams [M, 4, 2048]
//    Grid: (M, 8) TGs of 256 threads
// ----------------------------------------------------------------------------
kernel void hc_init(
    device const float *emb [[buffer(0)]],
    device float *streams [[buffer(1)]],
    constant Q4HcParams &p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tg_id.x;
    uint d = tg_id.y * 256u + tid;
    if (row >= p.M || d >= p.hidden) return;
    float e = emb[ulong(row) * p.hidden + d];
    ulong base = ulong(row) * (p.streams * p.hidden) + d;
    for (uint s = 0u; s < p.streams; ++s) {
        streams[base + s * p.hidden] = e;
    }
}

// ----------------------------------------------------------------------------
// 2. hc_combine_norm_inject:
//    Fuses optional previous branch combine (streams[s] += branch * prev_w[s]),
//    per-stream RMSNorm (eps = 1e-6, norm weights already hold 1+w),
//    and Q8_0 inject dot product (rows [rank .. rank+3] of down_inject) ->
//    weights[row, j] = 2 * sigmoid(dot[j] / 4).
//    Grid: M threadgroups of 256 threads (8 simdgroups)
// ----------------------------------------------------------------------------
kernel void hc_combine_norm_inject(
    device float *streams [[buffer(0)]],
    device const float *norm_w [[buffer(1)]],
    device const uchar *down_inject_q8 [[buffer(2)]], // Q8_0 [260, 8192], rows 256..259 are inject
    device float *normalized [[buffer(3)]],           // [M, 8192] FP32
    device float *weights [[buffer(4)]],              // [M, 4] FP32 (in/out)
    device const float *branch [[buffer(5)]],         // [M, 2048] FP32 (if combines != 0)
    constant Q4HcParams &p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.M) return;

    // 256 threads = 8 simdgroups, each simdgroup processes 8 contiguous 32-elem Q8_0 blocks per stream!
    // d = sg * 256 + i * 32 + lane (i = 0..7) -> 100% coalesced Q8_0 block reads!
    constexpr uint K_PER_THREAD = 8u;
    const uint width = p.streams * p.hidden; // 8192
    const uint nb_per_row = width / 32u;     // 256 Q8_0 blocks per row
    device float *x = streams + ulong(row) * width;
    device float *out = normalized + ulong(row) * width;

    float xs[4][K_PER_THREAD];
    float prev_w[4];
    float br[K_PER_THREAD];

    if (p.combines) {
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) prev_w[s] = weights[ulong(row) * 4u + s];
        device const float *bptr = branch + ulong(row) * p.hidden;
        #pragma unroll
        for (uint i = 0u; i < K_PER_THREAD; ++i) {
            uint d = sg * 256u + i * 32u + lane;
            br[i] = bptr[d];
        }
    }

    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        uint s_off = s * p.hidden;
        #pragma unroll
        for (uint i = 0u; i < K_PER_THREAD; ++i) {
            uint d = sg * 256u + i * 32u + lane;
            float v = x[s_off + d];
            if (p.combines) {
                v = fma(br[i], prev_w[s], v);
                x[s_off + d] = v;
            }
            xs[s][i] = v;
            sums[s] = fma(v, v, sums[s]);
        }
    }

    threadgroup float scratch[32];
    reduce_4_streams(sums, scratch, lane, sg);

    float scales[4];
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        scales[s] = rsqrt(sums[s] / float(p.hidden) + p.rms_eps);
    }

    float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const BlockQ8_0 *inj_base = p.inject
        ? (reinterpret_cast<device const BlockQ8_0 *>(down_inject_q8) + ulong(p.rank) * nb_per_row)
        : nullptr;

    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        uint s_off = s * p.hidden;
        #pragma unroll
        for (uint i = 0u; i < K_PER_THREAD; ++i) {
            uint d = sg * 256u + i * 32u + lane;
            uint c = s_off + d;
            float nv = xs[s][i] * scales[s] * norm_w[c];
            out[c] = nv;
            if (p.inject) {
                uint blk_idx = c >> 5;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    device const BlockQ8_0 &blk = inj_base[ulong(j) * nb_per_row + blk_idx];
                    float iw = float(blk.d) * float(blk.qs[lane]);
                    dots[j] = fma(iw, nv, dots[j]);
                }
            }
        }
    }

    if (p.inject) {
        reduce_4_streams(dots, scratch, lane, sg);
        if (tid < 4u) {
            weights[ulong(row) * 4u + tid] = 2.0f * q4_sigmoid(dots[tid] / 4.0f);
        }
    }
}


// ----------------------------------------------------------------------------
// 2b. hc_combine_norm_streams:
//     4 TGs per row (1 TG per stream of 2048 floats, 256 threads = 8 floats/thr)
//     Fuses optional branch combine + per-stream RMSNorm with zero inject bottleneck!
//     Grid: (4, M) TGs of 256 threads
// ----------------------------------------------------------------------------
kernel void hc_combine_norm_streams(
    device float *streams [[buffer(0)]],
    device const float *norm_w [[buffer(1)]],
    device float *normalized [[buffer(2)]],
    device const float *weights [[buffer(3)]],
    device const float *branch [[buffer(4)]],
    constant Q4HcParams &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint s = tg_id.x;
    const uint row = tg_id.y;
    if (s >= p.streams || row >= p.M) return;

    const uint width = p.streams * p.hidden;
    const uint s_off = s * p.hidden;
    device float *x = streams + ulong(row) * width + s_off;
    device float *out = normalized + ulong(row) * width + s_off;
    device const float *nw = norm_w + s_off;

    const uint d0 = tid * 4u;
    const uint d1 = d0 + 1024u;

    float4 v0 = *reinterpret_cast<device const float4 *>(x + d0);
    float4 v1 = *reinterpret_cast<device const float4 *>(x + d1);

    if (p.combines) {
        float w = weights[ulong(row) * p.streams + s];
        device const float *bptr = branch + ulong(row) * p.hidden;
        float4 b0 = *reinterpret_cast<device const float4 *>(bptr + d0);
        float4 b1 = *reinterpret_cast<device const float4 *>(bptr + d1);
        v0 = fma(b0, w, v0);
        v1 = fma(b1, w, v1);
        *reinterpret_cast<device float4 *>(x + d0) = v0;
        *reinterpret_cast<device float4 *>(x + d1) = v1;
    }

    float ssq = dot(v0, v0) + dot(v1, v1);
    float sg_sum = simd_sum(ssq);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float scale = rsqrt(tot / float(p.hidden) + p.rms_eps);

    float4 nw0 = *reinterpret_cast<device const float4 *>(nw + d0);
    float4 nw1 = *reinterpret_cast<device const float4 *>(nw + d1);
    *reinterpret_cast<device float4 *>(out + d0) = (v0 * scale) * nw0;
    *reinterpret_cast<device float4 *>(out + d1) = (v1 * scale) * nw1;
}

// ----------------------------------------------------------------------------
// 3b. hc_low_silu_inject:
//     Operates on [M, stride] where stride = inject ? 260 : 256.
//     Applies in-place silu(low[0..255] / 4) and writes weights[m, 0..3] = 2*sigmoid(low[256..259] / 4).
//     Grid: M TGs of 260? -> use 288 threads (9 sgs) or 256 threads + 4 tail!
// ----------------------------------------------------------------------------
kernel void hc_low_silu_inject(
    device float *low [[buffer(0)]],
    device float *weights [[buffer(1)]],
    constant Q4HcParams &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.M) return;
    const uint stride = p.inject ? (p.rank + p.streams) : p.rank;
    device float *lr = low + ulong(row) * stride;
    if (tid < p.rank) {
        lr[tid] = q4_silu(lr[tid] * 0.25f);
    }
    if (p.inject && tid < p.streams) {
        weights[ulong(row) * p.streams + tid] = 2.0f * q4_sigmoid(lr[p.rank + tid] * 0.25f);
    }
}

// ----------------------------------------------------------------------------
// 4b. hc_up_mix_q6_k_m<M_T>:
//     Fuses Q6_K up projection (256 -> 8192 = 4 streams x 2048) AND hc_mix!
//     Stages low[0..M_T-1][256] in threadgroup SRAM (only 1 KB * M_T <= 8 KB!).
//     Each simdgroup computes 1 output channel d across ALL 4 streams s=0..3
//     (4 BlockQ6_K loads = 840 B), multiplies by normalized[m, s*2048 + d],
//     averages by 0.25, and writes mixed[m, d] directly -> ZERO gate DRAM traffic!
//     Grid: (2048 / 4) = 512 TGs of 128 threads (4 simdgroups = 4 channels d/TG)
// ----------------------------------------------------------------------------
template <uint M_T>
inline void hc_up_mix_q6_k_impl(
    device const uchar *W,
    device const float *low,
    device const float *normalized,
    device float *mixed,
    constant Q4HcParams &p,
    threadgroup float *low_sh,
    uint tg_id,
    uint tid,
    uint lane,
    uint sg
) {
    const uint d = tg_id * 4u + sg;
    if (d >= p.hidden) return;

    const uint low_stride = p.inject ? (p.rank + p.streams) : p.rank;
    // Cooperatively load low[0..M_T-1][256] into threadgroup memory (128 threads)
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) {
        uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
        device const float *src = low + ulong(rm) * low_stride;
        low_sh[m * 256u + tid]        = src[tid];
        low_sh[m * 256u + tid + 128u] = src[tid + 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = lane >> 4;
    const uint ip = (lane >> 3) & 1u;
    const uint l = (lane & 7u) * 4u;
    const uint is = (lane & 7u) >> 2;
    const uint sh_a = ip * 2u;
    const uint sh_b = sh_a + 4u;
    const uint ql_off = n * 64u + ip * 32u + l;
    const uint qh_off = n * 32u + l;
    const uint sc_a_idx = n * 8u + is + ip * 2u;
    const uint sc_b_idx = sc_a_idx + 4u;
    const uint c_a = n * 128u + ip * 32u + l;

    float out_sum[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) out_sum[m] = 0.0f;

    device const BlockQ6_K *W_blocks = reinterpret_cast<device const BlockQ6_K *>(W);
    const uint width = p.streams * p.hidden;

    // 4 streams s=0..3 for channel d (each row has K=256 -> literally 1 BlockQ6_K!)
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        device const BlockQ6_K &blk = W_blocks[ulong(s * p.hidden + d)];
        float dd = float(blk.d);
        uchar4 ql = uchar4(*reinterpret_cast<device const packed_uchar4 *>(blk.ql + ql_off));
        uchar4 qh = uchar4(*reinterpret_cast<device const packed_uchar4 *>(blk.qh + qh_off));
        float4 wa = float4(int4((ql & 0x0Fu) | (((qh >> sh_a) & 3u) << 4)) - 32) * (dd * float(blk.scales[sc_a_idx]));
        float4 wb = float4(int4((ql >> 4)    | (((qh >> sh_b) & 3u) << 4)) - 32) * (dd * float(blk.scales[sc_b_idx]));

        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            threadgroup const float *lm = low_sh + m * 256u + c_a;
            float4 xa = *reinterpret_cast<threadgroup const float4 *>(lm);
            float4 xb = *reinterpret_cast<threadgroup const float4 *>(lm + 64u);
            float dot_val = fma(wa.x, xa.x, fma(wa.y, xa.y, fma(wa.z, xa.z, wa.w * xa.w)))
                          + fma(wb.x, xb.x, fma(wb.y, xb.y, fma(wb.z, xb.z, wb.w * xb.w)));
            float g = simd_sum(dot_val);
            if (lane == 0u && m < p.M) {
                float nv = normalized[ulong(m) * width + s * p.hidden + d];
                out_sum[m] = fma(nv, q4_sigmoid(g), out_sum[m]);
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            if (m < p.M) {
                mixed[ulong(m) * p.hidden + d] = out_sum[m] * 0.25f;
            }
        }
    }
}

kernel void hc_up_mix_q6_k_m1(
    device const uchar *W [[buffer(0)]], device const float *low [[buffer(1)]],
    device const float *normalized [[buffer(2)]], device float *mixed [[buffer(3)]],
    constant Q4HcParams &p [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) { threadgroup float sh[1u * 256u]; hc_up_mix_q6_k_impl<1u>(W, low, normalized, mixed, p, sh, tg_id, tid, lane, sg); }

kernel void hc_up_mix_q6_k_m2(
    device const uchar *W [[buffer(0)]], device const float *low [[buffer(1)]],
    device const float *normalized [[buffer(2)]], device float *mixed [[buffer(3)]],
    constant Q4HcParams &p [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) { threadgroup float sh[2u * 256u]; hc_up_mix_q6_k_impl<2u>(W, low, normalized, mixed, p, sh, tg_id, tid, lane, sg); }

kernel void hc_up_mix_q6_k_m4(
    device const uchar *W [[buffer(0)]], device const float *low [[buffer(1)]],
    device const float *normalized [[buffer(2)]], device float *mixed [[buffer(3)]],
    constant Q4HcParams &p [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) { threadgroup float sh[4u * 256u]; hc_up_mix_q6_k_impl<4u>(W, low, normalized, mixed, p, sh, tg_id, tid, lane, sg); }

kernel void hc_up_mix_q6_k_m8(
    device const uchar *W [[buffer(0)]], device const float *low [[buffer(1)]],
    device const float *normalized [[buffer(2)]], device float *mixed [[buffer(3)]],
    constant Q4HcParams &p [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) { threadgroup float sh[8u * 256u]; hc_up_mix_q6_k_impl<8u>(W, low, normalized, mixed, p, sh, tg_id, tid, lane, sg); }

// ----------------------------------------------------------------------------
// 4c. hc_up_mix_q8_0_m<M_T>:
//     Fuses Q8_0 up projection (256 -> 8192 = 4 streams x 2048) AND hc_mix!
//     K=256 is EXACTLY 8 BlockQ8_0 blocks -> 32 lanes cover ALL 8 blocks in ONE shot
//     (4 lanes/block = 8 elems/lane via 2x packed_char4, ZERO K-loop!).
//     Grid: (2048 / 4) = 512 TGs of 128 threads (4 simdgroups = 4 channels d/TG)
// ----------------------------------------------------------------------------
template <uint M_T>
inline void hc_up_mix_q8_0_impl(
    device const uchar *W,
    device const float *low,
    device const float *normalized,
    device float *mixed,
    constant Q4HcParams &p,
    threadgroup float *low_sh,
    threadgroup float *out_sh,
    uint tg_id,
    uint tid,
    uint lane,
    uint sg
) {
    const uint d = tg_id * 4u + sg;
    if (d >= p.hidden) return;

    const uint low_stride = p.inject ? (p.rank + p.streams) : p.rank;
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) {
        uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
        device const float *src = low + ulong(rm) * low_stride;
        low_sh[m * 256u + tid]        = src[tid];
        low_sh[m * 256u + tid + 128u] = src[tid + 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = lane >> 2;         // 0..7 (all 8 Q8_0 blocks simultaneously!)
    const uint l = (lane & 3u) * 8u;  // 0, 8, 16, 24
    const uint col = b * 32u + l;
    device const BlockQ8_0 *W_blocks = reinterpret_cast<device const BlockQ8_0 *>(W);
    const uint width = p.streams * p.hidden;

    if (M_T <= 2u) {
        float out_sum[M_T];
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) out_sum[m] = 0.0f;

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            device const BlockQ8_0 &blk = W_blocks[ulong(s * p.hidden + d) * 8u + b];
            float dd = float(blk.d);
            float4 qa = float4(*reinterpret_cast<device const packed_char4 *>(blk.qs + l));
            float4 qb = float4(*reinterpret_cast<device const packed_char4 *>(blk.qs + l + 4u));
            #pragma unroll
            for (uint m = 0u; m < M_T; ++m) {
                threadgroup const float *lm = low_sh + m * 256u + col;
                float4 xa = *reinterpret_cast<threadgroup const float4 *>(lm);
                float4 xb = *reinterpret_cast<threadgroup const float4 *>(lm + 4u);
                float dot_val = dd * (fma(qa.x, xa.x, fma(qa.y, xa.y, fma(qa.z, xa.z, qa.w * xa.w)))
                                    + fma(qb.x, xb.x, fma(qb.y, xb.y, fma(qb.z, xb.z, qb.w * xb.w))));
                float g = simd_sum(dot_val);
                if (lane == 0u && m < p.M) {
                    float nv = normalized[ulong(m) * width + s * p.hidden + d];
                    out_sum[m] = fma(nv, q4_sigmoid(g), out_sum[m]);
                }
            }
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint m = 0u; m < M_T; ++m) {
                if (m < p.M) mixed[ulong(m) * p.hidden + d] = out_sum[m] * 0.25f;
            }
        }
        return;
    }

    if (lane == 0u) {
        for (uint m = 0u; m < M_T; ++m) out_sh[sg * 8u + m] = 0.0f;
    }

    for (uint s = 0u; s < 4u; ++s) {
        device const BlockQ8_0 &blk = W_blocks[ulong(s * p.hidden + d) * 8u + b];
        float dd = float(blk.d);
        float4 qa = float4(*reinterpret_cast<device const packed_char4 *>(blk.qs + l)) * dd;
        float4 qb = float4(*reinterpret_cast<device const packed_char4 *>(blk.qs + l + 4u)) * dd;

        for (uint m = 0u; m < M_T; ++m) {
            if (m >= p.M) break;
            threadgroup const float *lm = low_sh + m * 256u + col;
            float4 xa = *reinterpret_cast<threadgroup const float4 *>(lm);
            float4 xb = *reinterpret_cast<threadgroup const float4 *>(lm + 4u);
            float dot_val = fma(qa.x, xa.x, fma(qa.y, xa.y, fma(qa.z, xa.z, qa.w * xa.w)))
                          + fma(qb.x, xb.x, fma(qb.y, xb.y, fma(qb.z, xb.z, qb.w * xb.w)));
            float g = simd_sum(dot_val);
            if (lane == 0u) {
                float nv = normalized[ulong(m) * width + s * p.hidden + d];
                out_sh[sg * 8u + m] = fma(nv, q4_sigmoid(g), out_sh[sg * 8u + m]);
            }
        }
    }

    if (lane == 0u) {
        for (uint m = 0u; m < M_T; ++m) {
            if (m < p.M) {
                mixed[ulong(m) * p.hidden + d] = out_sh[sg * 8u + m] * 0.25f;
            }
        }
    }
}

kernel void hc_up_mix_q8_0_m1(
    device const uchar *W [[buffer(0)]], device const float *low [[buffer(1)]],
    device const float *normalized [[buffer(2)]], device float *mixed [[buffer(3)]],
    constant Q4HcParams &p [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) { threadgroup float sh[1u * 256u]; threadgroup float osh[32]; hc_up_mix_q8_0_impl<1u>(W, low, normalized, mixed, p, sh, osh, tg_id, tid, lane, sg); }

kernel void hc_up_mix_q8_0_m2(
    device const uchar *W [[buffer(0)]], device const float *low [[buffer(1)]],
    device const float *normalized [[buffer(2)]], device float *mixed [[buffer(3)]],
    constant Q4HcParams &p [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) { threadgroup float sh[2u * 256u]; threadgroup float osh[32]; hc_up_mix_q8_0_impl<2u>(W, low, normalized, mixed, p, sh, osh, tg_id, tid, lane, sg); }

kernel void hc_up_mix_q8_0_m4(
    device const uchar *W [[buffer(0)]], device const float *low [[buffer(1)]],
    device const float *normalized [[buffer(2)]], device float *mixed [[buffer(3)]],
    constant Q4HcParams &p [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) { threadgroup float sh[4u * 256u]; threadgroup float osh[32]; hc_up_mix_q8_0_impl<4u>(W, low, normalized, mixed, p, sh, osh, tg_id, tid, lane, sg); }

kernel void hc_up_mix_q8_0_m8(
    device const uchar *W [[buffer(0)]], device const float *low [[buffer(1)]],
    device const float *normalized [[buffer(2)]], device float *mixed [[buffer(3)]],
    constant Q4HcParams &p [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) { threadgroup float sh[8u * 256u]; threadgroup float osh[32]; hc_up_mix_q8_0_impl<8u>(W, low, normalized, mixed, p, sh, osh, tg_id, tid, lane, sg); }

// ----------------------------------------------------------------------------
// 4d. Hardware FP16 MMA Fused HC Up + Mix (Q8_0) for BOTH Batched (M=3..8) & Prefill (M>8)!
//     Tile: BM = 16 (or <=8), BN = 16, BK = 128 -> ONLY 2 K-steps for K=256!
//     Computes ALL 4 streams s=0..3 and fuses sigmoid(g)*normalized*0.25 -> ZERO buf_hc_gate DRAM!
//     SMEM: A[16][136] (4352B) + B[16][136] (4352B) = ONLY 8704 B (3 TGs/core!)
//     Grid: (2048 / 16, ceil(M / 16)) = (128, ceil(M/16)) TGs of 128 threads
// ----------------------------------------------------------------------------
// High-occupancy BM=8, BN=16, BK=128 Fused HC Up + Mix (Q8_0) for M=3..8!
// Grid: (2048 / 16, 1, 1) = 128 TGs of 128 threads, 8.5 KB SMEM, ONLY 2 K-steps/stream, register-resident O!
kernel void hc_up_mix_q8_0_mma(
    device const uchar *W [[buffer(0)]],
    device const float *low [[buffer(1)]],
    device const float *normalized [[buffer(2)]],
    device float *mixed [[buffer(3)]],
    constant Q4HcParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint d0 = tg_id.x * 16u;
    if (d0 >= p.hidden) return;

    // A[8][264] (4224B) + B[16][136] (4352B overlaid with C0,C1[8][16]=1024B) = 8576 B!
    threadgroup half  A_tile[8u * 264u];
    threadgroup uint  smem[1088];
    threadgroup half  *B_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup float *C0 = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *C1 = C0 + (8u * 16u);

    const uint low_stride = p.inject ? (p.rank + p.streams) : p.rank;
    const uint width = p.streams * p.hidden;

    // Stage ALL low[0..M-1][0..255] ONCE (128 threads -> 8 rows x 16 thr/row = 16 elems)
    const uint a_r = tid >> 4;
    const uint a_c = (tid & 15u) * 16u;
    if (a_r < p.M) {
        device const float *xp = low + ulong(a_r) * low_stride + a_c;
        threadgroup half *ad = A_tile + a_r * 264u + a_c;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            *reinterpret_cast<threadgroup half4 *>(ad + i * 4u) =
                half4(*reinterpret_cast<device const float4 *>(xp + i * 4u));
        }
    } else {
        threadgroup half *ad = A_tile + a_r * 264u + a_c;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) *reinterpret_cast<threadgroup half4 *>(ad + i * 4u) = half4(0.0h);
    }

    const uint b_r = tid >> 3;        // 0..15
    const uint b_k = (tid >> 1) & 3u; // 0..3
    const uint b_h = tid & 1u;        // 0..1
    const uint sg_n = (sg & 1u) * 8u;
    const uint sg_k = (sg >> 1) * 64u;
    const uint c_r = tid >> 2;
    const uint c_c = (tid & 3u) * 4u;
    float4 o_acc = float4(0.0f);
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(W);

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const ulong row_base = ulong(s * p.hidden + d0 + b_r) * 8u;

        #pragma unroll
        for (uint k0 = 0u; k0 < 256u; k0 += 128u) {
            device const BlockQ8_0 &blk = W_blk[row_base + (k0 >> 5) + b_k];
            half d = blk.d;
            threadgroup half *bd = B_tile + b_r * 136u + b_k * 32u + b_h * 16u;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                packed_char4 q = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_h * 16u + i * 4u);
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(q) * d;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 a0, b0;
                simdgroup_load(a0, A_tile + k0 + sg_k + ks, 264u);
                simdgroup_load(b0, B_tile + sg_n * 136u + sg_k + ks, 136u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc, a0, b0, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc, ((sg >> 1) == 0u ? C0 : C1) + sg_n, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u && c_r < p.M) {
            float4 gv = *reinterpret_cast<threadgroup const float4 *>(C0 + c_r * 16u + c_c)
                      + *reinterpret_cast<threadgroup const float4 *>(C1 + c_r * 16u + c_c);
            float4 nv = *reinterpret_cast<device const float4 *>(normalized + ulong(c_r) * width + s * p.hidden + d0 + c_c);
            float4 sv = float4(q4_sigmoid(gv.x), q4_sigmoid(gv.y), q4_sigmoid(gv.z), q4_sigmoid(gv.w));
            o_acc = fma(nv, sv, o_acc);
        }
        if (s < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 32u && c_r < p.M) {
        *reinterpret_cast<device float4 *>(mixed + ulong(c_r) * p.hidden + d0 + c_c) = o_acc * 0.25f;
    }
}

// ----------------------------------------------------------------------------
// 4e. Ultra-Fast Prefill Fused HC Up + Mix (Q8_0, BM=32, BN=64, BK=32):
//     Exact same 4.92-TF tile as gemm_q8_0_tiled, computing all 4 streams s=0..3
//     and fusing sigmoid(g)*normalized*0.25 -> ZERO buf_hc_gate DRAM traffic!
//     SMEM = ONLY 15.6 KB (A+B overlaid with C[32][64] = 8KB, plus O[32][64] = 8KB -> 16KB!)
//     Grid: (2048 / 64, ceil(M / 32)) = (32, 8) = 256 TGs of 128 threads
// ----------------------------------------------------------------------------
kernel void hc_up_mix_q8_0_prefill(
    device const uchar *W [[buffer(0)]],
    device const float *low [[buffer(1)]],
    device const float *normalized [[buffer(2)]],
    device float *mixed [[buffer(3)]],
    constant Q4HcParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint d0 = tg_id.x * 64u;
    const uint m0 = tg_id.y * 32u;
    if (d0 >= p.hidden || m0 >= p.M) return;

    // 16 KB total: smem[2048] (8KB: A[32][40]+B[64][40] overlaid with C[32][64]) + O[32][64] (8KB)
    threadgroup uint  smem[2048];
    threadgroup float O_tile[32u * 64u];
    threadgroup half  *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half  *B_tile = A_tile + (32u * 40u);
    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);

    const uint low_stride = p.inject ? (p.rank + p.streams) : p.rank;
    const uint width = p.streams * p.hidden;
    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint a_r = tid >> 2;
    const uint a_c = (tid & 3u) * 8u;
    const uint b_r = tid >> 1;
    const uint b_h = tid & 1u;
    const uint c_r = tid >> 2;
    const uint c_col0 = (tid & 3u) * 16u;
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(W);

    // Zero O_tile (128 threads x 4 float4s = 512 float4s)
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        *reinterpret_cast<threadgroup float4 *>(O_tile + c_r * 64u + c_col0 + i * 4u) = float4(0.0f);
    }

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_float8x8 acc[2][4];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint k0 = 0u; k0 < 256u; k0 += 32u) {
            if (m0 + a_r < p.M) {
                device const float *xp = low + ulong(m0 + a_r) * low_stride + k0 + a_c;
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
            } else {
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
            }

            device const BlockQ8_0 &blk = W_blk[ulong(s * p.hidden + d0 + b_r) * 8u + (k0 >> 5)];
            half d = blk.d;
            threadgroup half *bd = B_tile + b_r * 40u + b_h * 16u;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                packed_char4 q = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_h * 16u + i * 4u);
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(q) * d;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, A_tile + (sg_m + 0u) * 40u + ks, 40u);
                simdgroup_load(a1, A_tile + (sg_m + 8u) * 40u + ks, 40u);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_half8x8 bj;
                    simdgroup_load(bj, B_tile + (sg_n + j * 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(acc[0][j], a0, bj, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a1, bj, acc[1][j]);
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

        if (m0 + c_r < p.M) {
            ulong nbase = ulong(m0 + c_r) * width + s * p.hidden + d0 + c_col0;
            threadgroup const float *csrc = C_tile + c_r * 64u + c_col0;
            threadgroup float *odst = O_tile + c_r * 64u + c_col0;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                float4 gv = *reinterpret_cast<threadgroup const float4 *>(csrc + i * 4u);
                float4 nv = *reinterpret_cast<device const float4 *>(normalized + nbase + i * 4u);
                float4 sv = float4(q4_sigmoid(gv.x), q4_sigmoid(gv.y), q4_sigmoid(gv.z), q4_sigmoid(gv.w));
                threadgroup float4 *o4 = reinterpret_cast<threadgroup float4 *>(odst + i * 4u);
                *o4 = fma(nv, sv, *o4);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (m0 + c_r < p.M) {
        ulong mbase = ulong(m0 + c_r) * p.hidden + d0 + c_col0;
        threadgroup const float *osrc = O_tile + c_r * 64u + c_col0;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            *reinterpret_cast<device float4 *>(mixed + mbase + i * 4u) =
                (*reinterpret_cast<threadgroup const float4 *>(osrc + i * 4u)) * 0.25f;
        }
    }
}


// ----------------------------------------------------------------------------

// L2-swizzled BM=64, BN=64 HC Up + Mix (128 threads, 4x4 FP32 accs, 9KB SMEM -> 3 TGs/core!)
// Halves Q8_0 weight loads & dequants vs 32x64 for M >= 256.
// Grid: (ceil(M / 64), 2048 / 64) TGs of 128 threads
kernel void hc_up_mix_q8_0_prefill_64x64(
    device const uchar *W [[buffer(0)]],
    device const float *low [[buffer(1)]],
    device const float *normalized [[buffer(2)]],
    device float *mixed [[buffer(3)]],
    constant Q4HcParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.x * 64u;
    const uint d0 = tg_id.y * 64u;
    if (m0 >= p.M || d0 >= p.hidden) return;

    threadgroup uint smem[2304]; // 9216 B
    threadgroup half *A = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B = A + (64u * 36u);
    threadgroup float *C = reinterpret_cast<threadgroup float *>(smem);

    const uint low_stride = p.inject ? (p.rank + p.streams) : p.rank;
    const uint width = p.streams * p.hidden;
    const uint sg_m = (sg >> 1) * 32u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint r = tid >> 1, c = (tid & 1u) * 16u;
    const uint gm = m0 + r;
    const uint c_r = tid >> 2, c_col0 = (tid & 3u) * 16u;
    device const BlockQ8_0 *Wb = reinterpret_cast<device const BlockQ8_0 *>(W);

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_float8x8 acc[4][4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint k0 = 0u; k0 < 256u; k0 += 32u) {
            if (gm < p.M) {
                device const float *xp = low + ulong(gm) * low_stride + k0 + c;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i)
                    *reinterpret_cast<threadgroup half4 *>(A + r * 36u + c + i * 4u) =
                        half4(*reinterpret_cast<device const float4 *>(xp + i * 4u));
            } else {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) *reinterpret_cast<threadgroup half4 *>(A + r * 36u + c + i * 4u) = half4(0.0h);
            }
            device const BlockQ8_0 &blk = Wb[ulong(s * p.hidden + d0 + r) * 8u + (k0 >> 5)];
            half d = blk.d;
            threadgroup half *bd = B + r * 36u + c;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                packed_char4 q = *reinterpret_cast<device const packed_char4 *>(blk.qs + c + i * 4u);
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(q) * d;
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
                ulong nbase = ulong(gm_c) * width + s * p.hidden + d0 + c_col0;
                ulong mbase = ulong(gm_c) * p.hidden + d0 + c_col0;
                threadgroup const float4 *c4 = reinterpret_cast<threadgroup const float4 *>(C + c_r * 64u + c_col0);
                device const float4 *n4 = reinterpret_cast<device const float4 *>(normalized + nbase);
                device float4 *m4 = reinterpret_cast<device float4 *>(mixed + mbase);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    float4 gv = c4[i];
                    float4 sv = float4(q4_sigmoid(gv.x), q4_sigmoid(gv.y), q4_sigmoid(gv.z), q4_sigmoid(gv.w));
                    if (s == 0u) m4[i] = n4[i] * sv;
                    else if (s < 3u) m4[i] = fma(n4[i], sv, m4[i]);
                    else m4[i] = fma(n4[i], sv, m4[i]) * 0.25f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 4f. SWAR 3-Plane Q6_SOA32 Fused HC Up + Mix (M=1,2,4,8 -> 0.84 ms for 80 calls!)
//     K=256 = 8 sub-blocks -> 8 lanes/channel -> 4 channels/sg = 16 channels/TG!
//     Conflict-free half low_sh[M_T*8*34] + precomputed low_sum2 -> ZERO -32 in loop!
//     Grid: (2048 / 16, 1, 1) = 128 TGs of 128 threads
// ----------------------------------------------------------------------------
inline half hc_hdot4(half4 a, half4 b) {
    return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, a.w * b.w)));
}

template <uint M_T>
inline void hc_up_mix_q6_soa32_impl(
    device const uint4 *W_ql,
    device const uint2 *W_qh,
    device const half2 *W_sc,
    device const float *low,
    device const float *normalized,
    device float *mixed,
    constant Q4HcParams &p,
    threadgroup half   *low_sh,
    threadgroup float2 *low_sum2,
    uint tg_id,
    uint tid,
    uint lane,
    uint sg
) {
    const uint q_grp = lane >> 3;
    const uint sb    = lane & 7u;
    const uint d     = tg_id * 16u + sg * 4u + q_grp;
    if (d >= p.hidden) return;

    const uint low_stride = p.inject ? (p.rank + p.streams) : p.rank;
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) {
        uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
        if (tid < 64u) {
            device const float *src = low + ulong(rm) * low_stride + tid * 4u;
            *reinterpret_cast<threadgroup half4 *>(low_sh + (m * 8u + (tid >> 3)) * 34u + (tid & 7u) * 4u) =
                half4(*reinterpret_cast<device const float4 *>(src));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < M_T * 8u) {
        threadgroup const half *xp = low_sh + tid * 34u;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            half4 va = *reinterpret_cast<threadgroup const half4 *>(xp + i * 4u);
            half4 vb = *reinterpret_cast<threadgroup const half4 *>(xp + 16u + i * 4u);
            s0 += float(va.x + va.y) + float(va.z + va.w);
            s1 += float(vb.x + vb.y) + float(vb.z + vb.w);
        }
        low_sum2[tid] = float2(-32.0f * s0, -32.0f * s1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint width = p.streams * p.hidden;
    float out_sum[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) out_sum[m] = 0.0f;

    for (uint s = 0u; s < 4u; ++s) {
        const ulong idx = ulong(s * p.hidden + d) * 8u + sb;
        const uint4 ql = W_ql[idx];
        const uint2 qh = W_qh[idx];
        const half2 sc = W_sc[idx];

        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            threadgroup const half *lm = low_sh + (m * 8u + sb) * 34u;
            half dlo = 0.0h, dhi = 0.0h;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                half4 xa = *reinterpret_cast<threadgroup const half4 *>(lm + w * 4u);
                half4 xb = *reinterpret_cast<threadgroup const half4 *>(lm + 16u + w * 4u);
                uint q = ql[w];
                uint h0 = (qh.x >> (w * 8u)) & 0xFFu;
                uint h1 = (qh.y >> (w * 8u)) & 0xFFu;
                uint hi0 = (((h0 & 0x0Fu) * 0x00000410u) & 0x00003030u) | (((h0 >> 4u) * 0x04100000u) & 0x30300000u);
                uint hi1 = (((h1 & 0x0Fu) * 0x00000410u) & 0x00003030u) | (((h1 >> 4u) * 0x04100000u) & 0x30300000u);
                uchar4 qa = as_type<uchar4>((q & 0x0F0F0F0Fu) | hi0);
                uchar4 qb = as_type<uchar4>(((q >> 4u) & 0x0F0F0F0Fu) | hi1);
                dlo += hc_hdot4(half4(qa), xa);
                dhi += hc_hdot4(half4(qb), xb);
            }
            float2 s2 = low_sum2[m * 8u + sb];
            float v = fma(float(sc.x), float(dlo) + s2.x, float(sc.y) * (float(dhi) + s2.y));
            v += simd_shuffle_xor(v, 4);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 1);
            if (sb == 0u && m < p.M) {
                float nv = normalized[ulong(m) * width + s * p.hidden + d];
                out_sum[m] = fma(nv, q4_sigmoid(v), out_sum[m]);
            }
        }
    }

    if (sb == 0u) {
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            if (m < p.M) mixed[ulong(m) * p.hidden + d] = out_sum[m] * 0.25f;
        }
    }
}

#define DEFINE_HC_UP_Q6_SOA32(M_VAL) \
kernel void hc_up_mix_q6_soa32_m##M_VAL( \
    device const uint4 *W_ql [[buffer(0)]], \
    device const uint2 *W_qh [[buffer(1)]], \
    device const half2 *W_sc [[buffer(2)]], \
    device const float *low [[buffer(3)]], \
    device const float *normalized [[buffer(4)]], \
    device float *mixed [[buffer(5)]], \
    constant Q4HcParams &p [[buffer(6)]], \
    uint tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]] \
) { \
    threadgroup half   sh[M_VAL##u * 8u * 34u]; \
    threadgroup float2 s2[M_VAL##u * 8u]; \
    hc_up_mix_q6_soa32_impl<M_VAL##u>(W_ql, W_qh, W_sc, low, normalized, mixed, p, sh, s2, tg_id, tid, lane, sg); \
}

DEFINE_HC_UP_Q6_SOA32(1)
DEFINE_HC_UP_Q6_SOA32(2)
DEFINE_HC_UP_Q6_SOA32(4)
DEFINE_HC_UP_Q6_SOA32(8)

// Hardware FP16 MMA Fused HC Up + Mix (3-Plane Q6_SOA32, BM=16, BN=16, BK=128) for M=3..8
kernel void hc_up_mix_q6_soa32_mma(
    device const uint4 *W_ql [[buffer(0)]],
    device const uint2 *W_qh [[buffer(1)]],
    device const half2 *W_sc [[buffer(2)]],
    device const float *low [[buffer(3)]],
    device const float *normalized [[buffer(4)]],
    device float *mixed [[buffer(5)]],
    constant Q4HcParams &p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint d0 = tg_id.x * 16u;
    const uint m0 = tg_id.y * 16u;
    if (d0 >= p.hidden || m0 >= p.M) return;

    threadgroup half  A_tile[16u * 136u];
    threadgroup half  B_tile[16u * 136u];
    threadgroup float C_tile[16u * 16u];
    threadgroup float O_tile[16u * 16u];

    const uint low_stride = p.inject ? (p.rank + p.streams) : p.rank;
    const uint width = p.streams * p.hidden;
    const uint cnt = min(16u, p.M - m0);
    const bool bm8 = (cnt <= 8u);

    O_tile[tid] = 0.0f;
    O_tile[tid + 128u] = 0.0f;

    const uint a_r = tid >> 3;
    const uint a_c = (tid & 7u) * 16u;
    const uint b_r = tid >> 3;
    const uint b_k = (tid >> 1) & 3u;
    const uint b_h = tid & 1u;
    const uint sg_m = (sg >> 1) * 8u;
    const uint sg_n = (sg & 1u) * 8u;

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const ulong row_idx = ulong(s * p.hidden + d0 + b_r);

        #pragma unroll
        for (uint k0 = 0u; k0 < 256u; k0 += 128u) {
            threadgroup half *ad = A_tile + a_r * 136u + a_c;
            if (a_r < cnt) {
                device const float *xp = low + ulong(m0 + a_r) * low_stride + k0 + a_c;
                *reinterpret_cast<threadgroup half4 *>(ad +  0u) = half4(*reinterpret_cast<device const float4 *>(xp +  0u));
                *reinterpret_cast<threadgroup half4 *>(ad +  4u) = half4(*reinterpret_cast<device const float4 *>(xp +  4u));
                *reinterpret_cast<threadgroup half4 *>(ad +  8u) = half4(*reinterpret_cast<device const float4 *>(xp +  8u));
                *reinterpret_cast<threadgroup half4 *>(ad + 12u) = half4(*reinterpret_cast<device const float4 *>(xp + 12u));
            } else if (!bm8 || a_r < 8u) {
                *reinterpret_cast<threadgroup half4 *>(ad +  0u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4 *>(ad +  4u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4 *>(ad +  8u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4 *>(ad + 12u) = half4(0.0h);
            }

            const ulong idx = row_idx * 8u + (k0 >> 5) + b_k;
            const uint4 ql = W_ql[idx];
            const uint2 qh = W_qh[idx];
            const half2 sc = W_sc[idx];
            const half ds = b_h ? sc.y : sc.x;
            const uint qh_u = b_h ? qh.y : qh.x;
            threadgroup half *bd = B_tile + b_r * 136u + b_k * 32u + b_h * 16u;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint q = b_h ? ((ql[w] >> 4u) & 0x0F0F0F0Fu) : (ql[w] & 0x0F0F0F0Fu);
                uint hw = (qh_u >> (w * 8u)) & 0xFFu;
                uint hi = (((hw & 0x0Fu) * 0x00000410u) & 0x00003030u) | (((hw >> 4u) * 0x04100000u) & 0x30300000u);
                uchar4 q6 = as_type<uchar4>(q | hi);
                *reinterpret_cast<threadgroup half4 *>(bd + w * 4u) = (half4(q6) - 32.0h) * ds;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!bm8 || sg_m == 0u) {
                #pragma unroll
                for (uint ks = 0u; ks < 128u; ks += 8u) {
                    simdgroup_half8x8 a0, b0;
                    simdgroup_load(a0, A_tile + sg_m * 136u + ks, 136u);
                    simdgroup_load(b0, B_tile + sg_n * 136u + ks, 136u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(acc, a0, b0, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (!bm8 || sg_m == 0u) {
            simdgroup_store(acc, C_tile + sg_m * 16u + sg_n, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint idx = p2 * 128u + tid;
            uint r = idx >> 4;
            uint c = idx & 15u;
            if (r < cnt) {
                float nv = normalized[ulong(m0 + r) * width + s * p.hidden + d0 + c];
                O_tile[idx] = fma(nv, q4_sigmoid(C_tile[idx]), O_tile[idx]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint p2 = 0u; p2 < 2u; ++p2) {
        uint idx = p2 * 128u + tid;
        uint r = idx >> 4;
        uint c = idx & 15u;
        if (r < cnt) {
            mixed[ulong(m0 + r) * p.hidden + d0 + c] = O_tile[idx] * 0.25f;
        }
    }
}

// Hardware FP16 MMA Prefill Fused HC Up + Mix (3-Plane Q6_SOA32, BM=32, BN=64, BK=32)
kernel void hc_up_mix_q6_soa32_prefill(
    device const uint4 *W_ql [[buffer(0)]],
    device const uint2 *W_qh [[buffer(1)]],
    device const half2 *W_sc [[buffer(2)]],
    device const float *low [[buffer(3)]],
    device const float *normalized [[buffer(4)]],
    device float *mixed [[buffer(5)]],
    constant Q4HcParams &p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint d0 = tg_id.x * 64u;
    const uint m0 = tg_id.y * 32u;
    if (d0 >= p.hidden || m0 >= p.M) return;

    threadgroup uint  smem[2048];
    threadgroup float O_tile[32u * 64u];
    threadgroup half  *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half  *B_tile = A_tile + (32u * 40u);
    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);

    const uint low_stride = p.inject ? (p.rank + p.streams) : p.rank;
    const uint width = p.streams * p.hidden;
    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint a_r = tid >> 2;
    const uint a_c = (tid & 3u) * 8u;
    const uint b_r = tid >> 1;
    const uint b_h = tid & 1u;
    const uint c_r = tid >> 2;
    const uint c_col0 = (tid & 3u) * 16u;

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        *reinterpret_cast<threadgroup float4 *>(O_tile + c_r * 64u + c_col0 + i * 4u) = float4(0.0f);
    }

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_float8x8 acc[2][4];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const ulong row_idx = ulong(s * p.hidden + d0 + b_r);

        #pragma unroll
        for (uint k0 = 0u; k0 < 256u; k0 += 32u) {
            if (m0 + a_r < p.M) {
                device const float *xp = low + ulong(m0 + a_r) * low_stride + k0 + a_c;
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
            } else {
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
                *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
            }

            const ulong idx = row_idx * 8u + (k0 >> 5);
            const uint4 ql = W_ql[idx];
            const uint2 qh = W_qh[idx];
            const half2 sc = W_sc[idx];
            const half ds = b_h ? sc.y : sc.x;
            const uint qh_u = b_h ? qh.y : qh.x;
            threadgroup half *bd = B_tile + b_r * 40u + b_h * 16u;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint q = b_h ? ((ql[w] >> 4u) & 0x0F0F0F0Fu) : (ql[w] & 0x0F0F0F0Fu);
                uint hw = (qh_u >> (w * 8u)) & 0xFFu;
                uint hi = (((hw & 0x0Fu) * 0x00000410u) & 0x00003030u) | (((hw >> 4u) * 0x04100000u) & 0x30300000u);
                uchar4 q6 = as_type<uchar4>(q | hi);
                *reinterpret_cast<threadgroup half4 *>(bd + w * 4u) = (half4(q6) - 32.0h) * ds;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, A_tile + (sg_m + 0u) * 40u + ks, 40u);
                simdgroup_load(a1, A_tile + (sg_m + 8u) * 40u + ks, 40u);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_half8x8 bj;
                    simdgroup_load(bj, B_tile + (sg_n + j * 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(acc[0][j], a0, bj, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a1, bj, acc[1][j]);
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

        if (m0 + c_r < p.M) {
            ulong nbase = ulong(m0 + c_r) * width + s * p.hidden + d0 + c_col0;
            threadgroup const float *csrc = C_tile + c_r * 64u + c_col0;
            threadgroup float *odst = O_tile + c_r * 64u + c_col0;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                float4 gv = *reinterpret_cast<threadgroup const float4 *>(csrc + i * 4u);
                float4 nv = *reinterpret_cast<device const float4 *>(normalized + nbase + i * 4u);
                float4 sv = float4(q4_sigmoid(gv.x), q4_sigmoid(gv.y), q4_sigmoid(gv.z), q4_sigmoid(gv.w));
                threadgroup float4 *o4 = reinterpret_cast<threadgroup float4 *>(odst + i * 4u);
                *o4 = fma(nv, sv, *o4);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (m0 + c_r < p.M) {
        ulong mbase = ulong(m0 + c_r) * p.hidden + d0 + c_col0;
        threadgroup const float *osrc = O_tile + c_r * 64u + c_col0;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            *reinterpret_cast<device float4 *>(mixed + mbase + i * 4u) =
                (*reinterpret_cast<threadgroup const float4 *>(osrc + i * 4u)) * 0.25f;
        }
    }
}

// ----------------------------------------------------------------------------
// 3. hc_low_silu: in-place silu(low / 4.0)
// ----------------------------------------------------------------------------
kernel void hc_low_silu(
    device float *low [[buffer(0)]],
    constant Q4HcParams &p [[buffer(1)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.M * p.rank) return;
    low[idx] = q4_silu(low[idx] / float(p.streams));
}

// ----------------------------------------------------------------------------
// 4. hc_mix: mixed[row, d] = mean_s(normalized[row, s, d] * sigmoid(gate[row, s, d]))
//    Grid: (M, 8) TGs of 256 threads
// ----------------------------------------------------------------------------
kernel void hc_mix(
    device const float *normalized [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device float *mixed [[buffer(2)]],
    constant Q4HcParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tg_id.x;
    uint d = tg_id.y * 256u + tid;
    if (row >= p.M || d >= p.hidden) return;
    ulong base = ulong(row) * (p.streams * p.hidden) + d;
    float sum = 0.0f;
    for (uint s = 0u; s < p.streams; ++s) {
        ulong idx = base + s * p.hidden;
        sum = fma(normalized[idx], q4_sigmoid(gate[idx]), sum);
    }
    mixed[ulong(row) * p.hidden + d] = sum * (1.0f / float(p.streams));
}

// ----------------------------------------------------------------------------
// 5. hc_combine: streams[row, s, d] += branch[row, d] * weights[row, s]
//    Grid: (M, 8) TGs of 256 threads
// ----------------------------------------------------------------------------
kernel void hc_combine(
    device float *streams [[buffer(0)]],
    device const float *branch [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    constant Q4HcParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tg_id.x;
    uint d = tg_id.y * 256u + tid;
    if (row >= p.M || d >= p.hidden) return;
    float b = branch[ulong(row) * p.hidden + d];
    ulong base = ulong(row) * (p.streams * p.hidden) + d;
    for (uint s = 0u; s < p.streams; ++s) {
        streams[base + s * p.hidden] = fma(b, weights[ulong(row) * p.streams + s], streams[base + s * p.hidden]);
    }
}

// ----------------------------------------------------------------------------
// 6. hc_stream_mean: mean of 4 streams -> tap buffer [M, dst_stride] at dst_col
// ----------------------------------------------------------------------------
kernel void hc_stream_mean(
    device const float *streams [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant Q4HcParams &p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tg_id.x;
    uint d = tg_id.y * 256u + tid;
    if (row >= p.M || d >= p.hidden) return;
    ulong base = ulong(row) * (p.streams * p.hidden) + d;
    float sum = 0.0f;
    for (uint s = 0u; s < p.streams; ++s) sum += streams[base + s * p.hidden];
    dst[ulong(row) * p.dst_stride + p.dst_col + d] = sum * (1.0f / float(p.streams));
}

// ----------------------------------------------------------------------------
// 7. hc_copy_tap: copies [M, hidden] mixed hidden -> DFlash2 tap [M, 5*hidden]
//    (Qwen4-35B-A3B uses draftReadsNextMix = true: captures next layer's mixed input)
// ----------------------------------------------------------------------------
kernel void hc_copy_tap(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant Q4HcParams &p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tg_id.x;
    uint d = tg_id.y * 256u + tid;
    if (row >= p.M || d >= p.hidden) return;
    dst[ulong(row) * p.dst_stride + p.dst_col + d] = src[ulong(row) * p.hidden + d];
}

// ----------------------------------------------------------------------------
// 8. ple_fp16_to_f32: widens gathered PLE rows [M, 2048] FP16 -> FP32
// ----------------------------------------------------------------------------
kernel void ple_fp16_to_f32(
    device const half *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant uint32_t &count [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < count) dst[idx] = float(src[idx]);
}

// 8b. ple_raw_to_f32: dequantizes raw gathered PLE Q4_0 / IQ4_NL rows [M, 16, 72B] -> [M, 2048] FP32
//     Bit-exact with CPU dequant_72b_fp16 + ple_fp16_to_f32 via float(half(d * q)).
kernel void ple_raw_to_f32(
    device const uchar *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant uint32_t &n_tokens [[buffer(2)]],
    constant uint32_t &is_q4_0 [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    const uint total_threads = n_tokens * 1024u;
    if (idx >= total_threads) return;
    const uint blk = idx >> 4;
    const uint j   = idx & 15u;
    device const uchar *bp = src + ulong(blk) * 18u;
    half d = as_type<half>(ushort(ushort(bp[0]) | (ushort(bp[1]) << 8)));
    uchar q = bp[2u + j];
    float df = float(d);
    float v0, v1;
    if (is_q4_0) {
        v0 = float(half(df * float(int(q & 0x0Fu) - 8)));
        v1 = float(half(df * float(int(q >> 4) - 8)));
    } else {
        v0 = float(half(df * float(kValuesIQ4NL[q & 0x0Fu])));
        v1 = float(half(df * float(kValuesIQ4NL[q >> 4])));
    }
    dst[ulong(blk) * 32u + j]       = v0;
    dst[ulong(blk) * 32u + j + 16u] = v1;
}

// ----------------------------------------------------------------------------
// 9. ple_gate: exact 3-gram PLE signed-sqrt gate + conv input RMSNorm
//    Matches ngram_embedding.metal bit-for-bit!
//    Grid: M threadgroups of 256 threads
// ----------------------------------------------------------------------------
kernel void ple_gate(
    device const float *key [[buffer(0)]],        // [M, 8192]
    device const float *value [[buffer(1)]],      // [M, 2048]
    device const float *streams [[buffer(2)]],    // [M, 8192]
    device const float *key_norm [[buffer(3)]],   // [8192]
    device const float *query_norm [[buffer(4)]], // [8192]
    device const float *conv_norm [[buffer(5)]],  // [8192]
    device float *gated [[buffer(6)]],            // [M, 8192]
    device float *conv_input [[buffer(7)]],       // [M, 8192]
    constant Q4PleParams &p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.M) return;
    const uint width = p.streams * p.hidden;
    device const float *k = key + ulong(row) * width;
    device const float *x = streams + ulong(row) * width;
    device const float *v = value + ulong(row) * p.hidden;

    float k_sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q_sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0u; s < 4u; ++s) {
        for (uint d = tid; d < p.hidden; d += 256u) {
            float kv = k[s * p.hidden + d];
            float qv = x[s * p.hidden + d];
            k_sums[s] = fma(kv, kv, k_sums[s]);
            q_sums[s] = fma(qv, qv, q_sums[s]);
        }
    }
    threadgroup float scratch[32];
    reduce_4_streams(k_sums, scratch, lane, sg);
    reduce_4_streams(q_sums, scratch, lane, sg);

    float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0u; s < 4u; ++s) {
        float ks = rsqrt(k_sums[s] / float(p.hidden) + p.rms_eps);
        float qs = rsqrt(q_sums[s] / float(p.hidden) + p.rms_eps);
        for (uint d = tid; d < p.hidden; d += 256u) {
            uint c = s * p.hidden + d;
            float nk = k[c] * ks * key_norm[c];
            float nq = x[c] * qs * query_norm[c];
            dots[s] = fma(nk, nq, dots[s]);
        }
    }
    reduce_4_streams(dots, scratch, lane, sg);

    float gate_s[4];
    float inv_sqrt_h = rsqrt(float(p.hidden));
    for (uint s = 0u; s < 4u; ++s) {
        float score = dots[s] * inv_sqrt_h;
        float sgn = (score > 0.0f) ? 1.0f : ((score < 0.0f) ? -1.0f : 0.0f);
        gate_s[s] = q4_sigmoid(sgn * sqrt(max(fabs(score), 1e-6f)));
    }

    float v_sum_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint d = tid; d < p.hidden; d += 256u) {
        float vv = v[d];
        v_sum_arr[0] = fma(vv, vv, v_sum_arr[0]);
    }
    reduce_4_streams(v_sum_arr, scratch, lane, sg);
    float v_mean_sq = v_sum_arr[0] / float(p.hidden);

    device float *g_out = gated + ulong(row) * width;
    device float *c_out = conv_input + ulong(row) * width;
    for (uint s = 0u; s < 4u; ++s) {
        float cs = rsqrt(gate_s[s] * gate_s[s] * v_mean_sq + p.rms_eps);
        for (uint d = tid; d < p.hidden; d += 256u) {
            uint c = s * p.hidden + d;
            float gv = v[d] * gate_s[s];
            g_out[c] = gv;
            c_out[c] = gv * cs * conv_norm[c];
        }
    }
}

// ----------------------------------------------------------------------------
// 10. ple_dilated_conv1d: taps=4, dilation=3, history=9 rows per slot (BF16)
//     ple_conv1d.weight is F16 [4, 8192] -> taps[c * 4 + k]
//     Grid: (max_tokens_per_lane, 32, n_lanes) TGs of 256 threads (32*256=8192)
// ----------------------------------------------------------------------------
kernel void ple_dilated_conv1d(
    device const float *conv_input [[buffer(0)]],  // [M, 8192]
    device const half *taps_f16 [[buffer(1)]],     // [8192, 4] F16
    device const float *gated [[buffer(2)]],       // [M, 8192]
    device float *streams [[buffer(3)]],           // [M, 8192] (in/out)
    device ushort *ple_history [[buffer(4)]],      // [max_slots, 9, 8192] BF16
    device const Q4LaneDesc *lanes [[buffer(5)]],
    constant Q4PleParams &p [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint local_row = tg_id.x;
    const uint c = tg_id.y * 256u + tid;
    const uint lane_idx = tg_id.z;
    const uint width = p.streams * p.hidden;
    if (lane_idx >= p.n_lanes || c >= width) return;

    Q4LaneDesc ld = lanes[lane_idx];
    if (local_row >= ld.n_tokens) return;

    const int hist_len = int(p.history_len); // 9
    device const ushort *hist = ple_history + ulong(ld.slot_id) * p.history_len * width;
    device const float *seq_in = conv_input + ulong(ld.row_offset) * width;

    float sum = 0.0f;
    for (uint k = 0u; k < p.taps; ++k) {
        int t = int(local_row) - int((p.taps - 1u - k) * p.dilation);
        float xval = (t >= 0)
            ? ((t == int(local_row)) ? seq_in[ulong(t) * width + c]
                                     : q4_bf16_to_f32(q4_f32_to_bf16(seq_in[ulong(t) * width + c])))
            : q4_bf16_to_f32(hist[ulong(hist_len + t) * width + c]);
        sum = fma(float(taps_f16[ulong(c) * p.taps + k]), xval, sum);
    }

    ulong flat_idx = ulong(ld.row_offset + local_row) * width + c;
    streams[flat_idx] += gated[flat_idx] + q4_silu(sum);
}

// Updates slot's PLE history [9, 8192] BF16 after 'accepted' committed rows
// Grid: (32, n_lanes) TGs of 256 threads
kernel void ple_commit_history(
    device const float *conv_input [[buffer(0)]],  // [M, 8192]
    device ushort *ple_history [[buffer(1)]],      // [max_slots, 9, 8192] BF16
    device const Q4LaneDesc *lanes [[buffer(2)]],
    constant Q4PleParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c = tg_id.x * 256u + tid;
    const uint lane_idx = tg_id.y;
    const uint width = p.streams * p.hidden;
    if (lane_idx >= p.n_lanes || c >= width) return;

    Q4LaneDesc ld = lanes[lane_idx];
    uint taken = p.write_history ? ld.n_tokens : ld.accepted;
    if (taken == 0u) return;

    const int hist_len = int(p.history_len); // 9
    device ushort *hist = ple_history + ulong(ld.slot_id) * p.history_len * width;
    device const float *seq_in = conv_input + ulong(ld.row_offset) * width;

    // Optional inline checkpoint snapshot at p.cp_offset tokens (read prior hist before in-place shift!)
    if (p.write_history && p.cp_offset > 0u && p.cp_offset <= taken && lane_idx == 0u) {
        device ushort *cp_hist = ple_history + ulong(p.cp_slot_id) * p.history_len * width;
        for (int j = 0; j < hist_len; ++j) {
            int src = int(p.cp_offset) - hist_len + j;
            cp_hist[ulong(j) * width + c] = (src < 0)
                ? hist[ulong(hist_len + src) * width + c]
                : q4_f32_to_bf16(seq_in[ulong(src) * width + c]);
        }
    }

    // Read new 9 history rows into registers before writing back (handles in-place shift!)
    ushort next_h[Q4_PLE_HISTORY];
    for (int j = 0; j < hist_len; ++j) {
        int src = int(taken) - hist_len + j;
        if (src < 0) {
            next_h[j] = hist[ulong(hist_len + src) * width + c];
        } else {
            next_h[j] = q4_f32_to_bf16(seq_in[ulong(src) * width + c]);
        }
    }
    for (int j = 0; j < hist_len; ++j) {
        hist[ulong(j) * width + c] = next_h[j];
    }
}

// ----------------------------------------------------------------------------
// 11. Zero-Copy ANE IOSurface Layout Transpose Helpers
//     Row-major [S, C] FP32 <-> Channel-first [C, 256] FP16
// ----------------------------------------------------------------------------
kernel void transpose_row_to_ane_fp16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant Q4AneTransposeParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint s = gid.x; // 0..bucket_s-1 (256)
    uint c = gid.y; // 0..channels-1
    if (s >= p.bucket_s || c >= p.channels) return;
    half val = (s < p.n_tokens) ? half(src[ulong(s) * p.src_stride + c]) : half(0.0h);
    dst[ulong(c) * p.bucket_s + s] = val;
}

kernel void transpose_ane_fp16_to_row(
    device const half *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant Q4AneTransposeParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint s = gid.x; // 0..n_tokens-1
    uint c = gid.y; // 0..channels-1
    if (s >= p.n_tokens || c >= p.channels) return;
    dst[ulong(s) * p.dst_stride + p.dst_col_off + c] = float(src[ulong(p.src_ch_off + c) * p.bucket_s + s]);
}
