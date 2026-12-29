#include "qwen4_common.h"

// ============================================================================
// Hand-tuned Apple7 (M1 Max, 24-core GPU) Quantized MatVec (M=1,2,4,8
// template-specialized, ZERO stack spills, vectorized loads, 2 rows/simdgroup,
// split-K for small N), Block-Cooperative FP16 MMA Prefill GEMM (32x64x32),
// Embedding Lookup, and Fused Q6_K LM Head.
// ============================================================================

inline float q4_dot4(float4 a, float4 b) {
    return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, a.w * b.w)));
}

inline float q4_sum4(float4 a) {
    return (a.x + a.y) + (a.z + a.w);
}

template <uint M_T>
inline void store_2rows_m(device float *Y, uint row0, uint row1, bool has1,
                          constant Q4MatmulParams &p,
                          thread float (&acc0)[M_T], thread float (&acc1)[M_T], uint lane) {
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) {
        float v0 = simd_sum(acc0[m]);
        float v1 = has1 ? simd_sum(acc1[m]) : 0.0f;
        if (lane == 0u && m < p.M) {
            ulong idx0 = ulong(m) * p.row_stride + p.col_offset + row0;
            if (p.add_to_out) Y[idx0] += v0; else Y[idx0] = v0;
            if (has1) {
                ulong idx1 = ulong(m) * p.row_stride + p.col_offset + row1;
                if (p.add_to_out) Y[idx1] += v1; else Y[idx1] = v1;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 1. Q8_0 MatVec:
//    - M=1,2,4: 2 sgs/TG (64 threads), 2 rows/sg = 4 rows/TG, 4 lanes/block (8 blocks/iter = 272B!)
//    - M=8:     4 sgs/TG (128 threads), 1 row/sg = 4 rows/TG -> ZERO register spills!
// ----------------------------------------------------------------------------
template <uint M_T>
inline void matvec_q8_0_impl(
    device const uchar *W, device const float *X, device float *Y,
    constant Q4MatmulParams &p, uint tg_id, uint lane, uint sg
) {
    const uint nb = p.K / 32u;
    if (M_T == 8u) {
        const uint row = tg_id * 4u + sg;
        if (row >= p.N) return;
        device const BlockQ8_0 *w0 = reinterpret_cast<device const BlockQ8_0 *>(W) + ulong(row) * nb;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const uint g = lane >> 3;
        const uint l = (lane & 7u) * 4u;
        for (uint b = g; b < nb; b += 4u) {
            uint col = b * 32u + l;
            float d0 = float(w0[b].d);
            float4 f0 = float4(*reinterpret_cast<device const packed_char4 *>(w0[b].qs + l)) * d0;
            #pragma unroll
            for (uint m = 0u; m < 8u; ++m) {
                uint rm = min(m, p.M - 1u);
                float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(rm) * p.in_stride + p.in_offset + col);
                acc[m] += q4_dot4(f0, xv);
            }
        }
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
            float v = simd_sum(acc[m]);
            if (lane == 0u && m < p.M) {
                ulong idx = ulong(m) * p.row_stride + p.col_offset + row;
                if (p.add_to_out) Y[idx] += v; else Y[idx] = v;
            }
        }
        return;
    }

    const uint row0 = tg_id * 4u + sg * 2u;
    if (row0 >= p.N) return;
    const uint row1 = row0 + 1u;
    const bool has1 = (row1 < p.N);

    device const BlockQ8_0 *w0 = reinterpret_cast<device const BlockQ8_0 *>(W) + ulong(row0) * nb;
    device const BlockQ8_0 *w1 = has1 ? (w0 + nb) : w0;

    float acc0[M_T];
    float acc1[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint g = lane >> 2;         // 0..7 (8 contiguous blocks = 272B/sg!)
    const uint l = (lane & 3u) * 8u;  // 0, 8, 16, 24

    for (uint b = g; b < nb; b += 8u) {
        uint col = b * 32u + l;
        float d0 = float(w0[b].d);
        float4 q0a = float4(*reinterpret_cast<device const packed_char4 *>(w0[b].qs + l));
        float4 q0b = float4(*reinterpret_cast<device const packed_char4 *>(w0[b].qs + l + 4u));

        float d1 = 0.0f;
        float4 q1a = float4(0.0f), q1b = float4(0.0f);
        if (has1) {
            d1 = float(w1[b].d);
            q1a = float4(*reinterpret_cast<device const packed_char4 *>(w1[b].qs + l));
            q1b = float4(*reinterpret_cast<device const packed_char4 *>(w1[b].qs + l + 4u));
        }

        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            ulong xb_off = ulong(rm) * p.in_stride + p.in_offset + col;
            float4 xa = *reinterpret_cast<device const float4 *>(X + xb_off);
            float4 xb = *reinterpret_cast<device const float4 *>(X + xb_off + 4u);
            acc0[m] = fma(d0, q4_dot4(q0a, xa) + q4_dot4(q0b, xb), acc0[m]);
            if (has1) acc1[m] = fma(d1, q4_dot4(q1a, xa) + q4_dot4(q1b, xb), acc1[m]);
        }
    }
    store_2rows_m<M_T>(Y, row0, row1, has1, p, acc0, acc1, lane);
}

// Split-K Q8_0 MatVec (4 simdgroups/TG = 128 threads, 1 row/TG -> high occupancy for small N!)
template <uint M_T>
inline void matvec_q8_0_splitk_impl(
    device const uchar *W, device const float *X, device float *Y,
    constant Q4MatmulParams &p, threadgroup float *red, uint row, uint lane, uint sg
) {
    if (row >= p.N) return;
    const uint nb = p.K / 32u;
    device const BlockQ8_0 *w0 = reinterpret_cast<device const BlockQ8_0 *>(W) + ulong(row) * nb;

    float acc[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) acc[m] = 0.0f;

    const uint g = lane >> 2;         // 0..7 (8 contiguous blocks/sg = 272B!)
    const uint l = (lane & 3u) * 8u;  // 0, 8, 16, 24

    for (uint b = sg * 8u + g; b < nb; b += 32u) {
        uint col = b * 32u + l;
        float d0 = float(w0[b].d);
        float4 q0a = float4(*reinterpret_cast<device const packed_char4 *>(w0[b].qs + l));
        float4 q0b = float4(*reinterpret_cast<device const packed_char4 *>(w0[b].qs + l + 4u));
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            ulong xb_off = ulong(rm) * p.in_stride + p.in_offset + col;
            float4 xa = *reinterpret_cast<device const float4 *>(X + xb_off);
            float4 xb = *reinterpret_cast<device const float4 *>(X + xb_off + 4u);
            acc[m] = fma(d0, q4_dot4(q0a, xa) + q4_dot4(q0b, xb), acc[m]);
        }
    }

    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) red[sg * M_T + m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < M_T && lane < p.M) {
        float v = red[0 * M_T + lane] + red[1 * M_T + lane] + red[2 * M_T + lane] + red[3 * M_T + lane];
        ulong idx = ulong(lane) * p.row_stride + p.col_offset + row;
        if (p.add_to_out) Y[idx] += v; else Y[idx] = v;
    }
}

// ----------------------------------------------------------------------------
// 2. Q4_K MatVec (2 sgs/TG, 2 rows/sg = 4 rows/TG, uchar4 + float4!)
// ----------------------------------------------------------------------------
template <uint M_T>
inline void matvec_q4_k_impl(
    device const uchar *W, device const float *X, device float *Y,
    constant Q4MatmulParams &p, uint tg_id, uint lane, uint sg
) {
    const uint row0 = tg_id * 4u + sg * 2u;
    if (row0 >= p.N) return;
    const uint row1 = row0 + 1u;
    const bool has1 = (row1 < p.N);

    const uint nb = p.K / 256u;
    device const BlockQ4_K *w0 = reinterpret_cast<device const BlockQ4_K *>(W) + ulong(row0) * nb;
    device const BlockQ4_K *w1 = has1 ? (w0 + nb) : w0;

    float acc0[M_T];
    float acc1[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint chunk = lane >> 3;     // 0..3
    const uint l = (lane & 7u) * 4u;  // 0,4,..,28

    for (uint b = 0u; b < nb; ++b) {
        device const BlockQ4_K &b0 = w0[b];
        uchar sc0a, mn0a, sc0b, mn0b;
        q4_get_scale_min_k4(2u * chunk, b0.scales, sc0a, mn0a);
        q4_get_scale_min_k4(2u * chunk + 1u, b0.scales, sc0b, mn0b);
        float d0a = float(b0.d) * float(sc0a), m0a = -float(b0.dmin) * float(mn0a);
        float d0b = float(b0.d) * float(sc0b), m0b = -float(b0.dmin) * float(mn0b);
        uchar4 q0 = *reinterpret_cast<device const uchar4 *>(b0.qs + chunk * 32u + l);
        float4 w0a = fma(float4(q0 & 0x0Fu), d0a, m0a);
        float4 w0b = fma(float4(q0 >> 4),    d0b, m0b);

        float4 w1a = float4(0.0f), w1b = float4(0.0f);
        if (has1) {
            device const BlockQ4_K &b1 = w1[b];
            uchar sc1a, mn1a, sc1b, mn1b;
            q4_get_scale_min_k4(2u * chunk, b1.scales, sc1a, mn1a);
            q4_get_scale_min_k4(2u * chunk + 1u, b1.scales, sc1b, mn1b);
            float d1a = float(b1.d) * float(sc1a), m1a = -float(b1.dmin) * float(mn1a);
            float d1b = float(b1.d) * float(sc1b), m1b = -float(b1.dmin) * float(mn1b);
            uchar4 q1 = *reinterpret_cast<device const uchar4 *>(b1.qs + chunk * 32u + l);
            w1a = fma(float4(q1 & 0x0Fu), d1a, m1a);
            w1b = fma(float4(q1 >> 4),    d1b, m1b);
        }

        uint c0 = b * 256u + chunk * 64u + l;
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            ulong xb = ulong(rm) * p.in_stride + p.in_offset + c0;
            float4 xa = *reinterpret_cast<device const float4 *>(X + xb);
            float4 xbb = *reinterpret_cast<device const float4 *>(X + xb + 32u);
            acc0[m] += q4_dot4(w0a, xa) + q4_dot4(w0b, xbb);
            if (has1) acc1[m] += q4_dot4(w1a, xa) + q4_dot4(w1b, xbb);
        }
    }
    store_2rows_m<M_T>(Y, row0, row1, has1, p, acc0, acc1, lane);
}

// ----------------------------------------------------------------------------
// 3. Q5_K MatVec (2 sgs/TG, 2 rows/sg = 4 rows/TG, uchar4 + float4!)
// ----------------------------------------------------------------------------
template <uint M_T>
inline void matvec_q5_k_impl(
    device const uchar *W, device const float *X, device float *Y,
    constant Q4MatmulParams &p, uint tg_id, uint lane, uint sg
) {
    const uint row0 = tg_id * 4u + sg * 2u;
    if (row0 >= p.N) return;
    const uint row1 = row0 + 1u;
    const bool has1 = (row1 < p.N);

    const uint nb = p.K / 256u;
    device const BlockQ5_K *w0 = reinterpret_cast<device const BlockQ5_K *>(W) + ulong(row0) * nb;
    device const BlockQ5_K *w1 = has1 ? (w0 + nb) : w0;

    float acc0[M_T];
    float acc1[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint chunk = lane >> 3;     // 0..3
    const uint l = (lane & 7u) * 4u;  // 0,4,..,28
    const uint sh0 = 2u * chunk;
    const uint sh1 = sh0 + 1u;
    const uint qs_off = chunk * 32u + l;

    for (uint b = 0u; b < nb; ++b) {
        device const BlockQ5_K &b0 = w0[b];
        uchar sc0a, mn0a, sc0b, mn0b;
        q4_get_scale_min_k4(sh0, b0.scales, sc0a, mn0a);
        q4_get_scale_min_k4(sh1, b0.scales, sc0b, mn0b);
        float d0a = float(b0.d) * float(sc0a), m0a = -float(b0.dmin) * float(mn0a);
        float d0b = float(b0.d) * float(sc0b), m0b = -float(b0.dmin) * float(mn0b);
        uchar4 q0 = *reinterpret_cast<device const uchar4 *>(b0.qs + qs_off);
        uchar4 h0 = *reinterpret_cast<device const uchar4 *>(b0.qh + l);
        float4 q0a = float4((q0 & 0x0Fu) | (((h0 >> sh0) & 1u) << 4));
        float4 q0b = float4((q0 >> 4)    | (((h0 >> sh1) & 1u) << 4));

        float d1a = 0.0f, m1a = 0.0f, d1b = 0.0f, m1b = 0.0f;
        float4 q1a = float4(0.0f), q1b = float4(0.0f);
        if (has1) {
            device const BlockQ5_K &b1 = w1[b];
            uchar sc1a, mn1a, sc1b, mn1b;
            q4_get_scale_min_k4(sh0, b1.scales, sc1a, mn1a);
            q4_get_scale_min_k4(sh1, b1.scales, sc1b, mn1b);
            d1a = float(b1.d) * float(sc1a); m1a = -float(b1.dmin) * float(mn1a);
            d1b = float(b1.d) * float(sc1b); m1b = -float(b1.dmin) * float(mn1b);
            uchar4 q1 = *reinterpret_cast<device const uchar4 *>(b1.qs + qs_off);
            uchar4 h1 = *reinterpret_cast<device const uchar4 *>(b1.qh + l);
            q1a = float4((q1 & 0x0Fu) | (((h1 >> sh0) & 1u) << 4));
            q1b = float4((q1 >> 4)    | (((h1 >> sh1) & 1u) << 4));
        }

        float4 w0a = fma(q0a, d0a, m0a);
        float4 w0b = fma(q0b, d0b, m0b);
        float4 w1a = has1 ? fma(q1a, d1a, m1a) : float4(0.0f);
        float4 w1b = has1 ? fma(q1b, d1b, m1b) : float4(0.0f);

        uint c0 = b * 256u + chunk * 64u + l;
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            ulong xb = ulong(rm) * p.in_stride + p.in_offset + c0;
            float4 xa  = *reinterpret_cast<device const float4 *>(X + xb);
            float4 xbb = *reinterpret_cast<device const float4 *>(X + xb + 32u);
            acc0[m] += q4_dot4(w0a, xa) + q4_dot4(w0b, xbb);
            if (has1) acc1[m] += q4_dot4(w1a, xa) + q4_dot4(w1b, xbb);
        }
    }
    store_2rows_m<M_T>(Y, row0, row1, has1, p, acc0, acc1, lane);
}

// ----------------------------------------------------------------------------
// 4. Q6_K MatVec (2 sgs/TG, 2 rows/sg = 4 rows/TG, packed_uchar4 + float4!)
// ----------------------------------------------------------------------------
template <uint M_T>
inline void matvec_q6_k_impl(
    device const uchar *W, device const float *X, device float *Y,
    constant Q4MatmulParams &p, uint tg_id, uint lane, uint sg
) {
    const uint row0 = tg_id * 4u + sg * 2u;
    if (row0 >= p.N) return;
    const uint row1 = row0 + 1u;
    const bool has1 = (row1 < p.N);

    const uint nb = p.K / 256u;
    device const BlockQ6_K *w0 = reinterpret_cast<device const BlockQ6_K *>(W) + ulong(row0) * nb;
    device const BlockQ6_K *w1 = has1 ? (w0 + nb) : w0;

    float acc0[M_T];
    float acc1[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint n = lane >> 4;          // 0..1
    const uint ip = (lane >> 3) & 1u;  // 0..1
    const uint l = (lane & 7u) * 4u;   // 0,4,..,28
    const uint is = (lane & 7u) >> 2;  // 0..1
    const uint sh_a = ip * 2u;
    const uint sh_b = sh_a + 4u;
    const uint ql_off = n * 64u + ip * 32u + l;
    const uint qh_off = n * 32u + l;
    const uint sc_a_idx = n * 8u + is + ip * 2u;
    const uint sc_b_idx = sc_a_idx + 4u;

    for (uint b = 0u; b < nb; ++b) {
        device const BlockQ6_K &b0 = w0[b];
        float d0 = float(b0.d);
        uchar4 ql0 = uchar4(*reinterpret_cast<device const packed_uchar4 *>(b0.ql + ql_off));
        uchar4 qh0 = uchar4(*reinterpret_cast<device const packed_uchar4 *>(b0.qh + qh_off));
        float4 w0a = float4(int4((ql0 & 0x0Fu) | (((qh0 >> sh_a) & 3u) << 4)) - 32) * (d0 * float(b0.scales[sc_a_idx]));
        float4 w0b = float4(int4((ql0 >> 4)    | (((qh0 >> sh_b) & 3u) << 4)) - 32) * (d0 * float(b0.scales[sc_b_idx]));

        float4 w1a = float4(0.0f), w1b = float4(0.0f);
        if (has1) {
            device const BlockQ6_K &b1 = w1[b];
            float d1 = float(b1.d);
            uchar4 ql1 = uchar4(*reinterpret_cast<device const packed_uchar4 *>(b1.ql + ql_off));
            uchar4 qh1 = uchar4(*reinterpret_cast<device const packed_uchar4 *>(b1.qh + qh_off));
            w1a = float4(int4((ql1 & 0x0Fu) | (((qh1 >> sh_a) & 3u) << 4)) - 32) * (d1 * float(b1.scales[sc_a_idx]));
            w1b = float4(int4((ql1 >> 4)    | (((qh1 >> sh_b) & 3u) << 4)) - 32) * (d1 * float(b1.scales[sc_b_idx]));
        }

        uint c_a = b * 256u + n * 128u + ip * 32u + l;
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            ulong xb = ulong(rm) * p.in_stride + p.in_offset + c_a;
            float4 xa = *reinterpret_cast<device const float4 *>(X + xb);
            float4 xbb = *reinterpret_cast<device const float4 *>(X + xb + 64u);
            acc0[m] += q4_dot4(w0a, xa) + q4_dot4(w0b, xbb);
            if (has1) acc1[m] += q4_dot4(w1a, xa) + q4_dot4(w1b, xbb);
        }
    }
    store_2rows_m<M_T>(Y, row0, row1, has1, p, acc0, acc1, lane);
}

// ----------------------------------------------------------------------------
// 5. IQ4_XS MatVec (2 sgs/TG, 2 rows/sg = 4 rows/TG, uchar4 + float4!)
// ----------------------------------------------------------------------------
inline float4 iq4_lookup4(uchar4 idx) {
    return float4(float(kValuesIQ4NL[idx.x]), float(kValuesIQ4NL[idx.y]),
                  float(kValuesIQ4NL[idx.z]), float(kValuesIQ4NL[idx.w]));
}

template <uint M_T>
inline void matvec_iq4_xs_impl(
    device const uchar *W, device const float *X, device float *Y,
    constant Q4MatmulParams &p, uint tg_id, uint lane, uint sg
) {
    const uint row0 = tg_id * 4u + sg * 2u;
    if (row0 >= p.N) return;
    const uint row1 = row0 + 1u;
    const bool has1 = (row1 < p.N);

    const uint nb = p.K / 256u;
    device const BlockIQ4_XS *w0 = reinterpret_cast<device const BlockIQ4_XS *>(W) + ulong(row0) * nb;
    device const BlockIQ4_XS *w1 = has1 ? (w0 + nb) : w0;

    float acc0[M_T];
    float acc1[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint ib = lane >> 2;        // 0..7
    const uint j = (lane & 3u) * 4u;  // 0, 4, 8, 12
    const uint sl_idx = ib >> 1;
    const uint sl_sh = 4u * (ib & 1u);
    const uint sh_sh = 2u * ib;

    for (uint b = 0u; b < nb; ++b) {
        device const BlockIQ4_XS &b0 = w0[b];
        uint ls0 = ((b0.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((b0.scales_h >> sh_sh) & 3u) << 4);
        float dl0 = float(b0.d) * float(int(ls0) - 32);
        uchar4 qb0 = *reinterpret_cast<device const uchar4 *>(b0.qs + ib * 16u + j);
        float4 w0a = iq4_lookup4(qb0 & 0x0Fu) * dl0;
        float4 w0b = iq4_lookup4(qb0 >> 4)    * dl0;

        float4 w1a = float4(0.0f), w1b = float4(0.0f);
        if (has1) {
            device const BlockIQ4_XS &b1 = w1[b];
            uint ls1 = ((b1.scales_l[sl_idx] >> sl_sh) & 0x0Fu) | (((b1.scales_h >> sh_sh) & 3u) << 4);
            float dl1 = float(b1.d) * float(int(ls1) - 32);
            uchar4 qb1 = *reinterpret_cast<device const uchar4 *>(b1.qs + ib * 16u + j);
            w1a = iq4_lookup4(qb1 & 0x0Fu) * dl1;
            w1b = iq4_lookup4(qb1 >> 4)    * dl1;
        }

        uint c0 = b * 256u + ib * 32u + j;
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            ulong xb = ulong(rm) * p.in_stride + p.in_offset + c0;
            float4 xa = *reinterpret_cast<device const float4 *>(X + xb);
            float4 xbb = *reinterpret_cast<device const float4 *>(X + xb + 16u);
            acc0[m] += q4_dot4(w0a, xa) + q4_dot4(w0b, xbb);
            if (has1) acc1[m] += q4_dot4(w1a, xa) + q4_dot4(w1b, xbb);
        }
    }
    store_2rows_m<M_T>(Y, row0, row1, has1, p, acc0, acc1, lane);
}

// ----------------------------------------------------------------------------
// 6. BF16 MatVec (2 sgs/TG, 2 rows/sg = 4 rows/TG, ushort4 + float4!)
// ----------------------------------------------------------------------------
inline float4 bf16x4_to_f32x4(ushort4 u) {
    return float4(q4_bf16_to_f32(u.x), q4_bf16_to_f32(u.y),
                  q4_bf16_to_f32(u.z), q4_bf16_to_f32(u.w));
}

template <uint M_T>
inline void matvec_bf16_impl(
    device const ushort *W, device const float *X, device float *Y,
    constant Q4MatmulParams &p, uint tg_id, uint lane, uint sg
) {
    const uint row0 = tg_id * 4u + sg * 2u;
    if (row0 >= p.N) return;
    const uint row1 = row0 + 1u;
    const bool has1 = (row1 < p.N);

    device const ushort *w0 = W + ulong(row0) * p.K;
    device const ushort *w1 = has1 ? (w0 + p.K) : w0;

    float acc0[M_T];
    float acc1[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (uint col = lane * 4u; col < p.K; col += 128u) {
        float4 f0 = bf16x4_to_f32x4(*reinterpret_cast<device const ushort4 *>(w0 + col));
        float4 f1 = has1 ? bf16x4_to_f32x4(*reinterpret_cast<device const ushort4 *>(w1 + col)) : float4(0.0f);
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(rm) * p.in_stride + p.in_offset + col);
            acc0[m] += q4_dot4(f0, xv);
            if (has1) acc1[m] += q4_dot4(f1, xv);
        }
    }
    store_2rows_m<M_T>(Y, row0, row1, has1, p, acc0, acc1, lane);
}

// ----------------------------------------------------------------------------
// 7. F32 MatVec (2 sgs/TG, 2 rows/sg) + Split-K F32 (4 sgs/TG, 1 row/TG!)
// ----------------------------------------------------------------------------
template <uint M_T>
inline void matvec_f32_impl(
    device const float *W, device const float *X, device float *Y,
    constant Q4MatmulParams &p, uint tg_id, uint lane, uint sg
) {
    const uint row0 = tg_id * 4u + sg * 2u;
    if (row0 >= p.N) return;
    const uint row1 = row0 + 1u;
    const bool has1 = (row1 < p.N);

    device const float *w0 = W + ulong(row0) * p.K;
    device const float *w1 = has1 ? (w0 + p.K) : w0;

    float acc0[M_T];
    float acc1[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (uint col = lane * 4u; col < p.K; col += 128u) {
        float4 f0 = *reinterpret_cast<device const float4 *>(w0 + col);
        float4 f1 = has1 ? *reinterpret_cast<device const float4 *>(w1 + col) : float4(0.0f);
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(rm) * p.in_stride + p.in_offset + col);
            acc0[m] += q4_dot4(f0, xv);
            if (has1) acc1[m] += q4_dot4(f1, xv);
        }
    }
    store_2rows_m<M_T>(Y, row0, row1, has1, p, acc0, acc1, lane);
}

template <uint M_T>
inline void matvec_f32_splitk_impl(
    device const float *W, device const float *X, device float *Y,
    constant Q4MatmulParams &p, threadgroup float *red, uint row, uint lane, uint sg
) {
    if (row >= p.N) return;
    device const float *w0 = W + ulong(row) * p.K;

    float acc[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) acc[m] = 0.0f;

    for (uint col = (sg * 32u + lane) * 4u; col < p.K; col += 512u) {
        float4 f0 = *reinterpret_cast<device const float4 *>(w0 + col);
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(rm) * p.in_stride + p.in_offset + col);
            acc[m] += q4_dot4(f0, xv);
        }
    }

    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) red[sg * M_T + m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < M_T && lane < p.M) {
        float v = red[0 * M_T + lane] + red[1 * M_T + lane] + red[2 * M_T + lane] + red[3 * M_T + lane];
        ulong idx = ulong(lane) * p.row_stride + p.col_offset + row;
        if (p.add_to_out) Y[idx] += v; else Y[idx] = v;
    }
}

#define DEFINE_MATVEC_SET(PREFIX, WTYPE, IMPL) kernel void PREFIX##_m1(device const WTYPE *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *Y [[buffer(2)]], constant Q4MatmulParams &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { IMPL<1u>(W, X, Y, p, tg, lane, sg); } kernel void PREFIX##_m2(device const WTYPE *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *Y [[buffer(2)]], constant Q4MatmulParams &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { IMPL<2u>(W, X, Y, p, tg, lane, sg); } kernel void PREFIX##_m4(device const WTYPE *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *Y [[buffer(2)]], constant Q4MatmulParams &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { IMPL<4u>(W, X, Y, p, tg, lane, sg); } kernel void PREFIX##_m8(device const WTYPE *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *Y [[buffer(2)]], constant Q4MatmulParams &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { IMPL<8u>(W, X, Y, p, tg, lane, sg); }

#define DEFINE_MATVEC_SPLITK_SET(PREFIX, WTYPE, IMPL) kernel void PREFIX##_m1(device const WTYPE *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *Y [[buffer(2)]], constant Q4MatmulParams &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { threadgroup float red[4]; IMPL<1u>(W, X, Y, p, red, tg, lane, sg); } kernel void PREFIX##_m2(device const WTYPE *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *Y [[buffer(2)]], constant Q4MatmulParams &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { threadgroup float red[8]; IMPL<2u>(W, X, Y, p, red, tg, lane, sg); } kernel void PREFIX##_m4(device const WTYPE *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *Y [[buffer(2)]], constant Q4MatmulParams &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { threadgroup float red[16]; IMPL<4u>(W, X, Y, p, red, tg, lane, sg); } kernel void PREFIX##_m8(device const WTYPE *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *Y [[buffer(2)]], constant Q4MatmulParams &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { threadgroup float red[32]; IMPL<8u>(W, X, Y, p, red, tg, lane, sg); }

DEFINE_MATVEC_SET(matvec_q8_0,              uchar,  matvec_q8_0_impl)
DEFINE_MATVEC_SPLITK_SET(matvec_q8_0_splitk, uchar,  matvec_q8_0_splitk_impl)
DEFINE_MATVEC_SET(matvec_q4_k,              uchar,  matvec_q4_k_impl)
DEFINE_MATVEC_SET(matvec_q5_k,              uchar,  matvec_q5_k_impl)
DEFINE_MATVEC_SET(matvec_q6_k,              uchar,  matvec_q6_k_impl)
DEFINE_MATVEC_SET(matvec_iq4_xs,            uchar,  matvec_iq4_xs_impl)
DEFINE_MATVEC_SET(matvec_bf16,              ushort, matvec_bf16_impl)
DEFINE_MATVEC_SET(matvec_f32,               float,  matvec_f32_impl)
DEFINE_MATVEC_SPLITK_SET(matvec_f32_splitk,  float,  matvec_f32_splitk_impl)

// ----------------------------------------------------------------------------
// 8. Block-Cooperative FP16 MMA Prefill GEMM (Apple7 simdgroup_half8x8 -> float8x8!)
//    Tile: BM = 32, BN = 64, BK = 32. 4 simdgroups (128 threads/TG):
//    each simdgroup owns 16x32 output subtile (2x4 of 8x8 MMA accumulators).
//    2 threads per weight row cooperatively dequantize 16 contiguous elements with
//    ONLY 1 scale unpack per 16 elements and vectorized loads into B_tile[64][40]!
//    Total TG memory = ONLY 8 KB (A_tile + B_tile overlaid with C_tile)!
// ----------------------------------------------------------------------------
template <uint GGML_TYPE>
inline void load_b_tile_16(
    device const uchar *W, uint gn, uint k0, uint h, uint K,
    threadgroup half *dst16
) {
    if (GGML_TYPE == Q4_GGML_Q8_0) {
        uint nb = K / 32u;
        device const BlockQ8_0 &blk = reinterpret_cast<device const BlockQ8_0 *>(W)[ulong(gn) * nb + (k0 >> 5)];
        half d = blk.d;
        device const int8_t *qs = blk.qs + h * 16u;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            packed_char4 q = *reinterpret_cast<device const packed_char4 *>(qs + i * 4u);
            *reinterpret_cast<threadgroup half4 *>(dst16 + i * 4u) = half4(q) * d;
        }
    } else if (GGML_TYPE == Q4_GGML_Q4_K) {
        uint nb = K / 256u;
        device const BlockQ4_K &blk = reinterpret_cast<device const BlockQ4_K *>(W)[ulong(gn) * nb + (k0 >> 8)];
        uint chunk = (k0 >> 6) & 3u;
        uint sub = (k0 >> 5) & 1u;
        uchar sc, mn;
        q4_get_scale_min_k4(chunk * 2u + sub, blk.scales, sc, mn);
        half ds = half(float(blk.d) * float(sc));
        half dm = half(-float(blk.dmin) * float(mn));
        device const uchar *qs = blk.qs + chunk * 32u + h * 16u;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uchar4 qb = *reinterpret_cast<device const uchar4 *>(qs + i * 4u);
            uchar4 q4 = sub ? (qb >> 4) : (qb & 0x0Fu);
            *reinterpret_cast<threadgroup half4 *>(dst16 + i * 4u) = fma(half4(q4), ds, dm);
        }
    } else if (GGML_TYPE == Q4_GGML_Q5_K) {
        uint nb = K / 256u;
        device const BlockQ5_K &blk = reinterpret_cast<device const BlockQ5_K *>(W)[ulong(gn) * nb + (k0 >> 8)];
        uint chunk = (k0 >> 6) & 3u;
        uint sub = (k0 >> 5) & 1u;
        uint sh = chunk * 2u + sub;
        uchar sc, mn;
        q4_get_scale_min_k4(sh, blk.scales, sc, mn);
        half ds = half(float(blk.d) * float(sc));
        half dm = half(-float(blk.dmin) * float(mn));
        device const uchar *qs = blk.qs + chunk * 32u + h * 16u;
        device const uchar *qh = blk.qh + h * 16u;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uchar4 qb = *reinterpret_cast<device const uchar4 *>(qs + i * 4u);
            uchar4 hb = *reinterpret_cast<device const uchar4 *>(qh + i * 4u);
            uchar4 q5 = (sub ? (qb >> 4) : (qb & 0x0Fu)) | (((hb >> sh) & 1u) << 4);
            *reinterpret_cast<threadgroup half4 *>(dst16 + i * 4u) = fma(half4(q5), ds, dm);
        }
    } else if (GGML_TYPE == Q4_GGML_Q6_K) {
        uint nb = K / 256u;
        device const BlockQ6_K &blk = reinterpret_cast<device const BlockQ6_K *>(W)[ulong(gn) * nb + (k0 >> 8)];
        uint n_h = (k0 >> 7) & 1u;
        uint q_part = (k0 >> 5) & 3u;
        uint sh = q_part * 2u;
        bool hi_nib = (q_part >= 2u);
        half ds = half(float(blk.d) * float(blk.scales[n_h * 8u + h + q_part * 2u]));
        device const uchar *ql = blk.ql + n_h * 64u + (q_part & 1u) * 32u + h * 16u;
        device const uchar *qh = blk.qh + n_h * 32u + h * 16u;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uchar4 qlv = uchar4(*reinterpret_cast<device const packed_uchar4 *>(ql + i * 4u));
            uchar4 qhv = uchar4(*reinterpret_cast<device const packed_uchar4 *>(qh + i * 4u));
            int4 q6 = int4((hi_nib ? (qlv >> 4) : (qlv & 0x0Fu)) | (((qhv >> sh) & 3u) << 4)) - 32;
            *reinterpret_cast<threadgroup half4 *>(dst16 + i * 4u) = half4(q6) * ds;
        }
    } else if (GGML_TYPE == Q4_GGML_IQ4_XS) {
        uint nb = K / 256u;
        device const BlockIQ4_XS &blk = reinterpret_cast<device const BlockIQ4_XS *>(W)[ulong(gn) * nb + (k0 >> 8)];
        uint ib = (k0 >> 5) & 7u;
        uint ls = ((blk.scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu)
                | (((blk.scales_h >> (2u * ib)) & 3u) << 4);
        half dl = half(float(blk.d) * float(int(ls) - 32));
        device const uchar *qs = blk.qs + ib * 16u;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uchar4 qb = *reinterpret_cast<device const uchar4 *>(qs + i * 4u);
            uchar4 q4 = h ? (qb >> 4) : (qb & 0x0Fu);
            half4 wv = half4(half(kValuesIQ4NL[q4.x]), half(kValuesIQ4NL[q4.y]),
                             half(kValuesIQ4NL[q4.z]), half(kValuesIQ4NL[q4.w]));
            *reinterpret_cast<threadgroup half4 *>(dst16 + i * 4u) = wv * dl;
        }
    } else if (GGML_TYPE == Q4_GGML_BF16) {
        device const ushort *wp = reinterpret_cast<device const ushort *>(W) + ulong(gn) * K + k0 + h * 16u;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            ushort4 u = *reinterpret_cast<device const ushort4 *>(wp + i * 4u);
            *reinterpret_cast<threadgroup half4 *>(dst16 + i * 4u) = half4(bf16x4_to_f32x4(u));
        }
    } else {
        device const float *wp = reinterpret_cast<device const float *>(W) + ulong(gn) * K + k0 + h * 16u;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            float4 f = *reinterpret_cast<device const float4 *>(wp + i * 4u);
            *reinterpret_cast<threadgroup half4 *>(dst16 + i * 4u) = half4(f);
        }
    }
}

template <uint GGML_TYPE>
inline void gemm_tiled_mma_impl(
    device const uchar *W,
    device const float *X,
    device float *Y,
    constant Q4MatmulParams &p,
    threadgroup uint *smem,
    uint2 tg_id,
    uint tid,
    uint sg
) {
    const uint m0 = tg_id.y * 32u;
    const uint n0 = tg_id.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    // Overlay A_tile[32][40] half (2560 B) + B_tile[64][40] half (5120 B) = 7680 B <= 8192 B
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (32u * 40u);

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u; // 0 or 16
    const uint sg_n = (sg & 1u) * 32u; // 0 or 32

    // A_tile load mapping: 128 threads -> 32 rows x 4 threads/row (8 elems = 2 float4 per thread)
    const uint a_r = tid >> 2;         // 0..31
    const uint a_c = (tid & 3u) * 8u;  // 0, 8, 16, 24
    const uint gm_a = m0 + a_r;

    // B_tile load mapping: 128 threads -> 64 rows x 2 threads/row (16 elems per thread)
    const uint b_r = tid >> 1;         // 0..63
    const uint b_h = tid & 1u;         // 0 or 1
    const uint gn_b = n0 + b_r;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        // 1. Load A_tile[32][32] as half (2 float4 -> 2 half4 per thread)
        if (gm_a < p.M) {
            device const float *xp = X + ulong(gm_a) * p.in_stride + p.in_offset + k0 + a_c;
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
        }

        // 2. Cooperatively dequantize B_tile[64][32] as half (16 elems per thread!)
        threadgroup half *b_dst = B_tile + b_r * 40u + b_h * 16u;
        if (gn_b < p.N) {
            load_b_tile_16<GGML_TYPE>(W, gn_b, k0, b_h, p.K, b_dst);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) *reinterpret_cast<threadgroup half4 *>(b_dst + i * 4u) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware FP16 -> FP32 MMA (4 steps of 8 along K)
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

    // Store through overlaid C_tile[32][64] float (8192 B)
    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(acc[i][j], C_tile + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads store 32x64 = 2048 floats (4 float4 = 16 floats/thread)
    const uint c_r = tid >> 2;         // 0..31
    const uint c_col0 = (tid & 3u) * 16u; // 0, 16, 32, 48
    const uint gm_c = m0 + c_r;
    if (gm_c < p.M) {
        ulong row_base = ulong(gm_c) * p.row_stride + p.col_offset + n0 + c_col0;
        threadgroup const float *src = C_tile + c_r * 64u + c_col0;
        if (n0 + c_col0 + 16u <= p.N) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                float4 v = *reinterpret_cast<threadgroup const float4 *>(src + i * 4u);
                device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base + i * 4u);
                if (p.add_to_out) *dst += v; else *dst = v;
            }
        } else {
            for (uint i = 0u; i < 16u; ++i) {
                uint gn = n0 + c_col0 + i;
                if (gn < p.N) {
                    float v = src[i];
                    if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                }
            }
        }
    }
}

#define DEFINE_GEMM_TILED(NAME, TYPE_ID) kernel void NAME(     device const uchar *W [[buffer(0)]],     device const float *X [[buffer(1)]],     device float *Y [[buffer(2)]],     constant Q4MatmulParams &p [[buffer(3)]],     uint2 tg_id [[threadgroup_position_in_grid]],     uint tid [[thread_index_in_threadgroup]],     uint sg [[simdgroup_index_in_threadgroup]] ) {     threadgroup uint smem[32 * 64];     gemm_tiled_mma_impl<TYPE_ID>(W, X, Y, p, smem, tg_id, tid, sg); }

DEFINE_GEMM_TILED(gemm_q8_0_tiled,   Q4_GGML_Q8_0)

// 100% FP32-exact TG-staged 4-row/TG Q8_0 MatVec for small-N large-K (e.g. hc_down_inject N=260, K=8192)
// Stages X[M][128] in 4KB TG SRAM so 4 rows share every X load -> 4x less L2 traffic, 100% FP32 exact!
// Grid: (ceil(N/4), 1, 1) TGs of 128 threads (4 sgs = 4 rows/TG)
template <uint M_T>
inline void matvec_q8_0_4row_sh_impl(
    device const uchar *W, device const float *X, device float *Y,
    constant Q4MatmulParams &p, threadgroup float *x_sh,
    uint tg_id, uint tid, uint lane, uint sg
) {
    const uint row = tg_id * 4u + sg;
    const uint nb = p.K >> 5;
    device const BlockQ8_0 *w0 = (row < p.N)
        ? (reinterpret_cast<device const BlockQ8_0 *>(W) + ulong(row) * nb)
        : reinterpret_cast<device const BlockQ8_0 *>(W);

    float acc[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) acc[m] = 0.0f;

    const uint g = lane >> 3;        // 0..3 (4 blocks = 128 elems/iter!)
    const uint l = (lane & 7u) * 4u; // 0,4,..,28

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        // 128 threads cooperatively load X[0..M_T-1][k0..k0+127] (1 float/thread/m!)
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = min(m, p.M - 1u);
            x_sh[m * 128u + tid] = X[ulong(rm) * p.in_stride + p.in_offset + k0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < p.N) {
            uint b = (k0 >> 5) + g;
            float4 f0 = float4(*reinterpret_cast<device const packed_char4 *>(w0[b].qs + l)) * float(w0[b].d);
            uint x_off = g * 32u + l;
            #pragma unroll
            for (uint m = 0u; m < M_T; ++m) {
                float4 xv = *reinterpret_cast<threadgroup const float4 *>(x_sh + m * 128u + x_off);
                acc[m] += q4_dot4(f0, xv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < p.N) {
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            float v = simd_sum(acc[m]);
            if (lane == 0u && m < p.M) {
                ulong idx = ulong(m) * p.row_stride + p.col_offset + row;
                if (p.add_to_out) Y[idx] += v; else Y[idx] = v;
            }
        }
    }
}

kernel void matvec_q8_0_4row_sh_m4(
    device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *Y [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) { threadgroup float x_sh[4u * 128u]; matvec_q8_0_4row_sh_impl<4u>(W, X, Y, p, x_sh, tg, tid, lane, sg); }

kernel void matvec_q8_0_4row_sh_m8(
    device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *Y [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) { threadgroup float x_sh[8u * 128u]; matvec_q8_0_4row_sh_impl<8u>(W, X, Y, p, x_sh, tg, tid, lane, sg); }

// Ultra-Fast BM=64, BN=64, BK=32 Q8_0 Prefill GEMM (256 threads = 8 sgs, 10.2 KB SMEM -> 16 sgs/core!)
// Halves Q8_0 weight loads & dequants across M=256 (only 4 M-tiles instead of 8!)
// Grid: (ceil(N/64), ceil(M/64), 1) TGs of 256 threads
kernel void gemm_q8_0_64x64(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.y * 64u;
    const uint n0 = tg_id.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    // A[64][40] (5120B) + B[64][40] (5120B) = 10240 B (2560 uints -> 2 TGs/core = 16 sgs/core!)
    // Epilogue stores 2 halves of 32x64 (8192 B <= 10240 B)
    threadgroup uint smem[2560];
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (64u * 40u);

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 8 sgs in 4x2 grid: each sg owns 16x32 (identical to 32x64 -> ZERO register spills!)
    const uint sg_m = (sg >> 1) * 16u; // 0, 16, 32, 48
    const uint sg_n = (sg & 1u) * 32u; // 0, 32

    // A load: 256 threads -> 64 rows x 4 threads/row (8 elems = 2 float4/thread)
    const uint a_r = tid >> 2;
    const uint a_c = (tid & 3u) * 8u;
    const uint gm_a = m0 + a_r;

    // B load: 256 threads -> 64 rows x 4 threads/row (8 elems = 2 packed_char4/thread -> 2x faster!)
    const uint b_r = tid >> 2;
    const uint b_c = (tid & 3u) * 8u;
    const uint gn_b = n0 + b_r;
    const uint nb = p.K >> 5;
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(W);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (gm_a < p.M) {
            device const float *xp = X + ulong(gm_a) * p.in_stride + p.in_offset + k0 + a_c;
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 40u + b_c;
        if (gn_b < p.N) {
            device const BlockQ8_0 &blk = W_blk[ulong(gn_b) * nb + (k0 >> 5)];
            half d = blk.d;
            packed_char4 q0 = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_c);
            packed_char4 q1 = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_c + 4u);
            *reinterpret_cast<threadgroup half4 *>(bd + 0u) = half4(q0) * d;
            *reinterpret_cast<threadgroup half4 *>(bd + 4u) = half4(q1) * d;
        } else {
            *reinterpret_cast<threadgroup half4 *>(bd + 0u) = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(bd + 4u) = half4(0.0h);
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

    // Store in 2 halves of 32 x 64 (256 threads store 2048 floats = 2 float4/thread!)
    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    const uint c_r = tid >> 3;        // 0..31
    const uint c_col0 = (tid & 7u) * 8u; // 0, 8, .., 56
    #pragma unroll
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        if ((sg >> 2) == half_m) {
            uint loc_m = ((sg >> 1) & 1u) * 16u;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], C_tile + (loc_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gm_c = m0 + half_m * 32u + c_r;
        if (gm_c < p.M) {
            ulong row_base = ulong(gm_c) * p.row_stride + p.col_offset + n0 + c_col0;
            threadgroup const float *src = C_tile + c_r * 64u + c_col0;
            if (n0 + c_col0 + 8u <= p.N) {
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    float4 v = *reinterpret_cast<threadgroup const float4 *>(src + i * 4u);
                    device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base + i * 4u);
                    if (p.add_to_out) *dst += v; else *dst = v;
                }
            } else {
                for (uint i = 0u; i < 8u; ++i) {
                    if (n0 + c_col0 + i < p.N) {
                        float v = src[i];
                        if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                    }
                }
            }
        }
        if (half_m == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 2x-M Cold Prefill GEMM for Q8_0 (BM=128, BN=64, BK=32, 256 threads):
// Loads & dequantizes B_tile[64][32] ONCE and multiplies against 2x M-blocks of A,
// cutting Q8_0 weight DRAM loads and dequant ALU in HALF for M >= 128!
// Grid: (ceil(N/64), ceil(M/128), 1) TGs of 256 threads
kernel void gemm_q8_0_128x64(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.y * 128u;
    const uint n0 = tg_id.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    // A[128][40] (10240B) + B[64][40] (5120B) = 15360B <= 16384B (2 TGs/core = 16 sgs/core!)
    // Epilogue stores 2 halves of 64x64 (16384B = 4096 uints)
    threadgroup uint smem[4096];
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (128u * 40u);

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 8 sgs in 4x2 grid: each sg owns 32x32 (4x4 MMA blocks)
    const uint sg_m = (sg >> 1) * 32u; // 0, 32, 64, 96
    const uint sg_n = (sg & 1u) * 32u; // 0, 32

    // A load: 256 threads -> 2 halves x 64 rows x 4 threads/row (8 elems/row/thread)
    const uint a_r = tid >> 2;
    const uint a_c = (tid & 3u) * 8u;
    const uint gm_a0 = m0 + a_r;
    const uint gm_a1 = m0 + 64u + a_r;

    // B load: 256 threads -> 64 rows x 4 threads/row (8 elems = 2 packed_char4/thread)
    const uint b_r = tid >> 2;
    const uint b_c = (tid & 3u) * 8u;
    const uint gn_b = n0 + b_r;
    const uint nb = p.K >> 5;
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(W);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (gm_a0 < p.M) {
            device const float *xp = X + ulong(gm_a0) * p.in_stride + p.in_offset + k0 + a_c;
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
        }
        if (gm_a1 < p.M) {
            device const float *xp = X + ulong(gm_a1) * p.in_stride + p.in_offset + k0 + a_c;
            *reinterpret_cast<threadgroup half4 *>(A_tile + (64u + a_r) * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
            *reinterpret_cast<threadgroup half4 *>(A_tile + (64u + a_r) * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + (64u + a_r) * 40u + a_c)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(A_tile + (64u + a_r) * 40u + a_c + 4u) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 40u + b_c;
        if (gn_b < p.N) {
            device const BlockQ8_0 &blk = W_blk[ulong(gn_b) * nb + (k0 >> 5)];
            half d = blk.d;
            packed_char4 q0 = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_c);
            packed_char4 q1 = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_c + 4u);
            *reinterpret_cast<threadgroup half4 *>(bd + 0u) = half4(q0) * d;
            *reinterpret_cast<threadgroup half4 *>(bd + 4u) = half4(q1) * d;
        } else {
            *reinterpret_cast<threadgroup half4 *>(bd + 0u) = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(bd + 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3;
            simdgroup_load(a0, A_tile + (sg_m +  0u) * 40u + ks, 40u);
            simdgroup_load(a1, A_tile + (sg_m +  8u) * 40u + ks, 40u);
            simdgroup_load(a2, A_tile + (sg_m + 16u) * 40u + ks, 40u);
            simdgroup_load(a3, A_tile + (sg_m + 24u) * 40u + ks, 40u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, B_tile + (sg_n + j * 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc[0][j], a0, bj, acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], a1, bj, acc[1][j]);
                simdgroup_multiply_accumulate(acc[2][j], a2, bj, acc[2][j]);
                simdgroup_multiply_accumulate(acc[3][j], a3, bj, acc[3][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store in 2 halves of 64 x 64 (256 threads store 4096 floats = 4 float4/thread!)
    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    const uint c_r = tid >> 2;            // 0..63
    const uint c_col0 = (tid & 3u) * 16u; // 0, 16, 32, 48
    #pragma unroll
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        if ((sg >> 2) == half_m) {
            uint loc_m = ((sg >> 1) & 1u) * 32u;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], C_tile + (loc_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gm_c = m0 + half_m * 64u + c_r;
        if (gm_c < p.M) {
            ulong row_base = ulong(gm_c) * p.row_stride + p.col_offset + n0 + c_col0;
            threadgroup const float *src = C_tile + c_r * 64u + c_col0;
            if (n0 + c_col0 + 16u <= p.N) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    float4 v = *reinterpret_cast<threadgroup const float4 *>(src + i * 4u);
                    device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base + i * 4u);
                    if (p.add_to_out) *dst += v; else *dst = v;
                }
            } else {
                for (uint i = 0u; i < 16u; ++i) {
                    if (n0 + c_col0 + i < p.N) {
                        float v = src[i];
                        if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                    }
                }
            }
        }
        if (half_m == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


// L2-swizzled High-Occupancy Prefill GEMM for Q8_0 (BM=64, BN=64, BK=32, 128 threads = 4 sgs):
//   - Each simdgroup owns 32x32 (4x4 = 16 FP32 MMA accs -> 2x MMA/SMEM ratio vs 256-thread 64x64!)
//   - Swapped grid (ceil(M/64), ceil(N/64)) keeps weight rows hot in L2 across all M tiles!
//   - 9 KB SMEM (stride 36) -> 3 TGs/core; 100% FP32 accumulators (bit-safe!).
kernel void gemm_q8_0_64x64_128t(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.x * 64u;
    const uint n0 = tg_id.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup uint smem[2304]; // 9216 B: A[64][36] (4608B) + B[64][36] (4608B)
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (64u * 36u);

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 32u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint r = tid >> 1;          // 0..63
    const uint c = (tid & 1u) * 16u;  // 0 or 16
    const uint gm = m0 + r;
    const uint gn = n0 + r;
    const uint nb = p.K >> 5;
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(W);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (gm < p.M) {
            device const float *xp = X + ulong(gm) * p.in_stride + p.in_offset + k0 + c;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                *reinterpret_cast<threadgroup half4 *>(A_tile + r * 36u + c + i * 4u) =
                    half4(*reinterpret_cast<device const float4 *>(xp + i * 4u));
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                *reinterpret_cast<threadgroup half4 *>(A_tile + r * 36u + c + i * 4u) = half4(0.0h);
            }
        }

        threadgroup half *bd = B_tile + r * 36u + c;
        if (gn < p.N) {
            device const BlockQ8_0 &blk = W_blk[ulong(gn) * nb + (k0 >> 5)];
            half d = blk.d;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                packed_char4 q = *reinterpret_cast<device const packed_char4 *>(blk.qs + c + i * 4u);
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(q) * d;
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3;
            simdgroup_load(a0, A_tile + (sg_m +  0u) * 36u + ks, 36u);
            simdgroup_load(a1, A_tile + (sg_m +  8u) * 36u + ks, 36u);
            simdgroup_load(a2, A_tile + (sg_m + 16u) * 36u + ks, 36u);
            simdgroup_load(a3, A_tile + (sg_m + 24u) * 36u + ks, 36u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, B_tile + (sg_n + j * 8u) * 36u + ks, 36u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc[0][j], a0, bj, acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], a1, bj, acc[1][j]);
                simdgroup_multiply_accumulate(acc[2][j], a2, bj, acc[2][j]);
                simdgroup_multiply_accumulate(acc[3][j], a3, bj, acc[3][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    const uint c_r = tid >> 2;            // 0..31
    const uint c_col0 = (tid & 3u) * 16u; // 0, 16, 32, 48
    #pragma unroll
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        if ((sg >> 1) == half_m) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], C_tile + (i * 8u) * 64u + (sg_n + j * 8u), 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gm_c = m0 + half_m * 32u + c_r;
        if (gm_c < p.M) {
            ulong row_base = ulong(gm_c) * p.row_stride + p.col_offset + n0 + c_col0;
            threadgroup const float *src = C_tile + c_r * 64u + c_col0;
            if (n0 + c_col0 + 16u <= p.N) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    float4 v = *reinterpret_cast<threadgroup const float4 *>(src + i * 4u);
                    device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base + i * 4u);
                    if (p.add_to_out) *dst += v; else *dst = v;
                }
            } else {
                for (uint i = 0u; i < 16u; ++i) {
                    if (n0 + c_col0 + i < p.N) {
                        float v = src[i];
                        if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                    }
                }
            }
        }
        if (half_m == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused Prefill Q8_0 HC Down + SiLU + Inject Weights (BM=32, BN=64, BK=32, 128 threads, 8KB SMEM -> 4 TGs/core!)
// Eliminates separate hc_low_silu_inject kernel and cuts 33MB buf_hc_norm DRAM re-reads by ~2x vs small_n!
// Grid: (ceil(M/32), ceil(N/64), 1) TGs of 128 threads
kernel void gemm_q8_0_32x64_hc_down_silu(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *low [[buffer(2)]],
    device float *weights [[buffer(3)]],
    constant Q4MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.x * 32u;
    const uint n0 = tg_id.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup uint smem[2048]; // 8192 B: A[32][40] (2560B) + B[64][40] (5120B) = 7680B; C[32][64] = 8192B
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (32u * 40u);

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint a_r = tid >> 2, a_c = (tid & 3u) * 8u;
    const uint b_r = tid >> 1, b_c = (tid & 1u) * 16u;
    const uint gm = m0 + a_r, gn = n0 + b_r;
    const uint nb = p.K >> 5;
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(W);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (gm < p.M) {
            device const float *xp = X + ulong(gm) * p.in_stride + p.in_offset + k0 + a_c;
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
        }
        threadgroup half *bd = B_tile + b_r * 40u + b_c;
        if (gn < p.N) {
            device const BlockQ8_0 &blk = W_blk[ulong(gn) * nb + (k0 >> 5)];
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

    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], C_tile + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cr = tid >> 2, cc = (tid & 3u) * 16u;
    const uint gm_c = m0 + cr;
    if (gm_c < p.M) {
        if (n0 + cc + 16u <= Q4_HC_RANK) {
            device float4 *dst = reinterpret_cast<device float4 *>(low + ulong(gm_c) * p.row_stride + n0 + cc);
            threadgroup const float4 *src = reinterpret_cast<threadgroup const float4 *>(C_tile + cr * 64u + cc);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                float4 v = src[i] * 0.25f;
                dst[i] = float4(q4_silu(v.x), q4_silu(v.y), q4_silu(v.z), q4_silu(v.w));
            }
        } else {
            for (uint i = 0u; i < 16u; ++i) {
                uint gn_c = n0 + cc + i;
                if (gn_c < Q4_HC_RANK) {
                    low[ulong(gm_c) * p.row_stride + gn_c] = q4_silu(C_tile[cr * 64u + cc + i] * 0.25f);
                } else if (gn_c < p.N) {
                    weights[ulong(gm_c) * Q4_HC_STREAMS + (gn_c - Q4_HC_RANK)] =
                        2.0f * q4_sigmoid(C_tile[cr * 64u + cc + i] * 0.25f);
                }
            }
        }
    }
}

// High-occupancy Q8_0 Prefill GEMM for small N (e.g. hc_down_inject N=260, K=8192):
// BM=16, BN=32, BK=32 -> 144 TGs on M=256 (vs 40 TGs for 32x64!), ONLY 4.0 KB SMEM (6 TGs/core!)
kernel void gemm_q8_0_small_n(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.y * 16u;
    const uint n0 = tg_id.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup uint smem[1024]; // 4096 B: A[16][40] (1280B) + B[32][40] (2560B) = 3840B; C[16][32]=2048B
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (16u * 40u);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_m = (sg >> 1) * 8u;
    const uint sg_n = (sg & 1u) * 16u;

    const uint a_r = tid >> 3;        // 0..15
    const uint a_c = (tid & 7u) * 4u; // 0,4,..,28
    const uint b_r = tid >> 2;        // 0..31
    const uint b_q = (tid & 3u) * 8u; // 0,8,16,24 (8 elems = 2 packed_char4/thread!)
    const uint gm_a = m0 + a_r;
    const uint gn_b = n0 + b_r;
    const uint nb = p.K >> 5;
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(W);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (gm_a < p.M) {
            float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(gm_a) * p.in_stride + p.in_offset + k0 + a_c);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c) = half4(xv);
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 40u + b_q;
        if (gn_b < p.N) {
            device const BlockQ8_0 &blk = W_blk[ulong(gn_b) * nb + (k0 >> 5)];
            half d = blk.d;
            packed_char4 q0 = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_q);
            packed_char4 q1 = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_q + 4u);
            *reinterpret_cast<threadgroup half4 *>(bd + 0u) = half4(q0) * d;
            *reinterpret_cast<threadgroup half4 *>(bd + 4u) = half4(q1) * d;
        } else {
            *reinterpret_cast<threadgroup half4 *>(bd + 0u) = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(bd + 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, A_tile + sg_m * 40u + ks, 40u);
            simdgroup_load(b0, B_tile + (sg_n + 0u) * 40u + ks, 40u, ulong2(0u, 0u), true);
            simdgroup_load(b1, B_tile + (sg_n + 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a0, b1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    simdgroup_store(acc0, C_tile + sg_m * 32u + sg_n + 0u, 32u);
    simdgroup_store(acc1, C_tile + sg_m * 32u + sg_n + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads store 16 x 32 = 512 floats (1 float4/thread!)
    const uint c_r = tid >> 3;
    const uint c_c = (tid & 7u) * 4u;
    const uint gm_c = m0 + c_r;
    if (gm_c < p.M) {
        ulong row_base = ulong(gm_c) * p.row_stride + p.col_offset + n0 + c_c;
        threadgroup const float *src = C_tile + c_r * 32u + c_c;
        if (n0 + c_c + 4u <= p.N) {
            float4 v = *reinterpret_cast<threadgroup const float4 *>(src);
            device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base);
            if (p.add_to_out) *dst += v; else *dst = v;
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                if (n0 + c_c + i < p.N) {
                    float v = src[i];
                    if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                }
            }
        }
    }
}

// Ultra-fast BM=8, BN=32, BK=64 Hardware FP16 MMA for Batched Decode (B=4) & DFlash2 (M=8)!
// SMEM = ONLY 5.7 KB (A[8][72]=1152B + B[32][72]=4608B) -> 4-5 TGs/core MAX occupancy!
// 128 threads: 32 rows x 4 threads/row (16 elems/thread = 2 contiguous BlockQ8_0 = 68B/row!)
// 2x more TGs for N=2048 (64 TGs) & N=260/512 (9..16 TGs) -> eliminates 24-core wave tails!
// Grid: (ceil(N/32), 1, 1) TGs of 128 threads
kernel void gemm_q8_0_m8_mma(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id * 32u;
    if (n0 >= p.N) return;

    threadgroup uint smem[1440]; // 5760 B: A[8][72] (1152B) + B[32][72] (4608B); C[8][32] (1024B)
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (8u * 72u);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_n = sg * 8u;

    const uint a_r = tid >> 4;         // 0..7
    const uint a_c = (tid & 15u) * 4u; // 0, 4, .., 60
    const uint b_r = tid >> 2;         // 0..31 row
    const uint b_k = (tid >> 1) & 1u;  // 0 or 1 block within BK=64
    const uint b_h = tid & 1u;         // 0 or 1 half of BlockQ8_0 (16 elems)
    const uint gn_b = n0 + b_r;
    const uint nb = p.K >> 5;
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(W);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (a_r < p.M) {
            float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(a_r) * p.in_stride + p.in_offset + k0 + a_c);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(xv);
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 72u + b_k * 32u + b_h * 16u;
        if (gn_b < p.N) {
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

    // 128 threads store 8 x 32 = 256 floats (2 floats/thread!)
    if (tid < 64u) {
        const uint c_r = tid >> 3;        // 0..7
        const uint c_c = (tid & 7u) * 4u; // 0, 4, .., 28
        if (c_r < p.M) {
            ulong row_base = ulong(c_r) * p.row_stride + p.col_offset + n0 + c_c;
            threadgroup const float *src = C_tile + c_r * 32u + c_c;
            if (n0 + c_c + 4u <= p.N) {
                float4 v = *reinterpret_cast<threadgroup const float4 *>(src);
                device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base);
                if (p.add_to_out) *dst += v; else *dst = v;
            } else {
                for (uint i = 0u; i < 4u; ++i) {
                    if (n0 + c_c + i < p.N) {
                        float v = src[i];
                        if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                    }
                }
            }
        }
    }
}

// High-occupancy FP16 MMA Q8_0 GEMM for M=3..8, small N<=512, large K>=2048 (hc_down_inject N=260,K=8192 & moe_shared N=512,K=2048)
// BM=8, BN=16, BK=128, 128 threads (2x2 sg grid: 2 sgs split N=16, 2 sgs split K=128!) -> 17..32 TGs across 24 cores!
kernel void gemm_q8_0_m8_mma_bn16(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id * 16u;
    if (n0 >= p.N) return;

    // SMEM: A[8][136] (2176B) + B[16][136] (4352B) = 6528B! Overlaid with C_part[2][8][16] (1024B)
    threadgroup uint smem[1664];
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (8u * 136u);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_n = (sg & 1u) * 8u;   // 0 or 8
    const uint sg_k = (sg >> 1) * 64u;  // 0 or 64

    // A load: 128 threads -> 8 rows x 16 thr/row (8 elems = 2 float4/thread!)
    const uint a_r = tid >> 4;          // 0..7
    const uint a_c = (tid & 15u) * 8u;  // 0, 8, .., 120
    // B load: 128 threads -> 16 rows x 4 blocks x 2 halves (16 elems/thread!)
    const uint b_r = tid >> 3;          // 0..15
    const uint b_k = (tid >> 1) & 3u;   // 0..3 block within BK=128
    const uint b_h = tid & 1u;          // 0 or 1 half of BlockQ8_0 (16 elems)
    const uint gn_b = n0 + b_r;
    const uint nb = p.K >> 5;
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(W);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        if (a_r < p.M) {
            device const float *xp = X + ulong(a_r) * p.in_stride + p.in_offset + k0 + a_c;
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 136u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 136u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 136u + a_c)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 136u + a_c + 4u) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 136u + b_k * 32u + b_h * 16u;
        if (gn_b < p.N) {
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
            simdgroup_load(a0, A_tile + sg_k + ks, 136u);
            simdgroup_load(b0, B_tile + sg_n * 136u + sg_k + ks, 136u, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(acc, a0, b0, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C0 = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *C1 = C0 + (8u * 16u);
    simdgroup_store(acc, ((sg >> 1) == 0u ? C0 : C1) + sg_n, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const uint c_r = tid >> 2;        // 0..7
        const uint c_c = (tid & 3u) * 4u; // 0, 4, 8, 12
        if (c_r < p.M) {
            ulong row_base = ulong(c_r) * p.row_stride + p.col_offset + n0 + c_c;
            float4 v = *reinterpret_cast<threadgroup const float4 *>(C0 + c_r * 16u + c_c)
                     + *reinterpret_cast<threadgroup const float4 *>(C1 + c_r * 16u + c_c);
            if (n0 + c_c + 4u <= p.N) {
                device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base);
                if (p.add_to_out) *dst += v; else *dst = v;
            } else {
                float arr[4] = {v.x, v.y, v.z, v.w};
                for (uint i = 0u; i < 4u; ++i) {
                    if (n0 + c_c + i < p.N) {
                        if (p.add_to_out) Y[row_base + i] += arr[i]; else Y[row_base + i] = arr[i];
                    }
                }
            }
        }
    }
}
DEFINE_GEMM_TILED(gemm_q4_k_tiled,   Q4_GGML_Q4_K)
DEFINE_GEMM_TILED(gemm_q5_k_tiled,   Q4_GGML_Q5_K)
DEFINE_GEMM_TILED(gemm_q6_k_tiled,   Q4_GGML_Q6_K)
DEFINE_GEMM_TILED(gemm_iq4_xs_tiled, Q4_GGML_IQ4_XS)
DEFINE_GEMM_TILED(gemm_bf16_tiled,   Q4_GGML_BF16)
DEFINE_GEMM_TILED(gemm_f32_tiled,    Q4_GGML_F32)

// ----------------------------------------------------------------------------
// 9. Q5_K Token Embedding Lookup -> 4-stream FP32 HyperConnection Init
// ----------------------------------------------------------------------------
kernel void embed_q5_k_hc_init(
    device const uchar *emb_w [[buffer(0)]],
    device const uint32_t *token_ids [[buffer(1)]],
    device float *streams [[buffer(2)]],
    constant uint32_t &M [[buffer(3)]],
    constant uint32_t &hidden [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = tg_id.x;
    const uint blk_idx = tg_id.y;
    if (row >= M) return;

    const uint tok = token_ids[row];
    const uint nb = hidden / 256u;
    device const BlockQ5_K &blk = reinterpret_cast<device const BlockQ5_K *>(emb_w)[ulong(tok) * nb + blk_idx];

    uint chunk = tid >> 6;
    uint sub = (tid >> 5) & 1u;
    uint l = tid & 31u;
    uchar sc, mn;
    q4_get_scale_min_k4(chunk * 2u + sub, blk.scales, sc, mn);
    uchar qb = blk.qs[chunk * 32u + l];
    uchar h = ((blk.qh[l] >> (chunk * 2u + sub)) & 1u) << 4;
    uchar q5 = (sub ? (qb >> 4) : (qb & 0x0Fu)) | h;
    float val = fma(float(blk.d) * float(sc), float(q5), -float(blk.dmin) * float(mn));

    uint d = blk_idx * 256u + tid;
    ulong base = ulong(row) * (Q4_HC_STREAMS * hidden) + d;
    #pragma unroll
    for (uint s = 0u; s < Q4_HC_STREAMS; ++s) {
        streams[base + s * hidden] = val;
    }
}

kernel void embed_q5_k_f32(
    device const uchar *emb_w [[buffer(0)]],
    device const uint32_t *token_ids [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint32_t &M [[buffer(3)]],
    constant uint32_t &hidden [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = tg_id.x;
    const uint blk_idx = tg_id.y;
    if (row >= M) return;

    const uint tok = token_ids[row];
    const uint nb = hidden / 256u;
    device const BlockQ5_K &blk = reinterpret_cast<device const BlockQ5_K *>(emb_w)[ulong(tok) * nb + blk_idx];

    uint chunk = tid >> 6;
    uint sub = (tid >> 5) & 1u;
    uint l = tid & 31u;
    uchar sc, mn;
    q4_get_scale_min_k4(chunk * 2u + sub, blk.scales, sc, mn);
    uchar qb = blk.qs[chunk * 32u + l];
    uchar h = ((blk.qh[l] >> (chunk * 2u + sub)) & 1u) << 4;
    uchar q5 = (sub ? (qb >> 4) : (qb & 0x0Fu)) | h;
    float val = fma(float(blk.d) * float(sc), float(q5), -float(blk.dmin) * float(mn));

    out[ulong(row) * hidden + blk_idx * 256u + tid] = val;
}

// Q8_0 Token Embedding Lookup (Spellbreaker v2) -> 4-stream HC init / dense FP32
kernel void embed_q8_0_hc_init(
    device const uchar *emb_w [[buffer(0)]],
    device const uint32_t *token_ids [[buffer(1)]],
    device float *streams [[buffer(2)]],
    constant uint32_t &M [[buffer(3)]],
    constant uint32_t &hidden [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = tg_id.x;
    const uint blk_idx = tg_id.y;
    if (row >= M) return;

    const uint tok = token_ids[row];
    const uint nb = hidden / 32u;
    const uint q8_blk = blk_idx * 8u + (tid >> 5);
    const uint l = tid & 31u;
    device const BlockQ8_0 &blk = reinterpret_cast<device const BlockQ8_0 *>(emb_w)[ulong(tok) * nb + q8_blk];
    float val = float(blk.d) * float(blk.qs[l]);

    uint d = blk_idx * 256u + tid;
    ulong base = ulong(row) * (Q4_HC_STREAMS * hidden) + d;
    #pragma unroll
    for (uint s = 0u; s < Q4_HC_STREAMS; ++s) {
        streams[base + s * hidden] = val;
    }
}

kernel void embed_q8_0_f32(
    device const uchar *emb_w [[buffer(0)]],
    device const uint32_t *token_ids [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint32_t &M [[buffer(3)]],
    constant uint32_t &hidden [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = tg_id.x;
    const uint blk_idx = tg_id.y;
    if (row >= M) return;

    const uint tok = token_ids[row];
    const uint nb = hidden / 32u;
    const uint q8_blk = blk_idx * 8u + (tid >> 5);
    const uint l = tid & 31u;
    device const BlockQ8_0 &blk = reinterpret_cast<device const BlockQ8_0 *>(emb_w)[ulong(tok) * nb + q8_blk];
    float val = float(blk.d) * float(blk.qs[l]);

    out[ulong(row) * hidden + blk_idx * 256u + tid] = val;
}

// ----------------------------------------------------------------------------
// 10. Ultra-Fast Template-Specialized Q6_K LM Head (2048 -> 248320) + Argmax!
//     Zero stack spills, vectorized packed_uchar4 + float4, 2 rows/sg/iter,
//     threadgroup-staged X for M=1..2! Target <= 1.2 ms for M=1!
// ----------------------------------------------------------------------------
template <uint M_T>
inline void lm_head_q6_k_impl(
    device const uchar *W,
    device const float *X,
    device float *logits_opt,
    device Q4ArgmaxPair *partials,
    constant Q4MatmulParams &p,
    threadgroup float *x_sh,
    threadgroup float *sg_v,
    threadgroup uint *sg_i,
    uint tg_id,
    uint num_tgs,
    uint lane,
    uint sg,
    uint tid
) {
    const uint base_row = tg_id * 64u + sg * 16u;
    const uint nb = p.K / 256u; // 8
    if (M_T <= 2u) {
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            device const float4 *xs = reinterpret_cast<device const float4 *>(X + ulong(rm) * p.in_stride + p.in_offset);
            threadgroup float4 *xd = reinterpret_cast<threadgroup float4 *>(x_sh + m * 2048u);
            #pragma unroll
            for (uint i = tid; i < 512u; i += 128u) xd[i] = xs[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float best_v[M_T];
    uint best_i[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) {
        best_v[m] = -INFINITY;
        best_i[m] = 0u;
    }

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

    for (uint r = 0u; r < 16u; r += 2u) {
        uint row0 = base_row + r;
        if (row0 >= p.N) break;
        uint row1 = row0 + 1u;
        bool has1 = (row1 < p.N);

        device const BlockQ6_K *w0 = reinterpret_cast<device const BlockQ6_K *>(W) + ulong(row0) * nb;
        device const BlockQ6_K *w1 = has1 ? (w0 + nb) : w0;

        float acc0[M_T];
        float acc1[M_T];
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        for (uint b = 0u; b < nb; ++b) {
            device const BlockQ6_K &b0 = w0[b];
            float d0 = float(b0.d);
            uchar4 ql0 = uchar4(*reinterpret_cast<device const packed_uchar4 *>(b0.ql + ql_off));
            uchar4 qh0 = uchar4(*reinterpret_cast<device const packed_uchar4 *>(b0.qh + qh_off));
            float4 w0a = float4(int4((ql0 & 0x0Fu) | (((qh0 >> sh_a) & 3u) << 4)) - 32) * (d0 * float(b0.scales[sc_a_idx]));
            float4 w0b = float4(int4((ql0 >> 4)    | (((qh0 >> sh_b) & 3u) << 4)) - 32) * (d0 * float(b0.scales[sc_b_idx]));

            float4 w1a = float4(0.0f), w1b = float4(0.0f);
            if (has1) {
                device const BlockQ6_K &b1 = w1[b];
                float d1 = float(b1.d);
                uchar4 ql1 = uchar4(*reinterpret_cast<device const packed_uchar4 *>(b1.ql + ql_off));
                uchar4 qh1 = uchar4(*reinterpret_cast<device const packed_uchar4 *>(b1.qh + qh_off));
                w1a = float4(int4((ql1 & 0x0Fu) | (((qh1 >> sh_a) & 3u) << 4)) - 32) * (d1 * float(b1.scales[sc_a_idx]));
                w1b = float4(int4((ql1 >> 4)    | (((qh1 >> sh_b) & 3u) << 4)) - 32) * (d1 * float(b1.scales[sc_b_idx]));
            }

            uint c_a = b * 256u + n * 128u + ip * 32u + l;
            #pragma unroll
            for (uint m = 0u; m < M_T; ++m) {
                float4 xa, xbb;
                if (M_T <= 2u) {
                    xa  = *reinterpret_cast<threadgroup const float4 *>(x_sh + m * 2048u + c_a);
                    xbb = *reinterpret_cast<threadgroup const float4 *>(x_sh + m * 2048u + c_a + 64u);
                } else {
                    uint rm = min(m, p.M - 1u);
                    ulong xb = ulong(rm) * p.in_stride + p.in_offset + c_a;
                    xa  = *reinterpret_cast<device const float4 *>(X + xb);
                    xbb = *reinterpret_cast<device const float4 *>(X + xb + 64u);
                }
                acc0[m] += q4_dot4(w0a, xa) + q4_dot4(w0b, xbb);
                if (has1) acc1[m] += q4_dot4(w1a, xa) + q4_dot4(w1b, xbb);
            }
        }

        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            float l0 = simd_sum(acc0[m]);
            float l1 = has1 ? simd_sum(acc1[m]) : -INFINITY;
            if (lane == 0u && m < p.M) {
                if (p.add_to_out) {
                    logits_opt[ulong(m) * p.row_stride + row0] = l0;
                    if (has1) logits_opt[ulong(m) * p.row_stride + row1] = l1;
                }
                if (l0 > best_v[m] || (l0 == best_v[m] && row0 < best_i[m])) {
                    best_v[m] = l0; best_i[m] = row0;
                }
                if (has1 && (l1 > best_v[m] || (l1 == best_v[m] && row1 < best_i[m]))) {
                    best_v[m] = l1; best_i[m] = row1;
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            sg_v[sg * M_T + m] = best_v[m];
            sg_i[sg * M_T + m] = best_i[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M_T && tid < p.M) {
        uint m = tid;
        float bv = sg_v[m];
        uint bi = sg_i[m];
        #pragma unroll
        for (uint s = 1u; s < 4u; ++s) {
            float v = sg_v[s * M_T + m];
            uint idx = sg_i[s * M_T + m];
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        }
        partials[ulong(m) * num_tgs + tg_id] = Q4ArgmaxPair{bv, bi};
    }
}

#define DEFINE_LM_HEAD(M_VAL, XSH) kernel void lm_head_q6_k_m##M_VAL(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *logits_opt [[buffer(2)]], device Q4ArgmaxPair *partials [[buffer(3)]], constant Q4MatmulParams &p [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) { threadgroup float x_sh[XSH]; threadgroup float sg_v[4 * M_VAL]; threadgroup uint sg_i[4 * M_VAL]; lm_head_q6_k_impl<M_VAL##u>(W, X, logits_opt, partials, p, x_sh, sg_v, sg_i, tg_id, num_tgs, lane, sg, tid); }

DEFINE_LM_HEAD(1, 2048)
DEFINE_LM_HEAD(2, 4096)
DEFINE_LM_HEAD(4, 4)
DEFINE_LM_HEAD(8, 4)

// ----------------------------------------------------------------------------
// 10b. Ultra-Fast Template-Specialized Q8_0 LM Head (2048 -> 248320) + Argmax!
//      4 lanes/block = 8 contiguous BlockQ8_0 (272 B) per sg iter, packed_char4,
//      TG-staged X for M<=2, 2 rows/sg for M<=4, 1 row/sg for M=8 (zero spills!).
// ----------------------------------------------------------------------------
template <uint M_T>
inline void lm_head_q8_0_impl(
    device const uchar *W,
    device const float *X,
    device float *logits_opt,
    device Q4ArgmaxPair *partials,
    constant Q4MatmulParams &p,
    threadgroup float *x_sh,
    threadgroup float *sg_v,
    threadgroup uint *sg_i,
    uint tg_id,
    uint num_tgs,
    uint lane,
    uint sg,
    uint tid
) {
    const uint base_row = tg_id * 64u + sg * 16u;
    const uint nb = p.K / 32u; // 64
    if (M_T <= 2u) {
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            device const float4 *xs = reinterpret_cast<device const float4 *>(X + ulong(rm) * p.in_stride + p.in_offset);
            threadgroup float4 *xd = reinterpret_cast<threadgroup float4 *>(x_sh + m * 2048u);
            #pragma unroll
            for (uint i = tid; i < 512u; i += 128u) xd[i] = xs[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Keep per-sg running argmax in TG SRAM (only lane 0 touches it -> frees 16 regs/thread for M=8!)
    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            sg_v[sg * M_T + m] = -INFINITY;
            sg_i[sg * M_T + m] = 0u;
        }
    }

    if (M_T <= 4u) {
        const uint g = lane >> 2;         // 0..7 (8 blocks/iter!)
        const uint l = (lane & 3u) * 8u;  // 0, 8, 16, 24
        for (uint r = 0u; r < 16u; r += 2u) {
            uint row0 = base_row + r;
            if (row0 >= p.N) break;
            uint row1 = row0 + 1u;
            bool has1 = (row1 < p.N);

            device const BlockQ8_0 *w0 = reinterpret_cast<device const BlockQ8_0 *>(W) + ulong(row0) * nb;
            device const BlockQ8_0 *w1 = has1 ? (w0 + nb) : w0;

            float acc0[M_T];
            float acc1[M_T];
            #pragma unroll
            for (uint m = 0u; m < M_T; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

            for (uint b = g; b < nb; b += 8u) {
                float d0 = float(w0[b].d);
                float4 q0a = float4(*reinterpret_cast<device const packed_char4 *>(w0[b].qs + l));
                float4 q0b = float4(*reinterpret_cast<device const packed_char4 *>(w0[b].qs + l + 4u));

                float d1 = 0.0f;
                float4 q1a = float4(0.0f), q1b = float4(0.0f);
                if (has1) {
                    d1 = float(w1[b].d);
                    q1a = float4(*reinterpret_cast<device const packed_char4 *>(w1[b].qs + l));
                    q1b = float4(*reinterpret_cast<device const packed_char4 *>(w1[b].qs + l + 4u));
                }

                uint col = b * 32u + l;
                #pragma unroll
                for (uint m = 0u; m < M_T; ++m) {
                    float4 xa, xb;
                    if (M_T <= 2u) {
                        xa = *reinterpret_cast<threadgroup const float4 *>(x_sh + m * 2048u + col);
                        xb = *reinterpret_cast<threadgroup const float4 *>(x_sh + m * 2048u + col + 4u);
                    } else {
                        uint rm = min(m, p.M - 1u);
                        ulong xb_off = ulong(rm) * p.in_stride + p.in_offset + col;
                        xa = *reinterpret_cast<device const float4 *>(X + xb_off);
                        xb = *reinterpret_cast<device const float4 *>(X + xb_off + 4u);
                    }
                    acc0[m] = fma(d0, q4_dot4(q0a, xa) + q4_dot4(q0b, xb), acc0[m]);
                    if (has1) acc1[m] = fma(d1, q4_dot4(q1a, xa) + q4_dot4(q1b, xb), acc1[m]);
                }
            }

            #pragma unroll
            for (uint m = 0u; m < M_T; ++m) {
                float l0 = simd_sum(acc0[m]);
                float l1 = has1 ? simd_sum(acc1[m]) : -INFINITY;
                if (lane == 0u && m < p.M) {
                    if (p.add_to_out) {
                        logits_opt[ulong(m) * p.row_stride + row0] = l0;
                        if (has1) logits_opt[ulong(m) * p.row_stride + row1] = l1;
                    }
                    uint slot = sg * M_T + m;
                    float bv = sg_v[slot];
                    uint bi = sg_i[slot];
                    if (l0 > bv || (l0 == bv && row0 < bi)) { bv = l0; bi = row0; }
                    if (has1 && (l1 > bv || (l1 == bv && row1 < bi))) { bv = l1; bi = row1; }
                    sg_v[slot] = bv;
                    sg_i[slot] = bi;
                }
            }
        }
    } else {
        // M_T == 8: 1 row/sg/iter, 8 lanes/block (ONLY ~18 regs total -> ZERO register spills!)
        const uint g = lane >> 3;         // 0..3
        const uint l = (lane & 7u) * 4u;  // 0, 4, .., 28
        for (uint r = 0u; r < 16u; ++r) {
            uint row0 = base_row + r;
            if (row0 >= p.N) break;
            device const BlockQ8_0 *w0 = reinterpret_cast<device const BlockQ8_0 *>(W) + ulong(row0) * nb;

            float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint b = g; b < nb; b += 4u) {
                float4 f0 = float4(*reinterpret_cast<device const packed_char4 *>(w0[b].qs + l)) * float(w0[b].d);
                uint col = b * 32u + l;
                #pragma unroll
                for (uint m = 0u; m < 8u; ++m) {
                    uint rm = min(m, p.M - 1u);
                    float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(rm) * p.in_stride + p.in_offset + col);
                    acc0[m] += q4_dot4(f0, xv);
                }
            }

            #pragma unroll
            for (uint m = 0u; m < 8u; ++m) {
                float l0 = simd_sum(acc0[m]);
                if (lane == 0u && m < p.M) {
                    if (p.add_to_out) {
                        logits_opt[ulong(m) * p.row_stride + row0] = l0;
                    }
                    uint slot = sg * 8u + m;
                    float bv = sg_v[slot];
                    uint bi = sg_i[slot];
                    if (l0 > bv || (l0 == bv && row0 < bi)) {
                        sg_v[slot] = l0;
                        sg_i[slot] = row0;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M_T && tid < p.M) {
        uint m = tid;
        float bv = sg_v[m];
        uint bi = sg_i[m];
        #pragma unroll
        for (uint s = 1u; s < 4u; ++s) {
            float v = sg_v[s * M_T + m];
            uint idx = sg_i[s * M_T + m];
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        }
        partials[ulong(m) * num_tgs + tg_id] = Q4ArgmaxPair{bv, bi};
    }
}

#define DEFINE_LM_HEAD_Q8(M_VAL, XSH) kernel void lm_head_q8_0_m##M_VAL(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]], device float *logits_opt [[buffer(2)]], device Q4ArgmaxPair *partials [[buffer(3)]], constant Q4MatmulParams &p [[buffer(4)]], uint tg_id [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) { threadgroup float x_sh[XSH]; threadgroup float sg_v[4 * M_VAL]; threadgroup uint sg_i[4 * M_VAL]; lm_head_q8_0_impl<M_VAL##u>(W, X, logits_opt, partials, p, x_sh, sg_v, sg_i, tg_id, num_tgs, lane, sg, tid); }

DEFINE_LM_HEAD_Q8(1, 2048)
DEFINE_LM_HEAD_Q8(2, 4096)
DEFINE_LM_HEAD_Q8(4, 4)
DEFINE_LM_HEAD_Q8(8, 4)

// Hardware FP16 MMA LM Head (BM=8, BN=64, BK=64) + Fused Argmax for M=3..8!
// Hits full 300+ GB/s DRAM bandwidth (~1.9-2.4ms instead of 14ms!)
// Grid: (ceil(vocab/64), 1, 1) TGs of 128 threads
kernel void lm_head_q8_0_mma_m8(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *logits_opt [[buffer(2)]],
    device Q4ArgmaxPair *partials [[buffer(3)]],
    constant Q4MatmulParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n0 = tg_id * 64u;
    if (n0 >= p.N) return;

    threadgroup uint smem[2592]; // 10368 B: A[8][72] + B[64][72]; epilogue C[8][64] (2048B)
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (8u * 72u);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_n = sg * 16u;

    const uint a_r = tid >> 4;
    const uint a_c = (tid & 15u) * 4u;
    const uint b_r = tid >> 1;
    const uint b_k = tid & 1u;
    const uint gn_b = n0 + b_r;
    const uint nb = p.K >> 5;
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(W);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (a_r < p.M) {
            float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(a_r) * p.in_stride + p.in_offset + k0 + a_c);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(xv);
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 72u + b_k * 32u;
        if (gn_b < p.N) {
            device const BlockQ8_0 &blk = W_blk[ulong(gn_b) * nb + (k0 >> 5) + b_k];
            half d = blk.d;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                packed_char4 q = *reinterpret_cast<device const packed_char4 *>(blk.qs + i * 4u);
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(q) * d;
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, A_tile + ks, 72u);
            simdgroup_load(b0, B_tile + (sg_n + 0u) * 72u + ks, 72u, ulong2(0u, 0u), true);
            simdgroup_load(b1, B_tile + (sg_n + 8u) * 72u + ks, 72u, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a0, b1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    simdgroup_store(acc0, C_tile + sg_n, 64u);
    simdgroup_store(acc1, C_tile + sg_n + 8u, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Optional full logits write (when temperature > 0)
    if (p.add_to_out) {
        const uint c_r = tid >> 4;
        const uint c_c = (tid & 15u) * 4u;
        if (c_r < p.M) {
            for (uint i = 0u; i < 4u; ++i) {
                uint col = n0 + c_c + i;
                if (col < p.N) logits_opt[ulong(c_r) * p.row_stride + col] = C_tile[c_r * 64u + c_c + i];
            }
        }
    }

    // Fast 16-lane-per-row argmax over 64 cols (4 sgs handle rows 0..7 in 2 passes of 4!)
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint m = pass * 4u + sg;
        if (m >= p.M) continue;
        float v0 = (n0 + lane < p.N) ? C_tile[m * 64u + lane] : -INFINITY;
        float v1 = (n0 + lane + 32u < p.N) ? C_tile[m * 64u + lane + 32u] : -INFINITY;
        float bv = (v1 > v0) ? v1 : v0;
        uint  bi = (v1 > v0) ? (n0 + lane + 32u) : (n0 + lane);
        float smax = simd_max(bv);
        uint cand = (bv == smax) ? bi : 0xFFFFFFFFu;
        uint sidx = simd_min(cand);
        if (lane == 0u) {
            partials[ulong(m) * num_tgs + tg_id] = Q4ArgmaxPair{smax, sidx};
        }
    }
}

// Stage 2: Final GPU argmax reduction over partials [M, num_partials] -> out [M]
kernel void lm_head_argmax_finalize(
    device const Q4ArgmaxPair *partials [[buffer(0)]],
    device Q4ArgmaxPair *out [[buffer(1)]],
    constant uint32_t &M [[buffer(2)]],
    constant uint32_t &num_partials [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= M) return;
    device const Q4ArgmaxPair *src = partials + ulong(row) * num_partials;

    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < num_partials; i += 256u) {
        Q4ArgmaxPair pr = src[i];
        if (pr.val > bv || (pr.val == bv && pr.idx < bi)) {
            bv = pr.val;
            bi = pr.idx;
        }
    }

    float s_max = simd_max(bv);
    uint cand = (bv == s_max) ? bi : 0xFFFFFFFFu;
    uint s_idx = simd_min(cand);

    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    if (lane == 0u) {
        tg_v[sg] = s_max;
        tg_i[sg] = s_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = tg_v[0];
        uint fi = tg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > fv || (tg_v[s] == fv && tg_i[s] < fi)) {
                fv = tg_v[s];
                fi = tg_i[s];
            }
        }
        out[row] = Q4ArgmaxPair{fv, fi};
    }
}

// ----------------------------------------------------------------------------
// Exact top-64 of each logits row, best first (higher logit, then lower token id).
//
// One pass over the vocabulary finds the best logit of every 64-token block. The top 64 tokens
// can only be in the 64 best blocks: any other block is beaten by 64 blocks, each holding a token
// that beats all of its own. So the second kernel picks 64 of <= 4096 blocks, then 64 of the
// 64 * 64 tokens in them, one threadgroup per row.
//
// Logits are compared as order-preserving integers, because this file is built with -ffast-math
// and must still treat -0 as equal to +0, rank -inf below every finite logit and skip NaN.
// ----------------------------------------------------------------------------
constant uint kTopkNone = 0u; // key of NaN and of missing tokens: never selected

inline uint q4_topk_key(uint bits) {
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return kTopkNone;
    if (bits == 0x80000000u) bits = 0u;
    return (bits >> 31) ? ~bits : (bits | 0x80000000u);
}

// Grid: (ceil(blocks / 256), M, 1) TGs of 256 threads, one block per thread.
kernel void logits_topk_blocks(
    device const uint *logits [[buffer(0)]],
    device uint *block_keys [[buffer(1)]],      // [M, Q4_TOPK_MAX_BLOCKS]
    constant uint32_t &vocab [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint first = gid.x * Q4_TOPK_BLOCK;
    if (first >= vocab) return;
    device const uint *src = logits + ulong(gid.y) * vocab + first;
    const uint n = min(vocab - first, Q4_TOPK_BLOCK);
    uint best = kTopkNone;
    if (n == Q4_TOPK_BLOCK) {
        uint4 b4 = uint4(kTopkNone);
        for (uint i = 0u; i < Q4_TOPK_BLOCK; i += 4u) {
            const uint4 v = uint4(*reinterpret_cast<device const packed_uint4 *>(src + i));
            b4 = max(b4, uint4(q4_topk_key(v.x), q4_topk_key(v.y), q4_topk_key(v.z), q4_topk_key(v.w)));
        }
        best = max(max(b4.x, b4.y), max(b4.z, b4.w));
    } else {
        for (uint i = 0u; i < n; ++i) best = max(best, q4_topk_key(src[i]));
    }
    block_keys[ulong(gid.y) * Q4_TOPK_MAX_BLOCKS + gid.x] = best;
}

// Selects the 64 best of 4096 keys, ties to the lower position. Thread tid holds positions
// tid * 16 .. tid * 16 + 15 in k. Writes the chosen positions to sel in ascending order and
// returns how many there are (fewer than 64 only when fewer keys are valid).
inline uint q4_select64(
    thread const uint4 (&k)[4],
    threadgroup uint *sel,                      // [64]
    threadgroup uint3 (&cnt)[2][8],
    threadgroup uint (&sums)[2][8],
    uint lane, uint sg
) {
    // Find the 64th best key, two bits per round: the largest t with at least 64 keys >= t.
    // The two halves of cnt alternate so that one barrier per round is enough.
    uint t = 0u;
    for (uint round = 0u; round < 16u; ++round) {
        const uint shift = 30u - 2u * round;
        const uint3 cand = uint3(t) + (uint3(1u, 2u, 3u) << shift);
        uint3 c = uint3(0u);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            c += uint3(k[i].x >= cand) + uint3(k[i].y >= cand) + uint3(k[i].z >= cand) + uint3(k[i].w >= cand);
        }
        c = simd_sum(c);
        if (lane == 0u) cnt[round & 1u][sg] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint3 total = uint3(0u);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) total += cnt[round & 1u][s];
        t = (total.z >= 64u) ? cand.z : (total.y >= 64u) ? cand.y : (total.x >= 64u) ? cand.x : t;
    }
    t = max(t, kTopkNone + 1u);

    // Keys above t are all in. Keys equal to t fill the remaining places in position order.
    uint n_gt = 0u, n_eq = 0u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint4 gt = uint4(k[i] > t), eq = uint4(k[i] == t);
        n_gt += gt.x + gt.y + gt.z + gt.w;
        n_eq += eq.x + eq.y + eq.z + eq.w;
    }
    const uint sg_gt = simd_sum(n_gt), sg_eq = simd_sum(n_eq);
    uint gt_before = simd_prefix_exclusive_sum(n_gt), eq_before = simd_prefix_exclusive_sum(n_eq);
    if (lane == 0u) { sums[0][sg] = sg_gt; sums[1][sg] = sg_eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint all_gt = 0u, all_eq = 0u;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg) { gt_before += sums[0][s]; eq_before += sums[1][s]; }
        all_gt += sums[0][s];
        all_eq += sums[1][s];
    }
    const uint eq_take = min(all_eq, 64u - all_gt);
    const uint base = (sg * 32u + lane) * 16u;
    for (uint i = 0u; i < 16u; ++i) {
        const uint key = k[i >> 2][i & 3u];
        if (key > t) {
            sel[gt_before + min(eq_before, eq_take)] = base + i;
            ++gt_before;
        } else if (key == t) {
            if (eq_before < eq_take) sel[gt_before + eq_before] = base + i;
            ++eq_before;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return all_gt + eq_take;
}

// Grid: (M, 1, 1) TGs of 256 threads. Missing candidates are {-inf, 0xFFFFFFFF}.
kernel void logits_topk64(
    device const uint *logits [[buffer(0)]],
    device uint2 *out [[buffer(1)]],            // [M, 64] Q4TopKCandidate {logit bits, token id}
    constant uint32_t &M [[buffer(2)]],
    constant uint32_t &vocab [[buffer(3)]],
    device const uint *block_keys [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= M) return;
    device const uint *src = logits + ulong(row) * vocab;
    device const uint *bk = block_keys + ulong(row) * Q4_TOPK_MAX_BLOCKS;
    device uint2 *dst = out + ulong(row) * 64u;

    threadgroup uint3 cnt[2][8];
    threadgroup uint sums[2][8];
    threadgroup uint blocks[64];
    threadgroup uint picks[64];
    threadgroup uint keys[64];

    const uint n_blocks = (vocab + Q4_TOPK_BLOCK - 1u) / Q4_TOPK_BLOCK;
    uint4 k[4];
    for (uint i = 0u; i < 16u; ++i) {
        const uint b = tid * 16u + i;
        k[i >> 2][i & 3u] = (b < n_blocks) ? bk[b] : kTopkNone;
    }
    const uint nb = q4_select64(k, blocks, cnt, sums, lane, sg);

    // Chosen blocks are in ascending order, so a lower position is still a lower token id.
    const uint slot = tid >> 2;
    const uint first = (slot < nb) ? blocks[slot] * Q4_TOPK_BLOCK + (tid & 3u) * 16u : vocab;
    for (uint i = 0u; i < 16u; ++i) {
        k[i >> 2][i & 3u] = (first + i < vocab) ? q4_topk_key(src[first + i]) : kTopkNone;
    }
    const uint n = q4_select64(k, picks, cnt, sums, lane, sg);

    // Rank the winners against each other; picks is already in ascending token order.
    const uint tok = (tid < n) ? blocks[picks[tid] >> 6] * Q4_TOPK_BLOCK + (picks[tid] & 63u) : 0xFFFFFFFFu;
    const uint bits = (tid < n) ? src[tok] : 0xFF800000u;
    if (tid < 64u) keys[tid] = (tid < n) ? q4_topk_key(bits) : kTopkNone;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 64u) return;
    const uint mine = keys[tid];
    uint rank = 0u;
    for (uint i = 0u; i < 64u; ++i) rank += uint(keys[i] > mine || (keys[i] == mine && i < tid));
    dst[rank] = uint2(bits, tok);
}

// ============================================================================
// 11. SWAR 2-Plane Q5_SOA32 (6.0 bpw) MatVec (M=1,2,4,8), M=3..8 MMA, & Prefill MMA
//     Plane 0: uint4 ql (16B/32) | Plane 1: uint2 meta ({uint qh, half2(d*sc, -dmin*mn)})
// ============================================================================
inline half q4_hdot4(half4 a, half4 b) {
    return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, a.w * b.w)));
}

template <uint M_T>
inline void matvec_q5_soa32_impl(
    device const uint4 *W_ql,
    device const uint2 *W_mt,
    device const float *X,
    device float *Y,
    constant Q4MatmulParams &p,
    threadgroup half  *x_sh,
    threadgroup float *x_sum,
    uint tg_id,
    uint tid,
    uint lane,
    uint sg
) {
    const uint nsb = p.K >> 5;
    if (M_T == 1u && p.K == 2048u) {
        // Fast path: 16 rows/TG (4 rows/sg), conflict-free half x_sh[64*34] (4.3 KB) + precomputed x_sum[64]!
        const uint row0 = tg_id * 16u + sg * 4u;
        if (row0 >= p.N) return;
        device const float *xr = X + p.in_offset;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint f4 = i * 128u + tid;
            *reinterpret_cast<threadgroup half4 *>(x_sh + (f4 >> 3) * 34u + (f4 & 7u) * 4u) =
                half4(*reinterpret_cast<device const float4 *>(xr + f4 * 4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            threadgroup const half *xp = x_sh + tid * 34u;
            float s = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                half4 v = *reinterpret_cast<threadgroup const half4 *>(xp + i * 4u);
                s += float(v.x + v.y) + float(v.z + v.w);
            }
            x_sum[tid] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 4u; ++r) {
            const uint row = row0 + r;
            if (row >= p.N) break;
            const ulong base = ulong(row) * 64u;
            float acc = 0.0f;
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint sb = pass * 32u + lane;
                const ulong idx = base + sb;
                const uint4 ql = W_ql[idx];
                const uint2 mt = W_mt[idx];
                const uint qh = mt.x;
                const half2 dm = as_type<half2>(mt.y);
                threadgroup const half *xp = x_sh + sb * 34u;
                half dq = 0.0h;
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    half4 xa = *reinterpret_cast<threadgroup const half4 *>(xp + w * 4u);
                    half4 xb = *reinterpret_cast<threadgroup const half4 *>(xp + 16u + w * 4u);
                    uint q = ql[w];
                    uint h0 = (qh >> (w * 4u)) & 0x0Fu;
                    uint h1 = (qh >> (16u + w * 4u)) & 0x0Fu;
                    uchar4 qa = as_type<uchar4>((q & 0x0F0F0F0Fu) | ((h0 * 0x02040810u) & 0x10101010u));
                    uchar4 qb = as_type<uchar4>(((q >> 4u) & 0x0F0F0F0Fu) | ((h1 * 0x02040810u) & 0x10101010u));
                    dq += q4_hdot4(half4(qa), xa) + q4_hdot4(half4(qb), xb);
                }
                acc = fma(float(dm.x), float(dq), fma(float(dm.y), x_sum[sb], acc));
            }
            float v = simd_sum(acc);
            if (lane == 0u) {
                ulong out_i = p.col_offset + row;
                if (p.add_to_out) Y[out_i] += v; else Y[out_i] = v;
            }
        }
        return;
    }

    // General M_T=2,4,8 path (8 rows/TG, 2 rows/sg)
    const uint row0 = tg_id * 8u + sg * 2u;
    if (row0 >= p.N) return;
    const bool has1 = (row0 + 1u < p.N);

    if (M_T == 2u && p.K == 2048u) {
        #pragma unroll
        for (uint m = 0u; m < 2u; ++m) {
            uint rm = min(m, p.M - 1u);
            device const float *xr = X + ulong(rm) * p.in_stride + p.in_offset;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                uint f4 = i * 128u + tid;
                *reinterpret_cast<threadgroup half4 *>(x_sh + (m * 64u + (f4 >> 3)) * 34u + (f4 & 7u) * 4u) =
                    half4(*reinterpret_cast<device const float4 *>(xr + f4 * 4u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint m = tid >> 6;
            uint sbi = tid & 63u;
            threadgroup const half *xp = x_sh + (m * 64u + sbi) * 34u;
            float s = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                half4 v = *reinterpret_cast<threadgroup const half4 *>(xp + i * 4u);
                s += float(v.x + v.y) + float(v.z + v.w);
            }
            x_sum[tid] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < 2u; ++r) {
        const uint row = row0 + r;
        if (row >= p.N) break;
        float acc[M_T];
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) acc[m] = 0.0f;

        for (uint sb = lane; sb < nsb; sb += 32u) {
            const ulong idx = ulong(row) * nsb + sb;
            const uint4 ql = W_ql[idx];
            const uint2 mt = W_mt[idx];
            const uint qh = mt.x;
            const half2 dm = as_type<half2>(mt.y);

            #pragma unroll
            for (uint m = 0u; m < M_T; ++m) {
                uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
                half dq = 0.0h;
                float sumx = (M_T == 2u && p.K == 2048u) ? x_sum[m * 64u + sb] : 0.0f;
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    half4 xa, xb;
                    if (M_T == 2u && p.K == 2048u) {
                        threadgroup const half *xp = x_sh + (m * 64u + sb) * 34u + w * 4u;
                        xa = *reinterpret_cast<threadgroup const half4 *>(xp);
                        xb = *reinterpret_cast<threadgroup const half4 *>(xp + 16u);
                    } else {
                        device const float *xp = X + ulong(rm) * p.in_stride + p.in_offset + sb * 32u + w * 4u;
                        float4 fa = *reinterpret_cast<device const float4 *>(xp);
                        float4 fb = *reinterpret_cast<device const float4 *>(xp + 16u);
                        sumx += q4_sum4(fa + fb);
                        xa = half4(fa);
                        xb = half4(fb);
                    }
                    uint q = ql[w];
                    uint h0 = (qh >> (w * 4u)) & 0x0Fu;
                    uint h1 = (qh >> (16u + w * 4u)) & 0x0Fu;
                    uchar4 qa = as_type<uchar4>((q & 0x0F0F0F0Fu) | ((h0 * 0x02040810u) & 0x10101010u));
                    uchar4 qb = as_type<uchar4>(((q >> 4u) & 0x0F0F0F0Fu) | ((h1 * 0x02040810u) & 0x10101010u));
                    dq += q4_hdot4(half4(qa), xa) + q4_hdot4(half4(qb), xb);
                }
                acc[m] = fma(float(dm.x), float(dq), fma(float(dm.y), sumx, acc[m]));
            }
        }

        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            float v = simd_sum(acc[m]);
            if (lane == 0u && m < p.M) {
                ulong out_i = ulong(m) * p.row_stride + p.col_offset + row;
                if (p.add_to_out) Y[out_i] += v; else Y[out_i] = v;
            }
        }
    }
    (void)has1;
}

#define DEFINE_Q5_SOA32_MATVEC(M_VAL, XSH, XSUM) \
kernel void matvec_q5_soa32_m##M_VAL( \
    device const uint4 *W_ql [[buffer(0)]], \
    device const uint2 *W_mt [[buffer(1)]], \
    device const float *X [[buffer(2)]], \
    device float *Y [[buffer(3)]], \
    constant Q4MatmulParams &p [[buffer(4)]], \
    uint tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]] \
) { \
    threadgroup half  x_sh[XSH]; \
    threadgroup float x_sum[XSUM]; \
    matvec_q5_soa32_impl<M_VAL##u>(W_ql, W_mt, X, Y, p, x_sh, x_sum, tg, tid, lane, sg); \
}

DEFINE_Q5_SOA32_MATVEC(1, 64 * 34, 64)
DEFINE_Q5_SOA32_MATVEC(2, 2 * 64 * 34, 128)
DEFINE_Q5_SOA32_MATVEC(4, 4, 4)
DEFINE_Q5_SOA32_MATVEC(8, 4, 4)

// Hardware FP16 MMA (BM=8, BN=32, BK=64) for 2-plane Q5_SOA32 on M=3..8
kernel void gemm_q5_soa32_m8_mma(
    device const uint4 *W_ql [[buffer(0)]],
    device const uint2 *W_mt [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant Q4MatmulParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id * 32u;
    if (n0 >= p.N) return;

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
    const uint nsb = p.K >> 5;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (a_r < p.M) {
            float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(a_r) * p.in_stride + p.in_offset + k0 + a_c);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(xv);
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 72u + b_k * 32u + b_h * 16u;
        if (gn_b < p.N) {
            const ulong idx = ulong(gn_b) * nsb + (k0 >> 5) + b_k;
            const uint4 ql = W_ql[idx];
            const uint2 mt = W_mt[idx];
            const uint qh_half = b_h ? (mt.x >> 16u) : mt.x;
            const half2 dm = as_type<half2>(mt.y);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint q = b_h ? ((ql[w] >> 4u) & 0x0F0F0F0Fu) : (ql[w] & 0x0F0F0F0Fu);
                uint hw = (qh_half >> (w * 4u)) & 0x0Fu;
                uchar4 q5 = as_type<uchar4>(q | ((hw * 0x02040810u) & 0x10101010u));
                *reinterpret_cast<threadgroup half4 *>(bd + w * 4u) = fma(half4(q5), dm.x, dm.y);
            }
        } else {
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) *reinterpret_cast<threadgroup half4 *>(bd + w * 4u) = half4(0.0h);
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
        if (c_r < p.M) {
            ulong row_base = ulong(c_r) * p.row_stride + p.col_offset + n0 + c_c;
            threadgroup const float *src = C_tile + c_r * 32u + c_c;
            if (n0 + c_c + 4u <= p.N) {
                float4 v = *reinterpret_cast<threadgroup const float4 *>(src);
                device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base);
                if (p.add_to_out) *dst += v; else *dst = v;
            } else {
                for (uint i = 0u; i < 4u; ++i) {
                    if (n0 + c_c + i < p.N) {
                        float v = src[i];
                        if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                    }
                }
            }
        }
    }
}

// Hardware FP16 MMA Prefill GEMM (BM=64, BN=64, BK=64, 256 threads) for 2-plane Q5_SOA32
// Zero redundant W_ql/W_mt loads (2 threads/sub-block -> 1 uint2 each, half the barriers, 2x MMA/barrier!)
kernel void gemm_q5_soa32_64x64(
    device const uint4 *W_ql [[buffer(0)]],
    device const uint2 *W_mt [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant Q4MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.y * 64u;
    const uint n0 = tg_id.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    // SMEM: A[64][72] (9216B) + B[64][72] (9216B) = 18432 B (< 32 KB)
    threadgroup uint smem[4608];
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (64u * 72u);

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;

    // A load: 256 threads -> 64 rows x 4 threads/row (16 elems = 4 float4/thread!)
    const uint a_r = tid >> 2;
    const uint a_c = (tid & 3u) * 16u;
    const uint gm_a = m0 + a_r;

    // B load: 256 threads -> 64 rows x 2 sub-blocks (b_sb=0,1) x 2 uint2 halves (b_w=0,1 -> 8 low + 8 high elems!)
    const uint b_r  = tid >> 2;
    const uint b_sb = (tid >> 1) & 1u;
    const uint b_w  = tid & 1u;        // 0: words 0,1 (elems 0..7 & 16..23); 1: words 2,3 (elems 8..15 & 24..31)
    const uint gn_b = n0 + b_r;
    const uint nsb  = p.K >> 5;
    device const uint2 *W_ql_u2 = reinterpret_cast<device const uint2 *>(W_ql);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (gm_a < p.M) {
            device const float *xp = X + ulong(gm_a) * p.in_stride + p.in_offset + k0 + a_c;
            threadgroup half *ad = A_tile + a_r * 72u + a_c;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                *reinterpret_cast<threadgroup half4 *>(ad + i * 4u) =
                    half4(*reinterpret_cast<device const float4 *>(xp + i * 4u));
            }
        } else {
            threadgroup half *ad = A_tile + a_r * 72u + a_c;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) *reinterpret_cast<threadgroup half4 *>(ad + i * 4u) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 72u + b_sb * 32u + b_w * 8u;
        if (gn_b < p.N) {
            const ulong idx = ulong(gn_b) * nsb + (k0 >> 5) + b_sb;
            const uint2 ql2 = W_ql_u2[idx * 2u + b_w];
            const uint2 mt  = W_mt[idx];
            const half2 dm  = as_type<half2>(mt.y);
            const uint qh_lo = mt.x >> (b_w * 8u);
            const uint qh_hi = mt.x >> (16u + b_w * 8u);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                uint w = ql2[i];
                uint hw0 = (qh_lo >> (i * 4u)) & 0x0Fu;
                uint hw1 = (qh_hi >> (i * 4u)) & 0x0Fu;
                uchar4 lo4 = as_type<uchar4>((w & 0x0F0F0F0Fu) | ((hw0 * 0x02040810u) & 0x10101010u));
                uchar4 hi4 = as_type<uchar4>(((w >> 4u) & 0x0F0F0F0Fu) | ((hw1 * 0x02040810u) & 0x10101010u));
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u)       = fma(half4(lo4), dm.x, dm.y);
                *reinterpret_cast<threadgroup half4 *>(bd + 16u + i * 4u) = fma(half4(hi4), dm.x, dm.y);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u)       = half4(0.0h);
                *reinterpret_cast<threadgroup half4 *>(bd + 16u + i * 4u) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, A_tile + (sg_m + 0u) * 72u + ks, 72u);
            simdgroup_load(a1, A_tile + (sg_m + 8u) * 72u + ks, 72u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, B_tile + (sg_n + j * 8u) * 72u + ks, 72u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc[0][j], a0, bj, acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], a1, bj, acc[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    const uint c_r = tid >> 3;
    const uint c_col0 = (tid & 7u) * 8u;
    #pragma unroll
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        if ((sg >> 2) == half_m) {
            uint loc_m = ((sg >> 1) & 1u) * 16u;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], C_tile + (loc_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gm_c = m0 + half_m * 32u + c_r;
        if (gm_c < p.M) {
            ulong row_base = ulong(gm_c) * p.row_stride + p.col_offset + n0 + c_col0;
            threadgroup const float *src = C_tile + c_r * 64u + c_col0;
            if (n0 + c_col0 + 8u <= p.N) {
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    float4 v = *reinterpret_cast<threadgroup const float4 *>(src + i * 4u);
                    device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base + i * 4u);
                    if (p.add_to_out) *dst += v; else *dst = v;
                }
            } else {
                for (uint i = 0u; i < 8u; ++i) {
                    if (n0 + c_col0 + i < p.N) {
                        float v = src[i];
                        if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                    }
                }
            }
        }
        if (half_m == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Hardware FP16 MMA Prefill GEMM (BM=32, BN=64, BK=32, 128 threads) for 2-plane Q5_SOA32 (8 < M < 64)
kernel void gemm_q5_soa32_tiled(
    device const uint4 *W_ql [[buffer(0)]],
    device const uint2 *W_mt [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant Q4MatmulParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.y * 32u;
    const uint n0 = tg_id.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup uint smem[32 * 64];
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (32u * 40u);

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint a_r = tid >> 2;
    const uint a_c = (tid & 3u) * 8u;
    const uint gm_a = m0 + a_r;
    const uint b_r = tid >> 1;
    const uint b_h = tid & 1u;
    const uint gn_b = n0 + b_r;
    const uint nsb = p.K >> 5;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (gm_a < p.M) {
            device const float *xp = X + ulong(gm_a) * p.in_stride + p.in_offset + k0 + a_c;
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 40u + b_h * 16u;
        if (gn_b < p.N) {
            const ulong idx = ulong(gn_b) * nsb + (k0 >> 5);
            const uint4 ql = W_ql[idx];
            const uint2 mt = W_mt[idx];
            const uint qh_half = b_h ? (mt.x >> 16u) : mt.x;
            const half2 dm = as_type<half2>(mt.y);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint q = b_h ? ((ql[w] >> 4u) & 0x0F0F0F0Fu) : (ql[w] & 0x0F0F0F0Fu);
                uint hw = (qh_half >> (w * 4u)) & 0x0Fu;
                uchar4 q5 = as_type<uchar4>(q | ((hw * 0x02040810u) & 0x10101010u));
                *reinterpret_cast<threadgroup half4 *>(bd + w * 4u) = fma(half4(q5), dm.x, dm.y);
            }
        } else {
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) *reinterpret_cast<threadgroup half4 *>(bd + w * 4u) = half4(0.0h);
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

    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], C_tile + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_r = tid >> 2;
    const uint c_col0 = (tid & 3u) * 16u;
    const uint gm_c = m0 + c_r;
    if (gm_c < p.M) {
        ulong row_base = ulong(gm_c) * p.row_stride + p.col_offset + n0 + c_col0;
        threadgroup const float *src = C_tile + c_r * 64u + c_col0;
        if (n0 + c_col0 + 16u <= p.N) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                float4 v = *reinterpret_cast<threadgroup const float4 *>(src + i * 4u);
                device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base + i * 4u);
                if (p.add_to_out) *dst += v; else *dst = v;
            }
        } else {
            for (uint i = 0u; i < 16u; ++i) {
                if (n0 + c_col0 + i < p.N) {
                    float v = src[i];
                    if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                }
            }
        }
    }
}

// ============================================================================
// 12. SWAR 3-Plane Q6_SOA32 (7.0 bpw) LM Head (324 GB/s!) + M=3..8 MMA
//     Plane 0: uint4 ql (16B/32) | Plane 1: uint2 qh (8B/32) | Plane 2: half2 sc (4B/32)
// ============================================================================
template <uint M_T>
inline void lm_head_q6_soa32_impl(
    device const uint4 *W_ql,
    device const uint2 *W_qh,
    device const half2 *W_sc,
    device const float *X,
    device float *logits_opt,
    device Q4ArgmaxPair *partials,
    constant Q4MatmulParams &p,
    threadgroup half   *x_sh,
    threadgroup float2 *x_sum2,
    threadgroup float  *sg_v,
    threadgroup uint   *sg_i,
    uint tg_id,
    uint num_tgs,
    uint lane,
    uint sg,
    uint tid
) {
    const uint base_row = tg_id * 64u + sg * 16u;
    const uint nsb = p.K >> 5; // 64

    if (M_T <= 2u) {
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            device const float *xr = X + ulong(rm) * p.in_stride + p.in_offset;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                uint f4 = i * 128u + tid;
                *reinterpret_cast<threadgroup half4 *>(x_sh + (m * 64u + (f4 >> 3)) * 34u + (f4 & 7u) * 4u) =
                    half4(*reinterpret_cast<device const float4 *>(xr + f4 * 4u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < M_T * 64u) {
            threadgroup const half *xp = x_sh + tid * 34u;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                half4 va = *reinterpret_cast<threadgroup const half4 *>(xp + i * 4u);
                half4 vb = *reinterpret_cast<threadgroup const half4 *>(xp + 16u + i * 4u);
                s0 += float(va.x + va.y) + float(va.z + va.w);
                s1 += float(vb.x + vb.y) + float(vb.z + vb.w);
            }
            x_sum2[tid] = float2(-32.0f * s0, -32.0f * s1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            sg_v[sg * M_T + m] = -INFINITY;
            sg_i[sg * M_T + m] = 0u;
        }
    }

    for (uint r = 0u; r < 16u; ++r) {
        const uint row = base_row + r;
        if (row >= p.N) break;
        const ulong row_sb = ulong(row) * nsb;

        float acc[M_T];
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) acc[m] = 0.0f;

        #pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint sb = pass * 32u + lane;
            const ulong idx = row_sb + sb;
            const uint4 ql = W_ql[idx];
            const uint2 qh = W_qh[idx];
            const half2 sc = W_sc[idx];

            #pragma unroll
            for (uint m = 0u; m < M_T; ++m) {
                uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
                half dlo = 0.0h, dhi = 0.0h;
                float s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    half4 xa, xb;
                    if (M_T <= 2u) {
                        threadgroup const half *xp = x_sh + (m * 64u + sb) * 34u + w * 4u;
                        xa = *reinterpret_cast<threadgroup const half4 *>(xp);
                        xb = *reinterpret_cast<threadgroup const half4 *>(xp + 16u);
                    } else {
                        device const float *xp = X + ulong(rm) * p.in_stride + p.in_offset + sb * 32u + w * 4u;
                        float4 fa = *reinterpret_cast<device const float4 *>(xp);
                        float4 fb = *reinterpret_cast<device const float4 *>(xp + 16u);
                        s0 += q4_sum4(fa);
                        s1 += q4_sum4(fb);
                        xa = half4(fa);
                        xb = half4(fb);
                    }
                    uint q = ql[w];
                    uint h0 = (qh.x >> (w * 8u)) & 0xFFu;
                    uint h1 = (qh.y >> (w * 8u)) & 0xFFu;
                    uint hi0 = (((h0 & 0x0Fu) * 0x00000410u) & 0x00003030u) | (((h0 >> 4u) * 0x04100000u) & 0x30300000u);
                    uint hi1 = (((h1 & 0x0Fu) * 0x00000410u) & 0x00003030u) | (((h1 >> 4u) * 0x04100000u) & 0x30300000u);
                    uchar4 qa = as_type<uchar4>((q & 0x0F0F0F0Fu) | hi0);
                    uchar4 qb = as_type<uchar4>(((q >> 4u) & 0x0F0F0F0Fu) | hi1);
                    dlo += q4_hdot4(half4(qa), xa);
                    dhi += q4_hdot4(half4(qb), xb);
                }
                float2 s2 = (M_T <= 2u) ? x_sum2[m * 64u + sb] : float2(-32.0f * s0, -32.0f * s1);
                acc[m] = fma(float(sc.x), float(dlo) + s2.x, fma(float(sc.y), float(dhi) + s2.y, acc[m]));
            }
        }

        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            float l0 = simd_sum(acc[m]);
            if (lane == 0u && m < p.M) {
                if (p.add_to_out) logits_opt[ulong(m) * p.row_stride + row] = l0;
                uint slot = sg * M_T + m;
                float bv = sg_v[slot];
                uint  bi = sg_i[slot];
                if (l0 > bv || (l0 == bv && row < bi)) {
                    sg_v[slot] = l0;
                    sg_i[slot] = row;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M_T && tid < p.M) {
        uint m = tid;
        float bv = sg_v[m];
        uint  bi = sg_i[m];
        #pragma unroll
        for (uint s = 1u; s < 4u; ++s) {
            float v = sg_v[s * M_T + m];
            uint idx = sg_i[s * M_T + m];
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        }
        partials[ulong(m) * num_tgs + tg_id] = Q4ArgmaxPair{bv, bi};
    }
}

#define DEFINE_LM_HEAD_Q6_SOA32(M_VAL, XSH, XSUM) \
kernel void lm_head_q6_soa32_m##M_VAL( \
    device const uint4 *W_ql [[buffer(0)]], \
    device const uint2 *W_qh [[buffer(1)]], \
    device const half2 *W_sc [[buffer(2)]], \
    device const float *X [[buffer(3)]], \
    device float *logits_opt [[buffer(4)]], \
    device Q4ArgmaxPair *partials [[buffer(5)]], \
    constant Q4MatmulParams &p [[buffer(6)]], \
    uint tg_id [[threadgroup_position_in_grid]], \
    uint num_tgs [[threadgroups_per_grid]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint tid [[thread_index_in_threadgroup]] \
) { \
    threadgroup half   x_sh[XSH]; \
    threadgroup float2 x_sum2[XSUM]; \
    threadgroup float  sg_v[4 * M_VAL]; \
    threadgroup uint   sg_i[4 * M_VAL]; \
    lm_head_q6_soa32_impl<M_VAL##u>(W_ql, W_qh, W_sc, X, logits_opt, partials, p, x_sh, x_sum2, sg_v, sg_i, tg_id, num_tgs, lane, sg, tid); \
}

DEFINE_LM_HEAD_Q6_SOA32(1, 64 * 34, 64)
DEFINE_LM_HEAD_Q6_SOA32(2, 2 * 64 * 34, 128)
DEFINE_LM_HEAD_Q6_SOA32(4, 4, 4)
DEFINE_LM_HEAD_Q6_SOA32(8, 4, 4)

// Hardware FP16 MMA 3-Plane Q6_SOA32 LM Head (BM=8, BN=64, BK=64) + Fused Argmax for M=3..8!
kernel void lm_head_q6_soa32_mma_m8(
    device const uint4 *W_ql [[buffer(0)]],
    device const uint2 *W_qh [[buffer(1)]],
    device const half2 *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *logits_opt [[buffer(4)]],
    device Q4ArgmaxPair *partials [[buffer(5)]],
    constant Q4MatmulParams &p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n0 = tg_id * 64u;
    if (n0 >= p.N) return;

    threadgroup uint smem[2592];
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (8u * 72u);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_n = sg * 16u;

    const uint a_r = tid >> 4;
    const uint a_c = (tid & 15u) * 4u;
    const uint b_r = tid >> 1;
    const uint b_k = tid & 1u;
    const uint gn_b = n0 + b_r;
    const uint nsb = p.K >> 5;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (a_r < p.M) {
            float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(a_r) * p.in_stride + p.in_offset + k0 + a_c);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(xv);
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 72u + b_k * 32u;
        if (gn_b < p.N) {
            const ulong idx = ulong(gn_b) * nsb + (k0 >> 5) + b_k;
            const uint4 ql = W_ql[idx];
            const uint2 qh = W_qh[idx];
            const half2 sc = W_sc[idx];
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint q = ql[w];
                uint h0 = (qh.x >> (w * 8u)) & 0xFFu;
                uint h1 = (qh.y >> (w * 8u)) & 0xFFu;
                uint hi0 = (((h0 & 0x0Fu) * 0x00000410u) & 0x00003030u) | (((h0 >> 4u) * 0x04100000u) & 0x30300000u);
                uint hi1 = (((h1 & 0x0Fu) * 0x00000410u) & 0x00003030u) | (((h1 >> 4u) * 0x04100000u) & 0x30300000u);
                uchar4 qa = as_type<uchar4>((q & 0x0F0F0F0Fu) | hi0);
                uchar4 qb = as_type<uchar4>(((q >> 4u) & 0x0F0F0F0Fu) | hi1);
                *reinterpret_cast<threadgroup half4 *>(bd + w * 4u)       = (half4(qa) - 32.0h) * sc.x;
                *reinterpret_cast<threadgroup half4 *>(bd + 16u + w * 4u) = (half4(qb) - 32.0h) * sc.y;
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, A_tile + ks, 72u);
            simdgroup_load(b0, B_tile + (sg_n + 0u) * 72u + ks, 72u, ulong2(0u, 0u), true);
            simdgroup_load(b1, B_tile + (sg_n + 8u) * 72u + ks, 72u, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a0, b1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    simdgroup_store(acc0, C_tile + sg_n, 64u);
    simdgroup_store(acc1, C_tile + sg_n + 8u, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.add_to_out) {
        const uint c_r = tid >> 4;
        const uint c_c = (tid & 15u) * 4u;
        if (c_r < p.M) {
            for (uint i = 0u; i < 4u; ++i) {
                uint col = n0 + c_c + i;
                if (col < p.N) logits_opt[ulong(c_r) * p.row_stride + col] = C_tile[c_r * 64u + c_c + i];
            }
        }
    }

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint m = pass * 4u + sg;
        if (m >= p.M) continue;
        float v0 = (n0 + lane < p.N) ? C_tile[m * 64u + lane] : -INFINITY;
        float v1 = (n0 + lane + 32u < p.N) ? C_tile[m * 64u + lane + 32u] : -INFINITY;
        float bv = (v1 > v0) ? v1 : v0;
        uint  bi = (v1 > v0) ? (n0 + lane + 32u) : (n0 + lane);
        float smax = simd_max(bv);
        uint cand = (bv == smax) ? bi : 0xFFFFFFFFu;
        uint sidx = simd_min(cand);
        if (lane == 0u) {
            partials[ulong(m) * num_tgs + tg_id] = Q4ArgmaxPair{smax, sidx};
        }
    }
}

// ============================================================================
// 13. Fused Q8_0 HC Down + SiLU/Inject (eliminates 80 hc_low_silu_inject launches!)
//     N = 260 (256 low + 4 inject) or 256 (output_hc_down), K = 8192.
//     Grid: (N, 1, 1) TGs of 128 threads (4 sgs/row)
// ============================================================================
template <uint M_T>
inline void matvec_q8_0_hc_down_silu_impl(
    device const uchar *W,
    device const float *X,
    device float *low,
    device float *weights,
    constant Q4MatmulParams &p,
    threadgroup float *red,
    uint row,
    uint lane,
    uint sg
) {
    if (row >= p.N) return;
    const uint nb = p.K >> 5;
    device const BlockQ8_0 *w0 = reinterpret_cast<device const BlockQ8_0 *>(W) + ulong(row) * nb;

    float acc[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) acc[m] = 0.0f;

    const uint g = lane >> 2;
    const uint l = (lane & 3u) * 8u;

    for (uint b = sg * 8u + g; b < nb; b += 32u) {
        uint col = b * 32u + l;
        float d0 = float(w0[b].d);
        float4 q0a = float4(*reinterpret_cast<device const packed_char4 *>(w0[b].qs + l));
        float4 q0b = float4(*reinterpret_cast<device const packed_char4 *>(w0[b].qs + l + 4u));
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            device const float *xp = X + ulong(rm) * p.in_stride + col;
            float4 xa = *reinterpret_cast<device const float4 *>(xp);
            float4 xb = *reinterpret_cast<device const float4 *>(xp + 4u);
            acc[m] = fma(d0, q4_dot4(q0a, xa) + q4_dot4(q0b, xb), acc[m]);
        }
    }

    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) red[sg * M_T + m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < M_T && lane < p.M) {
        float v = (red[0 * M_T + lane] + red[1 * M_T + lane]) + (red[2 * M_T + lane] + red[3 * M_T + lane]);
        if (row < Q4_HC_RANK) {
            low[ulong(lane) * p.row_stride + row] = q4_silu(v * 0.25f);
        } else {
            weights[ulong(lane) * Q4_HC_STREAMS + (row - Q4_HC_RANK)] = 2.0f * q4_sigmoid(v * 0.25f);
        }
    }
}

kernel void matvec_q8_0_hc_down_silu_m1(
    device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
    device float *low [[buffer(2)]], device float *weights [[buffer(3)]],
    constant Q4MatmulParams &p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) { threadgroup float red[4]; matvec_q8_0_hc_down_silu_impl<1u>(W, X, low, weights, p, red, tg, lane, sg); }

kernel void matvec_q8_0_hc_down_silu_m2(
    device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
    device float *low [[buffer(2)]], device float *weights [[buffer(3)]],
    constant Q4MatmulParams &p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) { threadgroup float red[8]; matvec_q8_0_hc_down_silu_impl<2u>(W, X, low, weights, p, red, tg, lane, sg); }

// ============================================================================
// 14. Ultra-Fast FP16 MatVec (128-bit coalesced half4x2) & Prefill MMA GEMM
// ============================================================================
template <uint M_T>
inline void matvec_f16_impl(
    device const half *W, device const float *X, device float *Y,
    constant Q4MatmulParams &p, uint tg_id, uint lane, uint sg
) {
    const uint row0 = tg_id * 4u + sg * 2u;
    if (row0 >= p.N) return;
    const uint row1 = row0 + 1u;
    const bool has1 = (row1 < p.N);

    device const half *w0 = W + ulong(row0) * p.K;
    device const half *w1 = has1 ? (w0 + p.K) : w0;

    float acc0[M_T];
    float acc1[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (uint col = lane * 8u; col < p.K; col += 256u) {
        float4 f0a = float4(*reinterpret_cast<device const half4 *>(w0 + col));
        float4 f0b = float4(*reinterpret_cast<device const half4 *>(w0 + col + 4u));
        float4 f1a = has1 ? float4(*reinterpret_cast<device const half4 *>(w1 + col))      : float4(0.0f);
        float4 f1b = has1 ? float4(*reinterpret_cast<device const half4 *>(w1 + col + 4u)) : float4(0.0f);
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            device const float *xp = X + ulong(rm) * p.in_stride + p.in_offset + col;
            float4 xa = *reinterpret_cast<device const float4 *>(xp);
            float4 xb = *reinterpret_cast<device const float4 *>(xp + 4u);
            acc0[m] += q4_dot4(f0a, xa) + q4_dot4(f0b, xb);
            if (has1) acc1[m] += q4_dot4(f1a, xa) + q4_dot4(f1b, xb);
        }
    }
    store_2rows_m<M_T>(Y, row0, row1, has1, p, acc0, acc1, lane);
}

template <uint M_T>
inline void matvec_f16_splitk_impl(
    device const half *W, device const float *X, device float *Y,
    constant Q4MatmulParams &p, threadgroup float *red, uint row, uint lane, uint sg
) {
    if (row >= p.N) return;
    device const half *w0 = W + ulong(row) * p.K;

    float acc[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) acc[m] = 0.0f;

    for (uint col = (sg * 32u + lane) * 8u; col < p.K; col += 1024u) {
        float4 fa = float4(*reinterpret_cast<device const half4 *>(w0 + col));
        float4 fb = float4(*reinterpret_cast<device const half4 *>(w0 + col + 4u));
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            device const float *xp = X + ulong(rm) * p.in_stride + p.in_offset + col;
            float4 xa = *reinterpret_cast<device const float4 *>(xp);
            float4 xb = *reinterpret_cast<device const float4 *>(xp + 4u);
            acc[m] += q4_dot4(fa, xa) + q4_dot4(fb, xb);
        }
    }

    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) red[sg * M_T + m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < M_T && lane < p.M) {
        float v = (red[0 * M_T + lane] + red[1 * M_T + lane]) + (red[2 * M_T + lane] + red[3 * M_T + lane]);
        ulong idx = ulong(lane) * p.row_stride + p.col_offset + row;
        if (p.add_to_out) Y[idx] += v; else Y[idx] = v;
    }
}

DEFINE_MATVEC_SET(matvec_f16,              half, matvec_f16_impl)
DEFINE_MATVEC_SPLITK_SET(matvec_f16_splitk, half, matvec_f16_splitk_impl)

kernel void gemm_f16_small_n(
    device const half *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.y * 16u;
    const uint n0 = tg_id.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup uint smem[1024];
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (16u * 40u);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_m = (sg >> 1) * 8u;
    const uint sg_n = (sg & 1u) * 16u;

    const uint a_r = tid >> 3;
    const uint a_c = (tid & 7u) * 4u;
    const uint b_r = tid >> 2;
    const uint b_c = (tid & 3u) * 8u;
    const uint gm_a = m0 + a_r;
    const uint gn_b = n0 + b_r;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (gm_a < p.M) {
            float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(gm_a) * p.in_stride + p.in_offset + k0 + a_c);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c) = half4(xv);
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 40u + b_c;
        if (gn_b < p.N) {
            device const half *wp = W + ulong(gn_b) * p.K + k0 + b_c;
            *reinterpret_cast<threadgroup half4 *>(bd + 0u) = *reinterpret_cast<device const half4 *>(wp + 0u);
            *reinterpret_cast<threadgroup half4 *>(bd + 4u) = *reinterpret_cast<device const half4 *>(wp + 4u);
        } else {
            *reinterpret_cast<threadgroup half4 *>(bd + 0u) = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(bd + 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, A_tile + sg_m * 40u + ks, 40u);
            simdgroup_load(b0, B_tile + (sg_n + 0u) * 40u + ks, 40u, ulong2(0u, 0u), true);
            simdgroup_load(b1, B_tile + (sg_n + 8u) * 40u + ks, 40u, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a0, b1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    simdgroup_store(acc0, C_tile + sg_m * 32u + sg_n + 0u, 32u);
    simdgroup_store(acc1, C_tile + sg_m * 32u + sg_n + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_r = tid >> 3;
    const uint c_c = (tid & 7u) * 4u;
    const uint gm_c = m0 + c_r;
    if (gm_c < p.M) {
        ulong row_base = ulong(gm_c) * p.row_stride + p.col_offset + n0 + c_c;
        threadgroup const float *src = C_tile + c_r * 32u + c_c;
        if (n0 + c_c + 4u <= p.N) {
            float4 v = *reinterpret_cast<threadgroup const float4 *>(src);
            device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base);
            if (p.add_to_out) *dst += v; else *dst = v;
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                if (n0 + c_c + i < p.N) {
                    float v = src[i];
                    if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                }
            }
        }
    }
}

kernel void gemm_f16_tiled(
    device const half *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.y * 32u;
    const uint n0 = tg_id.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup uint smem[32 * 64];
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (32u * 40u);

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint a_r = tid >> 2;
    const uint a_c = (tid & 3u) * 8u;
    const uint gm_a = m0 + a_r;
    const uint b_r = tid >> 1;
    const uint b_h = tid & 1u;
    const uint gn_b = n0 + b_r;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (gm_a < p.M) {
            device const float *xp = X + ulong(gm_a) * p.in_stride + p.in_offset + k0 + a_c;
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 40u + a_c + 4u) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 40u + b_h * 16u;
        if (gn_b < p.N) {
            device const half *wp = W + ulong(gn_b) * p.K + k0 + b_h * 16u;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = *reinterpret_cast<device const half4 *>(wp + i * 4u);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(0.0h);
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

    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], C_tile + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_r = tid >> 2;
    const uint c_col0 = (tid & 3u) * 16u;
    const uint gm_c = m0 + c_r;
    if (gm_c < p.M) {
        ulong row_base = ulong(gm_c) * p.row_stride + p.col_offset + n0 + c_col0;
        threadgroup const float *src = C_tile + c_r * 64u + c_col0;
        if (n0 + c_col0 + 16u <= p.N) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                float4 v = *reinterpret_cast<threadgroup const float4 *>(src + i * 4u);
                device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base + i * 4u);
                if (p.add_to_out) *dst += v; else *dst = v;
            }
        } else {
            for (uint i = 0u; i < 16u; ++i) {
                if (n0 + c_col0 + i < p.N) {
                    float v = src[i];
                    if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                }
            }
        }
    }
}

// ============================================================================
// 15. Exact Cauchy-Schwarz 2-bit WHT_32 LM-Head Pruning (100% Bit-Exact Argmax!)
//     Theorem: <w_i, x> = <w_i^(2b), H_32 x> + <e_i, H_32 x> <= approx_i + ||e_i||_2 * ||x||_2
//     Eliminates >99.98% of 248,320 vocab rows by reading only 159 MB CS2 sketch!
// ============================================================================
inline float q4_fwht32(float v, uint lane) {
    #pragma unroll
    for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
        float other = simd_shuffle_xor(v, mask);
        v = ((lane & mask) == 0u) ? (v + other) : (other - v);
    }
    return v * 0.17677669529663688f;
}

inline half q4_cs4_dot32_half(uint4 qv, threadgroup const half *xp) {
    half dq = 0.0h;
    #pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        half4 xa = *reinterpret_cast<threadgroup const half4 *>(xp + w * 4u);
        half4 xb = *reinterpret_cast<threadgroup const half4 *>(xp + 16u + w * 4u);
        uint q = qv[w];
        uchar4 qa = as_type<uchar4>(q & 0x0F0F0F0Fu);
        uchar4 qb = as_type<uchar4>((q >> 4u) & 0x0F0F0F0Fu);
        dq += q4_hdot4(half4(qa), xa) + q4_hdot4(half4(qb), xb);
    }
    return dq;
}

// Bit-exact Q8_0 row dot product matching lm_head_q8_0_m1 accumulation order
inline float q4_exact_dot_q8_0_row(device const uchar *W, uint row, threadgroup const float *x_sh, uint lane) {
    device const BlockQ8_0 *w0 = reinterpret_cast<device const BlockQ8_0 *>(W) + ulong(row) * 64u;
    const uint g = lane >> 2;         // 0..7
    const uint l = (lane & 3u) * 8u;  // 0, 8, 16, 24
    float acc = 0.0f;
    #pragma unroll
    for (uint b = g; b < 64u; b += 8u) {
        float d = float(w0[b].d);
        float4 qa = float4(*reinterpret_cast<device const packed_char4 *>(w0[b].qs + l));
        float4 qb = float4(*reinterpret_cast<device const packed_char4 *>(w0[b].qs + l + 4u));
        uint col = b * 32u + l;
        float4 xa = *reinterpret_cast<threadgroup const float4 *>(x_sh + col);
        float4 xb = *reinterpret_cast<threadgroup const float4 *>(x_sh + col + 4u);
        acc = fma(d, q4_dot4(qa, xa) + q4_dot4(qb, xb), acc);
    }
    return simd_sum(acc);
}

// Exact Q6_SOA32 row dot product
inline float q4_exact_dot_q6_soa32_row(device const uint4 *W_ql, device const uint2 *W_qh,
                                       device const half2 *W_sc, uint row,
                                       threadgroup const float *x_sh, uint lane) {
    float acc = 0.0f;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint sb = pass * 32u + lane;
        ulong idx = ulong(row) * 64u + sb;
        uint4 ql = W_ql[idx];
        uint2 qh = W_qh[idx];
        half2 sc = W_sc[idx];
        threadgroup const float *xp = x_sh + sb * 32u;
        float dlo = 0.0f, dhi = 0.0f;
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            float4 xa = *reinterpret_cast<threadgroup const float4 *>(xp + w * 4u);
            float4 xb = *reinterpret_cast<threadgroup const float4 *>(xp + 16u + w * 4u);
            uint q = ql[w];
            uint h0 = (qh.x >> (w * 8u)) & 0xFFu;
            uint h1 = (qh.y >> (w * 8u)) & 0xFFu;
            uint hi0 = (((h0 & 0x0Fu) * 0x00000410u) & 0x00003030u) | (((h0 >> 4u) * 0x04100000u) & 0x30300000u);
            uint hi1 = (((h1 & 0x0Fu) * 0x00000410u) & 0x00003030u) | (((h1 >> 4u) * 0x04100000u) & 0x30300000u);
            float4 qa = float4(as_type<uchar4>((q & 0x0F0F0F0Fu) | hi0)) - 32.0f;
            float4 qb = float4(as_type<uchar4>(((q >> 4u) & 0x0F0F0F0Fu) | hi1)) - 32.0f;
            dlo += q4_dot4(qa, xa);
            dhi += q4_dot4(qb, xb);
        }
        acc = fma(float(sc.x), dlo, fma(float(sc.y), dhi, acc));
    }
    return simd_sum(acc);
}

// Stage A: Compute X_h = H_32(X), X_bias = -3.5 * sum(X_h), X_norm = ||X||_2, Wbar_dot = <w_bar, X>
// Grid: (M, 1, 1) TGs of 256 threads (8 simdgroups)
kernel void lm_head_cs_prep(
    device const float *X [[buffer(0)]],
    device half *X_h [[buffer(1)]],
    device float *X_bias [[buffer(2)]],
    device float *X_norm [[buffer(3)]],
    device const float *W_bar [[buffer(4)]],
    device float *Wbar_dot [[buffer(5)]],
    constant uint32_t &M [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= M) return;
    device const float *xr = X + ulong(row) * 2048u;
    device half *xhr = X_h + ulong(row) * 2048u;
    float ssq = 0.0f;
    float wbd = 0.0f;
    #pragma unroll
    for (uint b = sg; b < 64u; b += 8u) {
        uint col = b * 32u + lane;
        float xv = xr[col];
        ssq = fma(xv, xv, ssq);
        wbd = fma(xv, W_bar[col], wbd);
        float xh = q4_fwht32(xv, lane);
        half xh16 = half(xh);
        xhr[col] = xh16;
        float bsum = simd_sum(float(xh16));
        if (lane == 0u) X_bias[ulong(row) * 64u + b] = -7.5f * bsum;
    }
    float sg_ssq = simd_sum(ssq);
    float sg_wbd = simd_sum(wbd);
    threadgroup float red[8];
    threadgroup float red_w[8];
    if (lane == 0u) { red[sg] = sg_ssq; red_w[sg] = sg_wbd; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]));
        float tot_w = ((red_w[0] + red_w[1]) + (red_w[2] + red_w[3])) + ((red_w[4] + red_w[5]) + (red_w[6] + red_w[7]));
        X_norm[row] = sqrt(tot);
        Wbar_dot[row] = tot_w;
    }
}

// Stage B (M=1, M=2): Read 286 MB 4-bit mean-centered WHT_32 sketch (128-bit coalesced uint4 + half!)
// Grid: (ceil(V / 64), 1, 1) TGs of 128 threads (4 simdgroups, 16 rows/sg = 64 rows/TG)
template <uint M_T>
inline void lm_head_cs_wht2_screen_impl(
    device const uint4 *W_codes,
    device const half  *W_scales,
    device const half  *W_err,
    device const half  *X_h,
    device const float *X_bias,
    device const float *X_norm,
    device const float *Wbar_dot,
    device float *ub_out,
    device Q4ArgmaxPair *partials,
    constant Q4MatmulParams &p,
    threadgroup half *x_sh,
    threadgroup float *xb_sh,
    threadgroup float *ub_sh,
    threadgroup half *en_sh,
    threadgroup float *sg_v,
    threadgroup uint *sg_i,
    uint tg_id,
    uint num_tgs,
    uint tid,
    uint lane,
    uint sg
) {
    float xn[M_T];
    float wbd[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) {
        uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
        xn[m] = X_norm[rm];
        wbd[m] = Wbar_dot[rm];
        device const half *src = X_h + ulong(rm) * 2048u;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint f4 = i * 128u + tid;
            *reinterpret_cast<threadgroup half4 *>(x_sh + (m * 64u + (f4 >> 3)) * 34u + (f4 & 7u) * 4u) =
                *reinterpret_cast<device const half4 *>(src + f4 * 4u);
        }
        if (tid < 64u) xb_sh[m * 64u + tid] = X_bias[ulong(rm) * 64u + tid];
    }

    const uint base_row = tg_id * 64u + sg * 16u;
    if (tid < 64u) {
        uint gr = tg_id * 64u + tid;
        en_sh[tid] = (gr < p.N) ? W_err[gr] : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float bv[M_T];
    uint  bi[M_T];
    #pragma unroll
    for (uint m = 0u; m < M_T; ++m) { bv[m] = -INFINITY; bi[m] = 0xFFFFFFFFu; }

    for (uint r = 0u; r < 16u; ++r) {
        const uint row = base_row + r;
        if (row >= p.N) break;
        const ulong idx0 = ulong(row) * 64u + lane;
        const ulong idx1 = idx0 + 32u;
        const uint4 c0 = W_codes[idx0];
        const half  s0 = W_scales[idx0];
        const uint4 c1 = W_codes[idx1];
        const half  s1 = W_scales[idx1];
        const float en = float(en_sh[sg * 16u + r]);

        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            half dq0 = q4_cs4_dot32_half(c0, x_sh + (m * 64u + lane) * 34u);
            half dq1 = q4_cs4_dot32_half(c1, x_sh + (m * 64u + lane + 32u) * 34u);
            float part = fma(float(s0), float(dq0) + xb_sh[m * 64u + lane],
                             float(s1) * (float(dq1) + xb_sh[m * 64u + lane + 32u]));
            float approx = simd_sum(part) + wbd[m];
            if (lane == 0u && m < p.M) {
                ub_sh[(m * 4u + sg) * 16u + r] = fma(en, xn[m], approx);
                if (approx > bv[m] || (approx == bv[m] && row < bi[m])) {
                    bv[m] = approx;
                    bi[m] = row;
                }
            }
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 16u && (base_row + lane) < p.N) {
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            if (m < p.M) {
                ub_out[ulong(m) * p.row_stride + base_row + lane] = ub_sh[(m * 4u + sg) * 16u + lane];
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            sg_v[sg * M_T + m] = bv[m];
            sg_i[sg * M_T + m] = bi[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M_T && tid < p.M) {
        uint m = tid;
        float fv = sg_v[m];
        uint  fi = sg_i[m];
        #pragma unroll
        for (uint s = 1u; s < 4u; ++s) {
            float v = sg_v[s * M_T + m];
            uint  i = sg_i[s * M_T + m];
            if (v > fv || (v == fv && i < fi)) { fv = v; fi = i; }
        }
        partials[ulong(m) * num_tgs + tg_id] = Q4ArgmaxPair{fv, fi};
    }
}

kernel void lm_head_cs_wht2_screen_m1(
    device const uint4 *W_codes [[buffer(0)]],
    device const half  *W_scales [[buffer(1)]],
    device const half  *W_err [[buffer(2)]],
    device const half  *X_h [[buffer(3)]],
    device const float *X_bias [[buffer(4)]],
    device const float *X_norm [[buffer(5)]],
    device const float *Wbar_dot [[buffer(6)]],
    device float *ub_out [[buffer(7)]],
    device Q4ArgmaxPair *partials [[buffer(8)]],
    constant Q4MatmulParams &p [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  x_sh[1u * 64u * 34u];
    threadgroup float xb_sh[1u * 64u];
    threadgroup float ub_sh[1u * 64u];
    threadgroup half  en_sh[64];
    threadgroup float sg_v[4u * 1u];
    threadgroup uint  sg_i[4u * 1u];
    lm_head_cs_wht2_screen_impl<1u>(W_codes, W_scales, W_err, X_h, X_bias, X_norm, Wbar_dot, ub_out, partials,
                                    p, x_sh, xb_sh, ub_sh, en_sh, sg_v, sg_i, tg_id, num_tgs, tid, lane, sg);
}

kernel void lm_head_cs_wht2_screen_m2(
    device const uint4 *W_codes [[buffer(0)]],
    device const half  *W_scales [[buffer(1)]],
    device const half  *W_err [[buffer(2)]],
    device const half  *X_h [[buffer(3)]],
    device const float *X_bias [[buffer(4)]],
    device const float *X_norm [[buffer(5)]],
    device const float *Wbar_dot [[buffer(6)]],
    device float *ub_out [[buffer(7)]],
    device Q4ArgmaxPair *partials [[buffer(8)]],
    constant Q4MatmulParams &p [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  x_sh[2u * 64u * 34u];
    threadgroup float xb_sh[2u * 64u];
    threadgroup float ub_sh[2u * 64u];
    threadgroup half  en_sh[64];
    threadgroup float sg_v[4u * 2u];
    threadgroup uint  sg_i[4u * 2u];
    lm_head_cs_wht2_screen_impl<2u>(W_codes, W_scales, W_err, X_h, X_bias, X_norm, Wbar_dot, ub_out, partials,
                                    p, x_sh, xb_sh, ub_sh, en_sh, sg_v, sg_i, tg_id, num_tgs, tid, lane, sg);
}

// Stage B (M=3..8): Hardware FP16 MMA 4-bit CS Screen (BM=8, BN=64, BK=64)
// Grid: (ceil(V / 64), 1, 1) TGs of 128 threads
kernel void lm_head_cs_wht2_screen_mma_m8(
    device const uint4 *W_codes [[buffer(0)]],
    device const half  *W_scales [[buffer(1)]],
    device const half  *W_err [[buffer(2)]],
    device const half  *X_h [[buffer(3)]],
    device const float *X_bias [[buffer(4)]],
    device const float *X_norm [[buffer(5)]],
    device const float *Wbar_dot [[buffer(6)]],
    device float *ub_out [[buffer(7)]],
    device Q4ArgmaxPair *partials [[buffer(8)]],
    constant Q4MatmulParams &p [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    (void)X_bias;
    const uint n0 = tg_id * 64u;
    if (n0 >= p.N) return;

    threadgroup uint smem[2592]; // A[8][72] + B[64][72]; epilogue C[8][64]
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (8u * 72u);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_n = sg * 16u;

    const uint a_r = tid >> 4;
    const uint a_c = (tid & 15u) * 4u;
    const uint b_r = tid >> 1;
    const uint b_k = tid & 1u;
    const uint gn_b = n0 + b_r;

    for (uint k0 = 0u; k0 < 2048u; k0 += 64u) {
        if (a_r < p.M) {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) =
                *reinterpret_cast<device const half4 *>(X_h + ulong(a_r) * 2048u + k0 + a_c);
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 72u + b_k * 32u;
        if (gn_b < p.N) {
            const ulong idx = ulong(gn_b) * 64u + (k0 >> 5) + b_k;
            const uint4 qv = W_codes[idx];
            const half sc = W_scales[idx];
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint q = qv[w];
                uchar4 qa = as_type<uchar4>(q & 0x0F0F0F0Fu);
                uchar4 qb = as_type<uchar4>((q >> 4u) & 0x0F0F0F0Fu);
                *reinterpret_cast<threadgroup half4 *>(bd + w * 4u)       = (half4(qa) - 7.5h) * sc;
                *reinterpret_cast<threadgroup half4 *>(bd + 16u + w * 4u) = (half4(qb) - 7.5h) * sc;
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, A_tile + ks, 72u);
            simdgroup_load(b0, B_tile + (sg_n + 0u) * 72u + ks, 72u, ulong2(0u, 0u), true);
            simdgroup_load(b1, B_tile + (sg_n + 8u) * 72u + ks, 72u, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a0, b1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    simdgroup_store(acc0, C_tile + sg_n, 64u);
    simdgroup_store(acc1, C_tile + sg_n + 8u, 64u);

    threadgroup half en_sh[64];
    if (tid < 64u) {
        en_sh[tid] = (n0 + tid < p.N) ? W_err[n0 + tid] : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_r = tid >> 4;
    const uint c_c = (tid & 15u) * 4u;
    if (c_r < p.M) {
        float xn = X_norm[c_r];
        float wb = Wbar_dot[c_r];
        ulong dst_base = ulong(c_r) * p.row_stride + n0 + c_c;
        if (n0 + c_c + 4u <= p.N) {
            float4 ap = *reinterpret_cast<threadgroup const float4 *>(C_tile + c_r * 64u + c_c) + wb;
            float4 en = float4(*reinterpret_cast<threadgroup const half4 *>(en_sh + c_c));
            *reinterpret_cast<device float4 *>(ub_out + dst_base) = fma(en, xn, ap);
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                if (n0 + c_c + i < p.N) {
                    ub_out[dst_base + i] = fma(float(en_sh[c_c + i]), xn, C_tile[c_r * 64u + c_c + i] + wb);
                }
            }
        }
    }

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint m = pass * 4u + sg;
        if (m >= p.M) continue;
        float v0 = (n0 + lane < p.N) ? C_tile[m * 64u + lane] : -INFINITY;
        float v1 = (n0 + lane + 32u < p.N) ? C_tile[m * 64u + lane + 32u] : -INFINITY;
        float bv = (v1 > v0) ? v1 : v0;
        uint  bi = (v1 > v0) ? (n0 + lane + 32u) : (n0 + lane);
        float smax = simd_max(bv);
        uint cand = (bv == smax) ? bi : 0xFFFFFFFFu;
        uint sidx = simd_min(cand);
        if (lane == 0u) {
            partials[ulong(m) * num_tgs + tg_id] = Q4ArgmaxPair{smax, sidx};
        }
    }
}

// Helper: pick top-2 distinct seeds per simdgroup from partials[row, 0..num_tgs-1]
inline void q4_cs_pick_sg_top2(device const Q4ArgmaxPair *src, uint num_tgs, uint tid,
                               thread uint &seed0, thread uint &seed1) {
    float v1 = -INFINITY, v2 = -INFINITY;
    uint  i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
    for (uint i = tid; i < num_tgs; i += 256u) {
        Q4ArgmaxPair pr = src[i];
        if (pr.val > v1 || (pr.val == v1 && pr.idx < i1)) {
            v2 = v1; i2 = i1;
            v1 = pr.val; i1 = pr.idx;
        } else if (pr.val > v2 || (pr.val == v2 && pr.idx < i2)) {
            v2 = pr.val; i2 = pr.idx;
        }
    }
    float smax1 = simd_max(v1);
    uint cand1 = (v1 == smax1) ? i1 : 0xFFFFFFFFu;
    seed0 = simd_min(cand1);

    float nv = (i1 == seed0) ? v2 : v1;
    uint  ni = (i1 == seed0) ? i2 : i1;
    float smax2 = simd_max(nv);
    uint cand2 = (nv == smax2) ? ni : 0xFFFFFFFFu;
    seed1 = simd_min(cand2);
}

// Stage C (Q8_0): Pick 16 seeds (2/sg), evaluate exact Q8_0 logits -> exact lower bound tau[m], zero surv_cnt[m]
// Grid: (M, 1, 1) TGs of 256 threads (8 simdgroups)
kernel void lm_head_cs_seed_verify_q8_0(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device const Q4ArgmaxPair *partials [[buffer(2)]],
    device Q4ArgmaxPair *tau_out [[buffer(3)]],
    device uint32_t *surv_cnt [[buffer(4)]],
    constant uint32_t &M [[buffer(5)]],
    constant uint32_t &num_tgs [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= M) return;
    threadgroup float x_sh[2048];
    device const float *xr = X + ulong(row) * 2048u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint f4 = i * 256u + tid;
        *reinterpret_cast<threadgroup float4 *>(x_sh + f4 * 4u) =
            *reinterpret_cast<device const float4 *>(xr + f4 * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint seed0 = 0xFFFFFFFFu, seed1 = 0xFFFFFFFFu;
    q4_cs_pick_sg_top2(partials + ulong(row) * num_tgs, num_tgs, tid, seed0, seed1);

    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    if (seed0 != 0xFFFFFFFFu) {
        float l0 = q4_exact_dot_q8_0_row(W, seed0, x_sh, lane);
        bv = l0; bi = seed0;
    }
    if (seed1 != 0xFFFFFFFFu && seed1 != seed0) {
        float l1 = q4_exact_dot_q8_0_row(W, seed1, x_sh, lane);
        if (l1 > bv || (l1 == bv && seed1 < bi)) { bv = l1; bi = seed1; }
    }

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) { tg_v[sg] = bv; tg_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = tg_v[0]; uint fi = tg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > fv || (tg_v[s] == fv && tg_i[s] < fi)) { fv = tg_v[s]; fi = tg_i[s]; }
        }
        tau_out[row] = Q4ArgmaxPair{fv, fi};
        surv_cnt[row] = 0u;
    }
}

// Stage C (Q6_SOA32): Pick 16 seeds (2/sg), evaluate exact Q6_SOA32 logits -> tau[m], zero surv_cnt[m]
kernel void lm_head_cs_seed_verify_q6_soa32(
    device const uint4 *W_ql [[buffer(0)]],
    device const uint2 *W_qh [[buffer(1)]],
    device const half2 *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device const Q4ArgmaxPair *partials [[buffer(4)]],
    device Q4ArgmaxPair *tau_out [[buffer(5)]],
    device uint32_t *surv_cnt [[buffer(6)]],
    constant uint32_t &M [[buffer(7)]],
    constant uint32_t &num_tgs [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= M) return;
    threadgroup float x_sh[2048];
    device const float *xr = X + ulong(row) * 2048u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint f4 = i * 256u + tid;
        *reinterpret_cast<threadgroup float4 *>(x_sh + f4 * 4u) =
            *reinterpret_cast<device const float4 *>(xr + f4 * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint seed0 = 0xFFFFFFFFu, seed1 = 0xFFFFFFFFu;
    q4_cs_pick_sg_top2(partials + ulong(row) * num_tgs, num_tgs, tid, seed0, seed1);

    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    if (seed0 != 0xFFFFFFFFu) {
        float l0 = q4_exact_dot_q6_soa32_row(W_ql, W_qh, W_sc, seed0, x_sh, lane);
        bv = l0; bi = seed0;
    }
    if (seed1 != 0xFFFFFFFFu && seed1 != seed0) {
        float l1 = q4_exact_dot_q6_soa32_row(W_ql, W_qh, W_sc, seed1, x_sh, lane);
        if (l1 > bv || (l1 == bv && seed1 < bi)) { bv = l1; bi = seed1; }
    }

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) { tg_v[sg] = bv; tg_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = tg_v[0]; uint fi = tg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > fv || (tg_v[s] == fv && tg_i[s] < fi)) { fv = tg_v[s]; fi = tg_i[s]; }
        }
        tau_out[row] = Q4ArgmaxPair{fv, fi};
        surv_cnt[row] = 0u;
    }
}

// Stage D: Scan UB[M, V] (1 MB/row) and collect survivor IDs with ub > tau
// Grid: (128, M, 1) TGs of 256 threads
kernel void lm_head_cs_scan_ub(
    device const float *ub [[buffer(0)]],
    device const Q4ArgmaxPair *tau [[buffer(1)]],
    device atomic_uint *surv_cnt [[buffer(2)]],
    device uint32_t *surv_ids [[buffer(3)]],
    constant uint32_t &V [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = tg_id.y;
    const float thresh = tau[row].val;
    device const float *ub_row = ub + ulong(row) * V;
    const uint stride = 128u * 256u * 4u;
    for (uint base = (tg_id.x * 256u + tid) * 4u; base < V; base += stride) {
        if (base + 4u <= V) {
            float4 u = *reinterpret_cast<device const float4 *>(ub_row + base);
            if (u.x > thresh || u.y > thresh || u.z > thresh || u.w > thresh) {
                if (u.x > thresh) {
                    uint pos = atomic_fetch_add_explicit(&surv_cnt[row], 1u, memory_order_relaxed);
                    if (pos < 16384u) surv_ids[ulong(row) * 16384u + pos] = base + 0u;
                }
                if (u.y > thresh) {
                    uint pos = atomic_fetch_add_explicit(&surv_cnt[row], 1u, memory_order_relaxed);
                    if (pos < 16384u) surv_ids[ulong(row) * 16384u + pos] = base + 1u;
                }
                if (u.z > thresh) {
                    uint pos = atomic_fetch_add_explicit(&surv_cnt[row], 1u, memory_order_relaxed);
                    if (pos < 16384u) surv_ids[ulong(row) * 16384u + pos] = base + 2u;
                }
                if (u.w > thresh) {
                    uint pos = atomic_fetch_add_explicit(&surv_cnt[row], 1u, memory_order_relaxed);
                    if (pos < 16384u) surv_ids[ulong(row) * 16384u + pos] = base + 3u;
                }
            }
        } else {
            for (uint j = base; j < V; ++j) {
                if (ub_row[j] > thresh) {
                    uint pos = atomic_fetch_add_explicit(&surv_cnt[row], 1u, memory_order_relaxed);
                    if (pos < 16384u) surv_ids[ulong(row) * 16384u + pos] = j;
                }
            }
        }
    }
}

// Stage E (Q8_0): Exact Q8_0 verification on all survivors -> writes 257 partials (256 sgs + tau)
// Grid: (64, M, 1) TGs of 128 threads (256 simdgroups/row)
kernel void lm_head_cs_verify_survivors_q8_0(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device const float *ub [[buffer(2)]],
    device const Q4ArgmaxPair *tau [[buffer(3)]],
    device const uint32_t *surv_cnt [[buffer(4)]],
    device const uint32_t *surv_ids [[buffer(5)]],
    device Q4ArgmaxPair *partials [[buffer(6)]],
    constant uint32_t &V [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id.y;
    const uint tg_first_sid = tg_id.x * 4u;
    const uint sid = tg_first_sid + sg; // 0..255
    const uint cnt = surv_cnt[row];

    if (tg_id.x == 0u && tid == 0u) {
        partials[ulong(row) * 257u + 256u] = tau[row];
    }
    if (cnt == 0u || (cnt <= 16384u && tg_first_sid >= cnt)) {
        if (lane == 0u) partials[ulong(row) * 257u + sid] = Q4ArgmaxPair{-INFINITY, 0xFFFFFFFFu};
        return;
    }

    threadgroup float x_sh[2048];
    device const float *xr = X + ulong(row) * 2048u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        uint f4 = i * 128u + tid;
        *reinterpret_cast<threadgroup float4 *>(x_sh + f4 * 4u) =
            *reinterpret_cast<device const float4 *>(xr + f4 * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    if (cnt <= 16384u) {
        device const uint32_t *ids = surv_ids + ulong(row) * 16384u;
        for (uint k = sid; k < cnt; k += 256u) {
            uint tok = ids[k];
            float l = q4_exact_dot_q8_0_row(W, tok, x_sh, lane);
            if (l > bv || (l == bv && tok < bi)) { bv = l; bi = tok; }
        }
    } else {
        const float thresh = tau[row].val;
        device const float *ub_row = ub + ulong(row) * V;
        for (uint tok = sid; tok < V; tok += 256u) {
            if (ub_row[tok] > thresh) {
                float l = q4_exact_dot_q8_0_row(W, tok, x_sh, lane);
                if (l > bv || (l == bv && tok < bi)) { bv = l; bi = tok; }
            }
        }
    }
    if (lane == 0u) partials[ulong(row) * 257u + sid] = Q4ArgmaxPair{bv, bi};
}

// Stage E (Q6_SOA32): Exact Q6_SOA32 verification on all survivors
kernel void lm_head_cs_verify_survivors_q6_soa32(
    device const uint4 *W_ql [[buffer(0)]],
    device const uint2 *W_qh [[buffer(1)]],
    device const half2 *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device const float *ub [[buffer(4)]],
    device const Q4ArgmaxPair *tau [[buffer(5)]],
    device const uint32_t *surv_cnt [[buffer(6)]],
    device const uint32_t *surv_ids [[buffer(7)]],
    device Q4ArgmaxPair *partials [[buffer(8)]],
    constant uint32_t &V [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id.y;
    const uint tg_first_sid = tg_id.x * 4u;
    const uint sid = tg_first_sid + sg;
    const uint cnt = surv_cnt[row];

    if (tg_id.x == 0u && tid == 0u) {
        partials[ulong(row) * 257u + 256u] = tau[row];
    }
    if (cnt == 0u || (cnt <= 16384u && tg_first_sid >= cnt)) {
        if (lane == 0u) partials[ulong(row) * 257u + sid] = Q4ArgmaxPair{-INFINITY, 0xFFFFFFFFu};
        return;
    }

    threadgroup float x_sh[2048];
    device const float *xr = X + ulong(row) * 2048u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        uint f4 = i * 128u + tid;
        *reinterpret_cast<threadgroup float4 *>(x_sh + f4 * 4u) =
            *reinterpret_cast<device const float4 *>(xr + f4 * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    if (cnt <= 16384u) {
        device const uint32_t *ids = surv_ids + ulong(row) * 16384u;
        for (uint k = sid; k < cnt; k += 256u) {
            uint tok = ids[k];
            float l = q4_exact_dot_q6_soa32_row(W_ql, W_qh, W_sc, tok, x_sh, lane);
            if (l > bv || (l == bv && tok < bi)) { bv = l; bi = tok; }
        }
    } else {
        const float thresh = tau[row].val;
        device const float *ub_row = ub + ulong(row) * V;
        for (uint tok = sid; tok < V; tok += 256u) {
            if (ub_row[tok] > thresh) {
                float l = q4_exact_dot_q6_soa32_row(W_ql, W_qh, W_sc, tok, x_sh, lane);
                if (l > bv || (l == bv && tok < bi)) { bv = l; bi = tok; }
            }
        }
    }
    if (lane == 0u) partials[ulong(row) * 257u + sid] = Q4ArgmaxPair{bv, bi};
}

// ============================================================================
// 16. Online WHT_32 + Symmetric 5-bit SOA32 (WHT_Q5_SOA32 = 105, 5.5 bpw!)
//     Plane 0: uint4 ql (16B/32), Plane 1: uint qh (4B/32), Plane 2: half sc (2B/32)
//     Inline 5-instruction q4_fwht32 in SMEM -> ZERO extra DRAM pass, -450 MB/tok!
// ============================================================================
template <uint M_T>
inline void matvec_wht_q5_soa32_impl(
    device const uint4 *W_ql,
    device const uint  *W_qh,
    device const half  *W_sc,
    device const float *X,
    device float *Y,
    constant Q4MatmulParams &p,
    threadgroup half  *x_sh,
    threadgroup float *x_bias,
    uint tg_id,
    uint tid,
    uint lane,
    uint sg
) {
    const uint nsb = p.K >> 5; // 64 (K=2048) or 128 (K=4096)
    if (M_T <= 2u && nsb <= 128u) {
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            uint rm = (M_T == 1u) ? 0u : min(m, p.M - 1u);
            device const float *xr = X + ulong(rm) * p.in_stride + p.in_offset;
            for (uint sb = sg; sb < nsb; sb += 4u) {
                float xv = xr[sb * 32u + lane];
                half xh16 = half(q4_fwht32(xv, lane));
                x_sh[(m * nsb + sb) * 34u + lane] = xh16;
                float s = simd_sum(float(xh16));
                if (lane == 0u) x_bias[m * nsb + sb] = -16.0f * s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (M_T == 1u) {
            const uint base_row = tg_id * 16u + sg * 4u;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint row = base_row + r;
                if (row >= p.N) break;
                float acc = 0.0f;
                for (uint sb = lane; sb < nsb; sb += 32u) {
                    const ulong idx = ulong(row) * nsb + sb;
                    const uint4 ql = W_ql[idx];
                    const uint  qh = W_qh[idx];
                    const half  sc = W_sc[idx];
                    threadgroup const half *xp = x_sh + sb * 34u;
                    half dq = 0.0h;
                    #pragma unroll
                    for (uint w = 0u; w < 4u; ++w) {
                        half4 xa = *reinterpret_cast<threadgroup const half4 *>(xp + w * 4u);
                        half4 xb = *reinterpret_cast<threadgroup const half4 *>(xp + 16u + w * 4u);
                        uint q = ql[w];
                        uint h0 = (qh >> (w * 4u)) & 0x0Fu;
                        uint h1 = (qh >> (16u + w * 4u)) & 0x0Fu;
                        uchar4 qa = as_type<uchar4>((q & 0x0F0F0F0Fu) | ((h0 * 0x02040810u) & 0x10101010u));
                        uchar4 qb = as_type<uchar4>(((q >> 4u) & 0x0F0F0F0Fu) | ((h1 * 0x02040810u) & 0x10101010u));
                        dq += q4_hdot4(half4(qa), xa) + q4_hdot4(half4(qb), xb);
                    }
                    acc = fma(float(sc), float(dq) + x_bias[sb], acc);
                }
                float v = simd_sum(acc);
                if (lane == 0u) {
                    ulong out_i = p.col_offset + row;
                    if (p.add_to_out) Y[out_i] += v; else Y[out_i] = v;
                }
            }
            return;
        }

        const uint row0 = tg_id * 8u + sg * 2u;
        for (uint r = 0u; r < 2u; ++r) {
            const uint row = row0 + r;
            if (row >= p.N) break;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint sb = lane; sb < nsb; sb += 32u) {
                const ulong idx = ulong(row) * nsb + sb;
                const uint4 ql = W_ql[idx];
                const uint  qh = W_qh[idx];
                const half  sc = W_sc[idx];
                threadgroup const half *xp0 = x_sh + sb * 34u;
                threadgroup const half *xp1 = x_sh + (nsb + sb) * 34u;
                half dq0 = 0.0h, dq1 = 0.0h;
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    uint q = ql[w];
                    uint h0 = (qh >> (w * 4u)) & 0x0Fu;
                    uint h1 = (qh >> (16u + w * 4u)) & 0x0Fu;
                    half4 qa = half4(as_type<uchar4>((q & 0x0F0F0F0Fu) | ((h0 * 0x02040810u) & 0x10101010u)));
                    half4 qb = half4(as_type<uchar4>(((q >> 4u) & 0x0F0F0F0Fu) | ((h1 * 0x02040810u) & 0x10101010u)));
                    dq0 += q4_hdot4(qa, *reinterpret_cast<threadgroup const half4 *>(xp0 + w * 4u))
                         + q4_hdot4(qb, *reinterpret_cast<threadgroup const half4 *>(xp0 + 16u + w * 4u));
                    dq1 += q4_hdot4(qa, *reinterpret_cast<threadgroup const half4 *>(xp1 + w * 4u))
                         + q4_hdot4(qb, *reinterpret_cast<threadgroup const half4 *>(xp1 + 16u + w * 4u));
                }
                acc0 = fma(float(sc), float(dq0) + x_bias[sb], acc0);
                acc1 = fma(float(sc), float(dq1) + x_bias[nsb + sb], acc1);
            }
            float v0 = simd_sum(acc0), v1 = simd_sum(acc1);
            if (lane == 0u) {
                ulong i0 = p.col_offset + row;
                if (p.add_to_out) Y[i0] += v0; else Y[i0] = v0;
                if (1u < p.M) {
                    ulong i1 = ulong(p.row_stride) + p.col_offset + row;
                    if (p.add_to_out) Y[i1] += v1; else Y[i1] = v1;
                }
            }
        }
        return;
    }

    (void)tid;
    const uint row0 = tg_id * 8u + sg * 2u;
    for (uint r = 0u; r < 2u; ++r) {
        const uint row = row0 + r;
        if (row >= p.N) break;
        float acc[M_T];
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) acc[m] = 0.0f;
        for (uint sb = 0u; sb < nsb; ++sb) {
            const ulong idx = ulong(row) * nsb + sb;
            const uint4 ql = W_ql[idx];
            const uint  qh = W_qh[idx];
            const float sc = float(W_sc[idx]);
            const uint j = lane & 15u;
            const uint byte_v = (ql[j >> 2] >> ((j & 3u) * 8u)) & 0xFFu;
            const uint lo4 = (lane < 16u) ? (byte_v & 0x0Fu) : (byte_v >> 4u);
            const uint q5  = lo4 | (((qh >> lane) & 1u) << 4u);
            const float wv = (float(int(q5) - 16)) * sc;
            #pragma unroll
            for (uint m = 0u; m < M_T; ++m) {
                uint rm = min(m, p.M - 1u);
                float xv = X[ulong(rm) * p.in_stride + p.in_offset + sb * 32u + lane];
                float xh = q4_fwht32(xv, lane);
                acc[m] = fma(wv, xh, acc[m]);
            }
        }
        #pragma unroll
        for (uint m = 0u; m < M_T; ++m) {
            float v = simd_sum(acc[m]);
            if (lane == 0u && m < p.M) {
                ulong out_i = ulong(m) * p.row_stride + p.col_offset + row;
                if (p.add_to_out) Y[out_i] += v; else Y[out_i] = v;
            }
        }
    }
}

#define DEFINE_WHT_Q5_MATVEC(M_VAL, XSH, XBIAS) kernel void matvec_wht_q5_soa32_m##M_VAL(     device const uint4 *W_ql [[buffer(0)]],     device const uint  *W_qh [[buffer(1)]],     device const half  *W_sc [[buffer(2)]],     device const float *X [[buffer(3)]],     device float *Y [[buffer(4)]],     constant Q4MatmulParams &p [[buffer(5)]],     uint tg [[threadgroup_position_in_grid]],     uint tid [[thread_index_in_threadgroup]],     uint lane [[thread_index_in_simdgroup]],     uint sg [[simdgroup_index_in_threadgroup]] ) {     threadgroup half  x_sh[XSH];     threadgroup float x_bias[XBIAS];     matvec_wht_q5_soa32_impl<M_VAL##u>(W_ql, W_qh, W_sc, X, Y, p, x_sh, x_bias, tg, tid, lane, sg); }

DEFINE_WHT_Q5_MATVEC(1, 128 * 34, 128)
DEFINE_WHT_Q5_MATVEC(2, 2 * 128 * 34, 256)
DEFINE_WHT_Q5_MATVEC(4, 4, 4)
DEFINE_WHT_Q5_MATVEC(8, 4, 4)

kernel void gemm_wht_q5_soa32_m8_mma(
    device const uint4 *W_ql [[buffer(0)]],
    device const uint  *W_qh [[buffer(1)]],
    device const half  *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    constant Q4MatmulParams &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id * 32u;
    if (n0 >= p.N) return;

    threadgroup uint smem[1440];
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (8u * 72u);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_n = sg * 8u;

    const uint b_r = tid >> 2;
    const uint b_k = (tid >> 1) & 1u;
    const uint b_h = tid & 1u;
    const uint gn_b = n0 + b_r;
    const uint nsb = p.K >> 5;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        #pragma unroll
        for (uint bi = 0u; bi < 4u; ++bi) {
            uint blk_id = sg * 4u + bi;
            uint r = blk_id >> 1;
            uint bk = blk_id & 1u;
            float xv = (r < p.M) ? X[ulong(r) * p.in_stride + p.in_offset + k0 + bk * 32u + lane] : 0.0f;
            A_tile[r * 72u + bk * 32u + lane] = half(q4_fwht32(xv, lane));
        }

        threadgroup half *bd = B_tile + b_r * 72u + b_k * 32u + b_h * 16u;
        if (gn_b < p.N) {
            const ulong idx = ulong(gn_b) * nsb + (k0 >> 5) + b_k;
            const uint4 ql = W_ql[idx];
            const uint  qh_half = b_h ? (W_qh[idx] >> 16u) : W_qh[idx];
            const half  sc = W_sc[idx];
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint q = b_h ? ((ql[w] >> 4u) & 0x0F0F0F0Fu) : (ql[w] & 0x0F0F0F0Fu);
                uint hw = (qh_half >> (w * 4u)) & 0x0Fu;
                uchar4 q5 = as_type<uchar4>(q | ((hw * 0x02040810u) & 0x10101010u));
                *reinterpret_cast<threadgroup half4 *>(bd + w * 4u) = (half4(q5) - 16.0h) * sc;
            }
        } else {
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) *reinterpret_cast<threadgroup half4 *>(bd + w * 4u) = half4(0.0h);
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
        if (c_r < p.M) {
            ulong row_base = ulong(c_r) * p.row_stride + p.col_offset + n0 + c_c;
            threadgroup const float *src = C_tile + c_r * 32u + c_c;
            if (n0 + c_c + 4u <= p.N) {
                float4 v = *reinterpret_cast<threadgroup const float4 *>(src);
                device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base);
                if (p.add_to_out) *dst += v; else *dst = v;
            } else {
                for (uint i = 0u; i < 4u; ++i) {
                    if (n0 + c_c + i < p.N) {
                        float v = src[i];
                        if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                    }
                }
            }
        }
    }
}

kernel void gemm_wht_q5_soa32_64x64(
    device const uint4 *W_ql [[buffer(0)]],
    device const uint  *W_qh [[buffer(1)]],
    device const half  *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    constant Q4MatmulParams &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.y * 64u;
    const uint n0 = tg_id.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup uint smem[4608];
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (64u * 72u);

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;

    const uint b_r  = tid >> 2;
    const uint b_sb = (tid >> 1) & 1u;
    const uint b_w  = tid & 1u;
    const uint gn_b = n0 + b_r;
    const uint nsb  = p.K >> 5;
    device const uint2 *W_ql_u2 = reinterpret_cast<device const uint2 *>(W_ql);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        #pragma unroll
        for (uint bi = 0u; bi < 16u; ++bi) {
            uint blk_id = sg + bi * 8u;
            uint r = blk_id >> 1;
            uint bk = blk_id & 1u;
            uint gm = m0 + r;
            float xv = (gm < p.M) ? X[ulong(gm) * p.in_stride + p.in_offset + k0 + bk * 32u + lane] : 0.0f;
            A_tile[r * 72u + bk * 32u + lane] = half(q4_fwht32(xv, lane));
        }

        threadgroup half *bd = B_tile + b_r * 72u + b_sb * 32u + b_w * 8u;
        if (gn_b < p.N) {
            const ulong idx = ulong(gn_b) * nsb + (k0 >> 5) + b_sb;
            const uint2 ql2 = W_ql_u2[idx * 2u + b_w];
            const uint  qh  = W_qh[idx];
            const half  sc  = W_sc[idx];
            const uint qh_lo = qh >> (b_w * 8u);
            const uint qh_hi = qh >> (16u + b_w * 8u);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                uint w = ql2[i];
                uint hw0 = (qh_lo >> (i * 4u)) & 0x0Fu;
                uint hw1 = (qh_hi >> (i * 4u)) & 0x0Fu;
                uchar4 lo4 = as_type<uchar4>((w & 0x0F0F0F0Fu) | ((hw0 * 0x02040810u) & 0x10101010u));
                uchar4 hi4 = as_type<uchar4>(((w >> 4u) & 0x0F0F0F0Fu) | ((hw1 * 0x02040810u) & 0x10101010u));
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u)       = (half4(lo4) - 16.0h) * sc;
                *reinterpret_cast<threadgroup half4 *>(bd + 16u + i * 4u) = (half4(hi4) - 16.0h) * sc;
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u)       = half4(0.0h);
                *reinterpret_cast<threadgroup half4 *>(bd + 16u + i * 4u) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, A_tile + (sg_m + 0u) * 72u + ks, 72u);
            simdgroup_load(a1, A_tile + (sg_m + 8u) * 72u + ks, 72u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, B_tile + (sg_n + j * 8u) * 72u + ks, 72u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc[0][j], a0, bj, acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], a1, bj, acc[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    const uint c_r = tid >> 3;
    const uint c_col0 = (tid & 7u) * 8u;
    #pragma unroll
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        if ((sg >> 2) == half_m) {
            uint loc_m = ((sg >> 1) & 1u) * 16u;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], C_tile + (loc_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gm_c = m0 + half_m * 32u + c_r;
        if (gm_c < p.M) {
            ulong row_base = ulong(gm_c) * p.row_stride + p.col_offset + n0 + c_col0;
            threadgroup const float *src = C_tile + c_r * 64u + c_col0;
            if (n0 + c_col0 + 8u <= p.N) {
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    float4 v = *reinterpret_cast<threadgroup const float4 *>(src + i * 4u);
                    device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base + i * 4u);
                    if (p.add_to_out) *dst += v; else *dst = v;
                }
            } else {
                for (uint i = 0u; i < 8u; ++i) {
                    if (n0 + c_col0 + i < p.N) {
                        float v = src[i];
                        if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                    }
                }
            }
        }
        if (half_m == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gemm_wht_q5_soa32_tiled(
    device const uint4 *W_ql [[buffer(0)]],
    device const uint  *W_qh [[buffer(1)]],
    device const half  *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    constant Q4MatmulParams &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tg_id.y * 32u;
    const uint n0 = tg_id.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup uint smem[32 * 64];
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (32u * 40u);

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint b_r = tid >> 1;
    const uint b_h = tid & 1u;
    const uint gn_b = n0 + b_r;
    const uint nsb = p.K >> 5;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        #pragma unroll
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint r = sg * 8u + ri;
            uint gm = m0 + r;
            float xv = (gm < p.M) ? X[ulong(gm) * p.in_stride + p.in_offset + k0 + lane] : 0.0f;
            A_tile[r * 40u + lane] = half(q4_fwht32(xv, lane));
        }

        threadgroup half *bd = B_tile + b_r * 40u + b_h * 16u;
        if (gn_b < p.N) {
            const ulong idx = ulong(gn_b) * nsb + (k0 >> 5);
            const uint4 ql = W_ql[idx];
            const uint  qh_half = b_h ? (W_qh[idx] >> 16u) : W_qh[idx];
            const half  sc = W_sc[idx];
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint q = b_h ? ((ql[w] >> 4u) & 0x0F0F0F0Fu) : (ql[w] & 0x0F0F0F0Fu);
                uint hw = (qh_half >> (w * 4u)) & 0x0Fu;
                uchar4 q5 = as_type<uchar4>(q | ((hw * 0x02040810u) & 0x10101010u));
                *reinterpret_cast<threadgroup half4 *>(bd + w * 4u) = (half4(q5) - 16.0h) * sc;
            }
        } else {
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) *reinterpret_cast<threadgroup half4 *>(bd + w * 4u) = half4(0.0h);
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

    threadgroup float *C_tile = reinterpret_cast<threadgroup float *>(smem);
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], C_tile + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_r = tid >> 2;
    const uint c_col0 = (tid & 3u) * 16u;
    const uint gm_c = m0 + c_r;
    if (gm_c < p.M) {
        ulong row_base = ulong(gm_c) * p.row_stride + p.col_offset + n0 + c_col0;
        threadgroup const float *src = C_tile + c_r * 64u + c_col0;
        if (n0 + c_col0 + 16u <= p.N) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                float4 v = *reinterpret_cast<threadgroup const float4 *>(src + i * 4u);
                device float4 *dst = reinterpret_cast<device float4 *>(Y + row_base + i * 4u);
                if (p.add_to_out) *dst += v; else *dst = v;
            }
        } else {
            for (uint i = 0u; i < 16u; ++i) {
                if (n0 + c_col0 + i < p.N) {
                    float v = src[i];
                    if (p.add_to_out) Y[row_base + i] += v; else Y[row_base + i] = v;
                }
            }
        }
    }
}

// ============================================================================
// 17. Fused Q8_0 MMA HC Down + SiLU/Inject for M=3..8 (BM=8, BN=8, BK=128)
//     Grid: (ceil(N/8), 1, 1) = 33 TGs of 128 threads (4-way K-split -> all 24 cores!)
//     Eliminates 80 hc_low_silu_inject launches + 80 barriers!
// ============================================================================
kernel void gemm_q8_0_m8_mma_hc_down_silu(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *low [[buffer(2)]],
    device float *weights [[buffer(3)]],
    constant Q4MatmulParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id * 8u;
    if (n0 >= p.N) return;

    threadgroup uint smem[1088]; // A[8][136] + B[8][136] = 4352 B; epilogue C_part[4][8][8] = 1024 B
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (8u * 136u);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_k = sg * 32u;

    const uint a_r = tid >> 4;
    const uint a_c = (tid & 15u) * 8u;
    const uint b_r = tid >> 4;
    const uint b_k = (tid >> 2) & 3u;
    const uint b_q = (tid & 3u) * 8u;
    const uint gn_b = n0 + b_r;
    const uint nb = p.K >> 5;
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(W);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        if (a_r < p.M) {
            device const float *xp = X + ulong(a_r) * p.in_stride + p.in_offset + k0 + a_c;
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 136u + a_c)      = half4(*reinterpret_cast<device const float4 *>(xp));
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 136u + a_c + 4u) = half4(*reinterpret_cast<device const float4 *>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 136u + a_c)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 136u + a_c + 4u) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 136u + b_k * 32u + b_q;
        if (gn_b < p.N) {
            device const BlockQ8_0 &blk = W_blk[ulong(gn_b) * nb + (k0 >> 5) + b_k];
            half d = blk.d;
            packed_char4 q0 = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_q);
            packed_char4 q1 = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_q + 4u);
            *reinterpret_cast<threadgroup half4 *>(bd)      = half4(q0) * d;
            *reinterpret_cast<threadgroup half4 *>(bd + 4u) = half4(q1) * d;
        } else {
            *reinterpret_cast<threadgroup half4 *>(bd)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(bd + 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, b0;
            simdgroup_load(a0, A_tile + sg_k + ks, 136u);
            simdgroup_load(b0, B_tile + sg_k + ks, 136u, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(acc, a0, b0, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C_part = reinterpret_cast<threadgroup float *>(smem);
    simdgroup_store(acc, C_part + sg * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const uint c_r = tid >> 3;
        const uint c_c = tid & 7u;
        const uint col = n0 + c_c;
        if (c_r < p.M && col < p.N) {
            float v = (C_part[0u * 64u + tid] + C_part[1u * 64u + tid])
                    + (C_part[2u * 64u + tid] + C_part[3u * 64u + tid]);
            if (col < Q4_HC_RANK) {
                low[ulong(c_r) * p.row_stride + col] = q4_silu(v * 0.25f);
            } else {
                weights[ulong(c_r) * Q4_HC_STREAMS + (col - Q4_HC_RANK)] = 2.0f * q4_sigmoid(v * 0.25f);
            }
        }
    }
}

// ============================================================================
// 18. High-Occupancy Split-K FP16 MMA Kernels for M=3..8 Batched Decode
// ============================================================================

// Split-K Q8_0 MMA (BM=8, BN=16, BK=64, 3.4 KB SMEM, 8-lane coalesced Q8_0 loads!)
// Grid: (ceil(N/16), split_k, 1) of 128 threads -> writes part[split_k, M, N]
kernel void gemm_q8_0_m8_mma_splitk_bn16(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *part [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]],
    constant uint32_t &split_k [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id.x * 16u;
    const uint sk = tg_id.y;
    if (n0 >= p.N || sk >= split_k) return;

    const uint k_per = p.K / split_k;
    const uint k_beg = sk * k_per;
    const uint k_end = k_beg + k_per;

    threadgroup uint smem[864]; // A[8][72] (1152B) + B[16][72] (2304B) = 3456 B
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (8u * 72u);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_n = (sg & 1u) * 8u;
    const uint sg_k = (sg >> 1) * 32u;

    const uint a_r = tid >> 4;
    const uint a_c = (tid & 15u) * 4u;
    const uint b_r = tid >> 3;         // 0..15
    const uint b_k = (tid >> 2) & 1u;  // 0..1
    const uint b_q = (tid & 3u) * 8u;  // 0,8,16,24 (8 contiguous lanes per row!)
    const uint gn_b = n0 + b_r;
    const uint nb = p.K >> 5;
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(W);

    for (uint k0 = k_beg; k0 < k_end; k0 += 64u) {
        if (a_r < p.M) {
            float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(a_r) * p.in_stride + p.in_offset + k0 + a_c);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(xv);
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 72u + b_k * 32u + b_q;
        if (gn_b < p.N) {
            device const BlockQ8_0 &blk = W_blk[ulong(gn_b) * nb + (k0 >> 5) + b_k];
            half d = blk.d;
            packed_char4 q0 = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_q);
            packed_char4 q1 = *reinterpret_cast<device const packed_char4 *>(blk.qs + b_q + 4u);
            *reinterpret_cast<threadgroup half4 *>(bd)      = half4(q0) * d;
            *reinterpret_cast<threadgroup half4 *>(bd + 4u) = half4(q1) * d;
        } else {
            *reinterpret_cast<threadgroup half4 *>(bd)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(bd + 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, b0;
            simdgroup_load(a0, A_tile + sg_k + ks, 72u);
            simdgroup_load(b0, B_tile + sg_n * 72u + sg_k + ks, 72u, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(acc, a0, b0, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C0 = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *C1 = C0 + (8u * 16u);
    simdgroup_store(acc, ((sg >> 1) == 0u ? C0 : C1) + sg_n, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const uint c_r = tid >> 2;
        const uint c_c = (tid & 3u) * 4u;
        if (c_r < p.M) {
            float4 v = *reinterpret_cast<threadgroup const float4 *>(C0 + c_r * 16u + c_c)
                     + *reinterpret_cast<threadgroup const float4 *>(C1 + c_r * 16u + c_c);
            ulong base = (ulong(sk) * p.M + c_r) * p.N + n0 + c_c;
            if (n0 + c_c + 4u <= p.N) {
                *reinterpret_cast<device float4 *>(part + base) = v;
            } else {
                float arr[4] = {v.x, v.y, v.z, v.w};
                for (uint i = 0u; i < 4u; ++i)
                    if (n0 + c_c + i < p.N) part[base + i] = arr[i];
            }
        }
    }
}

// Split-K Q8_0 MMA (BM=8, BN=32, BK=64, 5.7 KB SMEM)
// Grid: (ceil(N/32), split_k, 1) of 128 threads -> writes part[split_k, M, N]
kernel void gemm_q8_0_m8_mma_splitk_bn32(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *part [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]],
    constant uint32_t &split_k [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id.x * 32u;
    const uint sk = tg_id.y;
    if (n0 >= p.N || sk >= split_k) return;

    const uint k_per = p.K / split_k;
    const uint k_beg = sk * k_per;
    const uint k_end = k_beg + k_per;

    threadgroup uint smem[1440]; // 5760 B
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
    const uint nb = p.K >> 5;
    device const BlockQ8_0 *W_blk = reinterpret_cast<device const BlockQ8_0 *>(W);

    for (uint k0 = k_beg; k0 < k_end; k0 += 64u) {
        if (a_r < p.M) {
            float4 xv = *reinterpret_cast<device const float4 *>(X + ulong(a_r) * p.in_stride + p.in_offset + k0 + a_c);
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(xv);
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 72u + b_k * 32u + b_h * 16u;
        if (gn_b < p.N) {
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
        if (c_r < p.M) {
            ulong base = (ulong(sk) * p.M + c_r) * p.N + n0 + c_c;
            if (n0 + c_c + 4u <= p.N) {
                *reinterpret_cast<device float4 *>(part + base) =
                    *reinterpret_cast<threadgroup const float4 *>(C_tile + c_r * 32u + c_c);
            } else {
                for (uint i = 0u; i < 4u; ++i)
                    if (n0 + c_c + i < p.N) part[base + i] = C_tile[c_r * 32u + c_c + i];
            }
        }
    }
}

// Deterministic vectorized Split-K reduction: part[split_k, M, N] -> Y[M, row_stride]
// Grid: (ceil(N/256), M, 1) of 64 threads (4 floats/thread)
kernel void gemm_splitk_reduce(
    device const float *part [[buffer(0)]],
    device float *Y [[buffer(1)]],
    constant Q4MatmulParams &p [[buffer(2)]],
    constant uint32_t &split_k [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tg_id.y;
    const uint col = (tg_id.x * 64u + tid) * 4u;
    if (m >= p.M || col >= p.N) return;
    const ulong stride = ulong(p.M) * p.N;
    if (col + 4u <= p.N) {
        float4 sum = float4(0.0f);
        for (uint sk = 0u; sk < split_k; ++sk) {
            sum += *reinterpret_cast<device const float4 *>(part + ulong(sk) * stride + ulong(m) * p.N + col);
        }
        device float4 *dst = reinterpret_cast<device float4 *>(Y + ulong(m) * p.row_stride + p.col_offset + col);
        if (p.add_to_out) *dst += sum; else *dst = sum;
    } else {
        for (uint i = 0u; i < 4u && col + i < p.N; ++i) {
            float sum = 0.0f;
            for (uint sk = 0u; sk < split_k; ++sk) {
                sum += part[ulong(sk) * stride + ulong(m) * p.N + col + i];
            }
            ulong dst_idx = ulong(m) * p.row_stride + p.col_offset + col + i;
            if (p.add_to_out) Y[dst_idx] += sum; else Y[dst_idx] = sum;
        }
    }
}

// Deterministic Split-K reduction + fused HC Down SiLU / Inject weights
// Grid: (M, 1, 1) of 256 threads
kernel void hc_down_splitk_reduce_silu(
    device const float *part [[buffer(0)]],
    device float *low [[buffer(1)]],
    device float *weights [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]],
    constant uint32_t &split_k [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (m >= p.M) return;
    const ulong stride = ulong(p.M) * p.N;
    for (uint col = tid; col < p.N; col += 256u) {
        float v = 0.0f;
        for (uint sk = 0u; sk < split_k; ++sk) {
            v += part[ulong(sk) * stride + ulong(m) * p.N + col];
        }
        if (col < Q4_HC_RANK) {
            low[ulong(m) * p.row_stride + col] = q4_silu(v * 0.25f);
        } else {
            weights[ulong(m) * Q4_HC_STREAMS + (col - Q4_HC_RANK)] = 2.0f * q4_sigmoid(v * 0.25f);
        }
    }
}

// Split-K F32->FP16 MMA (BM=8, BN=32, BK=64, 5.7 KB SMEM) for MoE router [256, 2048]
// Grid: (ceil(N/32), split_k, 1) of 128 threads -> writes part[split_k, M, N]
kernel void gemm_f32_m8_mma_splitk_bn32(
    device const float *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *part [[buffer(2)]],
    constant Q4MatmulParams &p [[buffer(3)]],
    constant uint32_t &split_k [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tg_id.x * 32u;
    const uint sk = tg_id.y;
    if (n0 >= p.N || sk >= split_k) return;

    const uint k_per = p.K / split_k;
    const uint k_beg = sk * k_per;
    const uint k_end = k_beg + k_per;

    threadgroup uint smem[1440];
    threadgroup half *A_tile = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tile = A_tile + (8u * 72u);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_n = sg * 8u;
    const uint a_r = tid >> 4;
    const uint a_c = (tid & 15u) * 4u;
    const uint b_r = tid >> 2;
    const uint b_c = (tid & 3u) * 16u;
    const uint gn_b = n0 + b_r;

    for (uint k0 = k_beg; k0 < k_end; k0 += 64u) {
        if (a_r < p.M) {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) =
                half4(*reinterpret_cast<device const float4 *>(X + ulong(a_r) * p.in_stride + p.in_offset + k0 + a_c));
        } else {
            *reinterpret_cast<threadgroup half4 *>(A_tile + a_r * 72u + a_c) = half4(0.0h);
        }

        threadgroup half *bd = B_tile + b_r * 72u + b_c;
        if (gn_b < p.N) {
            device const float *wp = W + ulong(gn_b) * p.K + k0 + b_c;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                *reinterpret_cast<threadgroup half4 *>(bd + i * 4u) =
                    half4(*reinterpret_cast<device const float4 *>(wp + i * 4u));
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
        if (c_r < p.M && n0 + c_c + 4u <= p.N) {
            *reinterpret_cast<device float4 *>(part + (ulong(sk) * p.M + c_r) * p.N + n0 + c_c) =
                *reinterpret_cast<threadgroup const float4 *>(C_tile + c_r * 32u + c_c);
        }
    }
}

