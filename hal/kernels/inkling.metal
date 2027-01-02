#include "qwen4_common.h"
#include "inkling_abi.h"

// ============================================================================
// Inkling 2 (loop) kernels. Activations are f32; K and V are stored as f16.
// Row-parallel kernels: every one works for any number of rows M.
// ============================================================================

constant float kIq4Values[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

struct BlockIQ4_NL {
    half d;
    uchar qs[16];
};

inline float4 ink_sigmoid(float4 x) { return 1.0f / (1.0f + exp(-x)); }

// The row and the first of the two neighbouring columns that a SIMD lane holds of an 8x8 matrix.
inline uint ink_lane_row(uint lane) { return ((lane >> 2) & 4u) + ((lane >> 1) & 3u); }
inline uint ink_lane_col(uint lane) { return ((lane >> 2) & 2u) * 2u + (lane & 1u) * 2u; }
// Sum over the four lanes that hold one row.
template <typename T>
inline T ink_row_sum(T v) {
    v += simd_shuffle_xor(v, 1);
    return v + simd_shuffle_xor(v, 8);
}

// ----------------------------------------------------------------------------
// RMS norm of [M, 2304], optionally scaled by a weight vector.
// Grid: (M) TGs of 64 threads
// ----------------------------------------------------------------------------
kernel void ink_rms_norm(
    device const float4 *x [[buffer(0)]],
    device const float4 *w [[buffer(1)]],
    device float4 *out [[buffer(2)]],
    constant InkNormParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.M) return;
    const uint n4 = INK_HIDDEN / 4u;
    threadgroup float part[2];
    device const float4 *xr = x + ulong(row) * n4;
    float4 v[9];
    float ss = 0.0f;
    for (uint i = 0u; i < 9u; ++i) {
        v[i] = xr[i * 64u + tid];
        ss += dot(v[i], v[i]);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((part[0] + part[1]) / float(INK_HIDDEN) + p.eps);
    device float4 *dst = out + ulong(row) * n4;
    for (uint i = 0u; i < 9u; ++i) {
        const uint k = i * 64u + tid;
        dst[k] = p.has_weight ? v[i] * inv * w[k] : v[i] * inv;
    }
}

// ----------------------------------------------------------------------------
// Attention over depth: softmax-weighted sum of normalized states with a learned query.
// states: [slot][stride_rows][2304], already normalized. out: [query][stride_rows][2304].
// A thread takes 4 columns of a row and keeps them in registers, so every state is read once.
// Grid: (M, n_query) TGs of 576 threads
// ----------------------------------------------------------------------------
kernel void ink_mix(
    device const float4 *states [[buffer(0)]],
    device const float4 *cur [[buffer(1)]],
    device const float4 *query [[buffer(2)]],
    device float4 *out [[buffer(3)]],
    device const float *norm_w [[buffer(4)]],
    constant InkMixParams &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n_sg = INK_HIDDEN / 128u, n4 = INK_HIDDEN / 4u;
    threadgroup float4 part[n_sg];
    threadgroup float2 part_cur[n_sg];
    const uint row = tg_id.x, qi = tg_id.y;
    const float4 qv = query[ulong(qi) * n4 + tid];
    float4 s[INK_STATIC_MAX];
    #pragma unroll
    for (uint i = 0u; i < INK_STATIC_MAX; ++i) {
        s[i] = i < p.n_static ? states[(ulong(p.ids[i]) * p.stride_rows + row) * n4 + tid] : float4(0.0f);
    }
    const float4 c = p.has_cur ? cur[ulong(row) * n4 + tid] : float4(0.0f);
    const float4 dots = simd_sum(float4(dot(s[0], qv), dot(s[1], qv), dot(s[2], qv), dot(s[3], qv)));
    const float2 dots_cur = simd_sum(float2(dot(c, qv), dot(c, c)));
    if (lane == 0u) {
        part[sg] = dots;
        part_cur[sg] = dots_cur;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = 1.0f / sqrt(float(INK_HIDDEN));
    const float2 sum_cur = simd_sum(lane < n_sg ? part_cur[lane] : float2(0.0f));
    const float inv = rsqrt(sum_cur.y / float(INK_HIDDEN) + 1e-6f);
    const bool4 used = uint4(0u, 1u, 2u, 3u) < p.n_static;
    const float4 score = select(float4(-1e30f), simd_sum(lane < n_sg ? part[lane] : float4(0.0f)) * scale, used);
    const float own = p.has_cur ? sum_cur.x * inv * scale : -1e30f;
    const float top = max(own, max(max(score.x, score.y), max(score.z, score.w)));
    float4 w = select(float4(0.0f), exp(score - top), used);
    float w_own = p.has_cur ? exp(own - top) : 0.0f;
    const float norm = 1.0f / (w.x + w.y + w.z + w.w + w_own);
    w *= norm;
    w_own *= norm * inv;
    const float4 v = c * w_own + s[0] * w.x + s[1] * w.y + s[2] * w.z + s[3] * w.w;
    device float4 *dst = out + (ulong(qi) * p.stride_rows + row) * n4 + tid;
    if (!p.has_norm) {
        *dst = v;
        return;
    }
    const float ss = simd_sum(dot(v, v));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) part_cur[sg].x = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv2 = rsqrt(simd_sum(lane < n_sg ? part_cur[lane].x : 0.0f) / float(INK_HIDDEN) + 1e-6f);
    *dst = v * inv2 * reinterpret_cast<device const float4 *>(norm_w + p.norm_off[qi])[tid];
}

// ----------------------------------------------------------------------------
// Loop controllers: gate = down * [norm(cur); norm(message)], then
// out = cur - tanh(forget * gate) * cur + tanh(gain * gate) * message
// cur and out: [controller - first][stride_rows][2304]. message: [controller][stride_rows][2304].
// ----------------------------------------------------------------------------
// Few rows read the weights in half precision, laid out per layer as down [controller][64][4608], then gain and forget
// [controller][2][64][2304], so that neighbouring threads read neighbouring weights. ROWS rows share one read.
// Grid: (64 / 4, M / ROWS, count) TGs of 128 threads, one output per simdgroup
template <uint ROWS>
kernel void ink_ctrl_down(
    device const float4 *cur [[buffer(0)]],
    device const float4 *msg [[buffer(1)]],
    device const half4 *weights [[buffer(2)]],
    device float *gate [[buffer(3)]],
    constant InkCtrlParams &p [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint o = tg_id.x * 4u + sg, row0 = tg_id.y * ROWS, ci = tg_id.z, ctrl = p.first + ci;
    const uint n4 = INK_HIDDEN / 4u;
    device const half4 *w = weights + (ulong(ctrl) * INK_GATE_RANK + o) * 2u * n4;
    device const float4 *xc = cur + (ulong(p.shared_in ? 0u : ci) * p.stride_rows) * n4;
    device const float4 *xm = msg + (ulong(ctrl) * p.stride_rows) * n4;
    float4 s[ROWS];
    ulong at[ROWS];
    #pragma unroll
    for (uint m = 0u; m < ROWS; ++m) {
        s[m] = float4(0.0f);
        at[m] = ulong(min(row0 + m, p.M - 1u)) * n4;
    }
    for (uint k = lane; k < n4; k += 32u) {
        const float4 wc = float4(w[k]), wm = float4(w[n4 + k]);
        #pragma unroll
        for (uint m = 0u; m < ROWS; ++m) {
            const float4 a = xc[at[m] + k], b = xm[at[m] + k];
            s[m] += float4(dot(wc, a), dot(wm, b), dot(a, a), dot(b, b));
        }
    }
    #pragma unroll
    for (uint m = 0u; m < ROWS; ++m) {
        const float4 t = simd_sum(s[m]);
        if (lane == 0u && row0 + m < p.M) {
            gate[(ulong(ctrl) * p.stride_rows + row0 + m) * INK_GATE_RANK + o] =
                t.x * rsqrt(t.z / float(INK_HIDDEN) + 1e-6f) + t.y * rsqrt(t.w / float(INK_HIDDEN) + 1e-6f);
        }
    }
}

// Grid: (2304 / 128, M / ROWS, count) TGs of 32 threads, 4 outputs per thread
template <uint ROWS>
kernel void ink_ctrl_apply(
    device const float4 *cur [[buffer(0)]],
    device const float4 *msg [[buffer(1)]],
    device const half4 *weights [[buffer(2)]],
    device const float *gate [[buffer(3)]],
    constant InkCtrlParams &p [[buffer(4)]],
    device float4 *out [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row0 = tg_id.y * ROWS, ci = tg_id.z, ctrl = p.first + ci;
    const uint n4 = INK_HIDDEN / 4u, i = tg_id.x * 32u + tid;
    device const half4 *gw = weights + ulong(INK_CTRLS + ctrl) * INK_GATE_RANK * 2u * n4 + i;
    device const half4 *fw = gw + INK_GATE_RANK * n4;
    device const float *s = gate + (ulong(ctrl) * p.stride_rows + row0) * INK_GATE_RANK;
    float4 gain[ROWS], forget[ROWS];
    #pragma unroll
    for (uint m = 0u; m < ROWS; ++m) gain[m] = forget[m] = float4(0.0f);
    for (uint r = 0u; r < INK_GATE_RANK; r += 4u) {
        float4 v[ROWS];
        #pragma unroll
        for (uint m = 0u; m < ROWS; ++m) v[m] = *reinterpret_cast<device const float4 *>(s + m * INK_GATE_RANK + r);
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const float4 g = float4(gw[(r + k) * n4]), f = float4(fw[(r + k) * n4]);
            #pragma unroll
            for (uint m = 0u; m < ROWS; ++m) {
                gain[m] = fma(g, v[m][k], gain[m]);
                forget[m] = fma(f, v[m][k], forget[m]);
            }
        }
    }
    #pragma unroll
    for (uint m = 0u; m < ROWS; ++m) {
        if (row0 + m >= p.M) break;
        const float4 x = cur[(ulong(p.shared_in ? 0u : ci) * p.stride_rows + row0 + m) * n4 + i];
        out[(ulong(ci) * p.stride_rows + row0 + m) * n4 + i] =
            x - tanh(forget[m]) * x + tanh(gain[m]) * msg[(ulong(ctrl) * p.stride_rows + row0 + m) * n4 + i];
    }
}

#define INK_CTRL_KERNELS(SUFFIX, ROWS)                                                                                 \
    template [[host_name("ink_ctrl_down" SUFFIX)]] kernel void ink_ctrl_down<ROWS>(                                    \
        device const float4 *, device const float4 *, device const half4 *, device float *, constant InkCtrlParams &,  \
        uint3, uint, uint);                                                                                            \
    template [[host_name("ink_ctrl_apply" SUFFIX)]] kernel void ink_ctrl_apply<ROWS>(                                  \
        device const float4 *, device const float4 *, device const half4 *, device const float *,                      \
        constant InkCtrlParams &, device float4 *, uint3, uint);

INK_CTRL_KERNELS("", 1u)
INK_CTRL_KERNELS("_4", 4u)

// The same in three steps for prompts, with the matrix products left to gemm_f32_tiled:
// [norm(cur); norm(message)] as one row of 4608. Grid: (M, count) TGs of 64 threads
kernel void ink_ctrl_concat(
    device const float4 *cur [[buffer(0)]],
    device const float4 *msg [[buffer(1)]],
    device float4 *out [[buffer(2)]],
    constant InkCtrlParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id.x, ci = tg_id.y;
    if (row >= p.M) return;
    const uint n4 = INK_HIDDEN / 4u;
    threadgroup float2 part[2];
    device const float4 *xc = cur + (ulong(p.shared_in ? 0u : ci) * p.stride_rows + row) * n4;
    device const float4 *xm = msg + (ulong(p.first + ci) * p.stride_rows + row) * n4;
    float4 a[9], b[9];
    float2 ss = float2(0.0f);
    for (uint i = 0u; i < 9u; ++i) {
        a[i] = xc[i * 64u + tid];
        b[i] = xm[i * 64u + tid];
        ss += float2(dot(a[i], a[i]), dot(b[i], b[i]));
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 inv = rsqrt((part[0] + part[1]) / float(INK_HIDDEN) + 1e-6f);
    device float4 *dst = out + (ulong(ci) * p.stride_rows + row) * 2u * n4;
    for (uint i = 0u; i < 9u; ++i) {
        dst[i * 64u + tid] = a[i] * inv.x;
        dst[n4 + i * 64u + tid] = b[i] * inv.y;
    }
}

// gain and forget: products before tanh. The result is RMS-normalized with the weights at norm_off.
// Grid: (M, count) TGs of 64 threads
kernel void ink_ctrl_finish(
    device const float4 *cur [[buffer(0)]],
    device const float4 *msg [[buffer(1)]],
    device const float4 *gain [[buffer(2)]],
    device const float4 *forget [[buffer(3)]],
    device const float *weights [[buffer(4)]],
    device float4 *out [[buffer(5)]],
    constant InkCtrlParams &p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id.x, ci = tg_id.y;
    if (row >= p.M) return;
    const uint n4 = INK_HIDDEN / 4u;
    threadgroup float part[2];
    const ulong at = (ulong(ci) * p.stride_rows + row) * n4;
    device const float4 *xc = cur + (ulong(p.shared_in ? 0u : ci) * p.stride_rows + row) * n4;
    device const float4 *xm = msg + (ulong(p.first + ci) * p.stride_rows + row) * n4;
    device const float4 *w = reinterpret_cast<device const float4 *>(weights + p.norm_off[ci]);
    float4 v[9];
    float ss = 0.0f;
    for (uint i = 0u; i < 9u; ++i) {
        const uint k = i * 64u + tid;
        const float4 x = xc[k];
        v[i] = x - tanh(forget[at + k]) * x + tanh(gain[at + k]) * xm[k];
        ss += dot(v[i], v[i]);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((part[0] + part[1]) / float(INK_HIDDEN) + 1e-6f);
    for (uint i = 0u; i < 9u; ++i) out[at + i * 64u + tid] = v[i] * inv * w[i * 64u + tid];
}

// The part of a joined projection that a threadgroup belongs to.
inline uint ink_part(uint tg_id, constant InkProjParams &p) {
    uint part = 0u;
    while (part + 1u < p.n_parts && tg_id >= p.first[part + 1u]) ++part;
    return part;
}

// ----------------------------------------------------------------------------
// The Q8_0 projections of an attention layer for up to ROWS rows in one dispatch. A threadgroup makes 4 outputs of one part.
// With has_norm the input is RMS-normalized and scaled on the way: every simdgroup reads all of it anyway.
// Grid: (p.first[p.n_parts]) TGs of 64 threads
// ----------------------------------------------------------------------------
template <uint ROWS>
kernel void ink_proj(
    device const uchar *W [[buffer(0)]],
    device const float4 *X [[buffer(1)]],
    constant InkProjParams &p [[buffer(2)]],
    device float *y0 [[buffer(3)]],
    device float *y1 [[buffer(4)]],
    device float *y2 [[buffer(5)]],
    device float *y3 [[buffer(6)]],
    device float *y4 [[buffer(7)]],
    device float *y5 [[buffer(8)]],
    device float *y6 [[buffer(9)]],
    device float *y7 [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint nb = INK_HIDDEN / 32u, n4 = INK_HIDDEN / 4u, part = ink_part(tg_id, p);
    const uint n = (tg_id - p.first[part]) * 4u + sg * 2u, width = p.width[part], in = p.input[part];
    device float *outs[INK_PROJ_PARTS] = {y0, y1, y2, y3, y4, y5, y6, y7};
    device float *y = outs[part];
    device const BlockQ8_0 *w0 = reinterpret_cast<device const BlockQ8_0 *>(W + ulong(p.w_off[part]) * 32u) + ulong(n) * nb, *w1 = w0 + nb;
    device const float4 *norm = reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(W) + p.norm_off[in]);
    device const float4 *x[ROWS];
    float3 acc[ROWS]; // output, next output, squared norm of the input
    #pragma unroll
    for (uint m = 0u; m < ROWS; ++m) {
        x[m] = X + (ulong(in) * p.stride_rows + min(m, p.M - 1u)) * n4;
        acc[m] = float3(0.0f);
    }
    // 4 lanes share a block, so a simdgroup reads 8 neighbouring ones at once
    const uint l = lane & 3u;
    for (uint b = lane >> 2; b < nb; b += 8u) {
        const uint k = b * 8u + l * 2u;
        device const packed_char4 *q0 = reinterpret_cast<device const packed_char4 *>(w0[b].qs + l * 8u), *q1 = reinterpret_cast<device const packed_char4 *>(w1[b].qs + l * 8u);
        const float d0 = float(w0[b].d), d1 = float(w1[b].d);
        const float4 a0 = float4(q0[0]), b0 = float4(q0[1]), a1 = float4(q1[0]), b1 = float4(q1[1]);
        const float4 na = p.has_norm ? norm[k] : float4(1.0f), nc = p.has_norm ? norm[k + 1u] : float4(1.0f);
        #pragma unroll
        for (uint m = 0u; m < ROWS; ++m) {
            float4 xa = x[m][k], xb = x[m][k + 1u];
            const float ss = dot(xa, xa) + dot(xb, xb);
            xa *= na;
            xb *= nc;
            acc[m] += float3(d0 * (dot(a0, xa) + dot(b0, xb)), d1 * (dot(a1, xa) + dot(b1, xb)), ss);
        }
    }
    #pragma unroll
    for (uint m = 0u; m < ROWS; ++m) {
        const float3 v = simd_sum(acc[m]);
        const float inv = p.has_norm ? rsqrt(v.z / float(INK_HIDDEN) + p.eps) : 1.0f;
        if (lane < 2u && m < p.M) y[m * width + n + lane] = v[lane] * inv;
    }
}

template [[host_name("ink_proj_1")]] kernel void ink_proj<1u>(
    device const uchar *, device const float4 *, constant InkProjParams &, device float *, device float *, device float *, device float *,
    device float *, device float *, device float *, device float *, uint, uint, uint);
template [[host_name("ink_proj_2")]] kernel void ink_proj<2u>(
    device const uchar *, device const float4 *, constant InkProjParams &, device float *, device float *, device float *, device float *,
    device float *, device float *, device float *, device float *, uint, uint, uint);
template [[host_name("ink_proj_4")]] kernel void ink_proj<4u>(
    device const uchar *, device const float4 *, constant InkProjParams &, device float *, device float *, device float *, device float *,
    device float *, device float *, device float *, device float *, uint, uint, uint);

// The same for more rows through the matrix units, and for a single Q8_0 matrix of any width: a threadgroup makes 32 outputs
// of 8 rows. The weights enter the products as the integers they are, which half precision holds exactly, and the block
// scales follow in full precision. So a drafted row gets what it would get alone.
// Grid: (p.first[p.n_parts], M / 8) TGs of 128 threads
kernel void ink_proj_8(
    device const uchar *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    constant InkProjParams &p [[buffer(2)]],
    device float *y0 [[buffer(3)]],
    device float *y1 [[buffer(4)]],
    device float *y2 [[buffer(5)]],
    device float *y3 [[buffer(6)]],
    device float *y4 [[buffer(7)]],
    device float *y5 [[buffer(8)]],
    device float *y6 [[buffer(9)]],
    device float *y7 [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint kLd = 72u;
    const uint nb = p.inputs / 32u, part = ink_part(tg_id.x, p), m0 = tg_id.y * 8u;
    const uint n0 = (tg_id.x - p.first[part]) * 32u, width = p.width[part], in = p.input[part];
    device float *outs[INK_PROJ_PARTS] = {y0, y1, y2, y3, y4, y5, y6, y7};
    device float *y = outs[part];
    threadgroup float xt[8u * kLd];
    threadgroup half wt[32u * kLd];
    threadgroup float scales[2][32];
    threadgroup float squares[8];

    // A thread brings 4 inputs of one row and 16 weights of one output per step of 64 inputs.
    const uint row = tid >> 4, at = (tid & 15u) * 4u, out = tid >> 2, block = (tid >> 1) & 1u, side = tid & 1u;
    const bool live = m0 + row < p.M, used = n0 + out < width;
    device const float *x = X + (ulong(in) * p.stride_rows + m0 + (live ? row : 0u)) * p.inputs + at;
    device const float *norm = reinterpret_cast<device const float *>(W) + p.norm_off[in] + at;
    device const BlockQ8_0 *w = reinterpret_cast<device const BlockQ8_0 *>(W + ulong(p.w_off[part]) * 32u) + ulong(n0 + (used ? out : 0u)) * nb + block;
    threadgroup float4 *xd = reinterpret_cast<threadgroup float4 *>(xt + row * kLd + at);
    threadgroup half4 *wd = reinterpret_cast<threadgroup half4 *>(wt + out * kLd + block * 32u + side * 16u);
    const uint col = sg * 8u + ink_lane_col(lane); // the outputs this lane holds of its 8x8 result
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float ss = 0.0f;
    for (uint b = 0u; b < nb; b += 2u) {
        const float4 v = live ? *reinterpret_cast<device const float4 *>(x + b * 32u) : float4(0.0f);
        ss += dot(v, v);
        *xd = p.has_norm ? v * *reinterpret_cast<device const float4 *>(norm + b * 32u) : v;
        device const packed_char4 *q = reinterpret_cast<device const packed_char4 *>(w[b].qs + side * 16u);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) wd[i] = half4(q[i]);
        if (side == 0u) scales[block][out] = used ? float(w[b].d) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint k = h * 32u; k < h * 32u + 32u; k += 8u) {
                simdgroup_float8x8 a;
                simdgroup_half8x8 c;
                simdgroup_load(a, xt + k, kLd);
                simdgroup_load(c, wt + sg * 8u * kLd + k, kLd, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(sum, a, c, sum);
            }
            acc.thread_elements()[0] = fma(sum.thread_elements()[0], scales[h][col], acc.thread_elements()[0]);
            acc.thread_elements()[1] = fma(sum.thread_elements()[1], scales[h][col + 1u], acc.thread_elements()[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // A simdgroup holds the inputs of two rows: lanes 0 .. 15 and 16 .. 31.
    const float low = simd_sum(lane < 16u ? ss : 0.0f), high = simd_sum(lane < 16u ? 0.0f : ss);
    if (lane == 0u) {
        squares[sg * 2u] = low;
        squares[sg * 2u + 1u] = high;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = ink_lane_row(lane);
    if (m0 + r >= p.M) return;
    const float inv = p.has_norm ? rsqrt(squares[r] / float(p.inputs) + p.eps) : 1.0f;
    device float *dst = y + ulong(m0 + r) * width + n0;
    if (n0 + col < width) dst[col] = acc.thread_elements()[0] * inv;
    if (n0 + col + 1u < width) dst[col + 1u] = acc.thread_elements()[1] * inv;
}

// Router logits of up to 8 rows from an input that still needs its RMS norm.
// Grid: (128 / 4) TGs of 64 threads
kernel void ink_router_norm(
    device const float4 *W [[buffer(0)]],
    device const float4 *X [[buffer(1)]],
    device const float4 *norm [[buffer(2)]],
    device float *logits [[buffer(3)]],
    constant InkNormParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n = tg_id * 4u + sg * 2u, n4 = INK_HIDDEN / 4u;
    device const float4 *w0 = W + ulong(n) * n4, *w1 = w0 + n4;
    for (uint m = 0u; m < p.M; ++m) {
        float3 acc = float3(0.0f);
        for (uint k = lane; k < n4; k += 32u) {
            const float4 x = X[ulong(m) * n4 + k], xn = x * norm[k];
            acc += float3(dot(w0[k], xn), dot(w1[k], xn), dot(x, x));
        }
        acc = simd_sum(acc);
        if (lane < 2u) logits[m * INK_EXPERTS + n + lane] = acc[lane] * rsqrt(acc.z / float(INK_HIDDEN) + p.eps);
    }
}

// ----------------------------------------------------------------------------
// Queries and relative features, in place: channel scale, clip to an L2 norm, position factor.
// Grid: (24 heads, M) TGs of 32 threads
// ----------------------------------------------------------------------------
kernel void ink_q_prep(
    device float *Q [[buffer(0)]],
    device float *R [[buffer(1)]],
    device const float *q_clip [[buffer(2)]],
    device const float *r_clip [[buffer(3)]],
    device const InkRow *rows [[buffer(4)]],
    constant InkVisitParams &p [[buffer(5)]],
    constant float &rel_clip [[buffer(6)]],
    constant uint &is_full [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg_id.x, row = tg_id.y;
    if (row >= p.M) return;
    const float tau = is_full ? rows[row].tau : 1.0f;
    device float4 *q = reinterpret_cast<device float4 *>(Q + ulong(row) * INK_Q_DIM + h * INK_HEAD_DIM);
    const float4 v = q[lane] * reinterpret_cast<device const float4 *>(q_clip + h * INK_HEAD_DIM)[lane];
    const float n = sqrt(simd_sum(dot(v, v)));
    q[lane] = v * (p.clip / max(n, p.clip) * tau);

    device float *r = R + ulong(row) * INK_REL_DIM + h * INK_REL;
    const float u = lane < INK_REL ? r[lane] * r_clip[h * INK_REL + lane] : 0.0f;
    const float rn = sqrt(simd_sum(u * u));
    if (lane < INK_REL) r[lane] = u * (rel_clip / max(rn, rel_clip) * tau);
}

// ----------------------------------------------------------------------------
// Short convolution over time, kernel 4, history of 3 raw inputs per channel.
// ----------------------------------------------------------------------------
// x at t - back, for the 4 channels at ch. back is 0..3.
inline float4 ink_past(device const float *X, device const float *hist, uint row, uint idx, uint stride, uint ch, uint back) {
    if (idx >= back) return *reinterpret_cast<device const float4 *>(X + ulong(row - back) * stride + ch);
    const uint j = INK_CONV_HIST + idx - back;
    return float4(hist[(ch + 0u) * 3u + j], hist[(ch + 1u) * 3u + j], hist[(ch + 2u) * 3u + j], hist[(ch + 3u) * 3u + j]);
}

inline float4 ink_conv4(float4 x0, float4 x1, float4 x2, float4 x3, device const float4 *w) {
    // w[c] holds the taps of one channel, oldest input first
    return float4(dot(w[0], float4(x3.x, x2.x, x1.x, x0.x)), dot(w[1], float4(x3.y, x2.y, x1.y, x0.y)),
                  dot(w[2], float4(x3.z, x2.z, x1.z, x0.z)), dot(w[3], float4(x3.w, x2.w, x1.w, x0.w)));
}

inline void ink_push_hist(device float *hist, uint ch, float4 x0, float4 x1, float4 x2) {
    for (uint c = 0u; c < 4u; ++c) {
        *reinterpret_cast<device packed_float3 *>(hist + (ch + c) * 3u) = packed_float3(x2[c], x1[c], x0[c]);
    }
}

inline device float *ink_hist(device uchar *state, uint visit) {
    return reinterpret_cast<device float *>(state + ulong(visit) * INK_CONV_VISIT_BYTES);
}

// 4 channels of one KV head: the key (clipped) or the value (RMS-normalized). x0 .. x2 are the newest raw inputs.
// Needs a whole simdgroup, lane i on channels 4i .. 4i + 3.
inline float4 ink_kv_entry(
    bool is_v, bool full, device const float *X, device const float *conv, device const float *dyn, device const float *hist,
    uint row, uint idx, uint h, uint ch, float clip, float eps, thread float4 (&x)[3]
) {
    #pragma unroll
    for (uint i = 0u; i < 3u; ++i) x[i] = ink_past(X, hist, row, idx, INK_KV_DIM, ch, i);
    const float4 x3 = ink_past(X, hist, row, idx, INK_KV_DIM, ch, 3u);
    float4 y = x[0] + ink_conv4(x[0], x[1], x[2], x3, reinterpret_cast<device const float4 *>(conv) + ch);
    if (full) {
        const float4 tap = *reinterpret_cast<device const float4 *>(dyn + ulong(row) * 32u + h * 4u);
        y += tap.x * x[0] + tap.y * x[1] + tap.z * x[2] + tap.w * x3;
    }
    y *= full ? (1.0f / 3.0f) : 0.4472135954999579f;
    const float ss = simd_sum(dot(y, y));
    return is_v ? y * rsqrt(ss / float(INK_HEAD_DIM) + eps) : y * (clip / max(sqrt(ss), clip));
}

// Where the key of position pos is kept; its value follows after to_v bytes.
inline device uchar *ink_ring_entry(device uchar *state, constant InkVisitParams &p, uint h, uint pos) {
    return state + p.ring_base + ulong(p.kv_index) * INK_RING_VISIT_BYTES + (h * INK_WINDOW + pos % INK_WINDOW) * (INK_HEAD_DIM * 2u);
}
inline device uchar *ink_page_entry(device uchar *kv_pool, device const uint *pages, constant InkVisitParams &p, uint h, uint pos) {
    return kv_pool + (ulong(pages[pos / INK_PAGE_TOKENS]) * p.n_kv_visits + p.kv_index) * INK_PAGE_VISIT_BYTES +
           (h * INK_PAGE_TOKENS + pos % INK_PAGE_TOKENS) * (INK_HEAD_DIM * 2u);
}

// Keys or values of one KV head, written as f16.
// Grid: (8 heads, 2 (K, V), M) TGs of 32 threads
kernel void ink_kv_conv(
    device const float *K [[buffer(0)]],
    device const float *V [[buffer(1)]],
    device const float *k_conv [[buffer(2)]],
    device const float *v_conv [[buffer(3)]],
    device const float *k_dyn [[buffer(4)]],
    device const float *v_dyn [[buffer(5)]],
    device const InkLane *lanes [[buffer(6)]],
    device const InkRow *rows [[buffer(7)]],
    device const uint *pages [[buffer(8)]],
    device uchar *kv_pool [[buffer(9)]],
    device uchar *chunk [[buffer(10)]],
    constant InkVisitParams &p [[buffer(11)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg_id.x, row = tg_id.z;
    const bool is_v = tg_id.y != 0u, full = p.kv_mode == INK_KV_PAGE;
    if (row >= p.M) return;
    const InkRow r = rows[row];
    const InkLane ln = lanes[r.lane];
    device float *hist = ink_hist(ln.state, p.visit) + (is_v ? INK_CONV_OFF_V : INK_CONV_OFF_K) * 3u;
    const uint ch = h * INK_HEAD_DIM + lane * 4u;
    float4 x[3];
    const float4 y = ink_kv_entry(is_v, full, is_v ? V : K, is_v ? v_conv : k_conv, is_v ? v_dyn : k_dyn, hist, row, r.idx, h, ch, p.clip, p.scale, x);

    device uchar *dst;
    if (p.kv_mode == INK_KV_RING) {
        dst = ink_ring_entry(ln.state, p, h, r.pos) + (is_v ? INK_RING_KV_BYTES : 0u);
    } else if (full) {
        dst = ink_page_entry(kv_pool, pages + ln.page_offset, p, h, r.pos) + (is_v ? INK_PAGE_KV_BYTES : 0u);
    } else {
        const uint vec = INK_HEAD_DIM * 2u;
        dst = chunk + ((is_v ? INK_KV_HEADS : 0u) + h) * ulong(p.stride_rows) * vec + ulong(row) * vec;
    }
    reinterpret_cast<device half4 *>(dst)[lane] = half4(y);
    if (p.inline_state) ink_push_hist(hist, ch, x[0], x[1], x[2]);
}

// Convolution of the attention or FFN output, scaled, plus the residual stream.
// Grid: (channels / 256, M) TGs of 64 threads
kernel void ink_out_conv(
    device const float *X [[buffer(0)]],
    device const float *conv [[buffer(1)]],
    device const float *residual [[buffer(2)]],
    device float *out [[buffer(3)]],
    device const InkLane *lanes [[buffer(4)]],
    device const InkRow *rows [[buffer(5)]],
    constant InkVisitParams &p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = tg_id.y;
    const uint ch = tg_id.x * 256u + tid * 4u;
    if (row >= p.M || ch >= p.channels) return;
    const InkRow r = rows[row];
    device float *hist = ink_hist(lanes[r.lane].state, p.visit) + p.channel_off * 3u;
    const float4 x0 = ink_past(X, hist, row, r.idx, p.channels, ch, 0u);
    const float4 x1 = ink_past(X, hist, row, r.idx, p.channels, ch, 1u);
    const float4 x2 = ink_past(X, hist, row, r.idx, p.channels, ch, 2u);
    const float4 x3 = ink_past(X, hist, row, r.idx, p.channels, ch, 3u);
    float4 y = (x0 + ink_conv4(x0, x1, x2, x3, reinterpret_cast<device const float4 *>(conv) + ch)) * p.scale;
    const ulong at = ulong(row) * p.channels + ch;
    if (p.add_residual) y += *reinterpret_cast<device const float4 *>(residual + at);
    *reinterpret_cast<device float4 *>(out + at) = y;
    if (p.inline_state) ink_push_hist(hist, ch, x0, x1, x2);
}

// ink_out_conv and the ink_mix that reads its result, in one threadgroup per row. The mix has one query.
// Grid: (M) TGs of 192 threads
kernel void ink_conv_mix(
    device const float *X [[buffer(0)]],
    device const float *conv [[buffer(1)]],
    device const float *residual [[buffer(2)]],
    device float *out [[buffer(3)]],
    device const InkLane *lanes [[buffer(4)]],
    device const InkRow *rows [[buffer(5)]],
    constant InkVisitParams &p [[buffer(6)]],
    device const float4 *states [[buffer(7)]],
    device const float4 *query [[buffer(8)]],
    device float4 *mixed [[buffer(9)]],
    device const float4 *norm_w [[buffer(10)]],
    constant InkMixParams &q [[buffer(11)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.M) return;
    const uint n4 = INK_HIDDEN / 4u;
    const InkRow r = rows[row];
    device float *hist = ink_hist(lanes[r.lane].state, p.visit) + p.channel_off * 3u;
    threadgroup float part[6][INK_STATIC_MAX + 2u];
    float acc[INK_STATIC_MAX + 2u];
    for (uint i = 0u; i < INK_STATIC_MAX + 2u; ++i) acc[i] = 0.0f;
    float4 c[3];
    for (uint i = 0u; i < 3u; ++i) {
        const uint k = i * 192u + tid, ch = k * 4u;
        const float4 x0 = ink_past(X, hist, row, r.idx, INK_HIDDEN, ch, 0u);
        const float4 x1 = ink_past(X, hist, row, r.idx, INK_HIDDEN, ch, 1u);
        const float4 x2 = ink_past(X, hist, row, r.idx, INK_HIDDEN, ch, 2u);
        const float4 x3 = ink_past(X, hist, row, r.idx, INK_HIDDEN, ch, 3u);
        float4 y = (x0 + ink_conv4(x0, x1, x2, x3, reinterpret_cast<device const float4 *>(conv) + ch)) * p.scale;
        const ulong at = ulong(row) * n4 + k;
        if (p.add_residual) y += reinterpret_cast<device const float4 *>(residual)[at];
        reinterpret_cast<device float4 *>(out)[at] = y;
        if (p.inline_state) ink_push_hist(hist, ch, x0, x1, x2);
        c[i] = y;
        const float4 qv = query[k];
        for (uint s = 0u; s < q.n_static; ++s) acc[s] += dot(states[(ulong(q.ids[s]) * q.stride_rows + row) * n4 + k], qv);
        acc[INK_STATIC_MAX] += dot(y, qv);
        acc[INK_STATIC_MAX + 1u] += dot(y, y);
    }
    for (uint i = 0u; i < INK_STATIC_MAX + 2u; ++i) {
        const float v = simd_sum(acc[i]);
        if (lane == 0u) part[sg][i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum[INK_STATIC_MAX + 2u];
    for (uint i = 0u; i < INK_STATIC_MAX + 2u; ++i) {
        sum[i] = part[0][i] + part[1][i] + part[2][i] + part[3][i] + part[4][i] + part[5][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(sum[INK_STATIC_MAX + 1u] / float(INK_HIDDEN) + 1e-6f);
    const float scale = 1.0f / sqrt(float(INK_HIDDEN));
    const float own = sum[INK_STATIC_MAX] * inv * scale;
    float top = own;
    for (uint s = 0u; s < q.n_static; ++s) top = max(top, sum[s] * scale);
    float w[INK_STATIC_MAX];
    const float w_own = exp(own - top);
    float total = w_own;
    for (uint s = 0u; s < q.n_static; ++s) {
        w[s] = exp(sum[s] * scale - top);
        total += w[s];
    }
    const float norm = 1.0f / total;
    float ss = 0.0f;
    for (uint i = 0u; i < 3u; ++i) {
        const uint k = i * 192u + tid;
        float4 v = c[i] * (inv * w_own * norm);
        for (uint s = 0u; s < q.n_static; ++s) v += states[(ulong(q.ids[s]) * q.stride_rows + row) * n4 + k] * (w[s] * norm);
        c[i] = v;
        ss += dot(v, v);
    }
    device float4 *dst = mixed + ulong(row) * n4;
    if (!q.has_norm) {
        for (uint i = 0u; i < 3u; ++i) dst[i * 192u + tid] = c[i];
        return;
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg][0] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv2 = rsqrt((part[0][0] + part[1][0] + part[2][0] + part[3][0] + part[4][0] + part[5][0]) / float(INK_HIDDEN) + 1e-6f);
    for (uint i = 0u; i < 3u; ++i) {
        const uint k = i * 192u + tid;
        dst[k] = c[i] * inv2 * norm_w[k];
    }
}

// History after the first `commit` rows of each lane.
// Grid: (channels / 256, n_lanes) TGs of 64 threads
kernel void ink_conv_commit(
    device const float *X [[buffer(0)]],
    device const InkLane *lanes [[buffer(1)]],
    constant InkVisitParams &p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint ch = tg_id.x * 256u + tid * 4u;
    if (tg_id.y >= p.n_lanes || ch >= p.channels) return;
    const InkLane ln = lanes[tg_id.y];
    if (ln.commit == 0u) return;
    device float *hist = ink_hist(ln.state, p.visit) + p.channel_off * 3u;
    const uint idx = ln.commit - 1u, row = ln.row_offset + idx;
    const float4 x0 = ink_past(X, hist, row, idx, p.channels, ch, 0u);
    const float4 x1 = ink_past(X, hist, row, idx, p.channels, ch, 1u);
    const float4 x2 = ink_past(X, hist, row, idx, p.channels, ch, 2u);
    ink_push_hist(hist, ch, x0, x1, x2);
}

// Copies the committed rows of the chunk K/V scratch into the ring.
// Grid: (16 (K heads, V heads), M) TGs of 32 threads
kernel void ink_ring_commit(
    device const uchar *chunk [[buffer(0)]],
    device const InkLane *lanes [[buffer(1)]],
    device const InkRow *rows [[buffer(2)]],
    constant InkVisitParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hk = tg_id.x, row = tg_id.y;
    if (row >= p.M) return;
    const InkRow r = rows[row];
    const InkLane ln = lanes[r.lane];
    if (r.idx >= ln.commit || r.idx + INK_WINDOW < ln.commit) return;
    const uint vec = INK_HEAD_DIM * 2u;
    device const half4 *src = reinterpret_cast<device const half4 *>(chunk + (ulong(hk) * p.stride_rows + row) * vec);
    device uchar *dst = ln.state + p.ring_base + ulong(p.kv_index) * INK_RING_VISIT_BYTES +
                        (hk * INK_WINDOW + r.pos % INK_WINDOW) * vec;
    reinterpret_cast<device half4 *>(dst)[lane] = src[lane];
}

// ----------------------------------------------------------------------------
// Attention of one row and one KV head (3 query heads). Every query also attends to a sink with logit 0 and value 0;
// the learned sink logit is subtracted from the scores.
// Keys come in blocks of 32: a KV page, 32 ring entries, or 32 distances. Each simdgroup takes 8 keys of a block at once,
// so their loads overlap. With several splits, partial results (normalizer l, output o) are merged by ink_attn_reduce;
// with one split this kernel finishes the job.
// Scores are bounded by the norms of q, k and the relative features, so instead of tracking a running maximum the
// softmax subtracts a shift that keeps exp() finite. It is 0 unless the bound passes 70.
// With ink_attn_whole it also does the work of ink_q_prep and ink_kv_conv, for steps of one row per lane: queries and
// relative features are clipped here, and the simdgroup that reads the newest key makes it first.
// Grid: (8 KV heads, n_split, M) TGs of 128 threads
// ----------------------------------------------------------------------------
constant uint ink_attn_mode [[function_constant(0)]]; // INK_KV_*
constant bool ink_attn_whole_set [[function_constant(1)]];
constant bool ink_attn_whole = is_function_constant_defined(ink_attn_whole_set) && ink_attn_whole_set;

// q_norm: norm of q / sqrt(128). r_norm: norm of the relative features. p.scale: largest row norm of the bias table.
inline float ink_shift(float q_norm, float r_norm, float sink, constant InkVisitParams &p) {
    return max(0.0f, max(q_norm * p.clip + r_norm * p.scale - sink, 0.0f) - 70.0f);
}

kernel void ink_attn_row(
    device const float *Q [[buffer(0)]],
    device const float *R [[buffer(1)]],
    device const float *sinks [[buffer(2)]],
    device const float *rel_bias [[buffer(3)]],
    device const InkLane *lanes [[buffer(4)]],
    device const InkRow *rows [[buffer(5)]],
    device const uint *pages [[buffer(6)]],
    device uchar *kv_pool [[buffer(7)]],
    device const uchar *chunk [[buffer(8)]],
    constant InkVisitParams &p [[buffer(9)]],
    device float *part_o [[buffer(10)]],         // [M][n_split][24][128]
    device float *part_l [[buffer(11)]],         // [M][n_split][24]
    device const float *gate [[buffer(12)]],
    device float *out [[buffer(13)]],
    device const float *K [[buffer(14), function_constant(ink_attn_whole)]],
    device const float *V [[buffer(15), function_constant(ink_attn_whole)]],
    device const float *k_conv [[buffer(16), function_constant(ink_attn_whole)]],
    device const float *v_conv [[buffer(17), function_constant(ink_attn_whole)]],
    device const float *k_dyn [[buffer(18), function_constant(ink_attn_whole)]],
    device const float *v_dyn [[buffer(19), function_constant(ink_attn_whole)]],
    device const float *q_clip [[buffer(20), function_constant(ink_attn_whole)]],
    device const float *r_clip [[buffer(21), function_constant(ink_attn_whole)]],
    constant float2 &clip_eps [[buffer(22), function_constant(ink_attn_whole)]], // of the relative features, of the value norm
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tg_id.x, split = tg_id.y, row = tg_id.z;
    if (row >= p.M) return;
    const InkRow r = rows[row];
    const InkLane ln = lanes[r.lane];
    const uint qh = h * INK_Q_PER_KV;
    device const float4 *q = reinterpret_cast<device const float4 *>(Q + ulong(row) * INK_Q_DIM + qh * INK_HEAD_DIM);
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    float4 q0 = q[lane] * scale, q1 = q[32u + lane] * scale, q2 = q[64u + lane] * scale;
    device const float *rr = R + ulong(row) * INK_REL_DIM + qh * INK_REL;
    const bool rel_lane = lane < INK_REL;
    float3 rv = rel_lane ? float3(rr[lane], rr[INK_REL + lane], rr[2u * INK_REL + lane]) : float3(0.0f);
    device const float *sk = sinks + ulong(row) * INK_Q_HEADS + qh;
    const float3 sink = float3(sk[0], sk[1], sk[2]);
    const uint vec4s = INK_HEAD_DIM / 4u;

    if (ink_attn_whole) {
        device const float4 *qc = reinterpret_cast<device const float4 *>(q_clip + qh * INK_HEAD_DIM);
        q0 *= qc[lane];
        q1 *= qc[32u + lane];
        q2 *= qc[64u + lane];
        if (rel_lane) rv *= float3(r_clip[qh * INK_REL + lane], r_clip[(qh + 1u) * INK_REL + lane], r_clip[(qh + 2u) * INK_REL + lane]);
    }
    float3 qn = sqrt(simd_sum(float3(dot(q0, q0), dot(q1, q1), dot(q2, q2))));
    float3 rn = sqrt(simd_sum(rv * rv));
    if (ink_attn_whole) {
        const float tau = ink_attn_mode == INK_KV_PAGE ? r.tau : 1.0f, q_max = p.clip * scale;
        const float3 qs = q_max / max(qn, q_max) * tau, rs = clip_eps.x / max(rn, clip_eps.x) * tau;
        q0 *= qs.x;
        q1 *= qs.y;
        q2 *= qs.z;
        rv *= rs;
        qn *= qs;
        rn *= rs;
        const uint own = ink_attn_mode == INK_KV_PAGE ? r.pos : r.pos % INK_WINDOW;
        if (own / 32u % p.n_split == split && own % 32u / 8u == sg) {
            const bool full = ink_attn_mode == INK_KV_PAGE;
            const uint ch = h * INK_HEAD_DIM + lane * 4u;
            device float *hist = ink_hist(ln.state, p.visit);
            device half4 *dst = reinterpret_cast<device half4 *>(full ? ink_page_entry(kv_pool, pages + ln.page_offset, p, h, r.pos) : ink_ring_entry(ln.state, p, h, r.pos));
            float4 x[3];
            dst[lane] = half4(ink_kv_entry(false, full, K, k_conv, k_dyn, hist + INK_CONV_OFF_K * 3u, row, 0u, h, ch, p.clip, clip_eps.y, x));
            ink_push_hist(hist + INK_CONV_OFF_K * 3u, ch, x[0], x[1], x[2]);
            dst[(full ? INK_PAGE_KV_BYTES : INK_RING_KV_BYTES) / 8u + lane] =
                half4(ink_kv_entry(true, full, V, v_conv, v_dyn, hist + INK_CONV_OFF_V * 3u, row, 0u, h, ch, p.clip, clip_eps.y, x));
            ink_push_hist(hist + INK_CONV_OFF_V * 3u, ch, x[0], x[1], x[2]);
        }
    }
    const float3 shift = float3(ink_shift(qn.x, rn.x, sink.x, p), ink_shift(qn.y, rn.y, sink.y, p), ink_shift(qn.z, rn.z, sink.z, p));
    const float3 lower = sink + shift;
    float3 l = float3(0.0f);
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    const uint n_keys = ink_attn_mode == INK_KV_PAGE ? r.pos + 1u : min(r.pos + 1u, INK_WINDOW);
    device const half4 *ring_k = reinterpret_cast<device const half4 *>(
        ln.state + p.ring_base + ulong(p.kv_index) * INK_RING_VISIT_BYTES + ulong(h) * INK_WINDOW * INK_HEAD_DIM * 2u);
    device const half4 *chunk_k = reinterpret_cast<device const half4 *>(chunk) + ulong(h) * p.stride_rows * vec4s;

    for (uint block = split; block * 32u < n_keys; block += p.n_split) {
        const uint first = block * 32u + sg * 8u;
        device const half4 *kp = ring_k;
        ulong to_v = INK_RING_KV_BYTES / 8u;
        if (ink_attn_mode == INK_KV_PAGE) {
            const uint page = pages[ln.page_offset + block];
            kp = reinterpret_cast<device const half4 *>(
                     kv_pool + (ulong(page) * p.n_kv_visits + p.kv_index) * INK_PAGE_VISIT_BYTES) +
                 (h * INK_PAGE_TOKENS + sg * 8u) * vec4s + lane;
            to_v = INK_PAGE_KV_BYTES / 8u;
        } else if (ink_attn_mode == INK_KV_RING) {
            kp = ring_k + first * vec4s + lane;
        }
        float4 k[8], v[8];
        float rb[8];
        #define INK_HEAD_STEP(Q_, O_, C_, BIAS_LOW, BIAS_HIGH, MASK_LOW, MASK_HIGH)                                     \
            {                                                                                                          \
                float4 s = simd_sum(float4(dot(Q_, k[0]), dot(Q_, k[1]), dot(Q_, k[2]), dot(Q_, k[3])) BIAS_LOW);      \
                float4 t = simd_sum(float4(dot(Q_, k[4]), dot(Q_, k[5]), dot(Q_, k[6]), dot(Q_, k[7])) BIAS_HIGH);     \
                s = exp(s MASK_LOW - lower.C_);                                                                        \
                t = exp(t MASK_HIGH - lower.C_);                                                                       \
                O_ += v[0] * s.x + v[1] * s.y + v[2] * s.z + v[3] * s.w + v[4] * t.x + v[5] * t.y + v[6] * t.z +       \
                      v[7] * t.w;                                                                                      \
                l.C_ += dot(s + t, float4(1.0f));                                                                      \
            }
        if (ink_attn_mode == INK_KV_PAGE && first + 7u + INK_EXTENT <= r.pos) {
            // keys too far back for a relative bias
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                k[j] = float4(kp[j * vec4s]);
                v[j] = float4(kp[j * vec4s + to_v]);
            }
            INK_HEAD_STEP(q0, o0, x, , , , )
            INK_HEAD_STEP(q1, o1, y, , , , )
            INK_HEAD_STEP(q2, o2, z, , , , )
            continue;
        }
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint i = first + j;
            uint dist = i;
            if (ink_attn_mode == INK_KV_CHUNK) {
                if (dist <= r.idx) {
                    device const half4 *c = chunk_k + ulong(row - dist) * vec4s + lane;
                    k[j] = float4(c[0]);
                    v[j] = float4(c[ulong(INK_KV_HEADS) * p.stride_rows * vec4s]);
                } else {
                    device const half4 *c = ring_k + ((r.pos - dist) % INK_WINDOW) * vec4s + lane;
                    k[j] = float4(c[0]);
                    v[j] = float4(c[to_v]);
                }
            } else {
                // a ring entry i holds the newest position congruent to i
                dist = ink_attn_mode == INK_KV_PAGE ? r.pos - i : (r.pos - i) % INK_WINDOW;
                k[j] = float4(kp[j * vec4s]);
                v[j] = float4(kp[j * vec4s + to_v]);
            }
            rb[j] = rel_lane && i < n_keys && dist < INK_EXTENT ? rel_bias[dist * INK_REL + lane] : 0.0f;
        }
        const float4 ra = float4(rb[0], rb[1], rb[2], rb[3]), rc = float4(rb[4], rb[5], rb[6], rb[7]);
        const float4 low = float4(first < n_keys ? 0.0f : -1e30f, first + 1u < n_keys ? 0.0f : -1e30f,
                                  first + 2u < n_keys ? 0.0f : -1e30f, first + 3u < n_keys ? 0.0f : -1e30f);
        const float4 high = float4(first + 4u < n_keys ? 0.0f : -1e30f, first + 5u < n_keys ? 0.0f : -1e30f,
                                   first + 6u < n_keys ? 0.0f : -1e30f, first + 7u < n_keys ? 0.0f : -1e30f);
        INK_HEAD_STEP(q0, o0, x, + ra * rv.x, + rc * rv.x, + low, + high)
        INK_HEAD_STEP(q1, o1, y, + ra * rv.y, + rc * rv.y, + low, + high)
        INK_HEAD_STEP(q2, o2, z, + ra * rv.z, + rc * rv.z, + low, + high)
        #undef INK_HEAD_STEP
    }

    threadgroup float3 tl[4];
    threadgroup float4 to[4][96];
    if (lane == 0u) tl[sg] = l;
    to[sg][lane] = o0;
    to[sg][32u + lane] = o1;
    to[sg][64u + lane] = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 3u) return;
    const float lt = tl[0][sg] + tl[1][sg] + tl[2][sg] + tl[3][sg];
    const uint i = sg * 32u + lane;
    const float4 sum = to[0][i] + to[1][i] + to[2][i] + to[3][i];
    if (p.n_split == 1u) {
        const ulong at = ulong(row) * INK_Q_DIM + qh * INK_HEAD_DIM;
        const float4 g = reinterpret_cast<device const float4 *>(gate + at)[i];
        reinterpret_cast<device float4 *>(out + at)[i] = sum / (lt + exp(-shift[sg])) * ink_sigmoid(g);
    } else {
        const ulong at = (ulong(row) * p.n_split + split) * INK_Q_HEADS + qh;
        reinterpret_cast<device float4 *>(part_o + at * INK_HEAD_DIM)[i] = sum;
        // the first split brings the sink
        if (lane == 0u) part_l[at + sg] = lt + (split == 0u ? exp(-shift[sg]) : 0.0f);
    }
}

// Merges the splits and applies the output gate.
// Grid: (24 heads, M) TGs of 32 threads
kernel void ink_attn_reduce(
    device const float *part_o [[buffer(0)]],
    device const float *part_l [[buffer(1)]],
    device const float *gate [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant InkVisitParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg_id.x, row = tg_id.y;
    if (row >= p.M) return;
    float l = 0.0f;
    float4 o = float4(0.0f);
    for (uint s = 0u; s < p.n_split; ++s) {
        const ulong at = (ulong(row) * p.n_split + s) * INK_Q_HEADS + h;
        l += part_l[at];
        o += reinterpret_cast<device const float4 *>(part_o + at * INK_HEAD_DIM)[lane];
    }
    const ulong at = ulong(row) * INK_Q_DIM + h * INK_HEAD_DIM;
    const float4 g = reinterpret_cast<device const float4 *>(gate + at)[lane];
    reinterpret_cast<device float4 *>(out + at)[lane] = o / l * ink_sigmoid(g);
}

// Attention of 8 consecutive rows of one lane and one query head, for prompts and drafts. One simdgroup does it alone: scores
// and outputs go through the matrix units, 32 keys at a time, with K and V read straight from device memory.
// With several splits each takes every n_split-th block of keys, and ink_attn_reduce merges them.
// Grid: (24 heads, M / 8, n_split) TGs of 32 threads. rel_pad holds the bias table with INK_REL_PAD zero rows on either side.
kernel void ink_attn_block(
    device const float *Q [[buffer(0)]],
    device const float *R [[buffer(1)]],
    device const float *sinks [[buffer(2)]],
    device const float *rel_pad [[buffer(3)]],
    device const InkLane *lanes [[buffer(4)]],
    device const InkRow *rows [[buffer(5)]],
    device const uint *pages [[buffer(6)]],
    device const uchar *kv_pool [[buffer(7)]],
    device const uchar *chunk [[buffer(8)]],
    constant InkVisitParams &p [[buffer(9)]],
    device float *part_o [[buffer(10)]],
    device float *part_l [[buffer(11)]],
    device const float *gate [[buffer(12)]],
    device float *out [[buffer(13)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint qh = tg_id.x, h = qh / INK_Q_PER_KV, row0 = tg_id.y * 8u, split = tg_id.z;
    if (row0 >= p.M) return;
    const InkLane ln = lanes[0];
    const bool full = ink_attn_mode == INK_KV_PAGE;
    const uint p0 = rows[row0].pos, p_last = min(p0 + 7u, ln.start_pos + p.M - 1u);

    threadgroup float qt[8u * INK_HEAD_DIM];
    threadgroup float st[8u * 32u];
    threadgroup float bt[40u * 8u];
    // lanes 4i .. 4i + 3 work on row i
    const uint i = lane >> 2, c = lane & 3u;
    device const float4 *q = reinterpret_cast<device const float4 *>(Q + ulong(row0 + i) * INK_Q_DIM + qh * INK_HEAD_DIM);
    float qq = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        const float4 v = q[c * 8u + k];
        qq += dot(v, v);
        reinterpret_cast<threadgroup float4 *>(qt + i * INK_HEAD_DIM)[c * 8u + k] = v;
    }
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    device const float *rr = R + ulong(row0) * INK_REL_DIM + qh * INK_REL;
    const float4 rv = reinterpret_cast<device const float4 *>(rr + i * INK_REL_DIM)[c];
    const float sink = sinks[ulong(row0 + i) * INK_Q_HEADS + qh];
    const float shift = ink_shift(sqrt(quad_sum(qq)) * scale, sqrt(quad_sum(dot(rv, rv))), sink, p);
    const float lower = sink + shift;
    simdgroup_float8x8 r0, r1;
    simdgroup_load(r0, rr, INK_REL_DIM, ulong2(0u, 0u), true);
    simdgroup_load(r1, rr + 8u, INK_REL_DIM, ulong2(0u, 0u), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 o[16];
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) o[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float l = 0.0f;

    // Blocks of 32 keys at consecutive positions: KV pages, or first the ring up to the chunk, then the chunk itself
    const uint low = full ? 0u : p0 - min(p0, INK_WINDOW - 1u);
    const uint start = full ? 0u : ln.start_pos;
    const uint ring_first = low / 32u, ring_end = full || low >= start ? ring_first : (start + 31u) / 32u;
    const uint chunk_first = (max(low, start) - start) / 32u, chunk_end = (p_last - start) / 32u + 1u;
    const uint n_ring = ring_end - ring_first, n_blocks = n_ring + chunk_end - chunk_first;
    const uint stride = INK_HEAD_DIM;
    for (uint b = split; b < n_blocks; b += p.n_split) {
        const bool in_ring = b < n_ring;
        const uint base = in_ring ? (ring_first + b) * 32u : start + (chunk_first + b - n_ring) * 32u;
        const uint limit = in_ring ? start : 0xFFFFFFFFu; // ring entries from here on belong to older positions
        device const half *kp;
        device const half *vp;
        if (full) {
            const uint page = pages[ln.page_offset + base / INK_PAGE_TOKENS];
            kp = reinterpret_cast<device const half *>(
                     kv_pool + (ulong(page) * p.n_kv_visits + p.kv_index) * INK_PAGE_VISIT_BYTES) + h * INK_PAGE_TOKENS * INK_HEAD_DIM;
            vp = kp + INK_PAGE_KV_BYTES / 2u;
        } else if (in_ring) {
            kp = reinterpret_cast<device const half *>(ln.state + p.ring_base + ulong(p.kv_index) * INK_RING_VISIT_BYTES) +
                 (h * INK_WINDOW + base % INK_WINDOW) * INK_HEAD_DIM;
            vp = kp + INK_RING_KV_BYTES / 2u;
        } else {
            kp = reinterpret_cast<device const half *>(chunk) + (ulong(h) * p.stride_rows + base - start) * INK_HEAD_DIM;
            vp = kp + ulong(INK_KV_HEADS) * p.stride_rows * INK_HEAD_DIM;
        }
        // Scores
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                simdgroup_float8x8 qm;
                simdgroup_half8x8 km;
                simdgroup_load(qm, qt + k * 8u, INK_HEAD_DIM);
                simdgroup_load(km, kp + kb * 8u * stride + k * 8u, stride, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc, qm, km, acc);
            }
            simdgroup_store(acc, st + kb * 8u, 32u);
        }
        // Keys that every row sees and that are too far back for a relative bias need neither mask nor bias
        if (full && base + 31u + INK_EXTENT <= p0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float4 *sv = reinterpret_cast<threadgroup float4 *>(st + i * 32u + c * 8u);
            const float4 e0 = exp(sv[0] * scale - lower), e1 = exp(sv[1] * scale - lower);
            sv[0] = e0;
            sv[1] = e1;
            l += dot(e0 + e1, float4(1.0f));
        } else {
            // Relative bias for the 39 distances between these rows and keys: bt[distance - d_min][row]
            const int d_min = int(p0) - int(base) - 31;
            #pragma unroll
            for (uint db = 0u; db < 5u; ++db) {
                const int d = d_min + int(db) * 8;
                const uint at = d <= -8 || d >= int(INK_EXTENT) ? 0u : uint(d + int(INK_REL_PAD));
                simdgroup_float8x8 e0, e1, acc;
                simdgroup_load(e0, rel_pad + at * INK_REL, INK_REL);
                simdgroup_load(e1, rel_pad + at * INK_REL + 8u, INK_REL);
                simdgroup_multiply(acc, e0, r0);
                simdgroup_multiply_accumulate(acc, e1, r1, acc);
                simdgroup_store(acc, bt + db * 64u, 8u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                const uint j = c * 8u + k, key = base + j, pos = p0 + i;
                const bool seen = key <= pos && key < limit && (full || pos - key < INK_WINDOW);
                const float s = st[i * 32u + j] * scale + bt[(i + 31u - j) * 8u + i] - lower;
                const float e = seen ? exp(s) : 0.0f;
                st[i * 32u + j] = e;
                l += e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 pm[4];
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) simdgroup_load(pm[kb], st + kb * 8u, 32u);
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            #pragma unroll
            for (uint kb = 0u; kb < 4u; ++kb) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, vp + kb * 8u * stride + k * 8u, stride);
                simdgroup_multiply_accumulate(o[k], pm[kb], vm, o[k]);
            }
        }
    }
    l = quad_sum(l);
    const float norm = p.n_split > 1u ? 1.0f : 1.0f / (l + exp(-shift));
    const ulong part_at = (ulong(row0 + i) * p.n_split + split) * INK_Q_HEADS + qh;
    // the first split brings the sink
    if (p.n_split > 1u && c == 0u && row0 + i < p.M) part_l[part_at] = l + (split == 0u ? exp(-shift) : 0.0f);
    // Results leave through the score buffer, 32 columns at a time
    for (uint part = 0u; part < 4u; ++part) {
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) simdgroup_store(o[part * 4u + k], st + k * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row0 + i < p.M && p.n_split > 1u) {
            device float4 *dst = reinterpret_cast<device float4 *>(part_o + part_at * INK_HEAD_DIM + part * 32u + c * 8u);
            for (uint k = 0u; k < 2u; ++k) dst[k] = reinterpret_cast<threadgroup const float4 *>(st + i * 32u + c * 8u)[k];
        } else if (row0 + i < p.M) {
            const ulong at = ulong(row0 + i) * INK_Q_DIM + qh * INK_HEAD_DIM + part * 32u + c * 8u;
            for (uint k = 0u; k < 2u; ++k) {
                const float4 v = reinterpret_cast<threadgroup const float4 *>(st + i * 32u + c * 8u)[k];
                const float4 g = reinterpret_cast<device const float4 *>(gate + at)[k];
                reinterpret_cast<device float4 *>(out + at)[k] = v * norm * ink_sigmoid(g);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Attention of 8 * GROUPS consecutive rows of one lane, for prompts and drafts. A simdgroup takes 8 rows of one query head;
// HEADS is 3 when a threadgroup serves all query heads of one KV head, or 1. All its simdgroups read the same KEYS keys
// and values, which the threadgroup copies out of device memory once per step. Scores and outputs go through the matrix
// units. The queries are
// rounded to half precision like the keys they meet, which keeps the registers of a thread within bounds.
// With several splits each takes every n_split-th tile of keys, and ink_attn_reduce merges them.
// Grid: (24 / HEADS, M / (8 * GROUPS), n_split) TGs of 32 * HEADS * GROUPS threads. rel_pad holds the bias table with
// INK_REL_PAD zero rows on either side.
template <uint HEADS, uint GROUPS, uint KEYS>
kernel void ink_attn_tile(
    device const float *Q [[buffer(0)]],
    device const float *R [[buffer(1)]],
    device const float *sinks [[buffer(2)]],
    device const float *rel_pad [[buffer(3)]],
    device const InkLane *lanes [[buffer(4)]],
    device const uint *pages [[buffer(6)]],
    device const uchar *kv_pool [[buffer(7)]],
    device const uchar *chunk [[buffer(8)]],
    constant InkVisitParams &p [[buffer(9)]],
    device float *part_o [[buffer(10)]],
    device float *part_l [[buffer(11)]],
    device const float *gate [[buffer(12)]],
    device float *out [[buffer(13)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint kThreads = 32u * HEADS * GROUPS;
    const uint tg_row = tg_id.y * 8u * GROUPS, split = tg_id.z;
    const uint qh = tg_id.x * HEADS + sg % HEADS, h = qh / INK_Q_PER_KV, row0 = tg_row + sg / HEADS * 8u;
    if (tg_row >= p.M) return;
    constexpr uint kLd = INK_HEAD_DIM + 8u, kBias = KEYS + 8u; // a stride off the powers of two keeps banks apart
    threadgroup half kt[KEYS * kLd], vt[KEYS * kLd];
    threadgroup float bias[HEADS * GROUPS][kBias * 8u];
    threadgroup float *bt = bias[sg];

    const InkLane ln = lanes[0];
    const bool full = ink_attn_mode == INK_KV_PAGE, idle = row0 >= p.M;
    const uint tg_p0 = ln.start_pos + tg_row, p_last = ln.start_pos + min(tg_row + 8u * GROUPS, p.M) - 1u;
    const uint i = ink_lane_row(lane), col = ink_lane_col(lane), p0 = ln.start_pos + row0, pos = p0 + i;

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    simdgroup_half8x8 q[16];
    simdgroup_float8x8 o[16];
    float2 norms = float2(0.0f);
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) {
        o[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const float2 v = row0 + i < p.M ? *reinterpret_cast<device const float2 *>(Q + ulong(row0 + i) * INK_Q_DIM + qh * INK_HEAD_DIM + k * 8u + col) : float2(0.0f);
        q[k].thread_elements()[0] = half(v.x);
        q[k].thread_elements()[1] = half(v.y);
        norms.x += dot(v, v);
    }
    const uint safe_row = idle ? 0u : row0;
    device const float *rr = R + ulong(safe_row) * INK_REL_DIM + qh * INK_REL;
    const float4 rv = reinterpret_cast<device const float4 *>(rr + i * INK_REL_DIM)[(lane & 1u) + ((lane >> 2) & 2u)];
    norms.y = dot(rv, rv);
    norms = sqrt(ink_row_sum(norms));
    const float sink = sinks[ulong(safe_row + i) * INK_Q_HEADS + qh];
    const float shift = ink_shift(norms.x * scale, norms.y, sink, p);
    const float lower = sink + shift;
    float l = 0.0f;

    // Tiles of keys at consecutive positions: KV pages, or first the ring up to the chunk, then the chunk itself
    const uint low = full ? 0u : tg_p0 - min(tg_p0, INK_WINDOW - 1u);
    const uint start = full ? 0u : ln.start_pos;
    const uint ring_first = low / KEYS, ring_end = full || low >= start ? ring_first : (start + KEYS - 1u) / KEYS;
    const uint chunk_first = (max(low, start) - start) / KEYS, chunk_end = (p_last - start) / KEYS + 1u;
    const uint n_ring = ring_end - ring_first, n_tiles = n_ring + chunk_end - chunk_first;
    for (uint b = split; b < n_tiles; b += p.n_split) {
        const bool in_ring = b < n_ring;
        const uint base = in_ring ? (ring_first + b) * KEYS : start + (chunk_first + b - n_ring) * KEYS;
        const uint limit = in_ring ? start : 0xFFFFFFFFu; // ring entries from here on belong to older positions
        device const half4 *kp;
        ulong to_v;
        if (full) {
            const uint page = pages[ln.page_offset + base / INK_PAGE_TOKENS];
            kp = reinterpret_cast<device const half4 *>(
                     kv_pool + (ulong(page) * p.n_kv_visits + p.kv_index) * INK_PAGE_VISIT_BYTES) +
                 (h * INK_PAGE_TOKENS + base % INK_PAGE_TOKENS) * (INK_HEAD_DIM / 4u);
            to_v = INK_PAGE_KV_BYTES / 8u;
        } else if (in_ring) {
            kp = reinterpret_cast<device const half4 *>(ln.state + p.ring_base + ulong(p.kv_index) * INK_RING_VISIT_BYTES) +
                 (h * INK_WINDOW + base % INK_WINDOW) * (INK_HEAD_DIM / 4u);
            to_v = INK_RING_KV_BYTES / 8u;
        } else {
            kp = reinterpret_cast<device const half4 *>(chunk) + (ulong(h) * p.stride_rows + base - start) * (INK_HEAD_DIM / 4u);
            to_v = ulong(INK_KV_HEADS) * p.stride_rows * (INK_HEAD_DIM / 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint c = tid; c < KEYS * INK_HEAD_DIM / 4u; c += kThreads) {
            const uint at = (c / 32u) * kLd + (c % 32u) * 4u;
            *reinterpret_cast<threadgroup half4 *>(kt + at) = kp[c];
            *reinterpret_cast<threadgroup half4 *>(vt + at) = kp[c + to_v];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (idle) continue;

        simdgroup_float8x8 s[KEYS / 8u];
        #pragma unroll
        for (uint kb = 0u; kb < KEYS / 8u; ++kb) {
            s[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                simdgroup_half8x8 km;
                simdgroup_load(km, kt + kb * 8u * kLd + k * 8u, kLd, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(s[kb], q[k], km, s[kb]);
            }
        }
        // Keys that every row sees and that are too far back for a relative bias need neither mask nor bias
        if (full && base + KEYS - 1u + INK_EXTENT <= p0) {
            #pragma unroll
            for (uint kb = 0u; kb < KEYS / 8u; ++kb) {
                const float2 v = exp(float2(s[kb].thread_elements()[0], s[kb].thread_elements()[1]) * scale - lower);
                s[kb].thread_elements()[0] = v.x;
                s[kb].thread_elements()[1] = v.y;
                l += v.x + v.y;
            }
        } else {
            // Relative bias for the KEYS + 7 distances between these rows and keys: bt[distance - d_min][row]
            const int d_min = int(p0) - int(base) - int(KEYS - 1u);
            simdgroup_float8x8 r0, r1;
            simdgroup_load(r0, rr, INK_REL_DIM, ulong2(0u, 0u), true);
            simdgroup_load(r1, rr + 8u, INK_REL_DIM, ulong2(0u, 0u), true);
            #pragma unroll
            for (uint db = 0u; db < kBias / 8u; ++db) {
                const int d = d_min + int(db) * 8;
                const uint at = d <= -8 || d >= int(INK_EXTENT) ? 0u : uint(d + int(INK_REL_PAD));
                simdgroup_float8x8 e0, e1, acc;
                simdgroup_load(e0, rel_pad + at * INK_REL, INK_REL);
                simdgroup_load(e1, rel_pad + at * INK_REL + 8u, INK_REL);
                simdgroup_multiply(acc, e0, r0);
                simdgroup_multiply_accumulate(acc, e1, r1, acc);
                simdgroup_store(acc, bt + db * 64u, 8u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kb = 0u; kb < KEYS / 8u; ++kb)
                #pragma unroll
                for (uint e = 0u; e < 2u; ++e) {
                    const uint j = kb * 8u + col + e, key = base + j;
                    const bool seen = key <= pos && key < limit && (full || pos - key < INK_WINDOW);
                    const float v = exp(s[kb].thread_elements()[e] * scale - lower + bt[(i + KEYS - 1u - j) * 8u + i]);
                    s[kb].thread_elements()[e] = seen ? v : 0.0f;
                    l += seen ? v : 0.0f;
                }
        }
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k)
            #pragma unroll
            for (uint kb = 0u; kb < KEYS / 8u; ++kb) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, vt + kb * 8u * kLd + k * 8u, kLd);
                simdgroup_multiply_accumulate(o[k], s[kb], vm, o[k]);
            }
    }
    if (row0 + i >= p.M) return;
    l = ink_row_sum(l);
    if (p.n_split > 1u) {
        const ulong at = (ulong(row0 + i) * p.n_split + split) * INK_Q_HEADS + qh;
        // the first split brings the sink
        if (col == 0u) part_l[at] = l + (split == 0u ? exp(-shift) : 0.0f);
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            *reinterpret_cast<device float2 *>(part_o + at * INK_HEAD_DIM + k * 8u + col) = float2(o[k].thread_elements()[0], o[k].thread_elements()[1]);
        }
        return;
    }
    const float norm = 1.0f / (l + exp(-shift));
    const ulong at = ulong(row0 + i) * INK_Q_DIM + qh * INK_HEAD_DIM + col;
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) {
        const float2 v = float2(o[k].thread_elements()[0], o[k].thread_elements()[1]);
        const float2 g = *reinterpret_cast<device const float2 *>(gate + at + k * 8u);
        *reinterpret_cast<device float2 *>(out + at + k * 8u) = v * norm / (1.0f + exp(-g));
    }
}

#define INK_ATTN_TILE(NAME, HEADS, GROUPS, KEYS)                                                                        \
    template [[host_name(NAME)]] kernel void ink_attn_tile<HEADS, GROUPS, KEYS>(                                      \
        device const float *, device const float *, device const float *, device const float *, device const InkLane *, \
        device const uint *, device const uchar *, device const uchar *, constant InkVisitParams &, device float *,    \
        device float *, device const float *, device float *, uint3, uint,  \
        uint, uint);

INK_ATTN_TILE("ink_attn_tile_3x2x32", 3u, 2u, 32u)
INK_ATTN_TILE("ink_attn_tile_1x4x16", 1u, 4u, 16u)

// ----------------------------------------------------------------------------
// Router: the 8 experts with the highest sigmoid(logit) + bias, weighted by their normalized unbiased scores.
// Grid: (M) TGs of 128 threads
// ----------------------------------------------------------------------------
kernel void ink_route(
    device const float *logits [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device uint *ids [[buffer(2)]],
    device float *weights [[buffer(3)]],
    constant InkMoeParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.M) return;
    threadgroup float score[INK_EXPERTS];
    threadgroup float chosen[INK_TOP_K];
    const float prob = 1.0f / (1.0f + exp(-logits[ulong(row) * INK_EXPERTS + tid]));
    const float mine = prob + bias[tid];
    score[tid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = 0u;
    for (uint i = 0u; i < INK_EXPERTS; ++i) rank += uint(score[i] > mine || (score[i] == mine && i < tid));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rank < INK_TOP_K) {
        chosen[rank] = prob;
        ids[ulong(row) * INK_TOP_K + rank] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rank < INK_TOP_K) {
        float sum = 0.0f;
        for (uint i = 0u; i < INK_TOP_K; ++i) sum += chosen[i];
        weights[ulong(row) * INK_TOP_K + rank] = prob / (sum + 1e-20f) * p.route_scale;
    }
}

inline float ink_situ(float g, float u, constant InkMoeParams &p) {
    return p.situ_beta * tanh(g / p.situ_beta) / (1.0f + exp(-g)) * p.situ_linear_beta * tanh(u / p.situ_linear_beta);
}

// Weight formats: w16 gives the 16 weights of half h of a block without the block scale, quad says which four of the 32
// inputs the i-th four of them multiply.
// IQ4_NL keeps weight i in the low and weight i + 16 in the high half of byte i. A table over all bytes gives both at once.
struct InkIq4 {
    typedef BlockIQ4_NL Block;
    enum { kTable = 256 };
    static inline void w16(device const Block &b, uint h, threadgroup const half2 *t, thread half4 (&w)[4]) {
        const ushort4 r = ushort4(*reinterpret_cast<device const packed_ushort4 *>(b.qs + h * 8u));
        const ushort4 even = r & 0xFFu, odd = r >> 8;
        const half2 w0 = t[even.x], w1 = t[odd.x], w2 = t[even.y], w3 = t[odd.y], w4 = t[even.z], w5 = t[odd.z], w6 = t[even.w], w7 = t[odd.w];
        w[0] = half4(w0.x, w1.x, w2.x, w3.x);
        w[1] = half4(w4.x, w5.x, w6.x, w7.x);
        w[2] = half4(w0.y, w1.y, w2.y, w3.y);
        w[3] = half4(w4.y, w5.y, w6.y, w7.y);
    }
    static inline uint quad(uint h, uint i) { return h * 2u + i + (i & 2u); }
};

struct InkQ8 {
    typedef BlockQ8_0 Block;
    enum { kTable = 1 };
    static inline void w16(device const Block &b, uint h, threadgroup const half2 *, thread half4 (&w)[4]) {
        device const packed_char4 *q = reinterpret_cast<device const packed_char4 *>(b.qs + h * 16u);
        for (uint i = 0u; i < 4u; ++i) w[i] = half4(q[i]);
    }
    static inline uint quad(uint h, uint i) { return h * 4u + i; }
};

// Fills the byte table with 128 threads. A barrier must follow.
template <typename Fmt>
inline void ink_fill_table(threadgroup half2 *t, uint tid) {
    for (uint i = tid; i < uint(Fmt::kTable); i += 128u) t[i] = half2(half(kIq4Values[i & 15u]), half(kIq4Values[i >> 4]));
}

inline float ink_dot16(thread const float4 (&x)[4], thread const half4 (&w)[4]) {
    return dot(x[0], float4(w[0])) + dot(x[1], float4(w[1])) + dot(x[2], float4(w[2])) + dot(x[3], float4(w[3]));
}

// Sum over groups of N neighbouring lanes.
template <uint N>
inline float ink_sum(float v) {
    if (N == 32u) return simd_sum(v);
    if (N > 8u) v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    return v + simd_shuffle_xor(v, 1);
}

// A few rows: the routes of one expert, up to INK_FEW of them, share one pass over its weights.
struct InkFewTile {
    uint eid;
    uint cnt;
    uint route[INK_FEW];  // row * INK_TOP_K + rank
};

// Gate and up projection of N routes of one expert, with activation: 16 lanes share ROWS outputs of each.
template <typename Fmt, uint N, uint ROWS, typename RoutePtr>
inline void ink_gate_up(
    device const typename Fmt::Block *g, device const float *X, RoutePtr routes, device float *inter,
    constant InkMoeParams &p, threadgroup const half2 *table, uint out, uint sub
) {
    const uint nb = INK_HIDDEN / 32u;
    device const typename Fmt::Block *u = g + ulong(INK_FFN) * nb;
    device const float *x[N];
    float sg[ROWS][N], su[ROWS][N];
    #pragma unroll
    for (uint i = 0u; i < N; ++i) {
        x[i] = X + ulong(routes[i] / INK_TOP_K) * INK_HIDDEN;
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) sg[r][i] = su[r][i] = 0.0f;
    }
    for (uint j = sub; j < 2u * nb; j += 16u) {
        const uint b = j >> 1, h = j & 1u;
        float4 xv[N][4];
        #pragma unroll
        for (uint i = 0u; i < N; ++i)
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) xv[i][k] = reinterpret_cast<device const float4 *>(x[i] + b * 32u)[Fmt::quad(h, k)];
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            half4 w[4];
            float d = g[r * nb + b].d;
            Fmt::w16(g[r * nb + b], h, table, w);
            #pragma unroll
            for (uint i = 0u; i < N; ++i) sg[r][i] = fma(d, ink_dot16(xv[i], w), sg[r][i]);
            d = u[r * nb + b].d;
            Fmt::w16(u[r * nb + b], h, table, w);
            #pragma unroll
            for (uint i = 0u; i < N; ++i) su[r][i] = fma(d, ink_dot16(xv[i], w), su[r][i]);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r)
        #pragma unroll
        for (uint i = 0u; i < N; ++i) {
            const float a = ink_sum<16>(sg[r][i]), c = ink_sum<16>(su[r][i]);
            if (sub == 0u) inter[ulong(routes[i]) * INK_FFN + out + r] = ink_situ(a, c, p);
        }
}

// Down projection of N routes of one expert, scaled by the route weights: 8 lanes share ROWS outputs.
template <typename Fmt, uint N, uint ROWS>
inline void ink_down(
    device const typename Fmt::Block *d, device const float *inter, device const uint *routes, device const float *weights,
    device float *route_out, threadgroup const half2 *table, uint out, uint sub
) {
    const uint nb = INK_FFN / 32u;
    float s[ROWS][N];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r)
        #pragma unroll
        for (uint i = 0u; i < N; ++i) s[r][i] = 0.0f;
    for (uint j = sub; j < 2u * nb; j += 8u) {
        const uint b = j >> 1, h = j & 1u;
        float4 xv[N][4];
        #pragma unroll
        for (uint i = 0u; i < N; ++i)
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) xv[i][k] = reinterpret_cast<device const float4 *>(inter + ulong(routes[i]) * INK_FFN + b * 32u)[Fmt::quad(h, k)];
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            half4 w[4];
            const float scale = d[r * nb + b].d;
            Fmt::w16(d[r * nb + b], h, table, w);
            #pragma unroll
            for (uint i = 0u; i < N; ++i) s[r][i] = fma(scale, ink_dot16(xv[i], w), s[r][i]);
        }
    }
    #pragma unroll
    for (uint i = 0u; i < N; ++i) {
        const float rw = weights[routes[i]];
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const float v = ink_sum<8>(s[r][i]);
            if (sub == 0u) route_out[ulong(routes[i]) * INK_HIDDEN + out + r] = v * rw;
        }
    }
}

#define INK_BY_COUNT(CNT, CALL)                                                                                        \
    switch (CNT) {                                                                                                     \
        case 1u: { CALL(1u); break; }                                                                                  \
        case 2u: { CALL(2u); break; }                                                                                  \
        case 3u: { CALL(3u); break; }                                                                                  \
        case 4u: { CALL(4u); break; }                                                                                  \
    }

// One row per lane, one route at a time. Grid: (1152 / 16, M * 8) TGs of 128 threads
template <typename Fmt>
kernel void ink_moe_gate_up(
    device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]], device const uint *ids [[buffer(2)]],
    device float *inter [[buffer(3)]], constant InkMoeParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half2 table[Fmt::kTable];
    ink_fill_table<Fmt>(table, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint route = tg_id.y, out = tg_id.x * 16u + sg * 4u + (lane >> 4) * 2u;
    device const typename Fmt::Block *w = reinterpret_cast<device const typename Fmt::Block *>(W);
    const uint routes[1] = {route};
    const uint nb = INK_HIDDEN / 32u;
    ink_gate_up<Fmt, 1u, 2u>(w + (ulong(ids[route]) * 2u * INK_FFN + out) * nb, X, &routes[0], inter, p, table, out, lane & 15u);
}

// One row per lane: the down projection summed over the 8 routes of the row, and with it the convolution over time,
// the residual stream and the new history. A simdgroup sweeps the half blocks of all 8 experts for 4 outputs.
// Grid: (2304 / 16, M) TGs of 128 threads
template <typename Fmt>
kernel void ink_moe_down_conv(
    device const uchar *W [[buffer(0)]], device const float *inter [[buffer(1)]], device const uint *ids [[buffer(2)]],
    device const float *weights [[buffer(3)]], device const float4 *conv [[buffer(4)]], device const float *residual [[buffer(5)]],
    device float *out [[buffer(6)]], device const InkLane *lanes [[buffer(7)]], device const InkRow *rows [[buffer(8)]],
    constant InkVisitParams &p [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half2 table[Fmt::kTable];
    ink_fill_table<Fmt>(table, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nb = INK_FFN / 32u, nh = 2u * nb, row = tg_id.y;
    const uint o = (tg_id.x * 4u + sg) * 4u;
    device const typename Fmt::Block *d[INK_TOP_K];
    float rw[INK_TOP_K];
    #pragma unroll
    for (uint k = 0u; k < INK_TOP_K; ++k) {
        d[k] = reinterpret_cast<device const typename Fmt::Block *>(W) + (ulong(ids[row * INK_TOP_K + k]) * INK_HIDDEN + o) * nb;
        rw[k] = weights[row * INK_TOP_K + k];
    }
    float4 s = float4(0.0f);
    for (uint j = lane; j < INK_TOP_K * nh; j += 32u) {
        const uint k = j / nh, c = j % nh, b = c >> 1, h = c & 1u;
        device const float4 *x = reinterpret_cast<device const float4 *>(inter + ulong(row * INK_TOP_K + k) * INK_FFN + b * 32u);
        const float4 xv[4] = {x[Fmt::quad(h, 0u)], x[Fmt::quad(h, 1u)], x[Fmt::quad(h, 2u)], x[Fmt::quad(h, 3u)]};
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            device const typename Fmt::Block &q = d[k][r * nb + b];
            half4 w[4];
            Fmt::w16(q, h, table, w);
            s[r] = fma(float(q.d) * rw[k], ink_dot16(xv, w), s[r]);
        }
    }
    s = simd_sum(s);
    if (lane >= 4u) return;
    const uint ch = o + lane;
    const float x0 = s[lane];
    device packed_float3 *hist = reinterpret_cast<device packed_float3 *>(ink_hist(lanes[rows[row].lane].state, p.visit) + p.channel_off * 3u) + ch;
    const float3 past = *hist;
    const ulong at = ulong(row) * INK_HIDDEN + ch;
    out[at] = (x0 + dot(conv[ch], float4(past, x0))) * p.scale + residual[at];
    *hist = packed_float3(past.y, past.z, x0);
}

// Routes of 2 to 15 rows, as ink_route does, and the tiles and grids of the two kernels below.
// Grid: 1 TG of 128 threads
kernel void ink_route_few(
    device const float *logits [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device uint *ids [[buffer(2)]],
    device float *weights [[buffer(3)]],
    constant InkMoeParams &p [[buffer(4)]],
    device InkFewTile *tiles [[buffer(5)]],
    device uint *grids [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float score[INK_FEW_ROWS * INK_EXPERTS];
    threadgroup float chosen[INK_FEW_ROWS * INK_TOP_K];
    threadgroup uint pick[INK_FEW_ROWS * INK_TOP_K];
    threadgroup uint before[4];
    const uint n_routes = p.M * INK_TOP_K;
    for (uint m = 0u; m < p.M; ++m) score[m * INK_EXPERTS + tid] = 1.0f / (1.0f + exp(-logits[m * INK_EXPERTS + tid])) + bias[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < p.M; ++m) {
        threadgroup const float *of = score + m * INK_EXPERTS;
        const float mine = of[tid];
        uint rank = 0u;
        for (uint i = 0u; i < INK_EXPERTS; ++i) rank += uint(of[i] > mine || (of[i] == mine && i < tid));
        if (rank < INK_TOP_K) {
            chosen[m * INK_TOP_K + rank] = 1.0f / (1.0f + exp(-logits[m * INK_EXPERTS + tid]));
            pick[m * INK_TOP_K + rank] = tid;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n_routes) {
        const uint first = tid / INK_TOP_K * INK_TOP_K;
        float sum = 0.0f;
        for (uint i = 0u; i < INK_TOP_K; ++i) sum += chosen[first + i];
        weights[tid] = chosen[tid] / (sum + 1e-20f) * p.route_scale;
        ids[tid] = pick[tid];
    }
    uint count = 0u;
    for (uint i = 0u; i < n_routes; ++i) count += uint(pick[i] == tid);
    const uint n_tiles = (count + INK_FEW - 1u) / INK_FEW;
    const uint in_sg = simd_prefix_exclusive_sum(n_tiles), sg_tiles = simd_sum(n_tiles);
    if (lane == 0u) before[sg] = sg_tiles;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = in_sg;
    for (uint i = 0u; i < sg; ++i) at += before[i];
    for (uint i = 0u, k = 0u; i < n_routes && k < count; ++i) {
        if (pick[i] != tid) continue;
        device InkFewTile &t = tiles[at + k / INK_FEW];
        if (k % INK_FEW == 0u) {
            t.eid = tid;
            t.cnt = min(count - k, INK_FEW);
        }
        t.route[k % INK_FEW] = i;
        ++k;
    }
    if (tid == 0u) {
        const uint total = before[0] + before[1] + before[2] + before[3];
        grids[0] = p.grid_up;
        grids[1] = total;
        grids[2] = 1u;
        grids[4] = p.grid_down;
        grids[5] = total;
        grids[6] = 1u;
    }
}

// Grid: (1152 / (8 * ROWS), tiles) TGs of 128 threads
template <typename Fmt, uint ROWS>
kernel void ink_few_gate_up(
    device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]], device const InkFewTile *tiles [[buffer(2)]],
    device float *inter [[buffer(3)]], constant InkMoeParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half2 table[Fmt::kTable];
    ink_fill_table<Fmt>(table, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const InkFewTile &t = tiles[tg_id.y];
    const uint out = (tg_id.x * 8u + sg * 2u + (lane >> 4)) * ROWS;
    device const typename Fmt::Block *w = reinterpret_cast<device const typename Fmt::Block *>(W) + (ulong(t.eid) * 2u * INK_FFN + out) * (INK_HIDDEN / 32u);
    #define INK_CALL(N) ink_gate_up<Fmt, N, ROWS>(w, X, t.route, inter, p, table, out, lane & 15u)
    INK_BY_COUNT(t.cnt, INK_CALL)
    #undef INK_CALL
}

// Grid: (2304 / (16 * ROWS), tiles) TGs of 128 threads
template <typename Fmt, uint ROWS>
kernel void ink_few_down(
    device const uchar *W [[buffer(0)]], device const float *inter [[buffer(1)]], device const InkFewTile *tiles [[buffer(2)]],
    device const float *weights [[buffer(3)]], device float *route_out [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half2 table[Fmt::kTable];
    ink_fill_table<Fmt>(table, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const InkFewTile &t = tiles[tg_id.y];
    const uint out = (tg_id.x * 16u + sg * 4u + (lane >> 3)) * ROWS;
    device const typename Fmt::Block *w = reinterpret_cast<device const typename Fmt::Block *>(W) + (ulong(t.eid) * INK_HIDDEN + out) * (INK_FFN / 32u);
    #define INK_CALL(N) ink_down<Fmt, N, ROWS>(w, inter, t.route, weights, route_out, table, out, lane & 7u)
    INK_BY_COUNT(t.cnt, INK_CALL)
    #undef INK_CALL
}

// Sums the 8 routes of every row, which gives the FFN output, and runs ink_out_conv's convolution over the rows.
// raw keeps the FFN output for a later commit. Grid: (2304 / 256) TGs of 64 threads
kernel void ink_few_tail(
    device const float4 *route_out [[buffer(0)]],
    device const float4 *conv [[buffer(1)]],
    device const float4 *residual [[buffer(2)]],
    device float4 *out [[buffer(3)]],
    device const InkLane *lanes [[buffer(4)]],
    device const InkRow *rows [[buffer(5)]],
    constant InkVisitParams &p [[buffer(6)]],
    device float4 *raw [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n4 = INK_HIDDEN / 4u, k = tg_id * 64u + tid, ch = k * 4u;
    float4 x1 = float4(0.0f), x2 = x1, x3 = x1;
    for (uint row = 0u; row < p.M; ++row) {
        const InkRow r = rows[row];
        device float *hist = ink_hist(lanes[r.lane].state, p.visit) + p.channel_off * 3u;
        if (r.idx == 0u) {
            x1 = ink_past(hist, hist, 0u, 0u, 0u, ch, 1u);
            x2 = ink_past(hist, hist, 0u, 0u, 0u, ch, 2u);
            x3 = ink_past(hist, hist, 0u, 0u, 0u, ch, 3u);
        }
        float4 x0 = float4(0.0f);
        #pragma unroll
        for (uint i = 0u; i < INK_TOP_K; ++i) x0 += route_out[ulong(row * INK_TOP_K + i) * n4 + k];
        const ulong at = ulong(row) * n4 + k;
        raw[at] = x0;
        out[at] = (x0 + ink_conv4(x0, x1, x2, x3, conv + ch)) * p.scale + residual[at];
        if (p.inline_state) ink_push_hist(hist, ch, x0, x1, x2);
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}

#define INK_MOE_KERNELS(NAME, FMT)                                                                                     \
    template [[host_name("ink_moe_gate_up_" NAME)]] kernel void ink_moe_gate_up<FMT>(                                  \
        device const uchar *, device const float *, device const uint *, device float *, constant InkMoeParams &,      \
        uint2, uint, uint, uint);                                                                                      \
    template [[host_name("ink_moe_down_conv_" NAME)]] kernel void ink_moe_down_conv<FMT>(                              \
        device const uchar *, device const float *, device const uint *, device const float *, device const float4 *,  \
        device const float *, device float *, device const InkLane *, device const InkRow *, constant InkVisitParams &, \
        uint2, uint, uint, uint);

#define INK_FEW_KERNELS(NAME, FMT, ROWS)                                                                               \
    template [[host_name("ink_few_gate_up_" NAME)]] kernel void ink_few_gate_up<FMT, ROWS>(                            \
        device const uchar *, device const float *, device const InkFewTile *, device float *, constant InkMoeParams &, \
        uint2, uint, uint, uint);                                                                                      \
    template [[host_name("ink_few_down_" NAME)]] kernel void ink_few_down<FMT, ROWS>(                                  \
        device const uchar *, device const float *, device const InkFewTile *, device const float *, device float *,   \
        uint2, uint, uint, uint);

INK_MOE_KERNELS("iq4", InkIq4)
INK_MOE_KERNELS("q8", InkQ8)
INK_FEW_KERNELS("iq4_1", InkIq4, 1u)
INK_FEW_KERNELS("iq4_2", InkIq4, 2u)
INK_FEW_KERNELS("iq4_4", InkIq4, 4u)
INK_FEW_KERNELS("q8_1", InkQ8, 1u)
INK_FEW_KERNELS("q8_2", InkQ8, 2u)
INK_FEW_KERNELS("q8_4", InkQ8, 4u)

// ============================================================================
// Prompt processing: routes are bucketed by expert, then each tile multiplies up to ROWS rows of one expert at once with
// half-precision matrix units. A tile of 64 rows uses every decoded weight twice as often as one of 32.
// ============================================================================

struct InkSortedRoute {
    uint row;
    uint rank;
    float weight;
};

struct InkMoeTile {
    uint eid;
    uint s0;
    uint cnt;
};

// Sorts the routes of up to 1024 rows by expert and cuts them into tiles of p.tile_rows.
// Grid: 1 TG of 128 threads, one per expert
kernel void ink_bucket(
    device const uint *ids [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device InkSortedRoute *sorted [[buffer(2)]],
    device InkMoeTile *tiles [[buffer(3)]],
    device uint *grids [[buffer(4)]],
    constant InkMoeParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup atomic_uint slot[INK_EXPERTS];
    threadgroup uint2 before[4];
    atomic_store_explicit(&slot[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < p.n_routes; i += INK_EXPERTS) atomic_fetch_add_explicit(&slot[ids[i]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = atomic_load_explicit(&slot[tid], memory_order_relaxed);
    const uint2 mine = uint2(count, (count + p.tile_rows - 1u) / p.tile_rows);
    uint2 at = simd_prefix_exclusive_sum(mine);
    const uint2 all = simd_sum(mine);
    if (lane == 0u) before[sg] = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < sg; ++i) at += before[i];
    for (uint k = 0u; k < mine.y; ++k) tiles[at.y + k] = InkMoeTile{tid, at.x + k * p.tile_rows, min(count - k * p.tile_rows, p.tile_rows)};
    if (tid == 0u) {
        const uint total = before[0].y + before[1].y + before[2].y + before[3].y;
        grids[0] = p.grid_up;
        grids[1] = total;
        grids[2] = 1u;
        grids[4] = p.grid_down;
        grids[5] = total;
        grids[6] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_store_explicit(&slot[tid], at.x, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < p.n_routes; i += INK_EXPERTS) {
        sorted[atomic_fetch_add_explicit(&slot[ids[i]], 1u, memory_order_relaxed)] = InkSortedRoute{i / INK_TOP_K, i % INK_TOP_K, weights[i]};
    }
}

// Decodes part of a block into 32 halves at dst. PARTS threads share a block: 2 take 16 weights each, 4 take 8.
template <uint PARTS>
inline void ink_load32(device const BlockIQ4_NL &b, uint part, threadgroup half *dst, threadgroup const half2 *t) {
    const half d = b.d;
    threadgroup half4 *out = reinterpret_cast<threadgroup half4 *>(dst);
    #pragma unroll
    for (uint i = 0u; i < 4u / PARTS; ++i) {
        const uint q = part * (4u / PARTS) + i;
        const ushort2 r = ushort2(*reinterpret_cast<device const packed_ushort2 *>(b.qs + q * 4u));
        const half2 w0 = t[r.x & 0xFFu], w1 = t[r.x >> 8], w2 = t[r.y & 0xFFu], w3 = t[r.y >> 8];
        out[q] = half4(w0.x, w1.x, w2.x, w3.x) * d;
        out[q + 4u] = half4(w0.y, w1.y, w2.y, w3.y) * d;
    }
}

template <uint PARTS>
inline void ink_load32(device const BlockQ8_0 &b, uint part, threadgroup half *dst, threadgroup const half2 *) {
    const half d = b.d;
    threadgroup half4 *out = reinterpret_cast<threadgroup half4 *>(dst);
    device const packed_char4 *q = reinterpret_cast<device const packed_char4 *>(b.qs);
    #pragma unroll
    for (uint i = part * (8u / PARTS); i < (part + 1u) * (8u / PARTS); ++i) out[i] = half4(q[i]) * d;
}

// Byte table of the IQ4_NL values: both weights of a byte. A barrier must follow.
inline void ink_fill_tile_table(threadgroup half2 *t, uint tid, uint threads) {
    for (uint i = tid; i < 256u; i += threads) t[i] = half2(half(kIq4Values[i & 15u]), half(kIq4Values[i >> 4]));
}

// Gate and up of outputs n0 .. n0 + 31 for one tile. Grid: (1152 / 32, tiles) TGs of 4 * ROWS threads
template <typename Block, uint ROWS>
kernel void ink_tile_gate_up(
    device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
    device const InkSortedRoute *routes [[buffer(2)]], device const InkMoeTile *tiles [[buffer(3)]],
    device float *inter [[buffer(4)]], constant InkMoeParams &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint mem[(ROWS + 64u) * 20u]; // rows by 40 halves: inputs, gate weights, up weights
    threadgroup uint rows[ROWS], orig[ROWS];
    threadgroup half2 table[256];
    const uint n0 = tg_id.x * 32u;
    const InkMoeTile tile = tiles[tg_id.y];
    if (tile.cnt == 0u) return;
    ink_fill_tile_table(table, tid, 4u * ROWS);
    if (tid < ROWS) {
        const InkSortedRoute r = routes[tile.s0 + (tid < tile.cnt ? tid : 0u)];
        rows[tid] = r.row;
        orig[tid] = r.row * INK_TOP_K + r.rank;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint kParts = ROWS / 16u; // threads per weight block
    threadgroup half *A = reinterpret_cast<threadgroup half *>(mem), *Bg = A + ROWS * 40u, *Bu = Bg + 32u * 40u;
    const uint nb = INK_HIDDEN / 32u;
    device const Block *w = reinterpret_cast<device const Block *>(W) + (ulong(tile.eid) * 2u * INK_FFN + n0) * nb;
    const uint ar = tid >> 2, ac = (tid & 3u) * 8u;
    const uint br = tid / kParts, bp = tid % kParts;
    device const Block *wr = w + (br < 32u ? br : ulong(INK_FFN) + br - 32u) * nb;
    threadgroup half *bdst = Bg + br * 40u;
    device const float4 *xr = reinterpret_cast<device const float4 *>(X + ulong(rows[ar]) * INK_HIDDEN + ac);
    threadgroup half4 *adst = reinterpret_cast<threadgroup half4 *>(A + ar * 40u + ac);
    const bool live = ar < tile.cnt;

    // Each simdgroup owns 16 rows by 16 outputs of gate and of up. Simdgroups without rows only help with the decoding.
    const uint sm = (sg >> 1) * 16u, sn = (sg & 1u) * 16u;
    const bool busy = sm < tile.cnt;
    simdgroup_float8x8 g[2][2], u[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    for (uint b = 0u; b < nb; ++b) {
        adst[0] = live ? half4(xr[b * 8u]) : half4(0.0h);
        adst[1] = live ? half4(xr[b * 8u + 1u]) : half4(0.0h);
        ink_load32<kParts>(wr[b], bp, bdst, table);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (busy) {
            #pragma unroll
            for (uint k = 0u; k < 32u; k += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, A + sm * 40u + k, 40u);
                simdgroup_load(a1, A + (sm + 8u) * 40u + k, 40u);
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_half8x8 m;
                    simdgroup_load(m, Bg + (sn + j * 8u) * 40u + k, 40u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(g[0][j], a0, m, g[0][j]);
                    simdgroup_multiply_accumulate(g[1][j], a1, m, g[1][j]);
                    simdgroup_load(m, Bu + (sn + j * 8u) * 40u + k, 40u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(u[0][j], a0, m, u[0][j]);
                    simdgroup_multiply_accumulate(u[1][j], a1, m, u[1][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Gate and up of 16 rows at a time replace the inputs: 2 x 16 x 32 floats.
    threadgroup float *C = reinterpret_cast<threadgroup float *>(mem);
    for (uint part = 0u; part * 16u < tile.cnt; ++part) {
        if ((sg >> 1) == part) {
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_store(g[i][j], C + i * 8u * 32u + sn + j * 8u, 32u);
                    simdgroup_store(u[i][j], C + 512u + i * 8u * 32u + sn + j * 8u, 32u);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint cr = tid >> 3, cc = (tid & 7u) * 4u, r = part * 16u + cr;
        if (cr < 16u && r < tile.cnt) {
            const float4 gv = reinterpret_cast<threadgroup const float4 *>(C + cr * 32u + cc)[0];
            const float4 uv = reinterpret_cast<threadgroup const float4 *>(C + 512u + cr * 32u + cc)[0];
            *reinterpret_cast<device float4 *>(inter + ulong(orig[r]) * INK_FFN + n0 + cc) =
                p.situ_beta * tanh(gv / p.situ_beta) * ink_sigmoid(gv) * p.situ_linear_beta * tanh(uv / p.situ_linear_beta);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Down projection of one tile, scaled by the route weights. Grid: (2304 / 64, tiles) TGs of 4 * ROWS threads
template <typename Block, uint ROWS>
kernel void ink_tile_down(
    device const uchar *W [[buffer(0)]], device const float *inter [[buffer(1)]],
    device const InkSortedRoute *routes [[buffer(2)]], device const InkMoeTile *tiles [[buffer(3)]],
    device float *route_out [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint mem[(ROWS + 64u) * 20u];
    threadgroup uint orig[ROWS];
    threadgroup float rw[ROWS];
    threadgroup half2 table[256];
    const uint n0 = tg_id.x * 64u;
    const InkMoeTile tile = tiles[tg_id.y];
    if (tile.cnt == 0u) return;
    ink_fill_tile_table(table, tid, 4u * ROWS);
    if (tid < ROWS) {
        const InkSortedRoute r = routes[tile.s0 + (tid < tile.cnt ? tid : 0u)];
        orig[tid] = r.row * INK_TOP_K + r.rank;
        rw[tid] = r.weight;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint kParts = ROWS / 16u;
    threadgroup half *A = reinterpret_cast<threadgroup half *>(mem), *B = A + ROWS * 40u;
    const uint nb = INK_FFN / 32u;
    const uint ar = tid >> 2, ac = (tid & 3u) * 8u, br = tid / kParts, bp = tid % kParts;
    device const Block *wr = reinterpret_cast<device const Block *>(W) + (ulong(tile.eid) * INK_HIDDEN + n0 + br) * nb;
    threadgroup half *bdst = B + br * 40u;
    device const float4 *xr = reinterpret_cast<device const float4 *>(inter + ulong(orig[ar]) * INK_FFN + ac);
    threadgroup half4 *adst = reinterpret_cast<threadgroup half4 *>(A + ar * 40u + ac);
    const bool live = ar < tile.cnt;
    const uint sm = (sg >> 1) * 16u, sn = (sg & 1u) * 32u;
    const bool busy = sm < tile.cnt;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint b = 0u; b < nb; ++b) {
        adst[0] = live ? half4(xr[b * 8u]) : half4(0.0h);
        adst[1] = live ? half4(xr[b * 8u + 1u]) : half4(0.0h);
        ink_load32<kParts>(wr[b], bp, bdst, table);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (busy) {
            #pragma unroll
            for (uint k = 0u; k < 32u; k += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, A + sm * 40u + k, 40u);
                simdgroup_load(a1, A + (sm + 8u) * 40u + k, 40u);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_half8x8 m;
                    simdgroup_load(m, B + (sn + j * 8u) * 40u + k, 40u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(acc[0][j], a0, m, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a1, m, acc[1][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *C = reinterpret_cast<threadgroup float *>(mem);
    for (uint part = 0u; part * 16u < tile.cnt; ++part) {
        if ((sg >> 1) == part) {
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[i][j], C + i * 8u * 64u + sn + j * 8u, 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint cr = tid >> 3, cc = (tid & 7u) * 8u, r = part * 16u + cr;
        if (cr < 16u && r < tile.cnt) {
            threadgroup const float4 *src = reinterpret_cast<threadgroup const float4 *>(C + cr * 64u + cc);
            device float4 *dst = reinterpret_cast<device float4 *>(route_out + ulong(orig[r]) * INK_HIDDEN + n0 + cc);
            dst[0] = src[0] * rw[r];
            dst[1] = src[1] * rw[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define INK_TILE_KERNELS(NAME, BLOCK, ROWS)                                                                            \
    template [[host_name("ink_tile_gate_up_" NAME)]] kernel void ink_tile_gate_up<BLOCK, ROWS>(                        \
        device const uchar *, device const float *, device const InkSortedRoute *, device const InkMoeTile *,          \
        device float *, constant InkMoeParams &, uint2, uint, uint);                                                   \
    template [[host_name("ink_tile_down_" NAME)]] kernel void ink_tile_down<BLOCK, ROWS>(                              \
        device const uchar *, device const float *, device const InkSortedRoute *, device const InkMoeTile *,          \
        device float *, uint2, uint, uint);

INK_TILE_KERNELS("iq4_32", BlockIQ4_NL, 32u)
INK_TILE_KERNELS("q8_32", BlockQ8_0, 32u)
INK_TILE_KERNELS("iq4_64", BlockIQ4_NL, 64u)
INK_TILE_KERNELS("q8_64", BlockQ8_0, 64u)
