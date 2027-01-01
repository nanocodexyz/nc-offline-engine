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
// Grid: (M, n_query) TGs of 192 threads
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
    const uint row = tg_id.x, qi = tg_id.y;
    if (row >= p.M || qi >= p.n_query) return;
    const uint n4 = INK_HIDDEN / 4u;
    threadgroup float part[6][INK_STATIC_MAX + 2u];
    device const float4 *q = query + ulong(qi) * n4;
    device const float4 *xr = cur + ulong(row) * n4;

    float acc[INK_STATIC_MAX + 2u];
    for (uint i = 0u; i < INK_STATIC_MAX + 2u; ++i) acc[i] = 0.0f;
    float4 c[3];
    for (uint i = 0u; i < 3u; ++i) {
        const uint k = i * 192u + tid;
        const float4 qv = q[k];
        for (uint s = 0u; s < p.n_static; ++s) {
            acc[s] += dot(states[(ulong(p.ids[s]) * p.stride_rows + row) * n4 + k], qv);
        }
        c[i] = p.has_cur ? xr[k] : float4(0.0f);
        acc[INK_STATIC_MAX] += dot(c[i], qv);
        acc[INK_STATIC_MAX + 1u] += dot(c[i], c[i]);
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
    const float inv = rsqrt(sum[INK_STATIC_MAX + 1u] / float(INK_HIDDEN) + 1e-6f);
    const float scale = 1.0f / sqrt(float(INK_HIDDEN));
    float w[INK_STATIC_MAX + 1u];
    float top = p.has_cur ? sum[INK_STATIC_MAX] * inv * scale : -1e30f;
    w[INK_STATIC_MAX] = top;
    for (uint s = 0u; s < INK_STATIC_MAX; ++s) {
        w[s] = s < p.n_static ? sum[s] * scale : -1e30f;
        top = max(top, w[s]);
    }
    float total = 0.0f;
    for (uint s = 0u; s <= INK_STATIC_MAX; ++s) {
        const bool used = s < INK_STATIC_MAX ? s < p.n_static : p.has_cur != 0u;
        w[s] = used ? exp(w[s] - top) : 0.0f;
        total += w[s];
    }
    const float norm = 1.0f / total;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0.0f;
    for (uint i = 0u; i < 3u; ++i) {
        const uint k = i * 192u + tid;
        float4 v = c[i] * (inv * w[INK_STATIC_MAX] * norm);
        for (uint s = 0u; s < p.n_static; ++s) {
            v += states[(ulong(p.ids[s]) * p.stride_rows + row) * n4 + k] * (w[s] * norm);
        }
        c[i] = v;
        ss += dot(v, v);
    }
    device float4 *dst = out + (ulong(qi) * p.stride_rows + row) * n4;
    if (!p.has_norm) {
        for (uint i = 0u; i < 3u; ++i) dst[i * 192u + tid] = c[i];
        return;
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg][0] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv2 = rsqrt((part[0][0] + part[1][0] + part[2][0] + part[3][0] + part[4][0] + part[5][0]) / float(INK_HIDDEN) + 1e-6f);
    device const float4 *nw = reinterpret_cast<device const float4 *>(norm_w + p.norm_off[qi]);
    for (uint i = 0u; i < 3u; ++i) {
        const uint k = i * 192u + tid;
        dst[k] = c[i] * inv2 * nw[k];
    }
}

// ----------------------------------------------------------------------------
// Loop controllers: gate = down * [norm(cur); norm(message)], then
// out = cur - tanh(forget * gate) * cur + tanh(gain * gate) * message
// cur and out: [controller - first][stride_rows][2304]. message: [controller][stride_rows][2304].
// ----------------------------------------------------------------------------
// Grid: (64 / 4, M, count) TGs of 128 threads, one output per simdgroup
kernel void ink_ctrl_down(
    device const float4 *cur [[buffer(0)]],
    device const float4 *msg [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *gate [[buffer(3)]],
    constant InkCtrlParams &p [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint o = tg_id.x * 4u + sg, row = tg_id.y, ci = tg_id.z;
    if (row >= p.M || o >= INK_GATE_RANK || ci >= p.count) return;
    const uint n4 = INK_HIDDEN / 4u;
    const uint ctrl = p.first + ci;
    device const float4 *w = reinterpret_cast<device const float4 *>(weights + p.down_off[ctrl]) + ulong(o) * 2u * n4;
    device const float4 *xc = cur + (ulong(p.shared_in ? 0u : ci) * p.stride_rows + row) * n4;
    device const float4 *xm = msg + (ulong(ctrl) * p.stride_rows + row) * n4;
    float dc = 0.0f, dm = 0.0f, sc = 0.0f, sm = 0.0f;
    for (uint k = lane; k < n4; k += 32u) {
        const float4 a = xc[k], b = xm[k];
        dc += dot(w[k], a);
        dm += dot(w[n4 + k], b);
        sc += dot(a, a);
        sm += dot(b, b);
    }
    const float4 s = simd_sum(float4(dc, dm, sc, sm));
    if (lane == 0u) {
        gate[(ulong(ctrl) * p.stride_rows + row) * INK_GATE_RANK + o] =
            s.x * rsqrt(s.z / float(INK_HIDDEN) + 1e-6f) + s.y * rsqrt(s.w / float(INK_HIDDEN) + 1e-6f);
    }
}

// Grid: (2304 / 128, M, count) TGs of 128 threads: a simdgroup makes 2 outputs per step
kernel void ink_ctrl_apply(
    device const float *cur [[buffer(0)]],
    device const float *msg [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device const float4 *gate [[buffer(3)]],
    constant InkCtrlParams &p [[buffer(4)]],
    device float *out [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id.y, ci = tg_id.z;
    if (row >= p.M || ci >= p.count) return;
    const uint ctrl = p.first + ci;
    const uint half_sg = lane >> 4, c = lane & 15u;
    device const float4 *gw = reinterpret_cast<device const float4 *>(weights + p.gain_off[ctrl]);
    device const float4 *fw = reinterpret_cast<device const float4 *>(weights + p.forget_off[ctrl]);
    const float4 g = gate[(ulong(ctrl) * p.stride_rows + row) * (INK_GATE_RANK / 4u) + c];
    const ulong in_row = (ulong(p.shared_in ? 0u : ci) * p.stride_rows + row) * INK_HIDDEN;
    const ulong out_row = (ulong(ci) * p.stride_rows + row) * INK_HIDDEN;
    const ulong msg_row = (ulong(ctrl) * p.stride_rows + row) * INK_HIDDEN;
    for (uint i = 0u; i < 16u; ++i) {
        const uint o = tg_id.x * 128u + sg * 32u + i * 2u + half_sg;
        float2 s = float2(dot(gw[ulong(o) * 16u + c], g), dot(fw[ulong(o) * 16u + c], g));
        s += simd_shuffle_xor(s, 8);
        s += simd_shuffle_xor(s, 4);
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 1);
        if (c == 0u) {
            const float x = cur[in_row + o];
            out[out_row + o] = x - tanh(s.y) * x + tanh(s.x) * msg[msg_row + o];
        }
    }
}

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

// Keys (clipped) or values (RMS-normalized) of one KV head, written as f16.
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
    const bool is_v = tg_id.y != 0u;
    if (row >= p.M) return;
    const InkRow r = rows[row];
    const InkLane ln = lanes[r.lane];
    device const float *X = is_v ? V : K;
    device float *hist = ink_hist(ln.state, p.visit) + (is_v ? INK_CONV_OFF_V : INK_CONV_OFF_K) * 3u;
    const uint ch = h * INK_HEAD_DIM + lane * 4u;
    const float4 x0 = ink_past(X, hist, row, r.idx, INK_KV_DIM, ch, 0u);
    const float4 x1 = ink_past(X, hist, row, r.idx, INK_KV_DIM, ch, 1u);
    const float4 x2 = ink_past(X, hist, row, r.idx, INK_KV_DIM, ch, 2u);
    const float4 x3 = ink_past(X, hist, row, r.idx, INK_KV_DIM, ch, 3u);
    float4 y = x0 + ink_conv4(x0, x1, x2, x3, reinterpret_cast<device const float4 *>(is_v ? v_conv : k_conv) + ch);
    const bool full = p.kv_mode == INK_KV_PAGE;
    if (full) {
        const float4 tap = *reinterpret_cast<device const float4 *>((is_v ? v_dyn : k_dyn) + ulong(row) * 32u + h * 4u);
        y += tap.x * x0 + tap.y * x1 + tap.z * x2 + tap.w * x3;
    }
    y *= full ? (1.0f / 3.0f) : 0.4472135954999579f;
    const float ss = simd_sum(dot(y, y));
    if (is_v) {
        y *= rsqrt(ss / float(INK_HEAD_DIM) + p.scale);
    } else {
        y *= p.clip / max(sqrt(ss), p.clip);
    }

    device uchar *dst;
    const uint vec = INK_HEAD_DIM * 2u;
    if (p.kv_mode == INK_KV_RING) {
        dst = ln.state + p.ring_base + ulong(p.kv_index) * INK_RING_VISIT_BYTES + (is_v ? INK_RING_KV_BYTES : 0u) +
              (h * INK_WINDOW + r.pos % INK_WINDOW) * vec;
    } else if (full) {
        const uint page = pages[ln.page_offset + r.pos / INK_PAGE_TOKENS];
        dst = kv_pool + (ulong(page) * p.n_kv_visits + p.kv_index) * INK_PAGE_VISIT_BYTES + (is_v ? INK_PAGE_KV_BYTES : 0u) +
              (h * INK_PAGE_TOKENS + r.pos % INK_PAGE_TOKENS) * vec;
    } else {
        dst = chunk + ((is_v ? INK_KV_HEADS : 0u) + h) * ulong(p.stride_rows) * vec + ulong(row) * vec;
    }
    reinterpret_cast<device half4 *>(dst)[lane] = half4(y);
    if (p.inline_state) ink_push_hist(hist, ch, x0, x1, x2);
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
// Grid: (8 KV heads, n_split, M) TGs of 128 threads
// ----------------------------------------------------------------------------
constant uint ink_attn_mode [[function_constant(0)]]; // INK_KV_*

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
    device const uchar *kv_pool [[buffer(7)]],
    device const uchar *chunk [[buffer(8)]],
    constant InkVisitParams &p [[buffer(9)]],
    device float *part_o [[buffer(10)]],         // [M][n_split][24][128]
    device float *part_l [[buffer(11)]],         // [M][n_split][24]
    device const float *gate [[buffer(12)]],
    device float *out [[buffer(13)]],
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
    const float4 q0 = q[lane] * scale, q1 = q[32u + lane] * scale, q2 = q[64u + lane] * scale;
    device const float *rr = R + ulong(row) * INK_REL_DIM + qh * INK_REL;
    const bool rel_lane = lane < INK_REL;
    const float3 rv = rel_lane ? float3(rr[lane], rr[INK_REL + lane], rr[2u * INK_REL + lane]) : float3(0.0f);
    device const float *sk = sinks + ulong(row) * INK_Q_HEADS + qh;
    const float3 sink = float3(sk[0], sk[1], sk[2]);
    const uint vec4s = INK_HEAD_DIM / 4u;

    const float3 qn = sqrt(simd_sum(float3(dot(q0, q0), dot(q1, q1), dot(q2, q2))));
    const float3 rn = sqrt(simd_sum(rv * rv));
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
        #define INK_HEAD_STEP(Q_, O_, C_)                                                                              \
            {                                                                                                          \
                float4 s = simd_sum(float4(dot(Q_, k[0]), dot(Q_, k[1]), dot(Q_, k[2]), dot(Q_, k[3])) + ra * rv.C_);  \
                float4 t = simd_sum(float4(dot(Q_, k[4]), dot(Q_, k[5]), dot(Q_, k[6]), dot(Q_, k[7])) + rc * rv.C_);  \
                s = exp(s + low - lower.C_);                                                                           \
                t = exp(t + high - lower.C_);                                                                          \
                O_ += v[0] * s.x + v[1] * s.y + v[2] * s.z + v[3] * s.w + v[4] * t.x + v[5] * t.y + v[6] * t.z +       \
                      v[7] * t.w;                                                                                      \
                l.C_ += dot(s + t, float4(1.0f));                                                                      \
            }
        INK_HEAD_STEP(q0, o0, x)
        INK_HEAD_STEP(q1, o1, y)
        INK_HEAD_STEP(q2, o2, z)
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

// Attention of 8 consecutive rows of one lane and one query head, for prompts. One simdgroup does it alone: scores and
// outputs go through the matrix units, 32 keys at a time, with K and V read straight from device memory.
// Grid: (24 heads, M / 8) TGs of 32 threads. rel_pad holds the bias table with INK_REL_PAD zero rows on either side.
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
    device const float *gate [[buffer(12)]],
    device float *out [[buffer(13)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint qh = tg_id.x, h = qh / INK_Q_PER_KV, row0 = tg_id.y * 8u;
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
    for (uint b = 0u; b < n_blocks; ++b) {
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
    const float norm = 1.0f / (quad_sum(l) + exp(-shift));
    // Results leave through the score buffer, 32 columns at a time
    for (uint part = 0u; part < 4u; ++part) {
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) simdgroup_store(o[part * 4u + k], st + k * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row0 + i < p.M) {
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

// 8 consecutive weights of a row, as two float4 without the block scale; lane selects 4 lanes per block.
struct InkIq4 {
    typedef BlockIQ4_NL Block;
    static inline float eval(device const Block &b, uint l, device const float *x, threadgroup const float *lut) {
        const uchar4 c = *reinterpret_cast<device const packed_uchar4 *>(b.qs + l * 4u);
        const uchar4 lo = c & 0x0Fu, hi = c >> 4;
        const float4 a = float4(lut[lo.x], lut[lo.y], lut[lo.z], lut[lo.w]);
        const float4 h = float4(lut[hi.x], lut[hi.y], lut[hi.z], lut[hi.w]);
        device const float4 *xv = reinterpret_cast<device const float4 *>(x + l * 4u);
        return float(b.d) * (dot(a, xv[0]) + dot(h, xv[4]));
    }
};

struct InkQ8 {
    typedef BlockQ8_0 Block;
    static inline float eval(device const Block &b, uint l, device const float *x, threadgroup const float *) {
        device const packed_char4 *q = reinterpret_cast<device const packed_char4 *>(b.qs + l * 8u);
        device const float4 *xv = reinterpret_cast<device const float4 *>(x + l * 8u);
        return float(b.d) * (dot(float4(q[0]), xv[0]) + dot(float4(q[1]), xv[1]));
    }
};

// One route: gate and up projection of its expert, activation. Grid: (1152 / 4, M * 8) TGs of 128 threads
template <typename Fmt>
inline void ink_moe_gate_up(
    device const uchar *W, device const float *X, device const uint *ids, device float *inter,
    constant InkMoeParams &p, threadgroup float *lut, uint2 tg_id, uint tid, uint lane, uint sg
) {
    const uint route = tg_id.y;
    if (route >= p.M * INK_TOP_K) return;
    if (tid < 16u) lut[tid] = kIq4Values[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nb = INK_HIDDEN / 32u;
    const uint out = tg_id.x * 4u + sg;
    device const typename Fmt::Block *w = reinterpret_cast<device const typename Fmt::Block *>(W);
    device const typename Fmt::Block *g = w + (ulong(ids[route]) * 2u * INK_FFN + out) * nb;
    device const typename Fmt::Block *u = g + ulong(INK_FFN) * nb;
    device const float *x = X + ulong(route / INK_TOP_K) * INK_HIDDEN;
    const uint l = lane & 3u;
    float2 s = float2(0.0f);
    for (uint b = lane >> 2; b < nb; b += 8u) {
        s += float2(Fmt::eval(g[b], l, x + b * 32u, lut), Fmt::eval(u[b], l, x + b * 32u, lut));
    }
    s = simd_sum(s);
    if (lane == 0u) inter[ulong(route) * INK_FFN + out] = ink_situ(s.x, s.y, p);
}

// Down projection summed over the 8 routes of a row. Grid: (2304 / 8, M) TGs of 128 threads, 2 outputs per simdgroup
template <typename Fmt>
inline void ink_moe_down(
    device const uchar *W, device const float *inter, device const uint *ids, device const float *weights,
    device float *out, constant InkMoeParams &p, threadgroup float *lut, uint2 tg_id, uint tid, uint lane, uint sg
) {
    const uint row = tg_id.y;
    if (row >= p.M) return;
    if (tid < 16u) lut[tid] = kIq4Values[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nb = INK_FFN / 32u;
    const uint o = tg_id.x * 8u + sg * 2u + (lane >> 4);
    const uint l = lane & 3u;
    device const typename Fmt::Block *w = reinterpret_cast<device const typename Fmt::Block *>(W);
    float total = 0.0f;
    for (uint k = 0u; k < INK_TOP_K; ++k) {
        const uint route = row * INK_TOP_K + k;
        device const typename Fmt::Block *d = w + (ulong(ids[route]) * INK_HIDDEN + o) * nb;
        device const float *x = inter + ulong(route) * INK_FFN;
        float s = 0.0f;
        for (uint b = (lane >> 2) & 3u; b < nb; b += 4u) s += Fmt::eval(d[b], l, x + b * 32u, lut);
        total += s * weights[route];
    }
    total += simd_shuffle_xor(total, 8);
    total += simd_shuffle_xor(total, 4);
    total += simd_shuffle_xor(total, 2);
    total += simd_shuffle_xor(total, 1);
    if ((lane & 15u) == 0u) out[ulong(row) * INK_HIDDEN + o] = total;
}

#define INK_MOE_KERNELS(NAME, FMT)                                                                                     \
    kernel void ink_moe_gate_up_##NAME(                                                                                \
        device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]], device const uint *ids [[buffer(2)]], \
        device float *inter [[buffer(3)]], constant InkMoeParams &p [[buffer(4)]],                                     \
        uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                        \
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                         \
        threadgroup float lut[16];                                                                                     \
        ink_moe_gate_up<FMT>(W, X, ids, inter, p, lut, tg_id, tid, lane, sg);                                          \
    }                                                                                                                  \
    kernel void ink_moe_down_##NAME(                                                                                   \
        device const uchar *W [[buffer(0)]], device const float *inter [[buffer(1)]],                                  \
        device const uint *ids [[buffer(2)]], device const float *weights [[buffer(3)]],                               \
        device float *out [[buffer(4)]], constant InkMoeParams &p [[buffer(5)]],                                       \
        uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                        \
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                         \
        threadgroup float lut[16];                                                                                     \
        ink_moe_down<FMT>(W, inter, ids, weights, out, p, lut, tg_id, tid, lane, sg);                                  \
    }

INK_MOE_KERNELS(iq4, InkIq4)
INK_MOE_KERNELS(q8, InkQ8)

// ============================================================================
// Prompt processing: routes are bucketed by expert (moe_bucket_sort_tiles), then each expert multiplies up to 32 rows
// at once with half-precision matrix units.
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

// Loads 32 weights of one row as half: two threads per row, h = 0 or 1.
inline void ink_load32(device const BlockIQ4_NL &b, uint h, threadgroup half *dst, threadgroup const half *lut) {
    const ushort4 r = ushort4(*reinterpret_cast<device const packed_ushort4 *>(b.qs + h * 8u));
    const uchar4 a = as_type<uchar4>(r.xy), c = as_type<uchar4>(r.zw);
    const uchar4 al = a & 15u, ah = a >> 4, cl = c & 15u, ch = c >> 4;
    const half d = b.d;
    threadgroup half4 *out = reinterpret_cast<threadgroup half4 *>(dst + h * 8u);
    out[0] = half4(lut[al.x], lut[al.y], lut[al.z], lut[al.w]) * d;
    out[1] = half4(lut[cl.x], lut[cl.y], lut[cl.z], lut[cl.w]) * d;
    out[4] = half4(lut[ah.x], lut[ah.y], lut[ah.z], lut[ah.w]) * d;
    out[5] = half4(lut[ch.x], lut[ch.y], lut[ch.z], lut[ch.w]) * d;
}

inline void ink_load32(device const BlockQ8_0 &b, uint h, threadgroup half *dst, threadgroup const half *) {
    device const packed_char4 *q = reinterpret_cast<device const packed_char4 *>(b.qs + h * 16u);
    const half d = b.d;
    threadgroup half4 *out = reinterpret_cast<threadgroup half4 *>(dst + h * 16u);
    for (uint i = 0u; i < 4u; ++i) out[i] = half4(q[i]) * d;
}

// Gate and up rows n0 .. n0 + 31 of one tile. Grid: (1152 / 32, tiles) TGs of 128 threads
template <typename Block>
inline void ink_tile_gate_up(
    device const uchar *W, device const float *X, device const InkSortedRoute *routes, device const InkMoeTile *tiles,
    device float *inter, constant InkMoeParams &p, threadgroup half *A, threadgroup uint *rows, threadgroup uint *orig,
    threadgroup half *lut, uint2 tg_id, uint tid, uint sg
) {
    const uint n0 = tg_id.x * 32u;
    const InkMoeTile tile = tiles[tg_id.y];
    if (tile.cnt == 0u) return;
    if (tid < 16u) lut[tid] = half(kIq4Values[tid]);
    if (tid < 32u) {
        const bool used = tid < tile.cnt;
        const InkSortedRoute r = routes[tile.s0 + (used ? tid : 0u)];
        rows[tid] = r.row;
        orig[tid] = r.row * INK_TOP_K + r.rank;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half *Bg = A + 32u * 40u, *Bu = Bg + 32u * 40u;
    const uint nb = INK_HIDDEN / 32u;
    device const Block *w = reinterpret_cast<device const Block *>(W) + (ulong(tile.eid) * 2u * INK_FFN + n0) * nb;
    const uint ar = tid >> 2, ac = (tid & 3u) * 8u;
    const bool up = tid >= 64u;
    const uint br = (tid & 63u) >> 1, bh = tid & 1u;
    device const Block *wr = w + (ulong(up ? INK_FFN : 0u) + br) * nb;
    threadgroup half *bdst = (up ? Bu : Bg) + br * 40u;
    device const float4 *xr = reinterpret_cast<device const float4 *>(X + ulong(rows[ar]) * INK_HIDDEN + ac);
    threadgroup half4 *adst = reinterpret_cast<threadgroup half4 *>(A + ar * 40u + ac);
    const bool live = ar < tile.cnt;

    // Each simdgroup owns 16 rows by 16 outputs of gate and of up. Tiles of up to 16 rows leave the lower half idle.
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
        ink_load32(wr[b], bh, bdst, lut);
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
    // Gate and up results replace the inputs: 2 x 32 x 32 floats do not fit in 7680 bytes, so go one half at a time.
    threadgroup float *C = reinterpret_cast<threadgroup float *>(A);
    for (uint part = 0u; part < 2u; ++part) {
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
        if (r < tile.cnt) {
            const float4 gv = reinterpret_cast<threadgroup const float4 *>(C + cr * 32u + cc)[0];
            const float4 uv = reinterpret_cast<threadgroup const float4 *>(C + 512u + cr * 32u + cc)[0];
            *reinterpret_cast<device float4 *>(inter + ulong(orig[r]) * INK_FFN + n0 + cc) =
                p.situ_beta * tanh(gv / p.situ_beta) * ink_sigmoid(gv) * p.situ_linear_beta * tanh(uv / p.situ_linear_beta);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Down projection of one tile, scaled by the route weights. Grid: (2304 / 64, tiles) TGs of 128 threads
template <typename Block>
inline void ink_tile_down(
    device const uchar *W, device const float *inter, device const InkSortedRoute *routes, device const InkMoeTile *tiles,
    device float *route_out, threadgroup half *A, threadgroup uint *orig, threadgroup float *rw,
    threadgroup half *lut, uint2 tg_id, uint tid, uint sg
) {
    const uint n0 = tg_id.x * 64u;
    const InkMoeTile tile = tiles[tg_id.y];
    if (tile.cnt == 0u) return;
    if (tid < 16u) lut[tid] = half(kIq4Values[tid]);
    if (tid < 32u) {
        const bool used = tid < tile.cnt;
        const InkSortedRoute r = routes[tile.s0 + (used ? tid : 0u)];
        orig[tid] = r.row * INK_TOP_K + r.rank;
        rw[tid] = r.weight;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half *B = A + 32u * 40u;
    const uint nb = INK_FFN / 32u;
    const uint ar = tid >> 2, ac = (tid & 3u) * 8u, br = tid >> 1, bh = tid & 1u;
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
        ink_load32(wr[b], bh, bdst, lut);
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
    threadgroup float *C = reinterpret_cast<threadgroup float *>(A);
    for (uint part = 0u; part < 2u; ++part) {
        if ((sg >> 1) == part) {
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[i][j], C + i * 8u * 64u + sn + j * 8u, 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint cr = tid >> 3, cc = (tid & 7u) * 8u, r = part * 16u + cr;
        if (r < tile.cnt) {
            threadgroup const float4 *src = reinterpret_cast<threadgroup const float4 *>(C + cr * 64u + cc);
            device float4 *dst = reinterpret_cast<device float4 *>(route_out + ulong(orig[r]) * INK_HIDDEN + n0 + cc);
            dst[0] = src[0] * rw[r];
            dst[1] = src[1] * rw[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define INK_TILE_KERNELS(NAME, BLOCK)                                                                                  \
    kernel void ink_tile_gate_up_##NAME(                                                                               \
        device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],                                      \
        device const InkSortedRoute *routes [[buffer(2)]], device const InkMoeTile *tiles [[buffer(3)]],               \
        device float *inter [[buffer(4)]], constant InkMoeParams &p [[buffer(5)]],                                     \
        uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                        \
        uint sg [[simdgroup_index_in_threadgroup]]) {                                                                  \
        threadgroup uint mem[2048];                                                                                    \
        threadgroup uint rows[32], orig[32];                                                                           \
        threadgroup half lut[16];                                                                                      \
        ink_tile_gate_up<BLOCK>(W, X, routes, tiles, inter, p, reinterpret_cast<threadgroup half *>(mem), rows, orig,  \
                                lut, tg_id, tid, sg);                                                                  \
    }                                                                                                                  \
    kernel void ink_tile_down_##NAME(                                                                                  \
        device const uchar *W [[buffer(0)]], device const float *inter [[buffer(1)]],                                  \
        device const InkSortedRoute *routes [[buffer(2)]], device const InkMoeTile *tiles [[buffer(3)]],               \
        device float *route_out [[buffer(4)]],                                                                         \
        uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                        \
        uint sg [[simdgroup_index_in_threadgroup]]) {                                                                  \
        threadgroup uint mem[2048];                                                                                    \
        threadgroup uint orig[32];                                                                                     \
        threadgroup float rw[32];                                                                                      \
        threadgroup half lut[16];                                                                                      \
        ink_tile_down<BLOCK>(W, inter, routes, tiles, route_out, reinterpret_cast<threadgroup half *>(mem), orig,   \
                             rw, lut, tg_id, tid, sg);                                                                 \
    }

INK_TILE_KERNELS(iq4, BlockIQ4_NL)
INK_TILE_KERNELS(q8, BlockQ8_0)
