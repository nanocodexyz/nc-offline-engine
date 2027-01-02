#include "qwen4_common.h"

// =====================================================================================================================
// Target kernels for steps of 1 to 32 rows and for prompts, made for Apple7 (M1). What they are built around, in cycles of an
// M1 Max:
//
// - 1 for a product with sum, 1 for a mask, 4 for a shift by a constant (8 by a variable), 4 to turn an integer into a
//   float, 14.5 for simd_sum, 2 for a shuffle, 18 for a product of two 8 x 8 matrices. So codes are not shifted and not
//   converted: bytes are loaded into registers of their own (packed_uchar4), signed bytes as normalized floats (r8snorm),
//   and a masked code of up to 10 bits is read as the bits of a half, which are code * 2^-24 exactly.
// - A core has 8 KB of cache, reads lines of 128 bytes and has 208 KB of registers for all its threads. So lanes take their
//   shares of a line one right after the other, the inputs stay in registers while the weights go by, and a thread holds as
//   little as it can, so that more threads wait for memory at once.
// - Every sum is in fp32. Nothing waits in threadgroup memory but sums that several simdgroups share.
//
// Dot tile, for projections of 1 and 2 rows and experts of up to 4: a lane holds its part of the inputs and walks down the
// weight rows.
// Matrix tile, for more rows: a simdgroup multiplies 8 weight rows by 8 inputs of 8 batch rows a step, both operands decoded
// into registers.
// =====================================================================================================================

#define ROWS_UNROLL _Pragma("clang loop unroll(full)")
#define ROWS_INLINE __attribute__((always_inline)) inline

constant constexpr float kCodeUnit = 16777216.0f;

// Weight planes of one tensor.
struct RowsPlanes {
    device const uchar *p0;
    device const uchar *p1;
    device const uchar *p2;
};

// ---------------------------------------------------------------------------------------------------------------------
// Formats. The unit is half a block, 16 weights of a row in v[4]. In the nibble planes those are elements 8 j + 0..7 (v[0]
// and v[2]) and 16 + 8 j + 0..7 (v[1] and v[3]), elsewhere 16 j + 0..15.
// ---------------------------------------------------------------------------------------------------------------------
struct RowsCoef {
    float2 scale; // of v[0], v[2] and of v[1], v[3]
    float2 bias;  // to add to every weight
};

struct RowsNibbles {
    ushort4 c[2];
    static RowsNibbles load(device const uchar *p, uint block, uint j) {
        device const packed_uchar4 *c = reinterpret_cast<device const packed_uchar4 *>(p) + block * 4u + 2u * j;
        return RowsNibbles{{ushort4(c[0]), ushort4(c[1])}};
    }
    half4 low(uint i) const thread { return as_type<half4>(c[i] & 0x0F); }
    half4 high(uint i) const thread { return as_type<half4>(c[i] & 0xF0); } // 16 times as large
};

struct RowsQ5 { // Q5_SOA32: uint4 low nibbles | uint high bits, half2 (scale, min)
    static constant constexpr bool kNibbles = true, kBias = true;
    struct Raw { RowsNibbles c; ushort low, high; half2 dm; };
    static Raw load(RowsPlanes w, uint block, uint j) {
        return Raw{RowsNibbles::load(w.p0, block, j), w.p1[block * 8u + j], w.p1[block * 8u + j + 2u],
                   reinterpret_cast<device const half2 *>(w.p1)[block * 2u + 1u]};
    }
    static void value(Raw r, threadgroup const half2 *, thread float4 (&v)[4]) {
        constexpr float unit[8] = {16.0f, 8.0f, 4.0f, 2.0f, 1.0f, 0.5f, 0.25f, 0.125f}; // of a fifth bit, by its place in the byte
        ROWS_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            const half4 l = r.c.low(i), h = r.c.high(i);
            ROWS_UNROLL
            for (uint e = 0u; e < 4u; ++e) {
                const uint b = 4u * i + e;
                v[2u * i][e] = fma(float(as_type<half>(ushort(r.low & (1u << b)))), unit[b], float(l[e]));
                v[2u * i + 1u][e] = fma(float(as_type<half>(ushort(r.high & (1u << b)))), 16.0f * unit[b], float(h[e]));
            }
        }
    }
    static RowsCoef coef(Raw r) {
        const float d = float(r.dm.x);
        return RowsCoef{float2(d * kCodeUnit, d * (kCodeUnit / 16.0f)), float2(float(r.dm.y))};
    }
};

struct RowsQ6 { // Q6_SOA32: uint4 low nibbles | uint2 high pairs | half2 scales of elements 0..15 and 16..31
    static constant constexpr bool kNibbles = true, kBias = true;
    struct Raw { RowsNibbles c; ushort2 low, high; half2 d; };
    static Raw load(RowsPlanes w, uint block, uint j) {
        device const packed_uchar2 *h = reinterpret_cast<device const packed_uchar2 *>(w.p1) + block * 4u + j;
        return Raw{RowsNibbles::load(w.p0, block, j), ushort2(h[0]), ushort2(h[2]), reinterpret_cast<device const half2 *>(w.p2)[block]};
    }
    static void value(Raw r, threadgroup const half2 *, thread float4 (&v)[4]) {
        constexpr float unit[4] = {16.0f, 4.0f, 1.0f, 0.25f};
        ROWS_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            const half4 l = r.c.low(i), h = r.c.high(i);
            ROWS_UNROLL
            for (uint e = 0u; e < 4u; ++e) {
                v[2u * i][e] = fma(float(as_type<half>(ushort(r.low[i] & (3u << (2u * e))))), unit[e], float(l[e]));
                v[2u * i + 1u][e] = fma(float(as_type<half>(ushort(r.high[i] & (3u << (2u * e))))), 16.0f * unit[e], float(h[e]));
            }
        }
    }
    static RowsCoef coef(Raw r) {
        const float2 d = float2(r.d);
        return RowsCoef{d * float2(kCodeUnit, kCodeUnit / 16.0f), d * -32.0f};
    }
};

struct RowsQ4 { // Q4_SOA32: uint4 nibbles | half2 (scale, min)
    static constant constexpr bool kNibbles = true, kBias = true;
    struct Raw { RowsNibbles c; half2 dm; };
    static Raw load(RowsPlanes w, uint block, uint j) {
        return Raw{RowsNibbles::load(w.p0, block, j), reinterpret_cast<device const half2 *>(w.p1)[block]};
    }
    static void value(Raw r, threadgroup const half2 *, thread float4 (&v)[4]) {
        ROWS_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            v[2u * i] = float4(r.c.low(i));
            v[2u * i + 1u] = float4(r.c.high(i));
        }
    }
    static RowsCoef coef(Raw r) {
        const float d = float(r.dm.x);
        return RowsCoef{float2(d * kCodeUnit, d * (kCodeUnit / 16.0f)), float2(float(r.dm.y))};
    }
};

struct RowsIq4 { // IQ4_SOA32: uint4 nibbles | half scale. A byte of codes names both of its values in the table.
    static constant constexpr bool kNibbles = true, kBias = false;
    struct Raw { RowsNibbles c; half d; };
    static Raw load(RowsPlanes w, uint block, uint j) {
        return Raw{RowsNibbles::load(w.p0, block, j), reinterpret_cast<device const half *>(w.p1)[block]};
    }
    static void value(Raw r, threadgroup const half2 *table, thread float4 (&v)[4]) {
        ROWS_UNROLL
        for (uint i = 0u; i < 2u; ++i)
            ROWS_UNROLL
            for (uint e = 0u; e < 4u; ++e) {
                const half2 t = table[r.c.c[i][e]];
                v[2u * i][e] = float(t.x);
                v[2u * i + 1u][e] = float(t.y);
            }
    }
    static RowsCoef coef(Raw r) { return RowsCoef{float2(float(r.d)), float2(0.0f)}; }
};

struct RowsQ8 { // Q8_0 blocks: half scale, 32 signed bytes that are never -128
    static constant constexpr bool kNibbles = false, kBias = false;
    struct Raw { float4 c[4]; half d; };
    static Raw load(RowsPlanes w, uint block, uint j) {
        device const rg8snorm<float2> *c = reinterpret_cast<device const rg8snorm<float2> *>(w.p0) + block * 17u + 8u * j + 1u;
        Raw r;
        ROWS_UNROLL
        for (uint i = 0u; i < 4u; ++i) r.c[i] = float4(float2(c[2u * i]), float2(c[2u * i + 1u]));
        r.d = reinterpret_cast<device const half *>(w.p0)[block * 17u];
        return r;
    }
    static void value(Raw r, threadgroup const half2 *, thread float4 (&v)[4]) {
        ROWS_UNROLL
        for (uint i = 0u; i < 4u; ++i) v[i] = r.c[i];
    }
    static RowsCoef coef(Raw r) { return RowsCoef{float2(float(r.d) * 127.0f), float2(0.0f)}; }
};

struct RowsF16 {
    static constant constexpr bool kNibbles = false, kBias = false;
    struct Raw { half4 c[4]; };
    static Raw load(RowsPlanes w, uint block, uint j) {
        device const half4 *c = reinterpret_cast<device const half4 *>(w.p0) + block * 8u + 4u * j;
        return Raw{{c[0], c[1], c[2], c[3]}};
    }
    static void value(Raw r, threadgroup const half2 *, thread float4 (&v)[4]) {
        ROWS_UNROLL
        for (uint i = 0u; i < 4u; ++i) v[i] = float4(r.c[i]);
    }
    static RowsCoef coef(Raw) { return RowsCoef{float2(1.0f), float2(0.0f)}; }
};

struct RowsF32 {
    static constant constexpr bool kNibbles = false, kBias = false;
    struct Raw { float4 c[4]; };
    static Raw load(RowsPlanes w, uint block, uint j) {
        device const float4 *c = reinterpret_cast<device const float4 *>(w.p0) + block * 8u + 4u * j;
        return Raw{{c[0], c[1], c[2], c[3]}};
    }
    static void value(Raw r, threadgroup const half2 *, thread float4 (&v)[4]) {
        ROWS_UNROLL
        for (uint i = 0u; i < 4u; ++i) v[i] = r.c[i];
    }
    static RowsCoef coef(Raw) { return RowsCoef{float2(1.0f), float2(0.0f)}; }
};

// Place in a block, in float4, of the inputs of v[i] of half j.
template <class F> ROWS_INLINE uint rows_place(uint j, uint i) {
    return F::kNibbles ? 2u * j + (i >> 1) + 4u * (i & 1u) : 4u * j + i;
}

// Both values of every byte of IQ4 codes.
ROWS_INLINE void rows_iq4_table(threadgroup half2 *table, uint tid, uint threads) {
    for (uint c = tid; c < 256u; c += threads) table[c] = half2(half(kValuesIQ4NL[c & 15u]), half(kValuesIQ4NL[c >> 4]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---------------------------------------------------------------------------------------------------------------------
// Dot tile
// ---------------------------------------------------------------------------------------------------------------------

// A lane's inputs of T batch rows: U half blocks from half block unit * U on.
template <uint T, uint U> struct RowsInputs {
    float4 x[T][U][4];
    float2 sum[T][U];
};
template <class F, uint T, uint U>
ROWS_INLINE void rows_inputs(thread RowsInputs<T, U> &in, device const float4 *X, const thread uint (&row)[T], uint unit) {
    ROWS_UNROLL
    for (uint t = 0u; t < T; ++t)
        ROWS_UNROLL
        for (uint u = 0u; u < U; ++u) {
            const uint at = unit * U + u, base = row[t] + (at >> 1) * 8u;
            thread float4 *x = in.x[t][u];
            ROWS_UNROLL
            for (uint i = 0u; i < 4u; ++i) x[i] = X[base + rows_place<F>(at & 1u, i)];
            if (F::kBias) {
                const float4 a = x[0] + x[2], b = x[1] + x[3];
                in.sum[t][u] = float2((a.x + a.y) + (a.z + a.w), (b.x + b.y) + (b.z + b.w));
            }
        }
}

// A lane's codes of one weight row, which starts at row_block. Kernels read few rows at a time and leave most inputs to
// other simdgroups: the fewer registers a thread needs, the more of them run at once and keep reads under way.
template <class F, uint U>
ROWS_INLINE void rows_fetch(thread typename F::Raw (&raw)[U], RowsPlanes w, uint row_block, uint unit) {
    ROWS_UNROLL
    for (uint u = 0u; u < U; ++u) {
        const uint at = unit * U + u;
        raw[u] = F::load(w, row_block + (at >> 1), at & 1u);
    }
}

// The lane's share of one weight row's sums. Two chains for each batch row, as each product waits for the one before it.
template <class F, uint T, uint U>
ROWS_INLINE void rows_dot(const thread typename F::Raw (&raw)[U], threadgroup const half2 *table, thread const RowsInputs<T, U> &in,
                          thread float (&out)[T]) {
    ROWS_UNROLL
    for (uint u = 0u; u < U; ++u) {
        float4 v[4];
        F::value(raw[u], table, v);
        const RowsCoef c = F::coef(raw[u]);
        ROWS_UNROLL
        for (uint t = 0u; t < T; ++t) {
            float a = v[0].x * in.x[t][u][0].x, b = v[1].x * in.x[t][u][1].x;
            ROWS_UNROLL
            for (uint i = 1u; i < 8u; ++i) {
                a = fma(v[i >> 2 << 1][i & 3u], in.x[t][u][i >> 2 << 1][i & 3u], a);
                b = fma(v[(i >> 2 << 1) + 1u][i & 3u], in.x[t][u][(i >> 2 << 1) + 1u][i & 3u], b);
            }
            float s = u == 0u ? a * c.scale.x : fma(a, c.scale.x, out[t]);
            s = fma(b, c.scale.y, s);
            if (F::kBias) s = fma(in.sum[t][u].x, c.bias.x, fma(in.sum[t][u].y, c.bias.y, s));
            out[t] = s;
        }
    }
}

// Sums of G values over groups of kLanes lanes. A lane ends with that of value lane % G. Each shuffle halves the values,
// so a sum costs 5 to 6 cycles instead of simd_sum's 14.5.
template <uint G, ushort kLanes, ushort kBit> struct RowsGather {
    static ROWS_INLINE float run(thread float (&v)[G], ushort lane) {
        const bool odd = lane & kBit;
        float half_as_many[G / 2u];
        ROWS_UNROLL
        for (uint i = 0u; i < G / 2u; ++i) {
            const float a = v[2u * i], b = v[2u * i + 1u];
            half_as_many[i] = select(a, b, odd) + simd_shuffle_xor(select(b, a, odd), kBit);
        }
        return RowsGather<G / 2u, kLanes, ushort(kBit * 2)>::run(half_as_many, lane);
    }
};
template <ushort kLanes, ushort kBit> struct RowsGather<1u, kLanes, kBit> {
    static ROWS_INLINE float run(thread float (&v)[1], ushort) {
        float s = v[0];
        if (kBit <= 1 && kLanes > 1) s += simd_shuffle_xor(s, ushort(1));
        if (kBit <= 2 && kLanes > 2) s += simd_shuffle_xor(s, ushort(2));
        if (kBit <= 4 && kLanes > 4) s += simd_shuffle_xor(s, ushort(4));
        if (kBit <= 8 && kLanes > 8) s += simd_shuffle_xor(s, ushort(8));
        if (kBit <= 16 && kLanes > 16) s += simd_shuffle_xor(s, ushort(16));
        return s;
    }
};
template <uint G, ushort kLanes = 32>
ROWS_INLINE float rows_gather(thread float (&v)[G], ushort lane) { return RowsGather<G, kLanes, 1>::run(v, lane); }

// 0: plain. 1: a hyper-connection's low-rank half, silu(y / 4), and its stream weights, 2 sigmoid(y / 4).
template <uint kEpilogue>
ROWS_INLINE void rows_store(device float *Y, device float *weights, constant Q4MatmulParams &p, uint m, uint n, float v) {
    if (m >= p.M || n >= p.N) return;
    if (kEpilogue == 1u && n >= Q4_HC_RANK) {
        weights[m * Q4_HC_STREAMS + (n - Q4_HC_RANK)] = 2.0f * q4_sigmoid(v * 0.25f);
    } else {
        Y[m * p.row_stride + p.col_offset + n] = kEpilogue == 1u ? q4_silu(v * 0.25f) : v;
    }
}

// Y = X W' for T rows. Threadgroups of K / (512 U) simdgroups, each on its part of the inputs for the same tg_rows weight
// rows (a multiple of 8). parts: [simdgroups, tg_rows, T].
template <class F, uint T, uint U, uint G, uint kEpilogue> // G: rows read at a time
[[max_total_threads_per_threadgroup(512)]]
kernel void rows_dot_linear(
    device const uchar *p0 [[buffer(0)]],
    device const uchar *p1 [[buffer(1)]],
    device const uchar *p2 [[buffer(2)]],
    device const float4 *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    device float *weights [[buffer(5)]],
    constant Q4MatmulParams &p [[buffer(6)]],
    constant uint32_t &tg_rows [[buffer(7)]],
    threadgroup float *parts [[threadgroup(0)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgs [[simdgroups_per_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = tg * tg_rows, nb = p.K >> 5;
    const RowsPlanes w{p0, p1, p2};
    const auto fetch = [&](thread typename F::Raw (&raw)[G][U], uint r) {
        ROWS_UNROLL
        for (uint g = 0u; g < G; ++g) rows_fetch<F, U>(raw[g], w, min(n0 + r + g, p.N - 1u) * nb, tid);
    };
    typename F::Raw raw[G][U];
    fetch(raw, 0u);
    uint row[T];
    ROWS_UNROLL
    for (uint t = 0u; t < T; ++t) row[t] = (min(t, p.M - 1u) * p.in_stride + p.in_offset) >> 2;
    RowsInputs<T, U> in;
    rows_inputs<F, T, U>(in, X, row, tid);
    for (uint r = 0u; r < tg_rows; r += G) {
        if (r > 0u) fetch(raw, r);
        float acc[T][G];
        ROWS_UNROLL
        for (uint g = 0u; g < G; ++g) {
            float v[T];
            rows_dot<F, T, U>(raw[g], nullptr, in, v);
            ROWS_UNROLL
            for (uint t = 0u; t < T; ++t) acc[t][g] = v[t];
        }
        ROWS_UNROLL
        for (uint t = 0u; t < T; ++t) {
            const float v = rows_gather<G>(acc[t], lane);
            if (lane < G) parts[(sg * tg_rows + r + lane) * T + t] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < tg_rows * T; i += sgs * 32u) {
        float v = parts[i];
        for (uint s = 1u; s < sgs; ++s) v += parts[s * tg_rows * T + i];
        rows_store<kEpilogue>(Y, weights, p, i % T, n0 + i / T, v);
    }
}
#define ROWS_DOT(NAME, F, E, G1)                                                                                                    \
    template [[host_name(NAME "_r1")]] kernel decltype(rows_dot_linear<F, 1, 2, G1, E>) rows_dot_linear<F, 1, 2, G1, E>;            \
    template [[host_name(NAME "_r2")]] kernel decltype(rows_dot_linear<F, 2, 1, 2, E>) rows_dot_linear<F, 2, 1, 2, E>;
ROWS_DOT("rows_dot_linear_q5_soa32", RowsQ5, 0, 2)
ROWS_DOT("rows_dot_linear_q8_0", RowsQ8, 0, 1)
ROWS_DOT("rows_dot_linear_f16", RowsF16, 0, 1)
ROWS_DOT("rows_dot_linear_f32", RowsF32, 0, 1)
ROWS_DOT("rows_dot_hc_down_q8_0", RowsQ8, 1, 1)

// ---------------------------------------------------------------------------------------------------------------------
// Matrix tile
//
// Lane l holds row fm and columns fn, fn + 1 of an 8 x 8 matrix. The left operand has weight row n0 + fm and inputs
// fn, fn + 1, the right one input fm of batch rows fn, fn + 1. Which input of the 128 of four blocks is which in step s is
// free, as long as both operands agree: inputs fn and fn + 1 come from block fn / 2, elements s of v[0], v[2] and of
// v[1], v[3]. So a lane has one block of each of its weight rows at a time, and eight lanes each line of the weights.
// ---------------------------------------------------------------------------------------------------------------------
struct RowsLane {
    ushort fm;
    ushort fn;
};
ROWS_INLINE RowsLane rows_lane(ushort lane) {
    return RowsLane{ushort(((lane >> 2) & 4) | ((lane >> 1) & 3)), ushort(((lane >> 1) & 4) | ((lane & 1) << 1))};
}

ROWS_INLINE thread float2 &rows_own(thread simdgroup_float8x8 &m) { return reinterpret_cast<thread float2 &>(m.thread_elements()); }

// acc += a x b
ROWS_INLINE void rows_mac(thread float2 &acc, float2 a, float2 b) {
    simdgroup_float8x8 ma, mb, mc, md;
    rows_own(ma) = a;
    rows_own(mb) = b;
    rows_own(mc) = acc;
    simdgroup_multiply_accumulate(md, ma, mb, mc);
    acc = rows_own(md);
}

// Sums of R x 8 weight rows by T x 8 batch rows over blocks [b0, b1), a multiple of 4. first: a lane's weight rows in
// blocks. row: its batch rows in X, in float4.
template <class F, uint T, uint R>
ROWS_INLINE void rows_tile(RowsPlanes w, const thread uint (&first)[R], device const float4 *X, const thread uint (&row)[T][2],
                           uint b0, uint b1, threadgroup const half2 *table, RowsLane at, thread float2 (&acc)[R][T]) {
    const uint j = at.fn >> 1, q = at.fm >> 1, odd = at.fm & 1u;
    for (uint b = b0; b < b1; b += 4u) {
        typename F::Raw raw[R][2];
        ROWS_UNROLL
        for (uint r = 0u; r < R; ++r)
            ROWS_UNROLL
            for (uint h = 0u; h < 2u; ++h) raw[r][h] = F::load(w, first[r] + b + j, h);
        ROWS_UNROLL
        for (uint h = 0u; h < 2u; ++h) {
            float4 x[T][2][2];
            const uint place = (b + q) * 8u + (F::kNibbles ? 2u * h + 4u * odd : 4u * h + odd);
            ROWS_UNROLL
            for (uint t = 0u; t < T; ++t)
                ROWS_UNROLL
                for (uint i = 0u; i < 2u; ++i) {
                    x[t][i][0] = X[row[t][i] + place];
                    x[t][i][1] = X[row[t][i] + place + (F::kNibbles ? 1u : 2u)];
                }
            ROWS_UNROLL
            for (uint r = 0u; r < R; ++r) {
                float4 v[4];
                F::value(raw[r][h], table, v);
                const RowsCoef c = F::coef(raw[r][h]);
                ROWS_UNROLL
                for (uint s = 0u; s < 8u; ++s) {
                    const uint k = s >> 2, e = s & 3u;
                    float2 a = float2(v[2u * k][e], v[2u * k + 1u][e]);
                    a = F::kBias ? fma(a, c.scale, c.bias) : a * c.scale;
                    ROWS_UNROLL
                    for (uint t = 0u; t < T; ++t) rows_mac(acc[r][t], a, float2(x[t][0][k][e], x[t][1][k][e]));
                }
            }
        }
    }
}

// A lane's batch rows, in float4. Places past the last one repeat it.
template <uint T>
ROWS_INLINE void rows_batch(thread uint (&row)[T][2], RowsLane at, uint M, uint stride, uint offset) {
    ROWS_UNROLL
    for (uint t = 0u; t < T; ++t)
        ROWS_UNROLL
        for (uint i = 0u; i < 2u; ++i) row[t][i] = (min(8u * t + at.fn + i, M - 1u) * stride + offset) >> 2;
}

template <uint T, uint R> ROWS_INLINE void rows_clear(thread float2 (&acc)[R][T]) {
    ROWS_UNROLL
    for (uint r = 0u; r < R; ++r)
        ROWS_UNROLL
        for (uint t = 0u; t < T; ++t) acc[r][t] = float2(0.0f);
}

// Sums of simdgroups that share weight rows, each on its part of the inputs, added by the first of them.
template <uint T, uint R>
ROWS_INLINE void rows_join(thread float2 (&acc)[R][T], threadgroup float2 *parts, uint n_parts, uint sg, uint lane) {
    if (n_parts == 1u) return;
    ROWS_UNROLL
    for (uint r = 0u; r < R; ++r)
        ROWS_UNROLL
        for (uint t = 0u; t < T; ++t) parts[(sg * R * T + r * T + t) * 32u + lane] = acc[r][t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg % n_parts != 0u) return;
    ROWS_UNROLL
    for (uint r = 0u; r < R; ++r)
        ROWS_UNROLL
        for (uint t = 0u; t < T; ++t) {
            float2 v = acc[r][t];
            for (uint k = 1u; k < n_parts; ++k) v += parts[((sg + k) * R * T + r * T + t) * 32u + lane];
            acc[r][t] = v;
        }
}

// Y = X W'. A threadgroup's simdgroups come in teams of n_parts that share R x 8 weight rows. parts: [simdgroups, R, T, 32].
template <class F, uint T, uint R, uint kEpilogue>
[[max_total_threads_per_threadgroup(512)]]
kernel void rows_tile_linear(
    device const uchar *p0 [[buffer(0)]],
    device const uchar *p1 [[buffer(1)]],
    device const uchar *p2 [[buffer(2)]],
    device const float4 *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    device float *weights [[buffer(5)]],
    constant Q4MatmulParams &p [[buffer(6)]],
    constant uint32_t &n_parts [[buffer(7)]],
    threadgroup float2 *parts [[threadgroup(0)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sgs [[simdgroups_per_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = (tg * (sgs / n_parts) + sg / n_parts) * R * 8u, nb = p.K >> 5, each = nb / n_parts, part = sg % n_parts;
    const RowsLane at = rows_lane(lane);
    uint first[R], row[T][2];
    ROWS_UNROLL
    for (uint r = 0u; r < R; ++r) first[r] = min(n0 + 8u * r + at.fm, p.N - 1u) * nb;
    rows_batch<T>(row, at, p.M, p.in_stride, p.in_offset);
    float2 acc[R][T];
    rows_clear<T, R>(acc);
    if (n0 < p.N) rows_tile<F, T, R>(RowsPlanes{p0, p1, p2}, first, X, row, part * each, (part + 1u) * each, nullptr, at, acc);
    rows_join<T, R>(acc, parts, n_parts, sg, lane);
    if (part != 0u) return;
    ROWS_UNROLL
    for (uint r = 0u; r < R; ++r)
        ROWS_UNROLL
        for (uint t = 0u; t < T; ++t)
            ROWS_UNROLL
            for (uint i = 0u; i < 2u; ++i) rows_store<kEpilogue>(Y, weights, p, 8u * t + at.fn + i, n0 + 8u * r + at.fm, acc[r][t][i]);
}
#define ROWS_TILE(NAME, F, E, R)                                                                                                 \
    template [[host_name(NAME "_t1")]] kernel decltype(rows_tile_linear<F, 1, R, E>) rows_tile_linear<F, 1, R, E>;                \
    template [[host_name(NAME "_t2")]] kernel decltype(rows_tile_linear<F, 2, 1, E>) rows_tile_linear<F, 2, 1, E>;                \
    template [[host_name(NAME "_t4")]] kernel decltype(rows_tile_linear<F, 4, 1, E>) rows_tile_linear<F, 4, 1, E>;
ROWS_TILE("rows_tile_linear_q5_soa32", RowsQ5, 0, 2)
ROWS_TILE("rows_tile_linear_q8_0", RowsQ8, 0, 1)
ROWS_TILE("rows_tile_linear_f16", RowsF16, 0, 1)
ROWS_TILE("rows_tile_linear_f32", RowsF32, 0, 1)
ROWS_TILE("rows_tile_hc_down_q8_0", RowsQ8, 1, 1)

// ---------------------------------------------------------------------------------------------------------------------
// Hyper-connections: the gates of every channel of the four streams by the 256 low-rank inputs, and the streams' gated mean
// ---------------------------------------------------------------------------------------------------------------------

// Each half of a simdgroup has the 16 half blocks of a weight row, and two channels of four streams.
// Grid: hidden / (4 x simdgroups) threadgroups.
template <class F, uint T>
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_dot_hc_up_mix(
    device const uchar *p0 [[buffer(0)]],
    device const uchar *p1 [[buffer(1)]],
    device const uchar *p2 [[buffer(2)]],
    device const float4 *low [[buffer(3)]],
    device const float *normalized [[buffer(4)]],
    device float *mixed [[buffer(5)]],
    constant Q4HcParams &p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sgs [[simdgroups_per_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint d = ((tg * sgs + sg) * 2u + (lane >> 4)) * 2u, unit = lane & 15u, nb = p.rank >> 5;
    const uint stride = p.inject ? p.rank + p.streams : p.rank, width = p.streams * p.hidden;
    const RowsPlanes w{p0, p1, p2};
    uint row[T];
    ROWS_UNROLL
    for (uint t = 0u; t < T; ++t) row[t] = (min(t, p.M - 1u) * stride) >> 2;
    RowsInputs<T, 1> in;
    rows_inputs<F, T, 1>(in, low, row, unit);
    for (uint channel = d; channel < d + 2u; ++channel) {
        typename F::Raw raw[4][1];
        ROWS_UNROLL
        for (uint g = 0u; g < 4u; ++g) rows_fetch<F, 1>(raw[g], w, (g * p.hidden + channel) * nb, unit);
        float own[T], acc[T][4];
        ROWS_UNROLL
        for (uint t = 0u; t < T; ++t) own[t] = normalized[min(t, p.M - 1u) * width + (lane & 3u) * p.hidden + channel];
        ROWS_UNROLL
        for (uint g = 0u; g < 4u; ++g) {
            float v[T];
            rows_dot<F, T, 1>(raw[g], nullptr, in, v);
            ROWS_UNROLL
            for (uint t = 0u; t < T; ++t) acc[t][g] = v[t];
        }
        ROWS_UNROLL
        for (uint t = 0u; t < T; ++t) {
            float s = q4_sigmoid(rows_gather<4, 16>(acc[t], lane)) * own[t];
            s += simd_shuffle_xor(s, ushort(1));
            s += simd_shuffle_xor(s, ushort(2));
            if (unit == 0u && t < p.M) mixed[t * p.hidden + channel] = 0.25f * s;
        }
    }
}

// Grid: hidden / (8 x simdgroups) threadgroups, a simdgroup for 8 channels of all streams.
template <class F, uint T>
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_tile_hc_up_mix(
    device const uchar *p0 [[buffer(0)]],
    device const uchar *p1 [[buffer(1)]],
    device const uchar *p2 [[buffer(2)]],
    device const float4 *low [[buffer(3)]],
    device const float *normalized [[buffer(4)]],
    device float *mixed [[buffer(5)]],
    constant Q4HcParams &p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sgs [[simdgroups_per_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    constexpr uint R = T > 1u ? 1u : 2u; // streams at a time
    const RowsLane at = rows_lane(lane);
    const uint channel = (tg * sgs + sg) * 8u + at.fm, nb = p.rank >> 5, width = p.streams * p.hidden;
    uint row[T][2];
    rows_batch<T>(row, at, p.M, p.inject ? p.rank + p.streams : p.rank, 0u);
    float2 out[T];
    ROWS_UNROLL
    for (uint t = 0u; t < T; ++t) out[t] = float2(0.0f);
    for (uint s = 0u; s < Q4_HC_STREAMS; s += R) {
        uint first[R];
        ROWS_UNROLL
        for (uint r = 0u; r < R; ++r) first[r] = ((s + r) * p.hidden + channel) * nb;
        float2 acc[R][T];
        rows_clear<T, R>(acc);
        rows_tile<F, T, R>(RowsPlanes{p0, p1, p2}, first, low, row, 0u, nb, nullptr, at, acc);
        ROWS_UNROLL
        for (uint r = 0u; r < R; ++r)
            ROWS_UNROLL
            for (uint t = 0u; t < T; ++t)
                ROWS_UNROLL
                for (uint i = 0u; i < 2u; ++i) {
                    const uint m = min(8u * t + at.fn + i, p.M - 1u);
                    out[t][i] = fma(normalized[m * width + (s + r) * p.hidden + channel], q4_sigmoid(acc[r][t][i]), out[t][i]);
                }
    }
    ROWS_UNROLL
    for (uint t = 0u; t < T; ++t)
        ROWS_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            const uint m = 8u * t + at.fn + i;
            if (m < p.M) mixed[m * p.hidden + channel] = 0.25f * out[t][i];
        }
}
#define ROWS_HC_UP(NAME, F)                                                                                                      \
    template [[host_name("rows_dot_hc_up_mix_" NAME "_r1")]] kernel decltype(rows_dot_hc_up_mix<F, 1>) rows_dot_hc_up_mix<F, 1>;  \
    template [[host_name("rows_dot_hc_up_mix_" NAME "_r2")]] kernel decltype(rows_dot_hc_up_mix<F, 2>) rows_dot_hc_up_mix<F, 2>;  \
    template [[host_name("rows_tile_hc_up_mix_" NAME "_t1")]] kernel decltype(rows_tile_hc_up_mix<F, 1>) rows_tile_hc_up_mix<F, 1>; \
    template [[host_name("rows_tile_hc_up_mix_" NAME "_t2")]] kernel decltype(rows_tile_hc_up_mix<F, 2>) rows_tile_hc_up_mix<F, 2>; \
    template [[host_name("rows_tile_hc_up_mix_" NAME "_t4")]] kernel decltype(rows_tile_hc_up_mix<F, 4>) rows_tile_hc_up_mix<F, 4>;
ROWS_HC_UP("q6_soa32", RowsQ6)
ROWS_HC_UP("q8_0", RowsQ8)

// ---------------------------------------------------------------------------------------------------------------------
// Gated experts. gate and up of a weight row are summed together, so the inputs pass once.
// ---------------------------------------------------------------------------------------------------------------------

// silu(X gate') * (X up') for T rows of K inputs and weight rows n0 to n0 + kRows, by a team of K / (512 U) simdgroups, of
// which this is number part. Row t goes to out[t] + n. G: weight rows read at a time, gates and ups in turns.
template <class F, uint T, uint U, uint kRows, uint G>
ROWS_INLINE void rows_dot_gate_up(RowsPlanes gate, RowsPlanes up, uint first_row, uint nb, device const float4 *X, const thread uint (&row)[T],
                                  uint n_rows, device float *inter, const thread uint (&out)[T], threadgroup const half2 *table,
                                  threadgroup float2 *parts, uint team, uint part, uint n0, uint lane) {
    const uint unit = part * 32u + lane;
    const auto fetch = [&](thread typename F::Raw (&raw)[G][U], uint r) {
        ROWS_UNROLL
        for (uint g = 0u; g < G; ++g) rows_fetch<F, U>(raw[g], (g & 1u) ? up : gate, (first_row + n0 + r + (g >> 1)) * nb, unit);
    };
    typename F::Raw raw[G][U];
    fetch(raw, 0u);
    RowsInputs<T, U> in;
    rows_inputs<F, T, U>(in, X, row, unit);
    for (uint r = 0u; r < kRows; r += G / 2u) {
        if (r > 0u) fetch(raw, r);
        float acc[T][G];
        ROWS_UNROLL
        for (uint g = 0u; g < G; ++g) {
            float v[T];
            rows_dot<F, T, U>(raw[g], table, in, v);
            ROWS_UNROLL
            for (uint t = 0u; t < T; ++t) acc[t][g] = v[t];
        }
        ROWS_UNROLL
        for (uint t = 0u; t < T; ++t) {
            // Lanes 0 and 2 have the gates, 1 and 3 the ups.
            const float v = rows_gather<G>(acc[t], lane), u = simd_shuffle_xor(v, ushort(1));
            if (lane >= G || (lane & 1u) || t >= n_rows) continue;
            if (team == 1u) inter[out[t] + n0 + r + (lane >> 1)] = q4_silu(v) * u;
            else parts[((part * kRows + r + (lane >> 1)) * 4u) + t] = float2(v, u);
        }
    }
}

// Adds up the parts of a team and stores the products: thread tid of the team's.
ROWS_INLINE void rows_gate_up_join(device float *inter, const thread uint (&out)[4], uint n_rows, threadgroup const float2 *parts,
                                   uint rows, uint team, uint n0, uint tid) {
    for (uint i = tid; i < rows * 4u; i += team * 32u) {
        const uint t = i & 3u;
        if (t >= n_rows) continue;
        float2 v = parts[i];
        for (uint s = 1u; s < team; ++s) v += parts[s * rows * 4u + i];
        inter[out[t] + n0 + (i >> 2)] = q4_silu(v.x) * v.y;
    }
}

// The shared expert, 1 or 2 rows. Grid: ffn_dim / 4 threadgroups of 4 simdgroups.
template <uint T>
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_dot_shared_gate_up(
    device const uchar *gate [[buffer(0)]],
    device const uchar *up [[buffer(1)]],
    device const float4 *X [[buffer(2)]],
    device float *inter [[buffer(3)]],
    constant Q4MoeParams &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float2 parts[4u * 4u * 4u];
    uint row[T], out[4] = {0u, p.ffn_dim, 0u, 0u}, own[T];
    ROWS_UNROLL
    for (uint t = 0u; t < T; ++t) { row[t] = min(t, p.M - 1u) * p.hidden >> 2; own[t] = out[t]; }
    rows_dot_gate_up<RowsQ8, T, 1, 4, 2>(RowsPlanes{gate, gate, gate}, RowsPlanes{up, up, up}, 0u, p.hidden >> 5, X, row, p.M, inter, own, nullptr,
                                       parts, 4u, sg, tg * 4u, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rows_gate_up_join(inter, out, p.M, parts, 4u, 4u, tg * 4u, tid);
}

// What a step has in branch before the shared expert is added: with p.pad0 the sum of its routed experts' outputs.
ROWS_INLINE float rows_routed(device const float *branch, device const float *route_out, constant Q4MoeParams &p, uint m, uint n) {
    if (!p.pad0) return branch[m * p.hidden + n];
    device const float *r = route_out + m * Q4_TOP_K * p.hidden + n;
    float s = 0.0f;
    ROWS_UNROLL
    for (uint k = 0u; k < Q4_TOP_K; ++k) s += r[k * p.hidden];
    return s;
}

// branch += gate * (inter down'). Grid: hidden / (4 x simdgroups) threadgroups.
template <uint T>
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_dot_shared_down_add(
    device const uchar *down [[buffer(0)]],
    device const float4 *inter [[buffer(1)]],
    device const float *gates [[buffer(2)]],
    device float *branch [[buffer(3)]],
    constant Q4MoeParams &p [[buffer(4)]],
    device const float *route_out [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sgs [[simdgroups_per_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    constexpr uint kRows = 4u;
    const uint n0 = (tg * sgs + sg) * kRows;
    uint row[T];
    ROWS_UNROLL
    for (uint t = 0u; t < T; ++t) row[t] = min(t, p.M - 1u) * p.ffn_dim >> 2;
    RowsInputs<T, 1> in;
    rows_inputs<RowsQ8, T, 1>(in, inter, row, lane);
    for (uint r = 0u; r < kRows; r += 2u) {
        RowsQ8::Raw raw[2][1];
        ROWS_UNROLL
        for (uint g = 0u; g < 2u; ++g) rows_fetch<RowsQ8, 1>(raw[g], RowsPlanes{down, down, down}, (n0 + r + g) * (p.ffn_dim >> 5), lane);
        float acc[T][2];
        ROWS_UNROLL
        for (uint g = 0u; g < 2u; ++g) {
            float v[T];
            rows_dot<RowsQ8, T, 1>(raw[g], nullptr, in, v);
            ROWS_UNROLL
            for (uint t = 0u; t < T; ++t) acc[t][g] = v[t];
        }
        ROWS_UNROLL
        for (uint t = 0u; t < T; ++t) {
            const float s = rows_gather<2>(acc[t], lane);
            const uint n = n0 + r + lane;
            if (lane < 2u && t < p.M) branch[t * p.hidden + n] = rows_routed(branch, route_out, p, t, n) + gates[t] * s;
        }
    }
}

// The shared expert on the matrix tile. Grid: ffn_dim / 8 threadgroups of 4 simdgroups, each on a quarter of the inputs.
template <uint T>
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_tile_shared_gate_up(
    device const uchar *gate [[buffer(0)]],
    device const uchar *up [[buffer(1)]],
    device const float4 *X [[buffer(2)]],
    device float *inter [[buffer(3)]],
    constant Q4MoeParams &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float2 parts[4u * 2u * T * 32u];
    const RowsLane at = rows_lane(lane);
    const uint n = tg * 8u + at.fm, nb = p.hidden >> 5, each = nb / 4u;
    const uint first[1] = {n * nb};
    uint row[T][2];
    rows_batch<T>(row, at, p.M, p.hidden, 0u);
    float2 acc[2][T];
    ROWS_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
        float2 one[1][T];
        rows_clear<T, 1>(one);
        device const uchar *w = r ? up : gate;
        rows_tile<RowsQ8, T, 1>(RowsPlanes{w, w, w}, first, X, row, sg * each, (sg + 1u) * each, nullptr, at, one);
        ROWS_UNROLL
        for (uint t = 0u; t < T; ++t) acc[r][t] = one[0][t];
    }
    rows_join<T, 2>(acc, parts, 4u, sg, lane);
    if (sg != 0u) return;
    ROWS_UNROLL
    for (uint t = 0u; t < T; ++t)
        ROWS_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            const uint m = 8u * t + at.fn + i;
            if (m < p.M) inter[m * p.ffn_dim + n] = q4_silu(acc[0][t][i]) * acc[1][t][i];
        }
}

template <uint T>
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_tile_shared_down_add(
    device const uchar *down [[buffer(0)]],
    device const float4 *inter [[buffer(1)]],
    device const float *gates [[buffer(2)]],
    device float *branch [[buffer(3)]],
    constant Q4MoeParams &p [[buffer(4)]],
    device const float *route_out [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sgs [[simdgroups_per_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const RowsLane at = rows_lane(lane);
    const uint n = (tg * sgs + sg) * 8u + at.fm, nb = p.ffn_dim >> 5;
    const uint first[1] = {n * nb};
    uint row[T][2];
    rows_batch<T>(row, at, p.M, p.ffn_dim, 0u);
    float2 acc[1][T];
    rows_clear<T, 1>(acc);
    rows_tile<RowsQ8, T, 1>(RowsPlanes{down, down, down}, first, inter, row, 0u, nb, nullptr, at, acc);
    ROWS_UNROLL
    for (uint t = 0u; t < T; ++t)
        ROWS_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            const uint m = 8u * t + at.fn + i;
            if (m < p.M) branch[m * p.hidden + n] = rows_routed(branch, route_out, p, m, n) + gates[m] * acc[0][t][i];
        }
}
#define ROWS_SHARED(KIND, N, SUFFIX)                                                                                             \
    template [[host_name("rows_" KIND "_shared_gate_up_" SUFFIX)]] kernel decltype(N##_shared_gate_up<ROWS_N>) N##_shared_gate_up<ROWS_N>; \
    template [[host_name("rows_" KIND "_shared_down_add_" SUFFIX)]] kernel decltype(N##_shared_down_add<ROWS_N>) N##_shared_down_add<ROWS_N>;
#define ROWS_N 1
ROWS_SHARED("dot", rows_dot, "r1")
ROWS_SHARED("tile", rows_tile, "t1")
#undef ROWS_N
#define ROWS_N 2
ROWS_SHARED("dot", rows_dot, "r2")
ROWS_SHARED("tile", rows_tile, "t2")
#undef ROWS_N
#define ROWS_N 4
ROWS_SHARED("tile", rows_tile, "t4")
#undef ROWS_N

// ---------------------------------------------------------------------------------------------------------------------
// Routed experts. moe_bucket_sort_tiles groups the routes of a step by expert into tiles of at most 4, and a tile reads its
// expert once. However many routes share a tile, each is added up in the same order: a row's result must not depend on
// the other rows, which may be another request's or proposals that are about to be rejected.
// ---------------------------------------------------------------------------------------------------------------------
struct RowsRoute {
    uint32_t row;
    uint32_t rank;
    float weight;
};
struct RowsExpertTile {
    uint32_t eid;
    uint32_t s0;
    uint32_t cnt;
};

constant constexpr uint kExpertRows = 16u; // weight rows of a threadgroup of 4 simdgroups

// Grid: (ffn_dim / 16, tiles) threadgroups of 4 simdgroups.
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_expert_gate_up(
    device const uchar *gate_data [[buffer(0)]],
    device const uchar *gate_scales [[buffer(1)]],
    device const uchar *up_data [[buffer(2)]],
    device const uchar *up_scales [[buffer(3)]],
    device const float4 *X [[buffer(4)]],
    device const RowsRoute *routes [[buffer(5)]],
    device const RowsExpertTile *tiles [[buffer(6)]],
    device float *inter [[buffer(7)]],
    constant Q4MoeParams &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half2 table[256];
    threadgroup float2 parts[4u * kExpertRows * 4u];
    rows_iq4_table(table, tid, 128u);
    const RowsExpertTile tile = tiles[tg.y];
    const RowsPlanes gate{gate_data, gate_scales, nullptr}, up{up_data, up_scales, nullptr};
    const uint n0 = tg.x * kExpertRows, first_row = tile.eid * p.ffn_dim, nb = p.hidden >> 5;
    uint row[4], out[4];
    ROWS_UNROLL
    for (uint t = 0u; t < 4u; ++t) {
        const RowsRoute r = routes[tile.s0 + min(t, tile.cnt - 1u)];
        row[t] = r.row * p.hidden >> 2;
        out[t] = (r.row * p.top_k + r.rank) * p.ffn_dim;
    }
    if (tile.cnt == 1u) {
        const uint x[1] = {row[0]}, o[1] = {out[0]};
        rows_dot_gate_up<RowsIq4, 1, 1, kExpertRows, 4>(gate, up, first_row, nb, X, x, 1u, inter, o, table, parts, 4u, sg, n0, lane);
    } else if (tile.cnt == 2u) {
        const uint x[2] = {row[0], row[1]}, o[2] = {out[0], out[1]};
        rows_dot_gate_up<RowsIq4, 2, 1, kExpertRows, 4>(gate, up, first_row, nb, X, x, 2u, inter, o, table, parts, 4u, sg, n0, lane);
    } else {
        rows_dot_gate_up<RowsIq4, 4, 1, kExpertRows, 2>(gate, up, first_row, nb, X, row, tile.cnt, inter, out, table, parts, 4u, sg, n0, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rows_gate_up_join(inter, out, tile.cnt, parts, kExpertRows, 4u, n0, tid);
}

// route_out = weight * (inter down'), one simdgroup for 16 channels.
template <class F, uint T>
ROWS_INLINE void rows_dot_expert_down(RowsPlanes w, device const float4 *inter, device const RowsRoute *routes, RowsExpertTile tile,
                                      device float *route_out, constant Q4MoeParams &p, threadgroup const half2 *table, uint n0, uint lane) {
    constexpr uint G = T <= 2u ? 4u : 2u;
    const uint nb = p.ffn_dim >> 5, first = tile.eid * p.hidden + n0;
    typename F::Raw raw[G][1];
    ROWS_UNROLL
    for (uint g = 0u; g < G; ++g) rows_fetch<F, 1>(raw[g], w, (first + g) * nb, lane);
    uint row[T], out[T];
    float weight[T];
    ROWS_UNROLL
    for (uint t = 0u; t < T; ++t) {
        const RowsRoute r = routes[tile.s0 + min(t, tile.cnt - 1u)];
        row[t] = (r.row * p.top_k + r.rank) * p.ffn_dim >> 2;
        out[t] = (r.row * p.top_k + r.rank) * p.hidden + n0;
        weight[t] = r.weight;
    }
    RowsInputs<T, 1> in;
    rows_inputs<F, T, 1>(in, inter, row, lane);
    for (uint r = 0u; r < 16u; r += G) {
        if (r > 0u) {
            ROWS_UNROLL
            for (uint g = 0u; g < G; ++g) rows_fetch<F, 1>(raw[g], w, (first + r + g) * nb, lane);
        }
        float acc[T][G];
        ROWS_UNROLL
        for (uint g = 0u; g < G; ++g) {
            float v[T];
            rows_dot<F, T, 1>(raw[g], table, in, v);
            ROWS_UNROLL
            for (uint t = 0u; t < T; ++t) acc[t][g] = v[t];
        }
        ROWS_UNROLL
        for (uint t = 0u; t < T; ++t) {
            const float s = rows_gather<G>(acc[t], lane);
            if (lane < G && t < tile.cnt) route_out[out[t] + r + lane] = s * weight[t];
        }
    }
}

// Grid: (hidden / 64, tiles) threadgroups of 4 simdgroups.
template <class F>
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_expert_down(
    device const uchar *data [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const float4 *inter [[buffer(2)]],
    device const RowsRoute *routes [[buffer(3)]],
    device const RowsExpertTile *tiles [[buffer(4)]],
    device float *route_out [[buffer(5)]],
    constant Q4MoeParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half2 table[F::kBias ? 1 : 256];
    if (!F::kBias) rows_iq4_table(table, tid, 128u);
    const RowsExpertTile tile = tiles[tg.y];
    const RowsPlanes w{data, scales, nullptr};
    const uint n0 = tg.x * 64u + sg * 16u;
    if (tile.cnt == 1u) return rows_dot_expert_down<F, 1>(w, inter, routes, tile, route_out, p, table, n0, lane);
    if (tile.cnt == 2u) return rows_dot_expert_down<F, 2>(w, inter, routes, tile, route_out, p, table, n0, lane);
    rows_dot_expert_down<F, 4>(w, inter, routes, tile, route_out, p, table, n0, lane);
}
template [[host_name("rows_expert_down_q4_soa32")]] kernel decltype(rows_expert_down<RowsQ4>) rows_expert_down<RowsQ4>;
template [[host_name("rows_expert_down_iq4_soa32")]] kernel decltype(rows_expert_down<RowsIq4>) rows_expert_down<RowsIq4>;

constant constexpr uint kSingleRows = 8u; // weight rows of a threadgroup of 4 simdgroups

// One row: its experts need no sorting. Grid: (ffn_dim / 8, top_k) threadgroups of 4 simdgroups.
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_single_gate_up(
    device const uchar *gate_data [[buffer(0)]],
    device const uchar *gate_scales [[buffer(1)]],
    device const uchar *up_data [[buffer(2)]],
    device const uchar *up_scales [[buffer(3)]],
    device const float4 *X [[buffer(4)]],
    device const uint32_t *expert_ids [[buffer(5)]],
    device float *inter [[buffer(6)]],
    constant Q4MoeParams &p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half2 table[256];
    threadgroup float2 parts[4u * kSingleRows * 4u];
    rows_iq4_table(table, tid, 128u);
    const uint n = tg.x * kSingleRows, row[1] = {0u}, out[1] = {tg.y * p.ffn_dim}, all[4] = {out[0], 0u, 0u, 0u};
    rows_dot_gate_up<RowsIq4, 1, 1, kSingleRows, 4>(RowsPlanes{gate_data, gate_scales, nullptr}, RowsPlanes{up_data, up_scales, nullptr},
                                                    expert_ids[tg.y] * p.ffn_dim, p.hidden >> 5, X, row, 1u, inter, out, table, parts, 4u, sg,
                                                    n, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rows_gate_up_join(inter, all, 1u, parts, kSingleRows, 4u, n, tid);
}

// The weighted sum of one row's experts. Grid: hidden / 16 threadgroups of top_k simdgroups, an expert each.
template <class F>
[[max_total_threads_per_threadgroup(256)]]
kernel void rows_single_down(
    device const uchar *data [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const float4 *inter [[buffer(2)]],
    device const uint32_t *expert_ids [[buffer(3)]],
    device const float *expert_weights [[buffer(4)]],
    device float *branch [[buffer(5)]],
    constant Q4MoeParams &p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgs [[simdgroups_per_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half2 table[F::kBias ? 1 : 256];
    threadgroup float parts[Q4_TOP_K][16];
    if (!F::kBias) rows_iq4_table(table, tid, sgs * 32u);
    const uint nb = p.ffn_dim >> 5, n0 = tg * 16u, first = expert_ids[sg] * p.hidden + n0;
    const uint row[1] = {sg * p.ffn_dim >> 2};
    const float weight = expert_weights[sg];
    const RowsPlanes w{data, scales, nullptr};
    RowsInputs<1, 1> in;
    rows_inputs<F, 1, 1>(in, inter, row, lane);
    for (uint r = 0u; r < 16u; r += 4u) {
        typename F::Raw raw[4][1];
        ROWS_UNROLL
        for (uint g = 0u; g < 4u; ++g) rows_fetch<F, 1>(raw[g], w, (first + r + g) * nb, lane);
        float acc[4];
        ROWS_UNROLL
        for (uint g = 0u; g < 4u; ++g) {
            float v[1];
            rows_dot<F, 1, 1>(raw[g], table, in, v);
            acc[g] = v[0];
        }
        const float s = rows_gather<4>(acc, lane);
        if (lane < 4) parts[sg][r + lane] = s * weight;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 16) return;
    float s = 0.0f;
    ROWS_UNROLL
    for (uint k = 0u; k < Q4_TOP_K; ++k) s += parts[k][tid];
    branch[n0 + tid] = s;
}
template [[host_name("rows_single_down_q4_soa32")]] kernel decltype(rows_single_down<RowsQ4>) rows_single_down<RowsQ4>;
template [[host_name("rows_single_down_iq4_soa32")]] kernel decltype(rows_single_down<RowsIq4>) rows_single_down<RowsIq4>;

// ---------------------------------------------------------------------------------------------------------------------
// Output head: the largest logit of every 64 tokens of up to 8 batch rows, and with p.add_to_out the logits themselves
// Grid: vocab / 64 threadgroups of 64 / (8 R) simdgroups
// ---------------------------------------------------------------------------------------------------------------------
template <class F, uint R>
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_head(
    device const uchar *p0 [[buffer(0)]],
    device const uchar *p1 [[buffer(1)]],
    device const uchar *p2 [[buffer(2)]],
    device const float4 *X [[buffer(3)]],
    device float *logits [[buffer(4)]],
    device Q4ArgmaxPair *best [[buffer(5)]],
    constant Q4MatmulParams &p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint grid [[threadgroups_per_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    constexpr uint kTeams = 8u / R;
    threadgroup float2 top_value[kTeams * 4u];
    threadgroup uint2 top_token[kTeams * 4u];
    const RowsLane at = rows_lane(lane);
    const uint n0 = tg * 64u + sg * R * 8u, nb = p.K >> 5;
    uint first[R], row[1][2];
    ROWS_UNROLL
    for (uint r = 0u; r < R; ++r) first[r] = min(n0 + 8u * r + at.fm, p.N - 1u) * nb;
    rows_batch<1>(row, at, p.M, p.in_stride, 0u);
    float2 acc[R][1];
    rows_clear<1, R>(acc);
    rows_tile<F, 1, R>(RowsPlanes{p0, p1, p2}, first, X, row, 0u, nb, nullptr, at, acc);
    float2 value = float2(-MAXFLOAT);
    uint2 token = uint2(0xFFFFFFFFu);
    ROWS_UNROLL
    for (uint r = 0u; r < R; ++r) {
        const uint n = n0 + 8u * r + at.fm;
        if (n >= p.N) continue;
        const bool2 more = acc[r][0] > value;
        value = select(value, acc[r][0], more);
        token = select(token, uint2(n), more);
        if (p.add_to_out) {
            if (at.fn < p.M) logits[at.fn * p.row_stride + n] = acc[r][0].x;
            if (at.fn + 1u < p.M) logits[(at.fn + 1u) * p.row_stride + n] = acc[r][0].y;
        }
    }
    // The lanes of a pair of batch rows differ in fm: bits 1, 2 and 4 of the lane.
    const auto merge = [&](float2 v, uint2 i) {
        const bool2 take = v > value || (v == value && i < token);
        value = select(value, v, take);
        token = select(token, i, take);
    };
    merge(simd_shuffle_xor(value, ushort(2)), simd_shuffle_xor(token, ushort(2)));
    merge(simd_shuffle_xor(value, ushort(4)), simd_shuffle_xor(token, ushort(4)));
    merge(simd_shuffle_xor(value, ushort(16)), simd_shuffle_xor(token, ushort(16)));
    const uint pair = at.fn >> 1;
    if (at.fm == 0u) { top_value[sg * 4u + pair] = value; top_token[sg * 4u + pair] = token; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (at.fm != 0u || sg != 0u) return;
    for (uint k = 1u; k < kTeams; ++k) merge(top_value[k * 4u + pair], top_token[k * 4u + pair]);
    if (at.fn < p.M) best[at.fn * grid + tg] = Q4ArgmaxPair{value.x, token.x};
    if (at.fn + 1u < p.M) best[(at.fn + 1u) * grid + tg] = Q4ArgmaxPair{value.y, token.y};
}
template [[host_name("rows_head_q6_soa32")]] kernel decltype(rows_head<RowsQ6, 2>) rows_head<RowsQ6, 2>;
template [[host_name("rows_head_q8_0")]] kernel decltype(rows_head<RowsQ8, 2>) rows_head<RowsQ8, 2>;

// =====================================================================================================================
// Prompts: tiles of up to 32 batch rows, threadgroups of 4 simdgroups
//
// The weights go from memory into the registers of the left operand as above. Only the inputs are staged: 32 rows of 64
// inputs in fp32, each simdgroup fills in one block and then reads all of them for weight rows of its own. So a step of
// eight products has one decoded weight pair a lane for four pairs of inputs.
// =====================================================================================================================
constant constexpr uint kStagedFloats = 64u * 32u; // [step 8, input 8, batch row 32]

// Sums of R x 8 weight rows of R matrices by T x 8 batch rows, over all K = 32 nb inputs. x_row: batch row number lane of
// the tile in X, in float4.
template <class F, uint T, uint R>
ROWS_INLINE void rows_staged(const thread RowsPlanes (&w)[R], const thread uint (&first)[R], device const float4 *X, uint x_row, uint nb,
                             threadgroup float *tile, threadgroup const half2 *table, RowsLane at, uint sg, uint lane,
                             thread float2 (&acc)[R][T]) {
    const uint j = at.fn >> 1;
    for (uint b = 0u; b < nb; b += 4u)
        for (uint h = 0u; h < 2u; ++h) {
            if (lane < 8u * T) {
                float4 x[4];
                ROWS_UNROLL
                for (uint i = 0u; i < 4u; ++i) x[i] = X[x_row + (b + sg) * 8u + rows_place<F>(h, i)];
                ROWS_UNROLL
                for (uint i = 0u; i < 4u; ++i)
                    ROWS_UNROLL
                    for (uint e = 0u; e < 4u; ++e) tile[(((i >> 1) * 4u + e) * 8u + (i & 1u)) * 32u + sg * 64u + lane] = x[i][e];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            typename F::Raw raw[R];
            ROWS_UNROLL
            for (uint r = 0u; r < R; ++r) raw[r] = F::load(w[r], first[r] + b + j, h);
            float4 v[R][4];
            RowsCoef c[R];
            ROWS_UNROLL
            for (uint r = 0u; r < R; ++r) {
                F::value(raw[r], table, v[r]);
                c[r] = F::coef(raw[r]);
            }
            threadgroup const float2 *own = reinterpret_cast<threadgroup const float2 *>(tile + at.fm * 32u + at.fn);
            ROWS_UNROLL
            for (uint s = 0u; s < 8u; ++s) {
                float2 x[T];
                ROWS_UNROLL
                for (uint t = 0u; t < T; ++t) x[t] = own[s * 128u + t * 4u];
                ROWS_UNROLL
                for (uint r = 0u; r < R; ++r) {
                    const uint k = s >> 2, e = s & 3u;
                    float2 a = float2(v[r][2u * k][e], v[r][2u * k + 1u][e]);
                    a = F::kBias ? fma(a, c[r].scale, c[r].bias) : a * c[r].scale;
                    ROWS_UNROLL
                    for (uint t = 0u; t < T; ++t) rows_mac(acc[r][t], a, x[t]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
}

// Y = X W'. Grid: (N / (32 R), M / 32).
template <class F, uint R, uint kEpilogue>
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_prompt_linear(
    device const uchar *p0 [[buffer(0)]],
    device const uchar *p1 [[buffer(1)]],
    device const uchar *p2 [[buffer(2)]],
    device const float4 *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    device float *weights [[buffer(5)]],
    constant Q4MatmulParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tile[kStagedFloats];
    const RowsLane at = rows_lane(lane);
    const uint n = (tg.x * 4u + sg) * R * 8u + at.fm, m0 = tg.y * 32u, nb = p.K >> 5;
    RowsPlanes w[R];
    uint first[R];
    ROWS_UNROLL
    for (uint r = 0u; r < R; ++r) {
        w[r] = RowsPlanes{p0, p1, p2};
        first[r] = min(n + 8u * r, p.N - 1u) * nb;
    }
    float2 acc[R][4];
    rows_clear<4, R>(acc);
    rows_staged<F, 4, R>(w, first, X, (min(m0 + lane, p.M - 1u) * p.in_stride + p.in_offset) >> 2, nb, tile, nullptr, at, sg, lane, acc);
    ROWS_UNROLL
    for (uint r = 0u; r < R; ++r)
        ROWS_UNROLL
        for (uint t = 0u; t < 4u; ++t)
            ROWS_UNROLL
            for (uint i = 0u; i < 2u; ++i) rows_store<kEpilogue>(Y, weights, p, m0 + 8u * t + at.fn + i, n + 8u * r, acc[r][t][i]);
}
#define ROWS_PROMPT(NAME, F, E) \
    template [[host_name("rows_prompt_" NAME)]] kernel decltype(rows_prompt_linear<F, 2, E>) rows_prompt_linear<F, 2, E>;
ROWS_PROMPT("linear_q5_soa32", RowsQ5, 0)
ROWS_PROMPT("linear_q8_0", RowsQ8, 0)
ROWS_PROMPT("hc_down_q8_0", RowsQ8, 1)

// The gates of 8 channels of all streams a simdgroup, and the streams' gated mean. Grid: (hidden / 32, M / 32).
template <class F>
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_prompt_hc_up_mix(
    device const uchar *p0 [[buffer(0)]],
    device const uchar *p1 [[buffer(1)]],
    device const uchar *p2 [[buffer(2)]],
    device const float4 *low [[buffer(3)]],
    device const float *normalized [[buffer(4)]],
    device float *mixed [[buffer(5)]],
    constant Q4HcParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tile[kStagedFloats];
    const RowsLane at = rows_lane(lane);
    const uint channel = (tg.x * 4u + sg) * 8u + at.fm, m0 = tg.y * 32u, nb = p.rank >> 5, width = p.streams * p.hidden;
    RowsPlanes w[Q4_HC_STREAMS];
    uint first[Q4_HC_STREAMS];
    ROWS_UNROLL
    for (uint s = 0u; s < Q4_HC_STREAMS; ++s) {
        w[s] = RowsPlanes{p0, p1, p2};
        first[s] = (s * p.hidden + channel) * nb;
    }
    float2 acc[Q4_HC_STREAMS][4];
    rows_clear<4, Q4_HC_STREAMS>(acc);
    rows_staged<F, 4, Q4_HC_STREAMS>(w, first, low, min(m0 + lane, p.M - 1u) * (p.inject ? p.rank + p.streams : p.rank) >> 2, nb, tile,
                                     nullptr, at, sg, lane, acc);
    ROWS_UNROLL
    for (uint t = 0u; t < 4u; ++t)
        ROWS_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            const uint m = m0 + 8u * t + at.fn + i;
            if (m >= p.M) continue;
            device const float *v = normalized + m * width + channel;
            float s = 0.0f;
            ROWS_UNROLL
            for (uint r = 0u; r < Q4_HC_STREAMS; ++r) s = fma(v[r * p.hidden], q4_sigmoid(acc[r][t][i]), s);
            mixed[m * p.hidden + channel] = 0.25f * s;
        }
}
template [[host_name("rows_prompt_hc_up_mix_q6_soa32")]] kernel decltype(rows_prompt_hc_up_mix<RowsQ6>) rows_prompt_hc_up_mix<RowsQ6>;
template [[host_name("rows_prompt_hc_up_mix_q8_0")]] kernel decltype(rows_prompt_hc_up_mix<RowsQ8>) rows_prompt_hc_up_mix<RowsQ8>;

// The shared expert. Grids: (ffn_dim / 32, M / 32) and (hidden / 64, M / 32).
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_prompt_shared_gate_up(
    device const uchar *gate [[buffer(0)]],
    device const uchar *up [[buffer(1)]],
    device const float4 *X [[buffer(2)]],
    device float *inter [[buffer(3)]],
    constant Q4MoeParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tile[kStagedFloats];
    const RowsLane at = rows_lane(lane);
    const uint n = (tg.x * 4u + sg) * 8u + at.fm, m0 = tg.y * 32u, nb = p.hidden >> 5;
    const RowsPlanes w[2] = {{gate, gate, gate}, {up, up, up}};
    const uint first[2] = {n * nb, n * nb};
    float2 acc[2][4];
    rows_clear<4, 2>(acc);
    rows_staged<RowsQ8, 4, 2>(w, first, X, min(m0 + lane, p.M - 1u) * p.hidden >> 2, nb, tile, nullptr, at, sg, lane, acc);
    ROWS_UNROLL
    for (uint t = 0u; t < 4u; ++t)
        ROWS_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            const uint m = m0 + 8u * t + at.fn + i;
            if (m < p.M) inter[m * p.ffn_dim + n] = q4_silu(acc[0][t][i]) * acc[1][t][i];
        }
}
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_prompt_shared_down_add(
    device const uchar *down [[buffer(0)]],
    device const float4 *inter [[buffer(1)]],
    device const float *gates [[buffer(2)]],
    device float *branch [[buffer(3)]],
    constant Q4MoeParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tile[kStagedFloats];
    const RowsLane at = rows_lane(lane);
    const uint n = (tg.x * 4u + sg) * 16u + at.fm, m0 = tg.y * 32u, nb = p.ffn_dim >> 5;
    const RowsPlanes w[2] = {{down, down, down}, {down, down, down}};
    const uint first[2] = {n * nb, (n + 8u) * nb};
    float2 acc[2][4];
    rows_clear<4, 2>(acc);
    rows_staged<RowsQ8, 4, 2>(w, first, inter, min(m0 + lane, p.M - 1u) * p.ffn_dim >> 2, nb, tile, nullptr, at, sg, lane, acc);
    ROWS_UNROLL
    for (uint t = 0u; t < 4u; ++t)
        ROWS_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            const uint m = m0 + 8u * t + at.fn + i;
            if (m >= p.M) continue;
            branch[m * p.hidden + n] += gates[m] * acc[0][t][i];
            branch[m * p.hidden + n + 8u] += gates[m] * acc[1][t][i];
        }
}

// Routed experts over tiles of at most 32 routes, with as many groups of 8 rows as the tile needs.
template <uint T>
ROWS_INLINE void rows_prompt_gate_up_tile(RowsPlanes gate, RowsPlanes up, device const float4 *X, device const RowsRoute *routes, RowsExpertTile tile,
                                          device float *inter, constant Q4MoeParams &p, threadgroup float *staged, threadgroup const half2 *table,
                                          uint n, uint sg, uint lane) {
    const RowsLane at = rows_lane(lane);
    const uint nb = p.hidden >> 5, at_row = (tile.eid * p.ffn_dim + n + at.fm) * nb;
    const RowsPlanes w[2] = {gate, up};
    const uint first[2] = {at_row, at_row};
    float2 acc[2][T];
    rows_clear<T, 2>(acc);
    rows_staged<RowsIq4, T, 2>(w, first, X, routes[tile.s0 + min(lane, tile.cnt - 1u)].row * p.hidden >> 2, nb, staged, table, at, sg, lane, acc);
    ROWS_UNROLL
    for (uint t = 0u; t < T; ++t)
        ROWS_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            const uint m = 8u * t + at.fn + i;
            if (m >= tile.cnt) continue;
            const RowsRoute r = routes[tile.s0 + m];
            inter[(r.row * p.top_k + r.rank) * p.ffn_dim + n + at.fm] = q4_silu(acc[0][t][i]) * acc[1][t][i];
        }
}

// Grid: (ffn_dim / 32, tiles).
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_prompt_expert_gate_up(
    device const uchar *gate_data [[buffer(0)]],
    device const uchar *gate_scales [[buffer(1)]],
    device const uchar *up_data [[buffer(2)]],
    device const uchar *up_scales [[buffer(3)]],
    device const float4 *X [[buffer(4)]],
    device const RowsRoute *routes [[buffer(5)]],
    device const RowsExpertTile *tiles [[buffer(6)]],
    device float *inter [[buffer(7)]],
    constant Q4MoeParams &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half2 table[256];
    threadgroup float staged[kStagedFloats];
    rows_iq4_table(table, tid, 128u);
    const RowsExpertTile tile = tiles[tg.y];
    const RowsPlanes gate{gate_data, gate_scales, nullptr}, up{up_data, up_scales, nullptr};
    const uint n = tg.x * 32u + sg * 8u;
    if (tile.cnt <= 8u) rows_prompt_gate_up_tile<1>(gate, up, X, routes, tile, inter, p, staged, table, n, sg, lane);
    else if (tile.cnt <= 16u) rows_prompt_gate_up_tile<2>(gate, up, X, routes, tile, inter, p, staged, table, n, sg, lane);
    else if (tile.cnt <= 24u) rows_prompt_gate_up_tile<3>(gate, up, X, routes, tile, inter, p, staged, table, n, sg, lane);
    else rows_prompt_gate_up_tile<4>(gate, up, X, routes, tile, inter, p, staged, table, n, sg, lane);
}

template <class F, uint T>
ROWS_INLINE void rows_prompt_down_tile(RowsPlanes down, device const float4 *inter, device const RowsRoute *routes, RowsExpertTile tile,
                                       device float *route_out, constant Q4MoeParams &p, threadgroup float *staged,
                                       threadgroup const half2 *table, uint n, uint sg, uint lane) {
    const RowsLane at = rows_lane(lane);
    const uint nb = p.ffn_dim >> 5, at_row = (tile.eid * p.hidden + n + at.fm) * nb;
    const RowsPlanes w[2] = {down, down};
    const uint first[2] = {at_row, at_row + 8u * nb};
    const RowsRoute own = routes[tile.s0 + min(lane, tile.cnt - 1u)];
    float2 acc[2][T];
    rows_clear<T, 2>(acc);
    rows_staged<F, T, 2>(w, first, inter, (own.row * p.top_k + own.rank) * p.ffn_dim >> 2, nb, staged, table, at, sg, lane, acc);
    ROWS_UNROLL
    for (uint t = 0u; t < T; ++t)
        ROWS_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            const uint m = 8u * t + at.fn + i;
            if (m >= tile.cnt) continue;
            const RowsRoute r = routes[tile.s0 + m];
            device float *out = route_out + (r.row * p.top_k + r.rank) * p.hidden + n + at.fm;
            out[0] = acc[0][t][i] * r.weight;
            out[8] = acc[1][t][i] * r.weight;
        }
}

// Grid: (hidden / 64, tiles).
template <class F>
[[max_total_threads_per_threadgroup(128)]]
kernel void rows_prompt_expert_down(
    device const uchar *data [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const float4 *inter [[buffer(2)]],
    device const RowsRoute *routes [[buffer(3)]],
    device const RowsExpertTile *tiles [[buffer(4)]],
    device float *route_out [[buffer(5)]],
    constant Q4MoeParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half2 table[F::kBias ? 1 : 256];
    threadgroup float staged[kStagedFloats];
    if (!F::kBias) rows_iq4_table(table, tid, 128u);
    const RowsExpertTile tile = tiles[tg.y];
    const RowsPlanes w{data, scales, nullptr};
    const uint n = tg.x * 64u + sg * 16u;
    if (tile.cnt <= 8u) rows_prompt_down_tile<F, 1>(w, inter, routes, tile, route_out, p, staged, table, n, sg, lane);
    else if (tile.cnt <= 16u) rows_prompt_down_tile<F, 2>(w, inter, routes, tile, route_out, p, staged, table, n, sg, lane);
    else if (tile.cnt <= 24u) rows_prompt_down_tile<F, 3>(w, inter, routes, tile, route_out, p, staged, table, n, sg, lane);
    else rows_prompt_down_tile<F, 4>(w, inter, routes, tile, route_out, p, staged, table, n, sg, lane);
}
template [[host_name("rows_prompt_expert_down_q4_soa32")]] kernel decltype(rows_prompt_expert_down<RowsQ4>) rows_prompt_expert_down<RowsQ4>;
template [[host_name("rows_prompt_expert_down_iq4_soa32")]] kernel decltype(rows_prompt_expert_down<RowsIq4>) rows_prompt_expert_down<RowsIq4>;
