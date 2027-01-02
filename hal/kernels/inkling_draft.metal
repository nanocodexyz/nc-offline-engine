#include "qwen4_common.h"
#include "inkling_draft_abi.h"

// ============================================================================
// DFlash 2 drafter for Inkling 2: five layers over a block of eight rows that attend to each other in both directions
// and to projected hidden states of the target.
// ============================================================================

// One hidden state of every row, for the drafter's context. Grid: (2304 / 4, M) threads
kernel void ink_draft_tap(
    device const float4 *x [[buffer(0)]],
    device const InkLane *lanes [[buffer(1)]],
    device const InkRow *rows [[buffer(2)]],
    device float4 *scratch [[buffer(3)]],        // [M][4][2304]
    constant InkDraftParams &p [[buffer(4)]],
    uint2 at [[thread_position_in_grid]]
) {
    const uint n4 = INK_HIDDEN / 4u;
    const float4 v = x[ulong(at.y) * n4 + at.x];
    if (!p.to_slot) {
        scratch[(ulong(at.y) * INK_DRAFT_TAPS + p.tap) * n4 + at.x] = v;
        return;
    }
    const InkRow r = rows[at.y];
    device ushort4 *dst = reinterpret_cast<device ushort4 *>(lanes[r.lane].state + p.slot_base + INK_DRAFT_WAIT_OFF);
    dst[((r.pos % INK_DRAFT_PENDING) * INK_DRAFT_TAPS + p.tap) * n4 + at.x] = ushort4((as_type<uint4>(v) + 0x8000u) >> 16);
}

// Waiting rows of positions start_pos .. start_pos + M as f32. Grid: (9216 / 4, M) threads
kernel void ink_draft_pull(
    device const ushort4 *waiting [[buffer(0)]],
    device float4 *out [[buffer(1)]],
    constant InkDraftParams &p [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]
) {
    const uint n4 = INK_DRAFT_TAP_DIM / 4u;
    const uint entry = (p.start_pos + at.y) % INK_DRAFT_PENDING;
    out[ulong(at.y) * n4 + at.x] = as_type<float4>(uint4(waiting[ulong(entry) * n4 + at.x]) << 16);
}

// RMS norm of one head with weights, then a rotation by position of dimensions i and i + 64. One simdgroup per head.
inline float4 ink_draft_rotate(float4 v, device const float4 *w, uint pos, constant InkDraftParams &p, uint lane) {
    v *= rsqrt(simd_sum(dot(v, v)) / float(INK_DRAFT_HEAD_DIM) + p.eps) * w[lane];
    const float4 rate = p.rate[lane & 15u], at = float4(float(pos));
    const float4 angle = at * rate, rest = fma(at, rate, -angle); // rest is what the product rounded away
    const float4 ca = precise::cos(angle), sa = precise::sin(angle);
    const float4 c = ca - rest * sa, s = sa + rest * ca;
    const float4 other = simd_shuffle_xor(v, 16);
    return lane < 16u ? v * c - other * s : v * c + other * s;
}

// Keys and values of context rows, into the rings of every layer.
// Grid: (8 heads, M, 5 layers) TGs of 32 threads
kernel void ink_draft_store(
    device const float *kv [[buffer(0)]],        // [layer][K, V][stride_rows][1024]
    device const float *weights [[buffer(1)]],
    device half4 *ring [[buffer(2)]],            // the drafter's part of the slot
    constant InkDraftParams &p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg_id.x, row = tg_id.y, layer = tg_id.z;
    if (row >= p.M) return;
    const uint pos = p.start_pos + row;
    device const float4 *k = reinterpret_cast<device const float4 *>(
        kv + (ulong(layer) * 2u * p.stride_rows + row) * INK_DRAFT_KV_DIM + h * INK_DRAFT_HEAD_DIM);
    device const float4 *v = k + ulong(p.stride_rows) * (INK_DRAFT_KV_DIM / 4u);
    device const float4 *w = reinterpret_cast<device const float4 *>(weights + p.k_norm_off[layer]);
    device half4 *dst = ring + ulong(layer) * (2u * INK_DRAFT_RING_BYTES / 8u) +
                        (h * INK_DRAFT_WINDOW + pos % INK_DRAFT_WINDOW) * (INK_DRAFT_HEAD_DIM / 4u);
    dst[lane] = half4(ink_draft_rotate(k[lane], w, pos, p, lane));
    dst[INK_DRAFT_RING_BYTES / 8u + lane] = half4(v[lane]);
}

// Queries and keys of the block, normalized and rotated; keys and values also go to f16.
// Grid: (32 + 8 heads, M) TGs of 32 threads
kernel void ink_draft_heads(
    device float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float4 *q_norm [[buffer(3)]],
    device const float4 *k_norm [[buffer(4)]],
    device half4 *own [[buffer(5)]],             // [K, V][8 heads][8 rows][128]
    constant InkDraftParams &p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg_id.x, row = tg_id.y;
    if (row >= p.M) return;
    const uint pos = p.start_pos + row;
    if (h < INK_DRAFT_Q_HEADS) {
        device float4 *x = reinterpret_cast<device float4 *>(q + row * INK_DRAFT_Q_DIM + h * INK_DRAFT_HEAD_DIM);
        x[lane] = ink_draft_rotate(x[lane], q_norm, pos, p, lane);
        return;
    }
    const uint kh = h - INK_DRAFT_Q_HEADS, n4 = INK_DRAFT_HEAD_DIM / 4u;
    const uint at = row * INK_DRAFT_KV_DIM + kh * INK_DRAFT_HEAD_DIM;
    device half4 *dst = own + (kh * INK_DRAFT_BLOCK + row) * n4;
    dst[lane] = half4(ink_draft_rotate(reinterpret_cast<device const float4 *>(k + at)[lane], k_norm, pos, p, lane));
    dst[INK_DRAFT_KV_HEADS * INK_DRAFT_BLOCK * n4 + lane] = half4(reinterpret_cast<device const float4 *>(v + at)[lane]);
}

// Attention of the whole block for one KV head: each simdgroup takes one of its four query heads, and the four read the
// same keys at the same time. Scores are at most 128 * max |q_norm * k_norm| / sqrt(128), checked
// when the weights load, so exp() needs no running maximum. Every split sums its share of the keys.
// Grid: (8 KV heads, n_split) TGs of 128 threads
kernel void ink_draft_attn(
    device const float *q [[buffer(0)]],
    device const half *own [[buffer(1)]],
    device const half *ring [[buffer(2)]],       // K and V of this layer
    device float *part_o [[buffer(3)]],          // [n_split][32][8][128]
    device float *part_l [[buffer(4)]],          // [n_split][32][8]
    constant InkDraftParams &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tg_id.x, qh = h * INK_DRAFT_Q_PER_KV + sg, split = tg_id.y;
    const uint stride = INK_DRAFT_HEAD_DIM;
    threadgroup float q_mem[INK_DRAFT_Q_PER_KV * 8u * INK_DRAFT_HEAD_DIM];
    threadgroup float s_mem[INK_DRAFT_Q_PER_KV * 8u * 32u];
    threadgroup float *qt = q_mem + sg * 8u * INK_DRAFT_HEAD_DIM;
    threadgroup float *st = s_mem + sg * 8u * 32u;
    // lanes 4i .. 4i + 3 work on row i
    const uint i = lane >> 2, c = lane & 3u;
    device const float4 *qr = reinterpret_cast<device const float4 *>(q + i * INK_DRAFT_Q_DIM + qh * INK_DRAFT_HEAD_DIM);
    // Barriers for the threadgroup: on an M1 Max the simdgroup's own did not hold back its next matrix load.
    for (uint k = 0u; k < 8u; ++k) reinterpret_cast<threadgroup float4 *>(qt + i * stride)[c * 8u + k] = qr[c * 8u + k] * 0.08838834764831845f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 o[16];
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) o[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float l = 0.0f;

    // Row i stands at end + i and reads keys less than INK_DRAFT_WINDOW before it.
    const uint end = p.start_pos, first = end - p.context;
    const uint row_first = max(int(first), int(end + i) - int(INK_DRAFT_WINDOW - 1u));
    const uint b_end = p.context ? (end + 31u) / 32u : 0u;
    for (uint b = first / 32u + split; b < b_end; b += p.n_split) {
        device const half *kp = ring + (h * INK_DRAFT_WINDOW + (b * 32u) % INK_DRAFT_WINDOW) * stride;
        device const half *vp = kp + INK_DRAFT_RING_BYTES / 2u;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                simdgroup_float8x8 qm;
                simdgroup_half8x8 km;
                simdgroup_load(qm, qt + k * 8u, stride);
                simdgroup_load(km, kp + kb * 8u * stride + k * 8u, stride, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc, qm, km, acc);
            }
            simdgroup_store(acc, st + kb * 8u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint j = c * 8u + k, key = b * 32u + j;
            const float e = key >= row_first && key < end ? exp(st[i * 32u + j]) : 0.0f;
            st[i * 32u + j] = e;
            l += e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            simdgroup_float8x8 pm;
            simdgroup_load(pm, st + kb * 8u, 32u);
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, vp + kb * 8u * stride + k * 8u, stride);
                simdgroup_multiply_accumulate(o[k], pm, vm, o[k]);
            }
        }
    }
    if (split == 0u) { // the block's own keys
        device const half *kp = own + h * INK_DRAFT_BLOCK * stride;
        device const half *vp = kp + INK_DRAFT_KV_HEADS * INK_DRAFT_BLOCK * stride;
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            simdgroup_float8x8 qm;
            simdgroup_half8x8 km;
            simdgroup_load(qm, qt + k * 8u, stride);
            simdgroup_load(km, kp + k * 8u, stride, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(acc, qm, km, acc);
        }
        simdgroup_store(acc, st, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < 2u; ++k) {
            const float e = exp(st[i * 32u + c * 2u + k]);
            st[i * 32u + c * 2u + k] = e;
            l += e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 pm;
        simdgroup_load(pm, st, 32u);
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            simdgroup_half8x8 vm;
            simdgroup_load(vm, vp + k * 8u, stride);
            simdgroup_multiply_accumulate(o[k], pm, vm, o[k]);
        }
    }
    device float *dst = part_o + (split * INK_DRAFT_Q_HEADS + qh) * 8u * stride;
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) simdgroup_store(o[k], dst + k * 8u, stride);
    const float total = quad_sum(l);
    if (c == 0u) part_l[(split * INK_DRAFT_Q_HEADS + qh) * 8u + i] = total;
}

// Grid: (4096 / 4, M) threads
kernel void ink_draft_attn_reduce(
    device const float4 *part_o [[buffer(0)]],
    device const float *part_l [[buffer(1)]],
    device float4 *out [[buffer(2)]],
    constant InkDraftParams &p [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]
) {
    const uint n4 = INK_DRAFT_HEAD_DIM / 4u, qh = at.x / n4, d = at.x % n4;
    float4 o = float4(0.0f);
    float l = 0.0f;
    for (uint s = 0u; s < p.n_split; ++s) {
        const uint head = (s * INK_DRAFT_Q_HEADS + qh) * 8u + at.y;
        o += part_o[head * n4 + d];
        l += part_l[head];
    }
    out[at.y * (INK_DRAFT_Q_DIM / 4u) + at.x] = o / l;
}

// Causal convolution over the block with two taps: fixed weights per channel plus weights per group of 16 channels made
// from the row itself. The stage after a sublayer adds the residual. Grid: (2304 / 4, M) threads
kernel void ink_draft_conv(
    device const float4 *x [[buffer(0)]],
    device const float *dynamic [[buffer(1)]],   // [M][stage][tap][144]
    device const float4 *fixed_w [[buffer(2)]],  // [stage][tap][2304]
    device const float4 *residual [[buffer(3)]],
    device float4 *out [[buffer(4)]],
    constant InkDraftParams &p [[buffer(5)]],
    uint2 at [[thread_position_in_grid]]
) {
    const uint n4 = INK_HIDDEN / 4u, row = at.y, i = row * n4 + at.x, tap0 = p.stage * 2u;
    device const float *dy = dynamic + row * INK_DRAFT_CONV_DIM + tap0 * INK_DRAFT_CONV_GROUPS + at.x / 4u;
    float4 y = x[i] * (fixed_w[tap0 * n4 + at.x] + dy[0]);
    if (row > 0u) y += x[i - n4] * (fixed_w[(tap0 + 1u) * n4 + at.x] + dy[INK_DRAFT_CONV_GROUPS]);
    out[i] = p.stage ? y + residual[i] : y;
}

// Grid: (6912 / 4, M) threads
kernel void ink_draft_glu(
    device const float4 *gate [[buffer(0)]],
    device const float4 *up [[buffer(1)]],
    device float4 *out [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]
) {
    const uint i = at.y * (INK_DRAFT_FFN / 4u) + at.x;
    const float4 g = gate[i];
    out[i] = g / (1.0f + exp(-g)) * up[i];
}
