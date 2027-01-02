#include "qwen4_common.h"

// ============================================================================
// Qwen4 GDN (Gated DeltaNet) Metal Kernels (Apple7 M1 Max)
// - 30 GDN layers (layer % 4 != 3)
// - Native GGUF tiled head order: value head vh (0..31) pairs with kh = vh % 16!
// - Causal depthwise conv1d (kernel=4, width=8192) + SiLU
// - Register-resident 128x128 recurrent state (512 threads/TG = 32 floats/thread!)
//   so prefill & multi-token verify load/store S[32,128,128] ONLY ONCE!
// - Exact Qwen4 gating: RMSNorm(y, ssm_norm, eps=1e-6) * sigmoid(z)
// - Clean speculative verify rollback via compact tape + gdn_commit_spec!
// ============================================================================

// Per-lane tape layout for speculative verify (when commit_direct == 0):
//   tape_k:     [n_lanes, max_spec, 16, 128] FP32
//   tape_v:     [n_lanes, max_spec, 32, 128] FP32
//   tape_beta:  [n_lanes, max_spec, 32]      FP32
//   tape_decay: [n_lanes, max_spec, 32]      FP32
//   conv_state: [max_slots, 30, 3, 8192]     BF16 (ushort)
//   ssm_state:  [max_slots, 30, 32, 128, 128] BF16 (ushort)

// ----------------------------------------------------------------------------
// 1. gdn_conv_silu: Causal depthwise conv1d (k=4, width=8192) + SiLU
//    Grid: (32, n_lanes) TGs of 256 threads (32 * 256 = 8192 channels)
// ----------------------------------------------------------------------------
kernel void gdn_conv_silu(
    device const float *qkv_gate [[buffer(0)]],   // [total_rows, 12288] (0..8191 = raw QKV, 8192..12287 = Z)
    device const float *conv_w [[buffer(1)]],     // [8192, 4] F32
    device ushort *conv_state [[buffer(2)]],      // [max_slots, 30, 3, 8192] BF16
    device float *qkv_conv [[buffer(3)]],         // [total_rows, 8192] FP32
    device const Q4LaneDesc *lanes [[buffer(4)]],
    constant Q4GdnParams &p [[buffer(5)]],
    device float *qkv_raw_tape [[buffer(6)]],     // [n_lanes, max_spec_rows, 8192] raw QKV for the commit, without commit_direct
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c = tg_id.x * 256u + tid;
    const uint lane_idx = tg_id.y;
    if (lane_idx >= p.n_lanes || c >= Q4_GDN_CONV_DIM) return;

    Q4LaneDesc ld = lanes[lane_idx];
    if (ld.n_tokens == 0u) return;

    const ulong state_off = (ulong(ld.slot_id) * Q4_GDN_LAYERS + p.layer_gdn_idx) * (3u * Q4_GDN_CONV_DIM);
    device ushort *cs = conv_state + state_off;

    float w0 = conv_w[ulong(c) * 4u + 0u];
    float w1 = conv_w[ulong(c) * 4u + 1u];
    float w2 = conv_w[ulong(c) * 4u + 2u];
    float w3 = conv_w[ulong(c) * 4u + 3u];

    // Load 3 carried taps into registers
    float h0 = q4_bf16_to_f32(cs[0u * Q4_GDN_CONV_DIM + c]);
    float h1 = q4_bf16_to_f32(cs[1u * Q4_GDN_CONV_DIM + c]);
    float h2 = q4_bf16_to_f32(cs[2u * Q4_GDN_CONV_DIM + c]);

    for (uint t = 0u; t < ld.n_tokens; ++t) {
        uint row = ld.row_offset + t;
        float x = qkv_gate[ulong(row) * 12288u + c];
        float y = fma(w0, h0, fma(w1, h1, fma(w2, h2, w3 * x)));
        qkv_conv[ulong(row) * Q4_GDN_CONV_DIM + c] = q4_silu(y);
        if (!p.commit_direct) qkv_raw_tape[(ulong(lane_idx) * p.max_spec_rows + t) * Q4_GDN_CONV_DIM + c] = x;
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (p.commit_direct && p.cp_offset > 0u && lane_idx == 0u && (t + 1u) == p.cp_offset) {
            const ulong cp_off = (ulong(p.cp_slot_id) * Q4_GDN_LAYERS + p.layer_gdn_idx) * (3u * Q4_GDN_CONV_DIM);
            conv_state[cp_off + 0u * Q4_GDN_CONV_DIM + c] = q4_f32_to_bf16(h0);
            conv_state[cp_off + 1u * Q4_GDN_CONV_DIM + c] = q4_f32_to_bf16(h1);
            conv_state[cp_off + 2u * Q4_GDN_CONV_DIM + c] = q4_f32_to_bf16(h2);
        }
    }

    if (p.commit_direct) {
        cs[0u * Q4_GDN_CONV_DIM + c] = q4_f32_to_bf16(h0);
        cs[1u * Q4_GDN_CONV_DIM + c] = q4_f32_to_bf16(h1);
        cs[2u * Q4_GDN_CONV_DIM + c] = q4_f32_to_bf16(h2);
    }
}

// ----------------------------------------------------------------------------
// 2. gdn_recurrence_gate:
//    Register-resident 128x128 GDN recurrence + Q/K L2 norm + beta/decay +
//    per-head RMSNorm(y, ssm_norm) * sigmoid(z)!
//    Grid: (32, n_lanes) TGs of 512 threads (128 rows x 4 threads/row = 32 cols/thread)
// ----------------------------------------------------------------------------
kernel void gdn_recurrence_gate(
    device const float *qkv_conv [[buffer(0)]],    // [total_rows, 8192]
    device const float *qkv_gate [[buffer(1)]],    // [total_rows, 12288] (Z at offset 8192)
    device const float *beta_alpha [[buffer(2)]],  // [total_rows, 64] (beta[0..31], alpha[32..63])
    device const float *ssm_a [[buffer(3)]],       // [32] (-exp(A_log))
    device const float *ssm_dt_bias [[buffer(4)]], // [32]
    device const float *ssm_norm [[buffer(5)]],    // [128]
    device ushort *ssm_state [[buffer(6)]],        // [max_slots, 30, 32, 128, 128] BF16
    device float *out_hidden [[buffer(7)]],        // [total_rows, 4096]
    device float *tape_kv_gates [[buffer(8)]],     // optional spec tape (when commit_direct == 0)
    device const Q4LaneDesc *lanes [[buffer(9)]],
    constant Q4GdnParams &p [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint vh = tg_id.x;       // 0..31 value head (native GGUF tiled order)
    const uint lane_idx = tg_id.y; // 0..n_lanes-1
    if (vh >= Q4_GDN_V_HEADS || lane_idx >= p.n_lanes) return;

    Q4LaneDesc ld = lanes[lane_idx];
    if (ld.n_tokens == 0u) return;

    const uint kh = vh & 15u; // Native GGUF tiled order: kh = vh % 16!
    const uint val_row = tid >> 2;          // 0..127
    const uint col_grp = tid & 3u;          // 0..3
    const uint j0 = col_grp * 32u;          // 0, 32, 64, 96

    // Load S[vh, val_row, j0..j0+31] ONCE into 32 FP32 registers!
    const ulong s_head_off = ((ulong(ld.slot_id) * Q4_GDN_LAYERS + p.layer_gdn_idx) * Q4_GDN_V_HEADS + vh)
                             * (Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM);
    device ushort *S_row = ssm_state + s_head_off + ulong(val_row) * Q4_GDN_HEAD_DIM + j0;

    float s[32];
    device const uint4 *S_row_u4 = reinterpret_cast<device const uint4 *>(S_row);
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint4 v = S_row_u4[k];
        s[k * 8u + 0u] = as_type<float>(v.x << 16);
        s[k * 8u + 1u] = as_type<float>(v.x & 0xFFFF0000u);
        s[k * 8u + 2u] = as_type<float>(v.y << 16);
        s[k * 8u + 3u] = as_type<float>(v.y & 0xFFFF0000u);
        s[k * 8u + 4u] = as_type<float>(v.z << 16);
        s[k * 8u + 5u] = as_type<float>(v.z & 0xFFFF0000u);
        s[k * 8u + 6u] = as_type<float>(v.w << 16);
        s[k * 8u + 7u] = as_type<float>(v.w & 0xFFFF0000u);
    }

    threadgroup float tg_q[128];
    threadgroup float tg_k[128];
    threadgroup float tg_v[128];
    threadgroup float tg_y[128];
    threadgroup float tg_red[8]; // 4 simdgroups for tid < 128
    threadgroup float tg_beta;
    threadgroup float tg_decay;

    // Tape per-head record stride: 128(k) + 128(v) + 2(beta, decay) = 258 floats
    constexpr uint TAPE_REC = 258u;
    const ulong tape_base = (ulong(lane_idx) * Q4_GDN_V_HEADS + vh) * p.max_spec_rows * TAPE_REC;

    const float a_val = ssm_a[vh];
    const float dt_b = ssm_dt_bias[vh];

    for (uint t = 0u; t < ld.n_tokens; ++t) {
        const uint row = ld.row_offset + t;
        device const float *qkv_r = qkv_conv + ulong(row) * Q4_GDN_CONV_DIM;

        // First 128 threads prepare Q, K (L2-normalized), V, and beta/decay
        if (tid < 128u) {
            float qv = qkv_r[kh * 128u + tid];
            float kv = qkv_r[2048u + kh * 128u + tid];
            float vv = qkv_r[4096u + vh * 128u + tid];

            float qs_part = simd_sum(qv * qv);
            float ks_part = simd_sum(kv * kv);
            if (lane == 0u) {
                tg_red[sg] = qs_part;
                tg_red[4u + sg] = ks_part;
            }
            tg_q[tid] = qv;
            tg_k[tid] = kv;
            tg_v[tid] = vv;
        }
        if (tid == 0u) {
            device const float *ba = beta_alpha + ulong(row) * 64u;
            float b = ba[vh];
            float a = ba[32u + vh];
            tg_beta = q4_sigmoid(b);
            tg_decay = fast::exp(a_val * q4_softplus(a + dt_b));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            float q_sum = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3];
            float k_sum = tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7];
            // Exact Splash/Qwen4 L2 scaling: q scaled by 1/sqrt(128) after unit L2, k unit L2
            // rsqrt(sum/128 + eps) * (1/128) = (1/sqrt(sum + 128*eps)) / sqrt(128)
            float q_scale = rsqrt(q_sum * (1.0f / 128.0f) + p.rms_eps) * 0.0078125f;
            float k_scale = rsqrt(k_sum * (1.0f / 128.0f) + p.rms_eps) * 0.08838834765f;
            float qn = tg_q[tid] * q_scale;
            float kn = tg_k[tid] * k_scale;
            tg_q[tid] = qn;
            tg_k[tid] = kn;

            if (!p.commit_direct) {
                device float *trec = tape_kv_gates + tape_base + ulong(t) * TAPE_REC;
                trec[tid] = kn;
                trec[128u + tid] = tg_v[tid];
                if (tid == 0u) {
                    trec[256u] = tg_beta;
                    trec[257u] = tg_decay;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ALL 512 threads advance state S in registers!
        const float beta = tg_beta;
        const float decay = tg_decay;

        float pred = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 32u; ++c) {
            pred = fma(s[c], tg_k[j0 + c], pred);
        }
        // 4 adjacent lanes share val_row -> 2 shuffles reduce across all 128 key cols!
        pred += simd_shuffle_xor(pred, 1);
        pred += simd_shuffle_xor(pred, 2);

        float delta = fma(-decay, pred, tg_v[val_row]) * beta;

        float y_part = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 32u; ++c) {
            float ns = fma(s[c], decay, tg_k[j0 + c] * delta);
            s[c] = ns;
            y_part = fma(ns, tg_q[j0 + c], y_part);
        }
        y_part += simd_shuffle_xor(y_part, 1);
        y_part += simd_shuffle_xor(y_part, 2);

        if (col_grp == 0u) {
            tg_y[val_row] = y_part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Per-head RMSNorm(y, ssm_norm, eps=1e-6) * sigmoid(z) (Qwen4 uses sigmoid!)
        if (tid < 128u) {
            float yv = tg_y[tid];
            float y_sq = simd_sum(yv * yv);
            if (lane == 0u) tg_red[sg] = y_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            float y_sum = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3];
            float y_inv = rsqrt(y_sum * (1.0f / 128.0f) + p.rms_eps);
            float y_norm = tg_y[tid] * y_inv * ssm_norm[tid];
            float zv = qkv_gate[ulong(row) * 12288u + 8192u + vh * 128u + tid];
            out_hidden[ulong(row) * 4096u + vh * 128u + tid] = y_norm * q4_sigmoid(zv);
        }
        if (t + 1u < ld.n_tokens) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (p.commit_direct) {
        device uint4 *S_row_dst = reinterpret_cast<device uint4 *>(S_row);
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint4 v;
            v.x = uint(q4_f32_to_bf16(s[k * 8u + 0u])) | (uint(q4_f32_to_bf16(s[k * 8u + 1u])) << 16);
            v.y = uint(q4_f32_to_bf16(s[k * 8u + 2u])) | (uint(q4_f32_to_bf16(s[k * 8u + 3u])) << 16);
            v.z = uint(q4_f32_to_bf16(s[k * 8u + 4u])) | (uint(q4_f32_to_bf16(s[k * 8u + 5u])) << 16);
            v.w = uint(q4_f32_to_bf16(s[k * 8u + 6u])) | (uint(q4_f32_to_bf16(s[k * 8u + 7u])) << 16);
            S_row_dst[k] = v;
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Speculative Verify Commit Kernels (called only for lanes with n_tokens > 1)
//    Advances committed conv_state and ssm_state by EXACT lane.accepted tokens!
// ----------------------------------------------------------------------------
kernel void gdn_commit_conv_spec(
    device const float *qkv_raw_tape [[buffer(0)]], // [n_lanes, max_spec, 8192] raw QKV inputs
    device ushort *conv_state [[buffer(1)]],        // [max_slots, 30, 3, 8192] BF16
    device const Q4LaneDesc *lanes [[buffer(2)]],
    constant Q4GdnParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c = tg_id.x * 256u + tid;
    const uint lane_idx = tg_id.y;
    if (lane_idx >= p.n_lanes || c >= Q4_GDN_CONV_DIM) return;

    Q4LaneDesc ld = lanes[lane_idx];
    if (ld.accepted == 0u || ld.n_tokens == 0u) return;

    const ulong state_off = (ulong(ld.slot_id) * Q4_GDN_LAYERS + p.layer_gdn_idx) * (3u * Q4_GDN_CONV_DIM);
    device ushort *cs = conv_state + state_off;
    device const float *seq = qkv_raw_tape + ulong(lane_idx) * p.max_spec_rows * Q4_GDN_CONV_DIM;

    ushort h0 = cs[0u * Q4_GDN_CONV_DIM + c];
    ushort h1 = cs[1u * Q4_GDN_CONV_DIM + c];
    ushort h2 = cs[2u * Q4_GDN_CONV_DIM + c];

    for (uint t = 0u; t < ld.accepted; ++t) {
        h0 = h1;
        h1 = h2;
        h2 = q4_f32_to_bf16(seq[ulong(t) * Q4_GDN_CONV_DIM + c]);
    }
    cs[0u * Q4_GDN_CONV_DIM + c] = h0;
    cs[1u * Q4_GDN_CONV_DIM + c] = h1;
    cs[2u * Q4_GDN_CONV_DIM + c] = h2;
}

kernel void gdn_commit_ssm_spec(
    device const float *tape_kv_gates [[buffer(0)]],
    device ushort *ssm_state [[buffer(1)]],
    device const Q4LaneDesc *lanes [[buffer(2)]],
    constant Q4GdnParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint vh = tg_id.x;
    const uint lane_idx = tg_id.y;
    if (vh >= Q4_GDN_V_HEADS || lane_idx >= p.n_lanes) return;

    Q4LaneDesc ld = lanes[lane_idx];
    if (ld.accepted == 0u || ld.n_tokens == 0u) return;

    const uint val_row = tid >> 2;
    const uint col_grp = tid & 3u;
    const uint j0 = col_grp * 32u;

    const ulong s_head_off = ((ulong(ld.slot_id) * Q4_GDN_LAYERS + p.layer_gdn_idx) * Q4_GDN_V_HEADS + vh)
                             * (Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM);
    device ushort *S_row = ssm_state + s_head_off + ulong(val_row) * Q4_GDN_HEAD_DIM + j0;

    float s[32];
    #pragma unroll
    for (uint c = 0u; c < 32u; ++c) s[c] = q4_bf16_to_f32(S_row[c]);

    constexpr uint TAPE_REC = 258u;
    const ulong tape_base = (ulong(lane_idx) * Q4_GDN_V_HEADS + vh) * p.max_spec_rows * TAPE_REC;

    threadgroup float tg_k[128];
    threadgroup float tg_v[128];
    threadgroup float tg_beta;
    threadgroup float tg_decay;

    for (uint t = 0u; t < ld.accepted; ++t) {
        device const float *trec = tape_kv_gates + tape_base + ulong(t) * TAPE_REC;
        if (tid < 128u) {
            tg_k[tid] = trec[tid];
            tg_v[tid] = trec[128u + tid];
            if (tid == 0u) {
                tg_beta = trec[256u];
                tg_decay = trec[257u];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float pred = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 32u; ++c) pred = fma(s[c], tg_k[j0 + c], pred);
        pred += simd_shuffle_xor(pred, 1);
        pred += simd_shuffle_xor(pred, 2);

        float delta = fma(-tg_decay, pred, tg_v[val_row]) * tg_beta;
        #pragma unroll
        for (uint c = 0u; c < 32u; ++c) s[c] = fma(s[c], tg_decay, tg_k[j0 + c] * delta);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint c = 0u; c < 32u; ++c) S_row[c] = q4_f32_to_bf16(s[c]);
}

// ----------------------------------------------------------------------------
// 4. Ultra-Fast 3-Stage Prefill GDN (M >= 16, commit_direct=1, n_lanes=1):
//    Decouples token-independent Q/K L2-norm + beta/decay and post RMSNorm*sigmoid(z)
//    from the recurrence so the recurrence splits across 128 TGs (4 row-chunks/head,
//    perfect 24-core balance!), vectorizes float4 state, and stages 8 tokens/barrier
//    (64 barriers instead of 1,280 -> 4-5x faster prefill GDN!).
// ----------------------------------------------------------------------------
kernel void gdn_prefill_prep(
    device float *qkv_conv [[buffer(0)]],          // [M, 8192] in-place Q/K L2 norm
    device float *beta_alpha [[buffer(1)]],        // [M, 64] in-place beta & decay
    device const float *ssm_a [[buffer(2)]],       // [32]
    device const float *ssm_dt_bias [[buffer(3)]], // [32]
    constant Q4GdnParams &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint kh = tg_id.x;  // 0..15
    const uint row = tg_id.y; // 0..total_rows-1
    if (kh >= Q4_GDN_K_HEADS || row >= p.total_rows) return;

    device float *qkv_r = qkv_conv + ulong(row) * Q4_GDN_CONV_DIM;
    float qv = qkv_r[kh * 128u + tid];
    float kv = qkv_r[2048u + kh * 128u + tid];

    threadgroup float red[8];
    float qs = simd_sum(qv * qv);
    float ks = simd_sum(kv * kv);
    if (lane == 0u) {
        red[sg] = qs;
        red[4u + sg] = ks;
    }
    if (tid < 2u) {
        uint vh = kh + tid * 16u;
        device float *ba = beta_alpha + ulong(row) * 64u;
        float b = ba[vh];
        float a = ba[32u + vh];
        ba[vh] = q4_sigmoid(b);
        ba[32u + vh] = fast::exp(ssm_a[vh] * q4_softplus(a + ssm_dt_bias[vh]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_sum = red[0] + red[1] + red[2] + red[3];
    float k_sum = red[4] + red[5] + red[6] + red[7];
    float q_scale = rsqrt(q_sum * (1.0f / 128.0f) + p.rms_eps) * 0.0078125f;
    float k_scale = rsqrt(k_sum * (1.0f / 128.0f) + p.rms_eps) * 0.08838834765f;
    qkv_r[kh * 128u + tid]         = qv * q_scale;
    qkv_r[2048u + kh * 128u + tid] = kv * k_scale;
}

// Grid: (32 heads, 4 row-chunks) = 128 TGs of 128 threads (32 val_rows x 4 col_grps)
kernel void gdn_prefill_recurrence(
    device const float *qkv_conv [[buffer(0)]],   // [M, 8192] (Q/K already L2-normalized!)
    device const float *beta_alpha [[buffer(1)]], // [M, 64] (beta[0..31], decay[32..63])
    device ushort *ssm_state [[buffer(2)]],       // [max_slots, 30, 32, 128, 128] BF16
    device float *out_hidden [[buffer(3)]],       // [M, 4096] raw y (before post RMSNorm*sigmoid)
    device const Q4LaneDesc *lanes [[buffer(4)]],
    constant Q4GdnParams &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint vh = tg_id.x;       // 0..31
    const uint rchunk = tg_id.y;   // 0..3 (32 val_rows each)
    if (vh >= Q4_GDN_V_HEADS || rchunk >= 4u) return;

    Q4LaneDesc ld = lanes[0];
    if (ld.n_tokens == 0u) return;

    const uint kh = vh & 15u;
    const uint local_row = tid >> 2;             // 0..31
    const uint val_row = rchunk * 32u + local_row; // 0..127
    const uint col_grp = tid & 3u;               // 0..3
    const uint j0 = col_grp * 32u;               // 0, 32, 64, 96

    const ulong s_head_off = ((ulong(ld.slot_id) * Q4_GDN_LAYERS + p.layer_gdn_idx) * Q4_GDN_V_HEADS + vh)
                             * (Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM);
    device ushort *S_row = ssm_state + s_head_off + ulong(val_row) * Q4_GDN_HEAD_DIM + j0;

    float4 s[8];
    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
        ushort4 u = *reinterpret_cast<device const ushort4 *>(S_row + c * 4u);
        s[c] = float4(q4_bf16_to_f32(u.x), q4_bf16_to_f32(u.y),
                      q4_bf16_to_f32(u.z), q4_bf16_to_f32(u.w));
    }

    // 9.3 KB SMEM: 8 tokens of Q[128], K[128], V[32], beta, decay (3 TGs/core!)
    threadgroup float tg_q[8u * 128u];
    threadgroup float tg_k[8u * 128u];
    threadgroup float tg_v[8u * 32u];
    threadgroup float tg_beta[8u];
    threadgroup float tg_decay[8u];

    for (uint t0 = 0u; t0 < ld.n_tokens; t0 += 8u) {
        const uint cnt = min(8u, ld.n_tokens - t0);
        for (uint dt = 0u; dt < cnt; ++dt) {
            uint row = ld.row_offset + t0 + dt;
            device const float *qr = qkv_conv + ulong(row) * Q4_GDN_CONV_DIM;
            tg_q[dt * 128u + tid] = qr[kh * 128u + tid];
            tg_k[dt * 128u + tid] = qr[2048u + kh * 128u + tid];
            if (tid < 32u) {
                tg_v[dt * 32u + tid] = qr[4096u + vh * 128u + rchunk * 32u + tid];
            }
        }
        if (tid < cnt) {
            device const float *ba = beta_alpha + ulong(ld.row_offset + t0 + tid) * 64u;
            tg_beta[tid] = ba[vh];
            tg_decay[tid] = ba[32u + vh];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ZERO barriers across all 8 tokens! Pure float4 register FMA!
        for (uint dt = 0u; dt < cnt; ++dt) {
            const float beta = tg_beta[dt];
            const float decay = tg_decay[dt];
            threadgroup const float4 *kp4 = reinterpret_cast<threadgroup const float4 *>(tg_k + dt * 128u + j0);
            threadgroup const float4 *qp4 = reinterpret_cast<threadgroup const float4 *>(tg_q + dt * 128u + j0);

            float pred = 0.0f;
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                pred += dot(s[c], kp4[c]);
            }
            pred += simd_shuffle_xor(pred, 1);
            pred += simd_shuffle_xor(pred, 2);

            float delta = fma(-decay, pred, tg_v[dt * 32u + local_row]) * beta;

            float y_part = 0.0f;
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                float4 ns = fma(s[c], decay, kp4[c] * delta);
                s[c] = ns;
                y_part += dot(ns, qp4[c]);
            }
            y_part += simd_shuffle_xor(y_part, 1);
            y_part += simd_shuffle_xor(y_part, 2);

            if (col_grp == 0u) {
                out_hidden[ulong(ld.row_offset + t0 + dt) * 4096u + vh * 128u + val_row] = y_part;
            }
            if (p.cp_offset > 0u && (t0 + dt + 1u) == p.cp_offset) {
                const ulong cp_head = ((ulong(p.cp_slot_id) * Q4_GDN_LAYERS + p.layer_gdn_idx) * Q4_GDN_V_HEADS + vh)
                                      * (Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM);
                device ushort *CP_row = ssm_state + cp_head + ulong(val_row) * Q4_GDN_HEAD_DIM + j0;
                #pragma unroll
                for (uint c = 0u; c < 8u; ++c) {
                    *reinterpret_cast<device ushort4 *>(CP_row + c * 4u) = ushort4(
                        q4_f32_to_bf16(s[c].x), q4_f32_to_bf16(s[c].y),
                        q4_f32_to_bf16(s[c].z), q4_f32_to_bf16(s[c].w));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
        ushort4 u = ushort4(q4_f32_to_bf16(s[c].x), q4_f32_to_bf16(s[c].y),
                            q4_f32_to_bf16(s[c].z), q4_f32_to_bf16(s[c].w));
        *reinterpret_cast<device ushort4 *>(S_row + c * 4u) = u;
    }
}

// Grid: (32 heads, M tokens) TGs of 128 threads
kernel void gdn_prefill_post_gate(
    device float *out_hidden [[buffer(0)]],      // [M, 4096] in-place RMSNorm * sigmoid(z)
    device const float *qkv_gate [[buffer(1)]],  // [M, 12288] (Z at 8192)
    device const float *ssm_norm [[buffer(2)]],  // [128]
    constant Q4GdnParams &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint vh = tg_id.x;
    const uint row = tg_id.y;
    if (vh >= Q4_GDN_V_HEADS || row >= p.total_rows) return;

    const ulong out_idx = ulong(row) * 4096u + vh * 128u + tid;
    float yv = out_hidden[out_idx];

    threadgroup float red[4];
    float sq = simd_sum(yv * yv);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_inv = rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / 128.0f) + p.rms_eps);
    float zv = qkv_gate[ulong(row) * 12288u + 8192u + vh * 128u + tid];
    out_hidden[out_idx] = (yv * y_inv * ssm_norm[tid]) * q4_sigmoid(zv);
}

// =====================================================================================================================
// 5. The scan in blocks of 8 tokens
//
// With S the 128 x 128 state of a head before a block, every token of the block reads S k and S q, all in one matrix
// product. What a token's update adds to the reads of later ones, delta_u (k_u . k_t) and delta_u (k_u . q_t), needs only
// the products of the block's keys and queries with each other. At its end the block's updates go into S as one more
// matrix product. The sums are those of the recurrence, token by token, but for their rounding.
//
// A simdgroup has 8 value rows: lane (fm, fn) holds row fm of S at keys 32 j + 0..31, j = fn / 2. Step s of a product over
// keys takes key 32 j + 16 i + s as inner index 2 j + i. So each lane reads consecutive keys from every operand.
//
// Threadgroups of 16 simdgroups have a whole head and also norm and gate its output. Those of 4 have a quarter of a head,
// for long runs, which share the GPU better; gdn_prefill_post_gate follows them.
// =====================================================================================================================
#define GDN_UNROLL _Pragma("clang loop unroll(full)")
#define GDN_INLINE __attribute__((always_inline)) inline

constant constexpr uint kGdnBlock = 8u;
constant constexpr uint kGdnTapeRecord = 258u; // normed k [128], delta [128], beta, decay

struct GdnLane {
    ushort fm;
    ushort fn;
};
GDN_INLINE GdnLane gdn_lane(ushort lane) {
    return GdnLane{ushort(((lane >> 2) & 4) | ((lane >> 1) & 3)), ushort(((lane >> 1) & 4) | ((lane & 1) << 1))};
}
GDN_INLINE thread float2 &gdn_own(thread simdgroup_float8x8 &m) { return reinterpret_cast<thread float2 &>(m.thread_elements()); }
GDN_INLINE float2 gdn_mac(float2 acc, float2 a, float2 b) {
    simdgroup_float8x8 ma, mb, mc, md;
    gdn_own(ma) = a;
    gdn_own(mb) = b;
    gdn_own(mc) = acc;
    simdgroup_multiply_accumulate(md, ma, mb, mc);
    return gdn_own(md);
}
// Sum over the 8 lanes that differ in fm.
template <class T> GDN_INLINE T gdn_sum_rows(T v) {
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(16));
    return v;
}
GDN_INLINE float4 gdn_state_load(device const ushort4 *p) {
    const ushort4 u = *p;
    return float4(as_type<float>(ushort2(0, u.x)), as_type<float>(ushort2(0, u.y)), as_type<float>(ushort2(0, u.z)), as_type<float>(ushort2(0, u.w)));
}
GDN_INLINE void gdn_state_store(device ushort4 *p, float4 v) {
    *p = ushort4(q4_f32_to_bf16(v.x), q4_f32_to_bf16(v.y), q4_f32_to_bf16(v.z), q4_f32_to_bf16(v.w));
}

// s = decay s + update k: the updates of tokens fn, fn + 1 to the lane's row, and the keys 32 j + 0..31 of token fm.
GDN_INLINE void gdn_state_update(thread float4 (&s)[8], float decay, float2 update, device const float *k) {
    float4 key[8];
    GDN_UNROLL
    for (uint c = 0u; c < 8u; ++c) key[c] = float4(*reinterpret_cast<device const packed_float4 *>(k + 4u * c));
    GDN_UNROLL
    for (uint i = 0u; i < 16u; ++i) {
        const uint c = i >> 2, e = i & 3u;
        const float2 v = gdn_mac(float2(s[c][e], s[4u + c][e]) * decay, update, float2(key[c][e], key[4u + c][e]));
        s[c][e] = v.x;
        s[4u + c][e] = v.y;
    }
}

// Grid: (32 heads, 4 or 1 parts of a head, lanes) threadgroups of 4 or 16 simdgroups.
[[max_total_threads_per_threadgroup(512)]]
kernel void gdn_scan_blocks(
    device const float *qkv_conv [[buffer(0)]],    // [total_rows, 8192]
    device const float *qkv_gate [[buffer(1)]],    // [total_rows, 12288], z at 8192
    device const float *beta_alpha [[buffer(2)]],  // [total_rows, 64]
    device const float *ssm_a [[buffer(3)]],       // [32]
    device const float *ssm_dt_bias [[buffer(4)]], // [32]
    device const float *ssm_norm [[buffer(5)]],    // [128]
    device ushort *ssm_state [[buffer(6)]],        // [max_slots, 30, 32, 128, 128] BF16
    device float *out_hidden [[buffer(7)]],        // [total_rows, 4096]
    device float *tape [[buffer(8)]],              // [lanes, 32, max_spec_rows, kGdnTapeRecord] without commit_direct
    device const Q4LaneDesc *lanes [[buffer(9)]],
    constant Q4GdnParams &p [[buffer(10)]],
    threadgroup float *shared [[threadgroup(0)]],  // two times [simdgroups, 2, 8, 8]
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgs [[simdgroups_per_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint vh = tg.x, kh = vh & 15u;
    const Q4LaneDesc ld = lanes[tg.z];
    if (ld.n_tokens == 0u) return;
    const GdnLane at = gdn_lane(lane);
    const uint j = at.fn >> 1, row = (tg.y * sgs + sg) * 8u + at.fm; // value row
    const uint right = 32u * (at.fm >> 1) + 16u * (at.fm & 1u);      // first of a lane's 16 keys as right operand
    const uint head = (p.layer_gdn_idx * Q4_GDN_V_HEADS + vh) * 128u * 128u, slot = Q4_GDN_LAYERS * Q4_GDN_V_HEADS * 128u * 128u;
    device ushort4 *state = reinterpret_cast<device ushort4 *>(ssm_state + ulong(ld.slot_id) * slot + head + row * 128u + j * 32u);
    device float *record = tape + (tg.z * Q4_GDN_V_HEADS + vh) * p.max_spec_rows * kGdnTapeRecord;

    threadgroup float *parts = shared;                     // each simdgroup's share of the products below
    threadgroup float *reads = shared + (sgs + sg) * 128u; // what the simdgroup's rows read: [k and q, row, token]
    threadgroup float product[2][8][8]; // k_u . k_t and k_u . q_t
    threadgroup float scale[2][8];      // of k and q
    threadgroup float beta[8], decay[8];
    threadgroup float2 squares[16][4];

    float4 s[8];
    GDN_UNROLL
    for (uint c = 0u; c < 8u; ++c) s[c] = gdn_state_load(state + c);

    uint count = 0u;
    for (uint t0 = 0u; t0 < ld.n_tokens; t0 += count) {
        count = min(kGdnBlock, ld.n_tokens - t0);
        if (p.cp_offset > t0) count = min(count, p.cp_offset - t0);
        const uint r0 = ld.row_offset + t0;
        // Places past the block's last token repeat it, and are given no weight below.
        const uint2 own = r0 + min(uint2(at.fn, at.fn + 1u), uint2(count - 1u));
        device const float *kq0 = qkv_conv + own.x * Q4_GDN_CONV_DIM + kh * 128u, *kq1 = qkv_conv + own.y * Q4_GDN_CONV_DIM + kh * 128u;

        // What each token reads of the state before the block.
        float2 read[2], norm[2];
        GDN_UNROLL
        for (uint q = 0u; q < 2u; ++q) { // k, then q
            const uint from = (q == 0u ? 2048u : 0u) + right;
            float4 x0[4], x1[4];
            GDN_UNROLL
            for (uint c = 0u; c < 4u; ++c) {
                x0[c] = *reinterpret_cast<device const float4 *>(kq0 + from + 4u * c);
                x1[c] = *reinterpret_cast<device const float4 *>(kq1 + from + 4u * c);
            }
            float2 acc = float2(0.0f), sum = float2(0.0f);
            GDN_UNROLL
            for (uint i = 0u; i < 16u; ++i) {
                const uint c = i >> 2, e = i & 3u;
                const float2 x = float2(x0[c][e], x1[c][e]);
                acc = gdn_mac(acc, float2(s[c][e], s[4u + c][e]), x);
                sum = fma(x, x, sum);
            }
            sum = gdn_sum_rows(sum);
            norm[q] = rsqrt(sum * (1.0f / 128.0f) + p.rms_eps) * (q == 0u ? 0.08838834765f : 0.0078125f);
            read[q] = acc * norm[q];
        }
        if (sg == 0 && at.fm == 0) {
            GDN_UNROLL
            for (uint q = 0u; q < 2u; ++q)
                GDN_UNROLL
                for (uint i = 0u; i < 2u; ++i) scale[q][at.fn + i] = norm[q][i];
        }
        if (tid < 8) {
            device const float *ba = beta_alpha + (r0 + min(uint(tid), count - 1u)) * 64u;
            const bool real = tid < count;
            beta[tid] = real ? q4_sigmoid(ba[vh]) : 0.0f;
            decay[tid] = real ? fast::exp(ssm_a[vh] * q4_softplus(ba[32u + vh] + ssm_dt_bias[vh])) : 1.0f;
        }

        // The products of the block's keys and queries, each simdgroup over some of the 16 steps.
        device const float *k_row = qkv_conv + (r0 + min(uint(at.fm), count - 1u)) * Q4_GDN_CONV_DIM + 2048u + kh * 128u + 32u * j;
        float2 kk = float2(0.0f), kq = float2(0.0f);
        for (uint i = sg; i < 16u; i += sgs) {
            const float2 a = float2(k_row[i], k_row[16u + i]);
            kk = gdn_mac(kk, a, float2(kq0[2048u + right + i], kq1[2048u + right + i]));
            kq = gdn_mac(kq, a, float2(kq0[right + i], kq1[right + i]));
        }
        GDN_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            const uint place = at.fm * 8u + at.fn + i;
            parts[sg * 128u + place] = kk[i];
            parts[sg * 128u + 64u + place] = kq[i];
            reads[place] = read[0][i];
            reads[64u + place] = read[1][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128) {
            const uint q = tid >> 6, u = (tid >> 3) & 7u, t = tid & 7u;
            float v = 0.0f;
            for (uint i = 0u; i < sgs; ++i) v += parts[i * 128u + tid];
            product[q][u][t] = v * scale[0][u] * scale[q][t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // All 8 tokens of the lane's row, and the recurrence on what they read.
        float a[8], b[8];
        GDN_UNROLL
        for (uint t = 0u; t < 8u; ++t) {
            a[t] = reads[at.fm * 8u + t];
            b[t] = reads[64u + at.fm * 8u + t];
        }
        float delta[8], y[8];
        device const float *value = qkv_conv + r0 * Q4_GDN_CONV_DIM + 4096u + vh * 128u + row;
        GDN_UNROLL
        for (uint u = 0u; u < 8u; ++u) {
            const float d = decay[u];
            const float v = u < count ? value[u * Q4_GDN_CONV_DIM] : 0.0f;
            delta[u] = fma(-d, a[u], v) * beta[u];
            GDN_UNROLL
            for (uint t = 0u; t < 8u; ++t) {
                if (t > u) a[t] = fma(a[t], d, delta[u] * product[0][u][t]);
                if (t >= u) b[t] = fma(b[t], d, delta[u] * product[1][u][t]);
            }
            y[u] = b[u];
        }

        const float2 out = float2(y[at.fn], y[at.fn + 1u]);
        if (sgs == 16) {
            const float2 sum = gdn_sum_rows(out * out);
            if (at.fm == 0) squares[sg][j] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float2 total = float2(0.0f);
            GDN_UNROLL
            for (uint i = 0u; i < 16u; ++i) total += squares[i][j];
            const float2 normed = out * rsqrt(total * (1.0f / 128.0f) + p.rms_eps) * ssm_norm[row];
            GDN_UNROLL
            for (uint i = 0u; i < 2u; ++i) {
                if (at.fn + i >= count) continue;
                const uint r = r0 + at.fn + i;
                out_hidden[r * 4096u + vh * 128u + row] = normed[i] * q4_sigmoid(qkv_gate[r * 12288u + 8192u + vh * 128u + row]);
            }
        } else {
            GDN_UNROLL
            for (uint i = 0u; i < 2u; ++i)
                if (at.fn + i < count) out_hidden[(r0 + at.fn + i) * 4096u + vh * 128u + row] = out[i];
        }

        if (!p.commit_direct) {
            GDN_UNROLL
            for (uint i = 0u; i < 2u; ++i) {
                if (at.fn + i >= count) continue;
                device float *rec = record + (t0 + at.fn + i) * kGdnTapeRecord;
                rec[128u + row] = delta[at.fn + i];
                if (sg != 0) continue;
                device const float4 *k = reinterpret_cast<device const float4 *>((i == 0u ? kq0 : kq1) + 2048u + right);
                GDN_UNROLL
                for (uint c = 0u; c < 4u; ++c) *reinterpret_cast<device packed_float4 *>(rec + right + 4u * c) = packed_float4(k[c] * norm[0][i]);
                if (at.fm == 0) {
                    rec[256] = beta[at.fn + i];
                    rec[257] = decay[at.fn + i];
                }
            }
        }

        if (p.commit_direct || t0 + count < ld.n_tokens) {
            float rest[8]; // what the later tokens leave of an update
            float all = 1.0f;
            GDN_UNROLL
            for (uint u = 8u; u-- > 0u;) {
                rest[u] = all;
                all *= decay[u];
            }
            const float2 update = float2(delta[at.fn] * rest[at.fn], delta[at.fn + 1u] * rest[at.fn + 1u]);
            gdn_state_update(s, all, update * norm[0], k_row);
            if (p.cp_offset > 0u && t0 + count == p.cp_offset) {
                device ushort4 *to = reinterpret_cast<device ushort4 *>(ssm_state + ulong(p.cp_slot_id) * slot + head + row * 128u + j * 32u);
                GDN_UNROLL
                for (uint c = 0u; c < 8u; ++c) gdn_state_store(to + c, s[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.commit_direct) {
        GDN_UNROLL
        for (uint c = 0u; c < 8u; ++c) gdn_state_store(state + c, s[c]);
    }
}

// The state after a step's accepted tokens, from the updates gdn_scan_blocks left on the tape.
// Grid: (32 heads, 4, lanes) threadgroups of 4 simdgroups.
kernel void gdn_commit_scan_blocks(
    device const float *tape [[buffer(0)]],
    device ushort *ssm_state [[buffer(1)]],
    device const Q4LaneDesc *lanes [[buffer(2)]],
    constant Q4GdnParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint vh = tg.x;
    const Q4LaneDesc ld = lanes[tg.z];
    if (ld.accepted == 0u || ld.n_tokens == 0u) return;
    const GdnLane at = gdn_lane(lane);
    const uint j = at.fn >> 1, row = (tg.y * 4u + sg) * 8u + at.fm;
    const ulong head = (ulong(ld.slot_id) * Q4_GDN_LAYERS + p.layer_gdn_idx) * Q4_GDN_V_HEADS + vh;
    device ushort4 *state = reinterpret_cast<device ushort4 *>(ssm_state + head * 128u * 128u + row * 128u + j * 32u);
    device const float *record = tape + (tg.z * Q4_GDN_V_HEADS + vh) * p.max_spec_rows * kGdnTapeRecord;
    float4 s[8];
    GDN_UNROLL
    for (uint c = 0u; c < 8u; ++c) s[c] = gdn_state_load(state + c);
    for (uint t0 = 0u; t0 < ld.accepted; t0 += kGdnBlock) {
        const uint count = min(kGdnBlock, ld.accepted - t0);
        float all = 1.0f;
        float2 update = float2(0.0f);
        GDN_UNROLL
        for (uint u = 8u; u-- > 0u;) {
            if (u >= count) continue;
            device const float *rec = record + (t0 + u) * kGdnTapeRecord;
            if (u == at.fn) update.x = rec[128u + row] * all;
            if (u == at.fn + 1u) update.y = rec[128u + row] * all;
            all *= rec[257];
        }
        device const float *k = record + (t0 + min(uint(at.fm), count - 1u)) * kGdnTapeRecord + 32u * j;
        gdn_state_update(s, all, update, k);
    }
    GDN_UNROLL
    for (uint c = 0u; c < 8u; ++c) gdn_state_store(state + c, s[c]);
}
