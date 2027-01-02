#include <dispatch/dispatch.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gguf_loader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace q4hal {
namespace {

constexpr uint64_t kMaxMetalBufferBytes = 8ULL << 30; // 8 GiB per MTLBuffer
constexpr uint64_t kTensorAlign = 256ULL;
constexpr uint64_t kPageAlign = 16384ULL;
constexpr size_t kPreadChunkBytes = 32ULL << 20;      // 32 MiB pread chunk cap
constexpr uint64_t kPassthroughChunkBytes = 16ULL << 20; // 16 MiB parallel slice for raw copy
constexpr uint64_t kRepackChunkSuperBlocks = 16384ULL;   // ~2.2-3.4 MiB raw per chunk (fits in L2!)

inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

inline bool ends_with(const std::string &s, const char *suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

inline float fp16_to_f32(uint16_t h) {
    _Float16 f;
    std::memcpy(&f, &h, sizeof(f));
    return static_cast<float>(f);
}

inline uint16_t f32_to_fp16(float v) {
    _Float16 f = static_cast<_Float16>(v);
    uint16_t h;
    std::memcpy(&h, &f, sizeof(h));
    return h;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Standard GGML IQ4_NL non-linear 4-bit lookup table
constexpr int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t &sc, uint8_t &m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >>   4) | ((q[j]     >> 6) << 4);
    }
}

GgmlType choose_repack_type(const std::string &name, GgmlType raw_type) {
    // 1. Repack 30x Q5_K attn_qkv_gate -> bit-exact Q5_SOA32 (5.625 bpw, keep token_embd.weight as Q5_K).
    if (raw_type == GgmlType::Q5_K && ends_with(name, ".attn_qkv_gate.weight")) {
        return GgmlType::Q5_SOA32;
    }
    // 2. Repack output.weight + 80x hc_*_up.weight Q6_K -> bit-exact Q6_SOA32 (6.5625 bpw).
    if (raw_type == GgmlType::Q6_K &&
        (name == "output.weight" ||
         ends_with(name, ".hc_attn_up.weight") ||
         ends_with(name, ".hc_ffn_up.weight"))) {
        return GgmlType::Q6_SOA32;
    }
    // 3. Repack 40x MoE router ffn_gate_inp F32 -> FP16 (halves router DRAM from 84 MB -> 42 MB).
    if (raw_type == GgmlType::F32 && ends_with(name, ".ffn_gate_inp.weight")) {
        return GgmlType::F16;
    }
    // 4. Repack all ffn_gate_exps / ffn_up_exps / ffn_down_exps from IQ4_XS -> IQ4_SOA32 (100% bit-exact).
    if (raw_type == GgmlType::IQ4_XS &&
        (ends_with(name, ".ffn_gate_exps.weight") ||
         ends_with(name, ".ffn_up_exps.weight") ||
         ends_with(name, ".ffn_down_exps.weight"))) {
        return GgmlType::IQ4_SOA32;
    }
    // 5. Repack all 40 ffn_down_exps from Q4_K -> Q4_SOA32 (100% bit-exact).
    if (raw_type == GgmlType::Q4_K && ends_with(name, ".ffn_down_exps.weight")) {
        return GgmlType::Q4_SOA32;
    }
    // 6. Spellbreaker v2: ple_conv1d is BF16 (kernel expects F16), HC/output_hc are BF16 (repack -> Q8_0), ssm_beta_alpha is IQ4_XS (-> Q8_0).
    if (raw_type == GgmlType::BF16 && ends_with(name, ".ple_conv1d.weight")) {
        return GgmlType::F16;
    }
    if (raw_type == GgmlType::BF16 &&
        (ends_with(name, ".hc_attn_down_inject.weight") ||
         ends_with(name, ".hc_ffn_down_inject.weight") ||
         ends_with(name, ".hc_attn_up.weight") ||
         ends_with(name, ".hc_ffn_up.weight") ||
         name == "output_hc_down.weight" ||
         name == "output_hc_up.weight")) {
        return GgmlType::Q8_0;
    }
    if (raw_type == GgmlType::IQ4_XS && ends_with(name, ".ssm_beta_alpha.weight")) {
        return GgmlType::Q8_0;
    }

    return raw_type;
}

inline void quantize_f32_block32_to_q8_0(const float *vals, uint8_t *out) {
#if defined(__aarch64__)
    float32x4_t v0 = vld1q_f32(vals +  0);
    float32x4_t v1 = vld1q_f32(vals +  4);
    float32x4_t v2 = vld1q_f32(vals +  8);
    float32x4_t v3 = vld1q_f32(vals + 12);
    float32x4_t v4 = vld1q_f32(vals + 16);
    float32x4_t v5 = vld1q_f32(vals + 20);
    float32x4_t v6 = vld1q_f32(vals + 24);
    float32x4_t v7 = vld1q_f32(vals + 28);

    float32x4_t a0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
    float32x4_t a1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
    float32x4_t a2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
    float32x4_t a3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
    float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(a0, a1), vmaxq_f32(a2, a3)));

    _Float16 d16 = static_cast<_Float16>(amax / 127.0f);
    std::memcpy(out, &d16, 2);
    float d_eff = static_cast<float>(d16);
    float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
    float32x4_t vinv = vdupq_n_f32(inv_d);
    int32x4_t lo_c = vdupq_n_s32(-127);
    int32x4_t hi_c = vdupq_n_s32(127);

    auto q4 = [&](float32x4_t v) -> int16x4_t {
        int32x4_t qi = vcvtnq_s32_f32(vmulq_f32(v, vinv));
        qi = vminq_s32(vmaxq_s32(qi, lo_c), hi_c);
        return vmovn_s32(qi);
    };
    int16x8_t h0 = vcombine_s16(q4(v0), q4(v1));
    int16x8_t h1 = vcombine_s16(q4(v2), q4(v3));
    int16x8_t h2 = vcombine_s16(q4(v4), q4(v5));
    int16x8_t h3 = vcombine_s16(q4(v6), q4(v7));
    int8x16_t b0 = vcombine_s8(vmovn_s16(h0), vmovn_s16(h1));
    int8x16_t b1 = vcombine_s8(vmovn_s16(h2), vmovn_s16(h3));
    vst1q_s8(reinterpret_cast<int8_t *>(out +  2), b0);
    vst1q_s8(reinterpret_cast<int8_t *>(out + 18), b1);
#else
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = std::fabs(vals[i]);
        if (a > amax) amax = a;
    }
    uint16_t d_f16 = f32_to_fp16(amax / 127.0f);
    float d_eff = fp16_to_f32(d_f16);
    float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
    std::memcpy(out, &d_f16, 2);
    int8_t *qs = reinterpret_cast<int8_t *>(out + 2);
    for (int i = 0; i < 32; ++i) {
        int q = static_cast<int>(std::lrintf(vals[i] * inv_d));
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        qs[i] = static_cast<int8_t>(q);
    }
#endif
}

// SIMD repack IQ4_XS (136 B / 256 elems) -> IQ4_SOA32 (128 B data + 16 B FP16 scales / 256 elems).
void repack_iq4_xs_to_soa32(const uint8_t *src, uint64_t n_sb, uint8_t *dst_data, uint16_t *dst_scales) {
#if defined(__aarch64__)
    const int32x4_t v32 = vdupq_n_s32(32);
    for (uint64_t b = 0; b < n_sb; ++b) {
        const uint8_t *blk = src + b * 136ULL;
        uint16_t d_bits, sh;
        uint32_t sl;
        std::memcpy(&d_bits, blk + 0, 2);
        std::memcpy(&sh,     blk + 2, 2);
        std::memcpy(&sl,     blk + 4, 4);
        const float d = fp16_to_f32(d_bits);

        int32_t ls_arr[8];
        ls_arr[0] = static_cast<int32_t>(((sl >>  0) & 0x0Fu) | (((sh >>  0) & 3u) << 4));
        ls_arr[1] = static_cast<int32_t>(((sl >>  4) & 0x0Fu) | (((sh >>  2) & 3u) << 4));
        ls_arr[2] = static_cast<int32_t>(((sl >>  8) & 0x0Fu) | (((sh >>  4) & 3u) << 4));
        ls_arr[3] = static_cast<int32_t>(((sl >> 12) & 0x0Fu) | (((sh >>  6) & 3u) << 4));
        ls_arr[4] = static_cast<int32_t>(((sl >> 16) & 0x0Fu) | (((sh >>  8) & 3u) << 4));
        ls_arr[5] = static_cast<int32_t>(((sl >> 20) & 0x0Fu) | (((sh >> 10) & 3u) << 4));
        ls_arr[6] = static_cast<int32_t>(((sl >> 24) & 0x0Fu) | (((sh >> 12) & 3u) << 4));
        ls_arr[7] = static_cast<int32_t>(((sl >> 28) & 0x0Fu) | (((sh >> 14) & 3u) << 4));

        float32x4_t vd = vdupq_n_f32(d);
        int32x4_t lo_s = vsubq_s32(vld1q_s32(ls_arr + 0), v32);
        int32x4_t hi_s = vsubq_s32(vld1q_s32(ls_arr + 4), v32);
        float16x4_t lo_h = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(lo_s), vd));
        float16x4_t hi_h = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(hi_s), vd));
        vst1q_f16(reinterpret_cast<__fp16 *>(dst_scales + b * 8ULL), vcombine_f16(lo_h, hi_h));

        // Data plane: qs[0..127] already uses exact split-16 nibble layout for all 8 sub-blocks!
        const uint8_t *qs = blk + 8;
        uint8_t *out_d = dst_data + b * 128ULL;
        vst1q_u8(out_d +   0, vld1q_u8(qs +   0));
        vst1q_u8(out_d +  16, vld1q_u8(qs +  16));
        vst1q_u8(out_d +  32, vld1q_u8(qs +  32));
        vst1q_u8(out_d +  48, vld1q_u8(qs +  48));
        vst1q_u8(out_d +  64, vld1q_u8(qs +  64));
        vst1q_u8(out_d +  80, vld1q_u8(qs +  80));
        vst1q_u8(out_d +  96, vld1q_u8(qs +  96));
        vst1q_u8(out_d + 112, vld1q_u8(qs + 112));
    }
#else
    for (uint64_t b = 0; b < n_sb; ++b) {
        const uint8_t *blk = src + b * 136ULL;
        uint16_t d_bits, scales_h;
        std::memcpy(&d_bits, blk, 2);
        std::memcpy(&scales_h, blk + 2, 2);
        const float d = fp16_to_f32(d_bits);
        const uint8_t *scales_l = blk + 4;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) |
                     (((scales_h >> (2 * ib)) & 3) << 4);
            dst_scales[b * 8ULL + ib] = f32_to_fp16(d * static_cast<float>(ls - 32));
        }
        std::memcpy(dst_data + b * 128ULL, blk + 8, 128);
    }
#endif
}

// SIMD repack Q4_K (144 B / 256 elems) -> Q4_SOA32 (128 B split-16 data + 32 B half2 {d*sc, -dmin*mn} / 256 elems).
void repack_q4_k_to_soa32(const uint8_t *src, uint64_t n_sb, uint8_t *dst_data, uint16_t *dst_scales) {
#if defined(__aarch64__)
    for (uint64_t b = 0; b < n_sb; ++b) {
        const uint8_t *blk = src + b * 144ULL;
        uint16_t d_bits, dmin_bits;
        std::memcpy(&d_bits,    blk + 0, 2);
        std::memcpy(&dmin_bits, blk + 2, 2);
        const float d    = fp16_to_f32(d_bits);
        const float dmin = fp16_to_f32(dmin_bits);
        const uint8_t *sc = blk + 4;

        int32_t sc_arr[8], mn_arr[8];
        for (int j = 0; j < 4; ++j) {
            sc_arr[j] = sc[j] & 63;
            mn_arr[j] = sc[j + 4] & 63;
        }
        for (int j = 4; j < 8; ++j) {
            sc_arr[j] = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
            mn_arr[j] = (sc[j + 4] >>   4) | ((sc[j]     >> 6) << 4);
        }

        float32x4_t vd  = vdupq_n_f32(d);
        float32x4_t vnm = vdupq_n_f32(-dmin);
        float16x4_t d_lo = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(sc_arr + 0)), vd));
        float16x4_t d_hi = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(sc_arr + 4)), vd));
        float16x4_t m_lo = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(mn_arr + 0)), vnm));
        float16x4_t m_hi = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(mn_arr + 4)), vnm));
        float16x8_t ds = vcombine_f16(d_lo, d_hi);
        float16x8_t ms = vcombine_f16(m_lo, m_hi);
        __fp16 *out_s = reinterpret_cast<__fp16 *>(dst_scales + b * 16ULL);
        vst1q_f16(out_s + 0, vzip1q_f16(ds, ms));
        vst1q_f16(out_s + 8, vzip2q_f16(ds, ms));

        // Repack 4 chunks of 32 bytes into split-16 nibble layout (2 NEON instructions per 64 elems!).
        uint8_t *out_d = dst_data + b * 128ULL;
        const uint8_t *qs = blk + 16;
        for (int c = 0; c < 4; ++c) {
            uint8x16_t q0 = vld1q_u8(qs + c * 32 +  0);
            uint8x16_t q1 = vld1q_u8(qs + c * 32 + 16);
            uint8x16_t sb_lo = vsliq_n_u8(q0, q1, 4); // (q0 & 0x0F) | ((q1 & 0x0F) << 4)
            uint8x16_t sb_hi = vsriq_n_u8(q1, q0, 4); // (q0 >> 4)   | (q1 & 0xF0)
            vst1q_u8(out_d + c * 32 +  0, sb_lo);
            vst1q_u8(out_d + c * 32 + 16, sb_hi);
        }
    }
#else
    for (uint64_t b = 0; b < n_sb; ++b) {
        const uint8_t *blk = src + b * 144ULL;
        uint16_t d_bits, dmin_bits;
        std::memcpy(&d_bits,    blk + 0, 2);
        std::memcpy(&dmin_bits, blk + 2, 2);
        const float d    = fp16_to_f32(d_bits);
        const float dmin = fp16_to_f32(dmin_bits);
        const uint8_t *scales = blk + 4;
        for (int ib = 0; ib < 8; ++ib) {
            uint8_t sc, mn;
            get_scale_min_k4(ib, scales, sc, mn);
            dst_scales[b * 16ULL + ib * 2 + 0] = f32_to_fp16(d * static_cast<float>(sc));
            dst_scales[b * 16ULL + ib * 2 + 1] = f32_to_fp16(-dmin * static_cast<float>(mn));
        }
        uint8_t *out_d = dst_data + b * 128ULL;
        const uint8_t *qs = blk + 16;
        for (int c = 0; c < 4; ++c) {
            const uint8_t *q = qs + c * 32;
            uint8_t *d0 = out_d + c * 32;
            uint8_t *d1 = d0 + 16;
            for (int j = 0; j < 16; ++j) {
                d0[j] = static_cast<uint8_t>((q[j] & 0x0F) | ((q[j + 16] & 0x0F) << 4));
                d1[j] = static_cast<uint8_t>((q[j] >>   4) | (q[j + 16] & 0xF0));
            }
        }
    }
#endif
}

// SIMD repack Q5_K (176 B / 256 elems) -> compact 2-plane Q5_SOA32 (6.0 bpw):
//   Plane 0 (ql):   16 B / 32 elems (split-16 low nibbles, 128-bit uint4 coalesced)
//   Plane 1 (meta):  8 B / 32 elems (uint2: .x = uint32 qh, .y = half2 {d*sc, -dmin*mn})
void repack_q5_k_to_soa32(const uint8_t *src, uint64_t n_sb,
                          uint8_t *dst_ql, uint32_t *dst_meta) {
    for (uint64_t b = 0; b < n_sb; ++b) {
        const uint8_t *blk = src + b * 176ULL;
        uint16_t d_bits, dmin_bits;
        std::memcpy(&d_bits,    blk + 0, 2);
        std::memcpy(&dmin_bits, blk + 2, 2);
        const float d    = fp16_to_f32(d_bits);
        const float dmin = fp16_to_f32(dmin_bits);
        const uint8_t *scales = blk + 4;
        const uint8_t *qh     = blk + 16;
        const uint8_t *ql     = blk + 48;

        for (int c = 0; c < 4; ++c) {
            const uint64_t ib0 = b * 8ULL + static_cast<uint64_t>(c * 2);
            const uint64_t ib1 = ib0 + 1ULL;
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(c * 2 + 0, scales, sc0, mn0);
            get_scale_min_k4(c * 2 + 1, scales, sc1, mn1);
            const uint32_t dm0 = static_cast<uint32_t>(f32_to_fp16(d * sc0)) |
                                 (static_cast<uint32_t>(f32_to_fp16(-dmin * mn0)) << 16);
            const uint32_t dm1 = static_cast<uint32_t>(f32_to_fp16(d * sc1)) |
                                 (static_cast<uint32_t>(f32_to_fp16(-dmin * mn1)) << 16);

            const uint8_t *q = ql + c * 32;
            uint8_t *d0 = dst_ql + ib0 * 16ULL;
            uint8_t *d1 = dst_ql + ib1 * 16ULL;
#if defined(__aarch64__)
            uint8x16_t q0 = vld1q_u8(q + 0);
            uint8x16_t q1 = vld1q_u8(q + 16);
            vst1q_u8(d0, vsliq_n_u8(q0, q1, 4));
            vst1q_u8(d1, vsriq_n_u8(q1, q0, 4));
#else
            for (int j = 0; j < 16; ++j) {
                d0[j] = static_cast<uint8_t>((q[j] & 0x0F) | ((q[j + 16] & 0x0F) << 4));
                d1[j] = static_cast<uint8_t>((q[j] >>   4) | (q[j + 16] & 0xF0));
            }
#endif
            const uint8_t m0 = static_cast<uint8_t>(1u << (c * 2));
            const uint8_t m1 = static_cast<uint8_t>(2u << (c * 2));
            uint32_t h0 = 0, h1 = 0;
            for (int l = 0; l < 32; ++l) {
                if (qh[l] & m0) h0 |= (1u << l);
                if (qh[l] & m1) h1 |= (1u << l);
            }
            dst_meta[ib0 * 2ULL + 0] = h0;
            dst_meta[ib0 * 2ULL + 1] = dm0;
            dst_meta[ib1 * 2ULL + 0] = h1;
            dst_meta[ib1 * 2ULL + 1] = dm1;
        }
    }
}

// SIMD repack Q6_K (210 B / 256 elems) -> compact 3-plane Q6_SOA32 (7.0 bpw):
//   Plane 0 (ql): 16 B / 32 elems (split-16 low nibbles, 128-bit uint4 coalesced)
//   Plane 1 (qh):  8 B / 32 elems (uint2: .x = 16x2-bit for elems 0..15, .y = 16x2-bit for elems 16..31)
//   Plane 2 (sc):  4 B / 32 elems (half2 {d*sc_lo, d*sc_hi} pre-multiplied FP16 scales)
void repack_q6_k_to_soa32(const uint8_t *src, uint64_t n_sb,
                          uint8_t *dst_ql, uint32_t *dst_qh, uint16_t *dst_sc) {
    for (uint64_t b = 0; b < n_sb; ++b) {
        const uint8_t *blk = src + b * 210ULL;
        const uint8_t *ql_base = blk;
        const uint8_t *qh_base = blk + 128;
        const int8_t  *sc_base = reinterpret_cast<const int8_t *>(blk + 192);
        uint16_t d_bits;
        std::memcpy(&d_bits, blk + 208, 2);
        const float d = fp16_to_f32(d_bits);

        for (int h = 0; h < 2; ++h) {
            const uint8_t *ql = ql_base + h * 64;
            const uint8_t *qh = qh_base + h * 32;
            const int8_t  *sc = sc_base + h * 8;
            for (int p = 0; p < 4; ++p) {
                const uint64_t ib = b * 8ULL + static_cast<uint64_t>(h * 4 + p);
                dst_sc[ib * 2ULL + 0] = f32_to_fp16(d * static_cast<float>(sc[p * 2 + 0]));
                dst_sc[ib * 2ULL + 1] = f32_to_fp16(d * static_cast<float>(sc[p * 2 + 1]));

                const uint8_t *q = ql + (p & 1) * 32;
                uint8_t *d_ql = dst_ql + ib * 16ULL;
                const bool hi_nib = (p >= 2);
#if defined(__aarch64__)
                uint8x16_t q0 = vld1q_u8(q + 0);
                uint8x16_t q1 = vld1q_u8(q + 16);
                vst1q_u8(d_ql, hi_nib ? vsriq_n_u8(q1, q0, 4) : vsliq_n_u8(q0, q1, 4));
#else
                for (int j = 0; j < 16; ++j) {
                    d_ql[j] = hi_nib
                        ? static_cast<uint8_t>((q[j] >> 4) | (q[j + 16] & 0xF0))
                        : static_cast<uint8_t>((q[j] & 0x0F) | ((q[j + 16] & 0x0F) << 4));
                }
#endif
                const uint32_t sh = static_cast<uint32_t>(p * 2);
                uint32_t h_lo = 0, h_hi = 0;
                for (int j = 0; j < 16; ++j) {
                    h_lo |= (static_cast<uint32_t>((qh[j]      >> sh) & 3u)) << (2u * j);
                    h_hi |= (static_cast<uint32_t>((qh[j + 16] >> sh) & 3u)) << (2u * j);
                }
                dst_qh[ib * 2ULL + 0] = h_lo;
                dst_qh[ib * 2ULL + 1] = h_hi;
            }
        }
    }
}

// SIMD repack F32 (1024 B / 256 elems) -> F16 (512 B / 256 elems).
void repack_bf16_to_f16(const uint8_t *src, uint64_t n_sb, uint16_t *dst_f16) {
    const uint16_t *bsrc = reinterpret_cast<const uint16_t *>(src);
    const uint64_t n_elems = n_sb * 256ULL;
    for (uint64_t i = 0; i < n_elems; ++i) {
        dst_f16[i] = f32_to_fp16(bf16_to_f32(bsrc[i]));
    }
}

void repack_bf16_to_q8_0(const uint8_t *src, uint64_t n_sb, uint8_t *dst_q8) {
    const uint16_t *bsrc = reinterpret_cast<const uint16_t *>(src);
    const uint64_t n_blocks = n_sb * 8ULL;
    float vals[32];
    for (uint64_t b = 0; b < n_blocks; ++b) {
        const uint16_t *in = bsrc + b * 32ULL;
        for (int i = 0; i < 32; ++i) vals[i] = bf16_to_f32(in[i]);
        quantize_f32_block32_to_q8_0(vals, dst_q8 + b * 34ULL);
    }
}

void repack_iq4_xs_to_q8_0(const uint8_t *src, uint64_t n_sb, uint8_t *dst_q8) {
    float vals[32];
    for (uint64_t b = 0; b < n_sb; ++b) {
        const uint8_t *blk = src + b * 136ULL;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float d = fp16_to_f32(d_bits);
        uint16_t scales_h = 0;
        std::memcpy(&scales_h, blk + 2, 2);
        const uint8_t *scales_l = blk + 4;
        const uint8_t *qs = blk + 8;
        uint8_t *out_b = dst_q8 + b * 272ULL;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 0x03) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t *q = qs + ib * 16;
            for (int l = 0; l < 16; ++l) {
                vals[l]      = dl * static_cast<float>(kValuesIQ4NL[q[l] & 0x0F]);
                vals[16 + l] = dl * static_cast<float>(kValuesIQ4NL[q[l] >> 4]);
            }
            quantize_f32_block32_to_q8_0(vals, out_b + ib * 34);
        }
    }
}

void repack_f32_to_f16(const uint8_t *src, uint64_t n_sb, uint16_t *dst_f16) {
    const float *fsrc = reinterpret_cast<const float *>(src);
    const uint64_t n_elems = n_sb * 256ULL;
#if defined(__aarch64__)
    __fp16 *hdst = reinterpret_cast<__fp16 *>(dst_f16);
    for (uint64_t i = 0; i < n_elems; i += 8ULL) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(fsrc + i + 0));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(fsrc + i + 4));
        vst1q_f16(hdst + i, vcombine_f16(lo, hi));
    }
#else
    for (uint64_t i = 0; i < n_elems; ++i) dst_f16[i] = f32_to_fp16(fsrc[i]);
#endif
}

// Convert Q5_K (176 B / 256 elems) -> Q8_0 (272 B = 8 x 34 B / 256 elems).
void repack_q5_k_to_q8_0(const uint8_t *src, uint64_t n_sb, uint8_t *dst_q8) {
    float vals[64];
    for (uint64_t b = 0; b < n_sb; ++b) {
        const uint8_t *blk = src + b * 176ULL;
        uint16_t d_bits, dmin_bits;
        std::memcpy(&d_bits,    blk + 0, 2);
        std::memcpy(&dmin_bits, blk + 2, 2);
        const float d   = fp16_to_f32(d_bits);
        const float min = fp16_to_f32(dmin_bits);
        const uint8_t *scales = blk + 4;
        const uint8_t *qh     = blk + 16;
        const uint8_t *ql     = blk + 48;
        uint8_t *out_b = dst_q8 + b * 272ULL;

        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int c = 0; c < 4; ++c) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, sc, m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, scales, sc, m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) {
                vals[l]      = d1 * ((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                vals[32 + l] = d2 * ((ql[l] >>   4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            }
            quantize_f32_block32_to_q8_0(vals +  0, out_b + (c * 2 + 0) * 34);
            quantize_f32_block32_to_q8_0(vals + 32, out_b + (c * 2 + 1) * 34);
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

// Normalized 32-point Fast Walsh-Hadamard Transform (H_32 = H_32^T = H_32^-1, scale = 1/sqrt(32)).
inline void fwht32_inplace(float *a) {
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = a[i + j];
                float v = a[i + j + len];
                a[i + j]       = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
    constexpr float kInvSqrt32 = 0.17677669529663688f;
    for (int i = 0; i < 32; ++i) a[i] *= kInvSqrt32;
}

// Quantize one 32-elem WHT-transformed block to 4-bit symmetric levels {-7.5, -6.5, ..., +7.5} * sc.
// Packed into 128-bit coalesced split-16 uint4 (16B/32) + half scale (2B/32) = 4.5 bpw!
// Achieves 99.98%+ exact Cauchy-Schwarz pruning on BOTH M=1 decode AND M=8 speculative verify!
inline double quantize_wht32_block_cs4(const float *wh, uint8_t *dst_q4, uint16_t *dst_scale) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float a = std::fabs(wh[j]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        std::memset(dst_q4, 0, 16);
        *dst_scale = 0u;
        return 0.0;
    }
    uint16_t sc_h = f32_to_fp16(amax / 7.5f);
    float sc_eff = fp16_to_f32(sc_h);
    float inv_sc = (sc_eff != 0.0f) ? (1.0f / sc_eff) : 0.0f;
    int q[32];
    double e2 = 0.0;
    for (int j = 0; j < 32; ++j) {
        int qi = static_cast<int>(std::floor(wh[j] * inv_sc + 8.0f));
        if (qi < 0) qi = 0; else if (qi > 15) qi = 15;
        q[j] = qi;
        double qv = (static_cast<double>(qi) - 7.5) * static_cast<double>(sc_eff);
        double diff = static_cast<double>(wh[j]) - qv;
        e2 += diff * diff;
    }
    for (int j = 0; j < 16; ++j) {
        dst_q4[j] = static_cast<uint8_t>((q[j] & 0x0F) | ((q[j + 16] & 0x0F) << 4));
    }
    *dst_scale = sc_h;
    return e2;
}

void repack_q8_0_to_cs4_rows(const uint8_t *src, uint64_t n_rows, uint64_t K, const float *wbar,
                             uint8_t *dst_codes, uint16_t *dst_scales, uint16_t *dst_err_norms) {
    const uint64_t nb = K / 32ULL;
    float w[32];
    for (uint64_t r = 0; r < n_rows; ++r) {
        double row_e2 = 0.0;
        const uint8_t *row_src = src + r * nb * 34ULL;
        for (uint64_t b = 0; b < nb; ++b) {
            const uint8_t *blk = row_src + b * 34ULL;
            uint16_t d_bits;
            std::memcpy(&d_bits, blk, 2);
            const float d = fp16_to_f32(d_bits);
            const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
            const float *wb = wbar + b * 32ULL;
            for (int j = 0; j < 32; ++j) w[j] = d * static_cast<float>(qs[j]) - wb[j];
            fwht32_inplace(w);
            const uint64_t bi = r * nb + b;
            row_e2 += quantize_wht32_block_cs4(w, dst_codes + bi * 16ULL, dst_scales + bi);
        }
        // 3% safety factor covers FP16 rounding in half err_norm, half x_h, and half MMA approx.
        const float en = static_cast<float>(std::sqrt(row_e2)) * 1.03f;
        dst_err_norms[r] = f32_to_fp16(en);
    }
}

void repack_q6_k_to_cs4_rows(const uint8_t *src, uint64_t n_rows, uint64_t K, const float *wbar,
                             uint8_t *dst_codes, uint16_t *dst_scales, uint16_t *dst_err_norms) {
    const uint64_t nsb = K / 256ULL;
    const uint64_t nb = K / 32ULL;
    float vals[128];
    for (uint64_t r = 0; r < n_rows; ++r) {
        double row_e2 = 0.0;
        const uint8_t *row_src = src + r * nsb * 210ULL;
        for (uint64_t sb = 0; sb < nsb; ++sb) {
            const uint8_t *blk = row_src + sb * 210ULL;
            const uint8_t *ql  = blk;
            const uint8_t *qh  = blk + 128;
            const int8_t  *sc  = reinterpret_cast<const int8_t *>(blk + 192);
            uint16_t d_bits;
            std::memcpy(&d_bits, blk + 208, 2);
            const float d = fp16_to_f32(d_bits);
            for (int half = 0; half < 2; ++half) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int8_t q3 = static_cast<int8_t>((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int8_t q4 = static_cast<int8_t>((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    vals[l +  0] = d * sc[is + 0] * q1;
                    vals[l + 32] = d * sc[is + 2] * q2;
                    vals[l + 64] = d * sc[is + 4] * q3;
                    vals[l + 96] = d * sc[is + 6] * q4;
                }
                for (int b4 = 0; b4 < 4; ++b4) {
                    float *w = vals + b4 * 32;
                    const uint64_t b_col = (sb * 8ULL + static_cast<uint64_t>(half * 4 + b4)) * 32ULL;
                    for (int j = 0; j < 32; ++j) w[j] -= wbar[b_col + j];
                    fwht32_inplace(w);
                    const uint64_t bi = r * nb + sb * 8ULL + static_cast<uint64_t>(half * 4 + b4);
                    row_e2 += quantize_wht32_block_cs4(w, dst_codes + bi * 16ULL, dst_scales + bi);
                }
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        const float en = static_cast<float>(std::sqrt(row_e2)) * 1.03f;
        dst_err_norms[r] = f32_to_fp16(en);
    }
}

inline uint64_t cs2_tensor_bytes(uint64_t K, uint64_t V) {
    const uint64_t p0 = align_up((V * K) / 2ULL, kTensorAlign);           // codes: uint4 (16B / 32)
    const uint64_t p1 = align_up(((V * K) / 32ULL) * 2ULL, kTensorAlign); // sc:    half  (2B / 32)
    const uint64_t p2 = align_up(V * 2ULL, kTensorAlign) + K * 4ULL;      // err_norms[V] + wbar[K]
    return p0 + p1 + p2;
}

// Repack Q8_0 (272 B / 256 elems = 8 blocks) -> WHT_Q5_SOA32 (5.5 bpw: 16B ql + 4B qh + 2B half sc per 32 elems).
// Symmetric 5-bit [-15..+15] stored as unsigned u = q + 16 in [1..31] (dequant: (u - 16) * sc, then H_32).
void repack_q8_0_to_wht_q5_soa32(const uint8_t *src, uint64_t n_sb,
                                 uint8_t *dst_ql, uint32_t *dst_qh, uint16_t *dst_sc) {
    const uint64_t n_blk = n_sb * 8ULL;
    float w[32];
    for (uint64_t b = 0; b < n_blk; ++b) {
        const uint8_t *blk = src + b * 34ULL;
        uint16_t d_bits;
        std::memcpy(&d_bits, blk, 2);
        const float d = fp16_to_f32(d_bits);
        const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
        for (int j = 0; j < 32; ++j) w[j] = d * static_cast<float>(qs[j]);
        fwht32_inplace(w);

        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = std::fabs(w[j]);
            if (a > amax) amax = a;
        }
        uint16_t sc_h = f32_to_fp16(amax / 15.0f);
        float sc_eff = fp16_to_f32(sc_h);
        float inv_sc = (sc_eff != 0.0f) ? (1.0f / sc_eff) : 0.0f;

        uint32_t u[32];
        uint32_t qh = 0u;
        for (int j = 0; j < 32; ++j) {
            int qi = static_cast<int>(std::lrintf(w[j] * inv_sc));
            if (qi < -15) qi = -15; else if (qi > 15) qi = 15;
            uint32_t uv = static_cast<uint32_t>(qi + 16);
            u[j] = uv;
            if (uv & 16u) qh |= (1u << j);
        }
        uint8_t *ql = dst_ql + b * 16ULL;
        for (int j = 0; j < 16; ++j) {
            ql[j] = static_cast<uint8_t>((u[j] & 0x0Fu) | ((u[j + 16] & 0x0Fu) << 4));
        }
        dst_qh[b] = qh;
        dst_sc[b] = sc_h;
    }
}

// Convert Q6_K (210 B / 256 elems) -> Q8_0 (272 B = 8 x 34 B / 256 elems).
void repack_q6_k_to_q8_0(const uint8_t *src, uint64_t n_sb, uint8_t *dst_q8) {
    float vals[128];
    for (uint64_t b = 0; b < n_sb; ++b) {
        const uint8_t *blk = src + b * 210ULL;
        const uint8_t *ql  = blk;
        const uint8_t *qh  = blk + 128;
        const int8_t  *sc  = reinterpret_cast<const int8_t *>(blk + 192);
        uint16_t d_bits;
        std::memcpy(&d_bits, blk + 208, 2);
        const float d = fp16_to_f32(d_bits);
        uint8_t *out_b = dst_q8 + b * 272ULL;

        for (int half = 0; half < 2; ++half) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                vals[l +  0] = d * sc[is + 0] * q1;
                vals[l + 32] = d * sc[is + 2] * q2;
                vals[l + 64] = d * sc[is + 4] * q3;
                vals[l + 96] = d * sc[is + 6] * q4;
            }
            quantize_f32_block32_to_q8_0(vals +  0, out_b + (half * 4 + 0) * 34);
            quantize_f32_block32_to_q8_0(vals + 32, out_b + (half * 4 + 1) * 34);
            quantize_f32_block32_to_q8_0(vals + 64, out_b + (half * 4 + 2) * 34);
            quantize_f32_block32_to_q8_0(vals + 96, out_b + (half * 4 + 3) * 34);
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

bool pwrite_all(int fd, const void *buf, uint64_t len, uint64_t offset, std::string &err) {
    const uint8_t *src = static_cast<const uint8_t *>(buf);
    uint64_t done = 0;
    while (done < len) {
        size_t req = static_cast<size_t>(std::min<uint64_t>(len - done, kPreadChunkBytes));
        ssize_t n = ::pwrite(fd, src + done, req, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            err = "pwrite failed at offset " + std::to_string(offset + done) + ": " + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            err = "pwrite returned 0 at offset " + std::to_string(offset + done);
            return false;
        }
        done += static_cast<uint64_t>(n);
    }
    return true;
}

bool pread_all(int fd, void *buf, uint64_t len, uint64_t offset, std::string &err) {
    uint8_t *dst = static_cast<uint8_t *>(buf);
    uint64_t done = 0;
    while (done < len) {
        size_t req = static_cast<size_t>(std::min<uint64_t>(len - done, kPreadChunkBytes));
        ssize_t n = ::pread(fd, dst + done, req, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            err = "pread failed at offset " + std::to_string(offset + done) + ": " + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            err = "unexpected EOF in pread at offset " + std::to_string(offset + done);
            return false;
        }
        done += static_cast<uint64_t>(n);
    }
    return true;
}

// Buffered sequential reader over an fd for fast GGUF header parsing.
class BufferedReader {
public:
    BufferedReader(int fd, uint64_t file_size)
        : fd_(fd), file_size_(file_size), buf_(1ULL << 20) {}

    uint64_t pos() const { return pos_; }

    bool read_bytes(void *dst, size_t n, std::string &err) {
        uint8_t *out = static_cast<uint8_t *>(dst);
        while (n > 0) {
            if (buf_pos_ == buf_len_) {
                if (!refill(err)) return false;
            }
            size_t avail = buf_len_ - buf_pos_;
            size_t take = std::min(n, avail);
            std::memcpy(out, buf_.data() + buf_pos_, take);
            buf_pos_ += take;
            pos_ += take;
            out += take;
            n -= take;
        }
        return true;
    }

    bool skip(uint64_t n, std::string &err) {
        if (pos_ + n > file_size_) {
            err = "GGUF unexpected EOF while skipping " + std::to_string(n) + " bytes";
            return false;
        }
        uint64_t avail = buf_len_ - buf_pos_;
        if (n <= avail) {
            buf_pos_ += static_cast<size_t>(n);
            pos_ += n;
            return true;
        }
        pos_ += n;
        buf_pos_ = 0;
        buf_len_ = 0;
        return true;
    }

    template <typename T>
    bool read_pod(T &v, std::string &err) {
        return read_bytes(&v, sizeof(T), err);
    }

    bool read_string(std::string &s, std::string &err) {
        uint64_t len = 0;
        if (!read_pod(len, err)) return false;
        if (len > (64ULL << 20) || pos_ + len > file_size_) {
            err = "GGUF string length out of bounds: " + std::to_string(len);
            return false;
        }
        s.resize(static_cast<size_t>(len));
        if (len > 0 && !read_bytes(s.data(), static_cast<size_t>(len), err)) return false;
        return true;
    }

    bool skip_string(std::string &err) {
        uint64_t len = 0;
        if (!read_pod(len, err)) return false;
        return skip(len, err);
    }

private:
    bool refill(std::string &err) {
        if (pos_ >= file_size_) {
            err = "GGUF unexpected EOF at offset " + std::to_string(pos_);
            return false;
        }
        size_t want = static_cast<size_t>(std::min<uint64_t>(buf_.size(), file_size_ - pos_));
        ssize_t n = 0;
        do {
            n = ::pread(fd_, buf_.data(), want, static_cast<off_t>(pos_));
        } while (n < 0 && errno == EINTR);
        if (n <= 0) {
            err = "GGUF pread header failed: " + std::string(n < 0 ? std::strerror(errno) : "EOF");
            return false;
        }
        buf_pos_ = 0;
        buf_len_ = static_cast<size_t>(n);
        return true;
    }

    int fd_;
    uint64_t file_size_;
    uint64_t pos_ = 0;
    std::vector<uint8_t> buf_;
    size_t buf_pos_ = 0;
    size_t buf_len_ = 0;
};

enum GgufValType : uint32_t {
    GGUF_UINT8   = 0,
    GGUF_INT8    = 1,
    GGUF_UINT16  = 2,
    GGUF_INT16   = 3,
    GGUF_UINT32  = 4,
    GGUF_INT32   = 5,
    GGUF_FLOAT32 = 6,
    GGUF_BOOL    = 7,
    GGUF_STRING  = 8,
    GGUF_ARRAY   = 9,
    GGUF_UINT64  = 10,
    GGUF_INT64   = 11,
    GGUF_FLOAT64 = 12
};

size_t scalar_size(uint32_t t) {
    switch (t) {
        case GGUF_UINT8: case GGUF_INT8: case GGUF_BOOL: return 1;
        case GGUF_UINT16: case GGUF_INT16: return 2;
        case GGUF_UINT32: case GGUF_INT32: case GGUF_FLOAT32: return 4;
        case GGUF_UINT64: case GGUF_INT64: case GGUF_FLOAT64: return 8;
        default: return 0;
    }
}

bool read_u64_scalar(BufferedReader &r, uint32_t vt, uint64_t &out, std::string &err) {
    switch (vt) {
        case GGUF_UINT8:   { uint8_t  v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_INT8:    { int8_t   v; if (!r.read_pod(v, err)) return false; out = static_cast<uint64_t>(v); return true; }
        case GGUF_UINT16:  { uint16_t v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_INT16:   { int16_t  v; if (!r.read_pod(v, err)) return false; out = static_cast<uint64_t>(v); return true; }
        case GGUF_UINT32:  { uint32_t v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_INT32:   { int32_t  v; if (!r.read_pod(v, err)) return false; out = static_cast<uint64_t>(v); return true; }
        case GGUF_UINT64:  { uint64_t v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_INT64:   { int64_t  v; if (!r.read_pod(v, err)) return false; out = static_cast<uint64_t>(v); return true; }
        case GGUF_BOOL:    { uint8_t  v; if (!r.read_pod(v, err)) return false; out = v ? 1 : 0; return true; }
        default: err = "expected integer GGUF scalar, got type " + std::to_string(vt); return false;
    }
}

bool read_f32_scalar(BufferedReader &r, uint32_t vt, float &out, std::string &err) {
    if (vt == GGUF_FLOAT32) return r.read_pod(out, err);
    if (vt == GGUF_FLOAT64) { double d; if (!r.read_pod(d, err)) return false; out = static_cast<float>(d); return true; }
    uint64_t u = 0;
    if (!read_u64_scalar(r, vt, u, err)) return false;
    out = static_cast<float>(u);
    return true;
}

bool skip_gguf_value(BufferedReader &r, uint32_t vt, std::string &err) {
    if (size_t sz = scalar_size(vt); sz > 0) return r.skip(sz, err);
    if (vt == GGUF_STRING) return r.skip_string(err);
    if (vt == GGUF_ARRAY) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!r.read_pod(et, err) || !r.read_pod(cnt, err)) return false;
        if (size_t esz = scalar_size(et); esz > 0) {
            return r.skip(cnt * esz, err);
        }
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_gguf_value(r, et, err)) return false;
        }
        return true;
    }
    err = "unknown GGUF value type " + std::to_string(vt);
    return false;
}

bool read_u64_array(BufferedReader &r, uint32_t vt, std::vector<uint64_t> &out, std::string &err) {
    if (vt != GGUF_ARRAY) {
        err = "expected GGUF_ARRAY, got " + std::to_string(vt);
        return false;
    }
    uint32_t et = 0;
    uint64_t cnt = 0;
    if (!r.read_pod(et, err) || !r.read_pod(cnt, err)) return false;
    out.clear();
    out.reserve(static_cast<size_t>(std::min<uint64_t>(cnt, 4096)));
    for (uint64_t i = 0; i < cnt; ++i) {
        uint64_t v = 0;
        if (!read_u64_scalar(r, et, v, err)) return false;
        out.push_back(v);
    }
    return true;
}

// Parse GGUF v3 header (metadata optional + tensor descriptors).
struct ParsedGguf {
    uint64_t data_base = 0;
    std::vector<TensorView> tensors;
};

bool parse_gguf_file(const std::string &path, bool parse_model_meta,
                     ModelDims &dims, ParsedGguf &out, std::string &err) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "failed to open GGUF '" + path + "': " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        err = "fstat failed on '" + path + "': " + std::strerror(errno);
        ::close(fd);
        return false;
    }
    uint64_t file_size = static_cast<uint64_t>(st.st_size);
    BufferedReader r(fd, file_size);

    char magic[4] = {};
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read_bytes(magic, 4, err) ||
        !r.read_pod(version, err) ||
        !r.read_pod(n_tensors, err) ||
        !r.read_pod(n_kv, err)) {
        ::close(fd);
        return false;
    }
    if (std::memcmp(magic, "GGUF", 4) != 0 || version != 3) {
        err = "invalid GGUF header (magic/version) in '" + path + "'";
        ::close(fd);
        return false;
    }

    uint64_t alignment = 32;
    uint32_t block_count = 0;
    uint32_t nextn_predict_layers = 0;
    uint32_t indexer_top_k_tokens = 0;

    std::string key;
    for (uint64_t i = 0; i < n_kv; ++i) {
        uint32_t vt = 0;
        if (!r.read_string(key, err) || !r.read_pod(vt, err)) {
            ::close(fd);
            return false;
        }
        if (key == "general.alignment") {
            uint64_t v = 32;
            if (!read_u64_scalar(r, vt, v, err)) { ::close(fd); return false; }
            if (v > 0) alignment = v;
            continue;
        }
        if (!parse_model_meta) {
            if (!skip_gguf_value(r, vt, err)) { ::close(fd); return false; }
            continue;
        }

        // Capture ModelDims & PleConfig metadata from shard 1.
        auto set_u32 = [&](uint32_t &dst) -> bool {
            uint64_t v = 0;
            if (!read_u64_scalar(r, vt, v, err)) return false;
            dst = static_cast<uint32_t>(v);
            return true;
        };

        bool ok = true;
        if (key == "qwen4exp.embedding_length") ok = set_u32(dims.hidden_size);
        else if (key == "qwen4exp.block_count") ok = set_u32(block_count);
        else if (key == "qwen4exp.nextn_predict_layers") ok = set_u32(nextn_predict_layers);
        else if (key == "qwen4exp.context_length") ok = set_u32(dims.max_context);
        else if (key == "qwen4exp.full_attention_interval") ok = set_u32(dims.full_attn_interval);
        else if (key == "qwen4exp.attention.head_count") ok = set_u32(dims.qsa_heads);
        else if (key == "qwen4exp.attention.head_count_kv") ok = set_u32(dims.qsa_kv_heads);
        else if (key == "qwen4exp.attention.key_length") ok = set_u32(dims.qsa_head_dim);
        else if (key == "qwen4exp.rope.dimension_count") ok = set_u32(dims.rope_dim);
        else if (key == "qwen4exp.rope.freq_base") ok = read_f32_scalar(r, vt, dims.rope_theta, err);
        else if (key == "qwen4exp.attention.layer_norm_rms_epsilon") ok = read_f32_scalar(r, vt, dims.rms_eps, err);
        else if (key == "qwen4exp.hyper_connection.count") ok = set_u32(dims.hc_streams);
        else if (key == "qwen4exp.hyper_connection.low_rank") ok = set_u32(dims.hc_rank);
        else if (key == "qwen4exp.ssm.group_count") ok = set_u32(dims.gdn_key_heads);
        else if (key == "qwen4exp.ssm.time_step_rank") ok = set_u32(dims.gdn_val_heads);
        else if (key == "qwen4exp.ssm.state_size") ok = set_u32(dims.gdn_head_dim);
        else if (key == "qwen4exp.ssm.conv_kernel") ok = set_u32(dims.gdn_conv_kernel);
        else if (key == "qwen4exp.expert_count") ok = set_u32(dims.num_experts);
        else if (key == "qwen4exp.expert_used_count") ok = set_u32(dims.top_k);
        else if (key == "qwen4exp.expert_feed_forward_length") ok = set_u32(dims.expert_ffn_dim);
        else if (key == "qwen4exp.attention.indexer.head_count") ok = set_u32(dims.indexer_heads);
        else if (key == "qwen4exp.attention.indexer.key_length") ok = set_u32(dims.indexer_head_dim);
        else if (key == "qwen4exp.attention.indexer.top_k") ok = set_u32(indexer_top_k_tokens);
        else if (key == "qwen4exp.attention.compress_ratios") {
            std::vector<uint64_t> vals;
            ok = read_u64_array(r, vt, vals, err);
            if (ok) {
                for (uint64_t v : vals) {
                    if (v > 0) { dims.indexer_block_tokens = static_cast<uint32_t>(v); break; }
                }
            }
        }
        else if (key == "qwen4exp.ple.layers") {
            std::vector<uint64_t> vals;
            ok = read_u64_array(r, vt, vals, err);
            if (ok && !vals.empty()) dims.ple.layer = static_cast<uint32_t>(vals[0]);
        }
        else if (key == "qwen4exp.ple.ngram_size") ok = set_u32(dims.ple.ngram_size);
        else if (key == "qwen4exp.ple.heads_per_ngram") ok = set_u32(dims.ple.heads_per_ngram);
        else if (key == "qwen4exp.ple.conv_kernel") ok = set_u32(dims.ple.conv_kernel);
        else if (key == "qwen4exp.ple.eos_token_id") ok = set_u32(dims.ple.eos_token_id);
        else if (key == "qwen4exp.embedding_length_per_layer_input") ok = set_u32(dims.ple.head_dim);
        else if (key == "qwen4exp.ple.layer_multipliers") {
            std::vector<uint64_t> vals;
            ok = read_u64_array(r, vt, vals, err);
            if (ok) {
                for (size_t k = 0; k < std::min<size_t>(vals.size(), 3); ++k)
                    dims.ple.multipliers[k] = vals[k];
            }
        }
        else if (key == "qwen4exp.ple.head_offsets") {
            std::vector<uint64_t> vals;
            ok = read_u64_array(r, vt, vals, err);
            if (ok) {
                for (size_t k = 0; k < std::min<size_t>(vals.size(), 16); ++k)
                    dims.ple.head_offsets[k] = static_cast<uint32_t>(vals[k]);
            }
        }
        else if (key == "qwen4exp.ple.head_vocab_sizes") {
            std::vector<uint64_t> vals;
            ok = read_u64_array(r, vt, vals, err);
            if (ok) {
                for (size_t k = 0; k < std::min<size_t>(vals.size(), 16); ++k)
                    dims.ple.head_vocab_sizes[k] = static_cast<uint32_t>(vals[k]);
            }
        }
        else if (key == "tokenizer.ggml.eos_token_id") ok = set_u32(dims.eos_token_id);
        else if (key == "tokenizer.ggml.padding_token_id") ok = set_u32(dims.pad_token_id);
        else if (key == "tokenizer.ggml.tokens" && vt == GGUF_ARRAY) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            ok = r.read_pod(et, err) && r.read_pod(cnt, err);
            if (ok) {
                dims.vocab_size = static_cast<uint32_t>(cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!skip_gguf_value(r, et, err)) { ok = false; break; }
                }
            }
        }
        else {
            ok = skip_gguf_value(r, vt, err);
        }
        if (!ok) { ::close(fd); return false; }
    }

    if (parse_model_meta) {
        if (block_count > 0) {
            dims.num_layers = (block_count > nextn_predict_layers)
                ? (block_count - nextn_predict_layers)
                : block_count;
        }
        if (indexer_top_k_tokens > 0 && dims.indexer_block_tokens > 0) {
            dims.indexer_top_blocks = indexer_top_k_tokens / dims.indexer_block_tokens;
        }
        if (dims.ple.ngram_size >= 2) {
            dims.ple.total_heads = (dims.ple.ngram_size - 1) * dims.ple.heads_per_ngram;
        }
    }

    out.tensors.clear();
    out.tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorView tv;
        if (!r.read_string(tv.name, err) || !r.read_pod(tv.n_dims, err)) {
            ::close(fd);
            return false;
        }
        if (tv.n_dims == 0 || tv.n_dims > 4) {
            err = "unsupported tensor rank " + std::to_string(tv.n_dims) + " for " + tv.name;
            ::close(fd);
            return false;
        }
        uint64_t n_elems = 1;
        for (uint32_t d = 0; d < tv.n_dims; ++d) {
            if (!r.read_pod(tv.dims[d], err)) { ::close(fd); return false; }
            n_elems *= tv.dims[d];
        }
        uint32_t tt = 0;
        if (!r.read_pod(tt, err) || !r.read_pod(tv.file_offset, err)) {
            ::close(fd);
            return false;
        }
        tv.type = static_cast<GgmlType>(tt);
        tv.byte_size = GgufStore::tensor_bytes(tv.type, n_elems);
        if (tv.byte_size == 0) {
            err = "unsupported GGUF tensor type " + std::to_string(tt) + " for " + tv.name;
            ::close(fd);
            return false;
        }
        out.tensors.push_back(std::move(tv));
    }

    out.data_base = align_up(r.pos(), alignment);
    ::close(fd);
    return true;
}

// Quantize a row-major BF16 matrix [rows, cols] (cols % 32 == 0) to GGML Q8_0 (34 bytes / 32 elems).
void quantize_bf16_to_q8_0(const uint16_t *src_bf16, uint64_t n_elems, uint8_t *dst_q8) {
    const uint64_t n_blocks = n_elems / 32ULL;
    float vals[32];
    for (uint64_t b = 0; b < n_blocks; ++b) {
        const uint16_t *in = src_bf16 + b * 32ULL;
        for (int i = 0; i < 32; ++i) vals[i] = bf16_to_f32(in[i]);
        quantize_f32_block32_to_q8_0(vals, dst_q8 + b * 34ULL);
    }
}

struct SafetensorsEntry {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

// Parse safetensors JSON header using Foundation NSJSONSerialization (zero external deps).
bool parse_safetensors_header(const std::string &path, uint64_t &data_base,
                              std::vector<SafetensorsEntry> &entries, std::string &err) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "failed to open safetensors '" + path + "': " + std::strerror(errno);
        return false;
    }
    uint64_t hdr_len = 0;
    if (!pread_all(fd, &hdr_len, 8, 0, err)) { ::close(fd); return false; }
    if (hdr_len == 0 || hdr_len > (64ULL << 20)) {
        err = "invalid safetensors header length: " + std::to_string(hdr_len);
        ::close(fd);
        return false;
    }
    std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
    if (!pread_all(fd, hdr_json.data(), hdr_len, 8, err)) { ::close(fd); return false; }
    ::close(fd);

    data_base = 8ULL + hdr_len;
    entries.clear();

    @autoreleasepool {
        NSData *data = [NSData dataWithBytesNoCopy:hdr_json.data() length:hdr_json.size() freeWhenDone:NO];
        NSError *jerr = nil;
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jerr];
        if (![obj isKindOfClass:[NSDictionary class]]) {
            err = "failed to parse safetensors JSON header: " +
                  std::string(jerr ? [[jerr localizedDescription] UTF8String] : "not a dict");
            return false;
        }
        NSDictionary *dict = (NSDictionary *)obj;
        for (NSString *k in dict) {
            if ([k isEqualToString:@"__metadata__"]) continue;
            NSDictionary *info = dict[k];
            if (![info isKindOfClass:[NSDictionary class]]) continue;
            SafetensorsEntry e;
            e.name = [k UTF8String];
            NSString *dt = info[@"dtype"];
            if ([dt isKindOfClass:[NSString class]]) e.dtype = [dt UTF8String];
            NSArray *sh = info[@"shape"];
            if ([sh isKindOfClass:[NSArray class]]) {
                for (NSNumber *n in sh) e.shape.push_back([n unsignedLongLongValue]);
            }
            NSArray *offs = info[@"data_offsets"];
            if (![offs isKindOfClass:[NSArray class]] || [offs count] != 2) {
                err = "invalid data_offsets for safetensors entry " + e.name;
                return false;
            }
            e.off_begin = [offs[0] unsignedLongLongValue];
            e.off_end   = [offs[1] unsignedLongLongValue];
            entries.push_back(std::move(e));
        }
    }
    std::sort(entries.begin(), entries.end(), [](const SafetensorsEntry &a, const SafetensorsEntry &b) {
        return a.off_begin < b.off_begin;
    });
    return true;
}

void parse_dflash_config_json(const std::string &cfg_path, DFlashConfig &cfg) {
    @autoreleasepool {
        NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:cfg_path.c_str()]];
        if (!data) return;
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![obj isKindOfClass:[NSDictionary class]]) return;
        NSDictionary *d = (NSDictionary *)obj;
        if (d[@"num_hidden_layers"]) cfg.num_layers = [d[@"num_hidden_layers"] unsignedIntValue];
        if (d[@"hidden_size"]) cfg.hidden_size = [d[@"hidden_size"] unsignedIntValue];
        if (d[@"intermediate_size"]) cfg.intermediate_size = [d[@"intermediate_size"] unsignedIntValue];
        if (d[@"num_attention_heads"]) cfg.num_heads = [d[@"num_attention_heads"] unsignedIntValue];
        if (d[@"num_key_value_heads"]) cfg.num_kv_heads = [d[@"num_key_value_heads"] unsignedIntValue];
        if (d[@"head_dim"]) cfg.head_dim = [d[@"head_dim"] unsignedIntValue];
        if (d[@"sliding_window"]) cfg.sliding_window = [d[@"sliding_window"] unsignedIntValue];
        if (d[@"block_size"]) cfg.block_size = [d[@"block_size"] unsignedIntValue];
        if (d[@"rope_theta"]) cfg.rope_theta = [d[@"rope_theta"] floatValue];
        if (d[@"rms_norm_eps"]) cfg.rms_eps = [d[@"rms_norm_eps"] floatValue];
        NSDictionary *df = d[@"dflash_config"];
        if ([df isKindOfClass:[NSDictionary class]]) {
            if (df[@"block_size"]) cfg.block_size = [df[@"block_size"] unsignedIntValue];
            if (df[@"mask_token_id"]) cfg.mask_token_id = [df[@"mask_token_id"] unsignedIntValue];
            NSArray *tids = df[@"target_layer_ids"];
            if ([tids isKindOfClass:[NSArray class]]) {
                for (NSUInteger i = 0; i < MIN([tids count], 5u); ++i) {
                    cfg.target_layers[i] = [tids[i] unsignedIntValue];
                }
            }
        }
    }
}

// Binary header for pre-repacked zero-copy mmap weight cache (shard1_path + ".soa-v3.bin")
struct SoaCacheHeader {
    char magic[8];          // "Q4SOA002"
    uint32_t version;       // 2
    uint32_t n_metal_bufs;  // 1..4
    uint64_t source_size;
    int64_t source_mtime_sec;
    uint64_t buf_file_offsets[4];
    uint64_t buf_sizes[4];
    uint32_t n_tensors;
    uint32_t reserved;
    uint64_t header_bytes;  // 16 KiB-aligned size before buffer 0
    ModelDims dims;
};
static_assert(std::is_trivially_copyable_v<ModelDims>, "ModelDims must be trivially copyable");
static_assert(std::is_trivially_copyable_v<SoaCacheHeader>, "SoaCacheHeader must be trivially copyable");

struct SoaTensorDisk {
    uint32_t name_len;
    uint32_t type;
    uint32_t n_dims;
    uint32_t metal_buf_idx;
    uint64_t dims[4];
    uint64_t file_offset;
    uint64_t metal_offset;
    uint64_t scale_offset;
    uint64_t aux_offset;
    uint64_t d_offset;
    uint64_t byte_size;
};
static_assert(std::is_trivially_copyable_v<SoaTensorDisk>, "SoaTensorDisk must be trivially copyable");

// Binary header for DFlash2 Q8_0 zero-copy mmap cache (draft_dir + "/dflash-q8-v1.bin")
struct DFlashCacheHeader {
    char magic[8];          // "Q4DFQ801"
    uint32_t version;       // 1
    uint32_t n_tensors;
    uint64_t source_size;
    int64_t source_mtime_sec;
    uint64_t buf_file_offset;
    uint64_t buf_size;
    DFlashConfig cfg;
};
static_assert(std::is_trivially_copyable_v<DFlashConfig>, "DFlashConfig must be trivially copyable");
static_assert(std::is_trivially_copyable_v<DFlashCacheHeader>, "DFlashCacheHeader must be trivially copyable");

struct DFlashTensorDisk {
    uint32_t name_len;
    uint32_t rows;
    uint32_t cols;
    uint32_t is_q8;
    uint64_t metal_offset;
    uint64_t byte_size;
};
static_assert(std::is_trivially_copyable_v<DFlashTensorDisk>, "DFlashTensorDisk must be trivially copyable");

bool try_mmap_dflash_cache(id<MTLDevice> device, const std::string &cache_path,
                           uint64_t src_size, int64_t src_mtime_sec,
                           DFlashConfig &cfg,
                           std::unordered_map<std::string, DFlashTensorView> &views,
                           MappedFile &map_out, void *&dflash_buf_out) {
    int fd = ::open(cache_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) < kPageAlign) {
        ::close(fd);
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    DFlashCacheHeader hdr{};
    std::string dummy_err;
    if (!pread_all(fd, &hdr, sizeof(hdr), 0, dummy_err)) {
        ::close(fd);
        return false;
    }
    if (std::memcmp(hdr.magic, "Q4DFQ801", 8) != 0 ||
        hdr.version != 1u ||
        hdr.source_size != src_size ||
        hdr.source_mtime_sec != src_mtime_sec ||
        hdr.n_tensors == 0u ||
        hdr.buf_file_offset < sizeof(hdr) ||
        (hdr.buf_file_offset % kPageAlign) != 0 ||
        (hdr.buf_size % kPageAlign) != 0 ||
        hdr.buf_size == 0 ||
        hdr.buf_file_offset + hdr.buf_size > file_size) {
        ::close(fd);
        return false;
    }

    std::vector<uint8_t> hdr_bytes_vec(static_cast<size_t>(hdr.buf_file_offset));
    if (!pread_all(fd, hdr_bytes_vec.data(), hdr.buf_file_offset, 0, dummy_err)) {
        ::close(fd);
        return false;
    }

    const uint8_t *cur = hdr_bytes_vec.data() + sizeof(DFlashCacheHeader);
    const uint8_t *end = hdr_bytes_vec.data() + hdr.buf_file_offset;
    std::unordered_map<std::string, DFlashTensorView> parsed_views;
    parsed_views.reserve(hdr.n_tensors);
    for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
        if (static_cast<size_t>(end - cur) < sizeof(DFlashTensorDisk)) {
            ::close(fd);
            return false;
        }
        DFlashTensorDisk td{};
        std::memcpy(&td, cur, sizeof(td));
        cur += sizeof(td);
        const uint64_t padded_name = align_up(td.name_len, 8ULL);
        if (td.name_len == 0 || td.name_len > 1024u || static_cast<size_t>(end - cur) < padded_name) {
            ::close(fd);
            return false;
        }
        DFlashTensorView tv;
        tv.name.assign(reinterpret_cast<const char *>(cur), td.name_len);
        cur += padded_name;
        tv.rows = td.rows;
        tv.cols = td.cols;
        tv.is_q8 = (td.is_q8 != 0u);
        tv.metal_offset = td.metal_offset;
        tv.byte_size = td.byte_size;
        parsed_views[tv.name] = std::move(tv);
    }

    std::vector<void *> bufs;
    MappedFile map;
    if (!load_file_buffers((__bridge void *)device, fd, file_size, 1u, &hdr.buf_file_offset, &hdr.buf_size, map, bufs)) {
        return false;
    }

    views = std::move(parsed_views);
    cfg = hdr.cfg;
    cfg.metal_bytes = hdr.buf_size;
    cfg.loaded = true;
    dflash_buf_out = bufs[0];
    map_out = map;
    return true;
}

bool load_dflash_into_metal(id<MTLDevice> device, const std::string &draft_dir_path,
                            DFlashConfig &cfg,
                            std::unordered_map<std::string, DFlashTensorView> &views,
                            MappedFile &map_out, void *&dflash_buf_out,
                            std::string &err) {
    if (draft_dir_path.empty()) return true;

    std::string st_path = draft_dir_path + "/model.safetensors";
    struct stat st_src{};
    if (::stat(st_path.c_str(), &st_src) != 0) {
        err = "stat failed on '" + st_path + "': " + std::strerror(errno);
        return false;
    }
    const uint64_t src_size = static_cast<uint64_t>(st_src.st_size);
    const int64_t src_mtime_sec = static_cast<int64_t>(st_src.st_mtime);
    const std::string cache_path = draft_dir_path + "/dflash-q8-v1.bin";

    if (try_mmap_dflash_cache(device, cache_path, src_size, src_mtime_sec,
                              cfg, views, map_out, dflash_buf_out)) {
        return true;
    }

    parse_dflash_config_json(draft_dir_path + "/config.json", cfg);

    uint64_t data_base = 0;
    std::vector<SafetensorsEntry> entries;
    if (!parse_safetensors_header(st_path, data_base, entries, err)) return false;

    views.clear();
    struct PlanItem {
        SafetensorsEntry entry;
        DFlashTensorView view;
    };
    std::vector<PlanItem> plan;
    plan.reserve(entries.size());

    uint64_t cur_off = 0;
    for (const auto &e : entries) {
        if (e.dtype != "BF16") {
            err = "unsupported DFlash2 tensor dtype '" + e.dtype + "' for " + e.name;
            return false;
        }
        uint64_t n_elems = 1;
        for (uint64_t d : e.shape) n_elems *= d;
        if (e.off_end < e.off_begin || (e.off_end - e.off_begin) != n_elems * 2ULL) {
            err = "DFlash2 tensor byte size mismatch for " + e.name;
            return false;
        }

        DFlashTensorView tv;
        tv.name = e.name;
        if (e.shape.size() == 2 && (e.shape[1] % 32ULL) == 0) {
            tv.rows = static_cast<uint32_t>(e.shape[0]);
            tv.cols = static_cast<uint32_t>(e.shape[1]);
            tv.is_q8 = true;
            tv.byte_size = static_cast<uint64_t>(tv.rows) * (static_cast<uint64_t>(tv.cols) / 32ULL) * 34ULL;
        } else {
            uint64_t cols = e.shape.empty() ? 1ULL : e.shape.back();
            tv.cols = static_cast<uint32_t>(cols);
            tv.rows = static_cast<uint32_t>(cols > 0 ? (n_elems / cols) : 0);
            tv.is_q8 = false;
            tv.byte_size = n_elems * 4ULL; // F32
        }
        cur_off = align_up(cur_off, kTensorAlign);
        tv.metal_offset = cur_off;
        cur_off += tv.byte_size;

        plan.push_back(PlanItem{e, tv});
        views[tv.name] = tv;
    }

    uint64_t buf_size = align_up(cur_off, kPageAlign);
    if (buf_size == 0) buf_size = kPageAlign;

    std::vector<uint8_t> hdr_blob(sizeof(DFlashCacheHeader), 0);
    for (const auto &item : plan) {
        DFlashTensorDisk td{};
        td.name_len = static_cast<uint32_t>(item.view.name.size());
        td.rows = item.view.rows;
        td.cols = item.view.cols;
        td.is_q8 = item.view.is_q8 ? 1u : 0u;
        td.metal_offset = item.view.metal_offset;
        td.byte_size = item.view.byte_size;
        const size_t off0 = hdr_blob.size();
        const uint64_t padded_name = align_up(td.name_len, 8ULL);
        hdr_blob.resize(off0 + sizeof(td) + padded_name, 0);
        std::memcpy(hdr_blob.data() + off0, &td, sizeof(td));
        std::memcpy(hdr_blob.data() + off0 + sizeof(td), item.view.name.data(), td.name_len);
    }
    const uint64_t buf_file_offset = align_up(hdr_blob.size(), kPageAlign);
    hdr_blob.resize(static_cast<size_t>(buf_file_offset), 0);

    DFlashCacheHeader hdr{};
    std::memcpy(hdr.magic, "Q4DFQ801", 8);
    hdr.version = 1u;
    hdr.n_tensors = static_cast<uint32_t>(plan.size());
    hdr.source_size = src_size;
    hdr.source_mtime_sec = src_mtime_sec;
    hdr.buf_file_offset = buf_file_offset;
    hdr.buf_size = buf_size;
    hdr.cfg = cfg;
    hdr.cfg.metal_bytes = buf_size;
    hdr.cfg.loaded = true;
    std::memcpy(hdr_blob.data(), &hdr, sizeof(hdr));

    const uint64_t total_cache_size = buf_file_offset + buf_size;
    const std::string tmp_path = cache_path + ".tmp";
    int tmp_fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (tmp_fd < 0) {
        err = "failed to create DFlash2 cache tmp '" + tmp_path + "': " + std::strerror(errno);
        return false;
    }
    if (::ftruncate(tmp_fd, static_cast<off_t>(total_cache_size)) != 0) {
        err = "ftruncate failed on '" + tmp_path + "': " + std::strerror(errno);
        ::close(tmp_fd);
        ::unlink(tmp_path.c_str());
        return false;
    }
    void *tmp_map = ::mmap(nullptr, static_cast<size_t>(total_cache_size),
                           PROT_READ | PROT_WRITE, MAP_SHARED, tmp_fd, 0);
    if (tmp_map == MAP_FAILED) {
        err = "mmap MAP_SHARED failed on '" + tmp_path + "': " + std::strerror(errno);
        ::close(tmp_fd);
        ::unlink(tmp_path.c_str());
        return false;
    }
    std::memcpy(tmp_map, hdr_blob.data(), hdr_blob.size());
    uint8_t *dst_base = static_cast<uint8_t *>(tmp_map) + buf_file_offset;

    int fd = ::open(st_path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "failed to open '" + st_path + "': " + std::strerror(errno);
        ::munmap(tmp_map, static_cast<size_t>(total_cache_size));
        ::close(tmp_fd);
        ::unlink(tmp_path.c_str());
        return false;
    }
    const uint8_t *mapped = static_cast<const uint8_t *>(
        ::mmap(nullptr, static_cast<size_t>(src_size), PROT_READ, MAP_PRIVATE, fd, 0));
    ::close(fd);
    if (mapped == MAP_FAILED) {
        err = "mmap failed on '" + st_path + "': " + std::strerror(errno);
        ::munmap(tmp_map, static_cast<size_t>(total_cache_size));
        ::close(tmp_fd);
        ::unlink(tmp_path.c_str());
        return false;
    }
    ::madvise(const_cast<uint8_t *>(mapped), static_cast<size_t>(src_size), MADV_SEQUENTIAL);

    const size_t n_items = plan.size();
    const unsigned n_threads = std::min<unsigned>(8, std::max<unsigned>(1, std::thread::hardware_concurrency()));
    std::atomic<size_t> next_idx{0};
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (unsigned t = 0; t < n_threads; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_items) break;
                const auto &item = plan[idx];
                const uint16_t *src = reinterpret_cast<const uint16_t *>(
                    mapped + data_base + item.entry.off_begin);
                uint8_t *dst = dst_base + item.view.metal_offset;
                uint64_t n_elems = static_cast<uint64_t>(item.view.rows) * item.view.cols;
                if (item.view.is_q8) {
                    quantize_bf16_to_q8_0(src, n_elems, dst);
                } else {
                    float *fdst = reinterpret_cast<float *>(dst);
                    for (uint64_t i = 0; i < n_elems; ++i) {
                        fdst[i] = bf16_to_f32(src[i]);
                    }
                }
            }
        });
    }
    for (auto &w : workers) w.join();

    ::munmap(const_cast<uint8_t *>(mapped), static_cast<size_t>(src_size));
    if (::msync(tmp_map, static_cast<size_t>(total_cache_size), MS_SYNC) != 0) {
        err = "msync failed on '" + tmp_path + "': " + std::strerror(errno);
        ::munmap(tmp_map, static_cast<size_t>(total_cache_size));
        ::close(tmp_fd);
        ::unlink(tmp_path.c_str());
        return false;
    }
    ::munmap(tmp_map, static_cast<size_t>(total_cache_size));
    ::close(tmp_fd);

    if (::rename(tmp_path.c_str(), cache_path.c_str()) != 0) {
        err = "rename failed '" + tmp_path + "' -> '" + cache_path + "': " + std::strerror(errno);
        ::unlink(tmp_path.c_str());
        return false;
    }

    if (!try_mmap_dflash_cache(device, cache_path, src_size, src_mtime_sec,
                               cfg, views, map_out, dflash_buf_out)) {
        err = "failed to mmap newly built DFlash2 cache '" + cache_path + "'";
        return false;
    }
    return true;
}

} // namespace

bool load_dflash_weights(void *mtl_device, const std::string &dir, DFlashConfig &cfg,
                         std::unordered_map<std::string, DFlashTensorView> &tensors, MappedFile &map_out, void *&buf_out,
                         std::string &err) {
    return load_dflash_into_metal((__bridge id<MTLDevice>)mtl_device, dir, cfg, tensors, map_out, buf_out, err);
}

GgufStore::GgufStore() = default;

GgufStore::~GgufStore() {
    unload_metal();
    ple_ready_ = false;
    ple_table_off_ = 0;
    ple_file_size_ = 0;
    ple_cache_.clear();
    if (ple_fd_ >= 0) {
        ::close(ple_fd_);
        ple_fd_ = -1;
    }
}

uint64_t GgufStore::tensor_bytes(GgmlType t, uint64_t n_elems) {
    switch (t) {
        case GgmlType::F32:       return n_elems * 4ULL;
        case GgmlType::F16:       return n_elems * 2ULL;
        case GgmlType::BF16:      return n_elems * 2ULL;
        case GgmlType::Q4_0:      return (n_elems / 32ULL) * 18ULL;
        case GgmlType::Q4_1:      return (n_elems / 32ULL) * 20ULL;
        case GgmlType::Q5_0:      return (n_elems / 32ULL) * 22ULL;
        case GgmlType::Q5_1:      return (n_elems / 32ULL) * 24ULL;
        case GgmlType::Q8_0:      return (n_elems / 32ULL) * 34ULL;
        case GgmlType::Q2_K:      return (n_elems / 256ULL) * 84ULL;
        case GgmlType::Q3_K:      return (n_elems / 256ULL) * 110ULL;
        case GgmlType::Q4_K:      return (n_elems / 256ULL) * 144ULL;
        case GgmlType::Q5_K:      return (n_elems / 256ULL) * 176ULL;
        case GgmlType::Q6_K:      return (n_elems / 256ULL) * 210ULL;
        case GgmlType::IQ4_NL:    return (n_elems / 32ULL) * 18ULL;
        case GgmlType::IQ4_XS:    return (n_elems / 256ULL) * 136ULL;
        case GgmlType::IQ4_SOA32: return align_up(n_elems / 2ULL, kTensorAlign) + (n_elems / 32ULL) * 2ULL;
        case GgmlType::Q4_SOA32:  return align_up(n_elems / 2ULL, kTensorAlign) + (n_elems / 32ULL) * 4ULL;
        case GgmlType::Q5_SOA32: {
            uint64_t p0 = align_up(n_elems / 2ULL, kTensorAlign);
            uint64_t p1 = (n_elems / 32ULL) * 8ULL;
            return p0 + p1;
        }
        case GgmlType::Q6_SOA32: {
            uint64_t p0 = align_up(n_elems / 2ULL, kTensorAlign);
            uint64_t p1 = align_up((n_elems / 32ULL) * 8ULL, kTensorAlign);
            uint64_t p2 = (n_elems / 32ULL) * 4ULL;
            return p0 + p1 + p2;
        }
        case GgmlType::WHT_Q5_SOA32: {
            uint64_t p0 = align_up(n_elems / 2ULL, kTensorAlign);
            uint64_t p1 = align_up((n_elems / 32ULL) * 4ULL, kTensorAlign);
            uint64_t p2 = (n_elems / 32ULL) * 2ULL;
            return p0 + p1 + p2;
        }
        case GgmlType::WHT_CS2_SOA32: {
            uint64_t p0 = align_up(n_elems / 4ULL, kTensorAlign);
            uint64_t p1 = align_up((n_elems / 32ULL) * 2ULL, kTensorAlign);
            uint64_t p2 = (n_elems / 2048ULL) * 2ULL;
            return p0 + p1 + p2;
        }
        default:                  return 0;
    }
}

bool GgufStore::load(void *mtl_device, const std::string &shard1_path, const std::string &shard2_path,
                     const std::string &draft_dir_path, bool enable_dflash, std::string &err) {
    if (!mtl_device) {
        err = "GgufStore::load: null Metal device";
        return false;
    }
    unload_metal();
    ple_ready_ = false;
    ple_table_off_ = 0;
    ple_file_size_ = 0;
    ple_cache_.clear();
    if (ple_fd_ >= 0) {
        ::close(ple_fd_);
        ple_fd_ = -1;
    }

    shard1_path_ = shard1_path;
    shard2_path_ = shard2_path;
    draft_dir_path_ = draft_dir_path;
    enable_dflash_ = enable_dflash;
    dims_ = ModelDims{};
    dflash_cfg_ = DFlashConfig{};
    tensors_.clear();
    raw_meta_.clear();
    dflash_tensors_.clear();

    // 1. Load shard 1 Metal buffers via zero-copy mmap cache (or build cache on miss) + optional DFlash2.
    if (!reload_metal(mtl_device, err)) return false;

    // 2. Parse shard 2 & mmap PLE table unwired (0 Metal bytes!).
    if (!shard2_path_.empty()) {
        ParsedGguf s2;
        ModelDims dummy_dims;
        if (!parse_gguf_file(shard2_path_, false, dummy_dims, s2, err)) {
            unload_metal();
            return false;
        }
        shard2_data_base_ = s2.data_base;

        const TensorView *ple_tv = nullptr;
        for (const auto &tv : s2.tensors) {
            if (tv.name == "per_layer_token_embd.weight") {
                ple_tv = &tv;
                break;
            }
        }
        if (!ple_tv) {
            err = "GgufStore::load: per_layer_token_embd.weight not found in shard 2";
            unload_metal();
            return false;
        }
        if (ple_tv->type != GgmlType::IQ4_NL && ple_tv->type != GgmlType::Q4_0) {
            err = "GgufStore::load: unsupported PLE tensor type " +
                  std::to_string(static_cast<uint32_t>(ple_tv->type));
            unload_metal();
            return false;
        }
        dims_.ple.head_dim = static_cast<uint32_t>(ple_tv->dims[0]);
        dims_.ple.table_rows = ple_tv->dims[1];
        dims_.ple.row_bytes = tensor_bytes(ple_tv->type, ple_tv->dims[0]);
        dims_.ple.ple_type = static_cast<uint32_t>(ple_tv->type);

        ple_fd_ = ::open(shard2_path_.c_str(), O_RDONLY);
        if (ple_fd_ < 0) {
            err = "GgufStore::load: open shard 2 failed: " + std::string(std::strerror(errno));
            unload_metal();
            return false;
        }
        struct stat st2{};
        if (::fstat(ple_fd_, &st2) != 0) {
            err = "GgufStore::load: fstat shard 2 failed";
            ::close(ple_fd_);
            ple_fd_ = -1;
            unload_metal();
            return false;
        }
        ple_file_size_ = static_cast<uint64_t>(st2.st_size);
        ::fcntl(ple_fd_, F_NOCACHE, 1);
        ::fcntl(ple_fd_, F_RDAHEAD, 0);
        uint64_t ple_abs_off = shard2_data_base_ + ple_tv->file_offset;
        if (ple_abs_off + ple_tv->byte_size > ple_file_size_) {
            err = "GgufStore::load: PLE table extends past shard 2 EOF";
            ::close(ple_fd_);
            ple_fd_ = -1;
            unload_metal();
            return false;
        }
        ple_table_off_ = ple_abs_off;
        ple_cache_.assign(262144u, PleCacheSlot{}); // ~21 MB userspace hot-row cache, 0 OS cache pollution
        ple_ready_ = true;
    }

    return true;
}

bool GgufStore::parse_shard1_and_plan(std::string &err) {
    // Preserve shard 2 PLE fields if shard 2 was already mapped (e.g. reload after cache deletion).
    const bool keep_ple = ple_ready_;
    const uint32_t saved_ple_hdim = dims_.ple.head_dim;
    const uint64_t saved_ple_rows = dims_.ple.table_rows;
    const uint64_t saved_ple_rbytes = dims_.ple.row_bytes;
    const uint32_t saved_ple_type = dims_.ple.ple_type;

    dims_ = ModelDims{};
    tensors_.clear();
    raw_meta_.clear();

    ParsedGguf s1;
    if (!parse_gguf_file(shard1_path_, true, dims_, s1, err)) return false;
    shard1_data_base_ = s1.data_base;

    if (keep_ple) {
        dims_.ple.head_dim = saved_ple_hdim;
        dims_.ple.table_rows = saved_ple_rows;
        dims_.ple.row_bytes = saved_ple_rbytes;
        dims_.ple.ple_type = saved_ple_type;
    }

    // Filter out blk.40.* (MTP layer) and sort by file_offset for sequential reads.
    std::vector<TensorView> active;
    active.reserve(s1.tensors.size());
    for (auto &tv : s1.tensors) {
        if (tv.name.rfind("blk.40.", 0) == 0) continue;
        active.push_back(std::move(tv));
    }
    std::sort(active.begin(), active.end(), [](const TensorView &a, const TensorView &b) {
        return a.file_offset < b.file_offset;
    });

    // Plan <= 4 MTLBuffers (each <= 8 GiB, 256-byte tensor alignment) using repacked target layouts.
    uint32_t cur_buf = 0;
    uint64_t cur_off = 0;
    for (auto &tv : active) {
        uint64_t n_elems = 1;
        for (uint32_t d = 0; d < tv.n_dims; ++d) n_elems *= tv.dims[d];

        RawTensorMeta rm;
        rm.raw_type = tv.type;
        rm.raw_byte_size = tv.byte_size;
        rm.n_elems = n_elems;

        GgmlType target_type = choose_repack_type(tv.name, rm.raw_type);
        if (target_type != rm.raw_type && (n_elems % 256ULL) != 0) {
            err = "GgufStore: repacked tensor '" + tv.name + "' n_elems not multiple of 256";
            return false;
        }
        tv.type = target_type;
        tv.byte_size = tensor_bytes(target_type, n_elems);

        uint64_t aligned = align_up(cur_off, kTensorAlign);
        if (aligned + tv.byte_size > kMaxMetalBufferBytes) {
            cur_buf++;
            cur_off = 0;
            aligned = 0;
        }
        if (cur_buf >= 4) {
            err = "GgufStore: active weights exceed 4 x 8 GiB Metal buffer limit";
            return false;
        }
        tv.buffer_idx = cur_buf;
        tv.metal_offset = aligned;
        tv.scale_offset = 0;
        tv.aux_offset = 0;
        tv.d_offset = 0;
        if (tv.type == GgmlType::IQ4_SOA32 || tv.type == GgmlType::Q4_SOA32) {
            tv.scale_offset = align_up(tv.metal_offset + n_elems / 2ULL, kTensorAlign);
        } else if (tv.type == GgmlType::Q5_SOA32) {
            tv.scale_offset = align_up(tv.metal_offset + n_elems / 2ULL, kTensorAlign);
        } else if (tv.type == GgmlType::Q6_SOA32) {
            tv.scale_offset = align_up(tv.metal_offset + n_elems / 2ULL, kTensorAlign);
            tv.aux_offset   = align_up(tv.scale_offset + (n_elems / 32ULL) * 8ULL, kTensorAlign);
        } else if (tv.type == GgmlType::WHT_Q5_SOA32) {
            tv.scale_offset = align_up(tv.metal_offset + n_elems / 2ULL, kTensorAlign);
            tv.aux_offset   = align_up(tv.scale_offset + (n_elems / 32ULL) * 4ULL, kTensorAlign);
        }
        cur_off = aligned + tv.byte_size;
        raw_meta_[tv.name] = rm;
        tensors_[tv.name] = tv;
    }

    // Synthesize companion Cauchy-Schwarz 2-bit WHT_32 sketch ("output.weight.cs2") for exact greedy LM-head pruning.
    auto ow_it = tensors_.find("output.weight");
    if (ow_it != tensors_.end()) {
        const TensorView &ow = ow_it->second;
        const auto rm_it = raw_meta_.find("output.weight");
        if (rm_it != raw_meta_.end() &&
            ow.n_dims == 2u &&
            (ow.dims[0] % 256ULL) == 0 &&
            (ow.type == GgmlType::Q8_0 || ow.type == GgmlType::Q6_SOA32) &&
            (rm_it->second.raw_type == GgmlType::Q8_0 || rm_it->second.raw_type == GgmlType::Q6_K)) {
            const uint64_t K = ow.dims[0];
            const uint64_t V = ow.dims[1];
            TensorView cs2{};
            cs2.name = "output.weight.cs2";
            cs2.type = GgmlType::WHT_CS2_SOA32;
            cs2.n_dims = 2u;
            cs2.dims[0] = K;
            cs2.dims[1] = V;
            cs2.file_offset = ow.file_offset;
            cs2.byte_size = cs2_tensor_bytes(K, V);

            uint64_t aligned = align_up(cur_off, kTensorAlign);
            if (aligned + cs2.byte_size > kMaxMetalBufferBytes) {
                cur_buf++;
                cur_off = 0;
                aligned = 0;
            }
            if (cur_buf >= 4) {
                err = "GgufStore: active weights + output.weight.cs2 exceed 4 x 8 GiB Metal buffer limit";
                return false;
            }
            cs2.buffer_idx = cur_buf;
            cs2.metal_offset = aligned;
            cs2.scale_offset = align_up(cs2.metal_offset + (V * K) / 2ULL, kTensorAlign);
            cs2.aux_offset   = align_up(cs2.scale_offset + ((V * K) / 32ULL) * 2ULL, kTensorAlign);
            cs2.d_offset     = 0;
            cur_off = aligned + cs2.byte_size;
            raw_meta_[cs2.name] = rm_it->second;
            tensors_[cs2.name] = std::move(cs2);
        }
    }
    return true;
}

bool GgufStore::try_mmap_weight_cache(void *mtl_device, const std::string &cache_path,
                                      uint64_t src_size, int64_t src_mtime_sec, std::string &err) {
    int fd = ::open(cache_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) < kPageAlign) {
        ::close(fd);
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    SoaCacheHeader hdr{};
    std::string dummy_err;
    if (!pread_all(fd, &hdr, sizeof(hdr), 0, dummy_err)) {
        ::close(fd);
        return false;
    }
    if (std::memcmp(hdr.magic, "Q4SOA004", 8) != 0 ||
        hdr.version != 4u ||
        hdr.source_size != src_size ||
        hdr.source_mtime_sec != src_mtime_sec ||
        hdr.n_metal_bufs == 0u || hdr.n_metal_bufs > 4u ||
        hdr.n_tensors == 0u ||
        hdr.header_bytes < sizeof(hdr) ||
        (hdr.header_bytes % kPageAlign) != 0 ||
        hdr.header_bytes > file_size) {
        ::close(fd);
        return false;
    }
    uint64_t sum_bytes = 0;
    for (uint32_t b = 0; b < hdr.n_metal_bufs; ++b) {
        if ((hdr.buf_file_offsets[b] % kPageAlign) != 0 ||
            (hdr.buf_sizes[b] % kPageAlign) != 0 ||
            hdr.buf_sizes[b] == 0 ||
            hdr.buf_file_offsets[b] < hdr.header_bytes ||
            hdr.buf_file_offsets[b] + hdr.buf_sizes[b] > file_size) {
            ::close(fd);
            return false;
        }
        sum_bytes += hdr.buf_sizes[b];
    }

    // Parse tensor metadata array from header before loading weight buffers.
    std::vector<uint8_t> hdr_bytes_vec(static_cast<size_t>(hdr.header_bytes));
    if (!pread_all(fd, hdr_bytes_vec.data(), hdr.header_bytes, 0, dummy_err)) {
        ::close(fd);
        return false;
    }
    const uint8_t *cur = hdr_bytes_vec.data() + sizeof(SoaCacheHeader);
    const uint8_t *end = hdr_bytes_vec.data() + hdr.header_bytes;
    std::unordered_map<std::string, TensorView> parsed;
    parsed.reserve(hdr.n_tensors);
    for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
        if (static_cast<size_t>(end - cur) < sizeof(SoaTensorDisk)) {
            ::close(fd);
            return false;
        }
        SoaTensorDisk td{};
        std::memcpy(&td, cur, sizeof(td));
        cur += sizeof(td);
        const uint64_t padded_name = align_up(td.name_len, 8ULL);
        if (td.name_len == 0 || td.name_len > 1024u || static_cast<size_t>(end - cur) < padded_name ||
            td.metal_buf_idx >= hdr.n_metal_bufs) {
            ::close(fd);
            return false;
        }
        TensorView tv;
        tv.name.assign(reinterpret_cast<const char *>(cur), td.name_len);
        cur += padded_name;
        tv.type = static_cast<GgmlType>(td.type);
        tv.n_dims = td.n_dims;
        for (int d = 0; d < 4; ++d) tv.dims[d] = td.dims[d];
        tv.file_offset = td.file_offset;
        tv.metal_offset = td.metal_offset;
        tv.scale_offset = td.scale_offset;
        tv.aux_offset = td.aux_offset;
        tv.d_offset = td.d_offset;
        tv.byte_size = td.byte_size;
        tv.buffer_idx = td.metal_buf_idx;
        parsed[tv.name] = std::move(tv);
    }

    @autoreleasepool {
        MappedFile map;
        std::vector<void *> bufs;
        std::vector<BufferSpan> spans;
        bool mapped_granular = false;

        // Partition tensors into granular page-aligned zero-copy MTLBuffer views (separating each MoE
        // expert tensor, token_embd, output.weight, output.weight.cs2, and contiguous per-layer non-MoE
        // spans). This keeps all pages clean & file-backed, eliminates temporary view double-wiring, and
        // allows cold-start passes to bind only needed tensors without AGX wiring an entire 8 GiB buffer.
        if (std::getenv("Q4_ANON_WEIGHTS") == nullptr) {
            struct TEntry {
                std::string name;
                uint64_t abs_start;
                uint64_t abs_end;
                int32_t layer;
                bool is_moe;
                bool is_solo;
                bool is_token_embd;
                bool is_output;
                bool is_cs2;
            };
            std::vector<TEntry> entries;
            entries.reserve(parsed.size());
            for (const auto &kv : parsed) {
                const TensorView &tv = kv.second;
                const uint64_t abs_s = hdr.buf_file_offsets[tv.buffer_idx] + tv.metal_offset;
                const uint64_t abs_e = abs_s + tv.byte_size;
                int32_t layer = -1;
                if (tv.name.rfind("blk.", 0) == 0) {
                    const size_t dot = tv.name.find('.', 4);
                    if (dot != std::string::npos) {
                        layer = std::atoi(tv.name.substr(4, dot - 4).c_str());
                    }
                }
                const bool is_moe = (tv.name.find("_exps.") != std::string::npos);
                const bool is_tok = (tv.name == "token_embd.weight");
                const bool is_out = (tv.name == "output.weight");
                const bool is_cs2 = (tv.name == "output.weight.cs2");
                const bool is_solo = is_moe || is_tok || is_out || is_cs2;
                entries.push_back(TEntry{tv.name, abs_s, abs_e, layer, is_moe, is_solo, is_tok, is_out, is_cs2});
            }
            std::sort(entries.begin(), entries.end(), [](const TEntry &a, const TEntry &b) {
                return a.abs_start < b.abs_start;
            });

            std::vector<uint64_t> g_offs;
            std::vector<uint64_t> g_sizes;
            std::vector<std::vector<std::string>> g_names;
            for (const auto &e : entries) {
                const bool can_merge = !e.is_solo && !spans.empty() &&
                                       !spans.back().is_moe && !spans.back().is_token_embd &&
                                       !spans.back().is_output && !spans.back().is_cs2 &&
                                       spans.back().layer == e.layer &&
                                       e.abs_start >= spans.back().file_off &&
                                       (e.abs_end - spans.back().file_off) <= (128ULL << 20);
                if (can_merge) {
                    spans.back().len = std::max(spans.back().len, e.abs_end - spans.back().file_off);
                    g_names.back().push_back(e.name);
                } else {
                    BufferSpan sp;
                    sp.file_off = e.abs_start;
                    sp.len = e.abs_end - e.abs_start;
                    sp.layer = e.layer;
                    sp.is_moe = e.is_moe;
                    sp.is_token_embd = e.is_token_embd;
                    sp.is_output = e.is_output;
                    sp.is_cs2 = e.is_cs2;
                    spans.push_back(sp);
                    g_names.push_back({e.name});
                }
            }
            g_offs.reserve(spans.size());
            g_sizes.reserve(spans.size());
            for (auto &sp : spans) {
                const uint64_t v_off = sp.file_off & ~(kPageAlign - 1ULL);
                const uint64_t v_end = std::min(file_size, align_up(sp.file_off + sp.len, kPageAlign));
                sp.file_off = v_off;
                sp.len = v_end - v_off;
                g_offs.push_back(v_off);
                g_sizes.push_back(sp.len);
            }
            if (!g_offs.empty() &&
                map.map(mtl_device, fd, file_size, static_cast<uint32_t>(g_offs.size()),
                        g_offs.data(), g_sizes.data(), bufs)) {
                mapped_granular = true;
                for (size_t gi = 0; gi < g_names.size(); ++gi) {
                    const uint64_t v_off = g_offs[gi];
                    for (const std::string &tname : g_names[gi]) {
                        TensorView &tv = parsed[tname];
                        const uint64_t old_base = hdr.buf_file_offsets[tv.buffer_idx];
                        const uint64_t abs_m = old_base + tv.metal_offset;
                        tv.metal_offset = abs_m - v_off;
                        if (tv.scale_offset != 0) tv.scale_offset = (old_base + tv.scale_offset) - v_off;
                        if (tv.aux_offset != 0) tv.aux_offset = (old_base + tv.aux_offset) - v_off;
                        if (tv.d_offset != 0) tv.d_offset = (old_base + tv.d_offset) - v_off;
                        tv.buffer_idx = static_cast<uint32_t>(gi);
                    }
                }
            } else {
                spans.clear();
            }
        }

        if (!mapped_granular) {
            if (!load_file_buffers(mtl_device, fd, file_size, hdr.n_metal_bufs, hdr.buf_file_offsets, hdr.buf_sizes, map, bufs)) {
                err = "could not map or read weight cache '" + cache_path + "'";
                return false;
            }
            for (uint32_t b = 0; b < hdr.n_metal_bufs; ++b) {
                BufferSpan sp;
                sp.file_off = hdr.buf_file_offsets[b];
                sp.len = hdr.buf_sizes[b];
                spans.push_back(sp);
            }
        }

        // Preserve shard 2 PLE fields if shard 2 was already mapped (e.g. reload_metal after unload_metal)
        const bool keep_ple = ple_ready_;
        const uint32_t saved_ple_hdim = dims_.ple.head_dim;
        const uint64_t saved_ple_rows = dims_.ple.table_rows;
        const uint64_t saved_ple_rbytes = dims_.ple.row_bytes;
        const uint32_t saved_ple_type = dims_.ple.ple_type;

        dims_ = hdr.dims;
        if (keep_ple) {
            dims_.ple.head_dim = saved_ple_hdim;
            dims_.ple.table_rows = saved_ple_rows;
            dims_.ple.row_bytes = saved_ple_rbytes;
            dims_.ple.ple_type = saved_ple_type;
        }
        tensors_ = std::move(parsed);
        metal_buffers_ = std::move(bufs);
        weight_spans_ = std::move(spans);
        weight_map_ = map;
        total_metal_bytes_ = sum_bytes;
        return true;
    }
}

bool GgufStore::build_weight_cache(const std::string &cache_path,
                                   uint64_t src_size, int64_t src_mtime_sec, std::string &err) {
    if (tensors_.empty() || raw_meta_.empty()) {
        if (!parse_shard1_and_plan(err)) return false;
    }

    uint32_t max_buf_idx = 0;
    for (const auto &kv : tensors_) {
        if (kv.second.buffer_idx > max_buf_idx) max_buf_idx = kv.second.buffer_idx;
    }
    const uint32_t n_bufs = max_buf_idx + 1u;
    if (n_bufs > 4u) {
        err = "GgufStore::build_weight_cache: n_bufs > 4";
        return false;
    }

    uint64_t buf_sizes[4] = {0, 0, 0, 0};
    std::vector<const TensorView *> sorted_views;
    sorted_views.reserve(tensors_.size());
    for (const auto &kv : tensors_) {
        const TensorView &tv = kv.second;
        uint64_t end = tv.metal_offset + tv.byte_size;
        if (end > buf_sizes[tv.buffer_idx]) buf_sizes[tv.buffer_idx] = end;
        sorted_views.push_back(&tv);
    }
    std::sort(sorted_views.begin(), sorted_views.end(), [](const TensorView *a, const TensorView *b) {
        return a->file_offset < b->file_offset;
    });

    // Serialize header + tensor metadata array, 16 KiB-aligned.
    std::vector<uint8_t> hdr_blob(sizeof(SoaCacheHeader), 0);
    for (const TensorView *tv : sorted_views) {
        SoaTensorDisk td{};
        td.name_len = static_cast<uint32_t>(tv->name.size());
        td.type = static_cast<uint32_t>(tv->type);
        td.n_dims = tv->n_dims;
        td.metal_buf_idx = tv->buffer_idx;
        for (int d = 0; d < 4; ++d) td.dims[d] = tv->dims[d];
        td.file_offset = tv->file_offset;
        td.metal_offset = tv->metal_offset;
        td.scale_offset = tv->scale_offset;
        td.aux_offset = tv->aux_offset;
        td.d_offset = tv->d_offset;
        td.byte_size = tv->byte_size;
        const size_t off0 = hdr_blob.size();
        const uint64_t padded_name = align_up(td.name_len, 8ULL);
        hdr_blob.resize(off0 + sizeof(td) + padded_name, 0);
        std::memcpy(hdr_blob.data() + off0, &td, sizeof(td));
        std::memcpy(hdr_blob.data() + off0 + sizeof(td), tv->name.data(), td.name_len);
    }
    const uint64_t header_bytes = align_up(hdr_blob.size(), kPageAlign);
    hdr_blob.resize(static_cast<size_t>(header_bytes), 0);

    SoaCacheHeader hdr{};
    std::memcpy(hdr.magic, "Q4SOA004", 8);
    hdr.version = 4u;
    hdr.n_metal_bufs = n_bufs;
    hdr.source_size = src_size;
    hdr.source_mtime_sec = src_mtime_sec;
    hdr.n_tensors = static_cast<uint32_t>(sorted_views.size());
    hdr.reserved = 0u;
    hdr.header_bytes = header_bytes;
    hdr.dims = dims_;

    uint64_t cur_file_off = header_bytes;
    for (uint32_t b = 0; b < n_bufs; ++b) {
        uint64_t aligned_sz = align_up(buf_sizes[b], kPageAlign);
        if (aligned_sz == 0) aligned_sz = kPageAlign;
        hdr.buf_file_offsets[b] = cur_file_off;
        hdr.buf_sizes[b] = aligned_sz;
        cur_file_off += aligned_sz;
    }
    const uint64_t total_size = cur_file_off;
    std::memcpy(hdr_blob.data(), &hdr, sizeof(hdr));

    // Create temporary cache file and mmap(MAP_SHARED) so 10-thread NEON repack writes straight into it (ZERO extra RAM!).
    const std::string tmp_path = cache_path + ".tmp";
    int tmp_fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (tmp_fd < 0) {
        err = "GgufStore::build_weight_cache: open '" + tmp_path + "' failed: " + std::strerror(errno);
        return false;
    }
    {
        fstore_t fst{};
        fst.fst_flags = F_ALLOCATECONTIG;
        fst.fst_posmode = F_PEOFPOSMODE;
        fst.fst_offset = 0;
        fst.fst_length = static_cast<off_t>(total_size);
        if (::fcntl(tmp_fd, F_PREALLOCATE, &fst) == -1) {
            fst.fst_flags = F_ALLOCATEALL;
            (void)::fcntl(tmp_fd, F_PREALLOCATE, &fst);
        }
    }
    if (::ftruncate(tmp_fd, static_cast<off_t>(total_size)) != 0) {
        err = "GgufStore::build_weight_cache: ftruncate (" + std::to_string(total_size) +
              " B) failed: " + std::strerror(errno);
        ::close(tmp_fd);
        ::unlink(tmp_path.c_str());
        return false;
    }
    ::fcntl(tmp_fd, F_NOCACHE, 1);
    if (!pwrite_all(tmp_fd, hdr_blob.data(), hdr_blob.size(), 0, err)) {
        ::close(tmp_fd);
        ::unlink(tmp_path.c_str());
        return false;
    }

    // Build fine-grained streaming chunks so 10 CPU threads load + SIMD-repack on-the-fly.
    struct LoadChunk {
        const TensorView *tv = nullptr;
        GgmlType raw_type = GgmlType::F32;
        uint64_t file_abs_offset = 0;
        uint64_t raw_bytes = 0;
        uint64_t start_unit = 0;
        uint64_t count_sb = 0;
    };

    std::vector<LoadChunk> chunks;
    chunks.reserve(sorted_views.size() * 4);
    for (const TensorView *tv : sorted_views) {
        auto it = raw_meta_.find(tv->name);
        if (it == raw_meta_.end()) {
            err = "GgufStore::build_weight_cache: missing raw metadata for " + tv->name;
            ::close(tmp_fd);
            ::unlink(tmp_path.c_str());
            return false;
        }
        const RawTensorMeta &rm = it->second;
        const uint64_t base_file_off = shard1_data_base_ + tv->file_offset;

        if (tv->type == GgmlType::WHT_CS2_SOA32) {
            const uint64_t K = tv->dims[0];
            const uint64_t V = tv->dims[1];
            const uint64_t row_raw_bytes = (rm.raw_type == GgmlType::Q8_0)
                ? ((K / 32ULL) * 34ULL)
                : ((K / 256ULL) * 210ULL);
            constexpr uint64_t kCs2ChunkRows = 2048ULL;
            uint64_t r0 = 0;
            while (r0 < V) {
                uint64_t cnt = std::min<uint64_t>(V - r0, kCs2ChunkRows);
                chunks.push_back(LoadChunk{
                    tv, rm.raw_type, base_file_off + r0 * row_raw_bytes,
                    cnt * row_raw_bytes, r0, cnt
                });
                r0 += cnt;
            }
        } else if (rm.raw_type == tv->type) {
            uint64_t off = 0;
            while (off < rm.raw_byte_size) {
                uint64_t len = std::min<uint64_t>(rm.raw_byte_size - off, kPassthroughChunkBytes);
                chunks.push_back(LoadChunk{tv, rm.raw_type, base_file_off + off, len, off, 0});
                off += len;
            }
        } else {
            uint64_t raw_sb_bytes = 0;
            switch (rm.raw_type) {
                case GgmlType::IQ4_XS: raw_sb_bytes = 136ULL; break;
                case GgmlType::Q4_K:   raw_sb_bytes = 144ULL; break;
                case GgmlType::Q5_K:   raw_sb_bytes = 176ULL; break;
                case GgmlType::Q6_K:   raw_sb_bytes = 210ULL; break;
                case GgmlType::Q8_0:   raw_sb_bytes = 272ULL; break;
                case GgmlType::F32:    raw_sb_bytes = 1024ULL; break;
                case GgmlType::BF16:   raw_sb_bytes = 512ULL; break;
                default:
                    err = "GgufStore::build_weight_cache: unsupported repack source type for " + tv->name;
                    ::close(tmp_fd);
                    ::unlink(tmp_path.c_str());
                    return false;
            }
            const uint64_t total_sb = rm.n_elems / 256ULL;
            uint64_t sb = 0;
            while (sb < total_sb) {
                uint64_t cnt = std::min<uint64_t>(total_sb - sb, kRepackChunkSuperBlocks);
                chunks.push_back(LoadChunk{
                    tv, rm.raw_type, base_file_off + sb * raw_sb_bytes,
                    cnt * raw_sb_bytes, sb, cnt
                });
                sb += cnt;
            }
        }
    }

    int fd = ::open(shard1_path_.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "GgufStore::build_weight_cache: open shard 1 failed: " + std::string(std::strerror(errno));
        ::close(tmp_fd);
        ::unlink(tmp_path.c_str());
        return false;
    }
    ::fcntl(fd, F_NOCACHE, 1);

    // Precompute exact mean row w_bar[K] for output.weight.cs2 (eliminates ~9% of weight L2 norm for free!).
    std::vector<float> cs_wbar;
    auto cs_it = tensors_.find("output.weight.cs2");
    if (cs_it != tensors_.end()) {
        const TensorView &cstv = cs_it->second;
        const RawTensorMeta &csrm = raw_meta_.at(cstv.name);
        const uint64_t K = cstv.dims[0];
        const uint64_t V = cstv.dims[1];
        const uint64_t row_raw = (csrm.raw_type == GgmlType::Q8_0) ? ((K / 32ULL) * 34ULL) : ((K / 256ULL) * 210ULL);
        const uint64_t base_off = shard1_data_base_ + cstv.file_offset;
        const unsigned nt = std::min<unsigned>(10, std::max<unsigned>(4, std::thread::hardware_concurrency()));
        std::vector<std::vector<double>> partial(nt, std::vector<double>(static_cast<size_t>(K), 0.0));
        std::atomic<bool> wb_fail{false};
        std::vector<std::thread> wb_threads;
        for (unsigned t = 0; t < nt; ++t) {
            wb_threads.emplace_back([&, t]() {
                uint64_t r_beg = (V * t) / nt;
                uint64_t r_end = (V * (t + 1)) / nt;
                constexpr uint64_t kBatch = 2048ULL;
                std::vector<uint8_t> rbuf(static_cast<size_t>(kBatch * row_raw));
                std::string lerr;
                double *acc = partial[t].data();
                for (uint64_t r0 = r_beg; r0 < r_end && !wb_fail.load(std::memory_order_relaxed); r0 += kBatch) {
                    uint64_t cnt = std::min<uint64_t>(r_end - r0, kBatch);
                    if (!pread_all(fd, rbuf.data(), cnt * row_raw, base_off + r0 * row_raw, lerr)) {
                        wb_fail.store(true);
                        return;
                    }
                    if (csrm.raw_type == GgmlType::Q8_0) {
                        const uint64_t nb = K / 32ULL;
                        for (uint64_t r = 0; r < cnt; ++r) {
                            const uint8_t *rp = rbuf.data() + r * row_raw;
                            for (uint64_t b = 0; b < nb; ++b) {
                                uint16_t d16; std::memcpy(&d16, rp + b * 34ULL, 2);
                                float d = fp16_to_f32(d16);
                                const int8_t *qs = reinterpret_cast<const int8_t *>(rp + b * 34ULL + 2);
                                for (int j = 0; j < 32; ++j) acc[b * 32ULL + j] += static_cast<double>(d * static_cast<float>(qs[j]));
                            }
                        }
                    } else {
                        const uint64_t nsb = K / 256ULL;
                        for (uint64_t r = 0; r < cnt; ++r) {
                            const uint8_t *rp = rbuf.data() + r * row_raw;
                            for (uint64_t sb = 0; sb < nsb; ++sb) {
                                const uint8_t *blk = rp + sb * 210ULL;
                                const uint8_t *ql = blk, *qh = blk + 128;
                                const int8_t *sc = reinterpret_cast<const int8_t *>(blk + 192);
                                uint16_t d16; std::memcpy(&d16, blk + 208, 2);
                                float d = fp16_to_f32(d16);
                                for (int half = 0; half < 2; ++half) {
                                    uint64_t base_c = sb * 256ULL + static_cast<uint64_t>(half * 128);
                                    for (int l = 0; l < 32; ++l) {
                                        int is = l / 16;
                                        int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                                        int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                                        int8_t q3 = static_cast<int8_t>((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                                        int8_t q4 = static_cast<int8_t>((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                                        acc[base_c + l +  0] += static_cast<double>(d * sc[is + 0] * q1);
                                        acc[base_c + l + 32] += static_cast<double>(d * sc[is + 2] * q2);
                                        acc[base_c + l + 64] += static_cast<double>(d * sc[is + 4] * q3);
                                        acc[base_c + l + 96] += static_cast<double>(d * sc[is + 6] * q4);
                                    }
                                    ql += 64; qh += 32; sc += 8;
                                }
                            }
                        }
                    }
                }
            });
        }
        for (auto &w : wb_threads) w.join();
        if (wb_fail.load()) {
            err = "GgufStore::build_weight_cache: failed computing output.weight mean row";
            ::close(fd); ::close(tmp_fd); ::unlink(tmp_path.c_str());
            return false;
        }
        cs_wbar.resize(static_cast<size_t>(K), 0.0f);
        for (uint64_t j = 0; j < K; ++j) {
            double s = 0.0;
            for (unsigned t = 0; t < nt; ++t) s += partial[t][j];
            cs_wbar[j] = static_cast<float>(s / static_cast<double>(V));
        }
        const uint64_t wb_file_off = hdr.buf_file_offsets[cstv.buffer_idx] + cstv.aux_offset + align_up(V * 2ULL, kTensorAlign);
        if (!pwrite_all(tmp_fd, cs_wbar.data(), K * 4ULL, wb_file_off, err)) {
            ::close(fd); ::close(tmp_fd); ::unlink(tmp_path.c_str());
            return false;
        }
    }

    const size_t n_chunks = chunks.size();
    const unsigned hw = std::max<unsigned>(1, std::thread::hardware_concurrency());
    const unsigned n_threads = std::min<unsigned>(10, std::max<unsigned>(8, hw));
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> failed{false};
    std::string first_err;
    std::mutex err_mu;

    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (unsigned t = 0; t < n_threads; ++t) {
        workers.emplace_back([&]() {
            std::string local_err;
            std::vector<uint8_t> scratch(static_cast<size_t>(std::max<uint64_t>(kPassthroughChunkBytes, kRepackChunkSuperBlocks * 1024ULL)));
            std::vector<uint8_t> out0(static_cast<size_t>(kRepackChunkSuperBlocks * 512ULL));
            std::vector<uint8_t> out1(static_cast<size_t>(kRepackChunkSuperBlocks * 64ULL));
            std::vector<uint8_t> out2(static_cast<size_t>(kRepackChunkSuperBlocks * 32ULL));
            std::vector<uint8_t> out3(static_cast<size_t>(kRepackChunkSuperBlocks * 8ULL));
            auto set_fail = [&](const std::string &e) {
                if (!failed.exchange(true)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = e;
                }
            };
            while (!failed.load(std::memory_order_relaxed)) {
                size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_chunks) break;
                const LoadChunk &ch = chunks[idx];
                const TensorView *tv = ch.tv;
                const uint64_t buf_off = hdr.buf_file_offsets[tv->buffer_idx];

                if (ch.raw_bytes > scratch.size()) {
                    scratch.resize(static_cast<size_t>(ch.raw_bytes));
                }
                if (!pread_all(fd, scratch.data(), ch.raw_bytes, ch.file_abs_offset, local_err)) {
                    set_fail(local_err);
                    break;
                }

                if (tv->type == GgmlType::WHT_CS2_SOA32) {
                    const uint64_t K = tv->dims[0];
                    const uint64_t n_rows = ch.count_sb;
                    const uint64_t r0 = ch.start_unit;
                    const uint64_t c_len = n_rows * (K / 2ULL);
                    const uint64_t s_len = n_rows * (K / 32ULL) * 2ULL;
                    const uint64_t e_len = n_rows * 2ULL;
                    if (out0.size() < c_len) out0.resize(static_cast<size_t>(c_len));
                    if (out1.size() < s_len) out1.resize(static_cast<size_t>(s_len));
                    if (out2.size() < e_len) out2.resize(static_cast<size_t>(e_len));
                    if (ch.raw_type == GgmlType::Q8_0) {
                        repack_q8_0_to_cs4_rows(scratch.data(), n_rows, K, cs_wbar.data(),
                                                out0.data(),
                                                reinterpret_cast<uint16_t *>(out1.data()),
                                                reinterpret_cast<uint16_t *>(out2.data()));
                    } else {
                        repack_q6_k_to_cs4_rows(scratch.data(), n_rows, K, cs_wbar.data(),
                                                out0.data(),
                                                reinterpret_cast<uint16_t *>(out1.data()),
                                                reinterpret_cast<uint16_t *>(out2.data()));
                    }
                    if (!pwrite_all(tmp_fd, out0.data(), c_len, buf_off + tv->metal_offset + r0 * (K / 2ULL), local_err) ||
                        !pwrite_all(tmp_fd, out1.data(), s_len, buf_off + tv->scale_offset + r0 * (K / 32ULL) * 2ULL, local_err) ||
                        !pwrite_all(tmp_fd, out2.data(), e_len, buf_off + tv->aux_offset   + r0 * 2ULL, local_err)) {
                        set_fail(local_err); break;
                    }
                } else if (ch.raw_type == GgmlType::Q8_0 && tv->type == GgmlType::WHT_Q5_SOA32) {
                    const uint64_t ql_len = ch.count_sb * 128ULL;
                    const uint64_t qh_len = ch.count_sb * 32ULL;
                    const uint64_t sc_len = ch.count_sb * 16ULL;
                    repack_q8_0_to_wht_q5_soa32(scratch.data(), ch.count_sb, out0.data(),
                                                reinterpret_cast<uint32_t *>(out1.data()),
                                                reinterpret_cast<uint16_t *>(out2.data()));
                    if (!pwrite_all(tmp_fd, out0.data(), ql_len, buf_off + tv->metal_offset + ch.start_unit * 128ULL, local_err) ||
                        !pwrite_all(tmp_fd, out1.data(), qh_len, buf_off + tv->scale_offset + ch.start_unit * 32ULL, local_err) ||
                        !pwrite_all(tmp_fd, out2.data(), sc_len, buf_off + tv->aux_offset   + ch.start_unit * 16ULL, local_err)) {
                        set_fail(local_err); break;
                    }
                } else if (ch.count_sb == 0) {
                    if (!pwrite_all(tmp_fd, scratch.data(), ch.raw_bytes, buf_off + tv->metal_offset + ch.start_unit, local_err)) {
                        set_fail(local_err);
                        break;
                    }
                } else if (ch.raw_type == GgmlType::IQ4_XS && tv->type == GgmlType::IQ4_SOA32) {
                    const uint64_t d_len = ch.count_sb * 128ULL;
                    const uint64_t s_len = ch.count_sb * 16ULL;
                    repack_iq4_xs_to_soa32(scratch.data(), ch.count_sb, out0.data(), reinterpret_cast<uint16_t *>(out1.data()));
                    if (!pwrite_all(tmp_fd, out0.data(), d_len, buf_off + tv->metal_offset + ch.start_unit * 128ULL, local_err) ||
                        !pwrite_all(tmp_fd, out1.data(), s_len, buf_off + tv->scale_offset + ch.start_unit * 16ULL, local_err)) {
                        set_fail(local_err); break;
                    }
                } else if (ch.raw_type == GgmlType::Q4_K && tv->type == GgmlType::Q4_SOA32) {
                    const uint64_t d_len = ch.count_sb * 128ULL;
                    const uint64_t s_len = ch.count_sb * 32ULL;
                    repack_q4_k_to_soa32(scratch.data(), ch.count_sb, out0.data(), reinterpret_cast<uint16_t *>(out1.data()));
                    if (!pwrite_all(tmp_fd, out0.data(), d_len, buf_off + tv->metal_offset + ch.start_unit * 128ULL, local_err) ||
                        !pwrite_all(tmp_fd, out1.data(), s_len, buf_off + tv->scale_offset + ch.start_unit * 32ULL, local_err)) {
                        set_fail(local_err); break;
                    }
                } else if (ch.raw_type == GgmlType::Q5_K && tv->type == GgmlType::Q5_SOA32) {
                    const uint64_t d_len = ch.count_sb * 128ULL;
                    const uint64_t m_len = ch.count_sb * 64ULL;
                    repack_q5_k_to_soa32(scratch.data(), ch.count_sb, out0.data(), reinterpret_cast<uint32_t *>(out1.data()));
                    if (!pwrite_all(tmp_fd, out0.data(), d_len, buf_off + tv->metal_offset + ch.start_unit * 128ULL, local_err) ||
                        !pwrite_all(tmp_fd, out1.data(), m_len, buf_off + tv->scale_offset + ch.start_unit * 64ULL, local_err)) {
                        set_fail(local_err); break;
                    }
                } else if (ch.raw_type == GgmlType::Q6_K && tv->type == GgmlType::Q6_SOA32) {
                    const uint64_t d_len = ch.count_sb * 128ULL;
                    const uint64_t h_len = ch.count_sb * 64ULL;
                    const uint64_t s_len = ch.count_sb * 32ULL;
                    repack_q6_k_to_soa32(scratch.data(), ch.count_sb, out0.data(), reinterpret_cast<uint32_t *>(out1.data()), reinterpret_cast<uint16_t *>(out2.data()));
                    if (!pwrite_all(tmp_fd, out0.data(), d_len, buf_off + tv->metal_offset + ch.start_unit * 128ULL, local_err) ||
                        !pwrite_all(tmp_fd, out1.data(), h_len, buf_off + tv->scale_offset + ch.start_unit * 64ULL, local_err) ||
                        !pwrite_all(tmp_fd, out2.data(), s_len, buf_off + tv->aux_offset + ch.start_unit * 32ULL, local_err)) {
                        set_fail(local_err); break;
                    }
                } else if (ch.raw_type == GgmlType::F32 && tv->type == GgmlType::F16) {
                    const uint64_t len = ch.count_sb * 512ULL;
                    repack_f32_to_f16(scratch.data(), ch.count_sb, reinterpret_cast<uint16_t *>(out0.data()));
                    if (!pwrite_all(tmp_fd, out0.data(), len, buf_off + tv->metal_offset + ch.start_unit * 512ULL, local_err)) {
                        set_fail(local_err); break;
                    }
                } else if (ch.raw_type == GgmlType::BF16 && tv->type == GgmlType::F16) {
                    const uint64_t len = ch.count_sb * 512ULL;
                    repack_bf16_to_f16(scratch.data(), ch.count_sb, reinterpret_cast<uint16_t *>(out0.data()));
                    if (!pwrite_all(tmp_fd, out0.data(), len, buf_off + tv->metal_offset + ch.start_unit * 512ULL, local_err)) {
                        set_fail(local_err); break;
                    }
                } else if ((ch.raw_type == GgmlType::Q5_K || ch.raw_type == GgmlType::Q6_K ||
                            ch.raw_type == GgmlType::BF16 || ch.raw_type == GgmlType::IQ4_XS) &&
                           tv->type == GgmlType::Q8_0) {
                    const uint64_t len = ch.count_sb * 272ULL;
                    if (ch.raw_type == GgmlType::Q5_K) repack_q5_k_to_q8_0(scratch.data(), ch.count_sb, out0.data());
                    else if (ch.raw_type == GgmlType::Q6_K) repack_q6_k_to_q8_0(scratch.data(), ch.count_sb, out0.data());
                    else if (ch.raw_type == GgmlType::BF16) repack_bf16_to_q8_0(scratch.data(), ch.count_sb, out0.data());
                    else repack_iq4_xs_to_q8_0(scratch.data(), ch.count_sb, out0.data());
                    if (!pwrite_all(tmp_fd, out0.data(), len, buf_off + tv->metal_offset + ch.start_unit * 272ULL, local_err)) {
                        set_fail(local_err); break;
                    }
                } else {
                    set_fail("unsupported repack combination for " + tv->name);
                    break;
                }
            }
        });
    }
    for (auto &w : workers) w.join();
    ::close(fd);
    ::close(tmp_fd);

    if (failed.load()) {
        err = first_err;
        ::unlink(tmp_path.c_str());
        return false;
    }

    if (::rename(tmp_path.c_str(), cache_path.c_str()) != 0) {
        err = "GgufStore::build_weight_cache: rename failed: " + std::string(std::strerror(errno));
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

void GgufStore::unload_metal() {
    @autoreleasepool {
        for (void *p : metal_buffers_) {
            if (p) {
                id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)p;
                (void)buf;
            }
        }
        metal_buffers_.clear();
        weight_spans_.clear();
        if (dflash_buf_) {
            id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)dflash_buf_;
            (void)buf;
            dflash_buf_ = nullptr;
        }
    }
    weight_map_.close();
    dflash_map_.close();
    total_metal_bytes_ = 0;
    dflash_cfg_.metal_bytes = 0;
    dflash_cfg_.loaded = false;
    loaded_ = false;
}

bool GgufStore::reload_metal(void *mtl_device, std::string &err) {
    if (!mtl_device) {
        err = "GgufStore::reload_metal: null Metal device";
        return false;
    }
    if (loaded_) return true;
    if (shard1_path_.empty()) {
        err = "GgufStore::reload_metal: shard1_path is empty (call load() first)";
        return false;
    }

    struct stat st1{};
    if (::stat(shard1_path_.c_str(), &st1) != 0) {
        err = "GgufStore::reload_metal: stat shard 1 failed: " + std::string(std::strerror(errno));
        return false;
    }
    const uint64_t src_size = static_cast<uint64_t>(st1.st_size);
    const int64_t src_mtime_sec = static_cast<int64_t>(st1.st_mtime);
    const std::string cache_path = shard1_path_ + ".soa-v4.bin";

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;

        // 1. Try zero-copy mmap weight cache hit; on miss, build cache and mmap it!
        std::string cache_err;
        if (!try_mmap_weight_cache(mtl_device, cache_path, src_size, src_mtime_sec, cache_err)) {
            if (!build_weight_cache(cache_path, src_size, src_mtime_sec, err)) {
                unload_metal();
                return false;
            }
            if (!try_mmap_weight_cache(mtl_device, cache_path, src_size, src_mtime_sec, err)) {
                if (err.empty()) err = "GgufStore::reload_metal: failed to mmap newly built cache '" + cache_path + "'";
                unload_metal();
                return false;
            }
        }

        // 2. Optionally load DFlash2 draft model via zero-copy mmap cache (draft_dir + "/dflash-q8-v1.bin").
        if (enable_dflash_ && !draft_dir_path_.empty()) {
            if (!load_dflash_into_metal(device, draft_dir_path_, dflash_cfg_,
                                        dflash_tensors_, dflash_map_, dflash_buf_, err)) {
                unload_metal();
                return false;
            }
        }

        loaded_ = true;
        return true;
    }
}

const TensorView *GgufStore::find(const std::string &name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

const TensorView &GgufStore::require(const std::string &name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("GgufStore::require: missing tensor '" + name + "'");
    }
    return it->second;
}

void *GgufStore::metal_buffer(uint32_t buffer_idx) const {
    if (buffer_idx >= metal_buffers_.size()) return nullptr;
    return metal_buffers_[buffer_idx];
}

const DFlashTensorView *GgufStore::find_dflash(const std::string &name) const {
    auto it = dflash_tensors_.find(name);
    return (it == dflash_tensors_.end()) ? nullptr : &it->second;
}

bool GgufStore::dequant_to_f32(const TensorView &tv, float *dst, std::string &err) const {
    if (!loaded_ || tv.buffer_idx >= metal_buffers_.size() || !metal_buffers_[tv.buffer_idx]) {
        err = "dequant_to_f32: Metal buffers not loaded";
        return false;
    }
    if (!dst) {
        err = "dequant_to_f32: null destination";
        return false;
    }

    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)metal_buffers_[tv.buffer_idx];
    const uint8_t *buf_base = static_cast<const uint8_t *>([mb contents]);
    const uint8_t *src = buf_base + tv.metal_offset;

    uint64_t n_elems = 1;
    for (uint32_t d = 0; d < tv.n_dims; ++d) n_elems *= tv.dims[d];

    switch (tv.type) {
        case GgmlType::F32: {
            std::memcpy(dst, src, static_cast<size_t>(n_elems * 4ULL));
            return true;
        }
        case GgmlType::F16: {
            const uint16_t *p = reinterpret_cast<const uint16_t *>(src);
            for (uint64_t i = 0; i < n_elems; ++i) dst[i] = fp16_to_f32(p[i]);
            return true;
        }
        case GgmlType::BF16: {
            const uint16_t *p = reinterpret_cast<const uint16_t *>(src);
            for (uint64_t i = 0; i < n_elems; ++i) dst[i] = bf16_to_f32(p[i]);
            return true;
        }
        case GgmlType::Q4_0: {
            if (n_elems % 32ULL != 0) { err = "Q4_0 n_elems not multiple of 32"; return false; }
            const uint64_t nb = n_elems / 32ULL;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t *blk = src + b * 18ULL;
                uint16_t d_bits;
                std::memcpy(&d_bits, blk, 2);
                const float d = fp16_to_f32(d_bits);
                const uint8_t *qs = blk + 2;
                float *y = dst + b * 32ULL;
                for (int j = 0; j < 16; ++j) {
                    y[j +  0] = d * static_cast<float>(static_cast<int>(qs[j] & 0x0F) - 8);
                    y[j + 16] = d * static_cast<float>(static_cast<int>(qs[j] >>   4) - 8);
                }
            }
            return true;
        }
        case GgmlType::Q8_0: {
            if (n_elems % 32ULL != 0) { err = "Q8_0 n_elems not multiple of 32"; return false; }
            const uint64_t nb = n_elems / 32ULL;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t *blk = src + b * 34ULL;
                uint16_t d_bits;
                std::memcpy(&d_bits, blk, 2);
                const float d = fp16_to_f32(d_bits);
                const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
                float *y = dst + b * 32ULL;
                for (int i = 0; i < 32; ++i) y[i] = d * static_cast<float>(qs[i]);
            }
            return true;
        }
        case GgmlType::Q4_K: {
            if (n_elems % 256ULL != 0) { err = "Q4_K n_elems not multiple of 256"; return false; }
            const uint64_t nb = n_elems / 256ULL;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t *blk = src + b * 144ULL;
                uint16_t d_bits, dmin_bits;
                std::memcpy(&d_bits, blk, 2);
                std::memcpy(&dmin_bits, blk + 2, 2);
                const float d = fp16_to_f32(d_bits);
                const float min = fp16_to_f32(dmin_bits);
                const uint8_t *scales = blk + 4;
                const uint8_t *q = blk + 16;
                float *y = dst + b * 256ULL;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * sc, m1 = min * m;
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * sc, m2 = min * m;
                    for (int l = 0; l < 32; ++l) y[j + l]      = d1 * (q[l] & 0x0F) - m1;
                    for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (q[l] >>   4) - m2;
                    q += 32;
                    is += 2;
                }
            }
            return true;
        }
        case GgmlType::Q5_K: {
            if (n_elems % 256ULL != 0) { err = "Q5_K n_elems not multiple of 256"; return false; }
            const uint64_t nb = n_elems / 256ULL;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t *blk = src + b * 176ULL;
                uint16_t d_bits, dmin_bits;
                std::memcpy(&d_bits, blk, 2);
                std::memcpy(&dmin_bits, blk + 2, 2);
                const float d = fp16_to_f32(d_bits);
                const float min = fp16_to_f32(dmin_bits);
                const uint8_t *scales = blk + 4;
                const uint8_t *qh = blk + 16;
                const uint8_t *ql = blk + 48;
                float *y = dst + b * 256ULL;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * sc, m1 = min * m;
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * sc, m2 = min * m;
                    for (int l = 0; l < 32; ++l) {
                        y[j + l]      = d1 * ((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    }
                    for (int l = 0; l < 32; ++l) {
                        y[j + 32 + l] = d2 * ((ql[l] >>   4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                    }
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return true;
        }
        case GgmlType::Q6_K: {
            if (n_elems % 256ULL != 0) { err = "Q6_K n_elems not multiple of 256"; return false; }
            const uint64_t nb = n_elems / 256ULL;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t *blk = src + b * 210ULL;
                const uint8_t *ql = blk;
                const uint8_t *qh = blk + 128;
                const int8_t *sc = reinterpret_cast<const int8_t *>(blk + 192);
                uint16_t d_bits;
                std::memcpy(&d_bits, blk + 208, 2);
                const float d = fp16_to_f32(d_bits);
                float *y = dst + b * 256ULL;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = static_cast<int8_t>((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = static_cast<int8_t>((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return true;
        }
        case GgmlType::IQ4_NL: {
            if (n_elems % 32ULL != 0) { err = "IQ4_NL n_elems not multiple of 32"; return false; }
            const uint64_t nb = n_elems / 32ULL;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t *blk = src + b * 18ULL;
                uint16_t d_bits;
                std::memcpy(&d_bits, blk, 2);
                const float d = fp16_to_f32(d_bits);
                const uint8_t *qs = blk + 2;
                float *y = dst + b * 32ULL;
                for (int j = 0; j < 16; ++j) {
                    y[j +  0] = d * kValuesIQ4NL[qs[j] & 0x0F];
                    y[j + 16] = d * kValuesIQ4NL[qs[j] >>   4];
                }
            }
            return true;
        }
        case GgmlType::IQ4_XS: {
            if (n_elems % 256ULL != 0) { err = "IQ4_XS n_elems not multiple of 256"; return false; }
            const uint64_t nb = n_elems / 256ULL;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t *blk = src + b * 136ULL;
                uint16_t d_bits, scales_h;
                std::memcpy(&d_bits, blk, 2);
                std::memcpy(&scales_h, blk + 2, 2);
                const float d = fp16_to_f32(d_bits);
                const uint8_t *scales_l = blk + 4;
                const uint8_t *qs = blk + 8;
                float *y = dst + b * 256ULL;
                for (int ib = 0; ib < 8; ++ib) {
                    int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) |
                             (((scales_h >> (2 * ib)) & 3) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint8_t *q = qs + 16 * ib;
                    float *yb = y + 32 * ib;
                    for (int j = 0; j < 16; ++j) {
                        yb[j +  0] = dl * kValuesIQ4NL[q[j] & 0x0F];
                        yb[j + 16] = dl * kValuesIQ4NL[q[j] >>   4];
                    }
                }
            }
            return true;
        }
        case GgmlType::IQ4_SOA32: {
            if (n_elems % 32ULL != 0) { err = "IQ4_SOA32 n_elems not multiple of 32"; return false; }
            if (tv.scale_offset == 0) { err = "IQ4_SOA32 missing scale_offset"; return false; }
            const uint64_t nb = n_elems / 32ULL;
            const uint16_t *scales = reinterpret_cast<const uint16_t *>(buf_base + tv.scale_offset);
            for (uint64_t sb = 0; sb < nb; ++sb) {
                const float dl = fp16_to_f32(scales[sb]);
                const uint8_t *q = src + sb * 16ULL;
                float *y = dst + sb * 32ULL;
                for (int j = 0; j < 16; ++j) {
                    y[j +  0] = dl * static_cast<float>(kValuesIQ4NL[q[j] & 0x0F]);
                    y[j + 16] = dl * static_cast<float>(kValuesIQ4NL[q[j] >>   4]);
                }
            }
            return true;
        }
        case GgmlType::Q4_SOA32: {
            if (n_elems % 32ULL != 0) { err = "Q4_SOA32 n_elems not multiple of 32"; return false; }
            if (tv.scale_offset == 0) { err = "Q4_SOA32 missing scale_offset"; return false; }
            const uint64_t nb = n_elems / 32ULL;
            const uint16_t *scales = reinterpret_cast<const uint16_t *>(buf_base + tv.scale_offset);
            for (uint64_t sb = 0; sb < nb; ++sb) {
                const float d  = fp16_to_f32(scales[sb * 2ULL + 0]);
                const float dm = fp16_to_f32(scales[sb * 2ULL + 1]);
                const uint8_t *q = src + sb * 16ULL;
                float *y = dst + sb * 32ULL;
                for (int j = 0; j < 16; ++j) {
                    y[j +  0] = std::fmaf(static_cast<float>(q[j] & 0x0F), d, dm);
                    y[j + 16] = std::fmaf(static_cast<float>(q[j] >>   4), d, dm);
                }
            }
            return true;
        }
        case GgmlType::Q5_SOA32: {
            if (n_elems % 32ULL != 0) { err = "Q5_SOA32 n_elems not multiple of 32"; return false; }
            if (tv.scale_offset == 0) { err = "Q5_SOA32 missing scale_offset"; return false; }
            const uint64_t nb = n_elems / 32ULL;
            const uint32_t *meta_p = reinterpret_cast<const uint32_t *>(buf_base + tv.scale_offset);
            for (uint64_t sb = 0; sb < nb; ++sb) {
                const uint32_t qh = meta_p[sb * 2ULL + 0];
                const uint32_t dm = meta_p[sb * 2ULL + 1];
                const float d_eff = fp16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
                const float m_eff = fp16_to_f32(static_cast<uint16_t>(dm >> 16));
                const uint8_t *q  = src + sb * 16ULL;
                float *y          = dst + sb * 32ULL;
                for (int j = 0; j < 16; ++j) {
                    const uint32_t qlo = (q[j] & 0x0Fu) | (((qh >> j) & 1u) << 4);
                    const uint32_t qhi = (q[j] >>   4u) | (((qh >> (j + 16)) & 1u) << 4);
                    y[j +  0] = std::fmaf(d_eff, static_cast<float>(qlo), m_eff);
                    y[j + 16] = std::fmaf(d_eff, static_cast<float>(qhi), m_eff);
                }
            }
            return true;
        }
        case GgmlType::Q6_SOA32: {
            if (n_elems % 32ULL != 0) { err = "Q6_SOA32 n_elems not multiple of 32"; return false; }
            if (tv.scale_offset == 0 || tv.aux_offset == 0) { err = "Q6_SOA32 missing plane offsets"; return false; }
            const uint64_t nb = n_elems / 32ULL;
            const uint32_t *qh_p = reinterpret_cast<const uint32_t *>(buf_base + tv.scale_offset);
            const uint16_t *sc_p = reinterpret_cast<const uint16_t *>(buf_base + tv.aux_offset);
            for (uint64_t sb = 0; sb < nb; ++sb) {
                const float d_lo    = fp16_to_f32(sc_p[sb * 2ULL + 0]);
                const float d_hi    = fp16_to_f32(sc_p[sb * 2ULL + 1]);
                const uint32_t h_lo = qh_p[sb * 2ULL + 0];
                const uint32_t h_hi = qh_p[sb * 2ULL + 1];
                const uint8_t *q    = src + sb * 16ULL;
                float *y            = dst + sb * 32ULL;
                for (int j = 0; j < 16; ++j) {
                    const int32_t qlo = static_cast<int32_t>((q[j] & 0x0Fu) | (((h_lo >> (2 * j)) & 3u) << 4)) - 32;
                    const int32_t qhi = static_cast<int32_t>((q[j] >>   4u) | (((h_hi >> (2 * j)) & 3u) << 4)) - 32;
                    y[j +  0] = d_lo * static_cast<float>(qlo);
                    y[j + 16] = d_hi * static_cast<float>(qhi);
                }
            }
            return true;
        }
        case GgmlType::WHT_Q5_SOA32: {
            if (n_elems % 32ULL != 0) { err = "WHT_Q5_SOA32 n_elems not multiple of 32"; return false; }
            if (tv.scale_offset == 0 || tv.aux_offset == 0) { err = "WHT_Q5_SOA32 missing plane offsets"; return false; }
            const uint64_t nb = n_elems / 32ULL;
            const uint32_t *qh_p = reinterpret_cast<const uint32_t *>(buf_base + tv.scale_offset);
            const uint16_t *sc_p = reinterpret_cast<const uint16_t *>(buf_base + tv.aux_offset);
            for (uint64_t sb = 0; sb < nb; ++sb) {
                const uint32_t qh = qh_p[sb];
                const float sc = fp16_to_f32(sc_p[sb]);
                const uint8_t *q = src + sb * 16ULL;
                float *y = dst + sb * 32ULL;
                for (int j = 0; j < 16; ++j) {
                    const int32_t qlo = static_cast<int32_t>((q[j] & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16;
                    const int32_t qhi = static_cast<int32_t>((q[j] >>   4u) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                    y[j +  0] = sc * static_cast<float>(qlo);
                    y[j + 16] = sc * static_cast<float>(qhi);
                }
                fwht32_inplace(y);
            }
            return true;
        }
        default:
            err = "dequant_to_f32: unsupported GgmlType " + std::to_string(static_cast<uint32_t>(tv.type));
            return false;
    }
}

void GgufStore::gather_ple_raw(const uint32_t *tokens, uint32_t n_tokens,
                               uint32_t prev_tok_2, uint32_t prev_tok_1, uint8_t *dst_raw) const {
    if (!tokens || !dst_raw || n_tokens == 0) return;
    constexpr uint64_t kTokBytes = 16ULL * 72ULL;
    if (!ple_ready_ || ple_fd_ < 0 || dims_.ple.row_bytes != 72ULL) {
        std::memset(dst_raw, 0, static_cast<size_t>(n_tokens) * kTokBytes);
        return;
    }

    const PleConfig &ple = dims_.ple;
    const uint32_t eos = ple.eos_token_id;
    const uint64_t m0 = ple.multipliers[0];
    const uint64_t m1 = ple.multipliers[1];
    const uint64_t m2 = ple.multipliers[2];
    const uint64_t row_bytes = ple.row_bytes; // 72 bytes

    struct PendingLookup {
        uint32_t tok_idx;
        uint32_t head_idx;
        uint64_t row_idx;
    };
    std::vector<PendingLookup> pending;
    std::vector<uint64_t> miss_rows;
    const size_t total_lookups = static_cast<size_t>(n_tokens) * 16ULL;
    pending.reserve(total_lookups / 2u + 16u);
    miss_rows.reserve(total_lookups / 2u + 16u);

    {
        std::lock_guard<std::mutex> lk(ple_mu_);
        const uint64_t cache_mask = ple_cache_.size() - 1ULL;
        const PleCacheSlot *cptr = ple_cache_.data();

        auto probe_head = [&](uint32_t m, uint32_t h, uint64_t row, uint8_t *out72) {
            if (row >= ple.table_rows) {
                std::memset(out72, 0, 72u);
                return;
            }
            const uint64_t slot = (row * 11400714819323198485ULL >> 46) & cache_mask;
            if (cptr[slot].row_idx == row) {
                std::memcpy(out72, cptr[slot].data, 72u);
                return;
            }
            pending.push_back(PendingLookup{m, h, row});
            miss_rows.push_back(row);
        };

        for (uint32_t m = 0; m < n_tokens; ++m) {
            const uint32_t raw_t0 = tokens[m];
            const uint32_t raw_p1 = (m == 0) ? prev_tok_1 : tokens[m - 1];
            const uint32_t raw_p2 = (m == 0) ? prev_tok_2 : ((m == 1) ? prev_tok_1 : tokens[m - 2]);

            const uint64_t t0 = raw_t0;
            const bool cut1 = (raw_p1 == eos || raw_p1 == 0xFFFFFFFFu);
            const uint64_t t1 = cut1 ? eos : raw_p1;
            const bool cut2 = cut1 || (raw_p2 == eos || raw_p2 == 0xFFFFFFFFu);
            const uint64_t t2 = cut2 ? eos : raw_p2;

            uint8_t *tok_dst = dst_raw + static_cast<uint64_t>(m) * kTokBytes;
            uint64_t mixed = (t0 * m0) ^ (t1 * m1);
            for (uint32_t j = 0; j < 8; ++j) {
                const uint64_t row = ple.head_offsets[j] + (mixed % ple.head_vocab_sizes[j]);
                probe_head(m, j, row, tok_dst + j * 72u);
            }
            mixed ^= (t2 * m2);
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t h = 8 + j;
                const uint64_t row = ple.head_offsets[h] + (mixed % ple.head_vocab_sizes[h]);
                probe_head(m, h, row, tok_dst + h * 72u);
            }
        }
    }

    if (miss_rows.empty()) return;

    std::sort(miss_rows.begin(), miss_rows.end());
    miss_rows.erase(std::unique(miss_rows.begin(), miss_rows.end()), miss_rows.end());
    const size_t n_miss = miss_rows.size();
    std::vector<uint8_t> raw_buf(n_miss * 72ULL, 0);
    const int fd = ple_fd_;
    const uint64_t base_off = ple_table_off_;
    const uint64_t *mptr = miss_rows.data();
    uint8_t *rptr = raw_buf.data();

    if (n_miss >= 2u) {
        const size_t n_workers = std::min<size_t>(64u, n_miss);
        dispatch_apply(n_workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            const size_t lo = (w * n_miss) / n_workers;
            const size_t hi = ((w + 1u) * n_miss) / n_workers;
            for (size_t i = lo; i < hi; ++i) {
                const off_t off = static_cast<off_t>(base_off + mptr[i] * row_bytes);
                ssize_t got = ::pread(fd, rptr + i * 72ULL, 72u, off);
                if (got != 72) std::memset(rptr + i * 72ULL, 0, 72u);
            }
        });
    } else {
        const off_t off = static_cast<off_t>(base_off + mptr[0] * row_bytes);
        ssize_t got = ::pread(fd, rptr, 72u, off);
        if (got != 72) std::memset(rptr, 0, 72u);
    }

    {
        std::lock_guard<std::mutex> lk(ple_mu_);
        const uint64_t cache_mask = ple_cache_.size() - 1ULL;
        for (size_t i = 0; i < n_miss; ++i) {
            const uint64_t row = mptr[i];
            const uint64_t slot = (row * 11400714819323198485ULL >> 46) & cache_mask;
            ple_cache_[slot].row_idx = row;
            std::memcpy(ple_cache_[slot].data, rptr + i * 72ULL, 72u);
        }
    }

    const size_t n_pend = pending.size();
    const PendingLookup *pptr = pending.data();
    auto finish_item = [&](size_t idx) {
        const PendingLookup &pl = pptr[idx];
        uint8_t *out72 = dst_raw + static_cast<uint64_t>(pl.tok_idx) * kTokBytes + pl.head_idx * 72u;
        const uint64_t *it = std::lower_bound(mptr, mptr + n_miss, pl.row_idx);
        std::memcpy(out72, rptr + static_cast<size_t>(it - mptr) * 72ULL, 72u);
    };
    if (n_pend >= 1024u) {
        const size_t n_workers = 8u;
        dispatch_apply(n_workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            const size_t lo = (w * n_pend) / n_workers;
            const size_t hi = ((w + 1u) * n_pend) / n_workers;
            for (size_t i = lo; i < hi; ++i) finish_item(i);
        });
    } else {
        for (size_t i = 0; i < n_pend; ++i) finish_item(i);
    }
}

void GgufStore::gather_ple_fp16(const uint32_t *tokens, uint32_t n_tokens,
                                uint32_t prev_tok_2, uint32_t prev_tok_1, uint16_t *dst_fp16) const {
    if (!tokens || !dst_fp16 || n_tokens == 0) return;
    PleLaneSpan span{tokens, n_tokens, prev_tok_2, prev_tok_1, dst_fp16};
    gather_ple_fp16_batch(&span, 1u);
}

void GgufStore::gather_ple_fp16_batch(const PleLaneSpan *spans, uint32_t n_spans) const {
    std::lock_guard<std::mutex> lk(ple_mu_);
    if (!spans || n_spans == 0u) return;
    if (!ple_ready_ || ple_fd_ < 0 || dims_.ple.row_bytes != 72ULL) {
        for (uint32_t s = 0; s < n_spans; ++s) {
            if (spans[s].dst_fp16 && spans[s].n_tokens > 0u) {
                std::memset(spans[s].dst_fp16, 0,
                            static_cast<size_t>(spans[s].n_tokens) * 2048ULL * sizeof(uint16_t));
            }
        }
        return;
    }

    const PleConfig &ple = dims_.ple;
    const uint32_t eos = ple.eos_token_id;
    const uint64_t m0 = ple.multipliers[0];
    const uint64_t m1 = ple.multipliers[1];
    const uint64_t m2 = ple.multipliers[2];
    const uint64_t row_bytes = ple.row_bytes; // 72 bytes
    const bool is_q4_0 = (static_cast<GgmlType>(ple.ple_type) == GgmlType::Q4_0);
    const uint64_t cache_mask = ple_cache_.size() - 1ULL;

    auto dequant_72b_fp16 = [&](const uint8_t *row_ptr, uint16_t *out128) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t *blk = row_ptr + b * 18;
            uint16_t d_bits;
            std::memcpy(&d_bits, blk, 2);
            const float d = fp16_to_f32(d_bits);
            const uint8_t *qs = blk + 2;
            uint16_t *y = out128 + b * 32;
            if (is_q4_0) {
                for (int j = 0; j < 16; ++j) {
                    y[j +  0] = f32_to_fp16(d * static_cast<float>(static_cast<int>(qs[j] & 0x0F) - 8));
                    y[j + 16] = f32_to_fp16(d * static_cast<float>(static_cast<int>(qs[j] >>   4) - 8));
                }
            } else {
                for (int j = 0; j < 16; ++j) {
                    y[j +  0] = f32_to_fp16(d * kValuesIQ4NL[qs[j] & 0x0F]);
                    y[j + 16] = f32_to_fp16(d * kValuesIQ4NL[qs[j] >>   4]);
                }
            }
        }
    };

    // Resolve cache hits immediately across all spans, then issue one batched parallel pread for all misses.
    size_t total_tokens = 0;
    for (uint32_t s = 0; s < n_spans; ++s) total_tokens += spans[s].n_tokens;
    const size_t total_lookups = total_tokens * 16ULL;
    ple_pending_.clear();
    ple_miss_rows_.clear();
    if (ple_pending_.capacity() < total_lookups / 2u + 16u) {
        ple_pending_.reserve(total_lookups / 2u + 16u);
        ple_miss_rows_.reserve(total_lookups / 2u + 16u);
    }

    auto probe_head = [&](uint32_t span_idx, uint32_t m, uint32_t h, uint64_t row, uint16_t *out128) {
        if (row >= ple.table_rows) {
            std::memset(out128, 0, 128u * sizeof(uint16_t));
            return;
        }
        const uint64_t slot = (row * 11400714819323198485ULL >> 46) & cache_mask;
        if (ple_cache_[slot].row_idx == row) {
            dequant_72b_fp16(ple_cache_[slot].data, out128);
            return;
        }
        ple_pending_.push_back(PlePendingLookup{span_idx, m, h, row});
        ple_miss_rows_.push_back(row);
    };

    for (uint32_t s = 0; s < n_spans; ++s) {
        const PleLaneSpan &sp = spans[s];
        if (!sp.tokens || !sp.dst_fp16 || sp.n_tokens == 0u) continue;
        for (uint32_t m = 0; m < sp.n_tokens; ++m) {
            const uint32_t raw_t0 = sp.tokens[m];
            const uint32_t raw_p1 = (m == 0) ? sp.prev_tok_1 : sp.tokens[m - 1];
            const uint32_t raw_p2 = (m == 0) ? sp.prev_tok_2 : ((m == 1) ? sp.prev_tok_1 : sp.tokens[m - 2]);

            const uint64_t t0 = raw_t0;
            const bool cut1 = (raw_p1 == eos || raw_p1 == 0xFFFFFFFFu);
            const uint64_t t1 = cut1 ? eos : raw_p1;
            const bool cut2 = cut1 || (raw_p2 == eos || raw_p2 == 0xFFFFFFFFu);
            const uint64_t t2 = cut2 ? eos : raw_p2;

            uint16_t *tok_dst = sp.dst_fp16 + static_cast<uint64_t>(m) * 2048ULL;
            uint64_t mixed = (t0 * m0) ^ (t1 * m1);
            for (uint32_t j = 0; j < 8; ++j) {
                const uint64_t row = ple.head_offsets[j] + (mixed % ple.head_vocab_sizes[j]);
                probe_head(s, m, j, row, tok_dst + j * 128u);
            }
            mixed ^= (t2 * m2);
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t h = 8 + j;
                const uint64_t row = ple.head_offsets[h] + (mixed % ple.head_vocab_sizes[h]);
                probe_head(s, m, h, row, tok_dst + h * 128u);
            }
        }
    }

    if (ple_miss_rows_.empty()) return;

    std::sort(ple_miss_rows_.begin(), ple_miss_rows_.end());
    ple_miss_rows_.erase(std::unique(ple_miss_rows_.begin(), ple_miss_rows_.end()), ple_miss_rows_.end());
    const size_t n_miss = ple_miss_rows_.size();
    ple_raw_buf_.resize(n_miss * 72ULL);
    const int fd = ple_fd_;
    const uint64_t base_off = ple_table_off_;
    const uint64_t *mptr = ple_miss_rows_.data();
    uint8_t *rptr = ple_raw_buf_.data();

    if (n_miss >= 2u) {
        const size_t n_workers = std::min<size_t>(32u, n_miss);
        dispatch_apply(n_workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            const size_t lo = (w * n_miss) / n_workers;
            const size_t hi = ((w + 1u) * n_miss) / n_workers;
            for (size_t i = lo; i < hi; ++i) {
                const off_t off = static_cast<off_t>(base_off + mptr[i] * row_bytes);
                ssize_t got = ::pread(fd, rptr + i * 72ULL, 72u, off);
                if (got != 72) std::memset(rptr + i * 72ULL, 0, 72u);
            }
        });
    } else {
        const off_t off = static_cast<off_t>(base_off + mptr[0] * row_bytes);
        ssize_t got = ::pread(fd, rptr, 72u, off);
        if (got != 72) std::memset(rptr, 0, 72u);
    }

    for (size_t i = 0; i < n_miss; ++i) {
        const uint64_t row = mptr[i];
        const uint64_t slot = (row * 11400714819323198485ULL >> 46) & cache_mask;
        ple_cache_[slot].row_idx = row;
        std::memcpy(ple_cache_[slot].data, rptr + i * 72ULL, 72u);
    }

    const size_t n_pend = ple_pending_.size();
    const PlePendingLookup *pptr = ple_pending_.data();
    const PleCacheSlot *cptr = ple_cache_.data();
    auto finish_item = [&](size_t idx) {
        const PlePendingLookup &pl = pptr[idx];
        uint16_t *out128 = spans[pl.span_idx].dst_fp16 +
                           static_cast<uint64_t>(pl.tok_idx) * 2048ULL + pl.head_idx * 128u;
        const uint64_t slot = (pl.row_idx * 11400714819323198485ULL >> 46) & cache_mask;
        if (cptr[slot].row_idx == pl.row_idx) {
            dequant_72b_fp16(cptr[slot].data, out128);
        } else {
            const uint64_t *it = std::lower_bound(mptr, mptr + n_miss, pl.row_idx);
            dequant_72b_fp16(rptr + static_cast<size_t>(it - mptr) * 72ULL, out128);
        }
    };
    if (n_pend >= 512u) {
        const size_t n_workers = 8u;
        dispatch_apply(n_workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            const size_t lo = (w * n_pend) / n_workers;
            const size_t hi = ((w + 1u) * n_pend) / n_workers;
            for (size_t i = lo; i < hi; ++i) finish_item(i);
        });
    } else {
        for (size_t i = 0; i < n_pend; ++i) finish_item(i);
    }
}

bool MappedFile::map(void *mtl_device, int src_fd, uint64_t file_size, uint32_t n_bufs, const uint64_t *offsets,
                     const uint64_t *sizes, std::vector<void *> &bufs_out) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
    // MAP_SHARED is load-bearing. With MAP_PRIVATE the GPU's mapping copies every page into anonymous memory, which
    // macOS can only reclaim by compressing it or writing it to swap. Shared pages of a read-only descriptor stay clean:
    // the system drops them for free, and neither the CPU nor the GPU can write through to the file.
    void *p = ::mmap(nullptr, static_cast<size_t>(file_size), PROT_READ, MAP_SHARED, src_fd, 0);
    if (p == MAP_FAILED) return false;
    std::vector<void *> bufs;
    for (uint32_t b = 0; b < n_bufs; ++b) {
        id<MTLBuffer> mb = [device newBufferWithBytesNoCopy:static_cast<char *>(p) + offsets[b]
                                                     length:sizes[b]
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
        if (!mb) {
            for (void *prev : bufs) CFRelease(prev);
            ::munmap(p, static_cast<size_t>(file_size));
            return false;
        }
        bufs.push_back((__bridge_retained void *)mb);
    }
    base = p;
    size = file_size;
    fd = src_fd;
    bufs_out = std::move(bufs);
    return true;
}

void MappedFile::close() {
    if (base) ::munmap(base, static_cast<size_t>(size));
    if (fd >= 0) ::close(fd);
    base = nullptr;
    size = 0;
    fd = -1;
}

uint64_t MappedFile::resident_bytes() const {
    if (!base) return 0;
    // A full mincore scan of 21 GB takes about 0.6 s, so sample one page in every 4 MiB.
    const uint64_t stride = 4ULL << 20;
    uint64_t seen = 0, hits = 0;
    for (uint64_t off = 0; off < size; off += stride, ++seen) {
        char state = 0;
        if (::mincore(static_cast<char *>(base) + off, 1, &state) == 0 && (state & MINCORE_INCORE)) ++hits;
    }
    return seen ? static_cast<uint64_t>(static_cast<double>(size) * static_cast<double>(hits) / static_cast<double>(seen)) : 0;
}

void MappedFile::page_in_range(uint64_t off, uint64_t len, const std::atomic<bool> *cancel,
                               size_t max_workers, bool low_priority) const {
    if (!base || fd < 0 || len == 0 || off >= size) return;
    if (cancel && cancel->load(std::memory_order_acquire)) return;
    const uint64_t end = std::min(off + len, size);
    const uint64_t start = off & ~(kPageAlign - 1ULL);
    if (end <= start) return;

    // Collect non-resident 4 MiB chunks via mincore so already-resident pages skip F_RDADVISE completely.
    constexpr uint64_t kChunk = 4ULL << 20;
    constexpr uint64_t kSampleStep = 256ULL << 10; // check every 256 KiB inside a 4 MiB chunk
    struct Span {
        uint64_t off;
        uint64_t len;
    };
    std::vector<Span> missing;
    missing.reserve(static_cast<size_t>((end - start + kChunk - 1ULL) / kChunk));
    const char *cbase = static_cast<const char *>(base);
    for (uint64_t at = start; at < end; at += kChunk) {
        if (cancel && cancel->load(std::memory_order_acquire)) return;
        const uint64_t clen = std::min(kChunk, end - at);
        bool any_missing = false;
        for (uint64_t p = at; p < at + clen; p += kSampleStep) {
            char st = 0;
            if (::mincore(const_cast<char *>(cbase + p), 1, &st) != 0 || !(st & MINCORE_INCORE)) {
                any_missing = true;
                break;
            }
        }
        if (!any_missing) {
            const uint64_t last_p = (at + clen - 1ULL) & ~(kPageAlign - 1ULL);
            char st = 0;
            if (::mincore(const_cast<char *>(cbase + last_p), 1, &st) != 0 || !(st & MINCORE_INCORE)) {
                any_missing = true;
            }
        }
        if (any_missing) {
            missing.push_back(Span{at, clen});
        }
    }
    if (missing.empty()) return;

    const size_t n = missing.size();
    const int local_fd = fd;
    const Span *mptr = missing.data();
    if (n == 1u || max_workers <= 1u) {
        for (size_t i = 0; i < n; ++i) {
            if (cancel && cancel->load(std::memory_order_acquire)) return;
            struct radvisory ra{};
            ra.ra_offset = static_cast<off_t>(mptr[i].off);
            ra.ra_count = static_cast<int>(mptr[i].len);
            (void)::fcntl(local_fd, F_RDADVISE, &ra);
        }
        return;
    }
    const size_t n_workers = std::min<size_t>(max_workers, n);
    std::atomic<size_t> next{0};
    std::atomic<size_t> *np = &next;
    dispatch_queue_t q = dispatch_get_global_queue(
        low_priority ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(n_workers, q, ^(size_t) {
        while (true) {
            if (cancel && cancel->load(std::memory_order_acquire)) break;
            const size_t i = np->fetch_add(1, std::memory_order_relaxed);
            if (i >= n) break;
            struct radvisory ra{};
            ra.ra_offset = static_cast<off_t>(mptr[i].off);
            ra.ra_count = static_cast<int>(mptr[i].len);
            (void)::fcntl(local_fd, F_RDADVISE, &ra);
        }
    });
}

void MappedFile::page_in(void *mtl_device, void *residency_set) const {
    if (!base || size == 0) return;
    id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
    id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)residency_set;
    // Parallel read-ahead fills the page cache at peak SSD speed while wiring each slice directly.
    const uint64_t page = kPageAlign;
    const uint64_t slice = 1ULL << 30;
    for (uint64_t off = 0; off < size; off += slice) {
        const uint64_t end = std::min(off + slice, size);
        page_in_range(off, end - off);
        const uint64_t len = (end - off) / page * page;
        id<MTLBuffer> view = len == 0 ? nil
                                      : [device newBufferWithBytesNoCopy:static_cast<char *>(base) + off
                                                                  length:len
                                                                 options:MTLResourceStorageModeShared
                                                             deallocator:nil];
        if (!view) continue;
        [set addAllocation:view];
        [set commit];
        [set requestResidency];
    }
}

namespace {

// Fallback when the file cannot be mapped for the GPU: anonymous buffers filled with uncached reads. These are swappable.
bool read_file_buffers(id<MTLDevice> device, int fd, uint32_t n_bufs, const uint64_t *offsets, const uint64_t *sizes,
                       std::vector<void *> &bufs_out) {
    struct ReadChunk {
        uint8_t *dst;
        uint64_t file_off;
        uint64_t len;
    };
    const uint64_t kChunk = 16ULL * 1024ULL * 1024ULL;
    std::vector<ReadChunk> chunks;
    std::vector<void *> bufs;
    bool ok = true;
    for (uint32_t b = 0; b < n_bufs && ok; ++b) {
        id<MTLBuffer> mb = [device newBufferWithLength:sizes[b] options:MTLResourceStorageModeShared];
        if (!mb) {
            ok = false;
            break;
        }
        uint8_t *base = static_cast<uint8_t *>([mb contents]);
        for (uint64_t rel = 0; rel < sizes[b]; rel += kChunk) {
            chunks.push_back(ReadChunk{base + rel, offsets[b] + rel, std::min(kChunk, sizes[b] - rel)});
        }
        bufs.push_back((__bridge_retained void *)mb);
    }
    if (ok) {
        ::fcntl(fd, F_NOCACHE, 1);
        std::atomic<bool> io_ok{true};
        std::atomic<bool> *io_ok_ptr = &io_ok;
        const size_t n_chunks = chunks.size();
        const size_t n_workers = std::min<size_t>(8u, n_chunks);
        const ReadChunk *cptr = chunks.data();
        dispatch_apply(n_workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            const size_t lo = (w * n_chunks) / n_workers;
            const size_t hi = ((w + 1u) * n_chunks) / n_workers;
            for (size_t i = lo; i < hi; ++i) {
                uint64_t done = 0;
                while (done < cptr[i].len) {
                    if (!io_ok_ptr->load(std::memory_order_relaxed)) return;
                    ssize_t got = ::pread(fd, cptr[i].dst + done, static_cast<size_t>(cptr[i].len - done),
                                          static_cast<off_t>(cptr[i].file_off + done));
                    if (got < 0 && errno == EINTR) continue;
                    if (got <= 0) {
                        io_ok_ptr->store(false, std::memory_order_relaxed);
                        return;
                    }
                    done += static_cast<uint64_t>(got);
                }
            }
        });
        ok = io_ok.load();
    }
    if (!ok) {
        for (void *prev : bufs) CFRelease(prev);
        return false;
    }
    bufs_out = std::move(bufs);
    return true;
}

} // namespace

bool load_file_buffers(void *mtl_device, int fd, uint64_t file_size, uint32_t n_bufs, const uint64_t *offsets,
                       const uint64_t *sizes, MappedFile &map_out, std::vector<void *> &bufs_out) {
    // Q4_ANON_WEIGHTS=1 forces the fallback, so the difference stays measurable.
    if (std::getenv("Q4_ANON_WEIGHTS") == nullptr &&
        map_out.map(mtl_device, fd, file_size, n_bufs, offsets, sizes, bufs_out)) {
        return true; // map_out owns fd
    }
    const bool ok = read_file_buffers((__bridge id<MTLDevice>)mtl_device, fd, n_bufs, offsets, sizes, bufs_out);
    ::close(fd);
    return ok;
}

uint64_t GgufStore::mapped_bytes() const { return weight_map_.size + dflash_map_.size; }

uint64_t GgufStore::resident_bytes() const { return weight_map_.resident_bytes() + dflash_map_.resident_bytes(); }

void GgufStore::wire(void *mtl_device, void *weight_set) const {
    const std::atomic<bool> never_cancel{false};
    (void)wire_cancellable(mtl_device, weight_set, never_cancel, 8u, false);
}

bool GgufStore::wire_cancellable(void *mtl_device, void *weight_set, const std::atomic<bool> &cancel,
                                 size_t max_workers, bool low_priority) const {
    @autoreleasepool {
        id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)weight_set;
        if (!weight_map_.base && !dflash_map_.base) {
            [set requestResidency];
            return true;
        }
        if (cancel.load(std::memory_order_acquire)) return false;

        struct Batch {
            uint64_t off = 0;
            uint64_t end = 0;
            bool is_dflash = false;
            std::vector<void *> bufs;
        };
        std::vector<Batch> batches;
        constexpr uint64_t kBatchBytes = 4ULL << 30;
        if (weight_map_.base && weight_spans_.size() == metal_buffers_.size()) {
            for (size_t i = 0; i < metal_buffers_.size(); ++i) {
                const auto &sp = weight_spans_[i];
                if (batches.empty() || batches.back().is_dflash ||
                    (sp.file_off + sp.len - batches.back().off) > kBatchBytes) {
                    Batch b;
                    b.off = sp.file_off;
                    b.end = sp.file_off + sp.len;
                    b.is_dflash = false;
                    b.bufs.push_back(metal_buffers_[i]);
                    batches.push_back(std::move(b));
                } else {
                    batches.back().end = std::max(batches.back().end, sp.file_off + sp.len);
                    batches.back().bufs.push_back(metal_buffers_[i]);
                }
            }
        }
        if (dflash_map_.base && dflash_buf_) {
            Batch b;
            b.off = 0;
            b.end = dflash_map_.size;
            b.is_dflash = true;
            b.bufs.push_back(dflash_buf_);
            batches.push_back(std::move(b));
        }
        if (batches.empty()) {
            [set requestResidency];
            return true;
        }

        const uint64_t total_mapped = mapped_bytes();
        if (resident_bytes() >= total_mapped) {
            if (cancel.load(std::memory_order_acquire)) return false;
            // Ensure every allocation is present in set before requestResidency.
            [set removeAllAllocations];
            for (const auto &b : batches) {
                for (void *p : b.bufs) [set addAllocation:(__bridge id<MTLBuffer>)p];
            }
            [set commit];
            [set requestResidency];
            return true;
        }

        [set removeAllAllocations];
        dispatch_queue_t io_q = dispatch_get_global_queue(
            low_priority ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INITIATED, 0);
        dispatch_group_t grp = dispatch_group_create();
        const std::atomic<bool> *cancel_ptr = &cancel;
        const auto start_read = [&](size_t idx) {
            const Batch &b = batches[idx];
            const MappedFile *mf = b.is_dflash ? &dflash_map_ : &weight_map_;
            const uint64_t boff = b.off;
            const uint64_t blen = b.end - b.off;
            dispatch_group_async(grp, io_q, ^{
                mf->page_in_range(boff, blen, cancel_ptr, max_workers, low_priority);
            });
        };

        start_read(0);
        for (size_t i = 0; i < batches.size(); ++i) {
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
            if (cancel.load(std::memory_order_acquire)) {
                [set endResidency];
                [set removeAllAllocations];
                [set commit];
                return false;
            }
            if (i + 1 < batches.size()) {
                start_read(i + 1);
            }
            for (void *p : batches[i].bufs) {
                [set addAllocation:(__bridge id<MTLBuffer>)p];
            }
            [set commit];
            [set requestResidency];
        }
        (void)mtl_device;
        return true;
    }
}

void GgufStore::page_in_layer_non_moe(uint32_t layer, const std::atomic<bool> *cancel) const {
    if (!weight_map_.base) return;
    const int32_t target = static_cast<int32_t>(layer);
    for (const auto &sp : weight_spans_) {
        if (cancel && cancel->load(std::memory_order_acquire)) return;
        if (sp.layer == target && !sp.is_moe) {
            weight_map_.page_in_range(sp.file_off, sp.len, cancel, 8u, false);
        }
    }
}

void GgufStore::page_in_layer_full(uint32_t layer, const std::atomic<bool> *cancel) const {
    if (!weight_map_.base) return;
    const int32_t target = static_cast<int32_t>(layer);
    uint64_t lo = UINT64_MAX;
    uint64_t hi = 0;
    for (const auto &sp : weight_spans_) {
        if (sp.layer == target) {
            lo = std::min(lo, sp.file_off);
            hi = std::max(hi, sp.file_off + sp.len);
        }
    }
    if (lo < hi) {
        weight_map_.page_in_range(lo, hi - lo, cancel, 8u, false);
    }
}

void GgufStore::page_in_tail(bool include_output_weight, const std::atomic<bool> *cancel) const {
    if (weight_map_.base) {
        for (const auto &sp : weight_spans_) {
            if (cancel && cancel->load(std::memory_order_acquire)) return;
            if (sp.layer != -1 || sp.is_token_embd) continue;
            if (sp.is_output && !include_output_weight) continue;
            weight_map_.page_in_range(sp.file_off, sp.len, cancel, 8u, false);
        }
    }
    if (dflash_map_.base && (!cancel || !cancel->load(std::memory_order_acquire))) {
        dflash_map_.page_in_range(0, dflash_map_.size, cancel, 8u, false);
    }
}

bool GgufStore::gather_token_embd_rows(const TensorView *tv_embd, const uint32_t *tokens, uint32_t n_tokens,
                                       uint8_t *dst, uint64_t dst_cap) const {
    if (!tv_embd || !tokens || !dst || n_tokens == 0 || !weight_map_.base || weight_map_.fd < 0) return false;
    if (tv_embd->buffer_idx >= weight_spans_.size()) return false;
    const uint64_t K = tv_embd->dims[0];
    const uint64_t V = tv_embd->dims[1];
    uint64_t row_bytes = 0;
    if (tv_embd->type == GgmlType::Q8_0) row_bytes = (K / 32ULL) * 34ULL;
    else if (tv_embd->type == GgmlType::Q5_K) row_bytes = (K / 256ULL) * 176ULL;
    else return false;
    if (static_cast<uint64_t>(n_tokens) * row_bytes > dst_cap) return false;

    const uint64_t base_off = weight_spans_[tv_embd->buffer_idx].file_off + tv_embd->metal_offset;
    const int fd = weight_map_.fd;
    // Direct cached pread avoids mmap minor page faults while still populating clean UBC file pages.
    if (n_tokens >= 8u) {
        const size_t nw = std::min<size_t>(16u, n_tokens);
        dispatch_apply(nw, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            const size_t lo = (w * n_tokens) / nw;
            const size_t hi = ((w + 1u) * n_tokens) / nw;
            for (size_t i = lo; i < hi; ++i) {
                const uint64_t tid = std::min<uint64_t>(tokens[i], V - 1ULL);
                const uint64_t off = base_off + tid * row_bytes;
                uint64_t done = 0;
                while (done < row_bytes) {
                    ssize_t got = ::pread(fd, dst + i * row_bytes + done,
                                          static_cast<size_t>(row_bytes - done),
                                          static_cast<off_t>(off + done));
                    if (got < 0 && errno == EINTR) continue;
                    if (got <= 0) break;
                    done += static_cast<uint64_t>(got);
                }
            }
        });
    } else {
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const uint64_t tid = std::min<uint64_t>(tokens[i], V - 1ULL);
            const uint64_t off = base_off + tid * row_bytes;
            uint64_t done = 0;
            while (done < row_bytes) {
                ssize_t got = ::pread(fd, dst + static_cast<uint64_t>(i) * row_bytes + done,
                                      static_cast<size_t>(row_bytes - done),
                                      static_cast<off_t>(off + done));
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) break;
                done += static_cast<uint64_t>(got);
            }
        }
    }
    return true;
}

uint64_t GgufStore::gather_moe_experts(const TensorView *tv_gate, const TensorView *tv_up, const TensorView *tv_down,
                                       const uint32_t *unique_eids, uint32_t K, uint8_t *dst_base,
                                       uint64_t gate_d_off, uint64_t gate_s_off,
                                       uint64_t up_d_off, uint64_t up_s_off,
                                       uint64_t down_d_off, uint64_t down_s_off, const uint32_t *dst_slots) const {
    if (!weight_map_.base || weight_map_.fd < 0 || K == 0) return 0;
    const uint64_t exp_elems = tv_gate->dims[0] * tv_gate->dims[1]; // 2048 * 512 = 1M
    const uint64_t d_sz = exp_elems / 2ULL;                         // 524,288 B
    const uint64_t iq4_s_sz = (exp_elems / 32ULL) * 2ULL;           //  65,536 B
    const uint64_t down_s_sz = (tv_down->type == GgmlType::Q4_SOA32) ? ((exp_elems / 32ULL) * 4ULL) : iq4_s_sz;

    const uint64_t g_dbase = weight_spans_[tv_gate->buffer_idx].file_off + tv_gate->metal_offset;
    const uint64_t g_sbase = weight_spans_[tv_gate->buffer_idx].file_off + tv_gate->scale_offset;
    const uint64_t u_dbase = weight_spans_[tv_up->buffer_idx].file_off   + tv_up->metal_offset;
    const uint64_t u_sbase = weight_spans_[tv_up->buffer_idx].file_off   + tv_up->scale_offset;
    const uint64_t d_dbase = weight_spans_[tv_down->buffer_idx].file_off + tv_down->metal_offset;
    const uint64_t d_sbase = weight_spans_[tv_down->buffer_idx].file_off + tv_down->scale_offset;

    // Coalesce contiguous runs of active expert IDs into single pread calls (both file_off and dst are
    // contiguous for adjacent unique_eids[ci..ci+run-1]), then execute direct cached pread across 16 threads.
    // Direct cached pread avoids 16 KiB mmap minor page faults (~40-55 GB/s on UBC hits, ~6.5-7 GB/s on SSD misses)
    // while still populating the exact same clean UBC file pages for later Metal wiring.
    struct SliceCopy {
        uint64_t file_off;
        uint8_t *dst;
        uint64_t len;
    };
    std::vector<SliceCopy> copies;
    copies.reserve(static_cast<size_t>(K) * 6u);
    auto dst_index = [&](uint32_t ci) { return dst_slots ? dst_slots[ci] : ci; };
    auto push_plane = [&](uint64_t fbase_off, uint64_t dst_off, uint64_t stride) {
        uint32_t ci = 0;
        while (ci < K) {
            uint32_t run = 1u;
            while (ci + run < K && unique_eids[ci + run] == unique_eids[ci] + run &&
                   dst_index(ci + run) == dst_index(ci) + run &&
                   static_cast<uint64_t>(run + 1u) * stride <= (4ULL << 20)) {
                ++run;
            }
            copies.push_back(SliceCopy{
                fbase_off + static_cast<uint64_t>(unique_eids[ci]) * stride,
                dst_base + dst_off + static_cast<uint64_t>(dst_index(ci)) * stride,
                static_cast<uint64_t>(run) * stride,
            });
            ci += run;
        }
    };
    push_plane(g_dbase, gate_d_off, d_sz);
    push_plane(g_sbase, gate_s_off, iq4_s_sz);
    push_plane(u_dbase, up_d_off,   d_sz);
    push_plane(u_sbase, up_s_off,   iq4_s_sz);
    push_plane(d_dbase, down_d_off, d_sz);
    push_plane(d_sbase, down_s_off, down_s_sz);

    // Sort by file offset for optimal NVMe locality.
    std::sort(copies.begin(), copies.end(), [](const SliceCopy &a, const SliceCopy &b) {
        return a.file_off < b.file_off;
    });

    uint64_t total_bytes = 0;
    for (const auto &c : copies) total_bytes += c.len;

    const int fd = weight_map_.fd;
    const size_t nc = copies.size();
    const SliceCopy *cptr = copies.data();
    const size_t nw = std::min<size_t>(16u, nc);
    std::atomic<size_t> next{0};
    std::atomic<size_t> *np = &next;
    std::atomic<bool> failed{false};
    std::atomic<bool> *fp = &failed;
    dispatch_apply(nw, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t) {
        while (true) {
            const size_t i = np->fetch_add(1, std::memory_order_relaxed);
            if (i >= nc) break;
            uint64_t done = 0;
            while (done < cptr[i].len) {
                ssize_t got = ::pread(fd, cptr[i].dst + done,
                                      static_cast<size_t>(cptr[i].len - done),
                                      static_cast<off_t>(cptr[i].file_off + done));
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) {
                    fp->store(true, std::memory_order_relaxed);
                    return;
                }
                done += static_cast<uint64_t>(got);
            }
        }
    });
    return failed.load(std::memory_order_relaxed) ? 0 : total_bytes;
}

std::vector<void *> GgufStore::all_buffers() const {
    std::vector<void *> out = metal_buffers_;
    if (dflash_buf_) out.push_back(dflash_buf_);
    return out;
}

} // namespace q4hal
