#ifndef QWEN4_COMMON_H
#define QWEN4_COMMON_H

#include <metal_stdlib>
#include "qwen4_abi.h"

using namespace metal;

constant int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline float q4_sigmoid(float x) {
    return 1.0f / (1.0f + fast::exp(-x));
}

inline float q4_silu(float x) {
    return x / (1.0f + fast::exp(-x));
}

inline float q4_softplus(float x) {
    // Numerically stable softplus: max(x, 0) + log(1 + exp(-|x|))
    float ax = fabs(x);
    return max(x, 0.0f) + fast::log2(1.0f + fast::exp2(-1.44269504089f * ax)) * 0.69314718056f;
}

inline float q4_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// Round-to-nearest-even FP32 -> BF16 stored as ushort (fast and safe on Apple7)
inline ushort q4_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    // Preserve NaN
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    uint lsb = (u >> 16) & 1u;
    uint bias = 0x7FFFu + lsb;
    return ushort((u + bias) >> 16);
}

// Packed GGUF block layouts (byte-exact with ggml)
struct BlockQ8_0 {
    half d;
    int8_t qs[32];
};

struct BlockQ4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

struct BlockQ5_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qh[32];
    uchar qs[128];
};

struct BlockQ6_K {
    uchar ql[128];
    uchar qh[64];
    int8_t scales[16];
    half d;
};

struct BlockIQ4_XS {
    half d;
    ushort scales_h;
    uchar scales_l[4];
    uchar qs[128];
};

inline void q4_get_scale_min_k4(uint j, device const uchar *q, thread uchar &sc, thread uchar &m) {
    if (j < 4u) {
        sc = q[j] & 63u;
        m  = q[j + 4u] & 63u;
    } else {
        sc = (q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4);
        m  = (q[j + 4u] >> 4)   | ((q[j] >> 6) << 4);
    }
}

// Exact NVFP4 (E2M1 + E4M3 scale per 16 elements), matching Qwen4 QAT / vLLM / SGLang / Splash
constant float kNvfp4Midpoints[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
constant float kNvfp4Table[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
constant uint kNvfp4NanScale = 0x7Fu;

inline float q4_nvfp4_scale(float amax) {
    float y = clamp(amax * (1.0f / 6.0f), 0x1p-9f, 448.0f);
    uint exponent = max(as_type<uint>(y) >> 23, 127u - 6u) - 3u;
    float quantum = as_type<float>(exponent << 23);
    float inverse = as_type<float>((254u - exponent) << 23);
    return rint(y * inverse) * quantum;
}

inline uchar q4_nvfp4_scale_byte(float scale) {
    return uchar(uint(as_type<ushort>(half(scale * (1.0f / 256.0f)))) >> 7);
}

inline float q4_nvfp4_scale_from_byte(uchar byte) {
    if (byte == kNvfp4NanScale) return as_type<float>(0x7FC00000u);
    return float(as_type<half>(ushort((uint(byte) & 0x7Fu) << 7))) * 256.0f;
}

inline uchar q4_nvfp4_code(float value, float scale) {
    float mag = fabs(value);
    uint code = 0u;
    #pragma unroll
    for (uint m = 0u; m < 7u; ++m) {
        float thresh = kNvfp4Midpoints[m] * scale;
        code += uint((m & 1u) ? (mag >= thresh) : (mag > thresh));
    }
    uint sign_bit = (as_type<uint>(value) >> 31) & 1u;
    return uchar((code != 0u && sign_bit != 0u) ? (code | 8u) : code);
}

// Quantize 16 lanes (half-simdgroup) to NVFP4 codes + E4M3 scale byte
struct Q4Nvfp4Lane {
    uchar code;
    uchar scale_byte;
};

inline Q4Nvfp4Lane q4_nvfp4_quantize_16(float value) {
    float amax = fabs(value);
    uint bits = as_type<uint>(value);
    uint nonfinite = ((bits & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;
    #pragma unroll
    for (ushort mask = 8; mask > 0; mask >>= 1) {
        amax = max(amax, simd_shuffle_xor(amax, mask));
        nonfinite |= simd_shuffle_xor(nonfinite, mask);
    }
    float scale = q4_nvfp4_scale(amax);
    Q4Nvfp4Lane res;
    res.code = q4_nvfp4_code(value, scale);
    res.scale_byte = nonfinite ? uchar(kNvfp4NanScale) : q4_nvfp4_scale_byte(scale);
    return res;
}

#endif // QWEN4_COMMON_H
