#pragma once

// Token sampling shared by the model backends.

#include "../include/qwen4_hal.h"
#include "../kernels/qwen4_abi.h"

#include <cmath>
#include <cstdint>

namespace q4hal {

// Deterministic xorshift64* PRNG for temperature/top-k/top-p sampling
inline double rng_uniform01(uint64_t &state) {
    if (state == 0) state = 0x9E3779B97F4A7C15ULL;
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    uint64_t r = state * 0x2545F4914F6CDD1DULL;
    return static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
}

inline uint32_t sample_from_topk64(const Q4TopKCandidate *cands, uint32_t top_k,
                                   float temperature, float top_p, uint64_t seed,
                                   float &out_top_logit) {
    out_top_logit = cands[0].logit;
    if (temperature <= 0.0f) {
        return cands[0].token_id;
    }
    uint32_t k = (top_k == 0 || top_k > 64u) ? 64u : top_k;
    float probs[64];
    float max_l = cands[0].logit;
    float inv_t = 1.0f / temperature;
    float sum = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        float p = std::exp((cands[i].logit - max_l) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (!(sum > 0.0f)) return cands[0].token_id;
    float inv_sum = 1.0f / sum;
    for (uint32_t i = 0; i < k; ++i) probs[i] *= inv_sum;

    uint32_t cutoff = k;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (uint32_t i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= top_p) {
                cutoff = i + 1u;
                break;
            }
        }
    }
    float renorm = 0.0f;
    for (uint32_t i = 0; i < cutoff; ++i) renorm += probs[i];
    uint64_t st = seed ^ 0xA0761D6478BD642FULL;
    float r = static_cast<float>(rng_uniform01(st)) * renorm;
    float acc = 0.0f;
    for (uint32_t i = 0; i < cutoff; ++i) {
        acc += probs[i];
        if (r <= acc) return cands[i].token_id;
    }
    return cands[cutoff - 1u].token_id;
}

inline uint64_t mix64(uint64_t z) { // splitmix64 finalizer
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Every sampled token gets its own seed, hashed from the request seed and the token's position in
// the sequence. Nearby seeds must be hashed: one xorshift step leaves them visibly correlated.
inline uint64_t token_sample_seed(uint64_t rng_seed, uint64_t token_pos) {
    return mix64(mix64(rng_seed + 0x9E3779B97F4A7C15ULL) + token_pos * 0x9E3779B97F4A7C15ULL);
}
inline uint64_t prefill_sample_seed(const q4_prefill_req_t &req) {
    return token_sample_seed(req.rng_seed, static_cast<uint64_t>(req.start_pos) + req.n_tokens);
}
// Row r of a lane holds the token at pos + r and samples the one after it.
inline uint64_t decode_sample_seed(const q4_decode_lane_t &lane, uint32_t row) {
    return token_sample_seed(lane.rng_seed, static_cast<uint64_t>(lane.pos) + row + 1u);
}

} // namespace q4hal
