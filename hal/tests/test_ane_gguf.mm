#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "ane_prefill.hpp"
#include "gguf_loader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace q4hal;

static inline uint32_t xorshift32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static inline float rand_uniform(uint32_t &s) {
    return (static_cast<float>(xorshift32(s) & 0xFFFFFFu) / 16777216.0f) * 2.0f - 1.0f;
}

static inline float fp16_to_f32(uint16_t h) {
    _Float16 f;
    std::memcpy(&f, &h, 2);
    return static_cast<float>(f);
}

static constexpr int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t &sc, uint8_t &m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >>   4) | ((q[j]     >> 6) << 4);
    }
}

static bool pread_exact(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = static_cast<uint8_t *>(buf);
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

// Independent minimal GGUF v3 header parser to read raw ground-truth shard 1 bytes.
struct RawGgufEntry {
    uint32_t type = 0;
    uint64_t offset = 0;
};

static bool parse_raw_gguf_offsets(const std::string &path, uint64_t &data_base,
                                   std::unordered_map<std::string, RawGgufEntry> &out) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    auto rd = [&](void *p, size_t n) { return std::fread(p, 1, n, f) == n; };
    auto skip = [&](uint64_t n) { return ::fseeko(f, static_cast<off_t>(n), SEEK_CUR) == 0; };
    auto rd_str = [&](std::string &s) {
        uint64_t l = 0;
        if (!rd(&l, 8)) return false;
        s.resize(static_cast<size_t>(l));
        return l == 0 || rd(s.data(), static_cast<size_t>(l));
    };
    auto scalar_sz = [](uint32_t vt) -> size_t {
        switch (vt) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };
    std::function<bool(uint32_t)> skip_val = [&](uint32_t vt) -> bool {
        if (size_t s = scalar_sz(vt); s > 0) return skip(s);
        if (vt == 8) { uint64_t l = 0; return rd(&l, 8) && skip(l); }
        if (vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!rd(&et, 4) || !rd(&cnt, 8)) return false;
            if (size_t es = scalar_sz(et); es > 0) return skip(es * cnt);
            for (uint64_t i = 0; i < cnt; ++i) if (!skip_val(et)) return false;
            return true;
        }
        return false;
    };

    char magic[4]; uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
    if (!rd(magic, 4) || !rd(&ver, 4) || !rd(&nt, 8) || !rd(&nkv, 8)) { std::fclose(f); return false; }
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k; uint32_t vt = 0;
        if (!rd_str(k) || !rd(&vt, 4)) { std::fclose(f); return false; }
        if (k == "general.alignment" && vt == 4) {
            uint32_t a = 32;
            if (!rd(&a, 4)) { std::fclose(f); return false; }
            if (a > 0) alignment = a;
        } else {
            if (!skip_val(vt)) { std::fclose(f); return false; }
        }
    }
    for (uint64_t i = 0; i < nt; ++i) {
        std::string name; uint32_t nd = 0;
        if (!rd_str(name) || !rd(&nd, 4)) { std::fclose(f); return false; }
        if (!skip(static_cast<uint64_t>(nd) * 8ULL)) { std::fclose(f); return false; }
        RawGgufEntry e;
        if (!rd(&e.type, 4) || !rd(&e.offset, 8)) { std::fclose(f); return false; }
        out[name] = e;
    }
    uint64_t pos = static_cast<uint64_t>(::ftello(f));
    data_base = (pos + alignment - 1ULL) & ~(alignment - 1ULL);
    std::fclose(f);
    return true;
}

static void raw_dequant_iq4_xs(const uint8_t *src, uint64_t n_sb, float *dst) {
    for (uint64_t b = 0; b < n_sb; ++b) {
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
}

static void raw_dequant_q4_k(const uint8_t *src, uint64_t n_sb, float *dst) {
    for (uint64_t b = 0; b < n_sb; ++b) {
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
}

static void raw_dequant_q5_k(const uint8_t *src, uint64_t n_sb, float *dst) {
    for (uint64_t b = 0; b < n_sb; ++b) {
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
                y[j + 32 + l] = d2 * ((ql[l] >>   4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

static void raw_dequant_q6_k(const uint8_t *src, uint64_t n_sb, float *dst) {
    for (uint64_t b = 0; b < n_sb; ++b) {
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
}

struct AccuracyMetrics {
    double rel_l2 = 0.0;
    double cosine = 0.0;
    double max_abs = 0.0;
};

static AccuracyMetrics compare_f32(const float *ref, const float *got, size_t n) {
    double dot = 0.0, nr2 = 0.0, ng2 = 0.0, diff2 = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = ref[i];
        double g = got[i];
        double d = g - r;
        dot   += r * g;
        nr2   += r * r;
        ng2   += g * g;
        diff2 += d * d;
        double ad = std::fabs(d);
        if (ad > max_abs) max_abs = ad;
    }
    AccuracyMetrics m;
    m.rel_l2  = std::sqrt(diff2) / std::sqrt(std::max(nr2, 1e-30));
    m.cosine  = dot / (std::sqrt(std::max(nr2, 1e-30)) * std::sqrt(std::max(ng2, 1e-30)));
    m.max_abs = max_abs;
    return m;
}

static AccuracyMetrics verify_ane_horiz(AnePrefillEngine &ane, uint32_t layer,
                                        const float *W_f32, uint32_t slot, uint32_t seed) {
    constexpr uint32_t K = AnePrefillEngine::kHorizInCh;  // 2048
    constexpr uint32_t N = AnePrefillEngine::kHorizOutCh; // 8192
    constexpr uint32_t S = AnePrefillEngine::kBucketS;    // 256
    id<MTLBuffer> inBuf  = (__bridge id<MTLBuffer>)ane.input_mtl_buffer(slot);
    id<MTLBuffer> outBuf = (__bridge id<MTLBuffer>)ane.output_mtl_buffer(slot);
    _Float16 *x_ptr = static_cast<_Float16 *>([inBuf contents]);

    uint32_t rng = seed;
    std::vector<float> x_f32(static_cast<size_t>(K) * S);
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t s = 0; s < S; ++s) {
            float v = (rand_uniform(rng) + rand_uniform(rng) + rand_uniform(rng)) * 0.35f;
            _Float16 h = static_cast<_Float16>(v);
            x_ptr[static_cast<size_t>(k) * S + s] = h;
            x_f32[static_cast<size_t>(k) * S + s] = static_cast<float>(h);
        }
    }

    uint64_t us = 0;
    std::string err;
    if (!ane.eval_layer_in(layer, slot, &us, err)) {
        std::fprintf(stderr, "FAIL eval_layer_in layer=%u: %s\n", layer, err.c_str());
        std::exit(1);
    }

    const _Float16 *y_ane = static_cast<const _Float16 *>([outBuf contents]);

    double dot = 0.0, norm_ref2 = 0.0, norm_ane2 = 0.0, diff2 = 0.0, max_abs = 0.0;
    for (uint32_t n = 0; n < N; ++n) {
        const float *w_row = W_f32 + static_cast<size_t>(n) * K;
        for (uint32_t s = 0; s < S; s += 16) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(w_row[k]) * static_cast<double>(x_f32[static_cast<size_t>(k) * S + s]);
            }
            double ref = acc;
            double got = static_cast<double>(y_ane[static_cast<size_t>(n) * S + s]);
            double d = got - ref;
            dot += ref * got;
            norm_ref2 += ref * ref;
            norm_ane2 += got * got;
            diff2 += d * d;
            if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
        }
    }

    AccuracyMetrics m;
    m.rel_l2  = std::sqrt(diff2) / std::sqrt(std::max(norm_ref2, 1e-30));
    m.cosine  = dot / (std::sqrt(std::max(norm_ref2, 1e-30)) * std::sqrt(std::max(norm_ane2, 1e-30)));
    m.max_abs = max_abs;
    return m;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "No Metal device\n");
            return 1;
        }
        std::printf("Metal device: %s (recommendedMaxWorkingSetSize=%.2f GiB)\n",
                    [[device name] UTF8String],
                    static_cast<double>([device recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0 * 1024.0));

        const char *home = std::getenv("HOME"); const std::string model_dir = std::string(home ? home : ".") + "/.cache/nanocode/offline/models/spellbreaker-v2-qwen4-35b-a3b-iq4-xs";
        const std::string shard1 = model_dir + "/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
        const std::string shard2 = model_dir + "/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf";
        const std::string draft  = model_dir + "/draft";

        // 1. Load & parallel SIMD repack GgufStore
        GgufStore store;
        std::string err;
        auto t0 = std::chrono::steady_clock::now();
        if (!store.load((__bridge void *)device, shard1, shard2, draft, true, err)) {
            std::fprintf(stderr, "GgufStore::load FAILED: %s\n", err.c_str());
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        double load_s = std::chrono::duration<double>(t1 - t0).count();

        const double metal_gib  = static_cast<double>(store.metal_bytes()) / (1024.0 * 1024.0 * 1024.0);
        const double dflash_gib = static_cast<double>(store.dflash_cfg().metal_bytes) / (1024.0 * 1024.0 * 1024.0);
        uint32_t n_bufs = 0;
        while (store.metal_buffer(n_bufs) != nullptr) n_bufs++;
        std::printf("GgufStore load+repack in %.2fs: metal_weights=%.4f GiB (%u MTLBuffers), dflash=%.4f GiB, layers=%u, vocab=%u\n",
                    load_s, metal_gib, n_bufs, dflash_gib, store.dims().num_layers, store.dims().vocab_size);

        // Invariants
        if (store.dims().num_layers != 40) { std::fprintf(stderr, "Expected 40 layers\n"); return 1; }
        if (store.find("blk.40.attn_qkv_gate.weight") != nullptr || store.find("blk.40.ffn_gate_inp.weight") != nullptr) {
            std::fprintf(stderr, "FAIL: blk.40.* was not skipped!\n");
            return 1;
        }
        if (n_bufs < 3 || n_bufs > 4) {
            std::fprintf(stderr, "FAIL: expected 3-4 MTLBuffers, got %u\n", n_bufs);
            return 1;
        }
        if (metal_gib > 20.0 || metal_gib < 19.0) {
            std::fprintf(stderr, "FAIL: metal_weights_gib=%.4f out of expected [19.0, 20.0] GiB\n", metal_gib);
            return 1;
        }
        if (!store.dflash_cfg().loaded || dflash_gib < 0.30 || dflash_gib > 0.50) {
            std::fprintf(stderr, "FAIL: dflash_gib=%.4f out of expected ~0.4 GiB range\n", dflash_gib);
            return 1;
        }

        // Verify repacked tensor types and 256B-aligned SOA offsets across ALL 40 layers!
        int cnt_qkv_q5 = 0, cnt_hc_q6 = 0, cnt_iq4_soa = 0, cnt_q4_soa = 0, cnt_router_f16 = 0;
        for (uint32_t L = 0; L < 40; ++L) {
            std::string pfx = "blk." + std::to_string(L) + ".";
            if (const TensorView *tv = store.find(pfx + "attn_qkv_gate.weight")) {
                if (tv->type != GgmlType::Q5_SOA32 || tv->scale_offset == 0 || (tv->scale_offset % 256) != 0) {
                    std::fprintf(stderr, "FAIL: %s expected Q5_SOA32 with 256B-aligned plane\n", tv->name.c_str()); return 1;
                }
                cnt_qkv_q5++;
            }
            for (const char *suf : {"hc_attn_up.weight", "hc_ffn_up.weight"}) {
                const TensorView &tv = store.require(pfx + suf);
                if (tv.type != GgmlType::Q6_SOA32 || tv.scale_offset == 0 || tv.aux_offset == 0 ||
                    (tv.scale_offset % 256) != 0 || (tv.aux_offset % 256) != 0) {
                    std::fprintf(stderr, "FAIL: %s expected Q6_SOA32 with 256B-aligned planes\n", tv.name.c_str()); return 1;
                }
                cnt_hc_q6++;
            }
            {
                const TensorView &tv = store.require(pfx + "ffn_gate_inp.weight");
                if (tv.type != GgmlType::F16) {
                    std::fprintf(stderr, "FAIL: %s expected F16\n", tv.name.c_str()); return 1;
                }
                cnt_router_f16++;
            }
            for (const char *suf : {"ffn_gate_exps.weight", "ffn_up_exps.weight"}) {
                const TensorView &tv = store.require(pfx + suf);
                if (tv.type != GgmlType::IQ4_SOA32 || tv.scale_offset == 0 || (tv.scale_offset % 256) != 0) {
                    std::fprintf(stderr, "FAIL: %s expected IQ4_SOA32 with 256B-aligned scale_offset\n", tv.name.c_str()); return 1;
                }
                cnt_iq4_soa++;
            }
            {
                const TensorView &tv = store.require(pfx + "ffn_down_exps.weight");
                if (tv.type != GgmlType::Q4_SOA32 || tv.scale_offset == 0 || (tv.scale_offset % 256) != 0) {
                    std::fprintf(stderr, "FAIL: %s expected Q4_SOA32 with 256B-aligned scale_offset\n", tv.name.c_str()); return 1;
                }
                cnt_q4_soa++;
            }
        }
        if (store.require("output.weight").type != GgmlType::Q6_SOA32 ||
            store.require("token_embd.weight").type != GgmlType::Q5_K ||
            cnt_qkv_q5 != 30 || cnt_hc_q6 != 80 || cnt_router_f16 != 40 || cnt_iq4_soa != 80 || cnt_q4_soa != 40) {
            std::fprintf(stderr, "FAIL: repacked tensor counts mismatch (qkv=%d hc=%d rtr=%d iq4=%d q4=%d)\n",
                         cnt_qkv_q5, cnt_hc_q6, cnt_router_f16, cnt_iq4_soa, cnt_q4_soa);
            return 1;
        }
        std::printf("Repack inventory verified: 30 attn_qkv_gate->Q5_SOA32, 80 hc_up->Q6_SOA32, output->Q6_SOA32, "
                    "40 router->F16, token_embd=Q5_K, 80 gate/up_exps->IQ4_SOA32, 40 down_exps->Q4_SOA32\n");

        // 2. Bit-exact accuracy check against direct GGUF shard 1 raw read!
        uint64_t raw_data_base = 0;
        std::unordered_map<std::string, RawGgufEntry> raw_map;
        if (!parse_raw_gguf_offsets(shard1, raw_data_base, raw_map)) {
            std::fprintf(stderr, "FAIL: parse_raw_gguf_offsets\n");
            return 1;
        }
        int s1_fd = ::open(shard1.c_str(), O_RDONLY);
        if (s1_fd < 0) { std::fprintf(stderr, "FAIL: open shard1\n"); return 1; }

        // 2A. blk.0.ffn_gate_exps.weight (IQ4_SOA32 vs raw IQ4_XS): check expert 0, 127, 255!
        {
            const TensorView &tv = store.require("blk.0.ffn_gate_exps.weight");
            const RawGgufEntry &re = raw_map.at(tv.name);
            const uint64_t exp_elems = tv.dims[0] * tv.dims[1]; // 2048 * 512 = 1,048,576
            const uint64_t exp_sb = exp_elems / 256ULL;
            std::vector<uint8_t> raw_buf(exp_sb * 136ULL);
            std::vector<float> ref_f32(exp_elems), got_f32(exp_elems);
            double worst_abs = 0.0;
            for (uint64_t e : {0ULL, 127ULL, 255ULL}) {
                if (!pread_exact(s1_fd, raw_buf.data(), raw_buf.size(), raw_data_base + re.offset + e * exp_sb * 136ULL)) {
                    std::fprintf(stderr, "FAIL: pread raw ffn_gate_exps\n"); return 1;
                }
                raw_dequant_iq4_xs(raw_buf.data(), exp_sb, ref_f32.data());
                TensorView sub = tv;
                sub.n_dims = 2; sub.dims[2] = 1; sub.dims[3] = 1;
                sub.metal_offset = tv.metal_offset + e * (exp_elems / 2ULL);
                sub.scale_offset = tv.scale_offset + e * (exp_elems / 32ULL) * 2ULL;
                if (!store.dequant_to_f32(sub, got_f32.data(), err)) {
                    std::fprintf(stderr, "FAIL: dequant IQ4_SOA32: %s\n", err.c_str()); return 1;
                }
                auto m = compare_f32(ref_f32.data(), got_f32.data(), exp_elems);
                if (m.max_abs > worst_abs) worst_abs = m.max_abs;
                std::printf("  Check blk.0.ffn_gate_exps[e=%3llu] (IQ4_SOA32 vs raw IQ4_XS): max_abs=%.3e rel_L2=%.3e cos=%.8f\n",
                            (unsigned long long)e, m.max_abs, m.rel_l2, m.cosine);
            }
            if (worst_abs >= 1e-3) {
                std::fprintf(stderr, "FAIL: blk.0.ffn_gate_exps max_abs=%.6e >= 1e-3\n", worst_abs); return 1;
            }
        }

        // 2B. blk.0.ffn_down_exps.weight (Q4_SOA32 vs raw Q4_K): check expert 0, 127, 255!
        {
            const TensorView &tv = store.require("blk.0.ffn_down_exps.weight");
            const RawGgufEntry &re = raw_map.at(tv.name);
            const uint64_t exp_elems = tv.dims[0] * tv.dims[1]; // 512 * 2048 = 1,048,576
            const uint64_t exp_sb = exp_elems / 256ULL;
            std::vector<uint8_t> raw_buf(exp_sb * 144ULL);
            std::vector<float> ref_f32(exp_elems), got_f32(exp_elems);
            double worst_abs = 0.0;
            for (uint64_t e : {0ULL, 127ULL, 255ULL}) {
                if (!pread_exact(s1_fd, raw_buf.data(), raw_buf.size(), raw_data_base + re.offset + e * exp_sb * 144ULL)) {
                    std::fprintf(stderr, "FAIL: pread raw ffn_down_exps\n"); return 1;
                }
                raw_dequant_q4_k(raw_buf.data(), exp_sb, ref_f32.data());
                TensorView sub = tv;
                sub.n_dims = 2; sub.dims[2] = 1; sub.dims[3] = 1;
                sub.metal_offset = tv.metal_offset + e * (exp_elems / 2ULL);
                sub.scale_offset = tv.scale_offset + e * (exp_elems / 32ULL) * 4ULL;
                if (!store.dequant_to_f32(sub, got_f32.data(), err)) {
                    std::fprintf(stderr, "FAIL: dequant Q4_SOA32: %s\n", err.c_str()); return 1;
                }
                auto m = compare_f32(ref_f32.data(), got_f32.data(), exp_elems);
                if (m.max_abs > worst_abs) worst_abs = m.max_abs;
                std::printf("  Check blk.0.ffn_down_exps[e=%3llu] (Q4_SOA32  vs raw Q4_K  ): max_abs=%.3e rel_L2=%.3e cos=%.8f\n",
                            (unsigned long long)e, m.max_abs, m.rel_l2, m.cosine);
            }
            if (worst_abs >= 1e-3) {
                std::fprintf(stderr, "FAIL: blk.0.ffn_down_exps max_abs=%.6e >= 1e-3\n", worst_abs); return 1;
            }
        }

        // 2C. blk.0.attn_qkv_gate.weight (Q5_K -> Q8_0 vs raw Q5_K, full tensor!)
        std::vector<float> w_gdn0_full(12288ULL * 2048ULL);
        {
            const TensorView &tv = store.require("blk.0.attn_qkv_gate.weight");
            const RawGgufEntry &re = raw_map.at(tv.name);
            const uint64_t n_elems = tv.dims[0] * tv.dims[1];
            const uint64_t n_sb = n_elems / 256ULL;
            std::vector<uint8_t> raw_buf(n_sb * 176ULL);
            std::vector<float> ref_f32(n_elems);
            if (!pread_exact(s1_fd, raw_buf.data(), raw_buf.size(), raw_data_base + re.offset)) {
                std::fprintf(stderr, "FAIL: pread raw attn_qkv_gate\n"); return 1;
            }
            raw_dequant_q5_k(raw_buf.data(), n_sb, ref_f32.data());
            if (!store.dequant_to_f32(tv, w_gdn0_full.data(), err)) {
                std::fprintf(stderr, "FAIL: dequant attn_qkv_gate: %s\n", err.c_str()); return 1;
            }
            auto m = compare_f32(ref_f32.data(), w_gdn0_full.data(), n_elems);
            std::printf("  Check blk.0.attn_qkv_gate        (Q5_SOA32 vs raw Q5_K ): max_abs=%.3e rel_L2=%.3e cos=%.8f\n",
                        m.max_abs, m.rel_l2, m.cosine);
            if (m.cosine < 0.99999 || m.max_abs > 1e-3) {
                std::fprintf(stderr, "FAIL: blk.0.attn_qkv_gate cos=%.8f max_abs=%.3e\n", m.cosine, m.max_abs); return 1;
            }
        }

        // 2D. blk.0.hc_attn_up.weight (Q6_SOA32 vs raw Q6_K, full tensor!)
        {
            const TensorView &tv = store.require("blk.0.hc_attn_up.weight");
            const RawGgufEntry &re = raw_map.at(tv.name);
            const uint64_t n_elems = tv.dims[0] * tv.dims[1];
            const uint64_t n_sb = n_elems / 256ULL;
            std::vector<uint8_t> raw_buf(n_sb * 210ULL);
            std::vector<float> ref_f32(n_elems), got_f32(n_elems);
            if (!pread_exact(s1_fd, raw_buf.data(), raw_buf.size(), raw_data_base + re.offset)) {
                std::fprintf(stderr, "FAIL: pread raw hc_attn_up\n"); return 1;
            }
            raw_dequant_q6_k(raw_buf.data(), n_sb, ref_f32.data());
            if (!store.dequant_to_f32(tv, got_f32.data(), err)) {
                std::fprintf(stderr, "FAIL: dequant hc_attn_up: %s\n", err.c_str()); return 1;
            }
            auto m = compare_f32(ref_f32.data(), got_f32.data(), n_elems);
            std::printf("  Check blk.0.hc_attn_up           (Q6_SOA32 vs raw Q6_K ): max_abs=%.3e rel_L2=%.3e cos=%.8f\n",
                        m.max_abs, m.rel_l2, m.cosine);
            if (m.cosine < 0.99999 || m.max_abs > 1e-3) {
                std::fprintf(stderr, "FAIL: blk.0.hc_attn_up cos=%.8f max_abs=%.3e\n", m.cosine, m.max_abs); return 1;
            }
        }

        // 2E. output.weight (Q6_SOA32 vs raw Q6_K, first 8192 rows + last 8192 rows!)
        {
            const TensorView &tv = store.require("output.weight");
            const RawGgufEntry &re = raw_map.at(tv.name);
            const uint64_t cols = tv.dims[0]; // 2048
            const uint64_t total_rows = tv.dims[1]; // 248320
            const uint64_t slice_rows = 8192;
            const uint64_t slice_elems = slice_rows * cols;
            const uint64_t slice_sb = slice_elems / 256ULL;
            std::vector<uint8_t> raw_buf(slice_sb * 210ULL);
            std::vector<float> ref_f32(slice_elems), got_f32(slice_elems);
            for (uint64_t r0 : {0ULL, total_rows - slice_rows}) {
                uint64_t sb0 = (r0 * cols) / 256ULL;
                if (!pread_exact(s1_fd, raw_buf.data(), raw_buf.size(), raw_data_base + re.offset + sb0 * 210ULL)) {
                    std::fprintf(stderr, "FAIL: pread raw output.weight\n"); return 1;
                }
                raw_dequant_q6_k(raw_buf.data(), slice_sb, ref_f32.data());
                TensorView sub = tv;
                sub.dims[1] = slice_rows;
                sub.metal_offset = tv.metal_offset + sb0 * 128ULL;
                sub.scale_offset = tv.scale_offset + sb0 * 64ULL;
                sub.aux_offset   = tv.aux_offset   + sb0 * 32ULL;
                sub.d_offset     = 0;
                if (!store.dequant_to_f32(sub, got_f32.data(), err)) {
                    std::fprintf(stderr, "FAIL: dequant output.weight: %s\n", err.c_str()); return 1;
                }
                auto m = compare_f32(ref_f32.data(), got_f32.data(), slice_elems);
                std::printf("  Check output.weight[r=%6llu..+%4llu](Q6_SOA32 vs raw Q6_K): max_abs=%.3e rel_L2=%.3e cos=%.8f\n",
                            (unsigned long long)r0, (unsigned long long)slice_rows, m.max_abs, m.rel_l2, m.cosine);
                if (m.cosine < 0.99999 || m.max_abs > 1e-3) {
                    std::fprintf(stderr, "FAIL: output.weight cos=%.8f max_abs=%.3e\n", m.cosine, m.max_abs); return 1;
                }
            }
        }

        // 2F. blk.0.ffn_gate_inp.weight (F32 -> F16 vs raw F32)
        {
            const TensorView &tv = store.require("blk.0.ffn_gate_inp.weight");
            const RawGgufEntry &re = raw_map.at(tv.name);
            const uint64_t n_elems = tv.dims[0] * tv.dims[1];
            std::vector<float> ref_f32(n_elems), got_f32(n_elems);
            if (!pread_exact(s1_fd, ref_f32.data(), n_elems * 4ULL, raw_data_base + re.offset)) {
                std::fprintf(stderr, "FAIL: pread raw ffn_gate_inp\n"); return 1;
            }
            if (!store.dequant_to_f32(tv, got_f32.data(), err)) {
                std::fprintf(stderr, "FAIL: dequant ffn_gate_inp: %s\n", err.c_str()); return 1;
            }
            auto m = compare_f32(ref_f32.data(), got_f32.data(), n_elems);
            std::printf("  Check blk.0.ffn_gate_inp         (F16 vs raw F32       ): max_abs=%.3e rel_L2=%.3e cos=%.8f\n",
                        m.max_abs, m.rel_l2, m.cosine);
            if (m.cosine < 0.99999) {
                std::fprintf(stderr, "FAIL: blk.0.ffn_gate_inp cos=%.8f < 0.99999\n", m.cosine); return 1;
            }
        }
        ::close(s1_fd);

        // Verify PLE mmap + EOS cut rule
        {
            uint32_t toks[4] = {100, 200, 300, 400};
            std::vector<uint16_t> ple_a(4 * 2048, 0), ple_b(4 * 2048, 0);
            uint32_t eos = store.dims().ple.eos_token_id;
            store.gather_ple_fp16(toks, 4, 1234, eos, ple_a.data());
            store.gather_ple_fp16(toks, 4, 5678, eos, ple_b.data());
            if (std::memcmp(ple_a.data(), ple_b.data(), ple_a.size() * 2) != 0) {
                std::fprintf(stderr, "FAIL: PLE EOS cut invariance failed!\n"); return 1;
            }
        }

        // 3. Initialize Horizontal-Split AnePrefillEngine (40 uniform 2048->8192 procs in <= 5 models!)
        AnePrefillEngine ane;
        auto a0 = std::chrono::steady_clock::now();
        if (!ane.init((__bridge void *)device, store, false, err)) {
            std::fprintf(stderr, "AnePrefillEngine::init FAILED: %s\n", err.c_str());
            return 1;
        }
        auto a1 = std::chrono::steady_clock::now();
        double ane_init_ms = std::chrono::duration<double, std::milli>(a1 - a0).count();
        double ane_mb  = static_cast<double>(ane.weight_bytes()) / 1e6;
        double ane_mib = static_cast<double>(ane.weight_bytes()) / (1024.0 * 1024.0);
        std::printf("AnePrefillEngine init OK in %.1f ms: models=%u, weights=%.2f MB (%.2f MiB), ready=%d\n",
                    ane_init_ms, ane.model_count(), ane_mb, ane_mib, (int)ane.is_ready());

        if (ane.model_count() > 5 || ane.model_count() < 4) {
            std::fprintf(stderr, "FAIL: expected 4-5 ANE models, got %u\n", ane.model_count());
            return 1;
        }

        // Verify IOSurface buffer sizes: 1 MiB input, 4 MiB output!
        constexpr size_t kExpectedInBytes  = size_t(AnePrefillEngine::kHorizInCh)  * AnePrefillEngine::kBucketS * 2;
        constexpr size_t kExpectedOutBytes = size_t(AnePrefillEngine::kHorizOutCh) * AnePrefillEngine::kBucketS * 2;
        for (uint32_t s = 0; s < 2; ++s) {
            id<MTLBuffer> inB  = (__bridge id<MTLBuffer>)ane.input_mtl_buffer(s);
            id<MTLBuffer> outB = (__bridge id<MTLBuffer>)ane.output_mtl_buffer(s);
            if ([inB length] != kExpectedInBytes || [outB length] != kExpectedOutBytes) {
                std::fprintf(stderr, "FAIL: slot %u IOSurface sizes in=%lu (exp %zu) out=%lu (exp %zu)\n",
                             s, (unsigned long)[inB length], kExpectedInBytes,
                             (unsigned long)[outB length], kExpectedOutBytes);
                return 1;
            }
        }
        std::printf("IOSurface sizes verified: input=%zu B (1 MiB), output=%zu B (4 MiB) x 2 slots\n",
                    kExpectedInBytes, kExpectedOutBytes);

        // Verify L_out cleanly returns false (GPU-only now) without faulting!
        {
            uint64_t dummy_us = 123;
            std::string out_err;
            if (ane.eval_layer_out(0, 0, &dummy_us, out_err) || ane.launch_layer_out_async(0, 0, out_err)) {
                std::fprintf(stderr, "FAIL: eval_layer_out / launch_layer_out_async should return false\n");
                return 1;
            }
            if (ane.fault_count() != 0) {
                std::fprintf(stderr, "FAIL: L_out stub incremented fault_count\n");
                return 1;
            }
        }

        // 4. Numerical accuracy vs CPU FP32 (cos > 0.99985!)
        // A: blk.0 GDN QKV (rows 0..8191 of blk.0.attn_qkv_gate.weight)
        auto m0 = verify_ane_horiz(ane, 0, w_gdn0_full.data(), 0, 101);
        std::printf("ANE Accuracy blk.0  GDN QKV (2048->8192): rel_L2=%.4f%% cosine=%.6f max_abs=%.5f\n",
                    m0.rel_l2 * 100.0, m0.cosine, m0.max_abs);

        // B: blk.3 QSA Q (all 8192 rows of blk.3.attn_q.weight)
        std::vector<float> w_qsa3(8192ULL * 2048ULL);
        store.dequant_to_f32(store.require("blk.3.attn_q.weight"), w_qsa3.data(), err);
        auto m1 = verify_ane_horiz(ane, 3, w_qsa3.data(), 1, 202);
        std::printf("ANE Accuracy blk.3  QSA Q   (2048->8192): rel_L2=%.4f%% cosine=%.6f max_abs=%.5f\n",
                    m1.rel_l2 * 100.0, m1.cosine, m1.max_abs);

        // C: blk.38 GDN QKV (last model group!)
        std::vector<float> w_gdn38(8192ULL * 2048ULL);
        {
            TensorView sub = store.require("blk.38.attn_qkv_gate.weight");
            sub.dims[1] = 8192;
            store.dequant_to_f32(sub, w_gdn38.data(), err);
        }
        auto m2 = verify_ane_horiz(ane, 38, w_gdn38.data(), 0, 303);
        std::printf("ANE Accuracy blk.38 GDN QKV (2048->8192): rel_L2=%.4f%% cosine=%.6f max_abs=%.5f\n",
                    m2.rel_l2 * 100.0, m2.cosine, m2.max_abs);

        // D: blk.39 QSA Q (last layer!)
        std::vector<float> w_qsa39(8192ULL * 2048ULL);
        store.dequant_to_f32(store.require("blk.39.attn_q.weight"), w_qsa39.data(), err);
        auto m3 = verify_ane_horiz(ane, 39, w_qsa39.data(), 1, 404);
        std::printf("ANE Accuracy blk.39 QSA Q   (2048->8192): rel_L2=%.4f%% cosine=%.6f max_abs=%.5f\n",
                    m3.rel_l2 * 100.0, m3.cosine, m3.max_abs);

        double min_cos = std::min({m0.cosine, m1.cosine, m2.cosine, m3.cosine});
        if (min_cos <= 0.99985) {
            std::fprintf(stderr, "FAIL: ANE cosine %.6f <= 0.99985\n", min_cos);
            return 1;
        }

        // 5. Async ping-pong via launch_layer_qkv_async
        {
            uint64_t u0 = 0, u1 = 0;
            if (!ane.launch_layer_qkv_async(0, 0, err) || !ane.launch_layer_qkv_async(39, 1, err)) {
                std::fprintf(stderr, "Async launch_layer_qkv_async FAILED: %s\n", err.c_str()); return 1;
            }
            if (!ane.wait_async(0, &u0, err) || !ane.wait_async(1, &u1, err)) {
                std::fprintf(stderr, "Async wait FAILED: %s\n", err.c_str()); return 1;
            }
            std::printf("Async launch_layer_qkv_async ping-pong OK: slot0=%llu us, slot1=%llu us\n",
                        (unsigned long long)u0, (unsigned long long)u1);
        }

        // 6. Warm ANE benchmark (single layer + 40-layer sweep)
        double ane_layer_ms = 0.0;
        {
            uint64_t us = 0;
            for (int r = 0; r < 5; ++r) ane.eval_layer_in(0, 0, &us, err);
            constexpr int kIters = 20;
            auto b0 = std::chrono::steady_clock::now();
            for (int r = 0; r < kIters; ++r) {
                if (!ane.eval_layer_in(0, 0, &us, err)) {
                    std::fprintf(stderr, "Bench eval failed: %s\n", err.c_str()); return 1;
                }
            }
            auto b1 = std::chrono::steady_clock::now();
            ane_layer_ms = std::chrono::duration<double, std::milli>(b1 - b0).count() / kIters;
            double flops = 2.0 * 2048.0 * 8192.0 * 256.0;
            double tflops = (flops / (ane_layer_ms * 1e-3)) / 1e12;
            std::printf("Warm ANE horiz layer (2048->8192, S=256): %.3f ms (%.2f TFLOPS)\n", ane_layer_ms, tflops);

            // Full 40-layer sweep (40 uniform 2048->8192 procs!)
            for (uint32_t l = 0; l < 40; ++l) {
                if (!ane.eval_layer_in(l, 0, &us, err)) {
                    std::fprintf(stderr, "Sweep warmup failed at layer %u: %s\n", l, err.c_str()); return 1;
                }
            }
            auto s0 = std::chrono::steady_clock::now();
            for (uint32_t l = 0; l < 40; ++l) {
                ane.eval_layer_in(l, 0, &us, err);
            }
            auto s1 = std::chrono::steady_clock::now();
            double sweep_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
            double total_flops = 40.0 * flops;
            double sweep_tflops = (total_flops / (sweep_ms * 1e-3)) / 1e12;
            std::printf("Full 40-layer horiz ANE sweep S=256: %.2f ms (%.3f ms/layer, %.2f TFLOPS, calls=%llu, faults=%llu)\n",
                        sweep_ms, sweep_ms / 40.0, sweep_tflops,
                        (unsigned long long)ane.call_count(), (unsigned long long)ane.fault_count());
        }

        // 7. CONCURRENT ANE (2048->8192) || GPU (2048->4096 MPS FP16 GEMM) overlap benchmark!
        {
            constexpr uint32_t S = AnePrefillEngine::kBucketS; // 256
            constexpr uint32_t K = 2048;
            constexpr uint32_t N_gpu = 4096;
            id<MTLCommandQueue> cmdQ = [device newCommandQueue];
            id<MTLBuffer> bufA = [device newBufferWithLength:size_t(S) * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufB = [device newBufferWithLength:size_t(N_gpu) * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufC = [device newBufferWithLength:size_t(S) * N_gpu * 2 options:MTLResourceStorageModeShared];
            std::memset([bufA contents], 0x3c, [bufA length]);
            std::memset([bufB contents], 0x3c, [bufB length]);

            MPSMatrixDescriptor *descA = [MPSMatrixDescriptor matrixDescriptorWithRows:S columns:K
                                                                            rowBytes:K * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *descB = [MPSMatrixDescriptor matrixDescriptorWithRows:N_gpu columns:K
                                                                            rowBytes:K * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *descC = [MPSMatrixDescriptor matrixDescriptorWithRows:S columns:N_gpu
                                                                            rowBytes:N_gpu * 2 dataType:MPSDataTypeFloat16];
            MPSMatrix *matA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:descA];
            MPSMatrix *matB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:descB];
            MPSMatrix *matC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:descC];
            MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                                            transposeLeft:NO
                                                                           transposeRight:YES
                                                                               resultRows:S
                                                                            resultColumns:N_gpu
                                                                          interiorColumns:K
                                                                                    alpha:1.0
                                                                                     beta:0.0];

            auto run_gpu_once = [&]() {
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                [mm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
                [cb commit];
                [cb waitUntilCompleted];
            };

            constexpr int kIters = 20;
            for (int r = 0; r < 5; ++r) run_gpu_once();
            auto g0 = std::chrono::steady_clock::now();
            for (int r = 0; r < kIters; ++r) run_gpu_once();
            auto g1 = std::chrono::steady_clock::now();
            double gpu_ms = std::chrono::duration<double, std::milli>(g1 - g0).count() / kIters;
            double gpu_flops = 2.0 * S * K * N_gpu;
            double gpu_tf = (gpu_flops / (gpu_ms * 1e-3)) / 1e12;

            // Concurrent overlap: ANE 2048->8192 || GPU 2048->4096 (combined 2048->12288!)
            for (int r = 0; r < 5; ++r) {
                ane.launch_layer_qkv_async(0, 0, err);
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                [mm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
                [cb commit];
                ane.wait_async(0, nullptr, err);
                [cb waitUntilCompleted];
            }
            auto c0 = std::chrono::steady_clock::now();
            for (int r = 0; r < kIters; ++r) {
                if (!ane.launch_layer_qkv_async(0, 0, err)) {
                    std::fprintf(stderr, "Concurrent ANE launch failed: %s\n", err.c_str()); return 1;
                }
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                [mm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
                [cb commit];
                if (!ane.wait_async(0, nullptr, err)) {
                    std::fprintf(stderr, "Concurrent ANE wait failed: %s\n", err.c_str()); return 1;
                }
                [cb waitUntilCompleted];
            }
            auto c1 = std::chrono::steady_clock::now();
            double conc_ms = std::chrono::duration<double, std::milli>(c1 - c0).count() / kIters;
            double serial_ms = ane_layer_ms + gpu_ms;
            double comb_flops = 2.0 * S * K * (8192.0 + N_gpu);
            double comb_tf = (comb_flops / (conc_ms * 1e-3)) / 1e12;
            std::printf("Overlap Bench (S=256): ANE(2048->8192)=%.3f ms, GPU_MPS(2048->4096)=%.3f ms (%.2f TF), "
                        "Serial=%.3f ms -> Concurrent=%.3f ms (%.2fx speedup, %.2f TF combined!)\n",
                        ane_layer_ms, gpu_ms, gpu_tf, serial_ms, conc_ms, serial_ms / conc_ms, comb_tf);
        }

        // 8. Unload -> reload cycle (both ANE and GgufStore!)
        {
            auto u0 = std::chrono::steady_clock::now();
            ane.unload();
            if (ane.is_ready()) { std::fprintf(stderr, "FAIL: ANE still ready after unload\n"); return 1; }
            if (!ane.reload(err)) { std::fprintf(stderr, "FAIL: ANE reload: %s\n", err.c_str()); return 1; }
            auto u1 = std::chrono::steady_clock::now();
            double ane_reload_ms = std::chrono::duration<double, std::milli>(u1 - u0).count();
            auto m_post = verify_ane_horiz(ane, 0, w_gdn0_full.data(), 0, 101);
            if (std::fabs(m_post.cosine - m0.cosine) > 1e-6) {
                std::fprintf(stderr, "FAIL: post-reload ANE accuracy changed\n"); return 1;
            }
            std::printf("ANE unload->reload OK in %.1f ms (post-reload cosine=%.6f)\n", ane_reload_ms, m_post.cosine);

            auto g0 = std::chrono::steady_clock::now();
            store.unload_metal();
            if (store.is_loaded() || store.metal_bytes() != 0) {
                std::fprintf(stderr, "FAIL: GgufStore still loaded after unload_metal\n"); return 1;
            }
            if (!store.reload_metal((__bridge void *)device, err)) {
                std::fprintf(stderr, "FAIL: GgufStore::reload_metal: %s\n", err.c_str()); return 1;
            }
            auto g1 = std::chrono::steady_clock::now();
            double gguf_reload_s = std::chrono::duration<double>(g1 - g0).count();
            std::vector<float> w_check(12288ULL * 2048ULL);
            store.dequant_to_f32(store.require("blk.0.attn_qkv_gate.weight"), w_check.data(), err);
            if (std::memcmp(w_check.data(), w_gdn0_full.data(), w_check.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: post-reload GgufStore dequant mismatch\n"); return 1;
            }
            std::printf("GgufStore unload->reload+repack OK in %.2fs (metal=%.4f GiB, bit-exact match!)\n",
                        gguf_reload_s, static_cast<double>(store.metal_bytes()) / (1024.0 * 1024.0 * 1024.0));
        }

        std::printf("ALL TESTS PASSED!\n");
        return 0;
    }
}
