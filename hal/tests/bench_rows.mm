// Speed of target steps by number of rows, and of prompts. Loads the model, see scripts/check --model for the path.
//
//   make -C hal build/bench_rows
//   hal/build/bench_rows <model dir> <metallib> <token id file> [steps|exact|stages|chunks|prefill|all] [max rows list, e.g. 1,2,4,8]
//
// steps:   replays the greedy continuation of the prompt with M rows a step and compares every token and logit with
//          the one-row run. Then it replays it with wrong proposals, which must leave no trace in the state.
// exact:   every step of M rows from the serial run's state, compared with it.
// cross:   the same with states and replies of master's kernels.
// stages:  GPU time of each part of a step, from timestamps around one encoder a part.
// prefill: tokens a second of the whole prompt.
// m1:      stages and exact for each set of kernels, for a run of a few minutes.
// ROWS_STAGES=a,b,... repeats the measurements with each of these sets of kernels (Q4_ROWS). BENCH_PAUSE_MS waits before each step.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>
#define private public
#include "../src/qwen4_engine.hpp"
#undef private
#include "../src/qwen4_engine.mm"

using namespace q4hal;

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Bench {
    Qwen4Engine eng;
    std::vector<uint32_t> prompt;
    std::vector<uint32_t> pages[2];
    std::vector<uint32_t> gen;   // gen[0] follows the prompt
    std::vector<float> gen_logit; // top logit of the step that gave gen[i + 1]
    std::string err;

    void must(q4_status_t st, const char *what) {
        if (st == Q4_OK) return;
        printf("FAIL %s: %s\n", what, err.c_str());
        exit(1);
    }

    bool init(const std::string &dir, const char *metallib) {
        std::string s1 = dir + "/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
        std::string s2 = dir + "/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf";
        if (::access(s1.c_str(), R_OK) != 0) {
            s1 = dir + "/Qwen4-35B-A3B-uncensored-IQ4_XS-no-ple.gguf";
            s2 = dir + "/ple-Qwen4-35B-A3B-uncensored-Q4_0.gguf";
        }
        const std::string dr = dir + "/draft";
        q4_hal_config_t cfg{};
        cfg.gguf_shard1_path = s1.c_str();
        cfg.gguf_shard2_path = s2.c_str();
        cfg.draft_dir_path = dr.c_str();
        cfg.metallib_path = metallib;
        cfg.max_kv_pages = 1536;
        cfg.max_state_slots = 4;
        cfg.enable_dflash = ::access((dr + "/model.safetensors").c_str(), R_OK) == 0 ? 1u : 0u;
        cfg.metal_budget_bytes = uint64_t(std::getenv("Q4_REPEAT_LAYERS") ? 5 : 25) << 30;
        if (const char *gb = std::getenv("EXPERT_MEMORY_GB")) cfg.expert_memory_bytes = uint64_t(std::atof(gb) * (1ULL << 30));
        q4_model_info_t info{};
        const double t0 = now_ms();
        must(eng.init(cfg, &info, err), "init");
        q4_residency_t res{};
        must(eng.acquire_residency(&res, err), "acquire_residency");
        // The first decode waits for weights that still stream in.
        for (int i = 0; i < 600; ++i) {
            if (!eng.impl_->bg_wire_running.load() && !eng.impl_->core_prefetch_active.load()) break;
            usleep(100000);
        }
        printf("loaded in %.1f s, metal %.2f GiB\n", (now_ms() - t0) / 1000.0, [eng.impl_->device currentAllocatedSize] / 1073741824.0);
        for (uint32_t p = 0; p < 768; ++p) pages[0].push_back(p);
        for (uint32_t p = 768; p < 1536; ++p) pages[1].push_back(p);
        return true;
    }

    double prefill(uint32_t slot, uint32_t *first) {
        must(eng.reset_slot(slot), "reset");
        q4_prefill_req_t r{};
        r.slot_id = slot;
        r.n_tokens = uint32_t(prompt.size());
        r.tokens = prompt.data();
        r.n_kv_pages = uint32_t(pages[slot & 1].size());
        r.kv_pages = pages[slot & 1].data();
        r.want_logits = 1;
        r.prev_token_1 = r.prev_token_2 = eng.impl_->store.dims().pad_token_id;
        r.top_k = 1;
        r.top_p = 1.0f;
        q4_prefill_out_t o{};
        const double t0 = now_ms();
        must(eng.prefill(r, &o, err), "prefill");
        if (first) *first = o.next_token;
        return now_ms() - t0;
    }

    uint32_t token_at(int64_t pos) const { // token at a position of prompt + continuation
        if (pos < 0) return 0;
        return size_t(pos) < prompt.size() ? prompt[size_t(pos)] : gen[size_t(pos) - prompt.size()];
    }

    q4_decode_lane_t lane(uint32_t slot, uint32_t i, uint32_t rows) const {
        q4_decode_lane_t ln{};
        ln.slot_id = slot;
        ln.pos = uint32_t(prompt.size()) + i;
        ln.n_tokens = rows;
        for (uint32_t k = 0; k < rows; ++k) ln.tokens[k] = gen[i + k];
        ln.prev_token_1 = token_at(int64_t(ln.pos) - 1);
        ln.prev_token_2 = token_at(int64_t(ln.pos) - 2);
        ln.n_kv_pages = uint32_t(pages[slot & 1].size());
        ln.kv_pages = pages[slot & 1].data();
        ln.top_k = 1;
        ln.top_p = 1.0f;
        return ln;
    }

    void serial(uint32_t n) {
        uint32_t first = 0;
        prefill(0, &first);
        gen.assign(1, first);
        gen_logit.clear();
        std::vector<double> ms;
        const double t0 = now_ms();
        for (uint32_t i = 0; i < n; ++i) {
            q4_decode_lane_t ln = lane(0, i, 1);
            q4_decode_out_t o{};
            const double t = now_ms();
            must(eng.decode_batch(&ln, 1, &o, err), "decode");
            ms.push_back(now_ms() - t);
            gen.push_back(o.lanes[0].emitted_tokens[0]);
            gen_logit.push_back(o.lanes[0].top_logit);
        }
        printf("serial: %.2f ms a step (median), %.1f tok/s over %u tokens\n", median(ms), n * 1000.0 / (now_ms() - t0), n);
    }

    // Replays gen with M rows a step over one or two lanes. wrong > 0 corrupts the proposal at that row, so the step keeps
    // only the rows before it.
    void replay(uint32_t M, uint32_t lanes_n, uint32_t wrong) {
        const uint32_t rows = M / lanes_n;
        for (uint32_t l = 0; l < lanes_n; ++l) prefill(l, nullptr);
        std::vector<double> ms;
        uint32_t i = 0, diff = 0, checked = 0;
        double max_gap = 0.0;
        while (i + rows + 1 < gen.size()) {
            q4_decode_lane_t ln[2] = {lane(0, i, rows), lane(1, i, rows)};
            if (wrong && wrong < rows) {
                for (uint32_t l = 0; l < lanes_n; ++l) {
                    for (uint32_t k = wrong; k < rows; ++k) ln[l].tokens[k] = (gen[i + k] + 977u) % 200000u;
                }
            }
            q4_decode_out_t o{};
            const double t = now_ms();
            must(eng.decode_batch(ln, lanes_n, &o, err), "decode");
            ms.push_back(now_ms() - t);
            const uint32_t want = (wrong && wrong < rows) ? wrong : rows;
            for (uint32_t l = 0; l < lanes_n; ++l) {
                const q4_decode_lane_out_t &lo = o.lanes[l];
                for (uint32_t k = 0; k < std::min(want, lo.emitted_count); ++k) {
                    ++checked;
                    if (lo.emitted_tokens[k] != gen[i + k + 1]) {
                        if (diff < 4) printf("    M=%u token %u: %u instead of %u, logit %.4f against %.4f\n", M, i + k + 1,
                                             lo.emitted_tokens[k], gen[i + k + 1], lo.top_logit, gen_logit[i + k]);
                        ++diff;
                    }
                }
                if (lo.emitted_count == want) {
                    max_gap = std::max(max_gap, std::fabs(double(lo.top_logit) - gen_logit[i + want - 1]));
                }
                if (lo.emitted_count < want && lanes_n == 1) { // near tie: go on from the last common token
                    i += lo.emitted_count ? lo.emitted_count - 1 : 0;
                }
            }
            if (o.lanes[0].emitted_count < want) break;
            i += want;
        }
        printf("rows %2u (%u lane%s%s): %6.2f ms a step (median of %zu), %5.2f ms a row; %u of %u tokens differ, top logit off by at most %.4f\n",
               M, lanes_n, lanes_n > 1 ? "s" : "", wrong ? ", wrong proposals" : "", median(ms), ms.size(), median(ms) / M,
               diff, checked, max_gap);
    }

    // Every step of M rows starts from the state of the serial run, so that differences do not add up from step to step. Also
    // takes a step whose proposals are wrong from the middle on, and compares the step after it. A model whose logits lie
    // close together needs this: there one different rounding changes the whole reply.
    // With from, the serial run and every state are those of other kernels, set from: gen has to come from them too.
    void isolated(uint32_t M, const uint32_t *from = nullptr) {
        const uint32_t right = std::max(1u, M / 2), own = eng.impl_->rows_stages;
        const auto use = [&](uint32_t set) {
            if (eng.impl_->rows_stages == set) return;
            eng.impl_->discard_preencoded();
            eng.impl_->rows_stages = set;
        };
        if (from) use(*from);
        prefill(0, nullptr);
        std::vector<double> off, after;
        uint32_t differ = 0, checked = 0, after_differ = 0;
        double widest = 0.0;
        const auto take = [&](uint32_t slot, uint32_t i, uint32_t rows, uint32_t good) {
            q4_decode_lane_t ln = lane(slot, i, rows);
            ln.kv_pages = pages[0].data();
            for (uint32_t k = good; k < rows; ++k) ln.tokens[k] = (gen[i + k] + 977u) % 200000u;
            q4_decode_out_t o{};
            must(eng.decode_batch(&ln, 1, &o, err), "decode");
            return o.lanes[0];
        };
        for (uint32_t i = 0; i + M + 1 < gen.size(); i += M) {
            must(eng.copy_slot(0, 1), "copy");
            use(own);
            const q4_decode_lane_out_t a = take(1, i, M, M);
            const uint32_t last = a.emitted_count - 1;
            checked += a.emitted_count;
            off.push_back(std::fabs(double(a.top_logit) - gen_logit[i + last]));
            if (a.emitted_tokens[last] != gen[i + last + 1]) { ++differ; widest = std::max(widest, off.back()); }
            must(eng.copy_slot(0, 1), "copy");
            const q4_decode_lane_out_t c = take(1, i, M, right);
            if (c.emitted_count == right && c.emitted_tokens[right - 1] == gen[i + right]) {
                const q4_decode_lane_out_t d = take(1, i + right, 1, 1);
                after.push_back(std::fabs(double(d.top_logit) - gen_logit[i + right]));
                after_differ += d.emitted_tokens[0] != gen[i + right + 1];
            }
            if (from) use(*from);
            for (uint32_t k = 0; k < M; ++k) take(0, i + k, 1, 1);
        }
        use(own);
        printf("rows %2u from the serial state: top logit off by %.5f (median), %.4f (most); %u of %u tokens differ, their logits by at most %.4f. "
               "After wrong proposals: %.5f, %.4f; %u of %zu differ\n", M, median(off), *std::max_element(off.begin(), off.end()), differ, checked,
               widest, median(after), after.empty() ? 0.0 : *std::max_element(after.begin(), after.end()), after_differ, after.size());
    }

    void stages(uint32_t M, bool prompt_chunk) {
        Qwen4Engine::Impl &s = *eng.impl_;
        const uint32_t lanes_n = (!prompt_chunk && M > 8) ? 2 : 1;
        for (uint32_t l = 0; l < lanes_n; ++l) prefill(l, nullptr);
        s.discard_preencoded();
        s.drain_async();
        const uint32_t pos = prompt_chunk ? 0u : uint32_t(prompt.size());
        const uint32_t rows = M / lanes_n;
        Q4LaneDesc d[2] = {};
        GgufStore::PleLaneSpan sp[2];
        uint32_t *tok = static_cast<uint32_t *>([s.buf_token_ids contents]);
        uint32_t *pt = static_cast<uint32_t *>([s.buf_page_tables contents]);
        uint32_t cursor = 0;
        for (uint32_t l = 0; l < lanes_n; ++l) {
            d[l].slot_id = l;
            d[l].row_offset = l * rows;
            d[l].n_tokens = d[l].accepted = rows;
            d[l].start_pos = pos;
            d[l].n_kv_pages = uint32_t(pages[l].size());
            d[l].page_offset = cursor;
            std::copy(pages[l].begin(), pages[l].end(), pt + cursor);
            cursor += d[l].n_kv_pages;
            for (uint32_t k = 0; k < rows; ++k) tok[l * rows + k] = token_at(int64_t(pos) + k);
            sp[l] = GgufStore::PleLaneSpan{tok + l * rows, rows, token_at(int64_t(pos) - 2), token_at(int64_t(pos) - 1),
                                           static_cast<uint16_t *>([s.buf_ple_fp16 contents]) + size_t(l) * rows * Q4_HIDDEN};
        }
        std::memcpy([s.buf_lanes contents], d, lanes_n * sizeof(Q4LaneDesc));
        if (prompt_chunk) {
            s.store.gather_ple_fp16(tok, M, 0, 0, static_cast<uint16_t *>([s.buf_ple_fp16 contents]));
        } else {
            s.store.gather_ple_fp16_batch(sp, lanes_n);
        }
        const bool sparse = pos + rows > 2048u;
        const bool direct = prompt_chunk || rows == 1;

        NSError *e = nil;
        id<MTLCounterSet> ts = nil;
        for (id<MTLCounterSet> cs in s.device.counterSets) {
            if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = cs;
        }
        MTLCounterSampleBufferDescriptor *cd = [MTLCounterSampleBufferDescriptor new];
        cd.counterSet = ts;
        cd.storageMode = MTLStorageModeShared;
        cd.sampleCount = 2048;
        // Without timestamps (a virtual GPU) every part runs for all layers in a command buffer of its own.
        id<MTLCounterSampleBuffer> sb = ts ? [s.device newCounterSampleBufferWithDescriptor:cd error:&e] : nil;

        std::map<std::string, std::vector<double>> per;
        std::vector<std::string> order;
        std::vector<double> whole, plain;
        const int reps = prompt_chunk ? 3 : std::getenv("BENCH_REPS") ? std::atoi(std::getenv("BENCH_REPS")) : 15;
        const useconds_t pause = std::getenv("BENCH_PAUSE_MS") ? useconds_t(std::atoi(std::getenv("BENCH_PAUSE_MS"))) * 1000u : 0u;
        for (int rep = 0; rep < reps; ++rep) {
            usleep(pause);
            std::vector<std::string> names;
            id<MTLCommandBuffer> cb = [s.queue commandBuffer];
            std::map<std::string, std::vector<std::function<void(id<MTLComputeCommandEncoder>)>>> alone;
            auto part = [&](const char *name, const std::function<void(id<MTLComputeCommandEncoder>)> &fn) {
                if (!sb) {
                    if (!alone.count(name) && !per.count(name)) order.push_back(name);
                    alone[name].push_back(fn);
                    return;
                }
                MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
                pd.sampleBufferAttachments[0].sampleBuffer = sb;
                pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = names.size() * 2;
                pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = names.size() * 2 + 1;
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDescriptor:pd];
                fn(enc);
                [enc endEncoding];
                names.push_back(name);
            };
            using E = id<MTLComputeCommandEncoder>;
            part("embed", [&](E enc) { s.encode_embed_hc_init(enc, M); });
            for (uint32_t L = 0; L < 40; ++L) {
                const LayerViews &lv = s.layers[L];
                if (lv.has_ple) part("ple", [=, &s](E enc) { s.encode_ple_layer(enc, lv, M, lanes_n, rows, direct); });
                part("hyper-connections", [=, &s](E enc) {
                    s.encode_hc_mix(enc, lv.hc_attn_norm, lv.hc_attn_down_inject, lv.hc_attn_up, M, L > 0 && !lv.has_ple, true, s.buf_mixed);
                });
                if (!lv.is_qsa) {
                    part("gdn projections in", [=, &s](E enc) {
                        s.encode_linear(enc, lv.attn_qkv_gate, s.buf_mixed, 0, s.buf_qkv_gate, 0, M, 12288u, Q4_HIDDEN);
                        s.encode_linear(enc, lv.ssm_beta_alpha, s.buf_mixed, 0, s.buf_beta_alpha, 0, M, 64u, Q4_HIDDEN);
                    });
                    part("gdn scan", [=, &s](E enc) { s.encode_gdn_mixer_core(enc, lv, M, lanes_n, rows, direct); });
                    part("gdn projection out", [=, &s](E enc) {
                        s.encode_linear(enc, lv.ssm_out, s.buf_mixer_out, 0, s.buf_branch, 0, M, Q4_HIDDEN, 4096u);
                    });
                } else {
                    part("attention projections", [=, &s](E enc) {
                        s.encode_linear(enc, lv.attn_q, s.buf_mixed, 0, s.buf_qkv_gate, 0, M, 8192u, Q4_HIDDEN);
                        s.encode_linear(enc, lv.attn_k, s.buf_mixed, 0, s.buf_qsa_k, 0, M, 512u, Q4_HIDDEN);
                        s.encode_linear(enc, lv.attn_v, s.buf_mixed, 0, s.buf_qsa_v, 0, M, 512u, Q4_HIDDEN);
                        id<MTLBuffer> ik = direct ? s.buf_idx_k : s.buf_qsa_idxk_tape;
                        const uint64_t io = direct ? 0 : uint64_t(lv.qsa_idx) * s.max_decode_rows * Q4_INDEXER_DIM * sizeof(float);
                        s.encode_linear(enc, lv.idx_k_proj, s.buf_mixed, 0, ik, io, M, Q4_INDEXER_DIM, Q4_HIDDEN);
                        if (sparse) s.encode_linear(enc, lv.idx_q_proj, s.buf_mixed, 0, s.buf_idx_q, 0, M, Q4_INDEXER_HEADS * Q4_INDEXER_DIM, Q4_HIDDEN);
                    });
                    part("attention", [=, &s](E enc) { s.encode_qsa_mixer_core(enc, lv, M, lanes_n, sparse, direct); });
                    part("attention projections", [=, &s](E enc) {
                        s.encode_linear(enc, lv.attn_output, s.buf_mixer_out, 0, s.buf_branch, 0, M, Q4_HIDDEN, 4096u);
                    });
                }
                part("hyper-connections", [=, &s](E enc) {
                    s.encode_hc_mix(enc, lv.hc_ffn_norm, lv.hc_ffn_down_inject, lv.hc_ffn_up, M, true, true, s.buf_mixed);
                });
                part("router", [=, &s](E enc) { s.encode_moe_route(enc, lv, M); });
                part("experts", [=, &s](E enc) { s.encode_moe_routed(enc, lv, M); });
                part("shared expert", [=, &s](E enc) { s.encode_moe_shared(enc, lv, M); });
                if (L == 0 || L == 39) part("hyper-connections", [=, &s](E enc) { s.encode_hc_combine(enc, M); });
            }
            part("output streams", [=, &s](E enc) {
                s.encode_hc_mix(enc, s.tv_output_hc_norm, s.tv_output_hc_down, s.tv_output_hc_up, M, false, false, s.buf_mixed);
            });
            if (!prompt_chunk) {
                for (uint32_t r = 0; r < M; r += 8) {
                    part("head", [=, &s](E enc) { s.encode_lm_head_chunk(enc, s.buf_mixed, r, std::min(8u, M - r), false); });
                }
            }
            [cb commit];
            [cb waitUntilCompleted];
            for (auto &[name, fns] : alone) {
                double best = 1e9; // the least of a few, as other work on the machine only adds
                for (int k = 0; k < 3; ++k) {
                    id<MTLCommandBuffer> one = [s.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [one computeCommandEncoder];
                    for (auto &fn : fns) fn(enc);
                    [enc endEncoding];
                    [one commit];
                    [one waitUntilCompleted];
                    best = std::min(best, (one.GPUEndTime - one.GPUStartTime) * 1000.0);
                }
                per[name].push_back(best);
            }
            if (sb) {
            NSData *data = [sb resolveCounterRange:NSMakeRange(0, names.size() * 2)];
            const auto *t = static_cast<const MTLCounterResultTimestamp *>(data.bytes);
            std::map<std::string, double> sum;
            for (size_t i = 0; i < names.size(); ++i) {
                if (!per.count(names[i]) && !sum.count(names[i])) order.push_back(names[i]);
                sum[names[i]] += double(t[i * 2 + 1].timestamp - t[i * 2].timestamp) / 1e6;
            }
            for (auto &[k, v] : sum) per[k].push_back(v);
            }
            whole.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1000.0);

            // The same step in one encoder, as the engine runs it.
            id<MTLCommandBuffer> cb2 = [s.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            s.encode_embed_hc_init(enc, M);
            for (uint32_t L = 0; L < 40; ++L) s.encode_layer_gpu(enc, L, M, lanes_n, rows, sparse, direct);
            s.encode_hc_mix(enc, s.tv_output_hc_norm, s.tv_output_hc_down, s.tv_output_hc_up, M, false, false, s.buf_mixed);
            if (!prompt_chunk) {
                for (uint32_t r = 0; r < M; r += 8) s.encode_lm_head_chunk(enc, s.buf_mixed, r, std::min(8u, M - r), false);
            }
            [enc endEncoding];
            [cb2 commit];
            [cb2 waitUntilCompleted];
            plain.push_back((cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0);
        }
        // Distinct experts of the last layer, as a measure of how much the rows share.
        const auto *ids = static_cast<const uint32_t *>([s.buf_exp_ids contents]);
        std::set<uint32_t> distinct(ids, ids + M * 8);
        double total = 0.0;
        for (auto &[k, v] : per) total += median(v);
        printf("%s %4u rows: GPU %.2f ms in one encoder, %.2f ms split, parts sum to %.2f; %zu distinct experts of %u in the last layer\n",
               prompt_chunk ? "prompt chunk," : "step,", M, median(plain), median(whole), total, distinct.size(), M * 8);
        for (const std::string &k : order) printf("    %-22s %8.2f ms\n", k.c_str(), median(per[k]));
    }
};

} // namespace

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 4) { printf("usage: bench_rows <model dir> <metallib> <token ids> [mode] [rows,...]\n"); return 2; }
    const std::string mode = argc > 4 ? argv[4] : "all";
    std::vector<uint32_t> rows;
    for (const char *p = argc > 5 ? argv[5] : "2,4,8,16"; p && *p;) {
        rows.push_back(uint32_t(strtoul(p, const_cast<char **>(&p), 10)));
        if (*p == ',') ++p;
    }
    Bench b;
    if (FILE *f = fopen(argv[3], "r")) {
        unsigned id = 0;
        while (fscanf(f, "%u", &id) == 1) b.prompt.push_back(id);
        fclose(f);
    }
    if (b.prompt.empty()) { printf("no tokens in %s\n", argv[3]); return 2; }
    @autoreleasepool {
        b.init(argv[1], argv[2]);
        printf("prompt %zu tokens\n", b.prompt.size());
        std::vector<uint32_t> sets; // kernels to use, see RowsStage; all of them by default
        for (const char *e = std::getenv("ROWS_STAGES"); e && *e;) {
            sets.push_back(uint32_t(strtoul(e, const_cast<char **>(&e), 0)));
            if (*e == ',') ++e;
        }
        if (sets.empty()) sets.push_back(b.eng.impl_->rows_stages);
        b.serial(16);
        b.serial(mode == "prefill" ? 16 : 96);
        for (size_t k = 0; k < sets.size(); ++k) {
        if (sets.size() > 1) printf("== kernels %#x\n", sets[k]);
        b.eng.impl_->discard_preencoded();
        b.eng.impl_->rows_stages = sets[k];
        if (k > 0 && mode != "stages" && mode != "chunks") b.serial(mode == "prefill" ? 16 : 96);
        if (mode == "prefill" || mode == "all") {
            std::vector<double> ms;
            for (int i = 0; i < 4; ++i) ms.push_back(b.prefill(0, nullptr));
            printf("prompt: %.1f tok/s (median of 4)\n", b.prompt.size() * 1000.0 / median(ms));
        }
        if (mode == "steps" || mode == "all") {
            for (uint32_t m : rows) {
                if (m < 2) continue;
                const uint32_t lanes = m > 8 ? 2 : 1;
                b.replay(m, lanes, 0);
                b.replay(m, lanes, std::max(1u, m / lanes / 2));
            }
        }
        if (mode == "exact" || mode == "all" || (mode == "m1" && k == 0)) {
            for (uint32_t m : rows) b.isolated(m);
        }
        if (mode == "cross") {
            const uint32_t master = 0u, own = b.eng.impl_->rows_stages;
            b.eng.impl_->discard_preencoded();
            b.eng.impl_->rows_stages = master;
            b.serial(96);
            // The reply's first token and logit after a prompt read by either.
            const uint32_t first = b.gen[0];
            uint32_t other = 0;
            b.eng.impl_->discard_preencoded();
            b.eng.impl_->rows_stages = own;
            b.prefill(1, &other);
            printf("first token after the prompt: %u, with master's kernels %u\n", other, first);
            for (uint32_t m : rows) b.isolated(m, &master);
        }
        if (mode == "m1") {
            for (uint32_t m : rows) if (k < 2 || m == 1) b.stages(m, false);
            if (k < 2) b.stages(1024u, true);
        }
        if (mode == "stages" || mode == "all") {
            for (uint32_t m : rows) b.stages(m, false);
        }
        if (mode == "chunks" || mode == "all") {
            for (uint32_t m : {256u, 1024u}) {
                if (b.prompt.size() >= m && m <= Qwen4Engine::Impl::kMaxM) b.stages(m, true);
            }
        }
        }
        b.eng.shutdown();
    }
    return 0;
}

