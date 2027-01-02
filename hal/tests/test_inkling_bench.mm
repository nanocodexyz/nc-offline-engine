// Speed of the Inkling backend through the C interface.
//   test_inkling_bench --model M.gguf --metallib qwen4.metallib --tokens p.tok [--lanes 1] [-n 128] [--loops N]
//   ... --rows 2,4,8        also steps of that many rows, replaying the decoded tokens as drafts
// Every lane gets the prompt with a different first token, so nothing is shared. Prompts run one after another, as the
// scheduler does it; decode steps all lanes together.
#include "qwen4_hal.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    const auto num = [&](const char *k, uint32_t d) { return a.count(k) ? static_cast<uint32_t>(std::atoi(a[k].c_str())) : d; };
    std::vector<uint32_t> prompt;
    std::ifstream f(a["--tokens"]);
    for (uint32_t t; f >> t;) prompt.push_back(t);
    const uint32_t lanes = std::clamp(num("--lanes", 1), 1u, 8u), n = num("-n", 128), P = static_cast<uint32_t>(prompt.size());
    if (P == 0) return 2;
    const uint32_t per_lane = (P + n) / Q4_KV_PAGE_TOKENS + 2;
    q4_hal_config_t cfg{};
    cfg.gguf_shard1_path = a["--model"].c_str();
    cfg.metallib_path = a["--metallib"].c_str();
    cfg.max_kv_pages = per_lane * lanes;
    cfg.max_state_slots = lanes + 2u;
    cfg.loop_count = num("--loops", 0);
    q4_hal_t *hal = nullptr;
    q4_model_info_t info{};
    char err[512] = {};
    const auto fail = [&](const char *what) {
        fprintf(stderr, "%s: %s\n", what, err);
        exit(1);
    };
    if (q4_hal_create(&cfg, &hal, &info, err, sizeof(err)) != Q4_OK) fail("create");
    q4_residency_t r{};
    if (q4_hal_acquire_residency(hal, &r, err, sizeof(err)) != Q4_OK) fail("residency");
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    std::vector<std::vector<uint32_t>> pages(lanes);
    std::vector<uint32_t> next(lanes);
    double prefill_ms = 0.0;
    for (int round = 0; round < 2; ++round) { // the first round warms up
        prefill_ms = 0.0;
        for (uint32_t l = 0; l < lanes; ++l) {
            pages[l].clear();
            for (uint32_t i = 0; i < per_lane; ++i) pages[l].push_back(l * per_lane + i);
            if (q4_hal_reset_slot(hal, l) != Q4_OK) fail("reset");
            std::vector<uint32_t> p = prompt;
            p[0] = 1000 + l;
            const auto t0 = Clock::now();
            for (uint32_t at = 0; at < P; at += 1024) {
                q4_prefill_req_t q{};
                q4_prefill_out_t o{};
                q.slot_id = l;
                q.start_pos = at;
                q.n_tokens = std::min(1024u, P - at);
                q.tokens = p.data() + at;
                q.kv_pages = pages[l].data();
                q.n_kv_pages = per_lane;
                q.want_logits = at + q.n_tokens == P;
                if (q4_hal_prefill(hal, &q, &o, err, sizeof(err)) != Q4_OK) fail("prefill");
                next[l] = o.next_token;
            }
            prefill_ms += ms(t0);
        }
    }
    std::vector<double> steps;
    std::vector<uint32_t> widths;
    {
        std::stringstream ss(a["--rows"]);
        for (std::string w; std::getline(ss, w, ',');) widths.push_back(static_cast<uint32_t>(std::atoi(w.c_str())));
    }
    if (!widths.empty() && q4_hal_copy_slot(hal, 0, lanes) != Q4_OK) fail("copy");
    std::vector<uint32_t> said = {next[0]};
    std::vector<float> logit; // of said[i + 1], decoded one row at a time
    static q4_decode_out_t out;
    for (uint32_t i = 0; i < n; ++i) {
        std::vector<q4_decode_lane_t> d(lanes);
        for (uint32_t l = 0; l < lanes; ++l) {
            d[l].slot_id = l;
            d[l].pos = P + i;
            d[l].n_tokens = 1;
            d[l].tokens[0] = next[l];
            d[l].kv_pages = pages[l].data();
            d[l].n_kv_pages = per_lane;
        }
        const auto t0 = Clock::now();
        if (q4_hal_decode_batch(hal, d.data(), lanes, &out, err, sizeof(err)) != Q4_OK) fail("decode");
        steps.push_back(ms(t0));
        for (uint32_t l = 0; l < lanes; ++l) next[l] = out.lanes[l].emitted_tokens[0];
        said.push_back(next[0]);
        logit.push_back(out.lanes[0].top_logit);
    }
    double sum = 0.0;
    for (double s : steps) sum += s;
    std::sort(steps.begin(), steps.end());
    q4_hal_stats_t st{};
    q4_hal_stats(hal, &st);
    printf("lanes %u, prompt %u, %u visits: prefill %.1f tok/s, decode %.2f tok/s together, %.2f per lane (step median %.2f ms), metal %.2f GiB\n",
           lanes, P, info.num_layers, P * lanes / prefill_ms * 1000.0, n * lanes / sum * 1000.0, n / sum * 1000.0, steps[steps.size() / 2],
           st.metal_allocated_bytes / 1073741824.0);
    for (uint32_t w : widths) {
        std::vector<double> t;
        uint32_t accepted = 0, offered = 0;
        for (int round = 0; round < 2; ++round) {
            if (q4_hal_copy_slot(hal, lanes, lanes + 1u) != Q4_OK) fail("copy");
            for (uint32_t i = 0; i + w < said.size();) {
                q4_decode_lane_t d{};
                d.slot_id = lanes + 1u;
                d.pos = P + i;
                d.n_tokens = w;
                std::copy_n(said.begin() + i, w, d.tokens);
                d.kv_pages = pages[0].data();
                d.n_kv_pages = per_lane;
                const auto t0 = Clock::now();
                if (q4_hal_decode_batch(hal, &d, 1, &out, err, sizeof(err)) != Q4_OK) fail("decode");
                if (i > 0) t.push_back(ms(t0));
                const uint32_t got = out.lanes[0].accepted_count;
                accepted += got;
                offered += w - 1u;
                if (got + 1u < w && round == 0) {
                    printf("     %u rows: step %u gives %u at %.4f, one row at a time it was %u at %.4f\n", w, i + got, out.lanes[0].emitted_tokens[got],
                           out.lanes[0].top_logit, said[i + got + 1u], logit[i + got]);
                }
                i += got + 1u; // the state holds the accepted rows only
            }
        }
        std::sort(t.begin(), t.end());
        printf("  %2u rows: step median %.2f ms, %.2fx one row, %u of %u drafts accepted\n", w, t[t.size() / 2], t[t.size() / 2] / steps[steps.size() / 2],
               accepted, offered);
    }
    q4_hal_destroy(hal);
    return 0;
}
