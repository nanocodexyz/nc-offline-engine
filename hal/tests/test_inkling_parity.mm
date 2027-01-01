// Greedy parity of the Inkling backend with a reference run, through the C interface.
//
//   test_inkling_parity --model M.gguf --metallib qwen4.metallib --tokens prompt.tok [--ref out.ref] [-n 128]
//                       [--loops N] [--chunk 1024] [--pages 2048]
//
// The prompt is a list of token ids. A reference line reads "step token id:logit id:logit ...", best first. Every step
// is fed the reference token, so one flipped tie does not hide what follows; each difference is printed with the
// reference's gap between its two best logits.
#include "qwen4_hal.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct RefStep {
    uint32_t token = 0;
    std::vector<std::pair<uint32_t, float>> top;
};

int main(int argc, char **argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    const auto num = [&](const char *k, uint32_t d) { return a.count(k) ? static_cast<uint32_t>(std::atoi(a[k].c_str())) : d; };
    std::vector<uint32_t> prompt;
    {
        std::ifstream f(a["--tokens"]);
        uint32_t t;
        while (f >> t) prompt.push_back(t);
    }
    std::vector<RefStep> ref;
    if (a.count("--ref")) {
        std::ifstream f(a["--ref"]);
        std::string line;
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            RefStep r;
            int step;
            std::string item;
            ss >> step >> r.token;
            while (ss >> item) {
                const size_t c = item.find(':');
                r.top.push_back({static_cast<uint32_t>(std::stoul(item.substr(0, c))), std::stof(item.substr(c + 1))});
            }
            ref.push_back(r);
        }
    }
    uint32_t n = num("-n", ref.empty() ? 32 : static_cast<uint32_t>(ref.size()));
    if (!ref.empty()) n = std::min<uint32_t>(n, static_cast<uint32_t>(ref.size()));
    if (prompt.empty()) {
        fprintf(stderr, "no prompt tokens\n");
        return 2;
    }

    q4_hal_config_t cfg{};
    cfg.gguf_shard1_path = a["--model"].c_str();
    cfg.metallib_path = a["--metallib"].c_str();
    cfg.max_kv_pages = num("--pages", static_cast<uint32_t>((prompt.size() + n) / Q4_KV_PAGE_TOKENS + 2));
    cfg.max_state_slots = 4;
    cfg.loop_count = num("--loops", 0);
    q4_hal_t *hal = nullptr;
    q4_model_info_t info{};
    char err[512] = {};
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto ms = [&](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(now() - t).count(); };
    auto t0 = now();
    if (q4_hal_create(&cfg, &hal, &info, err, sizeof(err)) != Q4_OK) {
        fprintf(stderr, "create: %s\n", err);
        return 1;
    }
    printf("loaded in %.0f ms: vocab %u, %u visits (%u full, %u sliding), weights %.2f GiB, kv pool %.2f GiB, state pool %.2f GiB, total %.2f GiB\n",
           ms(t0), info.vocab_size, info.num_layers, info.num_qsa_layers, info.num_gdn_layers, info.weights_bytes / 1073741824.0,
           info.kv_pool_bytes / 1073741824.0, info.state_pool_bytes / 1073741824.0, info.total_metal_bytes / 1073741824.0);
    q4_residency_t res{};
    q4_hal_acquire_residency(hal, &res, err, sizeof(err));

    // Pages in reverse order, so a wrong page lookup cannot go unnoticed.
    std::vector<uint32_t> pages;
    for (uint32_t i = 0; i < cfg.max_kv_pages; ++i) pages.push_back(cfg.max_kv_pages - 1 - i);
    const uint32_t chunk = num("--chunk", 1024);
    q4_prefill_out_t po{};
    t0 = now();
    for (uint32_t p = 0; p < prompt.size(); p += chunk) {
        q4_prefill_req_t r{};
        r.start_pos = p;
        r.n_tokens = std::min<uint32_t>(chunk, static_cast<uint32_t>(prompt.size()) - p);
        r.tokens = prompt.data() + p;
        r.n_kv_pages = static_cast<uint32_t>(pages.size());
        r.kv_pages = pages.data();
        r.want_logits = p + r.n_tokens == prompt.size();
        if (q4_hal_prefill(hal, &r, &po, err, sizeof(err)) != Q4_OK) {
            fprintf(stderr, "prefill: %s\n", err);
            return 1;
        }
    }
    const double pf = ms(t0);
    uint32_t same = 0, flips_over = 0;
    double max_logit_diff = 0.0;
    std::vector<uint32_t> out;
    const auto check = [&](uint32_t step, uint32_t tok, float logit) {
        out.push_back(tok);
        if (step >= ref.size()) return tok;
        const RefStep &r = ref[step];
        float at = NAN;
        for (auto &t : r.top) if (t.first == tok) at = t.second;
        if (tok == r.token) {
            ++same;
            max_logit_diff = std::max(max_logit_diff, std::fabs(double(logit) - r.top[0].second));
        } else {
            printf("step %u: got %u (our logit %.4f, reference gives it %.4f), reference has %u at %.4f, reference gap %.4f\n", step, tok,
                   logit, at, r.token, r.top[0].second, r.top[0].second - at);
            if (!(r.top[0].second - at < 0.25f)) ++flips_over;
        }
        return r.token;
    };
    uint32_t next = check(0, po.next_token, po.top_logit);
    t0 = now();
    for (uint32_t i = 1; i < n; ++i) {
        q4_decode_lane_t l{};
        l.pos = static_cast<uint32_t>(prompt.size()) + i - 1;
        l.n_tokens = 1;
        l.tokens[0] = next;
        l.n_kv_pages = static_cast<uint32_t>(pages.size());
        l.kv_pages = pages.data();
        static q4_decode_out_t d;
        if (q4_hal_decode_batch(hal, &l, 1, &d, err, sizeof(err)) != Q4_OK) {
            fprintf(stderr, "decode: %s\n", err);
            return 1;
        }
        next = check(i, d.lanes[0].emitted_tokens[0], d.lanes[0].top_logit);
    }
    const double dec = ms(t0);
    if (ref.empty()) {
        for (uint32_t t : out) printf("%u ", t);
        printf("\n");
    } else {
        printf("tokens equal to the reference: %u of %u, largest difference of the top logit %.4f, differences over a 0.25 gap: %u\n", same, n,
               max_logit_diff, flips_over);
    }
    printf("prompt %zu tokens: prefill %.1f tok/s; decode %.2f tok/s\n", prompt.size(), prompt.size() / pf * 1000.0,
           n > 1 ? (n - 1) / dec * 1000.0 : 0.0);
    q4_hal_destroy(hal);
    return flips_over ? 1 : 0;
}
