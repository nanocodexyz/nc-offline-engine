// Costs and replies of speculative steps of the Inkling backend on the real model.
//   test_inkling_draft --model M.gguf --metallib qwen4.metallib --tokens a.tok,b.tok [--draft DIR] [-n 128] [--rows 1,2,3,4,8] [--drafts 3,7,9] [--splits 3,6,12]
// --drafts runs the drafter with that many tokens per step and compares the reply with the serial one. 0 drafts none,
// 9 as many as pay by --costs ms,ms,...: 1 to 8 rows, then the draft. After --rows 1,2,3,4,5,6,7,8 and --splits 0 it
// goes by what those took.
// --splits times the drafter alone after the prompt, with its attention in so many parts (0: its own choice).
// --rows times steps of that many rows whose drafts are the serial reply itself, and compares every token with it.
#include "qwen4_hal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using Tokens = std::vector<uint32_t>;
using Clock = std::chrono::steady_clock;

static q4_hal_t *hal = nullptr;

// The chance that the target accepts the first k + 1 tokens of the best path, and the path.
struct Path {
    Tokens tokens;
    std::vector<double> chance;
};

static Path best_path(const q4_draft_lattice_t &l) {
    static const double intercept[] = {0.15, -0.22, -0.32, -0.46, -0.50, -0.58, -0.55}; // fitted on 16 replies of this model
    Path out;
    double all = 1.0;
    for (uint32_t p = 0, i = 0; p < l.n_positions; ++p) {
        const float *row = l.score[p][i];
        i = static_cast<uint32_t>(std::max_element(row, row + Q4_DRAFT_CANDIDATES) - row);
        double sum = 0.0;
        for (uint32_t j = 0; j < Q4_DRAFT_CANDIDATES; ++j) sum += std::exp(double(row[j]) - row[i]);
        const double q = std::clamp(1.0 / sum, 1e-6, 1.0 - 1e-6);
        all /= 1.0 + std::exp(-(0.61 * std::log(q / (1.0 - q)) + intercept[p]));
        out.tokens.push_back(l.token[p][i]);
        out.chance.push_back(all);
    }
    return out;
}
static char err[512];

static void must(q4_status_t st, const char *what) {
    if (st == Q4_OK) return;
    fprintf(stderr, "%s: %s\n", what, err);
    exit(1);
}

static double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

static double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static std::vector<std::string> split(const std::string &s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    for (std::string p; std::getline(ss, p, ',');) out.push_back(p);
    return out;
}

struct Run {
    Tokens prompt, pages;
    uint32_t pos = 0, next = 0;
};

static void start(Run &r) {
    must(q4_hal_reset_slot(hal, 0), "reset");
    const uint32_t P = static_cast<uint32_t>(r.prompt.size());
    for (uint32_t at = 0; at < P; at += 1024) {
        q4_prefill_req_t q{};
        q4_prefill_out_t o{};
        q.start_pos = at;
        q.n_tokens = std::min(1024u, P - at);
        q.tokens = r.prompt.data() + at;
        q.kv_pages = r.pages.data();
        q.n_kv_pages = static_cast<uint32_t>(r.pages.size());
        q.want_logits = at + q.n_tokens == P;
        must(q4_hal_prefill(hal, &q, &o, err, sizeof(err)), "prefill");
        r.next = o.next_token;
    }
    r.pos = P;
}

static const q4_decode_lane_out_t &step(Run &r, const Tokens &draft) {
    static q4_decode_out_t out;
    q4_decode_lane_t l{};
    l.pos = r.pos;
    l.n_tokens = 1 + static_cast<uint32_t>(draft.size());
    l.tokens[0] = r.next;
    std::copy(draft.begin(), draft.end(), l.tokens + 1);
    l.kv_pages = r.pages.data();
    l.n_kv_pages = static_cast<uint32_t>(r.pages.size());
    must(q4_hal_decode_batch(hal, &l, 1, &out, err, sizeof(err)), "decode");
    const q4_decode_lane_out_t &o = out.lanes[0];
    r.pos += o.emitted_count;
    r.next = o.emitted_tokens[o.emitted_count - 1];
    return o;
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    const uint32_t n = a.count("-n") ? static_cast<uint32_t>(std::atoi(a["-n"].c_str())) : 128;
    std::vector<Tokens> prompts;
    size_t longest = 0;
    for (const std::string &p : split(a["--tokens"])) {
        std::ifstream f(p);
        Tokens t;
        for (uint32_t x; f >> x;) t.push_back(x);
        if (t.empty()) return 2;
        longest = std::max(longest, t.size());
        prompts.push_back(t);
    }
    if (prompts.empty()) return 2;
    q4_hal_config_t cfg{};
    cfg.gguf_shard1_path = a["--model"].c_str();
    cfg.metallib_path = a["--metallib"].c_str();
    cfg.max_kv_pages = static_cast<uint32_t>((longest + n) / Q4_KV_PAGE_TOKENS + 4);
    cfg.max_state_slots = 2;
    cfg.enable_dflash = a.count("--draft") ? 1u : 0u;
    cfg.draft_dir_path = a.count("--draft") ? a["--draft"].c_str() : nullptr;
    q4_model_info_t info{};
    must(q4_hal_create(&cfg, &hal, &info, err, sizeof(err)), "create");
    q4_residency_t res{};
    must(q4_hal_acquire_residency(hal, &res, err, sizeof(err)), "residency");
    std::vector<double> costs; // 1 to 8 rows, then the draft pass
    for (const std::string &c : split(a.count("--costs") ? a["--costs"] : "21.3,32.3,44,52.8,59.6,67.6,75.5,84.2,6")) costs.push_back(std::atof(c.c_str()));
    if (costs.size() != 9) return 2;
    for (const Tokens &p : prompts) {
        Run r;
        r.prompt = p;
        for (uint32_t i = 0; i < cfg.max_kv_pages; ++i) r.pages.push_back(i);
        start(r);
        Tokens serial = {r.next};
        std::vector<double> t1;
        while (serial.size() < n + 1) {
            const auto t0 = Clock::now();
            step(r, {});
            t1.push_back(ms(t0));
            serial.push_back(r.next);
        }
        printf("prompt %zu: serial step %.2f ms (%.1f tok/s)\n", p.size(), median(t1), 1000.0 / median(t1));
        std::vector<double> measured(9, 0.0);
        for (const std::string &parts : split(a["--splits"])) {
            if (parts == "0") unsetenv("INK_DRAFT_SPLITS");
            else setenv("INK_DRAFT_SPLITS", parts.c_str(), 1);
            std::vector<double> t;
            static q4_draft_lattice_t l;
            for (int i = 0; i < 24; ++i) {
                const auto t0 = Clock::now();
                must(q4_hal_draft_lattice(hal, 0, r.next, r.pos, 8, &l, err, sizeof(err)), "draft");
                if (i >= 4) t.push_back(ms(t0));
            }
            if (parts == "0") measured[8] = median(t);
            printf("  draft in %s parts: %.2f ms\n", parts.c_str(), median(t));
            unsetenv("INK_DRAFT_SPLITS");
        }
        for (const std::string &rows : split(a["--rows"])) {
            const uint32_t R = static_cast<uint32_t>(std::atoi(rows.c_str()));
            start(r);
            size_t at = 1, wrong = 0;
            std::vector<double> t;
            while (at + R <= serial.size()) {
                const Tokens d(serial.begin() + at, serial.begin() + at + R - 1);
                const auto t0 = Clock::now();
                const q4_decode_lane_out_t &o = step(r, d);
                t.push_back(ms(t0));
                if (o.emitted_count != R || r.next != serial[at + R - 1]) {
                    ++wrong;
                    break;
                }
                at += R;
            }
            printf("  %u rows: %.2f ms, %.2f of a serial step, %zu steps, agrees with serial up to token %zu%s\n", R, median(t),
                   median(t) / median(t1), t.size(), at, wrong ? " (differs)" : "");
            if (R >= 1 && R <= 8) measured[R - 1] = median(t);
        }
        const std::vector<double> by = *std::min_element(measured.begin(), measured.end()) > 0.0 ? measured : costs;
        for (const std::string &count : split(a["--drafts"])) {
            const uint32_t D = static_cast<uint32_t>(std::atoi(count.c_str()));
            start(r);
            Tokens got = {r.next};
            std::vector<double> t_draft, t_step;
            uint32_t hist[8] = {};
            const auto t0 = Clock::now();
            while (got.size() < n + 1) {
                Tokens d;
                if (D == 9) {
                    const auto t1 = Clock::now();
                    static q4_draft_lattice_t l;
                    must(q4_hal_draft_lattice(hal, 0, r.next, r.pos, 8, &l, err, sizeof(err)), "draft");
                    const Path p = best_path(l);
                    t_draft.push_back(ms(t1));
                    // The length with the most expected tokens for its time, the draft pass included
                    double tokens = 1.0, best = 1.0 / (by[0] + by[8]);
                    size_t keep = 0;
                    for (size_t k = 0; k < p.tokens.size(); ++k) {
                        tokens += p.chance[k];
                        if (tokens / (by[k + 1] + by[8]) > best) {
                            best = tokens / (by[k + 1] + by[8]);
                            keep = k + 1;
                        }
                    }
                    d.assign(p.tokens.begin(), p.tokens.begin() + keep);
                } else if (D > 0) {
                    const auto t1 = Clock::now();
                    uint32_t m = 0;
                    d.resize(8);
                    must(q4_hal_dflash_draft(hal, 0, r.next, r.pos, D + 1, d.data(), &m, err, sizeof(err)), "draft");
                    d.resize(m);
                    t_draft.push_back(ms(t1));
                }
                const auto t2 = Clock::now();
                const q4_decode_lane_out_t &o = step(r, d);
                t_step.push_back(ms(t2));
                ++hist[std::min(o.accepted_count, 7u)];
                got.insert(got.end(), o.emitted_tokens, o.emitted_tokens + o.emitted_count);
            }
            const double total = ms(t0);
            size_t same = 0;
            while (same < serial.size() && got[same] == serial[same]) ++same;
            printf("  %u drafts: %.1f tok/s, %.2f tokens per step, draft %.2f ms, step %.2f ms, accepted", D, (got.size() - 1) / total * 1000.0,
                   double(got.size() - 1) / t_step.size(), median(t_draft), median(t_step));
            for (uint32_t k = 0; k <= std::min(D, 7u); ++k) printf(" %u", hist[k]);
            if (same == serial.size()) printf(", same reply\n");
            else printf(", differs at token %zu (position %zu: %u, serial %u)\n", same, p.size() + same - 1, got[same], serial[same]);
        }
    }
    q4_hal_destroy(hal);
    return 0;
}
