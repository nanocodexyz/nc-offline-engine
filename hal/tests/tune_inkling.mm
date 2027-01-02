// Compares the switchable choices of the Inkling backend on one loaded model (see configure() in inkling_engine.mm).
//   tune_inkling --model M.gguf --metallib qwen4.metallib --tokens p.tok [--rounds 2] [--pause-ms 150]
// The prompt should be real text of 14k tokens or more: how much experts overlap decides the cost of drafted steps.
// Choices take turns, so a slow drift of the machine hits all of them alike. Tokens decoded first serve as drafts later.
#include "qwen4_hal.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;
using Settings = std::vector<std::pair<std::string, std::string>>;

static q4_hal_t *hal = nullptr;
static char err[512];
static uint32_t pause_ms = 150;

static void must(q4_status_t st, const char *what) {
    if (st == Q4_OK) return;
    fprintf(stderr, "%s: %s\n", what, err);
    exit(1);
}

static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

static void choose(const Settings &s) {
    for (const char *name : {"INK_ATTN", "INK_TILE_ROWS", "INK_TILE", "INK_BUCKET_ROWS", "INK_FUSE", "INK_PART"}) unsetenv(name);
    for (const auto &[k, v] : s) setenv(k.c_str(), v.c_str(), 1);
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    const auto num = [&](const char *k, uint32_t d) { return a.count(k) ? static_cast<uint32_t>(std::atoi(a[k].c_str())) : d; };
    std::vector<uint32_t> prompt;
    std::ifstream f(a["--tokens"]);
    for (uint32_t t; f >> t;) prompt.push_back(t);
    const uint32_t P = static_cast<uint32_t>(prompt.size()) / 1024u * 1024u, rounds = num("--rounds", 2), n = 48;
    pause_ms = num("--pause-ms", pause_ms);
    if (P < 2048) {
        fprintf(stderr, "need a prompt of at least 2048 tokens\n");
        return 2;
    }
    setenv("INK_TUNE", "1", 1);
    q4_hal_config_t cfg{};
    cfg.gguf_shard1_path = a["--model"].c_str();
    cfg.metallib_path = a["--metallib"].c_str();
    cfg.max_kv_pages = (P + n) / Q4_KV_PAGE_TOKENS + 2;
    cfg.max_state_slots = 3;
    q4_model_info_t info{};
    must(q4_hal_create(&cfg, &hal, &info, err, sizeof(err)), "create");
    q4_residency_t r{};
    must(q4_hal_acquire_residency(hal, &r, err, sizeof(err)), "residency");
    std::vector<uint32_t> pages;
    for (uint32_t i = 0; i < cfg.max_kv_pages; ++i) pages.push_back(i);

    // slot 0 works, slot 1 keeps the state to go back to
    const auto prefill = [&](uint32_t at, uint32_t count, bool logits) {
        q4_prefill_req_t q{};
        q4_prefill_out_t o{};
        q.start_pos = at;
        q.n_tokens = count;
        q.tokens = prompt.data() + at;
        q.kv_pages = pages.data();
        q.n_kv_pages = static_cast<uint32_t>(pages.size());
        q.want_logits = logits;
        must(q4_hal_prefill(hal, &q, &o, err, sizeof(err)), "prefill");
        return o.next_token;
    };
    static q4_decode_out_t out;
    const auto decode = [&](uint32_t at, const uint32_t *tokens, uint32_t rows) {
        q4_decode_lane_t d{};
        d.pos = at;
        d.n_tokens = rows;
        std::copy_n(tokens, rows, d.tokens);
        d.kv_pages = pages.data();
        d.n_kv_pages = static_cast<uint32_t>(pages.size());
        must(q4_hal_decode_batch(hal, &d, 1, &out, err, sizeof(err)), "decode");
        return out.lanes[0];
    };
    const auto rest = [] { usleep(pause_ms * 1000); };

    const std::vector<std::pair<const char *, Settings>> prompts = {
        {"default", {}},
        {"attention: each simdgroup reads keys", {{"INK_ATTN", "block"}}},
        {"attention: 32 rows of one head share keys", {{"INK_ATTN", "1x4x16"}}},
        {"experts: 64 rows a tile", {{"INK_TILE_ROWS", "64"}}},
        {"512 rows a pass", {{"INK_TILE", "512"}}},
    };
    const std::vector<std::pair<const char *, Settings>> steps = {
        {"default", {}},
        {"one kernel per operation", {{"INK_FUSE", "0"}}},
        {"experts like prompts from 6 rows", {{"INK_BUCKET_ROWS", "6"}}},
        {"one command buffer per step", {{"INK_PART", "0"}}},
    };
    const auto compare_prompts = [&](uint32_t at) {
        must(q4_hal_copy_slot(hal, 0, 1), "copy");
        std::vector<std::vector<double>> t(prompts.size());
        for (uint32_t round = 0; round < rounds; ++round) {
            for (size_t i = 0; i < prompts.size(); ++i) {
                choose(prompts[i].second);
                must(q4_hal_copy_slot(hal, 1, 0), "copy");
                const auto t0 = Clock::now();
                prefill(at, 1024, false);
                t[i].push_back(ms_since(t0));
                rest();
            }
        }
        printf("prompt, 1024 tokens from %u\n", at);
        for (size_t i = 0; i < prompts.size(); ++i) printf("  %7.1f tok/s  %s\n", 1024000.0 / median(t[i]), prompts[i].first);
        choose({});
        must(q4_hal_copy_slot(hal, 1, 0), "copy");
    };
    const auto compare_steps = [&](uint32_t at, uint32_t first) {
        must(q4_hal_copy_slot(hal, 0, 1), "copy");
        std::vector<uint32_t> said = {first};
        for (uint32_t i = 0; i < n; ++i) said.push_back(decode(at + i, &said[i], 1).emitted_tokens[0]);
        const std::vector<uint32_t> widths = {1, 2, 3, 4, 5, 6, 8, 12, 16};
        std::vector<std::vector<std::vector<double>>> t(steps.size(), std::vector<std::vector<double>>(widths.size()));
        uint32_t refused = 0, offered = 0;
        for (uint32_t round = 0; round < rounds; ++round) {
            for (size_t i = 0; i < steps.size(); ++i) {
                choose(steps[i].second);
                for (size_t w = 0; w < widths.size(); ++w) {
                    must(q4_hal_copy_slot(hal, 1, 0), "copy");
                    for (uint32_t k = 0; k + widths[w] <= n;) {
                        const auto t0 = Clock::now();
                        const q4_decode_lane_out_t o = decode(at + k, &said[k], widths[w]);
                        if (k > 0) t[i][w].push_back(ms_since(t0));
                        offered += widths[w] - 1;
                        refused += widths[w] - 1 - o.accepted_count;
                        k += o.accepted_count + 1;
                    }
                }
                rest();
            }
        }
        printf("decode steps at %u, ms by rows:", at);
        for (uint32_t w : widths) printf(" %7u", w);
        printf("\n");
        for (size_t i = 0; i < steps.size(); ++i) {
            printf("  %-34s", steps[i].first);
            for (size_t w = 0; w < widths.size(); ++w) printf(" %7.2f", median(t[i][w]));
            printf("\n");
        }
        printf("  %u of %u drafts from the serial reply refused (near ties only)\n", refused, offered);
        choose({});
        must(q4_hal_copy_slot(hal, 1, 0), "copy");
    };

    choose({});
    must(q4_hal_reset_slot(hal, 0), "reset");
    prefill(0, 1024, false); // warms up
    compare_prompts(1024);
    compare_steps(2048, prefill(1024, 1024, true));
    if (P > 4096) {
        const auto t0 = Clock::now();
        for (uint32_t at = 2048; at + 1024 < P; at += 1024) prefill(at, 1024, false);
        printf("prompt from 2048 to %u: %.1f tok/s\n", P - 1024, (P - 3072) * 1000.0 / ms_since(t0));
        compare_prompts(P - 1024);
        compare_steps(P, prefill(P - 1024, 1024, true));
    }
    q4_hal_destroy(hal);
    return 0;
}
