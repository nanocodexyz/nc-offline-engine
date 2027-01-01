// State handling of the Inkling backend on the real model: slot reuse, checkpoints, copies, the prefix cache file,
// batches and speculative steps must all continue a sequence exactly like an undisturbed run.
//
//   test_inkling_state --model M.gguf --metallib qwen4.metallib --short a.tok,b.tok,... --long l.tok [--loops N]
//
// Token ids only, no tokenizer. --long needs more than 1100 tokens, so the sliding window wraps.
#include "qwen4_hal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using Tokens = std::vector<uint32_t>;

static q4_hal_t *hal = nullptr;
static char err[512];
static int failures = 0;

static void check(bool ok, const char *what, const std::string &detail = "") {
    printf("%s  %s%s%s\n", ok ? "ok  " : "FAIL", what, detail.empty() ? "" : ": ", detail.c_str());
    if (!ok) ++failures;
}

static void must(q4_status_t st, const char *what) {
    if (st == Q4_OK) return;
    printf("FAIL  %s: status %d, %s\n", what, st, err);
    exit(1);
}

struct Seq {
    uint32_t slot = 0;
    Tokens pages;
    uint32_t pos = 0;        // tokens in the state
    uint32_t next = 0;       // sampled, not yet fed
    Tokens out;
    std::vector<float> logits;
};

static Tokens page_range(uint32_t first, uint32_t n) {
    Tokens p;
    for (uint32_t i = 0; i < n; ++i) p.push_back(first + n - 1 - i);
    return p;
}

static void prefill(Seq &s, const Tokens &t, uint32_t from, uint32_t to, bool logits, uint32_t cp_slot = 0, uint32_t cp_at = 0) {
    for (uint32_t p = from; p < to; p += 1024) {
        q4_prefill_req_t r{};
        r.slot_id = s.slot;
        r.start_pos = p;
        r.n_tokens = std::min(1024u, to - p);
        r.tokens = t.data() + p;
        r.kv_pages = s.pages.data();
        r.n_kv_pages = static_cast<uint32_t>(s.pages.size());
        r.want_logits = logits && p + r.n_tokens == to;
        if (cp_at > p && cp_at <= p + r.n_tokens) {
            r.checkpoint_slot_id = cp_slot;
            r.checkpoint_offset = cp_at - p;
        }
        q4_prefill_out_t o{};
        must(q4_hal_prefill(hal, &r, &o, err, sizeof(err)), "prefill");
        if (r.want_logits) {
            s.next = o.next_token;
            s.out = {o.next_token};
            s.logits = {o.top_logit};
        }
    }
    s.pos = to;
}

static q4_decode_lane_t lane(const Seq &s, const Tokens &draft = {}) {
    q4_decode_lane_t l{};
    l.slot_id = s.slot;
    l.pos = s.pos;
    l.n_tokens = 1 + static_cast<uint32_t>(draft.size());
    l.tokens[0] = s.next;
    for (size_t i = 0; i < draft.size(); ++i) l.tokens[i + 1] = draft[i];
    l.kv_pages = s.pages.data();
    l.n_kv_pages = static_cast<uint32_t>(s.pages.size());
    return l;
}

static uint32_t apply(Seq &s, const q4_decode_lane_out_t &o) {
    for (uint32_t i = 0; i < o.emitted_count; ++i) s.out.push_back(o.emitted_tokens[i]);
    s.logits.push_back(o.top_logit);
    s.pos += o.emitted_count;
    s.next = s.out.back();
    return o.accepted_count;
}

static void decode(std::vector<Seq *> seqs, uint32_t steps) {
    static q4_decode_out_t out;
    for (uint32_t i = 0; i < steps; ++i) {
        std::vector<q4_decode_lane_t> l;
        for (Seq *s : seqs) l.push_back(lane(*s));
        must(q4_hal_decode_batch(hal, l.data(), static_cast<uint32_t>(l.size()), &out, err, sizeof(err)), "decode");
        for (size_t k = 0; k < seqs.size(); ++k) apply(*seqs[k], out.lanes[k]);
    }
}

// Same tokens, and the largest difference of the top logits.
static void same(const Seq &a, const Seq &b, const char *what, double tolerance) {
    size_t n = std::min(a.out.size(), b.out.size()), k = 0;
    while (k < n && a.out[k] == b.out[k]) ++k;
    double d = 0.0;
    for (size_t i = 0; i < std::min({a.logits.size(), b.logits.size(), k}); ++i) d = std::max(d, std::fabs(double(a.logits[i]) - b.logits[i]));
    char buf[160];
    snprintf(buf, sizeof(buf), "%zu of %zu tokens equal, top logit differs by at most %.2g (limit %.2g)", k, n, d, tolerance);
    check(k == n && n > 0 && d <= tolerance, what, buf);
}

static Tokens load(const std::string &path) {
    std::ifstream f(path);
    Tokens t;
    uint32_t x;
    while (f >> x) t.push_back(x);
    if (t.empty()) {
        fprintf(stderr, "no tokens in %s\n", path.c_str());
        exit(2);
    }
    return t;
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    std::vector<Tokens> shorts;
    {
        std::stringstream ss(a["--short"]);
        std::string p;
        while (std::getline(ss, p, ',')) shorts.push_back(load(p));
    }
    Tokens long_prompt = load(a["--long"]);
    long_prompt.resize(std::min<size_t>(long_prompt.size(), 2350));
    const uint32_t L = static_cast<uint32_t>(long_prompt.size());
    if (L < 1100 || shorts.empty()) {
        fprintf(stderr, "prompts are too short\n");
        return 2;
    }

    q4_hal_config_t cfg{};
    cfg.gguf_shard1_path = a["--model"].c_str();
    cfg.metallib_path = a["--metallib"].c_str();
    cfg.max_kv_pages = 640;
    cfg.max_state_slots = 12;
    cfg.loop_count = a.count("--loops") ? static_cast<uint32_t>(std::atoi(a["--loops"].c_str())) : 0;
    q4_model_info_t info{};
    cfg.expert_memory_bytes = 6ull << 30;
    check(q4_hal_create(&cfg, &hal, &info, err, sizeof(err)) == Q4_ERR_ARG && hal == nullptr, "an expert memory limit is refused", err);
    cfg.expert_memory_bytes = 0;
    must(q4_hal_create(&cfg, &hal, &info, err, sizeof(err)), "create");
    q4_residency_t res{};
    must(q4_hal_acquire_residency(hal, &res, err, sizeof(err)), "residency");
    const uint32_t N = 24;
    const uint32_t long_pages = (L + 64) / Q4_KV_PAGE_TOKENS + 1;

    // Undisturbed runs
    Seq base{.slot = 0, .pages = page_range(0, 16)};
    prefill(base, shorts[0], 0, static_cast<uint32_t>(shorts[0].size()), true);
    decode({&base}, N);
    Seq full{.slot = 1, .pages = page_range(16, long_pages)};
    prefill(full, long_prompt, 0, L, true);
    decode({&full}, N);

    {   // The slot now holds other work: run the long prompt in it, then the short one again
        Seq dirty{.slot = 0, .pages = page_range(200, long_pages)};
        must(q4_hal_reset_slot(hal, 0), "reset");
        prefill(dirty, long_prompt, 0, L, true);
        Seq again{.slot = 0, .pages = page_range(200, 16)};
        must(q4_hal_reset_slot(hal, 0), "reset");
        prefill(again, shorts[0], 0, static_cast<uint32_t>(shorts[0].size()), true);
        decode({&again}, N);
        same(base, again, "a reused slot replies like a fresh one", 0.0);
    }

    // Checkpoints inside a chunk, before and after the window has wrapped
    const std::string file = "/tmp/inkling-state-" + std::to_string(getpid()) + ".q4kv";
    for (uint32_t cp : {512u, 1056u}) {
        const std::string at = " at " + std::to_string(cp);
        Seq first{.slot = 2, .pages = page_range(300, long_pages)};
        must(q4_hal_reset_slot(hal, 2), "reset");
        prefill(first, long_prompt, 0, L, true, 3, cp);
        decode({&first}, N);
        same(full, first, ("taking a checkpoint" + at + " leaves the sequence alone").c_str(), 0.0);

        must(q4_hal_copy_slot(hal, 3, 4), "copy");
        must(q4_hal_save_prefix_cache(hal, 3, first.pages.data(), cp / Q4_KV_PAGE_TOKENS, file.c_str(), err, sizeof(err)), "save");
        // Another sequence shares the first pages and brings its own after the checkpoint
        Seq shared{.slot = 4, .pages = first.pages};
        const Tokens fresh = page_range(400, long_pages);
        std::copy(fresh.begin() + cp / Q4_KV_PAGE_TOKENS, fresh.end(), shared.pages.begin() + cp / Q4_KV_PAGE_TOKENS);
        prefill(shared, long_prompt, cp, L, true);
        decode({&shared}, N);
        same(full, shared, ("resuming from a copied checkpoint" + at).c_str(), 0.5);

        Seq loaded{.slot = 5, .pages = page_range(500, long_pages)};
        must(q4_hal_load_prefix_cache(hal, 5, loaded.pages.data(), cp / Q4_KV_PAGE_TOKENS, file.c_str(), err, sizeof(err)), "load");
        prefill(loaded, long_prompt, cp, L, true);
        decode({&loaded}, N);
        same(shared, loaded, ("resuming from the prefix cache file" + at).c_str(), 0.0);
        check(q4_hal_load_prefix_cache(hal, 5, loaded.pages.data(), cp / Q4_KV_PAGE_TOKENS + 1, file.c_str(), err, sizeof(err)) == Q4_ERR_IO,
              "a prefix cache file of another length is refused");
        unlink(file.c_str());
    }

    {   // Eight lanes at different positions, one of them past the window
        std::vector<Seq> alone(8), batch(8);
        std::vector<Seq *> lanes;
        for (uint32_t i = 0; i < 8; ++i) {
            const Tokens &p = i == 3 ? long_prompt : shorts[i % shorts.size()];
            const uint32_t n = i == 3 ? L : static_cast<uint32_t>(p.size()) - i / shorts.size();
            alone[i] = Seq{.slot = 6, .pages = page_range(i == 3 ? 300 : 0, i == 3 ? long_pages : 16)};
            must(q4_hal_reset_slot(hal, 6), "reset");
            prefill(alone[i], p, 0, n, true);
            decode({&alone[i]}, N);
        }
        for (uint32_t i = 0; i < 8; ++i) {
            const Tokens &p = i == 3 ? long_prompt : shorts[i % shorts.size()];
            const uint32_t n = i == 3 ? L : static_cast<uint32_t>(p.size()) - i / shorts.size();
            batch[i] = Seq{.slot = i, .pages = page_range(i == 3 ? 400 : i * 16, i == 3 ? long_pages : 16)};
            must(q4_hal_reset_slot(hal, i), "reset");
            prefill(batch[i], p, 0, n, true);
            lanes.push_back(&batch[i]);
        }
        decode(lanes, N);
        for (uint32_t i = 0; i < 8; ++i) same(alone[i], batch[i], ("lane " + std::to_string(i) + " of 8").c_str(), 0.5);
    }

    for (Seq *ref : {&base, &full}) {   // Drafts: all right, wrong half way, wrong at once
        const Tokens &p = ref == &base ? shorts[0] : long_prompt;
        Seq s{.slot = 7, .pages = page_range(300, long_pages)};
        must(q4_hal_reset_slot(hal, 7), "reset");
        prefill(s, p, 0, static_cast<uint32_t>(p.size()), true);
        static q4_decode_out_t out;
        std::string counts;
        const uint32_t good[] = {7, 2, 0, 5};
        for (uint32_t g : good) {
            Tokens d(ref->out.begin() + s.out.size(), ref->out.begin() + s.out.size() + g);
            if (g != 7) d.insert(d.end(), {1u, 2u, 3u});
            q4_decode_lane_t l = lane(s, d);
            must(q4_hal_decode_batch(hal, &l, 1, &out, err, sizeof(err)), "speculative decode");
            counts += " " + std::to_string(apply(s, out.lanes[0])) + "/" + std::to_string(g);
        }
        s.logits.clear();
        decode({&s}, static_cast<uint32_t>(ref->out.size() - s.out.size()));
        same(*ref, s, ref == &base ? "drafts on a short sequence" : "drafts past the window", 1e9);
        printf("      accepted/expected:%s\n", counts.c_str());
    }

    q4_decode_lane_t bad = lane(base);
    bad.n_kv_pages = 0;
    static q4_decode_out_t out;
    check(q4_hal_decode_batch(hal, &bad, 1, &out, err, sizeof(err)) == Q4_ERR_ARG, "a short page table is refused");
    q4_hal_stats_t st{};
    must(q4_hal_stats(hal, &st), "stats");
    printf("metal allocated %.2f GiB of %.2f GiB recommended\n", st.metal_allocated_bytes / 1073741824.0, st.metal_recommended_bytes / 1073741824.0);
    q4_hal_destroy(hal);
    printf("%s\n", failures ? "FAILED" : "all state checks passed");
    return failures ? 1 : 0;
}
