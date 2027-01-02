// State handling of the Inkling backend on the real model: slot reuse, checkpoints, copies, the prefix cache file,
// batches and speculative steps must all continue a sequence exactly like an undisturbed run.
//
//   test_inkling_state --model M.gguf --metallib qwen4.metallib --short a.tok,b.tok,... --long l.tok [--loops N] [--draft DIR]
//                      [--part states|checkpoints|drafts|short|long]
//
// Token ids only, no tokenizer. --long needs more than 1100 tokens, so the sliding window wraps. --part runs some of
// the checks, for machines without the memory for twelve slots: all without drafts, only the checkpoints among them, or those
// with drafts after the short prompt, the long one or both.
#include "qwen4_hal.h"

#include "../kernels/inkling_draft_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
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

static Tokens draft(const Seq &s) {
    Tokens d(8);
    uint32_t n = 0;
    must(q4_hal_dflash_draft(hal, s.slot, s.next, s.pos, 8, d.data(), &n, err, sizeof(err)), "draft");
    d.resize(n);
    return d;
}

static void same_drafts(const Tokens &a, const Tokens &b, const char *what) {
    std::string text;
    for (const Tokens *t : {&a, &b}) {
        for (uint32_t x : *t) text += std::to_string(x) + " ";
        if (t == &a) text += "| ";
    }
    check(a == b && a.size() == 7, what, text);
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
    if (k < n) {
        // both choices with their logits: a near tie looks different from a wrong state
        const auto logit = [k](const Seq &x) { return k + x.logits.size() >= x.out.size() ? x.logits[k + x.logits.size() - x.out.size()] : NAN; };
        printf("      token %zu: %u at %.4f against %u at %.4f\n", k, a.out[k], logit(a), b.out[k], logit(b));
    }
}

// Everything a sequence leaves behind, as save_prefix_cache writes it.
struct State {
    std::vector<uint8_t> bytes;
    uint32_t pages = 0, page_bytes = 0;
    uint64_t slot_bytes = 0;
    bool draft = false;

    const uint8_t *kv() const { return bytes.data() + 48; }
    const uint8_t *slot() const { return kv() + uint64_t(pages) * page_bytes; }
    uint64_t rings() const { return slot_bytes - (draft ? INK_DRAFT_SLOT_BYTES : 0u); } // end of the sliding windows
};

static State state(const Seq &s, const std::string &file, bool with_draft) {
    State st;
    st.draft = with_draft;
    must(q4_hal_save_prefix_cache(hal, s.slot, s.pages.data(), (s.pos - 1u) / Q4_KV_PAGE_TOKENS + 1u, file.c_str(), err, sizeof(err)), "save");
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    st.bytes.resize(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    f.read(reinterpret_cast<char *>(st.bytes.data()), static_cast<std::streamsize>(st.bytes.size()));
    unlink(file.c_str());
    std::memcpy(&st.pages, st.bytes.data() + 16, 4);
    std::memcpy(&st.page_bytes, st.bytes.data() + 20, 4);
    std::memcpy(&st.slot_bytes, st.bytes.data() + 24, 8);
    return st;
}

struct Difference {
    double most = 0.0, sum = 0.0, scale = 0.0;
    uint64_t bytes = 0; // that differ
    template <typename T> void add(const void *a, const void *b, uint64_t n) {
        const auto *x = static_cast<const T *>(a), *y = static_cast<const T *>(b);
        if (std::memcmp(a, b, n * sizeof(T)) == 0) {
            for (uint64_t i = 0; i < n; ++i) scale += double(x[i]) * x[i];
            return;
        }
        for (uint64_t i = 0; i < n; ++i) {
            const double d = double(x[i]) - double(y[i]);
            most = std::max(most, std::fabs(d));
            sum += d * d;
            scale += double(x[i]) * x[i];
            bytes += std::memcmp(&x[i], &y[i], sizeof(T)) ? sizeof(T) : 0;
        }
    }
    double relative() const { return std::sqrt(sum / std::max(scale, 1e-30)); }
};

// Convolution history, sliding windows, KV pages up to pos and the drafter's windows of two sequences of the same length.
struct Differences {
    Difference conv, rings, kv, draft;
    bool same_shape = false;
    Differences(const State &a, const State &b, uint32_t pos);
    double worst() const { return std::max({conv.relative(), rings.relative(), kv.relative(), draft.relative()}); }
};

Differences::Differences(const State &a, const State &b, uint32_t pos) {
    constexpr uint64_t kVisits = INK_CORE_START + INK_LAYERS - INK_CORE_END;
    uint32_t loops = 0;
    std::memcpy(&loops, a.bytes.data() + 12, 4);
    const uint64_t visits = kVisits + uint64_t(loops) * (INK_CORE_END - INK_CORE_START), full = visits / INK_BLOCK;
    const uint64_t ring_base = a.rings() - (visits - full) * INK_RING_VISIT_BYTES;
    same_shape = a.bytes.size() == b.bytes.size() && a.pages == b.pages && a.page_bytes == full * INK_PAGE_VISIT_BYTES;
    if (!same_shape) return;
    conv.add<float>(a.slot(), b.slot(), visits * INK_CONV_VISIT_BYTES / 4u);
    const auto windows = [&](Difference &d, uint64_t base, uint64_t parts, uint32_t window) {
        for (uint64_t part = 0; part < parts * INK_KV_HEADS; ++part) { // K or V of a layer, one head
            for (uint32_t t = 0; t < std::min(pos, window); ++t) {
                const uint64_t off = base + (part * window + t) * INK_HEAD_DIM * 2u;
                d.add<__fp16>(a.slot() + off, b.slot() + off, INK_HEAD_DIM);
            }
        }
    };
    windows(rings, ring_base, 2u * (visits - full), INK_WINDOW);
    if (a.draft) windows(draft, a.rings(), 2u * INK_DRAFT_LAYERS, INK_DRAFT_WINDOW);
    for (uint32_t t = 0; t < pos; ++t) {
        for (uint64_t part = 0; part < full * 2u * INK_KV_HEADS; ++part) {
            const uint64_t off = uint64_t(t / INK_PAGE_TOKENS) * a.page_bytes + (part * INK_PAGE_TOKENS + t % INK_PAGE_TOKENS) * INK_HEAD_DIM * 2u;
            kv.add<__fp16>(a.kv() + off, b.kv() + off, INK_HEAD_DIM);
        }
    }
}

// limit is the relative difference allowed in each; 0 asks for the same bytes. Returns the largest.
static double same_state(const State &a, const State &b, uint32_t pos, const std::string &what, double limit) {
    const Differences d(a, b, pos);
    const Difference &conv = d.conv, &rings = d.rings, &kv = d.kv, &draft = d.draft;
    check(d.same_shape, ("states of one shape " + what).c_str());
    char text[200];
    snprintf(text, sizeof(text), "convolution %.1e, windows %.1e, KV %.1e, drafter %.1e; %llu bytes differ", conv.relative(), rings.relative(), kv.relative(),
             draft.relative(), static_cast<unsigned long long>(conv.bytes + rings.bytes + kv.bytes + draft.bytes));
    const double worst = d.worst();
    const bool filled = conv.scale > 0.0 && rings.scale > 0.0 && kv.scale > 0.0 && (!a.draft || draft.scale > 0.0);
    check(filled && worst <= limit && (limit > 0.0 || conv.bytes + rings.bytes + kv.bytes + draft.bytes == 0), what.c_str(), text);
    return worst;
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

    const std::string part = a.count("--part") ? a["--part"] : "all";
    const bool states = part == "all" || part == "states";

    const uint32_t long_pages = (L + 64) / Q4_KV_PAGE_TOKENS + 1;
    const auto far = [&](uint32_t k) { return 130u + k * long_pages; }; // pages for the k-th long sequence; short ones use those before
    q4_hal_config_t cfg{};
    cfg.gguf_shard1_path = a["--model"].c_str();
    cfg.metallib_path = a["--metallib"].c_str();
    cfg.max_kv_pages = std::max(far(4), 3u * ((L + 400u) / Q4_KV_PAGE_TOKENS + 1u));
    cfg.max_state_slots = 12;
    cfg.loop_count = a.count("--loops") ? static_cast<uint32_t>(std::atoi(a["--loops"].c_str())) : 0;
    if (a.count("--draft")) {
        cfg.enable_dflash = 1;
        cfg.draft_dir_path = a["--draft"].c_str();
    }
    q4_model_info_t info{};
    cfg.expert_memory_bytes = 6ull << 30;
    check(q4_hal_create(&cfg, &hal, &info, err, sizeof(err)) == Q4_ERR_ARG && hal == nullptr, "an expert memory limit is refused", err);
    cfg.expert_memory_bytes = 0;
    must(q4_hal_create(&cfg, &hal, &info, err, sizeof(err)), "create");
    q4_residency_t res{};
    must(q4_hal_acquire_residency(hal, &res, err, sizeof(err)), "residency");
    const uint32_t N = 24;

    // Undisturbed runs
    Seq base{.slot = 0, .pages = page_range(0, 16)};
    prefill(base, shorts[0], 0, static_cast<uint32_t>(shorts[0].size()), true);
    decode({&base}, N);
    Seq full{.slot = 1, .pages = page_range(16, long_pages)};
    prefill(full, long_prompt, 0, L, true);
    decode({&full}, N);

    const std::string file = "/tmp/inkling-state-" + std::to_string(getpid()) + ".q4kv";
    if (states) {   // The slot now holds other work: run the long prompt in it, then the short one again
        Seq dirty{.slot = 0, .pages = page_range(far(0), long_pages)};
        must(q4_hal_reset_slot(hal, 0), "reset");
        prefill(dirty, long_prompt, 0, L, true);
        Seq again{.slot = 0, .pages = page_range(far(0), 16)};
        must(q4_hal_reset_slot(hal, 0), "reset");
        prefill(again, shorts[0], 0, static_cast<uint32_t>(shorts[0].size()), true);
        decode({&again}, N);
        same(base, again, "a reused slot replies like a fresh one", 0.0);
    }

    // Checkpoints inside a chunk, before and after the window has wrapped
    for (uint32_t cp : {512u, 1056u}) {
        if (!states && part != "checkpoints") break;
        const std::string at = " at " + std::to_string(cp);
        Seq first{.slot = 2, .pages = page_range(far(1), long_pages)};
        must(q4_hal_reset_slot(hal, 2), "reset");
        prefill(first, long_prompt, 0, L, true, 3, cp);
        decode({&first}, N);
        same(full, first, ("taking a checkpoint" + at + " leaves the sequence alone").c_str(), 0.0);
        const Tokens want = info.dflash_ready ? draft(first) : Tokens{};

        must(q4_hal_copy_slot(hal, 3, 4), "copy");
        must(q4_hal_save_prefix_cache(hal, 3, first.pages.data(), cp / Q4_KV_PAGE_TOKENS, file.c_str(), err, sizeof(err)), "save");
        // Another sequence shares the first pages and brings its own after the checkpoint
        Seq shared{.slot = 4, .pages = first.pages};
        const Tokens fresh = page_range(far(2), long_pages);
        std::copy(fresh.begin() + cp / Q4_KV_PAGE_TOKENS, fresh.end(), shared.pages.begin() + cp / Q4_KV_PAGE_TOKENS);
        prefill(shared, long_prompt, cp, L, true);
        decode({&shared}, N);
        same(full, shared, ("resuming from a copied checkpoint" + at).c_str(), 0.5);
        if (info.dflash_ready) same_drafts(want, draft(shared), ("drafts after a copied checkpoint" + at).c_str());

        Seq loaded{.slot = 5, .pages = page_range(far(3), long_pages)};
        must(q4_hal_load_prefix_cache(hal, 5, loaded.pages.data(), cp / Q4_KV_PAGE_TOKENS, file.c_str(), err, sizeof(err)), "load");
        prefill(loaded, long_prompt, cp, L, true);
        decode({&loaded}, N);
        same(shared, loaded, ("resuming from the prefix cache file" + at).c_str(), 0.0);
        if (info.dflash_ready) same_drafts(draft(shared), draft(loaded), ("drafts after the prefix cache file" + at).c_str());
        check(q4_hal_load_prefix_cache(hal, 5, loaded.pages.data(), cp / Q4_KV_PAGE_TOKENS + 1, file.c_str(), err, sizeof(err)) == Q4_ERR_IO,
              "a prefix cache file of another length is refused");
        unlink(file.c_str());
    }

    if (states) {   // Eight lanes at different positions, one of them past the window
        std::vector<Seq> alone(8), batch(8);
        std::vector<Seq *> lanes;
        for (uint32_t i = 0; i < 8; ++i) {
            const Tokens &p = i == 3 ? long_prompt : shorts[i % shorts.size()];
            const uint32_t n = i == 3 ? L : static_cast<uint32_t>(p.size()) - i / shorts.size();
            alone[i] = Seq{.slot = 6, .pages = page_range(i == 3 ? far(1) : 0, i == 3 ? long_pages : 16)};
            must(q4_hal_reset_slot(hal, 6), "reset");
            prefill(alone[i], p, 0, n, true);
            decode({&alone[i]}, N);
        }
        for (uint32_t i = 0; i < 8; ++i) {
            const Tokens &p = i == 3 ? long_prompt : shorts[i % shorts.size()];
            const uint32_t n = i == 3 ? L : static_cast<uint32_t>(p.size()) - i / shorts.size();
            batch[i] = Seq{.slot = i, .pages = page_range(i == 3 ? far(2) : i * 16, i == 3 ? long_pages : 16)};
            must(q4_hal_reset_slot(hal, i), "reset");
            prefill(batch[i], p, 0, n, true);
            lanes.push_back(&batch[i]);
        }
        decode(lanes, N);
        for (uint32_t i = 0; i < 8; ++i) same(alone[i], batch[i], ("lane " + std::to_string(i) + " of 8").c_str(), 0.5);
    }

    const auto drafts_on = [&](const Seq *ref) { return part == "all" || part == "drafts" || part == (ref == &base ? "short" : "long"); };
    const uint32_t S = states ? 7u : 0u; // the first slot of the checks below; the sequences above are done
    for (Seq *ref : {&base, &full}) {   // Drafts: all right, wrong half way, wrong at once
        if (!drafts_on(ref)) continue;
        const Tokens &p = ref == &base ? shorts[0] : long_prompt;
        Seq s{.slot = S, .pages = page_range(far(1), long_pages)};
        must(q4_hal_reset_slot(hal, S), "reset");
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

    for (Seq *ref : {&base, &full}) {   // Two runs whose drafts go wrong at the same places, with other wrong tokens
        if (!drafts_on(ref)) continue;
        const Tokens &p = ref == &base ? shorts[0] : long_prompt;
        const std::string on = ref == &base ? " on a short sequence" : " past the window";
        Seq runs[2];
        Tokens drafts[2];
        for (uint32_t k = 0; k < 2; ++k) {
            Seq &s = runs[k];
            s = Seq{.slot = S + 1 + k, .pages = page_range(k ? far(1) : far(2), long_pages)};
            must(q4_hal_reset_slot(hal, s.slot), "reset");
            prefill(s, p, 0, static_cast<uint32_t>(p.size()), true);
            static q4_decode_out_t out;
            const uint32_t good[] = {2, 0, 3, 0, 0, 1, 4};
            for (uint32_t g : good) {
                Tokens d(ref->out.begin() + s.out.size(), ref->out.begin() + s.out.size() + g);
                const uint32_t w = k ? 5000u : 1u;
                d.insert(d.end(), {w, w + 1, w + 2});
                q4_decode_lane_t l = lane(s, d);
                must(q4_hal_decode_batch(hal, &l, 1, &out, err, sizeof(err)), "speculative decode");
                apply(s, out.lanes[0]);
            }
            if (info.dflash_ready) drafts[k] = draft(s);
            decode({&s}, N);
        }
        same(runs[0], runs[1], ("rejected drafts leave no trace" + on).c_str(), 0.0);
        if (!info.dflash_ready) continue;
        same_drafts(drafts[0], drafts[1], ("nor in the drafter's context" + on).c_str());

        // The drafter's context follows the slot, and is the same whether rows came one by one or as a prompt.
        const Tokens want = draft(runs[0]);
        must(q4_hal_copy_slot(hal, S + 1, S + 3), "copy");
        Seq copied = runs[0];
        copied.slot = S + 3;
        same_drafts(want, draft(copied), ("drafts of a copied slot" + on).c_str());
        must(q4_hal_save_prefix_cache(hal, S + 1, runs[0].pages.data(), runs[0].pos / Q4_KV_PAGE_TOKENS + 1, file.c_str(), err, sizeof(err)), "save");
        copied.slot = S + 4;
        must(q4_hal_load_prefix_cache(hal, S + 4, runs[1].pages.data(), runs[0].pos / Q4_KV_PAGE_TOKENS + 1, file.c_str(), err, sizeof(err)), "load");
        same_drafts(want, draft(copied), ("drafts of a slot read from a file" + on).c_str());
        unlink(file.c_str());
        Tokens all = p;
        all.insert(all.end(), runs[0].out.begin(), runs[0].out.end() - 1);
        Seq whole{.slot = S + 4, .pages = page_range(far(1), long_pages)};
        must(q4_hal_reset_slot(hal, S + 4), "reset");
        prefill(whole, all, 0, static_cast<uint32_t>(all.size()), true);
        check(whole.next == runs[0].next, "the prompt pass agrees on the next token");
        same_drafts(want, draft(whole), ("drafts after one prompt pass" + on).c_str());
    }

    // Forty steps whose drafts go wrong at random places. Two runs propose other wrong tokens there and must leave the same
    // bytes behind, for steps of up to 40 rows. A third takes one token at a time: after steps of up to 8 rows, as a drafter
    // fills them, its numbers must be nearly the same. Wider steps use the prompt kernels, whose rounding can change which
    // expert a token takes, so for them only the bytes are compared.
    for (const uint32_t widest : {40u, 8u}) for (Seq *ref : {&base, &full}) {
        if (!drafts_on(ref)) continue;
        const Tokens &p = ref == &base ? shorts[0] : long_prompt;
        const std::string on = std::string(ref == &base ? " on a short sequence" : " past the window") + ", up to " + std::to_string(widest) + " rows";
        const uint32_t n = static_cast<uint32_t>(p.size()), pages = (n + 400u) / Q4_KV_PAGE_TOKENS + 1u;
        Seq runs[3];
        for (uint32_t k = 0; k < 3; ++k) {
            runs[k] = Seq{.slot = S + k, .pages = page_range(k * pages, pages)};
            must(q4_hal_reset_slot(hal, runs[k].slot), "reset");
            prefill(runs[k], p, 0, n, true);
        }
        decode({&runs[2]}, 300);
        std::mt19937 rng(5);
        uint32_t rejected = 0, steps = 0;
        Tokens widths; // rows of every step
        bool together = true;
        for (; steps < 40 && together && runs[0].out.size() + 40u < runs[2].out.size(); ++steps) {
            const uint32_t rows = widest > 8u && steps % 8u == 7u ? 9u + rng() % 32u : 1u + rng() % 8u, good = rng() % rows;
            widths.push_back(rows);
            for (uint32_t k = 0; k < 2; ++k) {
                Seq &s = runs[k];
                Tokens d(runs[2].out.begin() + s.out.size(), runs[2].out.begin() + s.out.size() + good);
                while (d.size() + 1u < rows) d.push_back((k ? 5000u : 1u) + static_cast<uint32_t>(d.size()));
                static q4_decode_out_t out;
                q4_decode_lane_t l = lane(s, d);
                must(q4_hal_decode_batch(hal, &l, 1, &out, err, sizeof(err)), "speculative decode");
                const uint32_t accepted = apply(s, out.lanes[0]);
                if (k == 0) rejected += rows - 1u - accepted;
                // Every third step asks for a draft, so flushes and drafts mix with rows that wait.
                if (info.dflash_ready && steps % 3u == 0u) draft(s);
            }
            together = runs[0].pos == runs[1].pos;
        }
        same(runs[0], runs[1], ("random rejected drafts leave no trace" + on).c_str(), 0.0);
        check(together && rejected > 40u, "steps and rejected drafts", std::to_string(steps) + " and " + std::to_string(rejected));
        same(runs[2], runs[0], ("drafts change no token" + on).c_str(), 1e9);
        if (!together) continue;
        {
            const State x = state(runs[0], file, info.dflash_ready), y = state(runs[1], file, info.dflash_ready);
            same_state(x, y, runs[0].pos, "the same bytes whatever was rejected" + on, 0.0);

            if (widest > 8u) continue;
            // Steps of several rows round differently than single tokens. How much shows a run of the same widths whose drafts
            // are all right.
            Seq serial{.slot = S + 2, .pages = runs[2].pages}, right{.slot = S + 1, .pages = runs[1].pages};
            for (Seq *r : {&serial, &right}) {
                must(q4_hal_reset_slot(hal, r->slot), "reset");
                prefill(*r, p, 0, n, true);
            }
            decode({&serial}, runs[0].pos - n);
            for (size_t i = 0; right.pos < runs[0].pos; ++i) {
                static q4_decode_out_t out;
                const uint32_t rows = std::min(widths[i % widths.size()], runs[0].pos - right.pos);
                const q4_decode_lane_t l = lane(right, Tokens(runs[2].out.begin() + right.out.size(), runs[2].out.begin() + right.out.size() + rows - 1u));
                must(q4_hal_decode_batch(hal, &l, 1, &out, err, sizeof(err)), "speculative decode");
                apply(right, out.lanes[0]);
            }
            const State z = state(serial, file, info.dflash_ready);
            const double usual = same_state(z, state(right, file, info.dflash_ready), runs[0].pos, "right drafts against one token at a time" + on, 0.1);
            same_state(z, x, runs[0].pos, "wrong drafts are no further from one token at a time" + on, 1.5 * usual);
        }
    }

    // One step of every width from the same state, against one token at a time: with all drafts right, and with some of them
    // rejected. A row that is committed wrongly shows in both or the second only, coarser kernels show as a jump at their
    // first width.
    for (Seq *ref : {&base, &full}) {
        if (part != "widths" && part != "all") break;
        const Tokens &p = ref == &base ? shorts[0] : long_prompt;
        const std::string on = ref == &base ? " on a short sequence" : " past the window";
        const uint32_t n = static_cast<uint32_t>(p.size()), pages = (n + 100u) / Q4_KV_PAGE_TOKENS + 1u;
        Seq serial{.slot = S, .pages = page_range(0, pages)}, start{.slot = S + 1, .pages = page_range(pages, pages)};
        for (Seq *r : {&serial, &start}) {
            must(q4_hal_reset_slot(hal, r->slot), "reset");
            prefill(*r, p, 0, n, true);
        }
        Seq ahead = start;
        ahead.slot = S + 2;
        must(q4_hal_copy_slot(hal, start.slot, ahead.slot), "copy");
        decode({&ahead}, 64);
        std::string table;
        double most = 0.0; // over the widths a drafter fills; wider steps copy from the context and use the prompt kernels
        for (uint32_t kept = 1; kept <= 40; ++kept) {
            decode({&serial}, 1);
            const State z = state(serial, file, false);
            for (uint32_t extra : {0u, 1u + kept % 7u}) {
                const uint32_t rows = kept + extra;
                Seq s = start;
                s.slot = S + 2;
                must(q4_hal_copy_slot(hal, start.slot, s.slot), "copy");
                Tokens drafts(ahead.out.begin() + 1, ahead.out.begin() + kept);
                for (uint32_t i = 0; i < extra; ++i) drafts.push_back(1u + i);
                static q4_decode_out_t out;
                const q4_decode_lane_t l = lane(s, drafts);
                must(q4_hal_decode_batch(hal, &l, 1, &out, err, sizeof(err)), "speculative decode");
                const uint32_t accepted = apply(s, out.lanes[0]);
                char line[160];
                if (accepted + 1u != kept) {
                    snprintf(line, sizeof(line), "      %2u rows, %2u kept instead of %2u: a near tie\n", rows, accepted + 1u, kept);
                } else {
                    const double d = Differences(z, state(s, file, false), s.pos).worst();
                    if (rows <= 8u) most = std::max(most, d);
                    snprintf(line, sizeof(line), "      %2u rows, %2u kept: %.1e\n", rows, kept, d);
                }
                table += line;
            }
        }
        printf("%s", table.c_str());
        check(most <= 1e-4, ("steps of up to 8 rows leave the state of one token at a time" + on).c_str(), std::to_string(most));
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
