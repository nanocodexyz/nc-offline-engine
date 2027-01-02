// Measures drafting with the real Qwen4 model:
//   test_draft_bench <model dir> <metallib> <prompt ids file> curve            ms of a step by rows, of a draft by length
//   test_draft_bench <model dir> <metallib> <prompt ids file> loop <rows>      drafts at every step and verifies that many
//                                                                              rows: speed, acceptance, the same reply
//   test_draft_bench <model dir> <metallib> <prompt ids file> loop <rows> known   the same with the reply's tokens as drafts
//   test_draft_bench <model dir> <metallib> <prompt ids file> state            rejected rows leave no trace in the state
//   test_draft_bench <model dir> <metallib> <prompt ids file> lanes            drafted lanes together as one by one
//   test_draft_bench <model dir> <metallib> <prompt ids file> trace <n> <out>  the drafter's candidates at every token of a
//                                                                              greedy reply of n tokens (binary)
//   test_draft_bench <model dir> <metallib> <out dir> report <ids file>...     all that the choice of rows needs, for
//                                                                              examples/draft_replay --table
// The ids file holds the prompt's token ids as text. TMAX limits the prompt, REPLY sets the length of the reply (420), and
// EXPERT_MEMORY_GB the experts kept in memory, for a Mac that cannot hold all.
#include "qwen4_hal.h"
#include "sampling.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

struct Bench {
    q4_hal_t *hal = nullptr;
    q4_model_info_t info{};
    char err[1024] = {};
    std::vector<uint32_t> pages;
    std::vector<uint32_t> text; // prompt, then the greedy reply

    void check(q4_status_t st, const char *what) {
        if (st == Q4_OK) return;
        fprintf(stderr, "%s failed (%d): %s\n", what, int(st), err);
        std::exit(1);
    }

    void open(const std::string &dir, const char *metallib) {
        std::string s1 = dir + "/Qwen4-35B-A3B-uncensored-IQ4_XS-no-ple.gguf", s2 = dir + "/ple-Qwen4-35B-A3B-uncensored-Q4_0.gguf";
        if (::access(s1.c_str(), R_OK) != 0) {
            s1 = dir + "/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
            s2 = dir + "/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf";
        }
        const std::string draft = dir + "/draft";
        q4_hal_config_t cfg{};
        cfg.gguf_shard1_path = s1.c_str();
        cfg.gguf_shard2_path = s2.c_str();
        cfg.draft_dir_path = draft.c_str();
        cfg.metallib_path = metallib;
        cfg.max_kv_pages = 1024;
        cfg.max_state_slots = 8;
        cfg.enable_dflash = 1;
        cfg.metal_budget_bytes = (std::getenv("Q4_REPEAT_LAYERS") ? 5ULL : 22ULL) << 30;
        if (const char *gb = std::getenv("EXPERT_MEMORY_GB")) cfg.expert_memory_bytes = uint64_t(std::atof(gb) * (1ULL << 30));
        check(q4_hal_create(&cfg, &hal, &info, err, sizeof(err)), "create");
        q4_residency_t res{};
        check(q4_hal_acquire_residency(hal, &res, err, sizeof(err)), "residency");
        for (uint32_t p = 0; p < 1024u; ++p) pages.push_back(p);
    }

    uint32_t prefill(uint32_t slot) {
        q4_hal_reset_slot(hal, slot);
        uint32_t next = 0;
        for (uint32_t at = 0; at < text.size(); at += 1024u) {
            q4_prefill_req_t r{};
            r.slot_id = slot;
            r.start_pos = at;
            r.n_tokens = std::min<uint32_t>(1024u, uint32_t(text.size()) - at);
            r.tokens = text.data() + at;
            r.n_kv_pages = uint32_t(pages.size());
            r.kv_pages = pages.data();
            r.want_logits = at + r.n_tokens == text.size();
            r.prev_token_1 = at >= 1u ? text[at - 1u] : info.pad_token_id;
            r.prev_token_2 = at >= 2u ? text[at - 2u] : info.pad_token_id;
            r.top_k = 1;
            r.top_p = 1.0f;
            q4_prefill_out_t o{};
            check(q4_hal_prefill(hal, &r, &o, err, sizeof(err)), "prefill");
            next = o.next_token;
        }
        return next;
    }

    q4_decode_lane_out_t step(uint32_t slot, uint32_t pos, const std::vector<uint32_t> &rows) {
        q4_decode_lane_t l{};
        l.slot_id = slot;
        l.pos = pos;
        l.n_tokens = uint32_t(rows.size());
        std::copy(rows.begin(), rows.end(), l.tokens);
        l.prev_token_1 = text[pos - 1u];
        l.prev_token_2 = text[pos - 2u];
        l.n_kv_pages = uint32_t(pages.size());
        l.kv_pages = pages.data();
        l.top_k = 1;
        l.top_p = 1.0f;
        q4_decode_out_t o{};
        check(q4_hal_decode_batch(hal, &l, 1, &o, err, sizeof(err)), "decode");
        return o.lanes[0];
    }

    // How far the best token of a plain step leads the second, and the second. Read off the sampler: between the two
    // best at temperature t, a draw of u takes the second when the lead is under t * log(u / (1 - u)).
    double lead(uint32_t slot, uint32_t pos, uint32_t *second) {
        const auto seed_with = [&](double least, double most, double *u) {
            for (uint64_t seed = 1;; ++seed) {
                uint64_t st = q4hal::token_sample_seed(seed, pos + 1u) ^ 0xA0761D6478BD642FULL;
                *u = q4hal::rng_uniform01(st);
                if (*u > least && *u < most) return seed;
            }
        };
        const auto sample = [&](uint64_t seed, double temperature) {
            check(q4_hal_copy_slot(hal, slot, 3), "copy");
            q4_decode_lane_t l{};
            l.slot_id = 3;
            l.pos = pos;
            l.n_tokens = 1;
            l.tokens[0] = text[pos];
            l.prev_token_1 = text[pos - 1u];
            l.prev_token_2 = text[pos - 2u];
            l.n_kv_pages = uint32_t(pages.size());
            l.kv_pages = pages.data();
            l.temperature = float(temperature);
            l.top_k = 2;
            l.top_p = 1.0f;
            l.rng_seed = seed;
            q4_decode_out_t o{};
            check(q4_hal_decode_batch(hal, &l, 1, &o, err, sizeof(err)), "decode");
            return o.lanes[0].emitted_tokens[0];
        };
        double u = 0.0;
        // A low draw takes the first of the two: another token than the reply's only if both have the same logit.
        const uint32_t best = sample(seed_with(0.01, 0.1, &u), 1.0);
        if (best != text[pos + 1u]) {
            *second = best;
            return 0.0;
        }
        const uint64_t seed = seed_with(0.85, 0.95, &u);
        double lo = 0.0, hi = 64.0;
        for (uint32_t i = 0; i < 16u; ++i) {
            const double mid = i ? 0.5 * (lo + hi) : hi;
            const uint32_t token = sample(seed, mid / std::log(u / (1.0 - u)));
            if (token != text[pos + 1u]) hi = mid, *second = token;
            else lo = mid;
        }
        return hi;
    }

    // Walks the known reply from pos with M rows a step; wrong > 0 spoils the rows from that one on.
    double walk(uint32_t pos, uint32_t M, uint32_t steps, uint32_t wrong, double *accepted) {
        check(q4_hal_copy_slot(hal, 1, 2), "copy");
        std::vector<double> ms;
        double acc = 0;
        double t = now_ms();
        const uint32_t start = pos;
        for (uint32_t s = 0, pass = 0; s < steps && start + M + 1u < text.size(); ++s, ++pass) {
            if (pos + M + 1u >= text.size()) { // once more from the start
                check(q4_hal_copy_slot(hal, 1, 2), "copy");
                pos = start;
                pass = 0;
            }
            std::vector<uint32_t> rows(text.begin() + pos, text.begin() + pos + M);
            for (uint32_t i = wrong; wrong && i < M; ++i) rows[i] = text[pos - 1u - i];
            const q4_decode_lane_out_t o = step(2, pos, rows);
            const double e = now_ms();
            if (pass >= 2u || (M > 8u && pass >= 1u)) ms.push_back(e - t);
            t = e;
            acc += o.emitted_count;
            pos += o.emitted_count;
        }
        if (accepted) *accepted = acc / steps;
        return median(ms);
    }
};

// One load of the model: the drafter's candidates at every token of a reply to each prompt (as 'trace'), and what steps and
// drafts take after the last two prompts, a short and a long one, as a table for draft_replay --table.
int report(Bench &b, const std::string &out_dir, const std::vector<std::string> &files) {
    constexpr uint32_t kRows[] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 12u, 16u, 24u, 32u, 64u};
    const uint32_t n = std::getenv("REPLY") ? uint32_t(std::atoi(std::getenv("REPLY"))) : 200u;
    std::vector<double> times[2];
    double adds[2] = {};
    uint32_t contexts[2] = {};
    for (size_t f = 0; f < files.size(); ++f) {
        b.text.clear();
        std::ifstream in(files[f]);
        for (uint32_t id; in >> id;) b.text.push_back(id);
        if (b.text.size() < 3u) {
            fprintf(stderr, "cannot read %s\n", files[f].c_str());
            return 1;
        }
        const uint32_t prompt = uint32_t(b.text.size());
        const double t0 = now_ms();
        const uint32_t first = b.prefill(0);
        const double prefill_ms = now_ms() - t0;
        b.check(q4_hal_copy_slot(b.hal, 0, 1), "copy");
        b.text.push_back(first);
        std::vector<q4_draft_lattice_t> lattices;
        uint32_t right = 0, judged = 0;
        for (uint32_t i = 0; i < n && b.text.back() != b.info.eos_token_id; ++i) {
            const uint32_t pos = uint32_t(b.text.size()) - 1u;
            q4_draft_lattice_t lat;
            b.check(q4_hal_draft_lattice(b.hal, 0, b.text[pos], pos, 8, &lat, b.err, sizeof(b.err)), "draft");
            lattices.push_back(lat);
            b.text.push_back(b.step(0, pos, {b.text[pos]}).emitted_tokens[0]);
        }
        for (uint32_t i = 0; i + 8u < lattices.size(); ++i, ++judged) {
            uint32_t prev = 0;
            for (uint32_t p = 0; p < 7u; ++p) {
                const float *row = lattices[i].score[p][prev];
                prev = uint32_t(std::max_element(row, row + Q4_DRAFT_CANDIDATES) - row);
                if (lattices[i].token[p][prev] != b.text[prompt + 1u + i + p]) break;
                ++right;
            }
        }
        std::string name = files[f].substr(files[f].find_last_of('/') + 1u);
        name = name.substr(0, name.find_last_of('.'));
        printf("%s: prompt %u in %.0f ms, %.2f of 7 drafts right\n", name.c_str(), prompt, prefill_ms, judged ? double(right) / judged : 0.0);
        if (FILE *out = fopen((out_dir + "/" + name + ".trace").c_str(), "wb")) {
            const uint32_t total = uint32_t(b.text.size()), count = uint32_t(lattices.size());
            fwrite(&prompt, 4, 1, out);
            fwrite(&total, 4, 1, out);
            fwrite(&count, 4, 1, out);
            fwrite(b.text.data(), 4, total, out);
            fwrite(lattices.data(), sizeof(q4_draft_lattice_t), count, out);
            fclose(out);
        }
        // The first prompts also warm the model up: right after a start the GPU still waits for pages.
        if (f + 2u < files.size()) continue;
        const uint32_t at = f + 1u < files.size() ? 0u : 1u;
        contexts[at] = prompt;
        for (uint32_t M : kRows) {
            times[at].push_back(b.walk(prompt, M, M <= 8u ? 24u : 10u, 0, nullptr));
            printf("  rows %2u: %.2f ms\n", M, times[at].back());
        }
        b.check(q4_hal_copy_slot(b.hal, 1, 2), "copy");
        std::vector<double> cycles;
        uint32_t pos = prompt;
        for (uint32_t i = 0; i < 20u && pos + 9u < b.text.size(); ++i) {
            const double t = now_ms();
            q4_draft_lattice_t lat;
            b.check(q4_hal_draft_lattice(b.hal, 2, b.text[pos], pos, 8, &lat, b.err, sizeof(b.err)), "draft");
            pos += b.step(2, pos, std::vector<uint32_t>(b.text.begin() + pos, b.text.begin() + pos + 8u)).emitted_count;
            if (i > 1u) cycles.push_back(now_ms() - t);
        }
        adds[at] = median(cycles) - times[at][7];
        printf("  a draft adds %.2f ms to a step of 8 rows\n", adds[at]);
    }
    if (times[0].empty()) times[0] = times[1], adds[0] = adds[1];
    if (FILE *out = fopen((out_dir + "/costs.txt").c_str(), "w")) {
        fprintf(out, "# rows, ms after %u tokens, ms after %u tokens\n", contexts[0], contexts[1]);
        for (size_t i = 0; i < times[0].size(); ++i) fprintf(out, "%u %.1f %.1f\n", kRows[i], times[0][i], times[1][i]);
        fprintf(out, "draft %.1f %.1f\n", adds[0], adds[1]);
        fclose(out);
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 5) {
        fprintf(stderr, "usage: %s <model dir> <metallib> <ids file> curve | loop <rows> [known] | state | lanes | trace <n> <out>\n", argv[0]);
        return 2;
    }
    Bench b;
    if (std::string(argv[4]) == "report") {
        b.open(argv[1], argv[2]);
        const int st = report(b, argv[3], std::vector<std::string>(argv + 5, argv + argc));
        q4_hal_destroy(b.hal);
        return st;
    }
    std::ifstream in(argv[3]);
    for (uint32_t id; in >> id;) b.text.push_back(id);
    if (const char *t = std::getenv("TMAX")) b.text.resize(std::min<size_t>(b.text.size(), std::strtoul(t, nullptr, 10)));
    b.open(argv[1], argv[2]);
    const uint32_t prompt = uint32_t(b.text.size());
    const bool trace = std::string(argv[4]) == "trace";
    const uint32_t n = trace && argc > 5 ? uint32_t(std::atoi(argv[5])) : std::getenv("REPLY") ? uint32_t(std::atoi(std::getenv("REPLY"))) : 420u;
    const uint32_t first = b.prefill(0);
    b.check(q4_hal_copy_slot(b.hal, 0, 1), "copy");
    b.text.push_back(first);
    FILE *out = trace && argc > 6 ? fopen(argv[6], "wb") : nullptr;
    std::vector<double> plain;
    std::vector<q4_draft_lattice_t> lattices;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t pos = uint32_t(b.text.size()) - 1u;
        if (trace) {
            q4_draft_lattice_t lat;
            b.check(q4_hal_draft_lattice(b.hal, 0, b.text[pos], pos, 8, &lat, b.err, sizeof(b.err)), "draft");
            lattices.push_back(lat);
        }
        const double t = now_ms();
        const q4_decode_lane_out_t o = b.step(0, pos, {b.text[pos]});
        plain.push_back(now_ms() - t);
        b.text.push_back(o.emitted_tokens[0]);
        if (trace && o.emitted_tokens[0] == b.info.eos_token_id) break;
    }
    printf("prompt %u, reply %zu, plain step %.2f ms\n", prompt, b.text.size() - prompt, median(plain));
    if (trace) {
        if (out) {
            const uint32_t total = uint32_t(b.text.size()), count = uint32_t(lattices.size());
            fwrite(&prompt, 4, 1, out);
            fwrite(&total, 4, 1, out);
            fwrite(&count, 4, 1, out);
            fwrite(b.text.data(), 4, total, out);
            fwrite(lattices.data(), sizeof(q4_draft_lattice_t), count, out);
            fclose(out);
        }
        q4_hal_destroy(b.hal);
        return 0;
    }
    if (std::getenv("Q4_STEP_TRACE")) {
        b.check(q4_hal_copy_slot(b.hal, 1, 2), "copy");
        uint32_t pos = prompt;
        for (uint32_t M : {8u, 8u, 8u, 8u, 8u, 8u, 5u, 5u, 5u, 5u, 3u, 3u, 3u, 3u, 2u, 2u, 2u}) {
            q4_draft_lattice_t lat;
            b.check(q4_hal_draft_lattice(b.hal, 2, b.text[pos], pos, 8, &lat, b.err, sizeof(b.err)), "draft");
            pos += b.step(2, pos, std::vector<uint32_t>(b.text.begin() + pos, b.text.begin() + pos + M)).emitted_count;
        }
        q4_hal_destroy(b.hal);
        return 0;
    }
    if (std::string(argv[4]) == "state") {
        // A step of M rows with the first k drafts right, once with these wrong tokens after them and once with those: what
        // follows has to be the same to the bit, and close to what follows plain steps.
        uint32_t failed = 0;
        struct Case { uint32_t at, rows, right; };
        std::vector<Case> cases{{0, 2, 0}, {0, 3, 1}, {5, 5, 2}, {9, 16, 11}, {0, 32, 20}, {3, 64, 40}};
        for (uint32_t at : {0u, 37u, 101u}) {
            for (uint32_t k : {0u, 1u, 3u, 6u}) cases.push_back({at, 8, k});
        }
        if (b.text.size() < prompt + 120u) {
            fprintf(stderr, "the reply is too short, set REPLY to 120 at least\n");
            return 2;
        }
        for (const auto &[at, M, k] : cases) {
            const uint32_t pos = prompt + at;
            float logits[3][8] = {};
            uint32_t tokens[3][8] = {};
            q4_draft_lattice_t lattice[3];
            for (uint32_t way = 0; way < 3u; ++way) {
                b.check(q4_hal_copy_slot(b.hal, 1, 2), "copy");
                for (uint32_t p = prompt; p < pos; ++p) b.step(2, p, {b.text[p]});
                uint32_t next = pos;
                if (way < 2u) {
                    std::vector<uint32_t> rows(b.text.begin() + pos, b.text.begin() + pos + 1u + k);
                    while (rows.size() < M) rows.push_back(way ? 1000u + 77u * uint32_t(rows.size()) : 5000u + 31u * uint32_t(rows.size()));
                    next += b.step(2, pos, rows).emitted_count;
                } else {
                    for (; next < pos + k + 1u; ++next) b.step(2, next, {b.text[next]});
                }
                if (next != pos + k + 1u) {
                    b.check(q4_hal_copy_slot(b.hal, 1, 4), "copy");
                    for (uint32_t p = prompt; p + 1u < next; ++p) b.step(4, p, {b.text[p]});
                    uint32_t second = 0;
                    const double gap = b.lead(4, next - 1u, &second);
                    printf("     at %u: %u of %u drafts accepted: a plain step takes the next token by a lead of %.3f\n", at, next - pos - 1u, k, gap);
                    for (; next < pos + k + 1u; ++next) b.step(2, next, {b.text[next]});
                }
                b.check(q4_hal_draft_lattice(b.hal, 2, b.text[next], next, 8, &lattice[way], b.err, sizeof(b.err)), "draft");
                for (uint32_t i = 0; i < 8u; ++i) {
                    const q4_decode_lane_out_t o = b.step(2, next + i, {b.text[next + i]});
                    logits[way][i] = o.top_logit;
                    tokens[way][i] = o.emitted_tokens[0];
                }
            }
            const bool same = !std::memcmp(logits[0], logits[1], sizeof(logits[0])) && !std::memcmp(tokens[0], tokens[1], sizeof(tokens[0])) &&
                              !std::memcmp(&lattice[0], &lattice[1], sizeof(lattice[0]));
            float off = 0.0f, draft_off = 0.0f;
            for (uint32_t i = 0; i < 8u; ++i) off = std::max(off, std::fabs(logits[0][i] - logits[2][i]));
            // As long as both go on from the same candidate.
            for (uint32_t p = 0; p < 7u && lattice[0].token[p][0] == lattice[2].token[p][0]; ++p) {
                draft_off = std::max(draft_off, std::fabs(lattice[0].score[p][0][0] - lattice[2].score[p][0][0]));
            }
            failed += !same;
            printf("%s at %u, %u of %u drafts right: %s; logits within %.3f, the drafter's within %.3f of plain steps\n", same ? "ok  " : "FAIL",
                   at, k, M - 1u, same ? "rejected rows leave nothing" : "rejected rows change what follows", off, draft_off);
        }
        q4_hal_destroy(b.hal);
        return failed != 0u;
    }
    if (std::string(argv[4]) == "lanes") {
        // Lanes at different places of the reply verify drafts in one step, once with these wrong tokens after the right ones
        // and once with those: what follows on each lane has to be the same to the bit, and as close to plain steps as it is
        // for a lane alone ('state').
        uint32_t failed = 0;
        const uint32_t own = uint32_t(b.pages.size()) / 4u;
        const auto lane_of = [&](uint32_t slot, uint32_t pos, const std::vector<uint32_t> &rows) {
            q4_decode_lane_t l{};
            l.slot_id = slot;
            l.pos = pos;
            l.n_tokens = uint32_t(rows.size());
            std::copy(rows.begin(), rows.end(), l.tokens);
            l.prev_token_1 = b.text[pos - 1u];
            l.prev_token_2 = b.text[pos - 2u];
            l.n_kv_pages = own;
            l.kv_pages = b.pages.data() + (slot & 3u) * own; // a lane and its working copy share them
            l.top_k = 1;
            l.top_p = 1.0f;
            return l;
        };
        const auto plain_step = [&](uint32_t slot, uint32_t pos) {
            const q4_decode_lane_t l = lane_of(slot, pos, {b.text[pos]});
            q4_decode_out_t o{};
            b.check(q4_hal_decode_batch(b.hal, &l, 1, &o, b.err, sizeof(b.err)), "decode");
            return o.lanes[0];
        };
        struct After {
            q4_draft_lattice_t lattice;
            float logits[4];
            uint32_t tokens[4];
        };
        for (uint32_t n_lanes = 2; n_lanes <= 4u; ++n_lanes) {
            uint32_t pos[4];
            for (uint32_t l = 0; l < n_lanes; ++l) {
                pos[l] = prompt + 2u + 11u * l;
                b.check(q4_hal_reset_slot(b.hal, l), "reset");
                for (uint32_t at = 0; at < pos[l]; at += 1024u) {
                    q4_prefill_req_t r{};
                    r.slot_id = l;
                    r.start_pos = at;
                    r.n_tokens = std::min(1024u, pos[l] - at);
                    r.tokens = b.text.data() + at;
                    r.n_kv_pages = own;
                    r.kv_pages = b.pages.data() + l * own;
                    r.prev_token_1 = at >= 1u ? b.text[at - 1u] : b.info.pad_token_id;
                    r.prev_token_2 = at >= 2u ? b.text[at - 2u] : b.info.pad_token_id;
                    r.top_k = 1;
                    r.top_p = 1.0f;
                    q4_prefill_out_t o{};
                    b.check(q4_hal_prefill(b.hal, &r, &o, b.err, sizeof(b.err)), "prefill");
                }
            }
            uint32_t differ = 0, judged = 0, ties = 0, rejected = 0;
            std::vector<double> off, draft_off;
            for (uint32_t round = 0; round < 10u; ++round) {
                // Another number of proposals, and of right ones among them, for each lane and round.
                uint32_t extra[4] = {}, right[4] = {}, left = 8u - n_lanes;
                for (uint32_t l = 0; l < n_lanes; ++l) {
                    extra[l] = std::min(left, (round * 2u + 3u * l + 1u) % 6u);
                    right[l] = (round + 2u * l) % (extra[l] + 1u);
                    left -= extra[l];
                }
                After after[3][4] = {};
                bool whole[4] = {true, true, true, true}; // both ways accepted just the right ones
                for (uint32_t way = 0; way < 3u; ++way) {
                    if (way < 2u) {
                        std::vector<q4_decode_lane_t> together;
                        for (uint32_t l = 0; l < n_lanes; ++l) {
                            b.check(q4_hal_copy_slot(b.hal, l, l + 4u), "copy");
                            std::vector<uint32_t> rows{b.text[pos[l]]};
                            for (uint32_t i = 1; i <= extra[l]; ++i) rows.push_back(i <= right[l] ? b.text[pos[l] + i] : (way ? 1000u : 50000u) + 77u * i + l);
                            together.push_back(lane_of(l + 4u, pos[l], rows));
                        }
                        q4_decode_out_t o{};
                        b.check(q4_hal_decode_batch(b.hal, together.data(), n_lanes, &o, b.err, sizeof(b.err)), "decode");
                        for (uint32_t l = 0; l < n_lanes; ++l) whole[l] = whole[l] && o.lanes[l].emitted_count == right[l] + 1u;
                    } else {
                        for (uint32_t l = 0; l < n_lanes; ++l) {
                            for (uint32_t i = 0; i <= right[l]; ++i) plain_step(l, pos[l] + i);
                            b.check(q4_hal_copy_slot(b.hal, l, l + 4u), "copy");
                        }
                    }
                    for (uint32_t l = 0; l < n_lanes; ++l) {
                        const uint32_t next = pos[l] + right[l] + 1u;
                        if (!whole[l]) continue;
                        b.check(q4_hal_draft_lattice(b.hal, l + 4u, b.text[next], next, 8, &after[way][l].lattice, b.err, sizeof(b.err)), "draft");
                        for (uint32_t i = 0; i < 4u; ++i) {
                            const q4_decode_lane_out_t o = plain_step(l + 4u, next + i);
                            after[way][l].logits[i] = o.top_logit;
                            after[way][l].tokens[i] = o.emitted_tokens[0];
                        }
                    }
                }
                for (uint32_t l = 0; l < n_lanes; ++l) {
                    pos[l] += right[l] + 1u;
                    if (!whole[l]) {
                        ++ties; // a right token lost to another: 'loop' shows how close those are
                        continue;
                    }
                    ++judged;
                    rejected += extra[l] - right[l];
                    differ += std::memcmp(&after[0][l], &after[1][l], sizeof(After)) != 0;
                    for (uint32_t i = 0; i < 4u; ++i) off.push_back(std::fabs(after[0][l].logits[i] - after[2][l].logits[i]));
                    const q4_draft_lattice_t &x = after[0][l].lattice, &y = after[2][l].lattice;
                    for (uint32_t i = 0; i < Q4_DRAFT_CANDIDATES; ++i) {
                        for (uint32_t j = 0; j < Q4_DRAFT_CANDIDATES; ++j) {
                            if (x.token[0][i] == y.token[0][j]) draft_off.push_back(std::fabs(x.score[0][0][i] - y.score[0][0][j]));
                        }
                    }
                }
            }
            failed += differ != 0u || !judged;
            printf("%s %u lanes: %u of %u lane steps (%u rows rejected) leave something; from plain steps the logits are %.3f off (median; %.3f at most), "
                   "the next draft's scores %.3f; %u ended at a tie\n",
                   differ || !judged ? "FAIL" : "ok  ", n_lanes, differ, judged, rejected, median(off), *std::max_element(off.begin(), off.end()), median(draft_off), ties);
        }
        q4_hal_destroy(b.hal);
        return failed != 0u;
    }
    if (std::string(argv[4]) == "loop") {
        const uint32_t M = argc > 5 ? uint32_t(std::atoi(argv[5])) : 8u;
        const bool known = argc > 6; // the reply's own tokens as drafts, every other step with a wrong one
        b.check(q4_hal_copy_slot(b.hal, 1, 2), "copy");
        uint32_t pos = prompt, steps = 0, differ = 0;
        const double t = now_ms();
        while (pos + M + 1u < b.text.size()) {
            uint32_t drafts[Q4_DFLASH_BLOCK_SIZE] = {}, count = 0;
            b.check(q4_hal_dflash_draft(b.hal, 2, b.text[pos], pos, 8, drafts, &count, b.err, sizeof(b.err)), "draft");
            if (known) {
                std::copy_n(b.text.begin() + pos + 1u, 7, drafts);
                if (steps % 2u) drafts[(steps / 2u) % 7u] = 777u + steps;
            }
            std::vector<uint32_t> rows{b.text[pos]};
            rows.insert(rows.end(), drafts, drafts + M - 1u);
            uint32_t right = 0; // against the reply written without drafts
            while (right + 1u < M && rows[right + 1u] == b.text[pos + 1u + right]) ++right;
            const q4_decode_lane_out_t o = b.step(2, pos, rows);
            for (uint32_t i = 0; i < o.emitted_count; ++i) {
                if (o.emitted_tokens[i] == b.text[pos + 1u + i]) continue;
                // Judge the difference by the plain step at the same place, then go on with the known reply.
                b.check(q4_hal_copy_slot(b.hal, 1, 3), "copy");
                for (uint32_t p = prompt; p < pos + i; ++p) b.step(3, p, {b.text[p]});
                b.check(q4_hal_copy_slot(b.hal, 3, 0), "copy");
                uint32_t second = 0;
                const double gap = b.lead(0, pos + i, &second);
                printf("token %u differs: without drafts the best token leads by %.3f, %s\n", pos + 1u + i - prompt, gap,
                       second == o.emitted_tokens[i] ? "and the drafted step took the second" : "but the drafted step took neither of the two best");
                ++differ;
                break;
            }
            const uint32_t n = std::min(o.emitted_count, right + 1u);
            ++steps;
            if (n < o.emitted_count || n < right + 1u) {
                // The state holds a token of the other reply, or misses one: take the plain one up again.
                b.check(q4_hal_copy_slot(b.hal, 1, 2), "copy");
                for (uint32_t p = prompt; p < pos + n; ++p) b.step(2, p, {b.text[p]});
            }
            pos += n;
        }
        const double ms = now_ms() - t; // of use only when nothing differs
        printf("%u rows: %u tokens in %u steps (%.2f a step), %.1f ms a step, %.1f tok/s, %u differ\n", M, pos - prompt, steps,
               double(pos - prompt) / steps, ms / steps, (pos - prompt) / ms * 1e3, differ);
        q4_hal_destroy(b.hal);
        return 0;
    }
    for (uint32_t rep = 0; rep < 2u; ++rep) {
        for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 12u, 16u, 24u, 32u, 48u, 64u}) {
            double acc = 0;
            const double right = b.walk(prompt, M, M <= 8u ? 26u : 12u, 0, &acc);
            const double half = M > 2u ? b.walk(prompt, M, M <= 8u ? 26u : 12u, M / 2u, nullptr) : 0.0;
            printf("rows %2u: %.2f ms (%.1f tokens a step), half the rows wrong %.2f ms\n", M, right, acc, half);
        }
        b.check(q4_hal_copy_slot(b.hal, 1, 2), "copy");
        for (uint32_t block = 2; block <= 8u; ++block) {
            std::vector<double> ms;
            for (uint32_t i = 0; i < 24u; ++i) {
                q4_draft_lattice_t lat;
                const double t = now_ms();
                b.check(q4_hal_draft_lattice(b.hal, 2, b.text[prompt], prompt, block, &lat, b.err, sizeof(b.err)), "draft");
                if (i > 2u) ms.push_back(now_ms() - t);
            }
            printf("draft block %u: %.2f ms\n", block, median(ms));
        }
    }
    q4_hal_destroy(b.hal);
    return 0;
}

