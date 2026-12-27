#include "qwen4_hal.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

static double nowMs() {
    using Clock = std::chrono::steady_clock;
    static auto t0 = Clock::now();
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    printf("Starting test_hal_e2e...\n");
    const char *env_dir = std::getenv("Q4_MODEL_DIR");
    std::string dir = env_dir && env_dir[0]
        ? std::string(env_dir)
        : (std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/.cache/nanocode/offline/models/spellbreaker-v2-qwen4-35b-a3b-iq4-xs");
    std::string s1, s2;
    auto exists = [](const std::string &p) { return ::access(p.c_str(), R_OK) == 0; };
    if (exists(dir + "/Qwen4-35B-A3B-uncensored-IQ4_XS-no-ple.gguf")) {
        s1 = dir + "/Qwen4-35B-A3B-uncensored-IQ4_XS-no-ple.gguf";
        s2 = dir + "/ple-Qwen4-35B-A3B-uncensored-Q4_0.gguf";
    } else {
        s1 = dir + "/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
        s2 = dir + "/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf";
    }
    std::string dr = dir + "/draft";
    std::string ml = "build/qwen4.metallib";
    const bool fast_test = (std::getenv("Q4_FAST_TEST") != nullptr);
    printf("Model dir: %s\n  shard1=%s\n  shard2=%s\n", dir.c_str(), s1.c_str(), s2.c_str());

    q4_hal_config_t cfg{};
    cfg.gguf_shard1_path = s1.c_str();
    cfg.gguf_shard2_path = s2.c_str();
    cfg.draft_dir_path = dr.c_str();
    cfg.metallib_path = ml.c_str();
    cfg.max_kv_pages = 512; // 16384 tokens
    cfg.max_state_slots = 8;
    cfg.enable_ane = 1;
    cfg.ane_min_tokens = 64;
    cfg.enable_dflash = 1;
    cfg.enable_fp16_ane = 0;
    cfg.metal_budget_bytes = 23ULL * 1024 * 1024 * 1024;

    q4_hal_t *hal = nullptr;
    q4_model_info_t info{};
    char err[1024] = {};
    double t0 = nowMs();
    q4_status_t st = q4_hal_create(&cfg, &hal, &info, err, sizeof(err));
    if (st != Q4_OK) {
        fprintf(stderr, "q4_hal_create FAILED (%d): %s\n", int(st), err);
        return 1;
    }
    printf("Loaded in %.2f s | weights=%.2f GiB kv=%.2f GiB state=%.2f GiB ane=%.2f GiB total_metal=%.2f GiB ane_ready=%u dflash_ready=%u\n",
           (nowMs() - t0) / 1000.0,
           info.weights_bytes / 1073741824.0,
           info.kv_pool_bytes / 1073741824.0,
           info.state_pool_bytes / 1073741824.0,
           info.ane_weights_bytes / 1073741824.0,
           info.total_metal_bytes / 1073741824.0,
           info.ane_ready, info.dflash_ready);

    // Parse prompt tokens from argv
    std::vector<uint32_t> prompt;
    for (int i = 1; i < argc; ++i) prompt.push_back(uint32_t(strtoul(argv[i], nullptr, 10)));
    if (prompt.empty()) {
        // fallback: simple tokens
        prompt = {248045, 872, 198, 9707, 248046, 198, 248045, 77091, 198};
    }

    // 1. Greedy decode (32 tokens, no DFlash2 first)
    q4_hal_reset_slot(hal, 0);
    std::vector<uint32_t> pages;
    for (uint32_t p = 0; p < 192; ++p) pages.push_back(p);

    q4_prefill_req_t preq{};
    preq.slot_id = 0;
    preq.start_pos = 0;
    preq.n_tokens = uint32_t(prompt.size());
    preq.tokens = prompt.data();
    preq.n_kv_pages = uint32_t(pages.size());
    preq.kv_pages = pages.data();
    preq.use_ane = 0;
    preq.want_logits = 1;
    preq.prev_token_1 = info.pad_token_id;
    preq.prev_token_2 = info.pad_token_id;
    preq.temperature = 0.0f;
    preq.top_k = 1;
    preq.top_p = 1.0f;

    q4_prefill_out_t pout{};
    st = q4_hal_prefill(hal, &preq, &pout, err, sizeof(err));
    if (st != Q4_OK) {
        fprintf(stderr, "prefill FAILED (%d): %s\n", int(st), err);
        q4_hal_destroy(hal);
        return 1;
    }
    printf("Prefill (%zu tok, GPU): %.2f ms (%.1f tok/s) -> first_tok=%u top_logit=%.3f\n",
           prompt.size(), pout.gpu_us / 1000.0, prompt.size() / (pout.gpu_us * 1e-6),
           pout.next_token, pout.top_logit);

    std::vector<uint32_t> gen;
    gen.push_back(pout.next_token);
    uint32_t pos = uint32_t(prompt.size());
    uint32_t prev1 = prompt.back();
    uint32_t prev2 = prompt.size() >= 2 ? prompt[prompt.size() - 2] : info.pad_token_id;
    uint32_t cur = pout.next_token;

    double td0 = nowMs();
    const int n_gen = 48;
    for (int step = 0; step < n_gen; ++step) {
        q4_decode_lane_t lane{};
        lane.slot_id = 0;
        lane.pos = pos;
        lane.n_tokens = 1;
        lane.tokens[0] = cur;
        lane.prev_token_1 = prev1;
        lane.prev_token_2 = prev2;
        lane.n_kv_pages = uint32_t(pages.size());
        lane.kv_pages = pages.data();
        lane.temperature = 0.0f;
        lane.top_k = 1;
        lane.top_p = 1.0f;

        q4_decode_out_t dout{};
        st = q4_hal_decode_batch(hal, &lane, 1, &dout, err, sizeof(err));
        if (st != Q4_OK) {
            fprintf(stderr, "decode step %d FAILED (%d): %s\n", step, int(st), err);
            q4_hal_destroy(hal);
            return 1;
        }
        prev2 = prev1;
        prev1 = cur;
        cur = dout.lanes[0].emitted_tokens[0];
        gen.push_back(cur);
        pos += 1;
        if (cur == info.eos_token_id) break;
    }
    double decMs = nowMs() - td0;
    printf("Decode 1x (%zu tok, no-spec): %.2f ms -> %.2f tok/s\n",
           gen.size() - 1, decMs, (gen.size() - 1) / (decMs * 1e-3));
    printf("GEN_IDS:");
    for (uint32_t id : gen) printf(" %u", id);
    printf("\n");

    // 2. Greedy decode WITH DFlash2!
    if (info.dflash_ready) {
        q4_hal_reset_slot(hal, 0);
        st = q4_hal_prefill(hal, &preq, &pout, err, sizeof(err));
        std::vector<uint32_t> dgen;
        dgen.push_back(pout.next_token);
        pos = uint32_t(prompt.size());
        prev1 = prompt.back();
        prev2 = prompt.size() >= 2 ? prompt[prompt.size() - 2] : info.pad_token_id;
        cur = pout.next_token;
        uint32_t totalDrafted = 0, totalAccepted = 0, steps = 0;
        double ts0 = nowMs();
        while (dgen.size() < 49) {
            uint32_t drafts[Q4_DFLASH_BLOCK_SIZE] = {};
            uint32_t n_draft = 0;
            st = q4_hal_dflash_draft(hal, 0, cur, pos, Q4_DFLASH_BLOCK_SIZE, drafts, &n_draft, err, sizeof(err));
            if (st != Q4_OK) {
                fprintf(stderr, "dflash_draft FAILED: %s\n", err);
                break;
            }
            q4_decode_lane_t lane{};
            lane.slot_id = 0;
            lane.pos = pos;
            lane.n_tokens = 1 + n_draft;
            lane.tokens[0] = cur;
            for (uint32_t i = 0; i < n_draft; ++i) lane.tokens[1 + i] = drafts[i];
            lane.prev_token_1 = prev1;
            lane.prev_token_2 = prev2;
            lane.n_kv_pages = uint32_t(pages.size());
            lane.kv_pages = pages.data();
            lane.temperature = 0.0f;
            lane.top_k = 1;
            lane.top_p = 1.0f;
            q4_decode_out_t dout{};
            st = q4_hal_decode_batch(hal, &lane, 1, &dout, err, sizeof(err));
            if (st != Q4_OK) {
                fprintf(stderr, "dflash verify FAILED: %s\n", err);
                break;
            }
            totalDrafted += n_draft;
            totalAccepted += dout.lanes[0].accepted_count;
            steps += 1;
            uint32_t em = dout.lanes[0].emitted_count;
            bool hitEos = false;
            for (uint32_t i = 0; i < em; ++i) {
                prev2 = prev1;
                prev1 = (i == 0) ? cur : dout.lanes[0].emitted_tokens[i - 1];
                uint32_t tok = dout.lanes[0].emitted_tokens[i];
                dgen.push_back(tok);
                if (tok == info.eos_token_id) { hitEos = true; break; }
            }
            cur = dout.lanes[0].emitted_tokens[em - 1];
            pos += em;
            if (hitEos) break;
        }
        double dMs = nowMs() - ts0;
        printf("Decode 1x DFlash2 (%zu tok in %u steps): %.2f ms -> %.2f tok/s (acc=%u/%u = %.2f tok/step)\n",
               dgen.size() - 1, steps, dMs, (dgen.size() - 1) / (dMs * 1e-3),
               totalAccepted, totalDrafted, steps ? double(dgen.size() - 1) / steps : 0.0);
        printf("DFLASH_IDS:");
        for (uint32_t id : dgen) printf(" %u", id);
        printf("\n");
        size_t cmp_n = std::min(gen.size(), dgen.size());
        bool parity = (cmp_n > 0);
        for (size_t i = 0; i < cmp_n; ++i) {
            if (gen[i] != dgen[i]) { parity = false; break; }
        }
        printf("DFLASH_PARITY_EXACT=%d (checked %zu tokens)\n", parity ? 1 : 0, cmp_n);
    }

    // 3. Prefill benchmark S=1024: GPU-only vs Direct ANE || GPU!
    std::vector<uint32_t> longPrompt(1024);
    for (uint32_t i = 0; i < 1024; ++i) longPrompt[i] = prompt[i % prompt.size()];
    q4_prefill_req_t lreq = preq;
    lreq.n_tokens = 1024;
    lreq.tokens = longPrompt.data();

    q4_hal_reset_slot(hal, 1);
    lreq.slot_id = 1;
    lreq.use_ane = 0;
    double tg0 = nowMs();
    st = q4_hal_prefill(hal, &lreq, &pout, err, sizeof(err));
    double tgMs = nowMs() - tg0;
    printf("Prefill 1024 GPU-only: %.2f ms (%.1f tok/s) tok=%u logit=%.3f\n",
           tgMs, 1024.0 / (tgMs * 1e-3), pout.next_token, pout.top_logit);

    // 3a. Persistent SSD prefix cache save -> reset_slot -> load round-trip test!
    {
        const uint32_t n_save_pages = 32; // 1024 tokens / 32 tok/page
        std::vector<uint32_t> save_pages(n_save_pages);
        for (uint32_t p = 0; p < n_save_pages; ++p) save_pages[p] = p;
        const char *kv_path = "/tmp/test_hal_e2e_prefix_1024.q4kv";

        double tsv0 = nowMs();
        st = q4_hal_save_prefix_cache(hal, 1, save_pages.data(), n_save_pages, kv_path, err, sizeof(err));
        double saveMs = nowMs() - tsv0;
        if (st != Q4_OK) {
            fprintf(stderr, "save_prefix_cache FAILED (%d): %s\n", int(st), err);
            q4_hal_destroy(hal);
            return 1;
        }

        // Reference 4-step decode directly from slot 1 (using pages 0..32)
        std::vector<uint32_t> ref_pages = save_pages;
        ref_pages.push_back(32);
        uint32_t ref_toks[4] = {};
        float ref_logits[4] = {};
        uint32_t rpos = 1024, rcur = pout.next_token, rp1 = longPrompt[1023], rp2 = longPrompt[1022];
        for (int s = 0; s < 4; ++s) {
            q4_decode_lane_t lane{};
            lane.slot_id = 1;
            lane.pos = rpos;
            lane.n_tokens = 1;
            lane.tokens[0] = rcur;
            lane.prev_token_1 = rp1;
            lane.prev_token_2 = rp2;
            lane.n_kv_pages = uint32_t(ref_pages.size());
            lane.kv_pages = ref_pages.data();
            lane.temperature = 0.0f;
            lane.top_k = 1;
            lane.top_p = 1.0f;
            q4_decode_out_t dout{};
            st = q4_hal_decode_batch(hal, &lane, 1, &dout, err, sizeof(err));
            if (st != Q4_OK) { fprintf(stderr, "prefix ref decode FAILED: %s\n", err); return 1; }
            ref_toks[s] = dout.lanes[0].emitted_tokens[0];
            ref_logits[s] = dout.lanes[0].top_logit;
            rp2 = rp1; rp1 = rcur; rcur = ref_toks[s]; rpos += 1;
        }

        // Reset slot 1 AND load into a completely fresh slot (slot 3) + fresh KV pages (350..381)
        // to prove zero dependence on stale GPU state or stale KV pages!
        q4_hal_reset_slot(hal, 1);
        q4_hal_reset_slot(hal, 3);
        std::vector<uint32_t> load_pages(n_save_pages);
        for (uint32_t p = 0; p < n_save_pages; ++p) load_pages[p] = 350u + p;

        double tld0 = nowMs();
        st = q4_hal_load_prefix_cache(hal, 3, load_pages.data(), n_save_pages, kv_path, err, sizeof(err));
        double loadMs = nowMs() - tld0;
        ::unlink(kv_path);
        if (st != Q4_OK) {
            fprintf(stderr, "load_prefix_cache FAILED (%d): %s\n", int(st), err);
            q4_hal_destroy(hal);
            return 1;
        }

        std::vector<uint32_t> loaded_pages = load_pages;
        loaded_pages.push_back(350u + n_save_pages);
        bool exact = true;
        uint32_t lpos = 1024, lcur = pout.next_token, lp1 = longPrompt[1023], lp2 = longPrompt[1022];
        for (int s = 0; s < 4; ++s) {
            q4_decode_lane_t lane{};
            lane.slot_id = 3;
            lane.pos = lpos;
            lane.n_tokens = 1;
            lane.tokens[0] = lcur;
            lane.prev_token_1 = lp1;
            lane.prev_token_2 = lp2;
            lane.n_kv_pages = uint32_t(loaded_pages.size());
            lane.kv_pages = loaded_pages.data();
            lane.temperature = 0.0f;
            lane.top_k = 1;
            lane.top_p = 1.0f;
            q4_decode_out_t dout{};
            st = q4_hal_decode_batch(hal, &lane, 1, &dout, err, sizeof(err));
            if (st != Q4_OK) { fprintf(stderr, "prefix loaded decode FAILED: %s\n", err); return 1; }
            uint32_t gtok = dout.lanes[0].emitted_tokens[0];
            float glogit = dout.lanes[0].top_logit;
            if (gtok != ref_toks[s] || std::memcmp(&glogit, &ref_logits[s], sizeof(float)) != 0) {
                fprintf(stderr, "SSD PREFIX MISMATCH step %d: ref=(%u, %.6f) got=(%u, %.6f)\n",
                        s, ref_toks[s], ref_logits[s], gtok, glogit);
                exact = false;
            }
            lp2 = lp1; lp1 = lcur; lcur = gtok; lpos += 1;
        }
        printf("SSD_PREFIX_CACHE (32 pages / 1024 tok): save=%.2f ms load=%.2f ms exact_match=%d (tok0=%u logit0=%.4f)\n",
               saveMs, loadMs, exact ? 1 : 0, ref_toks[0], ref_logits[0]);
        if (!exact) {
            q4_hal_destroy(hal);
            return 1;
        }
    }

    q4_hal_reset_slot(hal, 1);
    lreq.use_ane = 1;
    double ta0 = nowMs();
    st = q4_hal_prefill(hal, &lreq, &pout, err, sizeof(err));
    double taMs = nowMs() - ta0;
    printf("Prefill 1024 ANE||GPU: %.2f ms (%.1f tok/s) tok=%u logit=%.3f ane_used=%u ane_fault=%u ane_ms=%.1f gpu_ms=%.1f\n",
           taMs, 1024.0 / (taMs * 1e-3), pout.next_token, pout.top_logit,
           pout.ane_used, pout.ane_faulted, pout.ane_us / 1000.0, pout.gpu_us / 1000.0);

    if (!fast_test) {
    // 3b. Prefill benchmark S=4096 GPU-only (kMaxM=1024 tiles!)
    std::vector<uint32_t> longPrompt4k(4096);
    for (uint32_t i = 0; i < 4096; ++i) longPrompt4k[i] = prompt[i % prompt.size()];
    q4_prefill_req_t lreq4k = preq;
    lreq4k.slot_id = 1;
    lreq4k.n_tokens = 4096;
    lreq4k.tokens = longPrompt4k.data();
    lreq4k.use_ane = 0;
    q4_hal_reset_slot(hal, 1);
    double t4kg0 = nowMs();
    st = q4_hal_prefill(hal, &lreq4k, &pout, err, sizeof(err));
    if (st != Q4_OK) { fprintf(stderr, "Prefill 4096 GPU FAILED: %s\n", err); return 1; }
    double t4kgMs = nowMs() - t4kg0;
    printf("Prefill 4096 GPU-only: %.2f ms (%.1f tok/s) tok=%u logit=%.3f\n",
           t4kgMs, 4096.0 / (t4kgMs * 1e-3), pout.next_token, pout.top_logit);

    // 3c. Prefill benchmark S=4096 ANE||GPU
    lreq4k.use_ane = 1;
    q4_hal_reset_slot(hal, 1);
    double t4k0 = nowMs();
    st = q4_hal_prefill(hal, &lreq4k, &pout, err, sizeof(err));
    if (st != Q4_OK) { fprintf(stderr, "Prefill 4096 ANE FAILED: %s\n", err); return 1; }
    double t4kMs = nowMs() - t4k0;
    printf("Prefill 4096 ANE||GPU: %.2f ms (%.1f tok/s) tok=%u logit=%.3f ane_used=%u ane_fault=%u ane_ms=%.1f gpu_ms=%.1f\n",
           t4kMs, 4096.0 / (t4kMs * 1e-3), pout.next_token, pout.top_logit,
           pout.ane_used, pout.ane_faulted, pout.ane_us / 1000.0, pout.gpu_us / 1000.0);

    // 3d. Long-Context Constant-Time QSA Decode benchmark at pos=8192 (sparse Top-512 split-block indexer!)
    {
        std::vector<uint32_t> pages8k;
        for (uint32_t p = 0; p < 320; ++p) pages8k.push_back(p);
        std::vector<uint32_t> prompt8k(8192);
        for (uint32_t i = 0; i < 8192; ++i) prompt8k[i] = prompt[i % prompt.size()];
        q4_hal_reset_slot(hal, 2);
        q4_prefill_req_t req8k = preq;
        req8k.slot_id = 2;
        req8k.n_tokens = 8192;
        req8k.tokens = prompt8k.data();
        req8k.n_kv_pages = uint32_t(pages8k.size());
        req8k.kv_pages = pages8k.data();
        req8k.use_ane = 0;
        double t8p0 = nowMs();
        st = q4_hal_prefill(hal, &req8k, &pout, err, sizeof(err));
        if (st != Q4_OK) { fprintf(stderr, "Prefill 8192 GPU FAILED: %s\n", err); return 1; }
        double t8pMs = nowMs() - t8p0;
        printf("Prefill 8192 GPU-only: %.2f ms (%.1f tok/s) tok=%u logit=%.3f\n",
               t8pMs, 8192.0 / (t8pMs * 1e-3), pout.next_token, pout.top_logit);

        uint32_t lpos = 8192;
        uint32_t lcur = pout.next_token;
        uint32_t lp1 = prompt8k[8191], lp2 = prompt8k[8190];
        double tl0 = nowMs();
        const int lsteps = 32;
        for (int s = 0; s < lsteps; ++s) {
            q4_decode_lane_t lane{};
            lane.slot_id = 2;
            lane.pos = lpos;
            lane.n_tokens = 1;
            lane.tokens[0] = lcur;
            lane.prev_token_1 = lp1;
            lane.prev_token_2 = lp2;
            lane.n_kv_pages = uint32_t(pages8k.size());
            lane.kv_pages = pages8k.data();
            lane.temperature = 0.0f;
            lane.top_k = 1;
            lane.top_p = 1.0f;
            q4_decode_out_t dout{};
            st = q4_hal_decode_batch(hal, &lane, 1, &dout, err, sizeof(err));
            if (st != Q4_OK) { fprintf(stderr, "Long-ctx decode step %d FAILED: %s\n", s, err); return 1; }
            lp2 = lp1; lp1 = lcur; lcur = dout.lanes[0].emitted_tokens[0]; lpos += 1;
        }
        double tlMs = nowMs() - tl0;
        printf("Decode 1x long-ctx pos=8192 (%d tok, no-spec): %.2f ms -> %.2f tok/s\n",
               lsteps, tlMs, lsteps / (tlMs * 1e-3));
    }

    } // end if (!fast_test)

    // 4. Batched decode B=1, B=2, B=4, B=8
    for (uint32_t B : {1u, 2u, 4u, 8u}) {
        std::vector<uint32_t> lanePages[8];
        uint32_t bcur[8] = {};
        for (uint32_t b = 0; b < B; ++b) {
            q4_hal_reset_slot(hal, b);
            for (uint32_t p = 0; p < 16; ++p) lanePages[b].push_back(b * 16 + p);
            q4_prefill_req_t r = preq;
            r.slot_id = b;
            r.n_kv_pages = 16;
            r.kv_pages = lanePages[b].data();
            q4_hal_prefill(hal, &r, &pout, err, sizeof(err));
            bcur[b] = pout.next_token;
        }
        uint32_t bpos = uint32_t(prompt.size());
        double tb0 = nowMs();
        const int bsteps = 32;
        for (int s = 0; s < bsteps; ++s) {
            q4_decode_lane_t lanes[8]{};
            for (uint32_t b = 0; b < B; ++b) {
                lanes[b].slot_id = b;
                lanes[b].pos = bpos;
                lanes[b].n_tokens = 1;
                lanes[b].tokens[0] = bcur[b];
                lanes[b].prev_token_1 = prompt.back();
                lanes[b].prev_token_2 = prompt.size() >= 2 ? prompt[prompt.size() - 2] : info.pad_token_id;
                lanes[b].n_kv_pages = 16;
                lanes[b].kv_pages = lanePages[b].data();
                lanes[b].temperature = 0.0f;
                lanes[b].top_k = 1;
                lanes[b].top_p = 1.0f;
            }
            q4_decode_out_t dout{};
            st = q4_hal_decode_batch(hal, lanes, B, &dout, err, sizeof(err));
            if (st != Q4_OK) { fprintf(stderr, "B=%u FAILED: %s\n", B, err); break; }
            for (uint32_t b = 0; b < B; ++b) bcur[b] = dout.lanes[b].emitted_tokens[0];
            bpos += 1;
        }
        double tbMs = nowMs() - tb0;
        printf("Batched decode B=%u (%u tok total): %.2f ms -> %.2f agg tok/s (%.2f per lane)\n",
               B, B * bsteps, tbMs, (B * bsteps) / (tbMs * 1e-3), bsteps / (tbMs * 1e-3));
    }

    q4_hal_stats_t stats{};
    q4_hal_stats(hal, &stats);
    printf("STATS: metal=%.2f GiB ane_calls=%llu ane_faults=%llu prefill_tok=%llu decode_tok=%llu\n",
           stats.metal_allocated_bytes / 1073741824.0,
           (unsigned long long)stats.ane_calls,
           (unsigned long long)stats.ane_faults,
           (unsigned long long)stats.prefill_tokens_total,
           (unsigned long long)stats.decode_tokens_total);

    q4_hal_destroy(hal);
    return 0;
}
