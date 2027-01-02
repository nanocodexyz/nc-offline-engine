#define _POSIX_C_SOURCE 200809L
#include "qwen4_hal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define STUB_EOS_TOKEN 257u
#define STUB_PAD_TOKEN 258u
#define STUB_THINK_OPEN 259u
#define STUB_THINK_CLOSE 260u
#define STUB_TOOL_OPEN 261u
#define STUB_TOOL_CLOSE 262u
#define STUB_MAX_SLOTS 64u
#define STUB_MAX_SCRIPT 4096u

/*
 * Test directives, read from the prompt text. Prompts without them behave as before.
 *   stub_emit:<hex>;   reply with exactly these bytes, one token per byte, then EOS
 *   stub_loop          repeat the reply forever instead of emitting EOS
 *   stub_params        reply with the sampling parameters the HAL received
 *   stub_delay_ms:<n>; sleep n ms in every decode step
 *   stub_fail_at:<n>;  fail the decode call once n reply tokens have been produced
 */

typedef struct {
    uint32_t script[STUB_MAX_SCRIPT];
    uint32_t script_len;
    uint32_t cursor;
    uint32_t slow_mode;
    uint32_t has_tools;
    uint32_t custom[STUB_MAX_SCRIPT];
    uint32_t custom_len;
    uint32_t loop;
    uint32_t want_params;
    uint32_t delay_ms;
    uint32_t fail_at;
    uint32_t produced;
    uint32_t dirty; /* state from an earlier prefill; only q4_hal_reset_slot clears it */
    uint32_t len;   /* tokens this state has seen, and a hash of them */
    uint64_t history;
} stub_slot_t;

/* KV depends on everything before it: the history hash before the page's first and after its last token. */
typedef struct {
    uint64_t before;
    uint64_t after;
} stub_page_t;

typedef struct {
    char magic[8];
    uint32_t n_kv_pages;
    uint32_t slot_bytes;
} stub_file_header_t;

struct q4_hal {
    q4_hal_config_t cfg;
    uint32_t max_kv_pages;
    uint32_t max_state_slots;
    uint32_t weights_loaded;
    uint32_t residency_held;
    uint32_t weights_cold;
    uint32_t fail_next_restore;
    uint32_t ane_ready;
    uint32_t dflash_ready;
    uint64_t weights_bytes;
    uint64_t kv_pool_bytes;
    uint64_t state_pool_bytes;
    uint64_t ane_weights_bytes;
    uint64_t ane_calls;
    uint64_t ane_faults;
    uint64_t prefill_tokens_total;
    uint64_t decode_tokens_total;
    uint64_t dflash_drafts_total;
    uint64_t dflash_accepted_total;
    stub_page_t *pages;
    stub_slot_t slots[STUB_MAX_SLOTS];
};

static void write_err(char *err_buf, uint32_t err_cap, const char *msg) {
    if (!err_buf || err_cap == 0u || !msg) {
        return;
    }
    size_t len = strlen(msg);
    if (len >= err_cap) {
        len = (size_t)err_cap - 1u;
    }
    memcpy(err_buf, msg, len);
    err_buf[len] = '\0';
}

/* True when the slot has seen exactly pos tokens and the pages hold the KV of those same tokens. */
static int holds_history(const q4_hal_t *hal, const stub_slot_t *slot, uint32_t pos, const uint32_t *kv_pages,
                         uint32_t n_kv_pages) {
    uint32_t used = (pos + Q4_KV_PAGE_TOKENS - 1u) / Q4_KV_PAGE_TOKENS;
    uint64_t history = 0u;
    if (slot->len != pos || n_kv_pages < used) {
        return 0;
    }
    for (uint32_t i = 0u; i < used; ++i) {
        if (kv_pages[i] >= hal->max_kv_pages || hal->pages[kv_pages[i]].before != history) {
            return 0;
        }
        history = hal->pages[kv_pages[i]].after;
    }
    return history == slot->history;
}

static int feed_token(q4_hal_t *hal, stub_slot_t *slot, uint32_t token, const uint32_t *kv_pages,
                      uint32_t n_kv_pages) {
    uint32_t at = slot->len / Q4_KV_PAGE_TOKENS;
    if (at >= n_kv_pages || kv_pages[at] >= hal->max_kv_pages) {
        return 0;
    }
    stub_page_t *page = &hal->pages[kv_pages[at]];
    if (slot->len % Q4_KV_PAGE_TOKENS == 0u) {
        page->before = slot->history;
    }
    slot->history = (slot->history ^ (token + 1u)) * 0x100000001b3ULL + 1u;
    slot->len += 1u;
    page->after = slot->history;
    return 1;
}

static void sleep_ms(uint32_t ms) {
    if (ms == 0u) {
        return;
    }
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)((ms % 1000u) * 1000000u);
    nanosleep(&ts, NULL);
}

static int tokens_contain_ascii(const uint32_t *tokens, uint32_t n_tokens, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0u || n_tokens < (uint32_t)nlen) {
        return 0;
    }
    for (uint32_t i = 0u; i + (uint32_t)nlen <= n_tokens; ++i) {
        int matched = 1;
        for (size_t j = 0u; j < nlen; ++j) {
            if (tokens[i + (uint32_t)j] != (uint32_t)(unsigned char)needle[j]) {
                matched = 0;
                break;
            }
        }
        if (matched) {
            return 1;
        }
    }
    return 0;
}

/* Index just past needle, or 0 when it is absent. The last match wins: it is the newest message. */
static uint32_t find_after(const uint32_t *tokens, uint32_t n_tokens, const char *needle) {
    uint32_t nlen = (uint32_t)strlen(needle);
    for (uint32_t end = n_tokens; end >= nlen; --end) {
        uint32_t j = 0u;
        while (j < nlen && tokens[end - nlen + j] == (uint32_t)(unsigned char)needle[j]) {
            ++j;
        }
        if (j == nlen) {
            return end;
        }
    }
    return 0u;
}

static uint32_t parse_u32_at(const uint32_t *tokens, uint32_t n_tokens, uint32_t at) {
    uint32_t v = 0u;
    while (at < n_tokens && tokens[at] >= '0' && tokens[at] <= '9') {
        v = v * 10u + (tokens[at++] - '0');
    }
    return v;
}

static int hex_nibble(uint32_t t) {
    if (t >= '0' && t <= '9') {
        return (int)(t - '0');
    }
    return (t >= 'a' && t <= 'f') ? (int)(t - 'a' + 10u) : -1;
}

static void parse_directives(stub_slot_t *slot, const uint32_t *tokens, uint32_t n_tokens) {
    uint32_t at = find_after(tokens, n_tokens, "stub_emit:");
    if (at) {
        slot->custom_len = 0u;
        while (at + 1u < n_tokens && slot->custom_len + 1u < STUB_MAX_SCRIPT) {
            int hi = hex_nibble(tokens[at]);
            int lo = hex_nibble(tokens[at + 1u]);
            if (hi < 0 || lo < 0) {
                break;
            }
            slot->custom[slot->custom_len++] = (uint32_t)(hi * 16 + lo);
            at += 2u;
        }
    }
    if (find_after(tokens, n_tokens, "stub_loop")) {
        slot->loop = 1u;
    }
    if (find_after(tokens, n_tokens, "stub_params")) {
        slot->want_params = 1u;
    }
    if ((at = find_after(tokens, n_tokens, "stub_delay_ms:")) != 0u) {
        slot->delay_ms = parse_u32_at(tokens, n_tokens, at);
    }
    if ((at = find_after(tokens, n_tokens, "stub_fail_at:")) != 0u) {
        slot->fail_at = parse_u32_at(tokens, n_tokens, at);
    }
}

static void push_token(stub_slot_t *slot, uint32_t tok) {
    if (slot->script_len < STUB_MAX_SCRIPT) {
        slot->script[slot->script_len++] = tok;
    }
}

static void push_ascii(stub_slot_t *slot, const char *s) {
    for (size_t i = 0u; s[i] != '\0'; ++i) {
        push_token(slot, (uint32_t)(unsigned char)s[i]);
    }
}

static void build_slot_script(stub_slot_t *slot, const q4_prefill_req_t *req) {
    const uint32_t *tokens = req->tokens;
    uint32_t n_tokens = req->n_tokens;
    int think_open = (n_tokens > 0u && tokens[n_tokens - 1u] == STUB_THINK_OPEN);

    slot->script_len = 0u;
    slot->cursor = 0u;
    slot->produced = 0u;

    if (slot->custom_len > 0u) {
        memcpy(slot->script, slot->custom, slot->custom_len * sizeof(slot->script[0]));
        slot->script_len = slot->custom_len;
        push_token(slot, STUB_EOS_TOKEN);
        return;
    }
    if (slot->want_params) {
        char buf[160];
        (void)snprintf(buf, sizeof(buf), "seed=%llu temperature=%g top_k=%u top_p=%g",
                       (unsigned long long)req->rng_seed, (double)req->temperature, req->top_k,
                       (double)req->top_p);
        if (think_open) {
            push_token(slot, STUB_THINK_CLOSE);
        }
        push_ascii(slot, buf);
        push_token(slot, STUB_EOS_TOKEN);
        return;
    }
    if (think_open) {
        push_ascii(slot, "plan");
        push_token(slot, STUB_THINK_CLOSE);
    }
    if (slot->slow_mode) {
        for (uint32_t i = 0u; i < 64u; ++i) {
            push_ascii(slot, "tick ");
        }
        push_token(slot, STUB_EOS_TOKEN);
        return;
    }
    if (slot->has_tools) {
        push_token(slot, STUB_TOOL_OPEN);
        push_ascii(slot, "\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n");
        push_token(slot, STUB_TOOL_CLOSE);
        push_token(slot, STUB_EOS_TOKEN);
        return;
    }
    push_ascii(slot, "Hello from stub.");
    push_token(slot, STUB_EOS_TOKEN);
}

static uint32_t next_script_token(stub_slot_t *slot) {
    slot->produced += 1u;
    if (slot->loop && slot->script_len > 1u && slot->cursor + 1u >= slot->script_len) {
        slot->cursor = 0u;
    }
    if (slot->cursor < slot->script_len) {
        return slot->script[slot->cursor++];
    }
    return STUB_EOS_TOKEN;
}

q4_status_t q4_hal_create(const q4_hal_config_t *cfg, q4_hal_t **out, q4_model_info_t *info,
                          char *err_buf, uint32_t err_cap) {
    if (!cfg || !out) {
        write_err(err_buf, err_cap, "stub: null cfg or out");
        return Q4_ERR_ARG;
    }
    q4_hal_t *hal = (q4_hal_t *)calloc(1u, sizeof(q4_hal_t));
    if (!hal) {
        write_err(err_buf, err_cap, "stub: oom");
        return Q4_ERR_OOM;
    }
    hal->cfg = *cfg;
    hal->max_kv_pages = cfg->max_kv_pages ? cfg->max_kv_pages : 2048u;
    hal->max_state_slots = cfg->max_state_slots ? cfg->max_state_slots : 16u;
    if (hal->max_state_slots > STUB_MAX_SLOTS) {
        hal->max_state_slots = STUB_MAX_SLOTS;
    }
    hal->pages = (stub_page_t *)calloc(hal->max_kv_pages, sizeof(stub_page_t));
    if (!hal->pages) {
        free(hal);
        write_err(err_buf, err_cap, "stub: oom");
        return Q4_ERR_OOM;
    }
    hal->weights_loaded = 1u;
    hal->fail_next_restore = cfg->metallib_path && strstr(cfg->metallib_path, "fail-next-restore") != NULL;
    hal->ane_ready = cfg->enable_ane ? 1u : 0u;
    hal->dflash_ready = cfg->enable_dflash ? 1u : 0u;
    hal->weights_bytes = 64ULL * 1024ULL * 1024ULL;
    hal->kv_pool_bytes = (uint64_t)hal->max_kv_pages * 16384ULL;
    hal->state_pool_bytes = (uint64_t)hal->max_state_slots * 65536ULL;
    hal->ane_weights_bytes = hal->ane_ready ? (8ULL * 1024ULL * 1024ULL) : 0ULL;

    if (info) {
        memset(info, 0, sizeof(*info));
        info->vocab_size = 263u;
        info->hidden_size = 2048u;
        info->num_layers = 40u;
        info->num_qsa_layers = 10u;
        info->num_gdn_layers = 30u;
        info->max_context = hal->max_kv_pages * Q4_KV_PAGE_TOKENS;
        info->max_kv_pages = hal->max_kv_pages;
        info->max_state_slots = hal->max_state_slots;
        info->eos_token_id = STUB_EOS_TOKEN;
        info->pad_token_id = STUB_PAD_TOKEN;
        info->ane_ready = hal->ane_ready;
        info->dflash_ready = hal->dflash_ready;
        info->weights_bytes = hal->weights_bytes;
        info->kv_pool_bytes = hal->kv_pool_bytes;
        info->state_pool_bytes = hal->state_pool_bytes;
        info->ane_weights_bytes = hal->ane_weights_bytes;
        info->total_metal_bytes = hal->weights_bytes + hal->kv_pool_bytes + hal->state_pool_bytes;
    }
    *out = hal;
    return Q4_OK;
}

void q4_hal_destroy(q4_hal_t *hal) {
    if (hal) {
        free(hal->pages);
    }
    free(hal);
}

q4_status_t q4_hal_release_weights(q4_hal_t *hal, char *err_buf, uint32_t err_cap) {
    if (!hal) {
        write_err(err_buf, err_cap, "stub: null hal");
        return Q4_ERR_ARG;
    }
    hal->weights_loaded = 0u;
    hal->residency_held = 0u;
    hal->weights_cold = 1u;
    return Q4_OK;
}

q4_status_t q4_hal_acquire_residency(q4_hal_t *hal, q4_residency_t *out, char *err_buf, uint32_t err_cap) {
    if (!hal || !out) {
        write_err(err_buf, err_cap, "stub: null argument");
        return Q4_ERR_ARG;
    }
    memset(out, 0, sizeof(*out));
    if (!hal->weights_loaded) {
        write_err(err_buf, err_cap, "stub: weights released");
        return Q4_ERR_STATE;
    }
    if (hal->weights_cold) {
        out->paged_in_bytes = hal->weights_bytes;
        out->elapsed_us = 1000u;
    }
    hal->weights_cold = 0u;
    hal->residency_held = 1u;
    return Q4_OK;
}

q4_status_t q4_hal_keep_residency(q4_hal_t *hal, uint32_t *held) {
    if (!hal || !held) {
        return Q4_ERR_ARG;
    }
    *held = hal->residency_held;
    return Q4_OK;
}

/* The stub evicts everything as soon as the hold ends, the worst case on a busy machine. */
q4_status_t q4_hal_drop_residency(q4_hal_t *hal) {
    if (!hal) {
        return Q4_ERR_ARG;
    }
    hal->residency_held = 0u;
    hal->weights_cold = 1u;
    return Q4_OK;
}

q4_status_t q4_hal_restore_weights(q4_hal_t *hal, char *err_buf, uint32_t err_cap) {
    if (!hal) {
        write_err(err_buf, err_cap, "stub: null hal");
        return Q4_ERR_ARG;
    }
    if (hal->fail_next_restore) {
        hal->fail_next_restore = 0u;
        write_err(err_buf, err_cap, "stub: restore failed");
        return Q4_ERR_IO;
    }
    hal->weights_loaded = 1u;
    return Q4_OK;
}

q4_status_t q4_hal_reset_slot(q4_hal_t *hal, uint32_t slot_id) {
    if (!hal || slot_id >= hal->max_state_slots) {
        return Q4_ERR_ARG;
    }
    memset(&hal->slots[slot_id], 0, sizeof(hal->slots[slot_id]));
    return Q4_OK;
}

q4_status_t q4_hal_copy_slot(q4_hal_t *hal, uint32_t src_slot, uint32_t dst_slot) {
    if (!hal || src_slot >= hal->max_state_slots || dst_slot >= hal->max_state_slots) {
        return Q4_ERR_ARG;
    }
    hal->slots[dst_slot] = hal->slots[src_slot];
    return Q4_OK;
}

q4_status_t q4_hal_save_prefix_cache(q4_hal_t *hal, uint32_t slot_id, const uint32_t *kv_pages, uint32_t n_kv_pages,
                                     const char *file_path, char *err_buf, uint32_t err_cap) {
    if (!hal || !file_path || slot_id >= hal->max_state_slots) {
        write_err(err_buf, err_cap, "stub: invalid save arguments");
        return Q4_ERR_ARG;
    }
    FILE *f = fopen(file_path, "wb");
    if (!f) {
        write_err(err_buf, err_cap, "stub: cannot create the file");
        return Q4_ERR_IO;
    }
    stub_file_header_t h = {{'S', 'T', 'U', 'B', 'K', 'V', '0', '1'}, n_kv_pages, sizeof(stub_slot_t)};
    int ok = fwrite(&h, sizeof(h), 1u, f) == 1u;
    for (uint32_t i = 0u; i < n_kv_pages && ok; ++i) {
        ok = kv_pages[i] < hal->max_kv_pages && fwrite(&hal->pages[kv_pages[i]], sizeof(stub_page_t), 1u, f) == 1u;
    }
    ok = ok && fwrite(&hal->slots[slot_id], sizeof(stub_slot_t), 1u, f) == 1u;
    ok = fclose(f) == 0 && ok;
    if (!ok) {
        (void)remove(file_path);
        write_err(err_buf, err_cap, "stub: cannot write the file");
        return Q4_ERR_IO;
    }
    return Q4_OK;
}

/* Like the Metal HAL, this writes nothing before the whole file has been read and checked. */
q4_status_t q4_hal_load_prefix_cache(q4_hal_t *hal, uint32_t slot_id, const uint32_t *kv_pages, uint32_t n_kv_pages,
                                     const char *file_path, char *err_buf, uint32_t err_cap) {
    if (!hal || !file_path || slot_id >= hal->max_state_slots) {
        write_err(err_buf, err_cap, "stub: invalid load arguments");
        return Q4_ERR_ARG;
    }
    FILE *f = fopen(file_path, "rb");
    stub_page_t *pages = (stub_page_t *)calloc(n_kv_pages + 1u, sizeof(stub_page_t));
    stub_slot_t slot;
    stub_file_header_t h;
    int ok = f && pages && fread(&h, sizeof(h), 1u, f) == 1u && memcmp(h.magic, "STUBKV01", 8u) == 0 &&
             h.n_kv_pages == n_kv_pages && h.slot_bytes == sizeof(slot) &&
             fread(pages, sizeof(stub_page_t), n_kv_pages, f) == n_kv_pages && fread(&slot, sizeof(slot), 1u, f) == 1u;
    for (uint32_t i = 0u; i < n_kv_pages && ok; ++i) {
        ok = kv_pages[i] < hal->max_kv_pages;
    }
    if (ok) {
        for (uint32_t i = 0u; i < n_kv_pages; ++i) {
            hal->pages[kv_pages[i]] = pages[i];
        }
        hal->slots[slot_id] = slot;
    } else {
        write_err(err_buf, err_cap, "stub: the file does not match this prefix");
    }
    free(pages);
    if (f) {
        (void)fclose(f);
    }
    return ok ? Q4_OK : Q4_ERR_IO;
}

q4_status_t q4_hal_prefill(q4_hal_t *hal, const q4_prefill_req_t *req, q4_prefill_out_t *out,
                           char *err_buf, uint32_t err_cap) {
    if (!hal || !req || !out || req->slot_id >= hal->max_state_slots) {
        write_err(err_buf, err_cap, "stub: invalid prefill args");
        return Q4_ERR_ARG;
    }
    if (!hal->weights_loaded) {
        write_err(err_buf, err_cap, "stub: weights released");
        return Q4_ERR_STATE;
    }
    /* Contract: computing without residency costs tens of seconds on the real HAL, so the stub refuses it. */
    if (!hal->residency_held) {
        write_err(err_buf, err_cap, "stub: prefill without residency");
        return Q4_ERR_STATE;
    }
    memset(out, 0, sizeof(*out));
    hal->prefill_tokens_total += req->n_tokens;
    if (req->use_ane && hal->ane_ready) {
        hal->ane_calls += 1u;
        out->ane_used = 1u;
        out->ane_us = 100u;
    }
    out->gpu_us = 150u;
    out->top_logit = 10.0f;

    stub_slot_t *slot = &hal->slots[req->slot_id];
    if (req->start_pos == 0u && slot->dirty) {
        /* The Metal HAL has no reset here either: it would start from the old recurrent state. */
        write_err(err_buf, err_cap, "stub: prefill at position 0 in a slot that was not reset");
        return Q4_ERR_STATE;
    }
    if (!holds_history(hal, slot, req->start_pos, req->kv_pages, req->n_kv_pages)) {
        write_err(err_buf, err_cap, "stub: prefill continues from other state or KV");
        return Q4_ERR_STATE;
    }
    slot->dirty = 1u;
    if (req->start_pos == 0u) {
        slot->has_tools = 0u;
        slot->slow_mode = 0u;
        slot->custom_len = 0u;
        slot->loop = 0u;
        slot->want_params = 0u;
        slot->delay_ms = 0u;
        slot->fail_at = 0u;
    }
    parse_directives(slot, req->tokens, req->n_tokens);
    if (tokens_contain_ascii(req->tokens, req->n_tokens, "<tools>")) {
        slot->has_tools = 1u;
    }
    if (tokens_contain_ascii(req->tokens, req->n_tokens, "slow_stream")) {
        slot->slow_mode = 1u;
    }
    for (uint32_t i = 0u; i < req->n_tokens; ++i) {
        if (!feed_token(hal, slot, req->tokens[i], req->kv_pages, req->n_kv_pages)) {
            write_err(err_buf, err_cap, "stub: prefill past its KV pages");
            return Q4_ERR_ARG;
        }
        if (req->checkpoint_offset == i + 1u && req->checkpoint_slot_id < hal->max_state_slots) {
            hal->slots[req->checkpoint_slot_id] = *slot;
        }
    }
    if (req->want_logits) {
        build_slot_script(slot, req);
        out->next_token = next_script_token(slot);
        hal->decode_tokens_total += 1u;
    }
    return Q4_OK;
}

q4_status_t q4_hal_decode_batch(q4_hal_t *hal, const q4_decode_lane_t *lanes, uint32_t n_lanes,
                                q4_decode_out_t *out, char *err_buf, uint32_t err_cap) {
    if (!hal || !lanes || !out || n_lanes == 0u || n_lanes > Q4_MAX_BATCH_LANES) {
        write_err(err_buf, err_cap, "stub: invalid decode args");
        return Q4_ERR_ARG;
    }
    if (!hal->weights_loaded) {
        write_err(err_buf, err_cap, "stub: weights released");
        return Q4_ERR_STATE;
    }
    if (!hal->residency_held) {
        write_err(err_buf, err_cap, "stub: decode without residency");
        return Q4_ERR_STATE;
    }
    memset(out, 0, sizeof(*out));
    out->n_lanes = n_lanes;
    out->gpu_us = 200u;

    uint32_t need_delay = 0u;
    uint32_t delay_ms = 0u;
    for (uint32_t i = 0u; i < n_lanes; ++i) {
        const q4_decode_lane_t *ln = &lanes[i];
        if (ln->slot_id >= hal->max_state_slots || ln->n_tokens == 0u || ln->n_tokens > Q4_MAX_SPEC_TOKENS) {
            write_err(err_buf, err_cap, "stub: invalid lane");
            return Q4_ERR_ARG;
        }
        stub_slot_t *slot = &hal->slots[ln->slot_id];
        if (slot->slow_mode) {
            need_delay = 1u;
        }
        if (slot->delay_ms > delay_ms) {
            delay_ms = slot->delay_ms;
        }
        if (slot->fail_at > 0u && slot->produced >= slot->fail_at) {
            write_err(err_buf, err_cap, "stub: requested decode failure");
            return Q4_ERR_STATE;
        }
        if (!holds_history(hal, slot, ln->pos, ln->kv_pages, ln->n_kv_pages)) {
            write_err(err_buf, err_cap, "stub: decode continues from other state or KV");
            return Q4_ERR_STATE;
        }
        q4_decode_lane_out_t *lo = &out->lanes[i];
        lo->top_logit = 10.0f;
        uint32_t draft_len = ln->n_tokens - 1u;
        uint32_t accepted = 0u;
        for (uint32_t d = 0u; d < draft_len; ++d) {
            uint32_t expected = next_script_token(slot);
            if (expected == ln->tokens[1u + d]) {
                lo->emitted_tokens[lo->emitted_count++] = expected;
                accepted += 1u;
                hal->dflash_accepted_total += 1u;
                if (expected == STUB_EOS_TOKEN) {
                    break;
                }
            } else {
                lo->emitted_tokens[lo->emitted_count++] = expected;
                break;
            }
        }
        if (lo->emitted_count == accepted) {
            uint32_t bonus = next_script_token(slot);
            if (lo->emitted_count < Q4_MAX_SPEC_TOKENS) {
                lo->emitted_tokens[lo->emitted_count++] = bonus;
            }
        }
        lo->accepted_count = accepted;
        for (uint32_t t = 0u; t <= accepted && t < ln->n_tokens; ++t) {
            if (!feed_token(hal, slot, ln->tokens[t], ln->kv_pages, ln->n_kv_pages)) {
                write_err(err_buf, err_cap, "stub: decode past its KV pages");
                return Q4_ERR_ARG;
            }
        }
        hal->decode_tokens_total += lo->emitted_count;
    }
    if (need_delay) {
        sleep_ms(30u);
    }
    sleep_ms(delay_ms);
    return Q4_OK;
}

// The script's next tokens lead at every position, far ahead of fifteen others.
q4_status_t q4_hal_draft_lattice(q4_hal_t *hal, uint32_t slot_id, uint32_t last_token, uint32_t pos,
                                 uint32_t block_size, q4_draft_lattice_t *out, char *err_buf, uint32_t err_cap) {
    (void)last_token;
    (void)pos;
    if (!hal || !out || slot_id >= hal->max_state_slots) {
        write_err(err_buf, err_cap, "stub: invalid draft arguments");
        return Q4_ERR_ARG;
    }
    if (!hal->weights_loaded || !hal->dflash_ready) {
        write_err(err_buf, err_cap, "stub: dflash unavailable");
        return Q4_ERR_STATE;
    }
    if (block_size < 2u) {
        block_size = 2u;
    }
    if (block_size > Q4_DFLASH_BLOCK_SIZE) {
        block_size = Q4_DFLASH_BLOCK_SIZE;
    }
    stub_slot_t *slot = &hal->slots[slot_id];
    memset(out, 0, sizeof(*out));
    out->n_positions = block_size - 1u;
    if (slot->slow_mode && out->n_positions > 1u) {
        out->n_positions = 1u;
    }
    for (uint32_t p = 0u; p < out->n_positions; ++p) {
        uint32_t idx = slot->cursor + p;
        uint32_t next = (idx < slot->script_len) ? slot->script[idx] : STUB_EOS_TOKEN;
        for (uint32_t j = 0u; j < Q4_DRAFT_CANDIDATES; ++j) {
            out->token[p][j] = next + j;
            for (uint32_t i = 0u; i < Q4_DRAFT_CANDIDATES; ++i) {
                out->score[p][i][j] = j ? 0.0f : 12.0f;
            }
        }
    }
    hal->dflash_drafts_total += out->n_positions;
    return Q4_OK;
}

q4_status_t q4_hal_stats(const q4_hal_t *hal, q4_hal_stats_t *out) {
    if (!hal || !out) {
        return Q4_ERR_ARG;
    }
    memset(out, 0, sizeof(*out));
    uint64_t resident_weights = hal->weights_loaded ? hal->weights_bytes : 0ULL;
    out->metal_allocated_bytes = resident_weights + hal->kv_pool_bytes + hal->state_pool_bytes;
    out->metal_recommended_bytes = hal->cfg.metal_budget_bytes;
    out->ane_calls = hal->ane_calls;
    out->ane_faults = hal->ane_faults;
    out->prefill_tokens_total = hal->prefill_tokens_total;
    out->decode_tokens_total = hal->decode_tokens_total;
    out->dflash_drafts_total = hal->dflash_drafts_total;
    out->dflash_accepted_total = hal->dflash_accepted_total;
    out->weights_loaded = hal->weights_loaded;
    out->ane_loaded = hal->weights_loaded ? hal->ane_ready : 0u;
    out->weights_mapped_bytes = resident_weights;
    out->weights_resident_bytes = hal->weights_cold ? 0ULL : resident_weights;
    out->residency_held = hal->residency_held;
    return Q4_OK;
}
