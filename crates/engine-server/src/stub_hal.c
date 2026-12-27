#define _POSIX_C_SOURCE 200809L
#include "qwen4_hal.h"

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
#define STUB_MAX_SCRIPT 256u

typedef struct {
    uint32_t script[STUB_MAX_SCRIPT];
    uint32_t script_len;
    uint32_t cursor;
    uint32_t slow_mode;
    uint32_t has_tools;
} stub_slot_t;

struct q4_hal {
    q4_hal_config_t cfg;
    uint32_t max_kv_pages;
    uint32_t max_state_slots;
    uint32_t weights_loaded;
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

static void build_slot_script(stub_slot_t *slot, const uint32_t *tokens, uint32_t n_tokens) {
    int think_open = (n_tokens > 0u && tokens[n_tokens - 1u] == STUB_THINK_OPEN);

    slot->script_len = 0u;
    slot->cursor = 0u;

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
    hal->weights_loaded = 1u;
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
    free(hal);
}

q4_status_t q4_hal_release_weights(q4_hal_t *hal, char *err_buf, uint32_t err_cap) {
    if (!hal) {
        write_err(err_buf, err_cap, "stub: null hal");
        return Q4_ERR_ARG;
    }
    hal->weights_loaded = 0u;
    return Q4_OK;
}

q4_status_t q4_hal_restore_weights(q4_hal_t *hal, char *err_buf, uint32_t err_cap) {
    if (!hal) {
        write_err(err_buf, err_cap, "stub: null hal");
        return Q4_ERR_ARG;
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
    if (req->start_pos == 0u) {
        slot->has_tools = 0u;
        slot->slow_mode = 0u;
    }
    if (tokens_contain_ascii(req->tokens, req->n_tokens, "<tools>")) {
        slot->has_tools = 1u;
    }
    if (tokens_contain_ascii(req->tokens, req->n_tokens, "slow_stream")) {
        slot->slow_mode = 1u;
    }
    if (req->want_logits) {
        build_slot_script(slot, req->tokens, req->n_tokens);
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
    memset(out, 0, sizeof(*out));
    out->n_lanes = n_lanes;
    out->gpu_us = 200u;

    uint32_t need_delay = 0u;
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
        hal->decode_tokens_total += lo->emitted_count;
    }
    if (need_delay) {
        sleep_ms(30u);
    }
    return Q4_OK;
}

q4_status_t q4_hal_dflash_draft(q4_hal_t *hal, uint32_t slot_id, uint32_t last_token, uint32_t pos,
                                uint32_t block_size, uint32_t *draft_out, uint32_t *n_draft_out,
                                char *err_buf, uint32_t err_cap) {
    (void)last_token;
    (void)pos;
    if (!hal || !draft_out || !n_draft_out || slot_id >= hal->max_state_slots) {
        write_err(err_buf, err_cap, "stub: invalid dflash args");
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
    uint32_t count = block_size - 1u;
    if (slot->slow_mode && count > 1u) {
        count = 1u;
    }
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t idx = slot->cursor + i;
        draft_out[i] = (idx < slot->script_len) ? slot->script[idx] : STUB_EOS_TOKEN;
    }
    *n_draft_out = count;
    hal->dflash_drafts_total += count;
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
    return Q4_OK;
}
