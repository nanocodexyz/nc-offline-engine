#include "../include/qwen4_hal.h"
#include "qwen4_engine.hpp"

#include <cstring>
#include <string>

struct q4_hal {
    q4hal::Qwen4Engine engine;
};

namespace {

inline void write_err(char *err_buf, uint32_t err_cap, const std::string &msg) {
    if (!err_buf || err_cap == 0u) return;
    size_t n = msg.size();
    if (n >= err_cap) n = err_cap - 1u;
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

} // namespace

extern "C" {

q4_status_t q4_hal_create(const q4_hal_config_t *cfg, q4_hal_t **out, q4_model_info_t *info,
                          char *err_buf, uint32_t err_cap) {
    if (!cfg || !out) {
        write_err(err_buf, err_cap, "q4_hal_create: null cfg or out");
        return Q4_ERR_ARG;
    }
    *out = nullptr;
    q4_hal_t *h = new (std::nothrow) q4_hal_t();
    if (!h) {
        write_err(err_buf, err_cap, "q4_hal_create: host OOM");
        return Q4_ERR_OOM;
    }
    std::string err;
    q4_status_t st = h->engine.init(*cfg, info, err);
    if (st != Q4_OK) {
        write_err(err_buf, err_cap, err);
        delete h;
        return st;
    }
    *out = h;
    return Q4_OK;
}

void q4_hal_destroy(q4_hal_t *hal) {
    delete hal;
}

q4_status_t q4_hal_release_weights(q4_hal_t *hal, char *err_buf, uint32_t err_cap) {
    if (!hal) {
        write_err(err_buf, err_cap, "q4_hal_release_weights: null hal");
        return Q4_ERR_ARG;
    }
    std::string err;
    q4_status_t st = hal->engine.release_weights(err);
    if (st != Q4_OK) write_err(err_buf, err_cap, err);
    return st;
}

q4_status_t q4_hal_restore_weights(q4_hal_t *hal, char *err_buf, uint32_t err_cap) {
    if (!hal) {
        write_err(err_buf, err_cap, "q4_hal_restore_weights: null hal");
        return Q4_ERR_ARG;
    }
    std::string err;
    q4_status_t st = hal->engine.restore_weights(err);
    if (st != Q4_OK) write_err(err_buf, err_cap, err);
    return st;
}

q4_status_t q4_hal_acquire_residency(q4_hal_t *hal, q4_residency_t *out, char *err_buf, uint32_t err_cap) {
    if (!hal || !out) {
        write_err(err_buf, err_cap, "q4_hal_acquire_residency: null argument");
        return Q4_ERR_ARG;
    }
    std::string err;
    q4_status_t st = hal->engine.acquire_residency(out, err);
    if (st != Q4_OK) write_err(err_buf, err_cap, err);
    return st;
}

q4_status_t q4_hal_keep_residency(q4_hal_t *hal, uint32_t *held) {
    if (!hal || !held) return Q4_ERR_ARG;
    return hal->engine.keep_residency(held);
}

q4_status_t q4_hal_drop_residency(q4_hal_t *hal) {
    if (!hal) return Q4_ERR_ARG;
    return hal->engine.drop_residency();
}

q4_status_t q4_hal_reset_slot(q4_hal_t *hal, uint32_t slot_id) {
    if (!hal) return Q4_ERR_ARG;
    return hal->engine.reset_slot(slot_id);
}

q4_status_t q4_hal_copy_slot(q4_hal_t *hal, uint32_t src_slot, uint32_t dst_slot) {
    if (!hal) return Q4_ERR_ARG;
    return hal->engine.copy_slot(src_slot, dst_slot);
}

q4_status_t q4_hal_save_prefix_cache(q4_hal_t *hal, uint32_t slot_id,
                                     const uint32_t *kv_pages, uint32_t n_kv_pages,
                                     const char *file_path, char *err_buf, uint32_t err_cap) {
    if (!hal || !file_path) {
        write_err(err_buf, err_cap, "q4_hal_save_prefix_cache: null argument");
        return Q4_ERR_ARG;
    }
    std::string err;
    q4_status_t st = hal->engine.save_prefix_cache(slot_id, kv_pages, n_kv_pages, file_path, err);
    if (st != Q4_OK) write_err(err_buf, err_cap, err);
    return st;
}

q4_status_t q4_hal_load_prefix_cache(q4_hal_t *hal, uint32_t slot_id,
                                     const uint32_t *kv_pages, uint32_t n_kv_pages,
                                     const char *file_path, char *err_buf, uint32_t err_cap) {
    if (!hal || !file_path) {
        write_err(err_buf, err_cap, "q4_hal_load_prefix_cache: null argument");
        return Q4_ERR_ARG;
    }
    std::string err;
    q4_status_t st = hal->engine.load_prefix_cache(slot_id, kv_pages, n_kv_pages, file_path, err);
    if (st != Q4_OK) write_err(err_buf, err_cap, err);
    return st;
}

q4_status_t q4_hal_prefill(q4_hal_t *hal, const q4_prefill_req_t *req, q4_prefill_out_t *out,
                           char *err_buf, uint32_t err_cap) {
    if (!hal || !req || !out) {
        write_err(err_buf, err_cap, "q4_hal_prefill: null argument");
        return Q4_ERR_ARG;
    }
    std::string err;
    q4_status_t st = hal->engine.prefill(*req, out, err);
    if (st != Q4_OK) write_err(err_buf, err_cap, err);
    return st;
}

q4_status_t q4_hal_decode_batch(q4_hal_t *hal, const q4_decode_lane_t *lanes, uint32_t n_lanes,
                                q4_decode_out_t *out, char *err_buf, uint32_t err_cap) {
    if (!hal || !lanes || !out) {
        write_err(err_buf, err_cap, "q4_hal_decode_batch: null argument");
        return Q4_ERR_ARG;
    }
    std::string err;
    q4_status_t st = hal->engine.decode_batch(lanes, n_lanes, out, err);
    if (st != Q4_OK) write_err(err_buf, err_cap, err);
    return st;
}

q4_status_t q4_hal_dflash_draft(q4_hal_t *hal, uint32_t slot_id, uint32_t last_token, uint32_t pos,
                                uint32_t block_size, uint32_t *draft_out, uint32_t *n_draft_out,
                                char *err_buf, uint32_t err_cap) {
    if (!hal || !draft_out || !n_draft_out) {
        write_err(err_buf, err_cap, "q4_hal_dflash_draft: null argument");
        return Q4_ERR_ARG;
    }
    std::string err;
    q4_status_t st = hal->engine.dflash_draft(slot_id, last_token, pos, block_size,
                                              draft_out, n_draft_out, err);
    if (st != Q4_OK) write_err(err_buf, err_cap, err);
    return st;
}

q4_status_t q4_hal_stats(const q4_hal_t *hal, q4_hal_stats_t *out) {
    if (!hal || !out) return Q4_ERR_ARG;
    return hal->engine.stats(out);
}

} // extern "C"
