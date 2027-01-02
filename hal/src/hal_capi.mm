#include "../include/qwen4_hal.h"
#include "inkling_engine.hpp"
#include "inkling_loader.hpp"
#include "qwen4_engine.hpp"

#include <cstring>
#include <memory>
#include <string>

// One of the two backends, picked from general.architecture in the GGUF.
struct q4_hal {
    std::unique_ptr<q4hal::Qwen4Engine> qwen;
    std::unique_ptr<q4hal::InklingEngine> inkling;

    template <typename F> auto with(F f) { return inkling ? f(*inkling) : f(*qwen); }
    template <typename F> auto with(F f) const { return inkling ? f(*inkling) : f(*qwen); }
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
    if (!cfg->gguf_shard1_path || !cfg->metallib_path) {
        write_err(err_buf, err_cap, "q4_hal_create: gguf_shard1_path and metallib_path are required");
        delete h;
        return Q4_ERR_ARG;
    }
    std::string err;
    const std::string arch = q4hal::gguf_architecture(cfg->gguf_shard1_path, err);
    if (arch.empty()) {
        write_err(err_buf, err_cap, err);
        delete h;
        return Q4_ERR_IO;
    }
    // Everything that is not Inkling goes to the Qwen backend, which checks its own tensors.
    if (arch == "inkling2_loop") h->inkling = std::make_unique<q4hal::InklingEngine>();
    else h->qwen = std::make_unique<q4hal::Qwen4Engine>();
    q4_status_t st = h->with([&](auto &e) { return e.init(*cfg, info, err); });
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
    q4_status_t st = hal->with([&](auto &e) { return e.release_weights(err); });
    if (st != Q4_OK) write_err(err_buf, err_cap, err);
    return st;
}

q4_status_t q4_hal_restore_weights(q4_hal_t *hal, char *err_buf, uint32_t err_cap) {
    if (!hal) {
        write_err(err_buf, err_cap, "q4_hal_restore_weights: null hal");
        return Q4_ERR_ARG;
    }
    std::string err;
    q4_status_t st = hal->with([&](auto &e) { return e.restore_weights(err); });
    if (st != Q4_OK) write_err(err_buf, err_cap, err);
    return st;
}

q4_status_t q4_hal_acquire_residency(q4_hal_t *hal, q4_residency_t *out, char *err_buf, uint32_t err_cap) {
    if (!hal || !out) {
        write_err(err_buf, err_cap, "q4_hal_acquire_residency: null argument");
        return Q4_ERR_ARG;
    }
    std::string err;
    q4_status_t st = hal->with([&](auto &e) { return e.acquire_residency(out, err); });
    if (st != Q4_OK) write_err(err_buf, err_cap, err);
    return st;
}

q4_status_t q4_hal_keep_residency(q4_hal_t *hal, uint32_t *held) {
    if (!hal || !held) return Q4_ERR_ARG;
    return hal->with([&](auto &e) { return e.keep_residency(held); });
}

q4_status_t q4_hal_drop_residency(q4_hal_t *hal) {
    if (!hal) return Q4_ERR_ARG;
    return hal->with([&](auto &e) { return e.drop_residency(); });
}

q4_status_t q4_hal_reset_slot(q4_hal_t *hal, uint32_t slot_id) {
    if (!hal) return Q4_ERR_ARG;
    return hal->with([&](auto &e) { return e.reset_slot(slot_id); });
}

q4_status_t q4_hal_copy_slot(q4_hal_t *hal, uint32_t src_slot, uint32_t dst_slot) {
    if (!hal) return Q4_ERR_ARG;
    return hal->with([&](auto &e) { return e.copy_slot(src_slot, dst_slot); });
}

q4_status_t q4_hal_save_prefix_cache(q4_hal_t *hal, uint32_t slot_id,
                                     const uint32_t *kv_pages, uint32_t n_kv_pages,
                                     const char *file_path, char *err_buf, uint32_t err_cap) {
    if (!hal || !file_path) {
        write_err(err_buf, err_cap, "q4_hal_save_prefix_cache: null argument");
        return Q4_ERR_ARG;
    }
    std::string err;
    q4_status_t st = hal->with([&](auto &e) { return e.save_prefix_cache(slot_id, kv_pages, n_kv_pages, file_path, err); });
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
    q4_status_t st = hal->with([&](auto &e) { return e.load_prefix_cache(slot_id, kv_pages, n_kv_pages, file_path, err); });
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
    q4_status_t st = hal->with([&](auto &e) { return e.prefill(*req, out, err); });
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
    q4_status_t st = hal->with([&](auto &e) { return e.decode_batch(lanes, n_lanes, out, err); });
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
    q4_status_t st = hal->with([&](auto &e) { return e.dflash_draft(slot_id, last_token, pos, block_size, draft_out, n_draft_out, err); });
    if (st != Q4_OK) write_err(err_buf, err_cap, err);
    return st;
}

q4_status_t q4_hal_draft_lattice(q4_hal_t *hal, uint32_t slot_id, uint32_t last_token, uint32_t pos,
                                 uint32_t block_size, q4_draft_lattice_t *out, char *err_buf, uint32_t err_cap) {
    if (!hal || !out) {
        write_err(err_buf, err_cap, "q4_hal_draft_lattice: null argument");
        return Q4_ERR_ARG;
    }
    std::string err;
    q4_status_t st = hal->with([&](auto &e) { return e.draft_lattice(slot_id, last_token, pos, block_size, out, err); });
    if (st != Q4_OK) write_err(err_buf, err_cap, err);
    return st;
}

q4_status_t q4_hal_stats(const q4_hal_t *hal, q4_hal_stats_t *out) {
    if (!hal || !out) return Q4_ERR_ARG;
    return hal->with([&](auto &e) { return e.stats(out); });
}

} // extern "C"
