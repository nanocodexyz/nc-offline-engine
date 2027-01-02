#pragma once

#include "../include/qwen4_hal.h"
#include "ane_prefill.hpp"
#include "gguf_loader.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace q4hal {

class Qwen4Engine {
public:
    Qwen4Engine();
    ~Qwen4Engine();

    Qwen4Engine(const Qwen4Engine &) = delete;
    Qwen4Engine &operator=(const Qwen4Engine &) = delete;

    q4_status_t init(const q4_hal_config_t &cfg, q4_model_info_t *info, std::string &err);
    void shutdown();

    q4_status_t release_weights(std::string &err);
    q4_status_t restore_weights(std::string &err);

    q4_status_t acquire_residency(q4_residency_t *out, std::string &err);
    q4_status_t keep_residency(uint32_t *held);
    q4_status_t drop_residency();

    q4_status_t reset_slot(uint32_t slot_id);
    q4_status_t copy_slot(uint32_t src_slot, uint32_t dst_slot);
    q4_status_t save_prefix_cache(uint32_t slot_id, const uint32_t *kv_pages, uint32_t n_kv_pages,
                                  const char *file_path, std::string &err);
    q4_status_t load_prefix_cache(uint32_t slot_id, const uint32_t *kv_pages, uint32_t n_kv_pages,
                                  const char *file_path, std::string &err);

    q4_status_t prefill(const q4_prefill_req_t &req, q4_prefill_out_t *out, std::string &err);
    q4_status_t decode_batch(const q4_decode_lane_t *lanes, uint32_t n_lanes,
                             q4_decode_out_t *out, std::string &err);
    q4_status_t dflash_draft(uint32_t slot_id, uint32_t last_token, uint32_t pos,
                             uint32_t block_size, uint32_t *draft_out, uint32_t *n_draft_out,
                             std::string &err);

    q4_status_t draft_lattice(uint32_t slot_id, uint32_t last_token, uint32_t pos, uint32_t block_size,
                              q4_draft_lattice_t *out, std::string &err);

    q4_status_t stats(q4_hal_stats_t *out) const;

private:
    struct Impl;
    Impl *impl_ = nullptr;
};

} // namespace q4hal
