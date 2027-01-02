#ifndef QWEN4_HAL_H
#define QWEN4_HAL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_MAX_BATCH_LANES 8u
#define Q4_MAX_SPEC_TOKENS 64u
#define Q4_KV_PAGE_TOKENS 32u
#define Q4_DFLASH_BLOCK_SIZE 8u

typedef enum {
    Q4_OK = 0,
    Q4_ERR_ARG = 1,
    Q4_ERR_IO = 2,
    Q4_ERR_OOM = 3,
    Q4_ERR_METAL = 4,
    Q4_ERR_ANE = 5,
    Q4_ERR_STATE = 6
} q4_status_t;

typedef struct {
    const char *gguf_shard1_path;
    const char *gguf_shard2_path;
    const char *draft_dir_path;
    const char *metallib_path;
    uint32_t max_kv_pages;
    uint32_t max_state_slots;
    uint32_t enable_ane;
    uint32_t ane_min_tokens;
    uint32_t enable_dflash;
    uint32_t enable_fp16_ane;
    uint64_t metal_budget_bytes;
    uint64_t expert_memory_bytes; // most memory for MoE experts, the rest stay on the SSD; 0 loads all of them
    uint32_t loop_count; // looped models only: passes over the core layers, 1 to 6. 0 takes the count in the GGUF.
    uint32_t reserved;
} q4_hal_config_t;

typedef struct {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t num_qsa_layers;
    uint32_t num_gdn_layers;
    uint32_t max_context;
    uint32_t max_kv_pages;
    uint32_t max_state_slots;
    uint32_t eos_token_id;
    uint32_t pad_token_id;
    uint32_t ane_ready;
    uint32_t dflash_ready;
    uint64_t weights_bytes;
    uint64_t kv_pool_bytes;
    uint64_t state_pool_bytes;
    uint64_t ane_weights_bytes;
    uint64_t total_metal_bytes;
} q4_model_info_t;

typedef struct {
    uint32_t slot_id;
    uint32_t start_pos;
    uint32_t n_tokens;
    const uint32_t *tokens;
    uint32_t n_kv_pages;
    const uint32_t *kv_pages;
    uint32_t use_ane;
    uint32_t want_logits;
    uint32_t prev_token_1;
    uint32_t prev_token_2;
    float temperature;
    uint32_t top_k;
    float top_p;
    uint64_t rng_seed;
    const uint32_t *next_tokens;
    uint32_t next_n_tokens;
    uint32_t checkpoint_slot_id;
    uint32_t checkpoint_offset;
} q4_prefill_req_t;

typedef struct {
    uint32_t next_token;
    uint32_t ane_used;
    uint32_t ane_faulted;
    uint64_t gpu_us;
    uint64_t ane_us;
    float top_logit;
} q4_prefill_out_t;

typedef struct {
    uint32_t slot_id;
    uint32_t pos;
    uint32_t n_tokens;
    uint32_t tokens[Q4_MAX_SPEC_TOKENS];
    uint32_t prev_token_1;
    uint32_t prev_token_2;
    uint32_t n_kv_pages;
    const uint32_t *kv_pages;
    float temperature;
    uint32_t top_k;
    float top_p;
    uint64_t rng_seed;
} q4_decode_lane_t;

typedef struct {
    uint32_t accepted_count;
    uint32_t emitted_count;
    uint32_t emitted_tokens[Q4_MAX_SPEC_TOKENS];
    float top_logit;
} q4_decode_lane_out_t;

typedef struct {
    uint32_t n_lanes;
    q4_decode_lane_out_t lanes[Q4_MAX_BATCH_LANES];
    uint64_t gpu_us;
} q4_decode_out_t;

typedef struct {
    uint64_t metal_allocated_bytes;
    uint64_t metal_recommended_bytes;
    uint64_t ane_calls;
    uint64_t ane_faults;
    uint64_t prefill_tokens_total;
    uint64_t decode_tokens_total;
    uint64_t dflash_drafts_total;
    uint64_t dflash_accepted_total;
    uint32_t weights_loaded;
    uint32_t ane_loaded;
    uint64_t weights_mapped_bytes;   // weights backed by clean file pages (0: anonymous, swappable fallback)
    uint64_t weights_resident_bytes; // estimate of how much of them is in memory now
    uint32_t residency_held;         // 1 while the GPU keeps everything wired
    uint32_t reserved;
} q4_hal_stats_t;

typedef struct {
    uint64_t paged_in_bytes; // weights that had to come back from SSD (estimate)
    uint64_t elapsed_us;
} q4_residency_t;

#define Q4_DRAFT_POSITIONS 7u
#define Q4_DRAFT_CANDIDATES 16u

// The drafter's most likely tokens for each position after the anchor, best first by its head alone.
// score[p][i][j] rates candidate j at position p after candidate i at position p - 1 (after the anchor for p = 0, where
// only i = 0 is set). A softmax over j gives the drafter's probabilities.
typedef struct {
    uint32_t n_positions;
    uint32_t token[Q4_DRAFT_POSITIONS][Q4_DRAFT_CANDIDATES];
    float score[Q4_DRAFT_POSITIONS][Q4_DRAFT_CANDIDATES][Q4_DRAFT_CANDIDATES];
} q4_draft_lattice_t;

typedef struct q4_hal q4_hal_t;

q4_status_t q4_hal_create(const q4_hal_config_t *cfg, q4_hal_t **out, q4_model_info_t *info,
                          char *err_buf, uint32_t err_cap);
void q4_hal_destroy(q4_hal_t *hal);
q4_status_t q4_hal_release_weights(q4_hal_t *hal, char *err_buf, uint32_t err_cap);
q4_status_t q4_hal_restore_weights(q4_hal_t *hal, char *err_buf, uint32_t err_cap);
// Brings weights and GPU state into memory and wires them. Call it before the first compute after idling: the GPU would
// otherwise fault everything in page by page.
q4_status_t q4_hal_acquire_residency(q4_hal_t *hal, q4_residency_t *out, char *err_buf, uint32_t err_cap);
// Metal unwires idle allocations after about two seconds, so repeat this at least once a second to stay resident.
// Drops the hold instead, and writes 0 to held, when the system is critically short of memory.
q4_status_t q4_hal_keep_residency(q4_hal_t *hal, uint32_t *held);
// Unwires. Weights stay mapped as clean pages that macOS can reclaim without writing to swap.
q4_status_t q4_hal_drop_residency(q4_hal_t *hal);
q4_status_t q4_hal_reset_slot(q4_hal_t *hal, uint32_t slot_id);
q4_status_t q4_hal_copy_slot(q4_hal_t *hal, uint32_t src_slot, uint32_t dst_slot);
q4_status_t q4_hal_save_prefix_cache(q4_hal_t *hal, uint32_t slot_id,
                                     const uint32_t *kv_pages, uint32_t n_kv_pages,
                                     const char *file_path, char *err_buf, uint32_t err_cap);
q4_status_t q4_hal_load_prefix_cache(q4_hal_t *hal, uint32_t slot_id,
                                     const uint32_t *kv_pages, uint32_t n_kv_pages,
                                     const char *file_path, char *err_buf, uint32_t err_cap);
q4_status_t q4_hal_prefill(q4_hal_t *hal, const q4_prefill_req_t *req, q4_prefill_out_t *out,
                           char *err_buf, uint32_t err_cap);
q4_status_t q4_hal_decode_batch(q4_hal_t *hal, const q4_decode_lane_t *lanes, uint32_t n_lanes,
                                q4_decode_out_t *out, char *err_buf, uint32_t err_cap);
q4_status_t q4_hal_dflash_draft(q4_hal_t *hal, uint32_t slot_id, uint32_t last_token, uint32_t pos,
                                uint32_t block_size, uint32_t *draft_out, uint32_t *n_draft_out,
                                char *err_buf, uint32_t err_cap);
// Drafts block_size - 1 positions after last_token, which sits at pos.
q4_status_t q4_hal_draft_lattice(q4_hal_t *hal, uint32_t slot_id, uint32_t last_token, uint32_t pos,
                                 uint32_t block_size, q4_draft_lattice_t *out, char *err_buf, uint32_t err_cap);
q4_status_t q4_hal_stats(const q4_hal_t *hal, q4_hal_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif
