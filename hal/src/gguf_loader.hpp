#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#else
typedef void *MTLDeviceRef;
typedef void *MTLBufferRef;
#endif

namespace q4hal {

enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ4_NL = 20,
    IQ4_XS = 23,
    BF16 = 30,
    IQ4_SOA32 = 101, // 100% bit-exact IQ4_XS repacked to 16B-aligned SOA
    Q4_SOA32  = 102, // 100% bit-exact Q4_K repacked to 16B-aligned SOA
    Q5_SOA32      = 103, // 100% bit-exact Q5_K repacked to 16B-aligned SOA (5.625 bpw)
    Q6_SOA32      = 104, // 100% bit-exact Q6_K repacked to 16B-aligned SOA (6.5625 bpw)
    WHT_Q5_SOA32  = 105, // Online WHT_32 + symmetric 5-bit SOA32 (5.5 bpw, 16B ql + 4B qh + 2B half sc)
    WHT_CS2_SOA32 = 106  // Cauchy-Schwarz 2-bit WHT_32 LM-head sketch (2.5 bpw + per-row half err_norm)
};

struct TensorView {
    std::string name;
    GgmlType type = GgmlType::F32;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint64_t file_offset = 0;
    uint64_t byte_size = 0;
    uint64_t metal_offset = 0;
    uint64_t scale_offset = 0; // byte offset in same MTLBuffer for SOA plane 1 (scales for IQ4/Q4, qh for Q5/Q6)
    uint64_t aux_offset = 0;   // byte offset in same MTLBuffer for SOA plane 2 (sc_mn for Q5, sc for Q6)
    uint64_t d_offset = 0;     // byte offset in same MTLBuffer for SOA plane 3 (d_dmin for Q5, d for Q6)
    uint32_t buffer_idx = 0;
};

struct PleConfig {
    uint32_t layer = 1;
    uint32_t ngram_size = 3;
    uint32_t heads_per_ngram = 8;
    uint32_t total_heads = 16;
    uint32_t head_dim = 128;
    uint32_t conv_kernel = 4;
    uint32_t eos_token_id = 248044;
    uint64_t table_rows = 160003584;
    uint64_t row_bytes = 72; // 128 elems IQ4_NL or Q4_0 = 4 blocks * 18 bytes
    uint32_t ple_type = static_cast<uint32_t>(GgmlType::IQ4_NL);
    uint32_t ple_pad0 = 0;
    uint64_t multipliers[3] = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    uint32_t head_offsets[16] = {};
    uint32_t head_vocab_sizes[16] = {};
};

struct ModelDims {
    uint32_t vocab_size = 248320;
    uint32_t hidden_size = 2048;
    uint32_t num_layers = 40;
    uint32_t full_attn_interval = 4;
    uint32_t qsa_heads = 16;
    uint32_t qsa_kv_heads = 2;
    uint32_t qsa_head_dim = 256;
    uint32_t rope_dim = 64;
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;
    uint32_t hc_streams = 4;
    uint32_t hc_rank = 256;
    uint32_t gdn_key_heads = 16;
    uint32_t gdn_val_heads = 32;
    uint32_t gdn_head_dim = 128;
    uint32_t gdn_conv_kernel = 4;
    uint32_t num_experts = 256;
    uint32_t top_k = 8;
    uint32_t expert_ffn_dim = 512;
    uint32_t indexer_heads = 4;
    uint32_t indexer_head_dim = 128;
    uint32_t indexer_block_tokens = 4;
    uint32_t indexer_top_blocks = 512;
    uint32_t eos_token_id = 248046;
    uint32_t pad_token_id = 248044;
    uint32_t max_context = 1048576;
    PleConfig ple;
};

struct DFlashTensorView {
    std::string name;
    uint32_t rows = 0;
    uint32_t cols = 0;
    bool is_q8 = false;
    uint64_t metal_offset = 0;
    uint64_t byte_size = 0;
};

struct DFlashConfig {
    bool loaded = false;
    uint32_t num_layers = 5;
    uint32_t hidden_size = 2048;
    uint32_t intermediate_size = 6144;
    uint32_t num_heads = 16;
    uint32_t num_kv_heads = 2;
    uint32_t head_dim = 128;
    uint32_t sliding_window = 2048;
    uint32_t block_size = 8;
    uint32_t mask_token_id = 248077;
    uint32_t target_layers[5] = {19, 23, 27, 31, 35};
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;
    uint64_t metal_bytes = 0;
};

// A weight file mapped for the GPU as clean, evictable pages.
struct MappedFile {
    void *base = nullptr;
    uint64_t size = 0;
    int fd = -1;

    // Maps the file and wraps each region in a retained id<MTLBuffer>. Takes ownership of src_fd on success only.
    bool map(void *mtl_device, int src_fd, uint64_t file_size, uint32_t n_bufs, const uint64_t *offsets,
             const uint64_t *sizes, std::vector<void *> &bufs_out);
    // Unmaps and closes. The caller releases the buffers first.
    void close();
    // Estimate from sampled pages.
    uint64_t resident_bytes() const;
    // Reads missing pages in [off, off + len) back into the page cache in parallel.
    void page_in_range(uint64_t off, uint64_t len, const std::atomic<bool> *cancel = nullptr,
                       size_t max_workers = 8u, bool low_priority = false) const;
    // Reads missing pages back and adds a wired view of each slice to the residency set.
    void page_in(void *mtl_device, void *residency_set) const;
};

struct BufferSpan {
    uint64_t file_off = 0;
    uint64_t len = 0;
    int32_t layer = -1;
    bool is_moe = false;
    bool is_token_embd = false;
    bool is_output = false;
    bool is_cs2 = false;
};

// Maps fd, or reads it into anonymous buffers if mapping fails. Always consumes fd.
bool load_file_buffers(void *mtl_device, int fd, uint64_t file_size, uint32_t n_bufs, const uint64_t *offsets,
                       const uint64_t *sizes, MappedFile &map_out, std::vector<void *> &bufs_out);

// Maps the DFlash 2 drafter in dir, matrices as Q8_0 and the rest as F32. buf_out is a retained id<MTLBuffer>.
bool load_dflash_weights(void *mtl_device, const std::string &dir, DFlashConfig &cfg,
                         std::unordered_map<std::string, DFlashTensorView> &tensors, MappedFile &map_out, void *&buf_out,
                         std::string &err);

class GgufStore {
public:
    GgufStore();
    ~GgufStore();

    GgufStore(const GgufStore &) = delete;
    GgufStore &operator=(const GgufStore &) = delete;

    // Loads shard 1 into Metal buffers with on-the-fly multi-threaded SIMD weight repacking
    // (skipping blk.40.*), mmaps shard 2 PLE unwired, and optionally loads DFlash2 draft quantized to Q8_0.
    bool load(void *mtl_device, const std::string &shard1_path, const std::string &shard2_path,
              const std::string &draft_dir_path, bool enable_dflash, std::string &err);
    void unload_metal();
    bool reload_metal(void *mtl_device, std::string &err);

    const ModelDims &dims() const { return dims_; }
    const DFlashConfig &dflash_cfg() const { return dflash_cfg_; }
    bool is_loaded() const { return loaded_; }
    uint64_t metal_bytes() const { return total_metal_bytes_; }

    // Bytes backed by clean file pages, and how many of them are in memory now. Both are 0 for the anonymous fallback.
    uint64_t mapped_bytes() const;
    uint64_t resident_bytes() const;
    // Pages the mapped files in and wires weight_set directly without temporary view double-wiring.
    void wire(void *mtl_device, void *weight_set) const;
    // Cancellable background version of wire(); returns true if fully wired, false if cancelled.
    bool wire_cancellable(void *mtl_device, void *weight_set, const std::atomic<bool> &cancel,
                          size_t max_workers = 4u, bool low_priority = true) const;
    std::vector<void *> all_buffers() const; // unretained id<MTLBuffer>: weights and DFlash2
    bool has_granular_buffers() const {
        return weight_map_.base != nullptr && weight_spans_.size() == metal_buffers_.size() && weight_spans_.size() > 16u;
    }
    const MappedFile &weight_map() const { return weight_map_; }
    const MappedFile &dflash_map() const { return dflash_map_; }
    const std::vector<BufferSpan> &weight_spans() const { return weight_spans_; }

    // Selective / layer-order cold page-in helpers (operate on clean MAP_SHARED file pages).
    void page_in_layer_non_moe(uint32_t layer, const std::atomic<bool> *cancel = nullptr) const;
    void page_in_layer_full(uint32_t layer, const std::atomic<bool> *cancel = nullptr) const;
    void page_in_tail(bool include_output_weight, const std::atomic<bool> *cancel = nullptr) const;
    bool gather_token_embd_rows(const TensorView *tv_embd, const uint32_t *tokens, uint32_t n_tokens,
                                uint8_t *dst, uint64_t dst_cap) const;
    // Copies K unique experts into a buffer: expert i goes to place dst_slots[i] of each plane, or to place i without
    // dst_slots. Returns the bytes copied, or 0 if a read failed.
    uint64_t gather_moe_experts(const TensorView *tv_gate, const TensorView *tv_up, const TensorView *tv_down,
                                const uint32_t *unique_eids, uint32_t K, uint8_t *dst_base,
                                uint64_t gate_d_off, uint64_t gate_s_off,
                                uint64_t up_d_off, uint64_t up_s_off,
                                uint64_t down_d_off, uint64_t down_s_off,
                                const uint32_t *dst_slots = nullptr) const;

    const TensorView *find(const std::string &name) const;
    const TensorView &require(const std::string &name) const;
    void *metal_buffer(uint32_t buffer_idx) const;

    const DFlashTensorView *find_dflash(const std::string &name) const;
    void *dflash_buffer() const { return dflash_buf_; }

    // Dequantizes a GGUF tensor into dense FP32 row-major buffer (for ANE INT8 packing / tests).
    bool dequant_to_f32(const TensorView &tv, float *dst, std::string &err) const;

    struct PleLaneSpan {
        const uint32_t *tokens;
        uint32_t n_tokens;
        uint32_t prev_tok_2;
        uint32_t prev_tok_1;
        uint16_t *dst_fp16;
    };

    // Gathers & dequantizes PLE n-gram rows from shard 2 for M tokens into dst_fp16 [M, 2048] (16 heads x 128).
    // prev_tok_2 = token at pos-2 (or eos), prev_tok_1 = token at pos-1 (or eos).
    void gather_ple_fp16(const uint32_t *tokens, uint32_t n_tokens,
                         uint32_t prev_tok_2, uint32_t prev_tok_1, uint16_t *dst_fp16) const;
    // Gathers raw 72-byte Q4_0/IQ4_NL PLE rows [M, 16, 72] for GPU-side dequantization.
    void gather_ple_raw(const uint32_t *tokens, uint32_t n_tokens,
                        uint32_t prev_tok_2, uint32_t prev_tok_1, uint8_t *dst_raw) const;

    // Batched multi-lane gather: issues one deduplicated parallel pread pass across all spans.
    void gather_ple_fp16_batch(const PleLaneSpan *spans, uint32_t n_spans) const;

    static uint64_t tensor_bytes(GgmlType t, uint64_t n_elems);

private:
    struct RawTensorMeta {
        GgmlType raw_type = GgmlType::F32;
        uint64_t raw_byte_size = 0;
        uint64_t n_elems = 0;
    };

    ModelDims dims_;
    DFlashConfig dflash_cfg_;
    std::string shard1_path_;
    std::string shard2_path_;
    std::string draft_dir_path_;
    bool enable_dflash_ = true;
    bool loaded_ = false;
    uint64_t shard1_data_base_ = 0;
    uint64_t shard2_data_base_ = 0;
    uint64_t total_metal_bytes_ = 0;

    std::unordered_map<std::string, TensorView> tensors_;
    std::unordered_map<std::string, RawTensorMeta> raw_meta_;
    std::vector<void *> metal_buffers_; // retained id<MTLBuffer>
    std::vector<BufferSpan> weight_spans_;

    int ple_fd_ = -1;
    uint64_t ple_file_size_ = 0;
    uint64_t ple_table_off_ = 0;
    bool ple_ready_ = false;
    struct PleCacheSlot {
        uint64_t row_idx = UINT64_MAX;
        uint8_t data[72] = {};
    };
    mutable std::mutex ple_mu_;
    mutable std::vector<PleCacheSlot> ple_cache_;
    struct PlePendingLookup {
        uint32_t span_idx;
        uint32_t tok_idx;
        uint32_t head_idx;
        uint64_t row_idx;
    };
    mutable std::vector<PlePendingLookup> ple_pending_;
    mutable std::vector<uint64_t> ple_miss_rows_;
    mutable std::vector<uint8_t> ple_raw_buf_;

    MappedFile weight_map_;

    std::unordered_map<std::string, DFlashTensorView> dflash_tensors_;
    void *dflash_buf_ = nullptr; // retained id<MTLBuffer>
    MappedFile dflash_map_;

    bool parse_shard1_and_plan(std::string &err);
    bool try_mmap_weight_cache(void *mtl_device, const std::string &cache_path,
                               uint64_t src_size, int64_t src_mtime_sec, std::string &err);
    bool build_weight_cache(const std::string &cache_path,
                            uint64_t src_size, int64_t src_mtime_sec, std::string &err);
};

} // namespace q4hal
