#pragma once

#include "gguf_loader.hpp"

#include <cstdint>
#include <string>

namespace q4hal {

// Direct AppleNeuralEngine.framework horizontal-split INT8 MIL 1x1 conv prefill accelerator.
// Compiles 40 uniform (2048 -> 8192) horizontal-split L_in projections (GDN QKV 8192 + QSA Q 8192)
// packed into <= 5 multi-procedure _ANEInMemoryModels, leaving Z/beta_alpha/K/V/indexer/L_out to
// run concurrently on Metal GPU via zero-copy IOSurface <-> MTLBuffer + async serial queue.
class AnePrefillEngine {
public:
    static constexpr uint32_t kBucketS = 256;     // fixed spatial tile for ANE conv 1x1
    static constexpr uint32_t kHorizInCh = 2048;  // uniform horizontal-split input channels
    static constexpr uint32_t kHorizOutCh = 8192; // uniform horizontal-split output channels (GDN QKV / QSA Q)

    AnePrefillEngine();
    ~AnePrefillEngine();

    AnePrefillEngine(const AnePrefillEngine &) = delete;
    AnePrefillEngine &operator=(const AnePrefillEngine &) = delete;

    // Builds and loads 40 uniform (2048 -> 8192) ANE INT8 conv 1x1 procedures from GgufStore.
    // Packs all 40 procedures into <= 5 multi-procedure _ANEInMemoryModels (~671 MB INT8 total).
    bool init(void *mtl_device, const GgufStore &store, bool use_fp16, std::string &err);
    void unload();
    bool reload(std::string &err);

    bool is_ready() const;
    uint32_t model_count() const;
    uint64_t weight_bytes() const;
    uint64_t call_count() const;
    uint64_t fault_count() const;

    // Zero-copy Metal buffers backed by IOSurfaces:
    //   input  X [2048, kBucketS] FP16 channel-first (1 MiB)
    //   output Y [8192, kBucketS] FP16 channel-first (4 MiB)
    // Two ping-pong slots (0 and 1) allow pipelining ANE execution with GPU execution.
    void *input_mtl_buffer(uint32_t slot) const;
    void *output_mtl_buffer(uint32_t slot) const;

    // Executes layer's horizontal-split 2048 -> 8192 projection (GDN QKV rows 0..8191, QSA Q 8192)
    // for n_tokens <= kBucketS on ANE.
    bool eval_layer_in(uint32_t layer, uint32_t slot, uint64_t *elapsed_us, std::string &err);

    // L_out is GPU-only in horizontal-split mode; returns false cleanly.
    bool eval_layer_out(uint32_t layer, uint32_t slot, uint64_t *elapsed_us, std::string &err);

    // Async launch on dedicated serial ANE queue (returns immediately so Metal GPU runs concurrently!).
    // Call wait_async(slot) to synchronize and inspect status/timing.
    bool launch_layer_in_async(uint32_t layer, uint32_t slot, std::string &err);
    bool launch_layer_qkv_async(uint32_t layer, uint32_t slot, std::string &err);
    bool launch_layer_out_async(uint32_t layer, uint32_t slot, std::string &err);
    bool wait_async(uint32_t slot, uint64_t *elapsed_us, std::string &err);

private:
    struct Impl;
    Impl *impl_ = nullptr;
};

} // namespace q4hal
