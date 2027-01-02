#pragma once

#include "../kernels/inkling_abi.h"
#include "gguf_loader.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4hal {

// general.architecture of a GGUF file, or an empty string with err set.
std::string gguf_architecture(const std::string &path, std::string &err);

struct InkConfig {
    std::string arch;
    uint32_t loops = 0;      // passes over the core layers stored in the file
    uint32_t vocab = 0;      // tokens the tokenizer knows; the tensors are padded past it
    uint32_t max_context = 0;
    uint32_t eos_token_id = 0;
    uint32_t pad_token_id = 0;
    uint32_t log_scale_floor = 0;
    float log_scale_alpha = 0.0f;
    float rms_eps = 0.0f;
    float qk_clip = 0.0f;
    float rel_clip = 0.0f;
    float route_scale = 0.0f;
    float situ_beta = 0.0f;
    float situ_linear_beta = 0.0f;
    float logit_softcap = 0.0f;
};

struct InkTensor {
    GgmlType type = GgmlType::F32;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint64_t file_off = 0;
    uint64_t bytes = 0;
    uint32_t buf = 0;        // index into the weight buffers
    uint64_t buf_off = 0;
};

// The GGUF mapped straight into Metal buffers: one for the tensors outside the layers, one per layer. Layers that share
// bytes of the file share a buffer.
class InkStore {
public:
    InkStore() = default;
    ~InkStore();
    InkStore(const InkStore &) = delete;
    InkStore &operator=(const InkStore &) = delete;

    bool open(const std::string &path, std::string &err);
    bool map(void *mtl_device, std::string &err);
    void unmap();
    bool mapped() const { return !bufs_.empty(); }

    const InkConfig &config() const { return cfg_; }
    const InkTensor *find(const std::string &name) const;
    const std::vector<void *> &buffers() const { return bufs_; } // unretained id<MTLBuffer>
    const MappedFile &file() const { return map_; }
    uint64_t file_size() const { return file_size_; }

private:
    std::string path_;
    InkConfig cfg_;
    uint64_t file_size_ = 0;
    std::unordered_map<std::string, InkTensor> tensors_;
    std::vector<uint64_t> buf_off_, buf_len_;
    std::vector<void *> bufs_;
    MappedFile map_;
};

} // namespace q4hal
