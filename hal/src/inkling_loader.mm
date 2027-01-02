#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "inkling_loader.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4hal {
namespace {

constexpr uint64_t kPage = 16384;

// GGUF value types
enum : uint32_t { kU8, kI8, kU16, kI16, kU32, kI32, kF32, kBool, kString, kArray, kU64, kI64, kF64 };

struct Value {
    uint32_t type = kU8;
    double num = 0.0;           // scalars; also exact for the integers this model uses
    std::string str;
    std::vector<double> items;  // numeric arrays of up to 64 items; longer ones are skipped
    uint64_t count = 0;
};

class Reader {
public:
    explicit Reader(const std::string &path) : f_(std::fopen(path.c_str(), "rb")) {
        struct stat st{};
        if (f_ && ::fstat(::fileno(f_), &st) == 0) size_ = static_cast<uint64_t>(st.st_size);
    }
    ~Reader() {
        if (f_) std::fclose(f_);
    }
    Reader(const Reader &) = delete;
    Reader &operator=(const Reader &) = delete;

    bool ok() const { return f_ != nullptr && !failed_; }
    uint64_t size() const { return size_; }
    uint64_t pos() const { return pos_; }

    void bytes(void *dst, uint64_t n) {
        if (!ok() || n > size_ - pos_ || std::fread(dst, 1, n, f_) != n) {
            failed_ = true;
            std::memset(dst, 0, n);
            return;
        }
        pos_ += n;
    }
    template <typename T> T get() {
        T v{};
        bytes(&v, sizeof(v));
        return v;
    }
    std::string string() {
        const uint64_t n = get<uint64_t>();
        if (!ok() || n > size_ - pos_) {
            failed_ = true;
            return {};
        }
        std::string s(n, '\0');
        bytes(s.data(), n);
        return s;
    }
    void skip(uint64_t n) {
        if (!ok() || n > size_ - pos_ || ::fseeko(f_, static_cast<off_t>(n), SEEK_CUR) != 0) {
            failed_ = true;
            return;
        }
        pos_ += n;
    }

    static uint64_t scalar_size(uint32_t t) {
        switch (t) {
            case kU8: case kI8: case kBool: return 1;
            case kU16: case kI16: return 2;
            case kU32: case kI32: case kF32: return 4;
            case kU64: case kI64: case kF64: return 8;
            default: return 0;
        }
    }
    double scalar(uint32_t t) {
        switch (t) {
            case kU8: case kBool: return get<uint8_t>();
            case kI8: return get<int8_t>();
            case kU16: return get<uint16_t>();
            case kI16: return get<int16_t>();
            case kU32: return get<uint32_t>();
            case kI32: return get<int32_t>();
            case kF32: return get<float>();
            case kU64: return static_cast<double>(get<uint64_t>());
            case kI64: return static_cast<double>(get<int64_t>());
            case kF64: return get<double>();
            default: failed_ = true; return 0.0;
        }
    }
    Value value() {
        Value v;
        v.type = get<uint32_t>();
        if (v.type == kString) {
            v.str = string();
        } else if (v.type == kArray) {
            const uint32_t et = get<uint32_t>();
            v.count = get<uint64_t>();
            if (et == kString) {
                for (uint64_t i = 0; i < v.count && ok(); ++i) skip(get<uint64_t>());
            } else if (scalar_size(et) == 0) {
                failed_ = true;
            } else if (v.count <= 64) {
                for (uint64_t i = 0; i < v.count && ok(); ++i) v.items.push_back(scalar(et));
            } else if (v.count > size_ / scalar_size(et)) {
                failed_ = true;
            } else {
                skip(v.count * scalar_size(et));
            }
        } else {
            v.num = scalar(v.type);
        }
        return v;
    }

private:
    std::FILE *f_ = nullptr;
    uint64_t size_ = 0;
    uint64_t pos_ = 0;
    bool failed_ = false;
};

bool read_header(Reader &r, uint64_t &n_tensors, uint64_t &n_kv, const std::string &path, std::string &err) {
    if (!r.ok()) {
        err = "cannot open '" + path + "': " + std::strerror(errno);
        return false;
    }
    const uint32_t magic = r.get<uint32_t>(), version = r.get<uint32_t>();
    n_tensors = r.get<uint64_t>();
    n_kv = r.get<uint64_t>();
    if (!r.ok() || magic != 0x46554747u || version < 2u || version > 3u) {
        err = "'" + path + "' is not a GGUF v2 or v3 file";
        return false;
    }
    return true;
}

// Bytes of a tensor, or 0 for a type this backend does not read.
uint64_t row_bytes(GgmlType t, uint64_t n) {
    switch (t) {
        case GgmlType::F32: return n * 4;
        case GgmlType::Q8_0: return n % 32 ? 0 : n / 32 * 34;
        case GgmlType::IQ4_NL: return n % 32 ? 0 : n / 32 * 18;
        default: return 0;
    }
}

} // namespace

std::string gguf_architecture(const std::string &path, std::string &err) {
    Reader r(path);
    uint64_t n_tensors = 0, n_kv = 0;
    if (!read_header(r, n_tensors, n_kv, path, err)) return {};
    for (uint64_t i = 0; i < n_kv && r.ok(); ++i) {
        const std::string key = r.string();
        const Value v = r.value();
        if (key == "general.architecture") return v.str;
    }
    err = "'" + path + "' has no general.architecture";
    return {};
}

InkStore::~InkStore() { unmap(); }

const InkTensor *InkStore::find(const std::string &name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

bool InkStore::open(const std::string &path, std::string &err) {
    path_ = path;
    Reader r(path);
    uint64_t n_tensors = 0, n_kv = 0;
    if (!read_header(r, n_tensors, n_kv, path, err)) return false;
    std::unordered_map<std::string, Value> kv;
    for (uint64_t i = 0; i < n_kv && r.ok(); ++i) {
        std::string key = r.string();
        kv[std::move(key)] = r.value();
    }
    if (!r.ok()) {
        err = "truncated GGUF metadata in '" + path + "'";
        return false;
    }
    file_size_ = r.size();
    cfg_ = InkConfig{};
    cfg_.arch = kv["general.architecture"].str;
    const std::string a = cfg_.arch + ".";

    const auto num = [&](const std::string &key, double fallback = -1.0) {
        const auto it = kv.find(key);
        return it == kv.end() ? fallback : it->second.num;
    };
    // Every shape is compiled into the kernels, so a file with another one is refused here.
    const auto expect = [&](const char *key, double want) {
        const auto it = kv.find(a + key);
        bool ok = it != kv.end();
        double got = -1.0;
        if (ok && it->second.type == kArray) {
            ok = !it->second.items.empty();
            for (double x : it->second.items) {
                if (x != want) { ok = false; got = x; }
            }
        } else if (ok) {
            got = it->second.num;
            ok = got == want;
        }
        if (!ok && err.empty()) {
            err = "unsupported " + a + key + ": need " + std::to_string(want) + ", file has " + std::to_string(got);
        }
        return ok;
    };
    bool ok = true;
    ok &= expect("block_count", INK_LAYERS);
    ok &= expect("embedding_length", INK_HIDDEN);
    ok &= expect("expert_feed_forward_length", INK_FFN);
    ok &= expect("attention.head_count", INK_Q_HEADS);
    ok &= expect("attention.head_count_kv", INK_KV_HEADS);
    ok &= expect("attention.key_length", INK_HEAD_DIM);
    ok &= expect("attention.value_length", INK_HEAD_DIM);
    ok &= expect("attention.key_length_swa", INK_HEAD_DIM);
    ok &= expect("attention.sliding_window", INK_WINDOW);
    ok &= expect("attention.relative_length", INK_REL);
    ok &= expect("attention.relative_extent", INK_EXTENT);
    ok &= expect("expert_count", INK_EXPERTS);
    ok &= expect("expert_used_count", INK_TOP_K);
    ok &= expect("shortconv.l_cache", INK_CONV_K);
    ok &= expect("attn_res.block_size", INK_BLOCK);
    ok &= expect("loop.start", INK_CORE_START);
    ok &= expect("loop.end", INK_CORE_END);
    ok &= expect("loop.gate_rank", INK_GATE_RANK);
    const std::vector<double> &pattern = kv[a + "attention.sliding_window_pattern"].items;
    for (uint32_t i = 0; i < INK_LAYERS && ok; ++i) {
        const bool sliding = i % INK_BLOCK != INK_BLOCK - 1u;
        if (pattern.size() != INK_LAYERS || (pattern[i] != 0.0) != sliding) {
            err = "unsupported sliding_window_pattern: need five sliding layers, then one full-attention layer";
            ok = false;
        }
    }
    if (!ok) return false;

    cfg_.loops = static_cast<uint32_t>(num(a + "loop.count", 0.0));
    cfg_.vocab = static_cast<uint32_t>(num(a + "vocab_size_unpadded", 0.0));
    cfg_.max_context = static_cast<uint32_t>(num(a + "context_length", 0.0));
    cfg_.eos_token_id = static_cast<uint32_t>(num("tokenizer.ggml.eos_token_id", 0.0));
    cfg_.pad_token_id = static_cast<uint32_t>(num("tokenizer.ggml.padding_token_id", cfg_.eos_token_id));
    cfg_.log_scale_floor = static_cast<uint32_t>(num(a + "attention.log_scale_floor", 0.0));
    cfg_.log_scale_alpha = static_cast<float>(num(a + "attention.log_scale_alpha", -1.0));
    cfg_.rms_eps = static_cast<float>(num(a + "attention.layer_norm_rms_epsilon", 0.0));
    cfg_.qk_clip = static_cast<float>(num(a + "attention.qk_clip", 0.0));
    cfg_.rel_clip = static_cast<float>(num(a + "attention.relative_clip", 0.0));
    cfg_.route_scale = static_cast<float>(num(a + "expert_weights_scale", 0.0));
    cfg_.situ_beta = static_cast<float>(num(a + "activation.situ_beta", 0.0));
    cfg_.situ_linear_beta = static_cast<float>(num(a + "activation.situ_linear_beta", 0.0));
    cfg_.logit_softcap = static_cast<float>(num(a + "final_logit_softcapping", 0.0));
    if (cfg_.loops < 1u || cfg_.loops > INK_MAX_LOOPS || cfg_.vocab == 0u || cfg_.log_scale_floor == 0u ||
        cfg_.log_scale_alpha < 0.0f || cfg_.rms_eps <= 0.0f || cfg_.qk_clip <= 0.0f || cfg_.rel_clip <= 0.0f ||
        cfg_.route_scale <= 0.0f || cfg_.situ_beta <= 0.0f || cfg_.situ_linear_beta <= 0.0f) {
        err = "missing or invalid " + cfg_.arch + " hyperparameters in '" + path + "'";
        return false;
    }

    // Tensor table
    const uint64_t align = static_cast<uint64_t>(std::max(1.0, num("general.alignment", 32.0)));
    struct Entry { std::string name; InkTensor t; };
    std::vector<Entry> entries;
    for (uint64_t i = 0; i < n_tensors && r.ok(); ++i) {
        Entry e;
        e.name = r.string();
        const uint32_t nd = r.get<uint32_t>();
        if (nd == 0u || nd > 4u) {
            err = "bad rank for tensor '" + e.name + "'";
            return false;
        }
        for (uint32_t d = 0; d < nd; ++d) e.t.dims[d] = r.get<uint64_t>();
        e.t.type = static_cast<GgmlType>(r.get<uint32_t>());
        e.t.file_off = r.get<uint64_t>();
        e.t.bytes = row_bytes(e.t.type, e.t.dims[0]) * e.t.dims[1] * e.t.dims[2] * e.t.dims[3];
        if (e.t.bytes == 0) {
            err = "tensor '" + e.name + "' has unsupported type " + std::to_string(static_cast<uint32_t>(e.t.type)) +
                  " (this backend reads F32, Q8_0 and IQ4_NL)";
            return false;
        }
        entries.push_back(std::move(e));
    }
    if (!r.ok()) {
        err = "truncated GGUF tensor table in '" + path + "'";
        return false;
    }
    const uint64_t data = (r.pos() + align - 1) / align * align;

    std::vector<uint64_t> lo(INK_LAYERS + 1u, UINT64_MAX), hi(INK_LAYERS + 1u, 0);
    for (Entry &e : entries) {
        e.t.file_off += data;
        if (e.t.file_off + e.t.bytes > file_size_) {
            err = "tensor '" + e.name + "' ends past the end of '" + path + "'; is the download complete?";
            return false;
        }
        uint32_t layer = 0;
        e.t.buf = std::sscanf(e.name.c_str(), "blk.%u.", &layer) == 1 ? layer + 1u : 0u;
        if (e.t.buf > INK_LAYERS) {
            err = "unexpected tensor '" + e.name + "'";
            return false;
        }
        lo[e.t.buf] = std::min(lo[e.t.buf], e.t.file_off);
        hi[e.t.buf] = std::max(hi[e.t.buf], e.t.file_off + e.t.bytes);
    }
    for (uint32_t b = 0; b <= INK_LAYERS; ++b) {
        if (hi[b] == 0) {
            err = "no tensors for layer " + std::to_string(int(b) - 1) + " in '" + path + "'";
            return false;
        }
    }
    // Layers that point at the same bytes of the file share one buffer, so the GPU counts those bytes once.
    std::vector<uint32_t> order(INK_LAYERS + 1u), shared(INK_LAYERS + 1u);
    for (uint32_t b = 0; b <= INK_LAYERS; ++b) order[b] = b;
    std::sort(order.begin(), order.end(), [&](uint32_t x, uint32_t y) { return lo[x] < lo[y]; });
    std::vector<uint64_t> first, last;
    for (uint32_t b : order) {
        if (first.empty() || lo[b] >= last.back()) {
            first.push_back(lo[b]);
            last.push_back(hi[b]);
        }
        last.back() = std::max(last.back(), hi[b]);
        shared[b] = static_cast<uint32_t>(first.size()) - 1u;
    }
    for (Entry &e : entries) e.t.buf = shared[e.t.buf];
    buf_off_.clear();
    buf_len_.clear();
    for (size_t b = 0; b < first.size(); ++b) {
        buf_off_.push_back(first[b] / kPage * kPage);
        buf_len_.push_back((last[b] + kPage - 1) / kPage * kPage - buf_off_.back());
    }
    tensors_.clear();
    for (Entry &e : entries) {
        e.t.buf_off = e.t.file_off - buf_off_[e.t.buf];
        tensors_[e.name] = e.t;
    }
    return true;
}

bool InkStore::map(void *mtl_device, std::string &err) {
    if (mapped()) return true;
    const int fd = ::open(path_.c_str(), O_RDONLY);
    struct stat st{};
    if (fd < 0 || ::fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) != file_size_) {
        err = "cannot reopen '" + path_ + "', or its size changed";
        if (fd >= 0) ::close(fd);
        return false;
    }
    if (!map_.map(mtl_device, fd, file_size_, static_cast<uint32_t>(buf_off_.size()), buf_off_.data(), buf_len_.data(), bufs_)) {
        ::close(fd);
        err = "cannot map '" + path_ + "' for the GPU";
        return false;
    }
    return true;
}

void InkStore::unmap() {
    for (void *b : bufs_) CFRelease(b);
    bufs_.clear();
    map_.close();
}

} // namespace q4hal
