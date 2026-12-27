#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include "ane_prefill.hpp"

#include <dlfcn.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <sys/qos.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace q4hal {
namespace {

constexpr uint32_t kNumLayers = 40;
constexpr uint32_t kLayersPerGroup = 8; // 8 layers = 8 uniform (2048->8192) procs per _ANEInMemoryModel -> 5 aned slots
constexpr uint32_t kMaxInChannels = AnePrefillEngine::kHorizInCh;   // 2048 (1 MiB input IOSurface)
constexpr uint32_t kMaxOutChannels = AnePrefillEngine::kHorizOutCh; // 8192 (4 MiB output IOSurface)
constexpr uint32_t kSlots = 2;
constexpr uint32_t kSplitBlockK = 512; // 512-ch K-blocking (G=4 for K=2048): optimal ANE SRAM tile + >0.9999 cos
constexpr unsigned int kAneQoS = QOS_CLASS_USER_INITIATED;

inline id send0(id o, const char *s) {
    return reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(o, sel_registerName(s));
}
inline id send1(id o, const char *s, id a) {
    return reinterpret_cast<id (*)(id, SEL, id)>(objc_msgSend)(o, sel_registerName(s), a);
}
inline id send3(id o, const char *s, id a, id b, id c) {
    return reinterpret_cast<id (*)(id, SEL, id, id, id)>(objc_msgSend)(o, sel_registerName(s), a, b, c);
}
inline id send5(id o, const char *s, id a, id b, id c, id d, id e) {
    return reinterpret_cast<id (*)(id, SEL, id, id, id, id, id)>(objc_msgSend)(
        o, sel_registerName(s), a, b, c, d, e);
}
inline BOOL send_qos_opts_err(id o, const char *s, unsigned int qos, id opts, NSError **err) {
    return reinterpret_cast<BOOL (*)(id, SEL, unsigned int, id, NSError **)>(objc_msgSend)(
        o, sel_registerName(s), qos, opts, err);
}
inline BOOL send_qos_err(id o, const char *s, unsigned int qos, NSError **err) {
    return reinterpret_cast<BOOL (*)(id, SEL, unsigned int, NSError **)>(objc_msgSend)(
        o, sel_registerName(s), qos, err);
}
inline BOOL send_eval(id o, unsigned int qos, id opts, id req, NSError **err) {
    return reinterpret_cast<BOOL (*)(id, SEL, unsigned int, id, id, NSError **)>(objc_msgSend)(
        o, sel_registerName("evaluateWithQoS:options:request:error:"), qos, opts, req, err);
}

bool ensure_ane_framework(std::string &err) {
    static std::once_flag flag;
    static void *handle = nullptr;
    std::call_once(flag, []() {
        handle = dlopen(
            "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/Versions/A/AppleNeuralEngine",
            RTLD_LOCAL | RTLD_NOW);
    });
    if (!handle) {
        err = "AppleNeuralEngine.framework unavailable";
        return false;
    }
    return true;
}

IOSurfaceRef create_flat_surface(size_t bytes) {
    NSDictionary *props = @{
        (id)kIOSurfaceWidth: @(bytes),
        (id)kIOSurfaceHeight: @(1),
        (id)kIOSurfaceBytesPerElement: @(1),
        (id)kIOSurfaceBytesPerRow: @(bytes),
        (id)kIOSurfaceAllocSize: @(bytes),
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

// Append a record to a MILBlob v2 buffer.
// dtype: 1 = Float16, 4 = Int8.
void append_milblob_record(std::vector<uint8_t> &blob, uint32_t &rec_count, uint32_t dtype,
                           const void *payload, uint64_t payload_bytes, uint64_t &meta_off_out) {
    if (blob.empty()) blob.resize(64, 0);
    const uint64_t meta = (blob.size() + 63ULL) & ~63ULL;
    const uint64_t data_start = meta + 64ULL;
    blob.resize(static_cast<size_t>(data_start + payload_bytes), 0);

    rec_count++;
    const uint32_t ver = 2;
    const uint32_t magic = 0xdeadbeefu;
    std::memcpy(blob.data() + 0, &rec_count, 4);
    std::memcpy(blob.data() + 4, &ver, 4);
    std::memcpy(blob.data() + meta + 0, &magic, 4);
    std::memcpy(blob.data() + meta + 4, &dtype, 4);
    std::memcpy(blob.data() + meta + 8, &payload_bytes, 8);
    std::memcpy(blob.data() + meta + 16, &data_start, 8);
    std::memcpy(blob.data() + data_start, payload, static_cast<size_t>(payload_bytes));
    meta_off_out = meta;
}

// NEON-accelerated per-row symmetric INT8 quantization for a K-slice [k_off .. k_off + Ks) of W[N, K].
void quantize_slice_int8(const float *w_f32, uint32_t N, uint32_t K, uint32_t k_off, uint32_t Ks,
                         std::vector<int8_t> &w_i8, std::vector<_Float16> &scales) {
    w_i8.resize(static_cast<size_t>(N) * Ks);
    scales.resize(N);
#if defined(__aarch64__)
    const int32x4_t lo_c = vdupq_n_s32(-127);
    const int32x4_t hi_c = vdupq_n_s32(127);
    for (uint32_t r = 0; r < N; ++r) {
        const float *row = w_f32 + static_cast<size_t>(r) * K + k_off;
        float32x4_t vmax0 = vdupq_n_f32(0.0f);
        float32x4_t vmax1 = vdupq_n_f32(0.0f);
        uint32_t k = 0;
        for (; k + 8 <= Ks; k += 8) {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(row + k)));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(row + k + 4)));
        }
        float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        for (; k < Ks; ++k) {
            float a = std::fabs(row[k]);
            if (a > amax) amax = a;
        }
        int8_t *dst = w_i8.data() + static_cast<size_t>(r) * Ks;
        if (amax == 0.0f) {
            scales[r] = static_cast<_Float16>(0.0f);
            std::memset(dst, 0, Ks);
            continue;
        }
        _Float16 s16 = static_cast<_Float16>(amax / 127.0f);
        float s_eff = static_cast<float>(s16);
        float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
        scales[r] = s16;

        float32x4_t vinv = vdupq_n_f32(inv_s);
        k = 0;
        for (; k + 16 <= Ks; k += 16) {
            auto q4 = [&](const float *p) -> int16x4_t {
                int32x4_t qi = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p), vinv));
                return vmovn_s32(vminq_s32(vmaxq_s32(qi, lo_c), hi_c));
            };
            int16x8_t h0 = vcombine_s16(q4(row + k +  0), q4(row + k +  4));
            int16x8_t h1 = vcombine_s16(q4(row + k +  8), q4(row + k + 12));
            vst1q_s8(dst + k, vcombine_s8(vmovn_s16(h0), vmovn_s16(h1)));
        }
        for (; k < Ks; ++k) {
            int q = static_cast<int>(std::lrintf(row[k] * inv_s));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[k] = static_cast<int8_t>(q);
        }
    }
#else
    for (uint32_t r = 0; r < N; ++r) {
        const float *row = w_f32 + static_cast<size_t>(r) * K + k_off;
        float amax = 0.0f;
        for (uint32_t k = 0; k < Ks; ++k) {
            float a = std::fabs(row[k]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            scales[r] = static_cast<_Float16>(0.0f);
            std::memset(w_i8.data() + static_cast<size_t>(r) * Ks, 0, Ks);
            continue;
        }
        _Float16 s16 = static_cast<_Float16>(amax / 127.0f);
        float s_eff = static_cast<float>(s16);
        float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
        scales[r] = s16;
        int8_t *dst = w_i8.data() + static_cast<size_t>(r) * Ks;
        for (uint32_t k = 0; k < Ks; ++k) {
            int q = static_cast<int>(std::lrintf(row[k] * inv_s));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[k] = static_cast<int8_t>(q);
        }
    }
#endif
}

bool write_file_all(const std::filesystem::path &path, const void *data, size_t len, std::string &err) {
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "failed to write '" + path.string() + "'";
        return false;
    }
    if (len > 0 && std::fwrite(data, 1, len, f) != len) {
        std::fclose(f);
        err = "short write to '" + path.string() + "'";
        return false;
    }
    std::fclose(f);
    return true;
}

struct ProcSpec {
    uint32_t layer = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    std::string proc_name;
};

struct ProcHandle {
    uint32_t group_idx = 0;
    int proc_id = -1;
    uint32_t K = 0;
    uint32_t N = 0;
    void *req[kSlots] = {nullptr, nullptr}; // retained _ANERequest
};

struct GroupModel {
    void *mdl = nullptr; // retained _ANEInMemoryModel
    std::filesystem::path stage_dir;
    bool loaded = false;
    uint64_t blob_bytes = 0;
};

struct AsyncSlotState {
    dispatch_group_t group = nullptr;
    bool in_flight = false;
    bool ok = true;
    uint64_t elapsed_us = 0;
    std::string err;
};

} // namespace

struct AnePrefillEngine::Impl {
    bool initialized = false;
    bool ready = false;
    bool use_fp16 = false;
    uint32_t num_layers = kNumLayers;
    uint64_t total_weight_bytes = 0;
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> faults{0};

    IOSurfaceRef in_surf[kSlots] = {nullptr, nullptr};
    IOSurfaceRef out_surf[kSlots] = {nullptr, nullptr};
    void *in_mtl[kSlots] = {nullptr, nullptr};   // retained id<MTLBuffer>
    void *out_mtl[kSlots] = {nullptr, nullptr};  // retained id<MTLBuffer>
    void *in_ane[kSlots] = {nullptr, nullptr};   // retained _ANEIOSurfaceObject
    void *out_ane[kSlots] = {nullptr, nullptr};  // retained _ANEIOSurfaceObject

    std::vector<GroupModel> groups;
    ProcHandle procs_in[kNumLayers];

    dispatch_queue_t queue = nullptr;
    AsyncSlotState slot_state[kSlots];
    std::mutex eval_mu;

    ~Impl() {
        destroy_all();
    }

    void destroy_models() {
        @autoreleasepool {
            for (uint32_t l = 0; l < kNumLayers; ++l) {
                for (uint32_t s = 0; s < kSlots; ++s) {
                    if (procs_in[l].req[s]) {
                        id r = (__bridge_transfer id)procs_in[l].req[s]; (void)r;
                        procs_in[l].req[s] = nullptr;
                    }
                }
            }
            for (auto &g : groups) {
                if (g.mdl) {
                    id mdl = (__bridge id)g.mdl;
                    if (g.loaded) {
                        NSError *e = nil;
                        send_qos_err(mdl, "unloadWithQoS:error:", kAneQoS, &e);
                        g.loaded = false;
                    }
                    id owned = (__bridge_transfer id)g.mdl; (void)owned;
                    g.mdl = nullptr;
                }
                if (!g.stage_dir.empty()) {
                    std::error_code ec;
                    std::filesystem::remove_all(g.stage_dir, ec);
                    g.stage_dir.clear();
                }
            }
            groups.clear();
        }
        ready = false;
    }

    void destroy_all() {
        if (queue) {
            for (uint32_t s = 0; s < kSlots; ++s) {
                if (slot_state[s].group) {
                    dispatch_group_wait(slot_state[s].group, DISPATCH_TIME_FOREVER);
                    slot_state[s].group = nil;
                }
            }
            queue = nil;
        }
        destroy_models();
        @autoreleasepool {
            for (uint32_t s = 0; s < kSlots; ++s) {
                if (in_ane[s])  { id o = (__bridge_transfer id)in_ane[s]; (void)o; in_ane[s] = nullptr; }
                if (out_ane[s]) { id o = (__bridge_transfer id)out_ane[s]; (void)o; out_ane[s] = nullptr; }
                if (in_mtl[s])  { id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)in_mtl[s]; (void)b; in_mtl[s] = nullptr; }
                if (out_mtl[s]) { id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)out_mtl[s]; (void)b; out_mtl[s] = nullptr; }
                if (in_surf[s])  { CFRelease(in_surf[s]); in_surf[s] = nullptr; }
                if (out_surf[s]) { CFRelease(out_surf[s]); out_surf[s] = nullptr; }
            }
        }
        initialized = false;
        total_weight_bytes = 0;
    }

    bool eval_proc_sync(const ProcHandle &ph, uint32_t slot, uint64_t *elapsed_us, std::string &err) {
        if (!ready) { err = "AnePrefillEngine not ready"; return false; }
        if (slot >= kSlots) { err = "invalid ANE slot"; return false; }
        if (ph.group_idx >= groups.size() || !groups[ph.group_idx].loaded || !ph.req[slot]) {
            err = "ANE procedure not loaded";
            return false;
        }

        std::lock_guard<std::mutex> lk(eval_mu);
        @autoreleasepool {
            id mdl = (__bridge id)groups[ph.group_idx].mdl;
            id req = (__bridge id)ph.req[slot];
            NSError *nsErr = nil;
            auto t0 = std::chrono::steady_clock::now();
            BOOL ok = send_eval(mdl, kAneQoS, @{}, req, &nsErr);
            auto t1 = std::chrono::steady_clock::now();
            uint64_t us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
            if (elapsed_us) *elapsed_us = us;
            calls.fetch_add(1, std::memory_order_relaxed);
            if (!ok) {
                faults.fetch_add(1, std::memory_order_relaxed);
                err = "ANE evaluate failed: " +
                      std::string(nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
                return false;
            }
            return true;
        }
    }
};

AnePrefillEngine::AnePrefillEngine() : impl_(new Impl()) {}

AnePrefillEngine::~AnePrefillEngine() {
    delete impl_;
    impl_ = nullptr;
}

bool AnePrefillEngine::init(void *mtl_device, const GgufStore &store, bool use_fp16, std::string &err) {
    if (!mtl_device) { err = "AnePrefillEngine::init: null Metal device"; return false; }
    if (!store.is_loaded()) { err = "AnePrefillEngine::init: GgufStore not loaded"; return false; }
    if (!ensure_ane_framework(err)) return false;

    impl_->destroy_all();
    impl_->use_fp16 = use_fp16;
    impl_->num_layers = std::min<uint32_t>(store.dims().num_layers, kNumLayers);

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
        Class CSurf = NSClassFromString(@"_ANEIOSurfaceObject");
        if (!CSurf) {
            err = "_ANEIOSurfaceObject class missing";
            return false;
        }

        // 1. Allocate lean ping-pong zero-copy IOSurfaces + Metal buffers (1 MiB in, 4 MiB out).
        const size_t in_bytes  = static_cast<size_t>(kMaxInChannels)  * kBucketS * sizeof(uint16_t);
        const size_t out_bytes = static_cast<size_t>(kMaxOutChannels) * kBucketS * sizeof(uint16_t);
        for (uint32_t s = 0; s < kSlots; ++s) {
            impl_->in_surf[s]  = create_flat_surface(in_bytes);
            impl_->out_surf[s] = create_flat_surface(out_bytes);
            if (!impl_->in_surf[s] || !impl_->out_surf[s]) {
                err = "failed to allocate ANE IOSurfaces";
                impl_->destroy_all();
                return false;
            }
            void *in_ptr  = IOSurfaceGetBaseAddress(impl_->in_surf[s]);
            void *out_ptr = IOSurfaceGetBaseAddress(impl_->out_surf[s]);
            size_t in_alloc  = IOSurfaceGetAllocSize(impl_->in_surf[s]);
            size_t out_alloc = IOSurfaceGetAllocSize(impl_->out_surf[s]);
            if (in_alloc < in_bytes || out_alloc < out_bytes) {
                err = "ANE IOSurface allocation smaller than requested";
                impl_->destroy_all();
                return false;
            }
            id<MTLBuffer> mb_in = [device newBufferWithBytesNoCopy:in_ptr
                                                            length:in_alloc
                                                           options:MTLResourceStorageModeShared
                                                       deallocator:nil];
            id<MTLBuffer> mb_out = [device newBufferWithBytesNoCopy:out_ptr
                                                             length:out_alloc
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
            if (!mb_in || !mb_out) {
                err = "failed to wrap ANE IOSurface as zero-copy MTLBuffer";
                impl_->destroy_all();
                return false;
            }
            impl_->in_mtl[s]  = (__bridge_retained void *)mb_in;
            impl_->out_mtl[s] = (__bridge_retained void *)mb_out;

            id w_in = reinterpret_cast<id (*)(id, SEL, IOSurfaceRef)>(objc_msgSend)(
                (id)CSurf, sel_registerName("objectWithIOSurface:"), impl_->in_surf[s]);
            id w_out = reinterpret_cast<id (*)(id, SEL, IOSurfaceRef)>(objc_msgSend)(
                (id)CSurf, sel_registerName("objectWithIOSurface:"), impl_->out_surf[s]);
            if (!w_in || !w_out) {
                err = "failed to wrap IOSurface in _ANEIOSurfaceObject";
                impl_->destroy_all();
                return false;
            }
            impl_->in_ane[s]  = (__bridge_retained void *)w_in;
            impl_->out_ane[s] = (__bridge_retained void *)w_out;
        }

        // Create dedicated serial dispatch queue + per-slot dispatch groups.
        dispatch_queue_attr_t qattr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
        impl_->queue = dispatch_queue_create("com.nanocode.q4hal.ane", qattr);
        for (uint32_t s = 0; s < kSlots; ++s) {
            impl_->slot_state[s].group = dispatch_group_create();
            impl_->slot_state[s].in_flight = false;
        }
    }

    // 2. Build, compile, and load 5 multi-procedure groups (8 uniform 2048->8192 procs each) in parallel!
    const uint32_t n_groups = (impl_->num_layers + kLayersPerGroup - 1) / kLayersPerGroup;
    impl_->groups.resize(n_groups);

    char tmp_dir_buf[4096];
    size_t tmp_len = confstr(_CS_DARWIN_USER_TEMP_DIR, tmp_dir_buf, sizeof(tmp_dir_buf));
    if (tmp_len == 0 || tmp_len > sizeof(tmp_dir_buf)) {
        err = "confstr(_CS_DARWIN_USER_TEMP_DIR) failed";
        impl_->destroy_all();
        return false;
    }
    const std::filesystem::path tmp_root(tmp_dir_buf);

    std::atomic<uint32_t> next_group{0};
    std::atomic<bool> failed{false};
    std::string first_err;
    std::mutex err_mu;

    const unsigned n_threads = std::min<unsigned>(8, n_groups);
    std::vector<std::thread> workers;
    workers.reserve(n_threads);

    for (unsigned t = 0; t < n_threads; ++t) {
        workers.emplace_back([&]() {
            Class CDesc  = NSClassFromString(@"_ANEInMemoryModelDescriptor");
            Class CModel = NSClassFromString(@"_ANEInMemoryModel");
            Class CReq   = NSClassFromString(@"_ANERequest");
            std::vector<float> f32_buf(static_cast<size_t>(kHorizOutCh) * kHorizInCh);
            std::vector<int8_t> i8_buf;
            std::vector<_Float16> f16_buf;

            while (!failed.load(std::memory_order_relaxed)) {
                uint32_t g = next_group.fetch_add(1, std::memory_order_relaxed);
                if (g >= n_groups) break;

                std::string local_err;
                uint32_t l_start = g * kLayersPerGroup;
                uint32_t l_end   = std::min(l_start + kLayersPerGroup, impl_->num_layers);

                std::vector<ProcSpec> specs;
                specs.reserve(l_end - l_start);
                std::vector<uint8_t> blob;
                blob.reserve(static_cast<size_t>(l_end - l_start) * (17ULL << 20));
                uint32_t rec_count = 0;
                std::string mil = "program(1.3) {\n";

                int proc_counter = 0;
                bool group_ok = true;

                auto add_projection = [&](uint32_t layer, uint32_t K, uint32_t N, const float *w_f32) {
                    ProcSpec sp;
                    sp.layer = layer;
                    sp.K = K;
                    sp.N = N;
                    sp.proc_name = (proc_counter == 0)
                        ? "main"
                        : ("l" + std::to_string(layer) + "_qkv");

                    const int p = proc_counter++;
                    char line[1024];

                    if (use_fp16) {
                        uint64_t w_off = 0;
                        size_t cnt = static_cast<size_t>(N) * K;
                        f16_buf.resize(cnt);
                        for (size_t i = 0; i < cnt; ++i) f16_buf[i] = static_cast<_Float16>(w_f32[i]);
                        append_milblob_record(blob, rec_count, 1, f16_buf.data(), cnt * 2, w_off);

                        std::snprintf(line, sizeof(line),
                            "  func %s<ios18>(tensor<fp16,[1,%u,1,%u]> x_%d) {\n"
                            "    tensor<int32,[2]> st_%d = const()[name=string(\"st_%d\"), val=tensor<int32,[2]>([1,1])];\n"
                            "    tensor<int32,[4]> pd_%d = const()[name=string(\"pd_%d\"), val=tensor<int32,[4]>([0,0,0,0])];\n"
                            "    string pt_%d = const()[name=string(\"pt_%d\"), val=string(\"valid\")];\n"
                            "    int32 g_%d = const()[name=string(\"g_%d\"), val=int32(1)];\n"
                            "    tensor<fp16,[%u,%u,1,1]> w_%d = const()[name=string(\"w_%d\"), val=tensor<fp16,[%u,%u,1,1]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"),offset=uint64(%llu)))];\n"
                            "    tensor<fp16,[1,%u,1,%u]> y_%d = conv(dilations=st_%d,groups=g_%d,pad=pd_%d,pad_type=pt_%d,strides=st_%d,weight=w_%d,x=x_%d)[name=string(\"y_%d\")];\n"
                            "  } -> (y_%d);\n",
                            sp.proc_name.c_str(), K, kBucketS, p,
                            p, p, p, p, p, p, p, p,
                            N, K, p, p, N, K, (unsigned long long)w_off,
                            N, kBucketS, p, p, p, p, p, p, p, p, p, p);
                        mil += line;
                    } else {
                        // Split K=2048 into G=4 blocks of 512 channels for optimal ANE SRAM residency + >0.9999 cos.
                        const uint32_t G = (K > kSplitBlockK && (K % kSplitBlockK) == 0) ? (K / kSplitBlockK) : 1u;
                        const uint32_t Ks = K / G;

                        std::snprintf(line, sizeof(line),
                            "  func %s<ios18>(tensor<fp16,[1,%u,1,%u]> x_%d) {\n"
                            "    tensor<int32,[2]> st_%d = const()[name=string(\"st_%d\"), val=tensor<int32,[2]>([1,1])];\n"
                            "    tensor<int32,[4]> pd_%d = const()[name=string(\"pd_%d\"), val=tensor<int32,[4]>([0,0,0,0])];\n"
                            "    string pt_%d = const()[name=string(\"pt_%d\"), val=string(\"valid\")];\n"
                            "    int32 gp_%d = const()[name=string(\"gp_%d\"), val=int32(1)];\n",
                            sp.proc_name.c_str(), K, kBucketS, p,
                            p, p, p, p, p, p, p, p);
                        mil += line;

                        if (G > 1) {
                            std::string szs;
                            for (uint32_t s = 0; s < G; ++s) {
                                if (s) szs += ",";
                                szs += std::to_string(Ks);
                            }
                            std::snprintf(line, sizeof(line),
                                "    int32 ax_%d = const()[name=string(\"ax_%d\"), val=int32(1)];\n"
                                "    tensor<int32,[%u]> ss_%d = const()[name=string(\"ss_%d\"), val=tensor<int32,[%u]>([%s])];\n    ",
                                p, p, G, p, p, G, szs.c_str());
                            mil += line;
                            for (uint32_t s = 0; s < G; ++s) {
                                std::snprintf(line, sizeof(line),
                                    "%stensor<fp16,[1,%u,1,%u]> xs_%d_%u",
                                    s ? ", " : "", Ks, kBucketS, p, s);
                                mil += line;
                            }
                            std::snprintf(line, sizeof(line),
                                " = split(axis=ax_%d, split_sizes=ss_%d, x=x_%d)[name=string(\"sp_%d\")];\n",
                                p, p, p, p);
                            mil += line;
                        }

                        // Interleave conv + sequential left-fold add to keep ANE SRAM liveness at 2 tensors max.
                        std::string cur;
                        for (uint32_t s = 0; s < G; ++s) {
                            uint64_t w_off = 0, s_off = 0;
                            quantize_slice_int8(w_f32, N, K, s * Ks, Ks, i8_buf, f16_buf);
                            append_milblob_record(blob, rec_count, 4, i8_buf.data(), i8_buf.size(), w_off);
                            append_milblob_record(blob, rec_count, 1, f16_buf.data(), f16_buf.size() * 2, s_off);

                            std::string xname = (G == 1)
                                ? ("x_" + std::to_string(p))
                                : ("xs_" + std::to_string(p) + "_" + std::to_string(s));
                            std::string yname = "y_" + std::to_string(p) + "_" + std::to_string(s);
                            std::snprintf(line, sizeof(line),
                                "    tensor<int8,[%u,%u,1,1]> wd_%d_%u = const()[name=string(\"wd_%d_%u\"), val=tensor<int8,[%u,%u,1,1]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"),offset=uint64(%llu)))];\n"
                                "    tensor<fp16,[%u,1,1,1]> ws_%d_%u = const()[name=string(\"ws_%d_%u\"), val=tensor<fp16,[%u,1,1,1]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"),offset=uint64(%llu)))];\n"
                                "    tensor<fp16,[%u,%u,1,1]> w_%d_%u = constexpr_blockwise_shift_scale(data=wd_%d_%u,scale=ws_%d_%u)[name=string(\"w_%d_%u\")];\n"
                                "    tensor<fp16,[1,%u,1,%u]> %s = conv(dilations=st_%d,groups=gp_%d,pad=pd_%d,pad_type=pt_%d,strides=st_%d,weight=w_%d_%u,x=%s)[name=string(\"%s\")];\n",
                                N, Ks, p, s, p, s, N, Ks, (unsigned long long)w_off,
                                N, p, s, p, s, N, (unsigned long long)s_off,
                                N, Ks, p, s, p, s, p, s, p, s,
                                N, kBucketS, yname.c_str(), p, p, p, p, p, p, s, xname.c_str(), yname.c_str());
                            mil += line;
                            if (s == 0) {
                                cur = std::move(yname);
                            } else {
                                std::string out_n = "acc_" + std::to_string(p) + "_" + std::to_string(s);
                                std::snprintf(line, sizeof(line),
                                    "    tensor<fp16,[1,%u,1,%u]> %s = add(x=%s,y=%s)[name=string(\"%s\")];\n",
                                    N, kBucketS, out_n.c_str(), cur.c_str(), yname.c_str(), out_n.c_str());
                                mil += line;
                                cur = std::move(out_n);
                            }
                        }
                        mil += "  } -> (" + cur + ");\n";
                    }
                    specs.push_back(std::move(sp));
                };

                for (uint32_t L = l_start; L < l_end && group_ok; ++L) {
                    const std::string pfx = "blk." + std::to_string(L) + ".";
                    const TensorView *qkv_gate = store.find(pfx + "attn_qkv_gate.weight");
                    if (qkv_gate) {
                        // GDN layer: horizontal split -> ANE computes rows 0..8191 (QKV = 8192 cols).
                        if (qkv_gate->dims[0] != kHorizInCh || qkv_gate->dims[1] < kHorizOutCh) {
                            local_err = "unexpected attn_qkv_gate shape in layer " + std::to_string(L);
                            group_ok = false; break;
                        }
                        TensorView sub = *qkv_gate;
                        sub.dims[1] = kHorizOutCh;
                        if (!store.dequant_to_f32(sub, f32_buf.data(), local_err)) {
                            group_ok = false; break;
                        }
                        add_projection(L, kHorizInCh, kHorizOutCh, f32_buf.data());
                    } else {
                        // QSA layer: horizontal split -> ANE computes all 8192 rows of attn_q (Q+gate).
                        const TensorView *tq = store.find(pfx + "attn_q.weight");
                        if (!tq) {
                            local_err = "missing QSA attn_q.weight in layer " + std::to_string(L);
                            group_ok = false; break;
                        }
                        if (tq->dims[0] != kHorizInCh || tq->dims[1] != kHorizOutCh) {
                            local_err = "unexpected attn_q shape in layer " + std::to_string(L);
                            group_ok = false; break;
                        }
                        if (!store.dequant_to_f32(*tq, f32_buf.data(), local_err)) {
                            group_ok = false; break;
                        }
                        add_projection(L, kHorizInCh, kHorizOutCh, f32_buf.data());
                    }
                }

                if (!group_ok) {
                    if (!failed.exchange(true)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = local_err;
                    }
                    break;
                }

                mil += "}\n";

                @autoreleasepool {
                    NSData *milData  = [NSData dataWithBytes:mil.data() length:mil.size()];
                    NSData *blobData = [NSData dataWithBytes:blob.data() length:blob.size()];
                    NSDictionary *weights = @{
                        @"@model_path/weights/w.bin": @{ @"weights/w.bin": blobData }
                    };
                    id desc = send3((id)CDesc, "modelWithMILText:weights:optionsPlist:", milData, weights, nil);
                    if (!desc) {
                        local_err = "ANE descriptor creation failed for group " + std::to_string(g);
                        group_ok = false;
                    }
                    id mdl = group_ok ? send1((id)CModel, "inMemoryModelWithDescriptor:", desc) : nil;
                    if (group_ok && !mdl) {
                        local_err = "ANE model creation failed for group " + std::to_string(g);
                        group_ok = false;
                    }

                    std::filesystem::path stage_dir;
                    if (group_ok) {
                        NSString *hex = send0(mdl, "hexStringIdentifier");
                        if (![hex isKindOfClass:[NSString class]]) {
                            local_err = "ANE invalid hexStringIdentifier";
                            group_ok = false;
                        } else {
                            stage_dir = tmp_root / [hex UTF8String];
                            std::error_code ec;
                            std::filesystem::remove_all(stage_dir, ec);
                            std::filesystem::create_directories(stage_dir / "weights", ec);
                            if (ec || !write_file_all(stage_dir / "model.mil", mil.data(), mil.size(), local_err)) {
                                group_ok = false;
                            }
                        }
                    }

                    if (group_ok) {
                        NSError *nsErr = nil;
                        if (!send_qos_opts_err(mdl, "compileWithQoS:options:error:", kAneQoS, @{}, &nsErr)) {
                            local_err = "ANE compile failed for group " + std::to_string(g) + ": " +
                                        std::string(nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
                            group_ok = false;
                        }
                    }
                    if (group_ok) {
                        NSError *nsErr = nil;
                        if (!send_qos_opts_err(mdl, "loadWithQoS:options:error:", kAneQoS, @{}, &nsErr)) {
                            local_err = "ANE load failed for group " + std::to_string(g) + ": " +
                                        std::string(nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
                            group_ok = false;
                        }
                    }

                    if (group_ok) {
                        NSDictionary *attrs    = send0(mdl, "modelAttributes");
                        NSDictionary *anef     = attrs[@"ANEFModelDescription"];
                        NSDictionary *nameToId = anef[@"kANEFModelProcedureNameToIDMapKey"];
                        NSArray *procs         = anef[@"ANEFModelProcedures"];

                        for (const auto &sp : specs) {
                            NSString *pname = [NSString stringWithUTF8String:sp.proc_name.c_str()];
                            NSNumber *pidNum = nameToId[pname];
                            if (!pidNum) {
                                local_err = "ANE missing procedure ID for " + sp.proc_name;
                                group_ok = false;
                                break;
                            }
                            int pid = [pidNum intValue];
                            NSDictionary *pdesc = nil;
                            for (NSDictionary *pr in procs) {
                                if ([pr[@"ANEFModelProcedureID"] intValue] == pid) { pdesc = pr; break; }
                            }
                            if (!pdesc) {
                                local_err = "ANE missing procedure desc for " + sp.proc_name;
                                group_ok = false;
                                break;
                            }
                            NSArray *inIdx  = pdesc[@"ANEFModelInputSymbolIndexArray"];
                            NSArray *outIdx = pdesc[@"ANEFModelOutputSymbolIndexArray"];

                            ProcHandle &ph = impl_->procs_in[sp.layer];
                            ph.group_idx = g;
                            ph.proc_id = pid;
                            ph.K = sp.K;
                            ph.N = sp.N;
                            for (uint32_t s = 0; s < kSlots; ++s) {
                                id wIn  = (__bridge id)impl_->in_ane[s];
                                id wOut = (__bridge id)impl_->out_ane[s];
                                id req = send5((id)CReq,
                                               "requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:",
                                               @[wIn], inIdx, @[wOut], outIdx, @(pid));
                                if (!req) {
                                    local_err = "ANE request creation failed for " + sp.proc_name;
                                    group_ok = false;
                                    break;
                                }
                                ph.req[s] = (__bridge_retained void *)req;
                            }
                            if (!group_ok) break;
                        }
                    }

                    if (group_ok) {
                        impl_->groups[g].mdl = (__bridge_retained void *)mdl;
                        impl_->groups[g].stage_dir = stage_dir;
                        impl_->groups[g].loaded = true;
                        impl_->groups[g].blob_bytes = blob.size();
                    } else {
                        if (!stage_dir.empty()) {
                            std::error_code ec;
                            std::filesystem::remove_all(stage_dir, ec);
                        }
                        if (!failed.exchange(true)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = local_err;
                        }
                    }
                }
            }
        });
    }
    for (auto &w : workers) w.join();

    if (failed.load()) {
        err = first_err;
        impl_->destroy_all();
        return false;
    }

    uint64_t total_b = 0;
    for (const auto &g : impl_->groups) total_b += g.blob_bytes;
    impl_->total_weight_bytes = total_b;
    impl_->initialized = true;
    impl_->ready = true;
    return true;
}

void AnePrefillEngine::unload() {
    if (!impl_->initialized || !impl_->ready) return;
    if (impl_->queue) {
        for (uint32_t s = 0; s < kSlots; ++s) {
            if (impl_->slot_state[s].group) {
                dispatch_group_wait(impl_->slot_state[s].group, DISPATCH_TIME_FOREVER);
                impl_->slot_state[s].in_flight = false;
            }
        }
    }
    std::lock_guard<std::mutex> lk(impl_->eval_mu);
    @autoreleasepool {
        for (auto &g : impl_->groups) {
            if (g.mdl && g.loaded) {
                id mdl = (__bridge id)g.mdl;
                NSError *e = nil;
                send_qos_err(mdl, "unloadWithQoS:error:", kAneQoS, &e);
                g.loaded = false;
            }
        }
    }
    impl_->ready = false;
}

bool AnePrefillEngine::reload(std::string &err) {
    if (!impl_->initialized) {
        err = "AnePrefillEngine::reload: not initialized";
        return false;
    }
    if (impl_->ready) return true;

    std::lock_guard<std::mutex> lk(impl_->eval_mu);
    @autoreleasepool {
        for (size_t i = 0; i < impl_->groups.size(); ++i) {
            auto &g = impl_->groups[i];
            if (!g.mdl) {
                err = "AnePrefillEngine::reload: missing model handle for group " + std::to_string(i);
                return false;
            }
            if (g.loaded) continue;
            id mdl = (__bridge id)g.mdl;
            NSError *nsErr = nil;
            if (!send_qos_opts_err(mdl, "loadWithQoS:options:error:", kAneQoS, @{}, &nsErr)) {
                nsErr = nil;
                if (!send_qos_opts_err(mdl, "compileWithQoS:options:error:", kAneQoS, @{}, &nsErr) ||
                    !send_qos_opts_err(mdl, "loadWithQoS:options:error:", kAneQoS, @{}, &nsErr)) {
                    err = "AnePrefillEngine::reload failed for group " + std::to_string(i) + ": " +
                          std::string(nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
                    return false;
                }
            }
            g.loaded = true;
        }
    }
    impl_->ready = true;
    return true;
}

bool AnePrefillEngine::is_ready() const { return impl_->ready; }
uint32_t AnePrefillEngine::model_count() const { return static_cast<uint32_t>(impl_->groups.size()); }
uint64_t AnePrefillEngine::weight_bytes() const { return impl_->total_weight_bytes; }
uint64_t AnePrefillEngine::call_count() const { return impl_->calls.load(std::memory_order_relaxed); }
uint64_t AnePrefillEngine::fault_count() const { return impl_->faults.load(std::memory_order_relaxed); }

void *AnePrefillEngine::input_mtl_buffer(uint32_t slot) const {
    return (slot < kSlots) ? impl_->in_mtl[slot] : nullptr;
}

void *AnePrefillEngine::output_mtl_buffer(uint32_t slot) const {
    return (slot < kSlots) ? impl_->out_mtl[slot] : nullptr;
}

bool AnePrefillEngine::eval_layer_in(uint32_t layer, uint32_t slot, uint64_t *elapsed_us, std::string &err) {
    if (layer >= impl_->num_layers) { err = "eval_layer_in: layer out of range"; return false; }
    return impl_->eval_proc_sync(impl_->procs_in[layer], slot, elapsed_us, err);
}

bool AnePrefillEngine::eval_layer_out(uint32_t /*layer*/, uint32_t /*slot*/, uint64_t *elapsed_us, std::string &err) {
    if (elapsed_us) *elapsed_us = 0;
    err = "eval_layer_out: L_out is GPU-only in horizontal-split ANE mode";
    return false;
}

bool AnePrefillEngine::launch_layer_in_async(uint32_t layer, uint32_t slot, std::string &err) {
    if (!impl_->ready) { err = "launch_layer_in_async: ANE not ready"; return false; }
    if (layer >= impl_->num_layers || slot >= kSlots) { err = "launch_layer_in_async: invalid arg"; return false; }
    auto &st = impl_->slot_state[slot];
    if (st.in_flight) { err = "launch_layer_in_async: slot already in flight"; return false; }
    st.in_flight = true;
    st.ok = false;
    st.elapsed_us = 0;
    st.err.clear();
    dispatch_group_enter(st.group);
    Impl *im = impl_;
    dispatch_async(im->queue, ^{
        auto &s = im->slot_state[slot];
        s.ok = im->eval_proc_sync(im->procs_in[layer], slot, &s.elapsed_us, s.err);
        dispatch_group_leave(s.group);
    });
    return true;
}

bool AnePrefillEngine::launch_layer_qkv_async(uint32_t layer, uint32_t slot, std::string &err) {
    return launch_layer_in_async(layer, slot, err);
}

bool AnePrefillEngine::launch_layer_out_async(uint32_t /*layer*/, uint32_t /*slot*/, std::string &err) {
    err = "launch_layer_out_async: L_out is GPU-only in horizontal-split ANE mode";
    return false;
}

bool AnePrefillEngine::wait_async(uint32_t slot, uint64_t *elapsed_us, std::string &err) {
    if (slot >= kSlots) { err = "wait_async: invalid slot"; return false; }
    auto &st = impl_->slot_state[slot];
    if (!st.in_flight) {
        if (elapsed_us) *elapsed_us = 0;
        return true;
    }
    dispatch_group_wait(st.group, DISPATCH_TIME_FOREVER);
    st.in_flight = false;
    if (elapsed_us) *elapsed_us = st.elapsed_us;
    if (!st.ok) {
        err = st.err;
        return false;
    }
    return true;
}

} // namespace q4hal
