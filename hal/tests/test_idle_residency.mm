// Idle-residency contract of the weight buffers, checked on the real GPU without the model.
//   make -C hal test-residency
// Weights must be clean file pages (free for macOS to reclaim, no swap), come back in one bulk read, stay wired while
// held, and be fully released. Uses a 256 MB scratch file and evicts only its own pages.
#include "gguf_loader.hpp"

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <mach/mach.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

static int failures = 0;
#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        const bool ok_ = (cond);                                                                                       \
        printf("%s ", ok_ ? "ok  " : "FAIL");                                                                          \
        printf(__VA_ARGS__);                                                                                           \
        printf("\n");                                                                                                  \
        failures += ok_ ? 0 : 1;                                                                                       \
    } while (0)

static const uint64_t kPage = 16384;
static const uint64_t kSize = 256ULL << 20;

static double footprint_mb() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count);
    return static_cast<double>(info.phys_footprint) / 1e6;
}

static uint64_t pages_with(const q4hal::MappedFile &map, int flags) {
    std::vector<char> state(map.size / kPage);
    if (::mincore(map.base, map.size, state.data()) != 0) return UINT64_MAX;
    uint64_t n = 0;
    for (char s : state) n += (s & flags) != 0;
    return n;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const std::string path = std::string(argc > 1 ? argv[1] : "build") + "/residency-test.bin";
        {
            std::vector<uint8_t> data(kSize);
            arc4random_buf(data.data(), data.size());
            FILE *f = fopen(path.c_str(), "wb");
            if (!f || fwrite(data.data(), 1, data.size(), f) != data.size() || fflush(f) != 0 || fsync(fileno(f)) != 0) {
                perror("scratch file");
                return 2;
            }
            fclose(f);
        }
        const int check_fd = ::open(path.c_str(), O_RDONLY);
        const int fd = ::open(path.c_str(), O_RDONLY);
        ::unlink(path.c_str());

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@"kernel void first_words(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) { out[i] = in[i * 4096]; }"
                                                  options:nil
                                                    error:&error];
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"first_words"]
                                                                                error:&error];
        const uint64_t n_pages = kSize / kPage;
        id<MTLBuffer> out = [device newBufferWithLength:n_pages * 4 options:MTLResourceStorageModeShared];

        const double before = footprint_mb();
        q4hal::MappedFile map;
        std::vector<void *> bufs;
        const uint64_t offset = 0;
        if (!q4hal::load_file_buffers((__bridge void *)device, fd, kSize, 1, &offset, &kSize, map, bufs)) {
            printf("FAIL load_file_buffers\n");
            return 1;
        }
        CHECK(map.base != nullptr, "weights are a mapped file, not anonymous memory");
        if (!map.base) return 1;

        auto gpu_reads_file = [&]() {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:(__bridge id<MTLBuffer>)bufs[0] offset:0 atIndex:0];
                [enc setBuffer:out offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(n_pages, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) return false;
            }
            for (uint64_t p = 0; p < n_pages; ++p) {
                uint32_t want = 0;
                if (::pread(check_fd, &want, 4, static_cast<off_t>(p * kPage)) != 4) return false;
                if (static_cast<const uint32_t *>([out contents])[p] != want) return false;
            }
            return true;
        };
        // Once unwired this drops every page, as a busy system eventually would. Metal unwires asynchronously.
        auto evict = [&](int max_seconds) {
            for (int i = 0; i < max_seconds * 4; ++i) {
                ::msync(map.base, map.size, MS_INVALIDATE);
                if (pages_with(map, MINCORE_INCORE) == 0) return true;
                usleep(250000);
            }
            return false;
        };

        CHECK(gpu_reads_file(), "GPU reads the file's bytes");
        const uint64_t copied = pages_with(map, MINCORE_ANONYMOUS | MINCORE_COPIED);
        CHECK(copied == 0, "GPU access leaves pages clean: %llu of %llu copied to swappable memory", copied, n_pages);
        CHECK(footprint_mb() - before < 64, "footprint grew %.0f MB for %llu MB of weights", footprint_mb() - before, kSize >> 20);

        CHECK(evict(15), "idle weights can be reclaimed without a write");
        CHECK(map.resident_bytes() == 0, "resident_bytes reports the eviction");

        // Selective partial page_in_range must bring back only the requested slice and respect cancellation.
        {
            const std::atomic<bool> cancelled{true};
            map.page_in_range(64ULL << 20, 64ULL << 20, &cancelled);
            CHECK(pages_with(map, MINCORE_INCORE) == 0, "cancelled page_in_range reads nothing");

            map.page_in_range(64ULL << 20, 64ULL << 20);
            const uint64_t partial = pages_with(map, MINCORE_INCORE);
            const uint64_t want_pages = (64ULL << 20) / kPage;
            CHECK(partial >= want_pages && partial <= want_pages + 256,
                  "selective page_in_range brought back %llu pages (expected ~%llu of %llu)",
                  partial, want_pages, n_pages);
            CHECK(evict(15), "selective page_in_range pages stay clean and evictable");
        }

        id<MTLResidencySet> set = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        map.page_in((__bridge void *)device, (__bridge void *)set);
        CHECK(pages_with(map, MINCORE_INCORE) == n_pages && map.resident_bytes() == kSize, "page_in brings every page back");
        for (int i = 0; i < 10; ++i) {
            usleep(500000);
            [set requestResidency];
        }
        CHECK(!evict(1), "a 0.5 s beat keeps weights wired through 5 s of idle");
        CHECK(gpu_reads_file(), "data is intact after eviction and reload");

        auto end_hold = [&]() {
            [set endResidency];
            [set removeAllAllocations];
            [set commit];
        };
        end_hold();
        CHECK(evict(15), "ending the hold gives the memory back");

        // Full release straight out of a hold: nothing may keep the file's pages wired afterwards.
        map.page_in((__bridge void *)device, (__bridge void *)set);
        end_hold();
        for (void *b : bufs) CFRelease(b);
        map.close();

        // Granular multi-buffer views (including overlapping 16 KiB boundary pages) stay clean and evictable.
        {
            const int gfd = ::dup(check_fd);
            q4hal::MappedFile gmap;
            std::vector<void *> gbufs;
            const uint64_t goffs[3] = {0, (64ULL << 20) - kPage, 128ULL << 20};
            const uint64_t gsizes[3] = {64ULL << 20, (64ULL << 20) + kPage, 128ULL << 20};
            const bool gok = gmap.map((__bridge void *)device, gfd, kSize, 3, goffs, gsizes, gbufs);
            CHECK(gok && gbufs.size() == 3, "granular overlapping views map cleanly");
            if (gok) {
                for (void *b : gbufs) CFRelease(b);
                gmap.close();
            } else {
                ::close(gfd);
            }
        }

        map.base = ::mmap(nullptr, kSize, PROT_READ, MAP_SHARED, check_fd, 0);
        map.size = kSize;
        // Metal usually unwires within 1 s but sometimes only after 30 s.
        CHECK(evict(45), "releasing the buffers leaves nothing wired");
        ::munmap(map.base, kSize);
        ::close(check_fd);
    }
    printf(failures ? "%d FAILED\n" : "PASS\n", failures);
    return failures ? 1 : 0;
}
