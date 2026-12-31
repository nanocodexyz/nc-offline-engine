// Unit test for the bookkeeping behind --expert-memory-gb. Needs no GPU and no model.
//
//   make -C hal test-expert-cache
#include "../src/expert_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

using q4hal::ExpertCache;

namespace {

int g_failures = 0;

void check(bool ok, const char *what) {
    if (!ok && ++g_failures <= 20) printf("FAIL %s\n", what);
}

// Follows what the slots hold from the outside. Experts used by the same call are equally recent, so the test asks
// only that whatever leaves was used no later than whatever stays.
void test_least_recent_leaves(uint32_t slots, uint64_t seed) {
    constexpr uint32_t kLayers = 3u;
    ExpertCache cache;
    cache.reset(kLayers, slots);
    std::vector<std::vector<uint32_t>> stored(kLayers, std::vector<uint32_t>(slots, ExpertCache::kNone));
    std::vector<std::vector<int>> used(kLayers, std::vector<int>(ExpertCache::kExperts, -1));
    std::mt19937_64 rng(seed);
    std::vector<uint32_t> missing;
    for (int step = 0; step < 4000; ++step) {
        const uint32_t layer = static_cast<uint32_t>(rng() % kLayers);
        std::set<uint32_t> wanted;
        const size_t n = 1u + rng() % slots;
        while (wanted.size() < n) wanted.insert(static_cast<uint32_t>(rng() % ExpertCache::kExperts));
        const std::vector<uint32_t> ids(wanted.begin(), wanted.end());
        std::vector<uint32_t> at(n);
        auto &held = stored[layer];
        const std::set<uint32_t> before(held.begin(), held.end());
        check(cache.place(layer, ids.data(), static_cast<uint32_t>(n), at.data(), missing), "a fitting set is placed");

        std::set<uint32_t> expect_missing, got_missing;
        for (const uint32_t e : ids) {
            if (!before.count(e)) expect_missing.insert(e);
        }
        for (const uint32_t i : missing) {
            got_missing.insert(ids[i]);
            held[at[i]] = ids[i]; // what the reader does
        }
        check(got_missing == expect_missing, "exactly the experts that are not there are read");
        check(std::set<uint32_t>(at.begin(), at.end()).size() == n, "two experts never share a slot");
        for (size_t i = 0; i < n; ++i) {
            check(at[i] < slots && held[at[i]] == ids[i], "a slot holds the expert it is given out for");
        }

        const std::set<uint32_t> after(held.begin(), held.end());
        int newest_gone = -1, oldest_kept = step;
        for (const uint32_t e : before) {
            if (e == ExpertCache::kNone) continue;
            if (!after.count(e)) newest_gone = std::max(newest_gone, used[layer][e]);
            else if (!wanted.count(e)) oldest_kept = std::min(oldest_kept, used[layer][e]);
        }
        check(newest_gone <= oldest_kept, "the least recently used experts leave first");
        check(!after.count(ExpertCache::kNone) || newest_gone == -1, "nothing leaves while a slot is free");
        for (const uint32_t e : ids) used[layer][e] = step;
    }
}

void test_too_many_changes_nothing() {
    ExpertCache cache;
    cache.reset(1u, 4u);
    std::vector<uint32_t> missing;
    const uint32_t first[4] = {9u, 200u, 3u, 77u};
    uint32_t before[4], after[4], none[5];
    check(cache.place(0u, first, 4u, before, missing) && missing.size() == 4u, "an empty cache reads everything");
    const uint32_t five[5] = {1u, 2u, 3u, 4u, 5u};
    check(!cache.place(0u, five, 5u, none, missing), "more experts than slots are refused");
    check(cache.place(0u, first, 4u, after, missing) && missing.empty(), "a refused set evicts nothing");
    check(std::equal(before, before + 4, after), "experts stay in their slots");
}

void test_forget() {
    ExpertCache cache;
    cache.reset(2u, 4u);
    std::vector<uint32_t> missing;
    const uint32_t ids[2] = {5u, 6u};
    uint32_t at[2];
    cache.place(0u, ids, 2u, at, missing);
    cache.place(1u, ids, 2u, at, missing);
    cache.forget_layer(0u);
    check(cache.place(1u, ids, 2u, at, missing) && missing.empty(), "other layers keep their experts");
    check(cache.place(0u, ids, 2u, at, missing) && missing.size() == 2u, "a forgotten layer is read again");
}

} // namespace

int main() {
    for (const uint32_t slots : {8u, 13u, 87u, 255u}) test_least_recent_leaves(slots, 7u + slots);
    test_too_many_changes_nothing();
    test_forget();
    printf(g_failures ? "test_expert_cache: %d FAILURES\n" : "test_expert_cache: OK\n", g_failures);
    return g_failures ? 1 : 0;
}
