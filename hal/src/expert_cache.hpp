// Which experts of each layer are in memory when --expert-memory-gb limits them.
// Bookkeeping only: it knows nothing of Metal or files, so it can be tested without either.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace q4hal {

class ExpertCache {
public:
    static constexpr uint32_t kExperts = 256u; // per layer; GPU bucket sorts take ids below this
    static constexpr uint32_t kNone = UINT32_MAX;

    void reset(uint32_t layers, uint32_t slots_per_layer) {
        slots_ = slots_per_layer;
        clock_ = 0;
        slot_of_.assign(static_cast<size_t>(layers) * kExperts, kNone);
        expert_in_.assign(static_cast<size_t>(layers) * slots_, kNone);
        last_use_.assign(static_cast<size_t>(layers) * slots_, 0u);
    }

    uint32_t slots() const { return slots_; }

    // Gives each of the n distinct experts a slot of its layer. `missing` lists the positions in `ids` whose
    // expert has to be read into its slot before use. The least recently used experts make room, never one of
    // `ids`. Returns false and changes nothing when n experts do not fit.
    bool place(uint32_t layer, const uint32_t *ids, uint32_t n, uint32_t *slots, std::vector<uint32_t> &missing) {
        missing.clear();
        if (n > slots_) return false;
        uint32_t *slot_of = &slot_of_[static_cast<size_t>(layer) * kExperts];
        uint32_t *expert_in = &expert_in_[static_cast<size_t>(layer) * slots_];
        uint64_t *last_use = &last_use_[static_cast<size_t>(layer) * slots_];
        ++clock_;
        for (uint32_t i = 0; i < n; ++i) {
            slots[i] = slot_of[ids[i]];
            if (slots[i] == kNone) {
                missing.push_back(i);
            } else {
                last_use[slots[i]] = clock_;
            }
        }
        for (const uint32_t i : missing) {
            // n <= slots_, so some slot is not in use by this call, and it has an older time than those that are.
            const uint32_t victim = static_cast<uint32_t>(std::min_element(last_use, last_use + slots_) - last_use);
            if (expert_in[victim] != kNone) slot_of[expert_in[victim]] = kNone;
            expert_in[victim] = ids[i];
            slot_of[ids[i]] = victim;
            last_use[victim] = clock_;
            slots[i] = victim;
        }
        return true;
    }

    // Empties a layer, for example after a failed read left its slots with unknown contents.
    void forget_layer(uint32_t layer) {
        for (uint32_t e = 0; e < kExperts; ++e) slot_of_[static_cast<size_t>(layer) * kExperts + e] = kNone;
        for (uint32_t s = 0; s < slots_; ++s) {
            expert_in_[static_cast<size_t>(layer) * slots_ + s] = kNone;
            last_use_[static_cast<size_t>(layer) * slots_ + s] = 0u;
        }
    }

private:
    uint32_t slots_ = 0;
    uint64_t clock_ = 0;
    std::vector<uint32_t> slot_of_;   // [layer][expert] -> slot
    std::vector<uint32_t> expert_in_; // [layer][slot] -> expert
    std::vector<uint64_t> last_use_;  // [layer][slot]
};

} // namespace q4hal
