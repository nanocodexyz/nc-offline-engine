#![forbid(unsafe_code)]
#![allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]

pub mod ane_policy;
pub mod budget;
pub mod disk_index;
pub mod drafting;
pub mod gdn_bank;
pub mod radix_kv;
pub mod reasoning;
pub mod scheduler;
pub mod speculator;
pub mod types;

use serde::{Deserialize, Serialize};

#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CanaryFlags {
    pub exceed_memory_budget: bool,
    pub leak_kv_page: bool,
    pub corrupt_prefix_match: bool,
    pub drop_refcount: bool,
    pub double_free_slot: bool,
    pub skip_ane_fallback: bool,
    pub bad_spec_rollback: bool,
    pub release_while_active: bool,
    pub evict_queued_prefix: bool,
    pub stale_slot_copy: bool,
    pub skip_prefix_rematch: bool,
    pub skip_page_adoption: bool,
    pub skip_slot_reset: bool,
    pub skip_preemption: bool,
    pub unfair_queue: bool,
    pub unfair_prefill: bool,
    pub starve_decode: bool,
    pub leak_ane_probe: bool,
    pub skip_weight_retry: bool,
}

impl CanaryFlags {
    pub const fn none() -> Self {
        Self {
            exceed_memory_budget: false,
            leak_kv_page: false,
            corrupt_prefix_match: false,
            drop_refcount: false,
            double_free_slot: false,
            skip_ane_fallback: false,
            bad_spec_rollback: false,
            release_while_active: false,
            evict_queued_prefix: false,
            stale_slot_copy: false,
            skip_prefix_rematch: false,
            skip_page_adoption: false,
            skip_slot_reset: false,
            skip_preemption: false,
            unfair_queue: false,
            unfair_prefill: false,
            starve_decode: false,
            leak_ane_probe: false,
            skip_weight_retry: false,
        }
    }

    pub fn any_enabled(self) -> bool {
        let count = self.count_enabled();
        let enabled = count > 0;
        assert_eq!(enabled, (count != 0));
        enabled
    }

    pub fn count_enabled(self) -> u32 {
        let flags = [
            self.exceed_memory_budget,
            self.leak_kv_page,
            self.corrupt_prefix_match,
            self.drop_refcount,
            self.double_free_slot,
            self.skip_ane_fallback,
            self.bad_spec_rollback,
            self.release_while_active,
            self.evict_queued_prefix,
            self.stale_slot_copy,
            self.skip_prefix_rematch,
            self.skip_page_adoption,
            self.skip_slot_reset,
            self.skip_preemption,
            self.unfair_queue,
            self.unfair_prefill,
            self.starve_decode,
            self.leak_ane_probe,
            self.skip_weight_retry,
        ];
        let mut count: u32 = 0;
        for flag in flags {
            if flag {
                count += 1;
            }
        }
        count
    }
}
