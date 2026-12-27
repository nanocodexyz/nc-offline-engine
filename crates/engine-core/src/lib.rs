#![forbid(unsafe_code)]
#![allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]

pub mod ane_policy;
pub mod budget;
pub mod gdn_bank;
pub mod radix_kv;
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
        }
    }

    pub fn any_enabled(self) -> bool {
        let count = self.count_enabled();
        assert!(count <= 8);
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
        ];
        assert_eq!(flags.len(), 8);
        let mut count: u32 = 0;
        for flag in flags {
            if flag {
                count += 1;
            }
        }
        assert!(count <= 8);
        count
    }
}
