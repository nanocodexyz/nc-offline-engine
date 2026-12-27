use crate::CanaryFlags;
use crate::types::{CoreError, EngineConfig};
use serde::{Deserialize, Serialize};

const ELEVATED_THRESHOLD_PCT: u128 = 75;
const CRITICAL_THRESHOLD_PCT: u128 = 90;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PressureLevel {
    Normal,
    Elevated,
    Critical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetSnapshot {
    pub metal_budget_bytes: u64,
    pub host_reserve_bytes: u64,
    pub weights_bytes: u64,
    pub ane_bytes: u64,
    pub kv_bytes: u64,
    pub state_bytes: u64,
    pub scratch_bytes: u64,
    pub total_allocated_bytes: u64,
    pub pressure: PressureLevel,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryGovernor {
    metal_budget_bytes: u64,
    host_reserve_bytes: u64,
    weights_bytes: u64,
    ane_bytes: u64,
    kv_bytes: u64,
    state_bytes: u64,
    scratch_bytes: u64,
    canary: CanaryFlags,
}

impl MemoryGovernor {
    pub fn new(cfg: &EngineConfig, canary: CanaryFlags) -> Result<Self, CoreError> {
        cfg.validate()?;
        let gov = Self {
            metal_budget_bytes: cfg.metal_budget_bytes,
            host_reserve_bytes: cfg.host_reserve_bytes,
            weights_bytes: cfg.weights_bytes,
            ane_bytes: cfg.ane_bytes,
            kv_bytes: 0,
            state_bytes: 0,
            scratch_bytes: 0,
            canary,
        };
        assert!(gov.metal_budget_bytes > 0);
        assert!(gov.total_allocated_bytes() <= gov.metal_budget_bytes);
        Ok(gov)
    }

    pub fn total_allocated_bytes(&self) -> u64 {
        assert!(self.metal_budget_bytes > 0);
        let total = self
            .weights_bytes
            .saturating_add(self.ane_bytes)
            .saturating_add(self.kv_bytes)
            .saturating_add(self.state_bytes)
            .saturating_add(self.scratch_bytes);
        assert!(total >= self.kv_bytes);
        total
    }

    pub fn available_bytes(&self) -> u64 {
        assert!(self.metal_budget_bytes > 0);
        let total = self.total_allocated_bytes();
        let avail = self.metal_budget_bytes.saturating_sub(total);
        assert!(avail <= self.metal_budget_bytes);
        avail
    }

    pub fn can_allocate(&self, bytes: u64) -> bool {
        assert!(self.metal_budget_bytes > 0);
        if self.canary.exceed_memory_budget {
            assert!(self.canary.exceed_memory_budget);
            return true;
        }
        let Some(projected) = self.total_allocated_bytes().checked_add(bytes) else {
            return false;
        };
        let allowed = projected <= self.metal_budget_bytes;
        assert_eq!(allowed, (projected <= self.metal_budget_bytes));
        allowed
    }

    pub fn pressure_level(&self) -> PressureLevel {
        assert!(self.metal_budget_bytes > 0);
        let total = u128::from(self.total_allocated_bytes());
        let budget = u128::from(self.metal_budget_bytes);
        let scaled = total.saturating_mul(100);
        let level = if scaled >= budget.saturating_mul(CRITICAL_THRESHOLD_PCT) {
            PressureLevel::Critical
        } else if scaled >= budget.saturating_mul(ELEVATED_THRESHOLD_PCT) {
            PressureLevel::Elevated
        } else {
            PressureLevel::Normal
        };
        assert!(budget > 0);
        level
    }

    pub fn allocate_kv(&mut self, bytes: u64) -> Result<(), CoreError> {
        let before = self.kv_bytes;
        if !self.can_allocate(bytes) {
            return Err(CoreError::OutOfMemory);
        }
        let Some(next) = self.kv_bytes.checked_add(bytes) else {
            return Err(CoreError::OutOfMemory);
        };
        self.kv_bytes = next;
        assert!(self.kv_bytes >= before);
        if !self.canary.exceed_memory_budget {
            assert!(self.total_allocated_bytes() <= self.metal_budget_bytes);
        }
        Ok(())
    }

    pub fn release_kv(&mut self, bytes: u64) -> Result<(), CoreError> {
        let before = self.kv_bytes;
        let Some(next) = self.kv_bytes.checked_sub(bytes) else {
            return Err(CoreError::InvalidState);
        };
        self.kv_bytes = next;
        assert!(self.kv_bytes <= before);
        assert_eq!(before - self.kv_bytes, bytes);
        Ok(())
    }

    pub fn allocate_state(&mut self, bytes: u64) -> Result<(), CoreError> {
        let before = self.state_bytes;
        if !self.can_allocate(bytes) {
            return Err(CoreError::OutOfMemory);
        }
        let Some(next) = self.state_bytes.checked_add(bytes) else {
            return Err(CoreError::OutOfMemory);
        };
        self.state_bytes = next;
        assert!(self.state_bytes >= before);
        if !self.canary.exceed_memory_budget {
            assert!(self.total_allocated_bytes() <= self.metal_budget_bytes);
        }
        Ok(())
    }

    pub fn release_state(&mut self, bytes: u64) -> Result<(), CoreError> {
        let before = self.state_bytes;
        let Some(next) = self.state_bytes.checked_sub(bytes) else {
            return Err(CoreError::InvalidState);
        };
        self.state_bytes = next;
        assert!(self.state_bytes <= before);
        assert_eq!(before - self.state_bytes, bytes);
        Ok(())
    }

    pub fn allocate_scratch(&mut self, bytes: u64) -> Result<(), CoreError> {
        let before = self.scratch_bytes;
        if !self.can_allocate(bytes) {
            return Err(CoreError::OutOfMemory);
        }
        let Some(next) = self.scratch_bytes.checked_add(bytes) else {
            return Err(CoreError::OutOfMemory);
        };
        self.scratch_bytes = next;
        assert!(self.scratch_bytes >= before);
        if !self.canary.exceed_memory_budget {
            assert!(self.total_allocated_bytes() <= self.metal_budget_bytes);
        }
        Ok(())
    }

    pub fn release_scratch(&mut self, bytes: u64) -> Result<(), CoreError> {
        let before = self.scratch_bytes;
        let Some(next) = self.scratch_bytes.checked_sub(bytes) else {
            return Err(CoreError::InvalidState);
        };
        self.scratch_bytes = next;
        assert!(self.scratch_bytes <= before);
        assert_eq!(before - self.scratch_bytes, bytes);
        Ok(())
    }

    pub fn release_weights(&mut self, weights_bytes: u64, ane_bytes: u64) -> Result<(), CoreError> {
        let Some(next_weights) = self.weights_bytes.checked_sub(weights_bytes) else {
            return Err(CoreError::InvalidState);
        };
        let Some(next_ane) = self.ane_bytes.checked_sub(ane_bytes) else {
            return Err(CoreError::InvalidState);
        };
        self.weights_bytes = next_weights;
        self.ane_bytes = next_ane;
        assert_eq!(self.weights_bytes, next_weights);
        assert_eq!(self.ane_bytes, next_ane);
        Ok(())
    }

    pub fn restore_weights(&mut self, weights_bytes: u64, ane_bytes: u64) -> Result<(), CoreError> {
        let Some(added) = weights_bytes.checked_add(ane_bytes) else {
            return Err(CoreError::OutOfMemory);
        };
        if !self.can_allocate(added) {
            return Err(CoreError::OutOfMemory);
        }
        let Some(next_weights) = self.weights_bytes.checked_add(weights_bytes) else {
            return Err(CoreError::OutOfMemory);
        };
        let Some(next_ane) = self.ane_bytes.checked_add(ane_bytes) else {
            return Err(CoreError::OutOfMemory);
        };
        self.weights_bytes = next_weights;
        self.ane_bytes = next_ane;
        assert!(self.weights_bytes >= weights_bytes);
        if !self.canary.exceed_memory_budget {
            assert!(self.total_allocated_bytes() <= self.metal_budget_bytes);
        }
        Ok(())
    }

    pub fn within_budget(&self) -> bool {
        assert!(self.metal_budget_bytes > 0);
        let ok = self.total_allocated_bytes() <= self.metal_budget_bytes;
        assert_eq!(
            ok,
            (self.total_allocated_bytes() <= self.metal_budget_bytes)
        );
        ok
    }

    pub fn snapshot(&self) -> BudgetSnapshot {
        let total = self.total_allocated_bytes();
        let pressure = self.pressure_level();
        assert!(self.metal_budget_bytes > 0);
        assert!(total >= self.weights_bytes);
        BudgetSnapshot {
            metal_budget_bytes: self.metal_budget_bytes,
            host_reserve_bytes: self.host_reserve_bytes,
            weights_bytes: self.weights_bytes,
            ane_bytes: self.ane_bytes,
            kv_bytes: self.kv_bytes,
            state_bytes: self.state_bytes,
            scratch_bytes: self.scratch_bytes,
            total_allocated_bytes: total,
            pressure,
        }
    }
}
