use crate::CanaryFlags;
use crate::types::{CoreError, SlotId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const EVICT_RECENCY_WINDOW_MS: u64 = 4_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
struct CheckpointKey {
    prefix_hash: u64,
    token_len: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotCopyOp {
    pub src_slot: SlotId,
    pub dst_slot: SlotId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GdnBankStats {
    pub free_slots: u32,
    pub active_slots: u32,
    pub checkpoint_slots: u32,
    pub total_slots: u32,
    pub double_free_detected: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Free,
    Active { owner_tick: u64 },
    Checkpoint { key: CheckpointKey, lru_tick: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdnBank {
    max_slots: u32,
    slots: Vec<SlotState>,
    free_stack: Vec<SlotId>,
    checkpoints: BTreeMap<CheckpointKey, SlotId>,
    canary: CanaryFlags,
    double_free_detected: bool,
}

impl GdnBank {
    pub fn new(max_slots: u32, canary: CanaryFlags) -> Self {
        assert!(max_slots > 0);
        let Ok(cap) = usize::try_from(max_slots) else {
            unreachable!();
        };
        let mut free_stack = Vec::with_capacity(cap);
        for idx in (0..max_slots).rev() {
            free_stack.push(SlotId(idx));
        }
        let bank = Self {
            max_slots,
            slots: vec![SlotState::Free; cap],
            free_stack,
            checkpoints: BTreeMap::new(),
            canary,
            double_free_detected: false,
        };
        assert_eq!(bank.slots.len(), cap);
        assert_eq!(bank.free_stack.len(), cap);
        bank
    }

    pub fn max_slots(&self) -> u32 {
        assert!(self.max_slots > 0);
        assert_eq!(
            self.slots.len(),
            usize::try_from(self.max_slots).unwrap_or(0)
        );
        self.max_slots
    }

    pub fn alloc_slot(&mut self, now_ms: u64) -> Result<SlotId, CoreError> {
        assert!(self.max_slots > 0);
        if self.free_stack.is_empty() {
            let _ = self.evict_lru_checkpoint();
        }
        let Some(slot) = self.free_stack.pop() else {
            return Err(CoreError::OutOfMemory);
        };
        let idx = self.slot_index(slot)?;
        if !self.canary.double_free_slot {
            assert_eq!(self.slots[idx], SlotState::Free);
        }
        self.slots[idx] = SlotState::Active { owner_tick: now_ms };
        assert!(matches!(self.slots[idx], SlotState::Active { .. }));
        Ok(slot)
    }

    pub fn free_slot(&mut self, slot: SlotId, now_ms: u64) -> Result<(), CoreError> {
        let idx = self.slot_index(slot)?;
        let _ = now_ms;
        match self.slots[idx] {
            SlotState::Free => {
                if self.canary.double_free_slot {
                    self.free_stack.push(slot);
                    self.double_free_detected = true;
                    assert!(self.double_free_detected);
                    return Ok(());
                }
                Err(CoreError::InvalidSlot)
            }
            SlotState::Active { .. } => {
                self.slots[idx] = SlotState::Free;
                self.free_stack.push(slot);
                if self.canary.double_free_slot {
                    self.free_stack.push(slot);
                    self.double_free_detected = true;
                }
                assert_eq!(self.slots[idx], SlotState::Free);
                assert!(!self.free_stack.is_empty());
                Ok(())
            }
            SlotState::Checkpoint { key, .. } => {
                let _ = self.checkpoints.remove(&key);
                self.slots[idx] = SlotState::Free;
                self.free_stack.push(slot);
                assert_eq!(self.slots[idx], SlotState::Free);
                assert!(!self.checkpoints.contains_key(&key));
                Ok(())
            }
        }
    }

    pub fn find_checkpoint(&self, prefix_hash: u64, token_len: u32) -> Option<SlotId> {
        assert!(self.max_slots > 0);
        if token_len == 0 {
            return None;
        }
        let key = CheckpointKey {
            prefix_hash,
            token_len,
        };
        let found = self.checkpoints.get(&key).copied();
        if let Some(slot) = found {
            assert!(slot.0 < self.max_slots);
        }
        found
    }

    pub fn save_checkpoint(
        &mut self,
        slot: SlotId,
        prefix_hash: u64,
        token_len: u32,
        now_ms: u64,
    ) -> Result<(), CoreError> {
        if token_len == 0 {
            return Err(CoreError::InvalidState);
        }
        let idx = self.slot_index(slot)?;
        if !matches!(self.slots[idx], SlotState::Active { .. }) {
            return Err(CoreError::InvalidSlot);
        }
        let key = CheckpointKey {
            prefix_hash,
            token_len,
        };
        if let Some(existing_slot) = self.checkpoints.remove(&key)
            && existing_slot != slot
        {
            let existing_idx = self.slot_index(existing_slot)?;
            self.slots[existing_idx] = SlotState::Free;
            self.free_stack.push(existing_slot);
        }
        self.slots[idx] = SlotState::Checkpoint {
            key,
            lru_tick: now_ms,
        };
        let _ = self.checkpoints.insert(key, slot);
        assert_eq!(self.checkpoints.get(&key), Some(&slot));
        assert!(matches!(self.slots[idx], SlotState::Checkpoint { .. }));
        Ok(())
    }

    pub fn touch_checkpoint(&mut self, slot: SlotId, now_ms: u64) -> Result<(), CoreError> {
        let idx = self.slot_index(slot)?;
        let SlotState::Checkpoint { key, .. } = self.slots[idx] else {
            return Err(CoreError::InvalidSlot);
        };
        self.slots[idx] = SlotState::Checkpoint {
            key,
            lru_tick: now_ms,
        };
        assert_eq!(self.checkpoints.get(&key), Some(&slot));
        assert!(matches!(
            self.slots[idx],
            SlotState::Checkpoint { lru_tick, .. } if lru_tick == now_ms
        ));
        Ok(())
    }

    pub fn copy_plan(&self, src: SlotId, dst: SlotId) -> Result<SlotCopyOp, CoreError> {
        let src_idx = self.slot_index(src)?;
        let dst_idx = self.slot_index(dst)?;
        if src == dst {
            return Err(CoreError::InvalidSlot);
        }
        if self.slots[src_idx] == SlotState::Free {
            return Err(CoreError::InvalidSlot);
        }
        if !matches!(self.slots[dst_idx], SlotState::Active { .. }) {
            return Err(CoreError::InvalidSlot);
        }
        let op = SlotCopyOp {
            src_slot: src,
            dst_slot: dst,
        };
        assert_ne!(op.src_slot, op.dst_slot);
        assert!(op.dst_slot.0 < self.max_slots);
        Ok(op)
    }

    pub fn evict_lru_checkpoint(&mut self) -> Option<SlotId> {
        self.evict_lru_checkpoint_where(|_| true)
    }

    /// Evicts the least valuable checkpoint among those `evictable` accepts.
    pub fn evict_lru_checkpoint_where(
        &mut self,
        evictable: impl Fn(SlotId) -> bool,
    ) -> Option<SlotId> {
        assert!(self.max_slots > 0);
        let newest_tick = self
            .slots
            .iter()
            .filter_map(|state| match *state {
                SlotState::Checkpoint { lru_tick, .. } => Some(lru_tick),
                SlotState::Free | SlotState::Active { .. } => None,
            })
            .max()?;
        let mut best: Option<(u64, u32, u64, u32, CheckpointKey)> = None;
        for (idx, state) in self.slots.iter().enumerate() {
            let SlotState::Checkpoint { key, lru_tick } = *state else {
                continue;
            };
            let Ok(slot_raw) = u32::try_from(idx) else {
                continue;
            };
            if !evictable(SlotId(slot_raw)) {
                continue;
            }
            let age_bucket = newest_tick.saturating_sub(lru_tick) / EVICT_RECENCY_WINDOW_MS;
            let candidate = (age_bucket, key.token_len, lru_tick, slot_raw, key);
            let is_better = match best {
                None => true,
                Some(prev) => {
                    candidate.0 > prev.0
                        || (candidate.0 == prev.0
                            && (candidate.1, candidate.2, candidate.3) < (prev.1, prev.2, prev.3))
                }
            };
            if is_better {
                best = Some(candidate);
            }
        }
        let (_, _, _, slot_raw, key) = best?;
        let slot = SlotId(slot_raw);
        let idx = self.slot_index(slot).ok()?;
        assert!(matches!(self.slots[idx], SlotState::Checkpoint { .. }));
        let _ = self.checkpoints.remove(&key);
        self.slots[idx] = SlotState::Free;
        self.free_stack.push(slot);
        assert_eq!(self.slots[idx], SlotState::Free);
        Some(slot)
    }

    pub fn is_active(&self, slot: SlotId) -> bool {
        assert!(self.max_slots > 0);
        let Ok(idx) = self.slot_index(slot) else {
            return false;
        };
        let active = matches!(self.slots[idx], SlotState::Active { .. });
        assert_eq!(active, matches!(self.slots[idx], SlotState::Active { .. }));
        active
    }

    pub fn stats(&self) -> GdnBankStats {
        let mut active_slots: u32 = 0;
        let mut checkpoint_slots: u32 = 0;
        for state in &self.slots {
            match state {
                SlotState::Free => {}
                SlotState::Active { .. } => active_slots += 1,
                SlotState::Checkpoint { .. } => checkpoint_slots += 1,
            }
        }
        let free_slots = u32::try_from(self.free_stack.len()).unwrap_or(u32::MAX);
        assert!(self.max_slots > 0);
        if !self.canary.double_free_slot {
            assert_eq!(free_slots + active_slots + checkpoint_slots, self.max_slots);
        }
        GdnBankStats {
            free_slots,
            active_slots,
            checkpoint_slots,
            total_slots: self.max_slots,
            double_free_detected: self.double_free_detected,
        }
    }

    fn slot_index(&self, slot: SlotId) -> Result<usize, CoreError> {
        assert!(self.max_slots > 0);
        if slot.0 >= self.max_slots {
            return Err(CoreError::InvalidSlot);
        }
        let Ok(idx) = usize::try_from(slot.0) else {
            return Err(CoreError::InvalidSlot);
        };
        assert!(idx < self.slots.len());
        Ok(idx)
    }
}
