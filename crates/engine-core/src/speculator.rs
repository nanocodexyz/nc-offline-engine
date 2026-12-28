use crate::CanaryFlags;
use crate::types::{CoreError, FNV1A_OFFSET_BASIS, MAX_DRAFT_TOKENS, RequestId, fnv1a_u32_slice};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const DEFAULT_SUFFIX_CAPACITY: u32 = 4096;
const MAX_POSITIONS_PER_GRAM: usize = 16;
const INITIAL_EMA_BPS: u32 = 5_000;
const INITIAL_HORIZON: u32 = MAX_DRAFT_TOKENS;
const MIN_PLD_MATCH_TOKENS: usize = 4;
const PLD_BREAKEVEN_ACCEPTED: u32 = 3;
const PLD_COOLDOWN_BASE_STEPS: u32 = 8;
const PLD_COOLDOWN_MID_STEPS: u32 = 32;
const PLD_COOLDOWN_MAX_STEPS: u32 = 128;
const DFLASH_BREAKEVEN_ACCEPTED: u32 = 4;
const DFLASH_COOLDOWN_BASE_STEPS: u32 = 16;
const DFLASH_COOLDOWN_MID_STEPS: u32 = 64;
const DFLASH_COOLDOWN_MAX_STEPS: u32 = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuffixCache {
    capacity: u32,
    base_offset: u64,
    tokens: Vec<u32>,
    index_4: BTreeMap<u64, Vec<u64>>,
}

impl SuffixCache {
    pub fn new(capacity: u32) -> Self {
        assert!(capacity >= 16);
        let Ok(cap) = usize::try_from(capacity) else {
            unreachable!();
        };
        let cache = Self {
            capacity,
            base_offset: 0,
            tokens: Vec::with_capacity(cap),
            index_4: BTreeMap::new(),
        };
        assert!(cache.tokens.is_empty());
        cache
    }

    pub fn len(&self) -> u32 {
        let len = u32::try_from(self.tokens.len()).unwrap_or(u32::MAX);
        assert!(len <= self.capacity);
        assert!(self.capacity >= 16);
        len
    }

    pub fn is_empty(&self) -> bool {
        let empty = self.tokens.is_empty();
        assert_eq!(empty, (self.len() == 0));
        assert!(self.capacity >= 16);
        empty
    }

    pub fn push_token(&mut self, token: u32) {
        assert!(self.capacity >= 16);
        let Ok(cap) = usize::try_from(self.capacity) else {
            return;
        };
        if self.tokens.len() >= cap {
            self.compact_half();
        }
        self.tokens.push(token);
        let len = self.tokens.len();
        if len >= 4 {
            let start = len - 4;
            let key = fnv1a_u32_slice(FNV1A_OFFSET_BASIS, &self.tokens[start..len]);
            let logical_pos = self
                .base_offset
                .saturating_add(u64::try_from(start).unwrap_or(0));
            Self::insert_pos(&mut self.index_4, key, logical_pos);
        }
        assert!(self.tokens.len() <= cap);
    }

    pub fn ingest(&mut self, tokens: &[u32]) {
        assert!(self.capacity >= 16);
        for token in tokens {
            self.push_token(*token);
        }
        assert!(self.len() <= self.capacity);
    }

    pub fn draft_pld(&self, history: &[u32], max_draft: u32) -> Vec<u32> {
        let limit = usize::try_from(max_draft.min(MAX_DRAFT_TOKENS)).unwrap_or(0);
        assert!(limit <= usize::try_from(MAX_DRAFT_TOKENS).unwrap_or(7));
        if limit == 0 || history.len() < 4 || self.tokens.len() < 5 {
            return Vec::new();
        }
        let gram4 = &history[history.len() - 4..];
        let draft = self.lookup_gram(&self.index_4, gram4, limit);
        assert!(draft.len() <= limit);
        draft
    }

    fn lookup_gram(&self, index: &BTreeMap<u64, Vec<u64>>, gram: &[u32], limit: usize) -> Vec<u32> {
        assert!(!gram.is_empty());
        assert!(limit > 0);
        let key = fnv1a_u32_slice(FNV1A_OFFSET_BASIS, gram);
        let Some(positions) = index.get(&key) else {
            return Vec::new();
        };
        let gram_len = gram.len();
        for logical_pos in positions.iter().rev() {
            if *logical_pos < self.base_offset {
                continue;
            }
            let Ok(local_pos) = usize::try_from(*logical_pos - self.base_offset) else {
                continue;
            };
            let cont_start = local_pos.saturating_add(gram_len);
            if cont_start >= self.tokens.len() {
                continue;
            }
            if &self.tokens[local_pos..cont_start] != gram {
                continue;
            }
            let cont_end = cont_start.saturating_add(limit).min(self.tokens.len());
            return self.tokens[cont_start..cont_end].to_vec();
        }
        Vec::new()
    }

    fn insert_pos(index: &mut BTreeMap<u64, Vec<u64>>, key: u64, pos: u64) {
        const {
            assert!(MAX_POSITIONS_PER_GRAM > 0);
        }
        let entry = index.entry(key).or_default();
        if entry.len() >= MAX_POSITIONS_PER_GRAM {
            let _ = entry.remove(0);
        }
        entry.push(pos);
        assert!(entry.len() <= MAX_POSITIONS_PER_GRAM);
    }

    fn compact_half(&mut self) {
        let drop_count = self.tokens.len() / 2;
        assert!(drop_count > 0);
        let _ = self.tokens.drain(..drop_count);
        self.base_offset = self
            .base_offset
            .saturating_add(u64::try_from(drop_count).unwrap_or(0));
        self.prune_index_before(self.base_offset);
        assert!(self.tokens.len() < usize::try_from(self.capacity).unwrap_or(usize::MAX));
    }

    fn prune_index_before(&mut self, cutoff: u64) {
        assert!(self.capacity >= 16);
        self.index_4.retain(|_, list| {
            list.retain(|pos| *pos >= cutoff);
            !list.is_empty()
        });
        assert_eq!(self.base_offset, cutoff);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DraftStrategy {
    None,
    Pld,
    DFlash2 { horizon: u32 },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftPlan {
    pub strategy: DraftStrategy,
    pub draft_tokens: Vec<u32>,
    pub horizon: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyOutcome {
    pub accepted: u32,
    pub committed_tokens: u32,
    pub new_pos: u32,
    pub rollback_tokens: u32,
    pub rollback_pos: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecLaneState {
    pub ema_accept_bps: u32,
    pub current_horizon: u32,
    pub cooldown_steps: u32,
    pub low_accept_streak: u32,
    pub pld_cooldown_steps: u32,
    pub pld_low_streak: u32,
    pub last_was_pld: bool,
    pub total_drafted: u64,
    pub total_accepted: u64,
    pub pld_hits: u64,
    pub dflash_calls: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecController {
    dflash_enabled: bool,
    lanes: BTreeMap<RequestId, SpecLaneState>,
    total_drafted: u64,
    total_accepted: u64,
    canary: CanaryFlags,
}

impl SpecController {
    pub fn new(dflash_enabled: bool, canary: CanaryFlags) -> Self {
        let ctrl = Self {
            dflash_enabled,
            lanes: BTreeMap::new(),
            total_drafted: 0,
            total_accepted: 0,
            canary,
        };
        assert!(ctrl.lanes.is_empty());
        assert_eq!(ctrl.total_drafted, 0);
        ctrl
    }

    pub fn register_lane(&mut self, req_id: RequestId) {
        assert!(req_id.0 > 0);
        let state = SpecLaneState {
            ema_accept_bps: INITIAL_EMA_BPS,
            current_horizon: INITIAL_HORIZON,
            cooldown_steps: 0,
            low_accept_streak: 0,
            pld_cooldown_steps: 0,
            pld_low_streak: 0,
            last_was_pld: false,
            total_drafted: 0,
            total_accepted: 0,
            pld_hits: 0,
            dflash_calls: 0,
        };
        let _ = self.lanes.insert(req_id, state);
        assert!(self.lanes.contains_key(&req_id));
    }

    pub fn remove_lane(&mut self, req_id: RequestId) {
        assert!(req_id.0 > 0);
        let _ = self.lanes.remove(&req_id);
        assert!(!self.lanes.contains_key(&req_id));
    }

    pub fn lane_state(&self, req_id: RequestId) -> Option<SpecLaneState> {
        assert!(req_id.0 > 0);
        let state = self.lanes.get(&req_id).copied();
        assert_eq!(state.is_some(), self.lanes.contains_key(&req_id));
        state
    }

    pub fn total_stats(&self) -> (u64, u64) {
        assert!(self.total_accepted <= self.total_drafted);
        assert!(self.total_drafted >= self.total_accepted);
        (self.total_drafted, self.total_accepted)
    }

    pub fn plan_draft(
        &mut self,
        req_id: RequestId,
        cache: &SuffixCache,
        history: &[u32],
        remaining_tokens: u32,
    ) -> DraftPlan {
        assert!(req_id.0 > 0);
        let max_draft = remaining_tokens.saturating_sub(1).min(MAX_DRAFT_TOKENS);
        if max_draft == 0 {
            return DraftPlan {
                strategy: DraftStrategy::None,
                draft_tokens: Vec::new(),
                horizon: 0,
            };
        }
        if let Some(plan) = self.try_plan_pld(req_id, cache, history, max_draft) {
            return plan;
        }
        if self.dflash_enabled {
            if let Some(lane) = self.lanes.get_mut(&req_id)
                && lane.cooldown_steps > 0
            {
                lane.cooldown_steps -= 1;
                return DraftPlan {
                    strategy: DraftStrategy::None,
                    draft_tokens: Vec::new(),
                    horizon: 0,
                };
            }
            let base_horizon = self
                .lanes
                .get(&req_id)
                .map_or(INITIAL_HORIZON, |lane| lane.current_horizon);
            let horizon = base_horizon.clamp(1, max_draft);
            if let Some(lane) = self.lanes.get_mut(&req_id) {
                lane.dflash_calls = lane.dflash_calls.saturating_add(1);
                lane.last_was_pld = false;
            }
            assert!(horizon <= max_draft);
            return DraftPlan {
                strategy: DraftStrategy::DFlash2 { horizon },
                draft_tokens: Vec::new(),
                horizon,
            };
        }
        assert!(max_draft <= MAX_DRAFT_TOKENS);
        DraftPlan {
            strategy: DraftStrategy::None,
            draft_tokens: Vec::new(),
            horizon: 0,
        }
    }

    fn try_plan_pld(
        &mut self,
        req_id: RequestId,
        cache: &SuffixCache,
        history: &[u32],
        max_draft: u32,
    ) -> Option<DraftPlan> {
        assert!(req_id.0 > 0);
        let cooling = self.lanes.get_mut(&req_id).is_some_and(|lane| {
            lane.last_was_pld = false;
            if lane.pld_cooldown_steps > 0 {
                lane.pld_cooldown_steps -= 1;
                true
            } else {
                false
            }
        });
        if cooling {
            return None;
        }
        let pld_tokens = cache.draft_pld(history, max_draft);
        if pld_tokens.len() < MIN_PLD_MATCH_TOKENS {
            return None;
        }
        let horizon = u32::try_from(pld_tokens.len()).unwrap_or(MAX_DRAFT_TOKENS);
        if let Some(lane) = self.lanes.get_mut(&req_id) {
            lane.pld_hits = lane.pld_hits.saturating_add(1);
            lane.last_was_pld = true;
        }
        assert!(horizon <= max_draft);
        Some(DraftPlan {
            strategy: DraftStrategy::Pld,
            draft_tokens: pld_tokens,
            horizon,
        })
    }

    pub fn verify_and_update(
        &mut self,
        req_id: RequestId,
        start_pos: u32,
        draft_len: u32,
        accepted: u32,
        emitted_count: u32,
    ) -> Result<VerifyOutcome, CoreError> {
        if draft_len > MAX_DRAFT_TOKENS || accepted > draft_len {
            return Err(CoreError::InvalidState);
        }
        if emitted_count == 0 || emitted_count > accepted.saturating_add(1) {
            return Err(CoreError::InvalidState);
        }
        if draft_len > 0 {
            self.record_acceptance(req_id, draft_len, accepted);
        }
        let rollback_tokens = draft_len - accepted;
        let expected_pos = start_pos.saturating_add(emitted_count);
        let rollback_pos = if self.canary.bad_spec_rollback && rollback_tokens > 0 {
            start_pos.saturating_add(draft_len).saturating_add(1)
        } else {
            expected_pos
        };
        assert!(accepted <= draft_len);
        if !self.canary.bad_spec_rollback {
            assert_eq!(rollback_pos, expected_pos);
        }
        Ok(VerifyOutcome {
            accepted,
            committed_tokens: emitted_count,
            new_pos: rollback_pos,
            rollback_tokens,
            rollback_pos,
        })
    }

    fn record_acceptance(&mut self, req_id: RequestId, draft_len: u32, accepted: u32) {
        assert!(draft_len > 0);
        assert!(accepted <= draft_len);
        self.total_drafted = self.total_drafted.saturating_add(u64::from(draft_len));
        self.total_accepted = self.total_accepted.saturating_add(u64::from(accepted));
        let sample_bps =
            u32::try_from((u64::from(accepted).saturating_mul(10_000)) / u64::from(draft_len))
                .unwrap_or(10_000);
        if let Some(lane) = self.lanes.get_mut(&req_id) {
            lane.total_drafted = lane.total_drafted.saturating_add(u64::from(draft_len));
            lane.total_accepted = lane.total_accepted.saturating_add(u64::from(accepted));
            lane.ema_accept_bps = (lane.ema_accept_bps.saturating_mul(3) + sample_bps) / 4;
            lane.current_horizon = Self::horizon_for_bps(lane.ema_accept_bps);
            if lane.last_was_pld {
                lane.last_was_pld = false;
                if accepted >= PLD_BREAKEVEN_ACCEPTED {
                    lane.pld_low_streak = 0;
                    lane.pld_cooldown_steps = 0;
                } else {
                    lane.pld_low_streak = lane.pld_low_streak.saturating_add(1).min(3);
                    lane.pld_cooldown_steps = Self::pld_cooldown_for_streak(lane.pld_low_streak);
                }
            } else if draft_len == MAX_DRAFT_TOKENS {
                if accepted >= DFLASH_BREAKEVEN_ACCEPTED {
                    lane.low_accept_streak = 0;
                    lane.cooldown_steps = 0;
                } else {
                    lane.low_accept_streak = lane.low_accept_streak.saturating_add(1).min(3);
                    lane.cooldown_steps = Self::cooldown_for_streak(lane.low_accept_streak);
                }
            }
        }
    }

    fn pld_cooldown_for_streak(streak: u32) -> u32 {
        assert!(streak >= 1);
        let steps = match streak {
            1 => PLD_COOLDOWN_BASE_STEPS,
            2 => PLD_COOLDOWN_MID_STEPS,
            _ => PLD_COOLDOWN_MAX_STEPS,
        };
        assert!(steps >= PLD_COOLDOWN_BASE_STEPS);
        assert!(steps <= PLD_COOLDOWN_MAX_STEPS);
        steps
    }

    fn cooldown_for_streak(streak: u32) -> u32 {
        assert!(streak >= 1);
        let steps = match streak {
            1 => DFLASH_COOLDOWN_BASE_STEPS,
            2 => DFLASH_COOLDOWN_MID_STEPS,
            _ => DFLASH_COOLDOWN_MAX_STEPS,
        };
        assert!(steps >= DFLASH_COOLDOWN_BASE_STEPS);
        assert!(steps <= DFLASH_COOLDOWN_MAX_STEPS);
        steps
    }

    fn horizon_for_bps(ema_bps: u32) -> u32 {
        assert!(ema_bps <= 10_000);
        let horizon = MAX_DRAFT_TOKENS;
        assert!(horizon >= 1);
        assert!(horizon <= MAX_DRAFT_TOKENS);
        horizon
    }
}
