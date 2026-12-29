use crate::CanaryFlags;
use crate::types::{
    CoreError, FNV1A_OFFSET_BASIS, MAX_DRAFT_TOKENS, MAX_PLD_DRAFT_TOKENS, RequestId,
    fnv1a_u32_slice,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const DEFAULT_SUFFIX_CAPACITY: u32 = 32_768;
const MAX_POSITIONS_PER_GRAM: usize = 32;
const MAX_MATCH_BACKSCAN: usize = 32;
const INITIAL_EMA_BPS: u32 = 5_000;
const INITIAL_HORIZON: u32 = MAX_DRAFT_TOKENS;
const MIN_PLD_MATCH_TOKENS: usize = 4;
const MIN_STRONG_PLD_MATCH_TOKENS: usize = 3;
const STRONG_PLD_CONTEXT_LEN: usize = 5;
const BYPASS_PLD_CONTEXT_LEN: usize = 8;
const PLD_MID_DRAFT_TOKENS: u32 = 31;
const PLD_MID_MIN_AVAIL: usize = 24;
const PLD_LONG_MIN_AVAIL: usize = 48;
const PLD_LONG_CONTEXT_LEN: usize = 12;
const PLD_COOLDOWN_BASE_STEPS: u32 = 4;
const PLD_COOLDOWN_MID_STEPS: u32 = 12;
const PLD_COOLDOWN_MAX_STEPS: u32 = 32;
const DFLASH_PROBE_HORIZON: u32 = 1;
const DFLASH_HOT_EMA_BPS: u32 = 5_000;
const DFLASH_COOLDOWN_BASE_STEPS: u32 = 12;
const DFLASH_COOLDOWN_MID_STEPS: u32 = 36;
const DFLASH_COOLDOWN_MAX_STEPS: u32 = 108;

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
        let (draft, _) = self.draft_pld_with_match(history, max_draft);
        draft
    }

    /// Finds the continuation after the longest matching suffix in the cache (breaking ties by
    /// having at least `MIN_PLD_MATCH_TOKENS` continuation tokens, then by most recent position).
    /// Returns `(draft_tokens, matched_context_len)`.
    pub fn draft_pld_with_match(&self, history: &[u32], max_draft: u32) -> (Vec<u32>, usize) {
        let limit = usize::try_from(max_draft).unwrap_or(0);
        if limit == 0 || history.len() < 4 || self.tokens.len() < 5 {
            return (Vec::new(), 0);
        }
        let gram4 = &history[history.len() - 4..];
        let (draft, match_len) = self.lookup_longest_gram(&self.index_4, history, gram4, limit);
        assert!(draft.len() <= limit);
        (draft, match_len)
    }

    fn lookup_longest_gram(
        &self,
        index: &BTreeMap<u64, Vec<u64>>,
        history: &[u32],
        gram: &[u32],
        limit: usize,
    ) -> (Vec<u32>, usize) {
        assert!(!gram.is_empty());
        assert!(limit > 0);
        let key = fnv1a_u32_slice(FNV1A_OFFSET_BASIS, gram);
        let Some(positions) = index.get(&key) else {
            return (Vec::new(), 0);
        };
        let gram_len = gram.len();
        let hist_prefix_end = history.len() - gram_len;
        let mut best: Option<(usize, bool, usize, usize)> = None;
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
            let max_back = local_pos.min(hist_prefix_end).min(MAX_MATCH_BACKSCAN);
            let mut extra = 0usize;
            while extra < max_back
                && self.tokens[local_pos - 1 - extra] == history[hist_prefix_end - 1 - extra]
            {
                extra += 1;
            }
            let match_len = gram_len + extra;
            let avail = (self.tokens.len() - cont_start).min(limit);
            let enough = avail >= MIN_PLD_MATCH_TOKENS;
            let cand = (match_len, enough, local_pos, cont_start);
            let better = match best {
                None => true,
                Some((b_len, b_enough, b_pos, _)) => {
                    (match_len, enough, local_pos) > (b_len, b_enough, b_pos)
                }
            };
            if better {
                best = Some(cand);
            }
        }
        let Some((match_len, _, _, cont_start)) = best else {
            return (Vec::new(), 0);
        };
        let cont_end = cont_start.saturating_add(limit).min(self.tokens.len());
        (self.tokens[cont_start..cont_end].to_vec(), match_len)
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
    pub marginal_streak: u32,
    pub probe_next: bool,
    pub probe_hits: u32,
    pub pld_cooldown_steps: u32,
    pub pld_low_streak: u32,
    pub pld_copy_streak: u32,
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
            marginal_streak: 0,
            probe_next: false,
            probe_hits: 0,
            pld_cooldown_steps: 0,
            pld_low_streak: 0,
            pld_copy_streak: 0,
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
        self.plan_draft_with_budget(
            req_id,
            cache,
            history,
            remaining_tokens,
            MAX_PLD_DRAFT_TOKENS,
            self.dflash_enabled,
        )
    }

    pub fn plan_draft_with_budget(
        &mut self,
        req_id: RequestId,
        cache: &SuffixCache,
        history: &[u32],
        remaining_tokens: u32,
        budget_cap: u32,
        allow_dflash: bool,
    ) -> DraftPlan {
        assert!(req_id.0 > 0);
        let rem_draft = remaining_tokens.saturating_sub(1).min(budget_cap);
        let max_draft = rem_draft.min(MAX_DRAFT_TOKENS);
        if max_draft == 0 {
            return DraftPlan {
                strategy: DraftStrategy::None,
                draft_tokens: Vec::new(),
                horizon: 0,
            };
        }
        let max_pld = rem_draft.min(MAX_PLD_DRAFT_TOKENS);
        if let Some(plan) = self.try_plan_pld(req_id, cache, history, max_pld) {
            return plan;
        }
        if self.dflash_enabled && allow_dflash {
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
            let base_horizon = self.lanes.get(&req_id).map_or(INITIAL_HORIZON, |lane| {
                if lane.probe_next {
                    DFLASH_PROBE_HORIZON
                } else {
                    lane.current_horizon
                }
            });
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
        let copy_streak = self
            .lanes
            .get(&req_id)
            .map_or(0, |lane| lane.pld_copy_streak);
        let pld_cap = match copy_streak {
            0 => max_draft.min(MAX_DRAFT_TOKENS),
            1 => max_draft.min(PLD_MID_DRAFT_TOKENS),
            _ => max_draft.min(MAX_PLD_DRAFT_TOKENS),
        };
        let (mut pld_tokens, match_len) = cache.draft_pld_with_match(history, pld_cap);
        // Escalate past M=8 only when context match and continuation are long enough to beat the
        // M=9..23 prefill-tile cost valley; otherwise stay at M=8 (draft=7).
        let target_len = if copy_streak >= 2
            && match_len >= PLD_LONG_CONTEXT_LEN
            && pld_tokens.len() >= PLD_LONG_MIN_AVAIL
        {
            pld_tokens.len()
        } else if copy_streak >= 1
            && match_len >= BYPASS_PLD_CONTEXT_LEN
            && pld_tokens.len() >= PLD_MID_MIN_AVAIL
        {
            pld_tokens
                .len()
                .min(usize::try_from(PLD_MID_DRAFT_TOKENS).unwrap_or(31))
        } else {
            pld_tokens
                .len()
                .min(usize::try_from(MAX_DRAFT_TOKENS).unwrap_or(7))
        };
        pld_tokens.truncate(target_len);
        let cap_u = usize::try_from(max_draft).unwrap_or(0);
        let strong_bypass = match_len >= BYPASS_PLD_CONTEXT_LEN
            && pld_tokens.len() >= MIN_PLD_MATCH_TOKENS.min(cap_u).max(1);
        let (cooling, pld_low_streak) = self.lanes.get_mut(&req_id).map_or((false, 0), |lane| {
            lane.last_was_pld = false;
            if strong_bypass {
                lane.pld_cooldown_steps = 0;
                (false, lane.pld_low_streak)
            } else if lane.pld_cooldown_steps > 0 {
                lane.pld_cooldown_steps -= 1;
                (true, lane.pld_low_streak)
            } else {
                (false, lane.pld_low_streak)
            }
        });
        if cooling {
            return None;
        }
        let is_multistream_cap = max_draft < MAX_DRAFT_TOKENS;
        let required_ctx = if is_multistream_cap {
            STRONG_PLD_CONTEXT_LEN + 1
        } else {
            STRONG_PLD_CONTEXT_LEN
        };
        let min_tokens = if match_len >= required_ctx {
            MIN_STRONG_PLD_MATCH_TOKENS.min(cap_u).max(1)
        } else {
            if is_multistream_cap || pld_low_streak > 0 || cap_u < MIN_PLD_MATCH_TOKENS {
                return None;
            }
            MIN_PLD_MATCH_TOKENS
        };
        if pld_tokens.len() < min_tokens {
            return None;
        }
        let horizon = u32::try_from(pld_tokens.len()).unwrap_or(MAX_PLD_DRAFT_TOKENS);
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
        if draft_len > MAX_PLD_DRAFT_TOKENS || accepted > draft_len {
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
                let breakeven = Self::pld_breakeven(draft_len);
                if accepted >= breakeven {
                    lane.pld_low_streak = 0;
                    lane.pld_cooldown_steps = 0;
                } else {
                    lane.pld_low_streak = lane.pld_low_streak.saturating_add(1).min(3);
                    lane.pld_cooldown_steps = Self::pld_cooldown_for_streak(lane.pld_low_streak);
                }
                let keep_long = ((24..=PLD_MID_DRAFT_TOKENS).contains(&draft_len)
                    && accepted >= 22)
                    || (draft_len > PLD_MID_DRAFT_TOKENS && accepted >= 42);
                if draft_len == MAX_DRAFT_TOKENS && accepted >= 6 {
                    lane.pld_copy_streak = lane.pld_copy_streak.saturating_add(1).min(2);
                } else if keep_long {
                    lane.pld_copy_streak = 2;
                } else {
                    lane.pld_copy_streak = 0;
                }
            } else if draft_len == DFLASH_PROBE_HORIZON {
                if accepted >= 1 {
                    lane.probe_hits = lane.probe_hits.saturating_add(1);
                    let needed_hits = if lane.low_accept_streak >= 2 { 2 } else { 1 };
                    lane.cooldown_steps = 0;
                    lane.marginal_streak = 0;
                    if lane.probe_hits >= needed_hits {
                        lane.probe_next = false;
                        lane.probe_hits = 0;
                    } else {
                        lane.probe_next = true;
                    }
                } else {
                    lane.probe_hits = 0;
                    lane.marginal_streak = 0;
                    lane.low_accept_streak = lane.low_accept_streak.saturating_add(1).min(3);
                    lane.cooldown_steps = Self::cooldown_for_streak(lane.low_accept_streak);
                    lane.probe_next = true;
                }
            } else {
                let breakeven = Self::dflash_breakeven(draft_len);
                if accepted >= breakeven {
                    lane.low_accept_streak = 0;
                    lane.marginal_streak = 0;
                    lane.probe_hits = 0;
                    lane.cooldown_steps = 0;
                    lane.probe_next = false;
                } else if accepted.saturating_add(1) == breakeven
                    && lane.marginal_streak == 0
                    && lane.ema_accept_bps >= DFLASH_HOT_EMA_BPS
                {
                    lane.marginal_streak = 1;
                    lane.cooldown_steps = 0;
                    lane.probe_next = false;
                } else {
                    lane.probe_hits = 0;
                    lane.marginal_streak = 0;
                    lane.low_accept_streak = lane.low_accept_streak.saturating_add(1).min(3);
                    lane.cooldown_steps = Self::cooldown_for_streak(lane.low_accept_streak);
                    lane.probe_next = true;
                }
            }
        }
    }

    fn pld_breakeven(draft_len: u32) -> u32 {
        match draft_len {
            0..=1 => 1,
            2..=3 => 2,
            4..=7 => 3,
            _ => draft_len / 2,
        }
    }

    fn dflash_breakeven(draft_len: u32) -> u32 {
        match draft_len {
            0..=2 => 1,
            3..=4 => 2,
            5..=6 => 3,
            _ => 4,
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
