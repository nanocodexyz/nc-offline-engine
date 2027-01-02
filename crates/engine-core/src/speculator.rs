use crate::CanaryFlags;
use crate::drafting::{
    Acceptance, CopyAcceptance, CostTable, DraftLattice, KEPT_DRAFTS, Outlook, Proposal, Split,
    StepCosts, as_f32, len_u32,
};
use crate::types::{
    CoreError, FNV1A_OFFSET_BASIS, MAX_DRAFT_TOKENS, MAX_PLD_DRAFT_TOKENS, RequestId,
    fnv1a_u32_slice,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const DEFAULT_SUFFIX_CAPACITY: u32 = 32_768;
const MAX_POSITIONS_PER_GRAM: usize = 32;
const MAX_MATCH_BACKSCAN: usize = 32;
const MIN_PLD_MATCH_TOKENS: usize = 4;
/// No lane tries the drafter while copies bring this many tokens a lane and step.
const SURE_COPY_TOKENS: f32 = 4.0;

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
    /// The drafter runs, and up to `horizon` of its tokens may be verified.
    DFlash2 {
        horizon: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftPlan {
    pub strategy: DraftStrategy,
    pub draft_tokens: Vec<u32>,
    /// Tokens the step is planned to verify. Lanes that draft may trade theirs.
    pub horizon: u32,
}

impl DraftPlan {
    /// The most tokens the step may verify for this lane.
    pub fn most(&self) -> u32 {
        match self.strategy {
            DraftStrategy::DFlash2 { horizon } => horizon,
            _ => self.horizon,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyOutcome {
    pub accepted: u32,
    pub committed_tokens: u32,
    pub new_pos: u32,
    pub rollback_tokens: u32,
    pub rollback_pos: u32,
}

/// A lane of the next step: its request, what it has written and how many proposals it can take.
#[derive(Debug, Clone, Copy)]
pub struct LaneView<'a> {
    pub req_id: RequestId,
    pub cache: &'a SuffixCache,
    pub history: &'a [u32],
    pub most: u32,
}

/// A lane of a planned step, with the drafter's candidates if it ran.
#[derive(Debug, Clone, Copy)]
pub struct LaneDraft<'a> {
    pub req_id: RequestId,
    pub lattice: Option<&'a DraftLattice>,
    pub pos: u32,
    pub most: u32,
    /// No proposal follows one of these.
    pub stops: &'a [u32],
}

/// A lane of a finished step: the proposals it verified and the tokens it wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneStep {
    pub req_id: RequestId,
    pub proposals: u32,
    pub tokens: u32,
}

/// What the controller knows about one request.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpecLaneState {
    pub outlook: Outlook,
    pub acceptance: Acceptance,
    pub copies: CopyAcceptance,
    pub total_drafted: u64,
    pub total_accepted: u64,
    pub pld_hits: u64,
    pub dflash_calls: u64,
    pending: Pending,
    unjudged: Unjudged,
    /// The position of the latest draft.
    judged_at: u32,
}

/// The latest draft beyond what was verified of it, which the next tokens will judge.
#[derive(Debug, Clone, PartialEq, Default)]
struct Unjudged {
    chain: Vec<Proposal>,
    right: usize,
}

/// What the step in flight verifies, kept until its result teaches the lane.
#[derive(Debug, Clone, PartialEq, Default)]
struct Pending {
    /// The copy found for this step, and the length of its match.
    copy: Vec<u32>,
    match_len: usize,
    /// Whether the verified tokens are its first ones.
    copied: bool,
    /// The drafter's proposals, verified or not. Empty if it did not run.
    chain: Vec<Proposal>,
    /// Whether the result has judged the copy already.
    judged: bool,
    /// Tokens to expect of the whole step.
    expected: f32,
}

/// Tokens and milliseconds of the latest steps with the same number of lanes.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Recent {
    tokens: f32,
    ms: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpecController {
    dflash_enabled: bool,
    lanes: BTreeMap<RequestId, SpecLaneState>,
    costs: StepCosts,
    recent: [Recent; MAX_SPEC_LANES],
    total_drafted: u64,
    total_accepted: u64,
    canary: CanaryFlags,
}

const NO_DRAFT: DraftPlan = DraftPlan {
    strategy: DraftStrategy::None,
    draft_tokens: Vec::new(),
    horizon: 0,
};

/// Steps with more lanes have no proposals.
pub const MAX_SPEC_LANES: usize = 4;
/// Weight of the earlier steps in the recent speed when one is added.
const RECENT_MEMORY: f32 = 0.95;
/// Among lanes whose drafts promise as much and have won so far, those that ran the drafter less often go first: tokens a
/// step for each run they are behind, and the most runs that count.
const TURN_BONUS: f32 = 0.1;
const TURN_MOST: u64 = 8;

fn to_usize(value: u32) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

impl SpecController {
    pub fn new(dflash_enabled: bool, canary: CanaryFlags) -> Self {
        Self::with_costs(dflash_enabled, canary, CostTable::QWEN4)
    }

    pub fn with_costs(dflash_enabled: bool, canary: CanaryFlags, table: CostTable) -> Self {
        Self {
            dflash_enabled,
            lanes: BTreeMap::new(),
            costs: StepCosts::new(table),
            recent: [Recent::default(); MAX_SPEC_LANES],
            total_drafted: 0,
            total_accepted: 0,
            canary,
        }
    }

    pub fn register_lane(&mut self, req_id: RequestId) {
        assert!(req_id.0 > 0);
        let _ = self.lanes.insert(req_id, SpecLaneState::default());
    }

    pub fn remove_lane(&mut self, req_id: RequestId) {
        assert!(req_id.0 > 0);
        let _ = self.lanes.remove(&req_id);
        assert!(!self.lanes.contains_key(&req_id));
    }

    pub fn lane_state(&self, req_id: RequestId) -> Option<&SpecLaneState> {
        assert!(req_id.0 > 0);
        self.lanes.get(&req_id)
    }

    /// Starts over from the step times of `table`.
    pub fn set_costs(&mut self, table: CostTable) {
        self.costs = StepCosts::new(table);
        self.recent = [Recent::default(); MAX_SPEC_LANES];
    }

    pub fn costs(&self) -> &StepCosts {
        &self.costs
    }

    pub fn total_stats(&self) -> (u64, u64) {
        assert!(self.total_accepted <= self.total_drafted);
        (self.total_drafted, self.total_accepted)
    }

    /// Plans the next step of a request that runs alone.
    pub fn plan_draft(
        &mut self,
        req_id: RequestId,
        cache: &SuffixCache,
        history: &[u32],
        remaining_tokens: u32,
    ) -> DraftPlan {
        let view = LaneView {
            req_id,
            cache,
            history,
            most: remaining_tokens.saturating_sub(1),
        };
        self.plan_step(&[view]).pop().unwrap_or(NO_DRAFT)
    }

    /// Tokens a millisecond that the time of a step is worth: what the latest steps reached, or what steps without
    /// proposals do.
    fn rate(&self, lanes: u32, pos: u32) -> f32 {
        let plain = as_f32(lanes) / self.costs.plain_ms(lanes, pos);
        match self.recent.get(to_usize(lanes).wrapping_sub(1)) {
            Some(recent) if recent.ms > 0.0 => plain.max(recent.tokens / recent.ms),
            _ => plain,
        }
    }

    /// Plans the next step for all its lanes: for which of them the drafter runs, and which copy what followed an
    /// earlier occurrence of their last tokens.
    pub fn plan_step(&mut self, views: &[LaneView<'_>]) -> Vec<DraftPlan> {
        let mut plans = vec![NO_DRAFT; views.len()];
        if views.is_empty() || views.len() > MAX_SPEC_LANES {
            return plans;
        }
        let lanes = len_u32(views.len());
        let pos = views.iter().map(|v| len_u32(v.history.len())).max();
        let pos = pos.unwrap_or(0);
        let most_rows = self.most_rows(lanes);
        let rate = self.rate(lanes, pos);
        let draft_ms = self.costs.draft_ms(pos);

        let mut copies: Vec<Vec<f32>> = Vec::with_capacity(views.len());
        for view in views {
            let most = view.most.min(MAX_PLD_DRAFT_TOKENS).min(most_rows - lanes);
            let Some(lane) = self.lanes.get_mut(&view.req_id) else {
                copies.push(Vec::new());
                continue;
            };
            let (copy, match_len) = view.cache.draft_pld_with_match(view.history, most);
            copies.push(lane.copies.chances(match_len, copy.len(), &[]));
            lane.pending = Pending {
                copy,
                match_len,
                ..Pending::default()
            };
        }

        let drafting = if self.dflash_enabled && most_rows > lanes && self.costs.knows_plain(lanes)
        {
            self.lanes_to_draft(views, &copies, rate, pos, most_rows, draft_ms)
        } else {
            0
        };
        let chances: Vec<&[f32]> = copies.iter().map(Vec::as_slice).collect();
        let split = self.copy_split(&chances, rate, pos, most_rows);
        // Lanes whose drafter runs share what the others leave. Which of them gets how much shows once it has run.
        let copied: usize = (0..views.len())
            .filter(|at| drafting & (1 << at) == 0)
            .map(|at| split.proposals[at])
            .sum();
        let left = (most_rows - lanes).saturating_sub(len_u32(copied));
        let share = left / drafting.count_ones().max(1);
        for (at, (view, plan)) in views.iter().zip(&mut plans).enumerate() {
            let Some(lane) = self.lanes.get_mut(&view.req_id) else {
                continue;
            };
            lane.pending.expected = split.tokens;
            if drafting & (1 << at) != 0 {
                lane.dflash_calls = lane.dflash_calls.saturating_add(1);
                let horizon = view.most.min(MAX_DRAFT_TOKENS).min(left);
                *plan = DraftPlan {
                    strategy: DraftStrategy::DFlash2 { horizon },
                    draft_tokens: Vec::new(),
                    horizon: horizon.min(share),
                };
            } else if split.proposals[at] > 0 {
                lane.pld_hits = lane.pld_hits.saturating_add(1);
                lane.pending.copied = true;
                let draft_tokens = lane.pending.copy[..split.proposals[at]].to_vec();
                *plan = DraftPlan {
                    strategy: DraftStrategy::Pld,
                    horizon: len_u32(draft_tokens.len()),
                    draft_tokens,
                };
            }
        }
        plans
    }

    /// Divides the rows of a step among copies. A copy that is sure goes on for several steps, so what counts is how fast
    /// these steps are, not how fast the request was before.
    fn copy_split(&self, copies: &[&[f32]], rate: f32, pos: u32, most_rows: u32) -> Split {
        let mut split = self.costs.split(copies, rate, pos, most_rows);
        while split.tokens > rate * split.ms && split.worth(split.tokens / split.ms) <= 0.0 {
            let faster = self
                .costs
                .split(copies, split.tokens / split.ms, pos, most_rows);
            if faster.proposals == split.proposals {
                break;
            }
            split = faster;
        }
        split
    }

    fn most_rows(&self, lanes: u32) -> u32 {
        let most = if lanes > 1 {
            self.costs.table().batch_rows
        } else {
            MAX_PLD_DRAFT_TOKENS + 1
        };
        most.max(lanes)
    }

    /// The set of lanes, as bits, for which running the drafter promises the most.
    fn lanes_to_draft(
        &self,
        views: &[LaneView<'_>],
        copies: &[Vec<f32>],
        rate: f32,
        pos: u32,
        most_rows: u32,
        draft_ms: f32,
    ) -> u32 {
        let lanes = len_u32(views.len());
        let outlooks: Vec<Option<&Outlook>> = views
            .iter()
            .map(|view| {
                let lane = self.lanes.get(&view.req_id)?;
                (view.most > 0).then_some(&lane.outlook)
            })
            .collect();
        let allowed =
            |at: usize| outlooks[at].is_some_and(|o| o.may_draft(lanes) && !o.drafts().is_empty());
        let runs: Vec<u64> = views
            .iter()
            .map(|view| self.lanes.get(&view.req_id).map_or(0, |l| l.dflash_calls))
            .collect();
        let most_runs = runs.iter().copied().max().unwrap_or(0);
        let (mut best, mut without) = ((0u32, f32::NEG_INFINITY), f32::NEG_INFINITY);
        for set in 0..1u32 << views.len() {
            if (0..views.len()).any(|at| set & (1 << at) != 0 && !allowed(at)) {
                continue;
            }
            // The mean over the latest drafts of what the best division of the rows would have brought.
            let samples = if set == 0 { 1 } else { KEPT_DRAFTS };
            let mut worth = 0.0;
            for sample in 0..samples {
                let chances: Vec<&[f32]> = (0..views.len())
                    .map(|at| {
                        let copy = copies[at].as_slice();
                        let drafts = outlooks[at].map_or(&[][..], Outlook::drafts);
                        if set & (1 << at) == 0 || drafts.is_empty() {
                            return copy;
                        }
                        let most = drafts.len();
                        let draft = drafts[sample % most].as_slice();
                        if draft.iter().sum::<f32>() >= copy.iter().sum() {
                            draft
                        } else {
                            copy
                        }
                    })
                    .collect();
                worth += self.costs.split(&chances, rate, pos, most_rows).worth(rate);
            }
            worth /= as_f32(len_u32(samples));
            worth -= rate * draft_ms * as_f32(set.count_ones());
            if set == 0 {
                without = worth;
            } else if worth <= without {
                continue;
            }
            for (at, runs) in runs.iter().enumerate() {
                if set & (1 << at) != 0 && outlooks[at].is_some_and(Outlook::wins) {
                    let behind = (most_runs - runs).min(TURN_MOST);
                    worth += TURN_BONUS * as_f32(u32::try_from(behind).unwrap_or(0));
                }
            }
            if worth > best.1 {
                best = (set, worth);
            }
        }
        let (mut set, _) = best;
        // One more lane may find out whether its text drafts well by now.
        let trial = (0..views.len())
            .filter(|at| set & (1 << at) == 0)
            .filter(|at| {
                // A lane that drafts well but leaves this step to others need not find out.
                outlooks[*at].is_some_and(|o| o.may_try(draft_ms, lanes) && (set == 0 || !o.pays()))
            })
            .max_by_key(|at| outlooks[*at].map_or(0, Outlook::waited));
        if let Some(at) = trial {
            let chances: Vec<&[f32]> = copies.iter().map(Vec::as_slice).collect();
            let copied = self.costs.split(&chances, rate, pos, most_rows);
            // Not while copies do well.
            if set != 0 || copied.tokens < as_f32(len_u32(views.len())) * SURE_COPY_TOKENS {
                set |= 1 << at;
            }
        }
        set
    }

    /// Chooses the tokens that each lane of a planned step verifies, now that the drafter has run.
    pub fn choose_step(&mut self, drafts: &[LaneDraft<'_>]) -> Vec<Vec<u32>> {
        let lanes = len_u32(drafts.len());
        if drafts.is_empty() || drafts.len() > MAX_SPEC_LANES {
            return vec![Vec::new(); drafts.len()];
        }
        let pos = drafts.iter().map(|d| d.pos).max().unwrap_or(0);
        let most_rows = self.most_rows(lanes);
        let rate = self.rate(lanes, pos);
        let plain = as_f32(lanes) / self.costs.plain_ms(lanes, pos);
        let draft_ms = self.costs.draft_ms(pos);
        let mut tokens: Vec<Vec<u32>> = Vec::with_capacity(drafts.len());
        let mut chances: Vec<Vec<f32>> = Vec::with_capacity(drafts.len());
        for draft in drafts {
            let Some(lane) = self.lanes.get_mut(&draft.req_id) else {
                tokens.push(Vec::new());
                chances.push(Vec::new());
                continue;
            };
            // A row for a stop token would verify what comes after the end.
            let usable = |all: &mut dyn Iterator<Item = u32>| {
                all.take(to_usize(draft.most))
                    .take_while(|t| !draft.stops.contains(t))
                    .count()
            };
            let copyable = usable(&mut lane.pending.copy.iter().copied());
            let copy = lane.pending.copy[..copyable].to_vec();
            let Some(lattice) = draft.lattice else {
                chances.push(lane.copies.chances(lane.pending.match_len, copyable, &[]));
                tokens.push(copy);
                lane.pending.copied = true;
                continue;
            };
            let beside = lattice.follow(&copy);
            let copied = lane
                .copies
                .chances(lane.pending.match_len, copyable, &beside);
            let chain = lattice.chain();
            let drafted = usable(&mut chain.iter().map(|p| p.token));
            let own = lane.acceptance.chances(&chain[..drafted]);
            // What a lane's proposals are worth if the others have none.
            let alone = |own: &[f32], rate: f32| {
                let mut all: Vec<&[f32]> = vec![&[]; drafts.len()];
                all[0] = own;
                self.costs.split(&all, rate, pos, most_rows).worth(rate)
            };
            lane.pending.copied = alone(&copied, rate) > alone(&own, rate);
            let (best, best_tokens) = if lane.pending.copied {
                (copied, copy)
            } else {
                (own, chain[..drafted].iter().map(|p| p.token).collect())
            };
            lane.pending.chain = chain;
            lane.judged_at = pos;
            let pays = alone(&best, plain) > plain * draft_ms;
            if lane.outlook.add(best.clone(), pays) {
                lane.acceptance.fade();
            }
            chances.push(best);
            tokens.push(best_tokens);
        }
        let all: Vec<&[f32]> = chances.iter().map(Vec::as_slice).collect();
        let split = self.costs.split(&all, rate, pos, most_rows);
        for ((tokens, count), draft) in tokens.iter_mut().zip(&split.proposals).zip(drafts) {
            tokens.truncate(*count);
            if let Some(lane) = self.lanes.get_mut(&draft.req_id) {
                lane.pending.expected = split.tokens;
            }
        }
        tokens
    }

    /// Learns from the tokens a step wrote, before `verify_and_update`.
    pub fn observe_tokens(&mut self, req_id: RequestId, tokens: &[u32]) {
        let Some(lane) = self.lanes.get_mut(&req_id) else {
            return;
        };
        if !lane.pending.chain.is_empty() {
            lane.unjudged = Unjudged {
                chain: lane.pending.chain.clone(),
                right: 0,
            };
        }
        let drafted = core::mem::take(&mut lane.unjudged);
        let (right, ended) = lane
            .acceptance
            .observe(&drafted.chain, drafted.right, tokens);
        if !ended && right < drafted.chain.len() {
            lane.unjudged = Unjudged { right, ..drafted };
        } else if lane.pending.chain.is_empty() && !drafted.chain.is_empty() {
            let pos = lane.judged_at;
            let plain = self.costs.step_ms(1, pos).recip();
            let split = self.costs.split(&[&vec![1.0; right]], plain, pos, 8);
            if split.worth(plain) > plain * self.costs.draft_ms(pos) {
                lane.outlook.reconsider();
            }
        }
        // A copy is judged as far as the model wrote, whether it was verified or not.
        let pairs = lane.pending.copy.iter().zip(tokens);
        let judged = pairs.len();
        let accepted = pairs.take_while(|(a, b)| a == b).count();
        lane.copies
            .observe(lane.pending.match_len, judged, accepted);
        lane.pending.judged = true;
    }

    /// Learns what a step took, `ms` from its first draft to its result, and what its proposals won. Call it before
    /// `verify_and_update`.
    pub fn finish_step(&mut self, steps: &[LaneStep], pos: u32, ms: f32) {
        let lanes = len_u32(steps.len());
        if steps.is_empty() {
            return;
        }
        let rows = steps.iter().map(|s| s.proposals + 1).sum();
        let tokens = as_f32(steps.iter().map(|s| s.tokens).sum());
        let drafted = |s: &LaneStep| {
            let lane = self.lanes.get(&s.req_id);
            lane.is_some_and(|l| !l.pending.chain.is_empty())
        };
        let drafts: Vec<bool> = steps.iter().map(drafted).collect();
        let runs = len_u32(drafts.iter().filter(|d| **d).count());
        let might_draft = self.costs.knows_plain(lanes);
        self.costs.observe(lanes, rows, runs, pos, ms);
        let plain = self.costs.plain_ms(lanes, pos);
        let step = if rows == lanes {
            plain
        } else {
            self.costs.step_ms(rows, pos)
        };
        let took = step + as_f32(runs) * self.costs.draft_ms(pos);
        let plain = plain / as_f32(lanes);
        if let Some(recent) = self.recent.get_mut(steps.len() - 1) {
            recent.tokens = recent.tokens * RECENT_MEMORY + tokens;
            recent.ms = recent.ms * RECENT_MEMORY + took;
        }
        // What the step won or lost is shared by the lanes that made it other than plain.
        let active = |at: usize| drafts[at] || steps[at].proposals > 0;
        let sharers = as_f32(len_u32((0..steps.len()).filter(|at| active(*at)).count()).max(1));
        for (at, step) in steps.iter().enumerate() {
            let Some(lane) = self.lanes.get_mut(&step.req_id) else {
                continue;
            };
            let won = |tokens: f32| {
                if active(at) {
                    (tokens * plain - took) / sharers
                } else {
                    0.0
                }
            };
            let (expected, won) = (won(lane.pending.expected), won(tokens));
            lane.outlook.settle(
                might_draft && !drafts[at],
                took / as_f32(lanes),
                expected,
                won,
            );
        }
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
        self.record_acceptance(req_id, draft_len, accepted);
        let rollback_tokens = draft_len - accepted;
        let expected_pos = start_pos.saturating_add(emitted_count);
        let rollback_pos = if self.canary.bad_spec_rollback && rollback_tokens > 0 {
            start_pos.saturating_add(draft_len).saturating_add(1)
        } else {
            expected_pos
        };
        Ok(VerifyOutcome {
            accepted,
            committed_tokens: emitted_count,
            new_pos: rollback_pos,
            rollback_tokens,
            rollback_pos,
        })
    }

    fn record_acceptance(&mut self, req_id: RequestId, draft_len: u32, accepted: u32) {
        assert!(accepted <= draft_len);
        self.total_drafted = self.total_drafted.saturating_add(u64::from(draft_len));
        self.total_accepted = self.total_accepted.saturating_add(u64::from(accepted));
        let Some(lane) = self.lanes.get_mut(&req_id) else {
            return;
        };
        lane.total_drafted = lane.total_drafted.saturating_add(u64::from(draft_len));
        lane.total_accepted = lane.total_accepted.saturating_add(u64::from(accepted));
        let pending = core::mem::take(&mut lane.pending);
        if pending.copied && !pending.judged {
            let (verified, accepted) = (to_usize(draft_len), to_usize(accepted));
            lane.copies.observe(pending.match_len, verified, accepted);
        }
    }
}
