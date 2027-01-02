use crate::CanaryFlags;
use crate::ane_policy::{AnePolicy, AnePolicyConfig, AnePolicyStats};
use crate::budget::{BudgetSnapshot, MemoryGovernor};
use crate::drafting::{CostTable, DraftLattice, millis};
use crate::gdn_bank::{GdnBank, GdnBankStats, SlotCopyOp};
use crate::radix_kv::{KvPoolStats, RadixKvPool};
use crate::reasoning::{ReasoningGuard, ReasoningLimit, ReasoningStop};
use crate::speculator::{
    DEFAULT_SUFFIX_CAPACITY, DraftPlan, DraftStrategy, LaneDraft, LaneStep, LaneView,
    MAX_SPEC_LANES, SpecController, SuffixCache,
};
use crate::types::{
    CoreError, EngineConfig, FNV1A_OFFSET_BASIS, FinishReason, KV_PAGE_TOKENS, LaneId,
    MAX_BATCH_LANES, MAX_QUEUE_DEPTH, MAX_SPEC_TOKENS, PageId, RequestId, RequestPhase,
    SamplingParams, SlotId, WeightPhase, fnv1a_u32_slice,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub const MIN_SSD_PREFIX_TOKENS: u32 = 256;
const SHORT_SUFFIX_PREFILL_TOKENS: u32 = 64;
const RETAINED_TERMINAL_PHASES: usize = 1_024;
/// A weight release or restore still unacknowledged after this long has failed; issue it again.
const WEIGHT_OP_RETRY_MS: u64 = 1_000;
const MIN_SPLIT_PREFILL_TOKENS: u32 = KV_PAGE_TOKENS * 2;
const QUEUE_SHORT_SUFFIX_SCAN_LIMIT: usize = 8;
/// How many later requests may take a waiting request's turn, in the queue or while prefilling.
pub const MAX_REQUEST_BYPASS: u32 = 8;
const NO_DRAFT: DraftPlan = DraftPlan {
    strategy: DraftStrategy::None,
    draft_tokens: Vec::new(),
    horizon: 0,
};

/// KV pages kept within reach for each running lane: one full draft and the token after it.
const LANE_HEADROOM_PAGES: u32 = MAX_SPEC_TOKENS / KV_PAGE_TOKENS + 1;
/// How many ended requests are remembered, so their cached state can be saved before it is evicted.
const MAX_PARKED: usize = 16;
/// A parked prefix is superseded by a later one that holds all but this many of its last pages.
const PARKED_TAIL_PAGES: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingSsdSave {
    pub prefix_hash: u64,
    pub slot_id: SlotId,
    pub kv_pages: Vec<PageId>,
    pub token_len: u32,
}

/// Cached state about to be evicted: the checkpoint after `tokens` and the KV pages that hold them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spill {
    pub tokens: Vec<u32>,
    pub slot_id: SlotId,
    pub kv_pages: Vec<PageId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubmitRequest {
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: u32,
    pub sampling: SamplingParams,
    pub stop_tokens: Vec<u32>,
    #[serde(default)]
    pub prefix_hints: Vec<u32>,
    /// Set when the prompt opens a reasoning block; None leaves the output alone.
    #[serde(default)]
    pub reasoning: Option<ReasoningLimit>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HalOp {
    ResetSlot { slot_id: SlotId },
    CopySlot { src_slot: SlotId, dst_slot: SlotId },
    ReleaseWeights,
    RestoreWeights,
}

/// Mid-chunk recurrent-state snapshot captured inside a single prefill forward pass, avoiding
/// a separate tail prefill pass solely to save a 32-token-aligned checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineCheckpoint {
    pub slot_id: SlotId,
    pub token_offset: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefillPlan {
    pub request_id: RequestId,
    pub lane_id: LaneId,
    pub slot_id: SlotId,
    pub start_pos: u32,
    pub tokens: Vec<u32>,
    pub kv_pages: Vec<PageId>,
    pub use_ane: bool,
    pub want_logits: bool,
    /// The slot still holds an earlier request's recurrent state. The backend must reset it before
    /// this chunk; true exactly when `start_pos` is 0.
    pub reset_state: bool,
    pub prev_token_1: u32,
    pub prev_token_2: u32,
    pub sampling: SamplingParams,
    /// Optional inline checkpoint to snapshot after `token_offset` tokens of this chunk.
    pub inline_checkpoint: Option<InlineCheckpoint>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodeLanePlan {
    pub request_id: RequestId,
    pub lane_id: LaneId,
    pub slot_id: SlotId,
    pub pos: u32,
    pub anchor_token: u32,
    pub draft_strategy: DraftStrategy,
    pub draft_tokens: Vec<u32>,
    pub draft_horizon: u32,
    pub prev_token_1: u32,
    pub prev_token_2: u32,
    pub kv_pages: Vec<PageId>,
    pub sampling: SamplingParams,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodeBatchPlan {
    pub lanes: Vec<DecodeLanePlan>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SchedulerAction {
    Idle,
    ReleaseWeights,
    RestoreWeights,
    CopyStateSlot { src_slot: SlotId, dst_slot: SlotId },
    RunPrefill(PrefillPlan),
    RunDecodeBatch(DecodeBatchPlan),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillResult {
    pub next_token: u32,
    pub ane_used: bool,
    pub ane_faulted: bool,
    pub gpu_us: u64,
    pub ane_us: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeLaneResult {
    pub request_id: RequestId,
    pub draft_len: u32,
    pub accepted_count: u32,
    pub emitted_tokens: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeBatchResult {
    pub lanes: Vec<DecodeLaneResult>,
    pub gpu_us: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequestEvent {
    Token {
        request_id: RequestId,
        token: u32,
        generated_index: u32,
    },
    Completed {
        request_id: RequestId,
        finish_reason: FinishReason,
        generated_tokens: u32,
    },
    Aborted {
        request_id: RequestId,
    },
    /// The engine ended the reasoning itself. The tokens it wrote precede this as Token events.
    ReasoningClosed {
        request_id: RequestId,
        cause: ReasoningStop,
    },
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InvariantSnapshot {
    pub weight_phase: WeightPhase,
    pub queued_requests: u32,
    pub active_lanes: u32,
    pub max_lanes: u32,
    pub prefill_in_flight: bool,
    pub decode_in_flight: bool,
    pub pending_slot_copies: u32,
    pub budget: BudgetSnapshot,
    pub kv_stats: KvPoolStats,
    pub gdn_stats: GdnBankStats,
    pub ane_stats: AnePolicyStats,
    pub expected_kv_refcount_sum: u64,
    pub total_submitted: u64,
    pub total_completed: u64,
    pub total_aborted: u64,
    pub total_prefill_tokens: u64,
    pub total_decode_tokens: u64,
    pub total_drafted_tokens: u64,
    pub total_accepted_tokens: u64,
    pub total_prefix_hit_tokens: u64,
    pub total_prefix_prompt_tokens: u64,
    /// Times memory pressure forced out cached state a queued request was waiting to reuse.
    pub total_queued_prefix_evictions: u64,
    /// Lanes sent back to the queue so an older request could have their KV pages.
    pub total_preempted: u64,
    pub spec_pos_consistent: bool,
    pub prefix_match_valid: bool,
    pub kv_budget_matches: bool,
    pub state_budget_matches: bool,
}

/// Deepest reusable prefix of a prompt: resident KV pages plus a GDN checkpoint at that depth.
#[derive(Debug, Clone)]
struct PrefixMatch {
    pages: Vec<PageId>,
    tokens: u32,
    slot: SlotId,
}

/// Cached state a lane starts from: pages, token count and the checkpoint slot to copy.
#[derive(Debug, Clone, Default)]
struct ClaimedPrefix {
    pages: Vec<PageId>,
    tokens: u32,
    slot: Option<SlotId>,
}

/// Cached state that requests near the head of the queue will reuse once a lane frees up.
#[derive(Debug, Clone, Default)]
struct QueueDemand {
    slots: BTreeSet<SlotId>,
    pages: BTreeSet<PageId>,
}

/// A request that left its lane. Its pages stay cached until something else needs the room.
#[derive(Debug, Clone)]
struct Parked {
    tokens: Vec<u32>,
    pages: Vec<PageId>,
    /// Lengths of `tokens` still to offer for saving, the next one last.
    unsaved: Vec<usize>,
}

/// Who may lose cached state to an allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Eviction {
    /// Opportunistic work: only state no queued request is waiting for.
    SpareQueued,
    /// A running or admitted request needs it: queued requests' state is the last resort.
    AllowQueued,
}

#[derive(Debug, Clone)]
struct QueuedRequest {
    id: RequestId,
    req: SubmitRequest,
    bypassed: u32,
    /// Tokens already streamed to the client, for a preempted request. They are part of
    /// `req.prompt_tokens` so the lane can be rebuilt.
    resumed_after: Option<u32>,
    reasoning: Option<ReasoningGuard>,
}

#[derive(Debug, Clone)]
struct ActiveLane {
    request_id: RequestId,
    lane_id: LaneId,
    slot_id: SlotId,
    phase: RequestPhase,
    prompt_tokens: Vec<u32>,
    history: Vec<u32>,
    max_tokens: u32,
    sampling: SamplingParams,
    stop_tokens: Vec<u32>,
    kv_pages: Vec<PageId>,
    matched_prefix_pages: u32,
    prefix_hints: Vec<u32>,
    kv_pos: u32,
    in_flight_chunk_len: u32,
    in_flight_inline_cp: Option<(SlotId, u64, u32)>,
    bypassed: u32,
    resumed_after: Option<u32>,
    decode_cp_key: Option<(u64, u32)>,
    prefill_cp_key: Option<(u64, u32)>,
    last_prefix_check_epoch: u64,
    running_prefix_hash: u64,
    running_hashed_len: u32,
    radix_node: u32,
    radix_blocks: usize,
    suffix_cache: SuffixCache,
    reasoning: Option<ReasoningGuard>,
}

#[derive(Debug, Clone)]
pub struct Scheduler {
    config: EngineConfig,
    canary: CanaryFlags,
    governor: MemoryGovernor,
    kv_pool: RadixKvPool,
    gdn_bank: GdnBank,
    ane_policy: AnePolicy,
    speculator: SpecController,
    queue: VecDeque<QueuedRequest>,
    lanes: Vec<Option<ActiveLane>>,
    phases: BTreeMap<RequestId, RequestPhase>,
    pending_copies: VecDeque<SlotCopyOp>,
    admitting_checkpoint: Option<SlotId>,
    queue_demand: Option<QueueDemand>,
    pending_ssd_save: Option<PendingSsdSave>,
    /// Least recently used first.
    parked: VecDeque<Parked>,
    /// The largest shortfall already known to need no spill. Anything that changes who would be
    /// evicted resets it.
    spill_checked: u32,
    weight_phase: WeightPhase,
    last_active_ms: u64,
    next_request_id: u64,
    prefill_in_flight: Option<RequestId>,
    decode_in_flight: bool,
    prefer_decode_next: bool,
    prefills_since_decode: u32,
    admission_recheck: bool,
    checkpoint_epoch: u64,
    terminal_order: VecDeque<RequestId>,
    weight_op_issued_ms: u64,
    total_preempted: u64,
    total_submitted: u64,
    total_completed: u64,
    total_aborted: u64,
    total_prefill_tokens: u64,
    total_decode_tokens: u64,
    total_prefix_hit_tokens: u64,
    total_prefix_prompt_tokens: u64,
    total_queued_prefix_evictions: u64,
}

impl Scheduler {
    /// The step times to start from, for another model than Qwen4. Call it before the first request.
    pub fn set_step_costs(&mut self, table: CostTable) {
        self.speculator.set_costs(table);
    }

    pub fn new(
        config: EngineConfig,
        ane_config: AnePolicyConfig,
        dflash_enabled: bool,
        canary: CanaryFlags,
        now_ms: u64,
    ) -> Result<Self, CoreError> {
        config.validate()?;
        let governor = MemoryGovernor::new(&config, canary)?;
        let kv_pool = RadixKvPool::new(config.max_kv_pages, canary);
        let gdn_bank = GdnBank::new(config.max_state_slots, canary);
        let ane_policy = AnePolicy::new(ane_config, canary);
        let speculator = SpecController::new(dflash_enabled, canary);
        let Ok(lane_cap) = usize::try_from(config.max_lanes) else {
            return Err(CoreError::InvalidConfig);
        };
        let sched = Self {
            config,
            canary,
            governor,
            kv_pool,
            gdn_bank,
            ane_policy,
            speculator,
            queue: VecDeque::new(),
            lanes: vec![None; lane_cap],
            phases: BTreeMap::new(),
            pending_copies: VecDeque::new(),
            admitting_checkpoint: None,
            queue_demand: None,
            pending_ssd_save: None,
            parked: VecDeque::new(),
            spill_checked: 0,
            weight_phase: WeightPhase::Loaded,
            last_active_ms: now_ms,
            next_request_id: 1,
            prefill_in_flight: None,
            decode_in_flight: false,
            prefer_decode_next: false,
            prefills_since_decode: 0,
            admission_recheck: true,
            checkpoint_epoch: 0,
            terminal_order: VecDeque::new(),
            weight_op_issued_ms: now_ms,
            total_preempted: 0,
            total_submitted: 0,
            total_completed: 0,
            total_aborted: 0,
            total_prefill_tokens: 0,
            total_decode_tokens: 0,
            total_prefix_hit_tokens: 0,
            total_prefix_prompt_tokens: 0,
            total_queued_prefix_evictions: 0,
        };
        assert!(sched.lanes.len() <= usize::try_from(MAX_BATCH_LANES).unwrap_or(8));
        assert_eq!(sched.weight_phase, WeightPhase::Loaded);
        Ok(sched)
    }

    pub fn submit_request(
        &mut self,
        mut req: SubmitRequest,
        now_ms: u64,
    ) -> Result<RequestId, CoreError> {
        if req.prompt_tokens.is_empty() || req.max_tokens == 0 {
            return Err(CoreError::InvalidConfig);
        }
        req.sampling.validate()?;
        if u32::try_from(self.queue.len()).unwrap_or(u32::MAX) >= MAX_QUEUE_DEPTH {
            return Err(CoreError::QueueFull);
        }
        let _ = now_ms;
        // A request larger than the whole pool could never finish and would block it for good.
        let capacity = self.max_request_tokens();
        let prompt_len = u32::try_from(req.prompt_tokens.len()).unwrap_or(u32::MAX);
        if prompt_len > capacity {
            return Err(CoreError::OutOfMemory);
        }
        req.max_tokens = req
            .max_tokens
            .min((capacity - prompt_len).saturating_add(1));
        let id = RequestId(self.next_request_id);
        self.next_request_id = self.next_request_id.saturating_add(1);
        let reasoning = req.reasoning.take().map(ReasoningGuard::new);
        self.queue.push_back(QueuedRequest {
            id,
            req,
            bypassed: 0,
            resumed_after: None,
            reasoning,
        });
        self.queue_demand = None;
        self.spill_checked = 0;
        self.admission_recheck = true;
        let _ = self.phases.insert(id, RequestPhase::Queued);
        self.total_submitted = self.total_submitted.saturating_add(1);
        assert!(id.0 > 0);
        assert_eq!(self.phases.get(&id), Some(&RequestPhase::Queued));
        Ok(id)
    }

    pub fn abort_request(&mut self, id: RequestId, now_ms: u64) -> Result<Vec<HalOp>, CoreError> {
        if let Some(pos) = self.queue.iter().position(|item| item.id == id) {
            let _ = self.queue.remove(pos);
            self.queue_demand = None;
            self.admission_recheck = true;
            self.record_terminal_phase(id, RequestPhase::Aborted);
            self.total_aborted = self.total_aborted.saturating_add(1);
            assert_eq!(self.phases.get(&id), Some(&RequestPhase::Aborted));
            assert!(self.total_aborted > 0);
            return Ok(Vec::new());
        }
        let Some(lane_idx) = self.find_lane_index(id) else {
            return Err(CoreError::UnknownRequest);
        };
        let Some(lane) = self.lanes[lane_idx].take() else {
            return Err(CoreError::UnknownRequest);
        };
        let slot_id = lane.slot_id;
        if let Some((cp_slot, cp_hash, cp_pos)) = lane.in_flight_inline_cp
            && self.gdn_bank.find_checkpoint(cp_hash, cp_pos) == Some(cp_slot)
        {
            let _ = self.free_state_slot_governed(cp_slot, now_ms);
        }
        self.cancel_pending_copies_for_slot(slot_id, now_ms);
        self.release_lane_resources(&lane, now_ms)?;
        self.record_terminal_phase(id, RequestPhase::Aborted);
        self.total_aborted = self.total_aborted.saturating_add(1);
        self.last_active_ms = now_ms;
        assert!(self.lanes[lane_idx].is_none());
        assert_eq!(self.phases.get(&id), Some(&RequestPhase::Aborted));
        Ok(vec![HalOp::ResetSlot { slot_id }])
    }

    /// Remembers how a request ended. Only recent ones: a server handles requests without end.
    fn record_terminal_phase(&mut self, id: RequestId, phase: RequestPhase) {
        assert!(phase.is_terminal());
        let _ = self.phases.insert(id, phase);
        self.terminal_order.push_back(id);
        while self.terminal_order.len() > RETAINED_TERMINAL_PHASES {
            if let Some(old) = self.terminal_order.pop_front() {
                let _ = self.phases.remove(&old);
            }
        }
    }

    /// Most tokens one request can hold in KV when it has the pool and the budget to itself.
    fn max_request_tokens(&self) -> u32 {
        let fixed = self
            .config
            .weights_bytes
            .saturating_add(self.config.ane_bytes)
            .saturating_add(self.config.state_slot_bytes);
        let spare = self.config.metal_budget_bytes.saturating_sub(fixed);
        let budget_pages = u32::try_from(spare / self.config.kv_page_bytes).unwrap_or(u32::MAX);
        self.config
            .max_kv_pages
            .min(budget_pages)
            .saturating_mul(KV_PAGE_TOKENS)
    }

    pub fn request_phase(&self, id: RequestId) -> Option<RequestPhase> {
        assert!(self.next_request_id >= 1);
        let phase = self.phases.get(&id).copied();
        assert_eq!(phase.is_some(), self.phases.contains_key(&id));
        phase
    }

    pub fn find_ram_prefix_match_len(&self, prompt_tokens: &[u32]) -> u32 {
        assert!(self.config.max_kv_pages > 0);
        if prompt_tokens.is_empty() {
            return 0;
        }
        let matched = self.cached_prefix_tokens(prompt_tokens);
        assert!(usize::try_from(matched).unwrap_or(usize::MAX) < prompt_tokens.len());
        matched
    }

    /// Tokens of this prefix whose KV pages are cached, with or without a checkpoint to resume from.
    pub fn resident_prefix_len(&self, tokens: &[u32]) -> u32 {
        self.kv_pool.match_prefix(tokens).matched_tokens
    }

    pub fn latest_saved_checkpoint(&self) -> Option<(u64, SlotId, Vec<PageId>, u32)> {
        assert!(self.config.max_state_slots >= self.config.max_lanes);
        let save = self.pending_ssd_save.as_ref()?;
        assert!(save.token_len >= MIN_SSD_PREFIX_TOKENS);
        Some((
            save.prefix_hash,
            save.slot_id,
            save.kv_pages.clone(),
            save.token_len,
        ))
    }

    pub fn take_pending_ssd_save(&mut self) -> Option<PendingSsdSave> {
        assert!(self.config.max_state_slots >= self.config.max_lanes);
        let taken = self.pending_ssd_save.take();
        if let Some(ref save) = taken {
            assert!(save.token_len >= MIN_SSD_PREFIX_TOKENS);
        }
        taken
    }

    /// The queued request that the next call of `next_action` admits, and its prompt. Loading its
    /// prefix from disk now takes only pages the request is about to take anyway.
    pub fn next_admission(&self) -> Option<(RequestId, &[u32])> {
        if self.weight_phase != WeightPhase::Loaded
            || self.prefill_in_flight.is_some()
            || self.decode_in_flight
            || !self.pending_copies.is_empty()
            || self.queue.is_empty()
            || !self.lanes.iter().any(Option::is_none)
            || (!self.admission_recheck && self.active_lane_count() > 0)
        {
            return None;
        }
        let queued = self.queue.get(self.select_queued_index()?)?;
        Some((queued.id, &queued.req.prompt_tokens))
    }

    /// Cached state of an ended request that the next allocations will evict, for the caller to save
    /// first: the newest from its prompt, then the newest of all, which can be the same. Each is
    /// returned once. Call until it returns nothing, then `next_action`.
    pub fn next_spill(&mut self) -> Option<Spill> {
        if self.parked.is_empty()
            || self.weight_phase != WeightPhase::Loaded
            || self.prefill_in_flight.is_some()
            || self.decode_in_flight
            || !self.pending_copies.is_empty()
        {
            return None;
        }
        let (shortfall, admitting) = self.kv_shortfall();
        if shortfall <= self.spill_checked {
            return None;
        }
        self.queue_demand = None;
        self.refresh_queue_demand();
        let demand = self.queue_demand.take().unwrap_or_default();
        self.forget_evicted_pages();
        // A page several of them share is evicted after the pages that follow it, so it is no help.
        let mut owners: BTreeMap<PageId, u32> = BTreeMap::new();
        for page in self.parked.iter().flat_map(|parked| &parked.pages) {
            *owners.entry(*page).or_default() += 1;
        }
        for page in admitting {
            *owners.entry(page).or_default() += 2;
        }
        let mut covered = 0_u32;
        // The order eviction follows: what queued requests wait for goes last.
        for demanded in [false, true] {
            for idx in 0..self.parked.len() {
                let evictable = self.evictable_pages(&self.parked[idx], |page| {
                    owners.get(&page) == Some(&1) && demand.pages.contains(&page) == demanded
                });
                if evictable == 0 {
                    continue;
                }
                while let Some(len) = self.parked[idx].unsaved.pop() {
                    if let Some(spill) = self.build_spill(&self.parked[idx].tokens[..len]) {
                        return Some(spill);
                    }
                }
                covered = covered.saturating_add(evictable);
                if covered >= shortfall {
                    self.spill_checked = shortfall;
                    return None;
                }
            }
        }
        self.spill_checked = shortfall;
        None
    }

    fn build_spill(&self, tokens: &[u32]) -> Option<Spill> {
        let best = self.find_best_prefix(tokens)?;
        let len = usize::try_from(best.tokens).ok()?;
        (best.tokens >= MIN_SSD_PREFIX_TOKENS).then(|| Spill {
            tokens: tokens[..len].to_vec(),
            slot_id: best.slot,
            kv_pages: best.pages,
        })
    }

    /// Cached prefixes lose their last pages first, and those pages then hold other tokens.
    fn forget_evicted_pages(&mut self) {
        let page_tokens = usize::try_from(KV_PAGE_TOKENS).unwrap_or(32);
        for parked in &mut self.parked {
            let blocks = parked.tokens.chunks_exact(page_tokens);
            let still_held = parked.pages.iter().zip(blocks).take_while(|(page, block)| {
                let held = self.kv_pool.page_tokens(**page);
                held.is_some_and(|held| held.as_slice() == *block)
            });
            let count = still_held.count();
            parked.pages.truncate(count);
        }
    }

    /// Cached pages of a parked request that no lane uses, among those `counts` accepts.
    fn evictable_pages(&self, parked: &Parked, counts: impl Fn(PageId) -> bool) -> u32 {
        let evictable = parked
            .pages
            .iter()
            .filter(|page| self.kv_pool.is_unreferenced(**page) && counts(**page));
        u32::try_from(evictable.count()).unwrap_or(u32::MAX)
    }

    /// Pages that running lanes and the next admission need beyond the free ones, and the cached
    /// pages that admission will use.
    fn kv_shortfall(&self) -> (u32, Vec<PageId>) {
        let full_pages = |prompt: &[u32]| {
            let len = u32::try_from(prompt.len()).unwrap_or(u32::MAX);
            self.config.pages_for_tokens(len.saturating_add(1))
        };
        let mut needed = 0_u32;
        for lane in self.lanes.iter().flatten() {
            let held = u32::try_from(lane.kv_pages.len()).unwrap_or(u32::MAX);
            if matches!(lane.phase, RequestPhase::Prefilling { .. }) {
                needed =
                    needed.saturating_add(full_pages(&lane.prompt_tokens).saturating_sub(held));
            }
            needed = needed.saturating_add(LANE_HEADROOM_PAGES);
        }
        let mut admitting = Vec::new();
        if let Some((_, prompt)) = self.next_admission() {
            admitting = self.kv_pool.match_prefix(prompt).page_ids;
            let cached = u32::try_from(admitting.len()).unwrap_or(u32::MAX);
            needed = needed
                .saturating_add(full_pages(prompt).saturating_sub(cached))
                .saturating_add(LANE_HEADROOM_PAGES);
        }
        let budget_pages = self.governor.available_bytes() / self.config.kv_page_bytes;
        let free = self
            .kv_pool
            .free_pages()
            .min(u32::try_from(budget_pages).unwrap_or(u32::MAX));
        (needed.saturating_sub(free), admitting)
    }

    /// Remembers the tokens of a request whose lane was just released. A client may leave the
    /// reasoning out of the reply it sends back, and then only state from the prompt is of use.
    fn park(&mut self, tokens: &[u32], prompt_len: usize) {
        self.spill_checked = 0;
        let pages = self.kv_pool.match_prefix(tokens).page_ids;
        let shared = |old: &[PageId]| old.iter().zip(&pages).take_while(|(a, b)| a == b).count();
        self.parked
            .retain(|old| shared(&old.pages) + PARKED_TAIL_PAGES < old.pages.len());
        if u32::try_from(pages.len()).unwrap_or(u32::MAX) < MIN_SSD_PREFIX_TOKENS / KV_PAGE_TOKENS {
            return;
        }
        if self.parked.len() == MAX_PARKED {
            let _ = self.parked.pop_front();
        }
        self.parked.push_back(Parked {
            tokens: tokens.to_vec(),
            pages,
            unsaved: vec![tokens.len(), tokens.len().min(prompt_len + 1)],
        });
    }

    pub fn prepare_ssd_prefix_hydrate(
        &mut self,
        prefix_tokens: &[u32],
        now_ms: u64,
    ) -> Option<(SlotId, Vec<PageId>)> {
        let page_tokens = usize::try_from(KV_PAGE_TOKENS).unwrap_or(32);
        let min_tokens = usize::try_from(MIN_SSD_PREFIX_TOKENS).unwrap_or(256);
        assert!(prefix_tokens.len() >= min_tokens);
        assert!(prefix_tokens.len().is_multiple_of(page_tokens));
        if self.weight_phase != WeightPhase::Loaded || !self.can_save_checkpoint() {
            return None;
        }
        let token_len = u32::try_from(prefix_tokens.len()).ok()?;
        let n_pages = token_len / KV_PAGE_TOKENS;
        if n_pages == 0 || n_pages >= self.config.max_kv_pages {
            return None;
        }
        let prefix_hash = fnv1a_u32_slice(FNV1A_OFFSET_BASIS, prefix_tokens);
        let existing = self.kv_pool.match_prefix(prefix_tokens);
        if existing.matched_tokens == token_len
            && self
                .gdn_bank
                .find_checkpoint(prefix_hash, token_len)
                .is_some()
        {
            return None;
        }
        let slot_id = self
            .alloc_state_slot_governed(now_ms, Eviction::AllowQueued)
            .ok()?;
        let n_pages_u = usize::try_from(n_pages).ok()?;
        let mut kv_pages = Vec::with_capacity(n_pages_u);
        let reuse_count = existing.page_ids.len().min(n_pages_u);
        for &page_id in &existing.page_ids[..reuse_count] {
            if self.kv_pool.retain_page(page_id).is_err() {
                self.rollback_ssd_hydrate(slot_id, &kv_pages, now_ms);
                return None;
            }
            kv_pages.push(page_id);
        }
        for _ in reuse_count..n_pages_u {
            let Ok(page_id) = self.alloc_kv_page_governed(now_ms, Eviction::AllowQueued) else {
                self.rollback_ssd_hydrate(slot_id, &kv_pages, now_ms);
                return None;
            };
            kv_pages.push(page_id);
        }
        assert_eq!(kv_pages.len(), n_pages_u);
        Some((slot_id, kv_pages))
    }

    pub fn commit_ssd_prefix_hydrate(
        &mut self,
        prefix_tokens: &[u32],
        slot_id: SlotId,
        kv_pages: &[PageId],
        now_ms: u64,
    ) {
        let page_tokens = usize::try_from(KV_PAGE_TOKENS).unwrap_or(32);
        let min_tokens = usize::try_from(MIN_SSD_PREFIX_TOKENS).unwrap_or(256);
        assert!(prefix_tokens.len() >= min_tokens);
        assert!(prefix_tokens.len().is_multiple_of(page_tokens));
        assert_eq!(kv_pages.len(), prefix_tokens.len() / page_tokens);
        let Ok(token_len) = u32::try_from(prefix_tokens.len()) else {
            self.rollback_ssd_hydrate(slot_id, kv_pages, now_ms);
            return;
        };
        if self
            .kv_pool
            .register_prefix(prefix_tokens, kv_pages, now_ms)
            .is_err()
        {
            self.rollback_ssd_hydrate(slot_id, kv_pages, now_ms);
            return;
        }
        for page_id in kv_pages.iter().rev() {
            let _ = self.release_kv_page_governed(*page_id, now_ms);
        }
        let prefix_hash = fnv1a_u32_slice(FNV1A_OFFSET_BASIS, prefix_tokens);
        let before_resident = self.state_resident_slots();
        if self
            .gdn_bank
            .save_checkpoint(slot_id, prefix_hash, token_len, now_ms)
            .is_err()
        {
            let _ = self.free_state_slot_governed(slot_id, now_ms);
            return;
        }
        self.admission_recheck = true;
        self.checkpoint_epoch = self.checkpoint_epoch.saturating_add(1);
        let after_resident = self.state_resident_slots();
        if before_resident > after_resident {
            let delta = u64::from(before_resident - after_resident)
                .saturating_mul(self.config.state_slot_bytes);
            let _ = self.governor.release_state(delta);
        }
        assert_eq!(
            self.gdn_bank.find_checkpoint(prefix_hash, token_len),
            Some(slot_id)
        );
        assert_eq!(
            self.kv_pool.match_prefix(prefix_tokens).matched_tokens,
            token_len
        );
    }

    pub fn abort_ssd_prefix_hydrate(&mut self, slot_id: SlotId, kv_pages: &[PageId]) {
        assert!(slot_id.0 < self.config.max_state_slots);
        let now_ms = self.last_active_ms;
        self.rollback_ssd_hydrate(slot_id, kv_pages, now_ms);
    }

    pub fn next_action(&mut self, now_ms: u64) -> SchedulerAction {
        assert!(self.config.max_lanes <= MAX_BATCH_LANES);
        if matches!(
            self.weight_phase,
            WeightPhase::Releasing | WeightPhase::Restoring
        ) {
            return self.retry_weight_op(now_ms);
        }
        if self.prefill_in_flight.is_some() || self.decode_in_flight {
            return SchedulerAction::Idle;
        }
        if self.weight_phase == WeightPhase::Released {
            return self.next_action_while_released(now_ms);
        }
        assert_eq!(self.weight_phase, WeightPhase::Loaded);
        self.queue_demand = None;
        if let Some(copy_op) = self.pending_copies.pop_front() {
            self.last_active_ms = now_ms;
            return SchedulerAction::CopyStateSlot {
                src_slot: copy_op.src_slot,
                dst_slot: copy_op.dst_slot,
            };
        }
        self.admit_queued(now_ms);
        if let Some(action) = self.check_idle_weight_release(now_ms) {
            return action;
        }
        if let Some(copy_op) = self.pending_copies.pop_front() {
            self.last_active_ms = now_ms;
            return SchedulerAction::CopyStateSlot {
                src_slot: copy_op.src_slot,
                dst_slot: copy_op.dst_slot,
            };
        }
        self.select_compute_action(now_ms)
    }

    pub fn apply_weights_released(&mut self, now_ms: u64) -> Result<(), CoreError> {
        if self.weight_phase != WeightPhase::Releasing {
            return Err(CoreError::InvalidState);
        }
        self.governor
            .release_weights(self.config.weights_bytes, self.config.ane_bytes)?;
        self.weight_phase = WeightPhase::Released;
        self.last_active_ms = now_ms;
        assert_eq!(self.weight_phase, WeightPhase::Released);
        assert_eq!(self.governor.snapshot().weights_bytes, 0);
        Ok(())
    }

    pub fn apply_weights_restored(&mut self, now_ms: u64) -> Result<(), CoreError> {
        if self.weight_phase != WeightPhase::Restoring {
            return Err(CoreError::InvalidState);
        }
        self.governor
            .restore_weights(self.config.weights_bytes, self.config.ane_bytes)?;
        self.weight_phase = WeightPhase::Loaded;
        self.last_active_ms = now_ms;
        assert_eq!(self.weight_phase, WeightPhase::Loaded);
        assert_eq!(
            self.governor.snapshot().weights_bytes,
            self.config.weights_bytes
        );
        Ok(())
    }

    pub fn apply_prefill_result(
        &mut self,
        req_id: RequestId,
        result: PrefillResult,
        now_ms: u64,
    ) -> Result<Vec<RequestEvent>, CoreError> {
        if self.prefill_in_flight != Some(req_id) {
            return Err(CoreError::InvalidState);
        }
        self.prefill_in_flight = None;
        self.record_ane_outcome(result, now_ms);
        let Some(lane_idx) = self.find_lane_index(req_id) else {
            return Ok(Vec::new());
        };
        let mut events = Vec::new();
        let (new_cursor, prompt_len, finish_reason) =
            self.advance_prefill_lane(lane_idx, result, now_ms, &mut events)?;
        if let Some(reason) = finish_reason {
            self.finish_lane(lane_idx, reason, now_ms, &mut events)?;
        } else if new_cursor == prompt_len {
            if !self.close_reasoning(lane_idx, now_ms, &mut events)?
                && let Some(lane) = self.lanes[lane_idx].as_ref()
            {
                let _ = self.phases.insert(req_id, lane.phase);
            }
        } else {
            let _ = self.phases.insert(
                req_id,
                RequestPhase::Prefilling {
                    prompt_cursor: new_cursor,
                },
            );
        }
        self.last_active_ms = now_ms;
        assert!(self.prefill_in_flight.is_none());
        assert!(new_cursor <= prompt_len);
        Ok(events)
    }

    pub fn apply_decode_result(
        &mut self,
        result: DecodeBatchResult,
        now_ms: u64,
    ) -> Result<Vec<RequestEvent>, CoreError> {
        if !self.decode_in_flight {
            return Err(CoreError::InvalidState);
        }
        self.decode_in_flight = false;
        let mut events = Vec::new();
        self.finish_speculation(&result);
        for lane_res in result.lanes {
            self.apply_single_decode_lane(&lane_res, now_ms, &mut events)?;
        }
        self.last_active_ms = now_ms;
        assert!(!self.decode_in_flight);
        assert_eq!(self.last_active_ms, now_ms);
        Ok(events)
    }

    pub fn snapshot_invariants(&self) -> InvariantSnapshot {
        let budget = self.governor.snapshot();
        let kv_stats = self.kv_pool.stats();
        let gdn_stats = self.gdn_bank.stats();
        let ane_stats = self.ane_policy.stats();
        let (total_drafted_tokens, total_accepted_tokens) = self.speculator.total_stats();
        let active_lanes = self.active_lane_count();
        let queued_requests = u32::try_from(self.queue.len()).unwrap_or(u32::MAX);
        let pending_slot_copies = u32::try_from(self.pending_copies.len()).unwrap_or(u32::MAX);
        let expected_kv_refcount_sum = self.compute_expected_kv_refcount_sum();
        let spec_pos_consistent = self.check_spec_pos_consistent();
        let prefix_match_valid = self.check_prefix_matches_valid();
        let expected_kv_bytes = u64::from(kv_stats.pinned_pages + kv_stats.cached_pages)
            .saturating_mul(self.config.kv_page_bytes);
        let expected_state_bytes = u64::from(gdn_stats.active_slots + gdn_stats.checkpoint_slots)
            .saturating_mul(self.config.state_slot_bytes);
        assert!(active_lanes <= self.config.max_lanes);
        assert!(self.config.max_lanes <= MAX_BATCH_LANES);
        InvariantSnapshot {
            weight_phase: self.weight_phase,
            queued_requests,
            active_lanes,
            max_lanes: self.config.max_lanes,
            prefill_in_flight: self.prefill_in_flight.is_some(),
            decode_in_flight: self.decode_in_flight,
            pending_slot_copies,
            budget,
            kv_stats,
            gdn_stats,
            ane_stats,
            expected_kv_refcount_sum,
            total_submitted: self.total_submitted,
            total_completed: self.total_completed,
            total_aborted: self.total_aborted,
            total_prefill_tokens: self.total_prefill_tokens,
            total_decode_tokens: self.total_decode_tokens,
            total_drafted_tokens,
            total_accepted_tokens,
            total_prefix_hit_tokens: self.total_prefix_hit_tokens,
            total_prefix_prompt_tokens: self.total_prefix_prompt_tokens,
            total_queued_prefix_evictions: self.total_queued_prefix_evictions,
            total_preempted: self.total_preempted,
            spec_pos_consistent,
            prefix_match_valid,
            kv_budget_matches: budget.kv_bytes == expected_kv_bytes,
            state_budget_matches: budget.state_bytes == expected_state_bytes,
        }
    }

    fn retry_weight_op(&mut self, now_ms: u64) -> SchedulerAction {
        let waited = now_ms.saturating_sub(self.weight_op_issued_ms);
        if waited < WEIGHT_OP_RETRY_MS || self.canary.skip_weight_retry {
            return SchedulerAction::Idle;
        }
        self.weight_op_issued_ms = now_ms;
        if self.weight_phase == WeightPhase::Releasing {
            SchedulerAction::ReleaseWeights
        } else {
            SchedulerAction::RestoreWeights
        }
    }

    fn next_action_while_released(&mut self, now_ms: u64) -> SchedulerAction {
        assert_eq!(self.weight_phase, WeightPhase::Released);
        if !self.queue.is_empty() || self.active_lane_count() > 0 {
            self.weight_op_issued_ms = now_ms;
            self.weight_phase = WeightPhase::Restoring;
            assert_eq!(self.weight_phase, WeightPhase::Restoring);
            SchedulerAction::RestoreWeights
        } else {
            SchedulerAction::Idle
        }
    }

    fn check_idle_weight_release(&mut self, now_ms: u64) -> Option<SchedulerAction> {
        assert_eq!(self.weight_phase, WeightPhase::Loaded);
        let idle_elapsed =
            now_ms.saturating_sub(self.last_active_ms) >= self.config.idle_release_ms;
        if !idle_elapsed {
            return None;
        }
        let active = self.active_lane_count();
        let should_release = if self.canary.release_while_active {
            active > 0 || self.queue.is_empty()
        } else {
            active == 0 && self.queue.is_empty()
        };
        if !should_release {
            return None;
        }
        self.weight_op_issued_ms = now_ms;
        self.weight_phase = WeightPhase::Releasing;
        assert_eq!(self.weight_phase, WeightPhase::Releasing);
        Some(SchedulerAction::ReleaseWeights)
    }

    fn select_compute_action(&mut self, now_ms: u64) -> SchedulerAction {
        assert_eq!(self.weight_phase, WeightPhase::Loaded);
        assert!(self.active_lane_count() <= self.config.max_lanes);
        // Finishing short prefills first fills the decode batch, but a stream of them must not
        // keep running decodes waiting.
        let short_prefill_first = self.has_short_suffix_prefill()
            && (self.prefills_since_decode < self.config.max_lanes || self.canary.starve_decode);
        if self.prefer_decode_next
            && !short_prefill_first
            && let Some(action) = self.try_decode_action(now_ms)
        {
            return action;
        }
        if let Some(action) = self.try_prefill_action(now_ms) {
            return action;
        }
        self.try_decode_action(now_ms)
            .unwrap_or(SchedulerAction::Idle)
    }

    fn try_decode_action(&mut self, now_ms: u64) -> Option<SchedulerAction> {
        if !self.has_decoding_lane() {
            return None;
        }
        let plan = self.build_decode_batch_plan(now_ms)?;
        self.prefer_decode_next = false;
        self.prefills_since_decode = 0;
        self.decode_in_flight = true;
        self.last_active_ms = now_ms;
        Some(SchedulerAction::RunDecodeBatch(plan))
    }

    /// Runs the preferred prefill, or the oldest one when the preferred lane cannot get KV pages:
    /// the oldest request is the one that may preempt others, so it always progresses.
    fn try_prefill_action(&mut self, now_ms: u64) -> Option<SchedulerAction> {
        let preferred = self.find_prefilling_lane()?;
        let oldest = self.oldest_prefilling_lane()?;
        for lane_idx in [preferred, oldest] {
            if self.advance_lane_from_cache(lane_idx, now_ms)
                && let Some(copy_op) = self.pending_copies.pop_front()
            {
                self.last_active_ms = now_ms;
                return Some(SchedulerAction::CopyStateSlot {
                    src_slot: copy_op.src_slot,
                    dst_slot: copy_op.dst_slot,
                });
            }
            if let Some(plan) = self.build_prefill_plan(lane_idx, now_ms) {
                self.record_prefill_turn(plan.request_id);
                self.prefer_decode_next = true;
                self.prefill_in_flight = Some(plan.request_id);
                self.last_active_ms = now_ms;
                return Some(SchedulerAction::RunPrefill(plan));
            }
        }
        None
    }

    fn record_prefill_turn(&mut self, request_id: RequestId) {
        self.prefills_since_decode = if self.has_decoding_lane() {
            self.prefills_since_decode.saturating_add(1)
        } else {
            0
        };
        for lane in self.lanes.iter_mut().flatten() {
            if lane.request_id == request_id {
                lane.bypassed = 0;
            } else if lane.request_id < request_id
                && matches!(lane.phase, RequestPhase::Prefilling { .. })
            {
                lane.bypassed = lane.bypassed.saturating_add(1);
            }
        }
    }

    fn admit_queued(&mut self, now_ms: u64) {
        assert_eq!(self.weight_phase, WeightPhase::Loaded);
        while let Some(free_idx) = self.lanes.iter().position(Option::is_none) {
            if self.queue.is_empty() || (!self.admission_recheck && self.active_lane_count() > 0) {
                break;
            }
            let Some(queue_idx) = self.select_queued_index() else {
                self.admission_recheck = false;
                break;
            };
            if !self.try_admit_queued(queue_idx, free_idx, now_ms) {
                break;
            }
            for overtaken in self.queue.iter_mut().take(queue_idx) {
                overtaken.bypassed = overtaken.bypassed.saturating_add(1);
            }
        }
        assert!(self.active_lane_count() <= self.config.max_lanes);
    }

    /// Picks the queued request to admit next, or none while KV pages for it are not in sight.
    fn select_queued_index(&self) -> Option<usize> {
        let overdue = self
            .queue
            .iter()
            .position(|queued| queued.bypassed >= MAX_REQUEST_BYPASS && !self.canary.unfair_queue);
        if let Some(idx) = overdue {
            return self.admission_fits(idx).then_some(idx);
        }
        let free_lanes = self.lanes.iter().filter(|lane| lane.is_none()).count();
        let preferred = if self.queue.len() > free_lanes {
            self.select_short_suffix_queued_index().unwrap_or(0)
        } else {
            0
        };
        if self.admission_fits(preferred) {
            return Some(preferred);
        }
        let scan_len = self.queue.len().min(QUEUE_SHORT_SUFFIX_SCAN_LIMIT);
        (0..scan_len).find(|idx| *idx != preferred && self.admission_fits(*idx))
    }

    /// Whether the prompt fits next to the prefills already admitted, leaving each running lane a
    /// page to grow into. Admitting more only makes lanes preempt each other.
    fn admission_fits(&self, queue_idx: usize) -> bool {
        let running = self.active_lane_count();
        let Some(queued) = self.queue.get(queue_idx) else {
            return false;
        };
        if running == 0 {
            return true;
        }
        let full_pages = |prompt: &[u32]| {
            let len = u32::try_from(prompt.len()).unwrap_or(u32::MAX);
            self.config.pages_for_tokens(len.saturating_add(1))
        };
        let already_pinned = self
            .find_best_prefix(&queued.req.prompt_tokens)
            .map_or(0, |best| {
                let pages = best.pages.iter();
                pages
                    .filter(|page| !self.kv_pool.is_unreferenced(**page))
                    .count()
            });
        let already_pinned = u32::try_from(already_pinned).unwrap_or(0);
        let mut needed = full_pages(&queued.req.prompt_tokens)
            .saturating_sub(already_pinned)
            .saturating_add(running);
        for lane in self.lanes.iter().flatten() {
            if matches!(lane.phase, RequestPhase::Prefilling { .. }) {
                let held = u32::try_from(lane.kv_pages.len()).unwrap_or(u32::MAX);
                needed =
                    needed.saturating_add(full_pages(&lane.prompt_tokens).saturating_sub(held));
            }
        }
        needed <= self.obtainable_kv_pages()
    }

    /// KV pages that are free or can be freed without preempting a lane, within the budget.
    fn obtainable_kv_pages(&self) -> u32 {
        let kv = self.kv_pool.stats();
        let checkpoints = u64::from(self.gdn_bank.stats().checkpoint_slots);
        let spare_bytes = self
            .governor
            .available_bytes()
            .saturating_add(checkpoints.saturating_mul(self.config.state_slot_bytes))
            .saturating_sub(self.config.state_slot_bytes);
        let budget_pages =
            u32::try_from(spare_bytes / self.config.kv_page_bytes).unwrap_or(u32::MAX);
        kv.free_pages
            .min(budget_pages)
            .saturating_add(kv.cached_pages)
    }

    fn select_short_suffix_queued_index(&self) -> Option<usize> {
        assert!(!self.queue.is_empty());
        let scan_len = self.queue.len().min(QUEUE_SHORT_SUFFIX_SCAN_LIMIT);
        let mut best: Option<(u32, usize)> = None;
        for idx in 0..scan_len {
            let prompt = &self.queue[idx].req.prompt_tokens;
            let prompt_len = u32::try_from(prompt.len()).unwrap_or(u32::MAX);
            let matched = self.cached_prefix_tokens(prompt);
            let remaining = prompt_len.saturating_sub(matched);
            if remaining <= SHORT_SUFFIX_PREFILL_TOKENS {
                let is_better = match best {
                    None => true,
                    Some((best_rem, _)) => remaining < best_rem,
                };
                if is_better {
                    best = Some((remaining, idx));
                }
            }
        }
        if let Some((_, idx)) = best {
            assert!(idx < self.queue.len());
        }
        best.map(|(_, idx)| idx)
    }

    fn cached_prefix_tokens(&self, prompt_tokens: &[u32]) -> u32 {
        assert!(!prompt_tokens.is_empty());
        self.find_best_prefix(prompt_tokens)
            .map_or(0, |best| best.tokens)
    }

    /// Finds the deepest checkpoint whose KV pages are also resident, leaving at least one token to
    /// prefill. Hashes the prompt once: FNV-1a over a longer prefix continues the shorter one.
    fn find_best_prefix(&self, prompt_tokens: &[u32]) -> Option<PrefixMatch> {
        let page_tokens = usize::try_from(KV_PAGE_TOKENS).unwrap_or(32);
        let matched = self.kv_pool.match_prefix(prompt_tokens);
        let max_blocks = prompt_tokens.len().saturating_sub(1) / page_tokens;
        let blocks = matched.page_ids.len().min(max_blocks);
        let mut prefix_hash = FNV1A_OFFSET_BASIS;
        let mut token_len: u32 = 0;
        let mut best: Option<(u32, SlotId)> = None;
        for chunk in prompt_tokens.chunks_exact(page_tokens).take(blocks) {
            prefix_hash = fnv1a_u32_slice(prefix_hash, chunk);
            token_len = token_len.saturating_add(KV_PAGE_TOKENS);
            if let Some(slot) = self.gdn_bank.find_checkpoint(prefix_hash, token_len) {
                best = Some((token_len, slot));
            }
        }
        let (tokens, slot) = best?;
        let page_count = usize::try_from(tokens / KV_PAGE_TOKENS).ok()?;
        assert!(usize::try_from(tokens).unwrap_or(usize::MAX) < prompt_tokens.len());
        Some(PrefixMatch {
            pages: matched.page_ids[..page_count].to_vec(),
            tokens,
            slot,
        })
    }

    fn try_admit_queued(&mut self, queue_idx: usize, lane_idx: usize, now_ms: u64) -> bool {
        assert!(self.lanes[lane_idx].is_none());
        let Some(queued) = self.queue.get(queue_idx).cloned() else {
            return false;
        };
        let claimed = self.claim_cached_prefix(&queued.req.prompt_tokens, now_ms);
        let Some((slot_id, claimed)) = self.alloc_admission_slot(claimed, now_ms) else {
            return false;
        };
        let (matched_pages, matched_tokens) = (claimed.pages, claimed.tokens);
        let _ = self.queue.remove(queue_idx);
        self.queue_demand = None;
        self.spill_checked = 0;
        let Ok(lane_id_raw) = u32::try_from(lane_idx) else {
            let _ = self.free_state_slot_governed(slot_id, now_ms);
            return false;
        };
        let prompt_len_u64 = u64::try_from(queued.req.prompt_tokens.len()).unwrap_or(0);
        // A resumed request was counted when it was first admitted.
        if queued.resumed_after.is_none() {
            self.total_prefix_prompt_tokens = self
                .total_prefix_prompt_tokens
                .saturating_add(prompt_len_u64);
            self.total_prefix_hit_tokens = self
                .total_prefix_hit_tokens
                .saturating_add(u64::from(matched_tokens));
        }
        assert!(self.total_prefix_hit_tokens <= self.total_prefix_prompt_tokens);
        if let Some(src_slot) = claimed.slot
            && let Ok(copy_op) = self.gdn_bank.copy_plan(src_slot, slot_id)
        {
            self.pending_copies.push_back(copy_op);
        }
        let mut suffix_cache = SuffixCache::new(DEFAULT_SUFFIX_CAPACITY);
        // SuffixCache compacts by dropping half its capacity whenever full; ingesting only the
        // surviving post-compaction tail yields identical retained tokens without repeated rebuilds.
        let suffix_cap = usize::try_from(DEFAULT_SUFFIX_CAPACITY).unwrap_or(4096);
        let suffix_slice = if queued.req.prompt_tokens.len() > suffix_cap {
            let half = (suffix_cap / 2).max(1);
            let drops = (queued.req.prompt_tokens.len() - suffix_cap - 1) / half + 1;
            &queued.req.prompt_tokens[drops * half..]
        } else {
            &queued.req.prompt_tokens
        };
        suffix_cache.ingest(suffix_slice);
        self.speculator.register_lane(queued.id);
        let phase = RequestPhase::Prefilling {
            prompt_cursor: matched_tokens,
        };
        let matched_prefix_pages = u32::try_from(matched_pages.len()).unwrap_or(0);
        let history = queued.req.prompt_tokens.clone();
        let prefix_hints = normalize_prefix_hints(
            &queued.req.prefix_hints,
            u32::try_from(queued.req.prompt_tokens.len()).unwrap_or(u32::MAX),
        );
        let lane = ActiveLane {
            request_id: queued.id,
            lane_id: LaneId(lane_id_raw),
            slot_id,
            phase,
            prompt_tokens: queued.req.prompt_tokens,
            history,
            max_tokens: queued.req.max_tokens,
            sampling: queued.req.sampling,
            stop_tokens: queued.req.stop_tokens,
            kv_pages: matched_pages,
            matched_prefix_pages,
            prefix_hints,
            kv_pos: matched_tokens,
            in_flight_chunk_len: 0,
            in_flight_inline_cp: None,
            bypassed: 0,
            resumed_after: queued.resumed_after,
            decode_cp_key: None,
            prefill_cp_key: None,
            last_prefix_check_epoch: self.checkpoint_epoch,
            running_prefix_hash: FNV1A_OFFSET_BASIS,
            running_hashed_len: 0,
            radix_node: 0,
            radix_blocks: 0,
            suffix_cache,
            reasoning: queued.reasoning,
        };
        let _ = self.phases.insert(queued.id, phase);
        self.lanes[lane_idx] = Some(lane);
        assert!(self.lanes[lane_idx].is_some());
        true
    }

    /// Looks up and pins the best cached prefix, so making room for the lane cannot evict it.
    fn claim_cached_prefix(&mut self, prompt_tokens: &[u32], now_ms: u64) -> ClaimedPrefix {
        assert!(!prompt_tokens.is_empty());
        let Some(best) = self.find_best_prefix(prompt_tokens) else {
            return self.claim_corrupt_prefix(prompt_tokens);
        };
        let _ = self.gdn_bank.touch_checkpoint(best.slot, now_ms);
        for page_id in &best.pages {
            let _ = self.kv_pool.retain_page(*page_id);
        }
        ClaimedPrefix {
            pages: best.pages,
            tokens: best.tokens,
            slot: Some(best.slot),
        }
    }

    fn claim_corrupt_prefix(&mut self, prompt_tokens: &[u32]) -> ClaimedPrefix {
        let page_tokens = usize::try_from(KV_PAGE_TOKENS).unwrap_or(32);
        if !self.canary.corrupt_prefix_match || prompt_tokens.len() <= page_tokens {
            return ClaimedPrefix::default();
        }
        let matched = self.kv_pool.match_prefix(prompt_tokens);
        let Some(&corrupt_page) = matched.page_ids.first() else {
            return ClaimedPrefix::default();
        };
        let _ = self.kv_pool.retain_page(corrupt_page);
        ClaimedPrefix {
            pages: vec![corrupt_page],
            tokens: KV_PAGE_TOKENS,
            slot: None,
        }
    }

    /// Allocates a lane's GDN slot. The claimed checkpoint is given up only when evicting it is the
    /// one way to admit the request at all.
    fn alloc_admission_slot(
        &mut self,
        claimed: ClaimedPrefix,
        now_ms: u64,
    ) -> Option<(SlotId, ClaimedPrefix)> {
        self.admitting_checkpoint = claimed.slot;
        let first_try = self.alloc_state_slot_governed(now_ms, Eviction::AllowQueued);
        self.admitting_checkpoint = None;
        if let Ok(slot_id) = first_try {
            return Some((slot_id, claimed));
        }
        for page_id in claimed.pages.iter().rev() {
            let _ = self.release_kv_page_governed(*page_id, now_ms);
        }
        let slot_id = self
            .alloc_state_slot_governed(now_ms, Eviction::AllowQueued)
            .ok()?;
        Some((slot_id, ClaimedPrefix::default()))
    }

    /// Moves a prefilling lane forward when a deeper prefix of its prompt has been cached since it
    /// was admitted, for example by another lane working through the same system prompt.
    fn advance_lane_from_cache(&mut self, lane_idx: usize, now_ms: u64) -> bool {
        let Some(lane) = self.lanes[lane_idx].as_ref() else {
            return false;
        };
        let RequestPhase::Prefilling { prompt_cursor } = lane.phase else {
            return false;
        };
        if lane.last_prefix_check_epoch == self.checkpoint_epoch {
            return false;
        }
        let (request_id, lane_slot, first_run) =
            (lane.request_id, lane.slot_id, lane.resumed_after.is_none());
        let best = self.find_best_prefix(&lane.prompt_tokens);
        if let Some(lane_mut) = self.lanes[lane_idx].as_mut() {
            lane_mut.last_prefix_check_epoch = self.checkpoint_epoch;
        }
        let Some(best) = best else {
            return false;
        };
        if best.tokens <= prompt_cursor || self.canary.skip_prefix_rematch {
            return false;
        }
        let Ok(copy_op) = self.gdn_bank.copy_plan(best.slot, lane_slot) else {
            return false;
        };
        let _ = self.gdn_bank.touch_checkpoint(best.slot, now_ms);
        for page_id in &best.pages {
            let _ = self.kv_pool.retain_page(*page_id);
        }
        let phase = RequestPhase::Prefilling {
            prompt_cursor: best.tokens,
        };
        let mut replaced = Vec::new();
        if let Some(lane) = self.lanes[lane_idx].as_mut() {
            lane.matched_prefix_pages = u32::try_from(best.pages.len()).unwrap_or(0);
            replaced = std::mem::replace(&mut lane.kv_pages, best.pages);
            lane.kv_pos = best.tokens;
            lane.phase = phase;
            lane.radix_node = 0;
            lane.radix_blocks = 0;
        }
        for page_id in replaced.iter().rev() {
            let _ = self.release_kv_page_governed(*page_id, now_ms);
        }
        let _ = self.phases.insert(request_id, phase);
        self.pending_copies.push_back(copy_op);
        if first_run {
            self.total_prefix_hit_tokens = self
                .total_prefix_hit_tokens
                .saturating_add(u64::from(best.tokens - prompt_cursor));
        }
        assert!(self.total_prefix_hit_tokens <= self.total_prefix_prompt_tokens);
        true
    }

    /// Swaps pages this lane computed for blocks another request already cached. Without it the
    /// lane's own blocks hang off no cached parent, so nothing past them could ever be reused.
    fn adopt_cached_pages(&mut self, lane_idx: usize, token_len: u32, now_ms: u64) {
        let Some(lane) = self.lanes[lane_idx].as_ref() else {
            return;
        };
        let len = usize::try_from(token_len).unwrap_or(usize::MAX);
        if self.canary.skip_page_adoption || len > lane.history.len() {
            return;
        }
        let (first_block, matched) = self.kv_pool.match_prefix_from(
            &lane.history[..len],
            &lane.kv_pages,
            lane.radix_blocks,
            lane.radix_node,
        );
        if matched.is_empty() {
            return;
        }
        let end_block = first_block.saturating_add(matched.len());
        assert!(end_block <= lane.kv_pages.len());
        let own_slice: Vec<PageId> = lane.kv_pages[first_block..end_block].to_vec();
        let mut swapped = false;
        for (offset, (cached, own)) in matched.into_iter().zip(own_slice).enumerate() {
            let idx = first_block.saturating_add(offset);
            if own == cached || self.kv_pool.retain_page(cached).is_err() {
                continue;
            }
            swapped = true;
            if let Some(lane) = self.lanes[lane_idx].as_mut() {
                lane.kv_pages[idx] = cached;
            }
            let _ = self.release_kv_page_governed(own, now_ms);
        }
        if swapped
            && first_block == 0
            && let Some(lane) = self.lanes[lane_idx].as_mut()
        {
            lane.radix_node = 0;
            lane.radix_blocks = 0;
        }
    }

    fn build_prefill_plan(&mut self, lane_idx: usize, now_ms: u64) -> Option<PrefillPlan> {
        let (start_pos, end_pos, prompt_len, inline_cp_pos) = {
            let lane = self.lanes[lane_idx].as_ref()?;
            let RequestPhase::Prefilling { prompt_cursor } = lane.phase else {
                return None;
            };
            let prompt_len = u32::try_from(lane.prompt_tokens.len()).unwrap_or(u32::MAX);
            let (end_pos, inline_cp_pos) =
                self.compute_prefill_end_pos(lane, prompt_cursor, prompt_len);
            (prompt_cursor, end_pos, prompt_len, inline_cp_pos)
        };
        let needed_pages = self.config.pages_for_tokens(end_pos);
        if self
            .ensure_pages_or_preempt(lane_idx, needed_pages, now_ms)
            .is_err()
        {
            return None;
        }
        let chunk_len = end_pos - start_pos;
        assert!(chunk_len > 0);
        let inline_checkpoint = inline_cp_pos
            .and_then(|cp_pos| self.reserve_inline_checkpoint(lane_idx, start_pos, cp_pos, now_ms));
        let use_ane = if inline_checkpoint.is_some() {
            false
        } else {
            self.ane_policy.should_use_ane(chunk_len, now_ms)
        };
        let lane = self.lanes[lane_idx].as_mut()?;
        lane.in_flight_chunk_len = chunk_len;
        let start_u = usize::try_from(start_pos).unwrap_or(0);
        let end_u = usize::try_from(end_pos).unwrap_or(0);
        let prev_token_1 = if start_u >= 1 {
            lane.prompt_tokens[start_u - 1]
        } else {
            0
        };
        let prev_token_2 = if start_u >= 2 {
            lane.prompt_tokens[start_u - 2]
        } else {
            0
        };
        assert!(end_pos <= prompt_len);
        Some(PrefillPlan {
            request_id: lane.request_id,
            lane_id: lane.lane_id,
            slot_id: lane.slot_id,
            start_pos,
            tokens: lane.prompt_tokens[start_u..end_u].to_vec(),
            kv_pages: lane.kv_pages.clone(),
            use_ane,
            want_logits: end_pos == prompt_len,
            reset_state: start_pos == 0 && !self.canary.skip_slot_reset,
            prev_token_1,
            prev_token_2,
            sampling: lane.sampling,
            inline_checkpoint,
        })
    }

    fn reserve_inline_checkpoint(
        &mut self,
        lane_idx: usize,
        start_pos: u32,
        cp_pos: u32,
        now_ms: u64,
    ) -> Option<InlineCheckpoint> {
        if cp_pos <= start_pos
            || cp_pos < KV_PAGE_TOKENS
            || !cp_pos.is_multiple_of(KV_PAGE_TOKENS)
            || !self.can_save_checkpoint()
        {
            return None;
        }
        let (prefix_hash, previous) = {
            let lane = self.lanes[lane_idx].as_ref()?;
            let cp_u = usize::try_from(cp_pos).ok()?;
            let hash = fnv1a_u32_slice(FNV1A_OFFSET_BASIS, &lane.prompt_tokens[..cp_u]);
            (hash, lane.prefill_cp_key)
        };
        if let Some(existing) = self.gdn_bank.find_checkpoint(prefix_hash, cp_pos) {
            let _ = self.gdn_bank.touch_checkpoint(existing, now_ms);
            return None;
        }
        if self.state_slot_needs_eviction() {
            self.retire_own_checkpoint(previous, now_ms);
        }
        let cp_slot = self
            .alloc_state_slot_governed(now_ms, Eviction::SpareQueued)
            .ok()?;
        if self
            .gdn_bank
            .save_checkpoint(cp_slot, prefix_hash, cp_pos, now_ms)
            .is_err()
        {
            let _ = self.free_state_slot_governed(cp_slot, now_ms);
            return None;
        }
        if let Some(lane) = self.lanes[lane_idx].as_mut() {
            lane.in_flight_inline_cp = Some((cp_slot, prefix_hash, cp_pos));
        }
        Some(InlineCheckpoint {
            slot_id: cp_slot,
            token_offset: cp_pos - start_pos,
        })
    }

    fn build_decode_batch_plan(&mut self, now_ms: u64) -> Option<DecodeBatchPlan> {
        let by_age = self.lanes_by_age();
        let decoding_count = u32::try_from(
            by_age
                .iter()
                .filter(|&&idx| {
                    self.lanes[idx].as_ref().is_some_and(|lane| {
                        matches!(lane.phase, RequestPhase::Decoding { generated } if generated < lane.max_tokens)
                    })
                })
                .count(),
        )
        .unwrap_or(0);
        if decoding_count == 0 {
            return None;
        }
        let mut drafts = self.plan_drafts(&by_age, decoding_count);
        let mut decode_lanes = Vec::new();
        // Oldest first: it may preempt a younger lane, which must not be in the batch by then.
        for lane_idx in by_age {
            let is_decoding = self.lanes[lane_idx].as_ref().is_some_and(|lane| {
                matches!(lane.phase, RequestPhase::Decoding { generated } if generated < lane.max_tokens)
            });
            if !is_decoding {
                continue;
            }
            let draft = drafts.remove(&lane_idx).unwrap_or(NO_DRAFT);
            if let Some(plan) = self.build_single_decode_lane(lane_idx, draft, now_ms) {
                decode_lanes.push(plan);
            }
        }
        assert!(decode_lanes.len() <= usize::try_from(self.config.max_lanes).unwrap_or(8));
        if decode_lanes.is_empty() {
            return None;
        }
        decode_lanes.sort_by_key(|plan| plan.lane_id);
        Some(DecodeBatchPlan {
            lanes: decode_lanes,
        })
    }

    /// What the lanes of the next step propose, by lane index. Steps with many lanes propose nothing.
    fn plan_drafts(&mut self, lanes: &[usize], decoding: u32) -> BTreeMap<usize, DraftPlan> {
        if usize::try_from(decoding).unwrap_or(usize::MAX) > MAX_SPEC_LANES {
            return BTreeMap::new();
        }
        let mut planned = Vec::new();
        let mut views = Vec::new();
        for &lane_idx in lanes {
            let Some(lane) = self.lanes[lane_idx].as_ref() else {
                continue;
            };
            let RequestPhase::Decoding { generated } = lane.phase else {
                continue;
            };
            let remaining = lane.max_tokens.saturating_sub(generated);
            if remaining > 0 {
                planned.push(lane_idx);
                views.push(LaneView {
                    req_id: lane.request_id,
                    cache: &lane.suffix_cache,
                    history: &lane.history,
                    most: remaining - 1,
                });
            }
        }
        let plans = self.speculator.plan_step(&views);
        planned.into_iter().zip(plans).collect()
    }

    fn lanes_by_age(&self) -> Vec<usize> {
        let mut order: Vec<(RequestId, usize)> = self
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(idx, lane)| lane.as_ref().map(|lane| (lane.request_id, idx)))
            .collect();
        order.sort_unstable();
        order.into_iter().map(|(_, idx)| idx).collect()
    }

    /// Gives a lane its KV pages. The oldest request may take them from the youngest, so when the
    /// pool is full someone always finishes; every other lane waits its turn.
    fn ensure_pages_or_preempt(
        &mut self,
        lane_idx: usize,
        needed_pages: u32,
        now_ms: u64,
    ) -> Result<(), CoreError> {
        loop {
            let result =
                self.ensure_lane_kv_pages(lane_idx, needed_pages, Eviction::AllowQueued, now_ms);
            let by_age = self.lanes_by_age();
            let victim = by_age.last().copied().filter(|victim| *victim != lane_idx);
            let (Err(err), Some(victim)) = (result, victim) else {
                return result;
            };
            if by_age.first() != Some(&lane_idx) || self.canary.skip_preemption {
                return Err(err);
            }
            self.preempt_lane(victim, now_ms)?;
        }
    }

    /// Returns a lane to the queue with everything it has generated so far. Resuming prefills that
    /// history and samples the next token, so the client sees one uninterrupted stream.
    fn preempt_lane(&mut self, lane_idx: usize, now_ms: u64) -> Result<(), CoreError> {
        let Some(lane) = self.lanes[lane_idx].take() else {
            return Err(CoreError::UnknownRequest);
        };
        self.cancel_pending_copies_for_slot(lane.slot_id, now_ms);
        self.release_lane_resources(&lane, now_ms)?;
        let generated = match lane.phase {
            RequestPhase::Decoding { generated } => generated,
            _ => lane.resumed_after.unwrap_or(0),
        };
        let queued = QueuedRequest {
            id: lane.request_id,
            req: SubmitRequest {
                prompt_tokens: lane.history,
                max_tokens: lane.max_tokens,
                sampling: lane.sampling,
                stop_tokens: lane.stop_tokens,
                prefix_hints: lane.prefix_hints,
                reasoning: None,
            },
            bypassed: 0,
            resumed_after: Some(generated),
            reasoning: lane.reasoning,
        };
        let at = self.queue.partition_point(|other| other.id < queued.id);
        let _ = self.phases.insert(queued.id, RequestPhase::Queued);
        self.queue.insert(at, queued);
        self.queue_demand = None;
        self.total_preempted = self.total_preempted.saturating_add(1);
        Ok(())
    }

    /// Writes the wrap-up into the stream and resumes the request from there, the way a preempted
    /// one resumes: the model reads its own reasoning, now closed, and goes on to the reply.
    fn close_reasoning(
        &mut self,
        lane_idx: usize,
        now_ms: u64,
        events: &mut Vec<RequestEvent>,
    ) -> Result<bool, CoreError> {
        let Some(lane) = self.lanes[lane_idx].as_mut() else {
            return Err(CoreError::UnknownRequest);
        };
        let RequestPhase::Decoding { generated } = lane.phase else {
            return Err(CoreError::InvalidState);
        };
        let Some(guard) = lane.reasoning.as_mut() else {
            return Ok(false);
        };
        let Some(cause) = guard.stop() else {
            return Ok(false);
        };
        let wrap_up = guard.wrap_up().to_vec();
        let written = u32::try_from(wrap_up.len()).unwrap_or(u32::MAX);
        // Without room for a reply after it, the wrap-up would only replace reasoning.
        if generated.saturating_add(written) >= lane.max_tokens {
            return Ok(false);
        }
        for (token, generated_index) in wrap_up.into_iter().zip(generated..) {
            guard.observe(token);
            lane.history.push(token);
            events.push(RequestEvent::Token {
                request_id: lane.request_id,
                token,
                generated_index,
            });
        }
        assert!(guard.stop().is_none());
        lane.phase = RequestPhase::Decoding {
            generated: generated + written,
        };
        events.push(RequestEvent::ReasoningClosed {
            request_id: lane.request_id,
            cause,
        });
        self.total_decode_tokens = self.total_decode_tokens.saturating_add(u64::from(written));
        self.preempt_lane(lane_idx, now_ms)?;
        Ok(true)
    }

    fn build_single_decode_lane(
        &mut self,
        lane_idx: usize,
        mut draft: DraftPlan,
        now_ms: u64,
    ) -> Option<DecodeLanePlan> {
        let (pos, remaining) = {
            let lane = self.lanes[lane_idx].as_ref()?;
            let RequestPhase::Decoding { generated } = lane.phase else {
                return None;
            };
            let remaining = lane.max_tokens.saturating_sub(generated);
            (lane.kv_pos, remaining)
        };
        if remaining == 0 {
            return None;
        }
        let spec_end = pos.saturating_add(1).saturating_add(draft.most());
        let needed_pages = self.config.pages_for_tokens(spec_end);
        if self
            .ensure_lane_kv_pages(lane_idx, needed_pages, Eviction::SpareQueued, now_ms)
            .is_err()
        {
            draft = NO_DRAFT;
            let base_pages = self.config.pages_for_tokens(pos.saturating_add(1));
            if self
                .ensure_pages_or_preempt(lane_idx, base_pages, now_ms)
                .is_err()
            {
                return None;
            }
        }
        let lane = self.lanes[lane_idx].as_ref()?;
        let hist_len = lane.history.len();
        assert!(hist_len >= 1);
        let anchor_token = lane.history[hist_len - 1];
        let prev_token_1 = if hist_len >= 2 {
            lane.history[hist_len - 2]
        } else {
            0
        };
        let prev_token_2 = if hist_len >= 3 {
            lane.history[hist_len - 3]
        } else {
            0
        };
        assert!(draft.horizon <= remaining);
        Some(DecodeLanePlan {
            request_id: lane.request_id,
            lane_id: lane.lane_id,
            slot_id: lane.slot_id,
            pos,
            anchor_token,
            draft_strategy: draft.strategy,
            draft_tokens: draft.draft_tokens,
            draft_horizon: draft.horizon,
            prev_token_1,
            prev_token_2,
            kv_pages: lane.kv_pages.clone(),
            sampling: lane.sampling,
        })
    }

    /// The tokens that each lane of a planned step verifies, now that the drafter ran for the lanes that asked for it:
    /// `lattices` holds its candidates by lane.
    pub fn choose_drafts(
        &mut self,
        batch: &DecodeBatchPlan,
        lattices: &[Option<DraftLattice>],
    ) -> Vec<Vec<u32>> {
        assert_eq!(batch.lanes.len(), lattices.len());
        if lattices.iter().all(Option::is_none) {
            let copies = batch.lanes.iter();
            return copies.map(|plan| plan.draft_tokens.clone()).collect();
        }
        let stops: Vec<Vec<u32>> = batch
            .lanes
            .iter()
            .map(|plan| {
                let lane = self
                    .find_lane_index(plan.request_id)
                    .and_then(|at| self.lanes[at].as_ref());
                let mut stops = lane.map_or_else(Vec::new, |lane| lane.stop_tokens.clone());
                stops.push(self.config.eos_token_id);
                stops
            })
            .collect();
        let drafts: Vec<LaneDraft<'_>> = batch
            .lanes
            .iter()
            .zip(lattices)
            .zip(&stops)
            .map(|((plan, lattice), stops)| LaneDraft {
                req_id: plan.request_id,
                lattice: lattice.as_ref(),
                pos: plan.pos,
                most: match plan.draft_strategy {
                    DraftStrategy::DFlash2 { horizon } => horizon,
                    _ => plan.draft_horizon,
                },
                stops,
            })
            .collect();
        self.speculator.choose_step(&drafts)
    }

    fn finish_speculation(&mut self, result: &DecodeBatchResult) {
        let lanes = result.lanes.iter();
        let steps: Vec<LaneStep> = lanes
            .map(|lane| LaneStep {
                req_id: lane.request_id,
                proposals: lane.draft_len,
                tokens: u32::try_from(lane.emitted_tokens.len()).unwrap_or(u32::MAX),
            })
            .collect();
        let pos = steps.iter().filter_map(|s| self.request_kv_pos(s.req_id));
        let pos = pos.max().unwrap_or(0);
        self.speculator
            .finish_step(&steps, pos, millis(result.gpu_us));
    }

    fn record_ane_outcome(&mut self, result: PrefillResult, now_ms: u64) {
        assert!(self.prefill_in_flight.is_none());
        if result.ane_faulted {
            self.ane_policy.record_fault(now_ms);
        } else if result.ane_used {
            self.ane_policy.record_success(result.ane_us);
        } else if !self.canary.leak_ane_probe {
            self.ane_policy.record_unused();
        }
        if result.ane_faulted {
            assert!(self.ane_policy.stats().total_faults > 0);
        } else if result.ane_used {
            assert!(self.ane_policy.stats().total_successes > 0);
        }
    }

    fn advance_prefill_lane(
        &mut self,
        lane_idx: usize,
        result: PrefillResult,
        now_ms: u64,
        events: &mut Vec<RequestEvent>,
    ) -> Result<(u32, u32, Option<FinishReason>), CoreError> {
        let (req_id, new_cursor, prompt_len, slot_id, inline_cp) = {
            let Some(lane) = self.lanes[lane_idx].as_mut() else {
                return Err(CoreError::UnknownRequest);
            };
            let RequestPhase::Prefilling { prompt_cursor } = lane.phase else {
                return Err(CoreError::InvalidState);
            };
            let chunk = lane.in_flight_chunk_len;
            lane.in_flight_chunk_len = 0;
            let inline_cp = lane.in_flight_inline_cp.take();
            let next_cursor = prompt_cursor.saturating_add(chunk);
            let prompt_len = u32::try_from(lane.prompt_tokens.len()).unwrap_or(u32::MAX);
            assert!(next_cursor <= prompt_len);
            lane.kv_pos = next_cursor;
            self.total_prefill_tokens = self.total_prefill_tokens.saturating_add(u64::from(chunk));
            (
                lane.request_id,
                next_cursor,
                prompt_len,
                lane.slot_id,
                inline_cp,
            )
        };
        self.adopt_cached_pages(lane_idx, new_cursor, now_ms);
        if let Some(lane) = self.lanes[lane_idx].as_mut() {
            let next_u = usize::try_from(new_cursor).unwrap_or(0);
            let prev_blocks = lane.radix_blocks;
            let (node, blocks) = self.kv_pool.register_prefix_from(
                &lane.prompt_tokens[..next_u],
                &lane.kv_pages,
                lane.radix_blocks,
                lane.radix_node,
                now_ms,
            )?;
            lane.radix_node = node;
            lane.radix_blocks = blocks;
            if blocks > prev_blocks {
                self.checkpoint_epoch = self.checkpoint_epoch.saturating_add(1);
                lane.last_prefix_check_epoch = self.checkpoint_epoch;
            }
        }
        if let Some((cp_slot, cp_hash, cp_pos)) = inline_cp {
            self.admission_recheck = true;
            self.checkpoint_epoch = self.checkpoint_epoch.saturating_add(1);
            if let Some(lane) = self.lanes[lane_idx].as_mut() {
                let durable = lane.prefix_hints.contains(&cp_pos);
                lane.prefill_cp_key = (!durable).then_some((cp_hash, cp_pos));
            }
            self.queue_ssd_save(lane_idx, cp_hash, cp_slot, cp_pos);
        }
        if new_cursor < prompt_len {
            self.maybe_save_prefix_checkpoint(lane_idx, slot_id, new_cursor, now_ms);
            if let Some(lane) = self.lanes[lane_idx].as_mut() {
                lane.phase = RequestPhase::Prefilling {
                    prompt_cursor: new_cursor,
                };
            }
            return Ok((new_cursor, prompt_len, None));
        }
        let finish_reason =
            self.commit_prefill_first_token(lane_idx, req_id, result.next_token, events)?;
        if finish_reason.is_none() {
            self.maybe_save_prefix_checkpoint(lane_idx, slot_id, new_cursor, now_ms);
        }
        assert_eq!(new_cursor, prompt_len);
        Ok((new_cursor, prompt_len, finish_reason))
    }

    fn commit_prefill_first_token(
        &mut self,
        lane_idx: usize,
        req_id: RequestId,
        next_token: u32,
        events: &mut Vec<RequestEvent>,
    ) -> Result<Option<FinishReason>, CoreError> {
        let Some(lane) = self.lanes[lane_idx].as_mut() else {
            return Err(CoreError::UnknownRequest);
        };
        lane.history.push(next_token);
        lane.suffix_cache.push_token(next_token);
        if let Some(guard) = lane.reasoning.as_mut() {
            guard.observe(next_token);
        }
        let already_sent = lane.resumed_after.unwrap_or(0);
        let generated = already_sent.saturating_add(1);
        lane.phase = RequestPhase::Decoding { generated };
        self.total_decode_tokens = self.total_decode_tokens.saturating_add(1);
        events.push(RequestEvent::Token {
            request_id: req_id,
            token: next_token,
            generated_index: already_sent,
        });
        let is_stop =
            next_token == self.config.eos_token_id || lane.stop_tokens.contains(&next_token);
        let finish = if is_stop {
            Some(FinishReason::Stop)
        } else if generated >= lane.max_tokens {
            Some(FinishReason::Length)
        } else {
            None
        };
        assert!(!events.is_empty());
        assert!(lane.history.len() > lane.prompt_tokens.len());
        Ok(finish)
    }

    fn compute_prefill_end_pos(
        &self,
        lane: &ActiveLane,
        prompt_cursor: u32,
        prompt_len: u32,
    ) -> (u32, Option<u32>) {
        assert!(prompt_cursor < prompt_len);
        let raw_end = prompt_cursor
            .saturating_add(self.config.prefill_chunk_tokens)
            .min(prompt_len);
        let mut end_pos = raw_end;
        let mut inline_cp_pos = None;
        if self.can_save_checkpoint() {
            if let Some(&hint) = lane
                .prefix_hints
                .iter()
                .find(|&&h| prompt_cursor < h && h < end_pos)
            {
                end_pos = hint;
            }
            let matched_tokens = lane.matched_prefix_pages.saturating_mul(KV_PAGE_TOKENS);
            let uncached_tokens = prompt_len.saturating_sub(matched_tokens);
            let pos_aligned = prompt_len.saturating_sub(1) & !(KV_PAGE_TOKENS - 1);
            let should_split = lane.prefix_hints.is_empty()
                && prompt_len >= MIN_SPLIT_PREFILL_TOKENS
                && uncached_tokens >= MIN_SPLIT_PREFILL_TOKENS
                && prompt_cursor < pos_aligned
                && pos_aligned < end_pos;
            if should_split {
                if prompt_len < MIN_SSD_PREFIX_TOKENS || prompt_len.is_multiple_of(KV_PAGE_TOKENS) {
                    if !prompt_len.is_multiple_of(KV_PAGE_TOKENS) || lane.max_tokens <= 1 {
                        inline_cp_pos = Some(pos_aligned);
                    }
                } else {
                    end_pos = pos_aligned;
                }
            }
        }
        assert!(end_pos > prompt_cursor);
        assert!(end_pos <= prompt_len);
        (end_pos, inline_cp_pos)
    }

    fn can_save_checkpoint(&self) -> bool {
        let stats = self.gdn_bank.stats();
        let non_active = stats.total_slots.saturating_sub(stats.active_slots);
        assert_eq!(stats.total_slots, self.config.max_state_slots);
        assert!(stats.active_slots <= stats.total_slots);
        non_active >= 2
    }

    fn maybe_save_prefix_checkpoint(
        &mut self,
        lane_idx: usize,
        src_slot: SlotId,
        cursor: u32,
        now_ms: u64,
    ) {
        assert!(self.config.max_state_slots >= self.config.max_lanes);
        if cursor < KV_PAGE_TOKENS || !cursor.is_multiple_of(KV_PAGE_TOKENS) {
            return;
        }
        if !self.can_save_checkpoint() {
            return;
        }
        let Some(lane) = self.lanes[lane_idx].as_mut() else {
            return;
        };
        let Ok(cursor_u) = usize::try_from(cursor) else {
            return;
        };
        let prefix_hash = advance_running_prefix_hash(
            &mut lane.running_prefix_hash,
            &mut lane.running_hashed_len,
            &lane.prompt_tokens[..cursor_u],
        );
        let previous = lane.prefill_cp_key;
        if let Some(existing) = self.gdn_bank.find_checkpoint(prefix_hash, cursor) {
            let _ = self.gdn_bank.touch_checkpoint(existing, now_ms);
            self.checkpoint_epoch = self.checkpoint_epoch.saturating_add(1);
            if let Some(lane_mut) = self.lanes[lane_idx].as_mut() {
                lane_mut.last_prefix_check_epoch = self.checkpoint_epoch;
            }
            // The state can outlive its pages, and the disk may have neither.
            self.queue_ssd_save(lane_idx, prefix_hash, src_slot, cursor);
            return;
        }
        // Every chunk boundary is a checkpoint. In a full bank a long prompt recycles its own
        // previous one, or it would flush every other conversation on its way through.
        if self.state_slot_needs_eviction() {
            self.retire_own_checkpoint(previous, now_ms);
        }
        let Ok(cp_slot) = self.alloc_state_slot_governed(now_ms, Eviction::SpareQueued) else {
            return;
        };
        if self
            .gdn_bank
            .save_checkpoint(cp_slot, prefix_hash, cursor, now_ms)
            .is_err()
        {
            let _ = self.free_state_slot_governed(cp_slot, now_ms);
            return;
        }
        self.pending_copies.push_back(SlotCopyOp {
            src_slot,
            dst_slot: cp_slot,
        });
        self.admission_recheck = true;
        self.checkpoint_epoch = self.checkpoint_epoch.saturating_add(1);
        if let Some(lane) = self.lanes[lane_idx].as_mut() {
            let durable = lane.prefix_hints.contains(&cursor);
            lane.prefill_cp_key = (!durable).then_some((prefix_hash, cursor));
            lane.last_prefix_check_epoch = self.checkpoint_epoch;
        }
        self.queue_ssd_save(lane_idx, prefix_hash, src_slot, cursor);
        assert_eq!(
            self.gdn_bank.find_checkpoint(prefix_hash, cursor),
            Some(cp_slot)
        );
    }

    fn queue_ssd_save(
        &mut self,
        lane_idx: usize,
        prefix_hash: u64,
        slot_id: SlotId,
        token_len: u32,
    ) {
        let n_pages = usize::try_from(token_len / KV_PAGE_TOKENS).unwrap_or(0);
        if token_len >= MIN_SSD_PREFIX_TOKENS
            && let Some(lane) = self.lanes[lane_idx].as_ref()
            && let Some(kv_pages) = lane.kv_pages.get(..n_pages)
        {
            self.pending_ssd_save = Some(PendingSsdSave {
                prefix_hash,
                slot_id,
                kv_pages: kv_pages.to_vec(),
                token_len,
            });
        }
    }

    fn state_slot_needs_eviction(&self) -> bool {
        self.gdn_bank.stats().free_slots == 0
            || !self.governor.can_allocate(self.config.state_slot_bytes)
    }

    /// Frees a checkpoint this lane saved earlier and has now superseded, unless something still
    /// needs it.
    fn retire_own_checkpoint(&mut self, key: Option<(u64, u32)>, now_ms: u64) {
        let Some((prefix_hash, token_len)) = key else {
            return;
        };
        let Some(slot) = self.gdn_bank.find_checkpoint(prefix_hash, token_len) else {
            return;
        };
        self.refresh_queue_demand();
        let demanded = self
            .queue_demand
            .as_ref()
            .is_some_and(|demand| demand.slots.contains(&slot));
        let copying = self
            .pending_copies
            .iter()
            .any(|op| op.src_slot == slot || op.dst_slot == slot);
        if !demanded && !copying {
            let _ = self.free_state_slot_governed(slot, now_ms);
        }
    }

    fn rollback_ssd_hydrate(&mut self, slot_id: SlotId, kv_pages: &[PageId], now_ms: u64) {
        assert!(slot_id.0 < self.config.max_state_slots);
        for page_id in kv_pages.iter().rev() {
            let _ = self.release_kv_page_governed(*page_id, now_ms);
        }
        let _ = self.free_state_slot_governed(slot_id, now_ms);
        assert!(self.state_resident_slots() <= self.config.max_state_slots);
    }

    fn apply_single_decode_lane(
        &mut self,
        lane_res: &DecodeLaneResult,
        now_ms: u64,
        events: &mut Vec<RequestEvent>,
    ) -> Result<(), CoreError> {
        let Some(lane_idx) = self.find_lane_index(lane_res.request_id) else {
            return Ok(());
        };
        let emitted_count = u32::try_from(lane_res.emitted_tokens.len()).unwrap_or(0);
        let start_pos = match self.lanes[lane_idx].as_ref() {
            Some(lane) => lane.kv_pos,
            None => return Ok(()),
        };
        self.speculator
            .observe_tokens(lane_res.request_id, &lane_res.emitted_tokens);
        let outcome = self.speculator.verify_and_update(
            lane_res.request_id,
            start_pos,
            lane_res.draft_len,
            lane_res.accepted_count,
            emitted_count,
        )?;
        let finish_reason =
            self.commit_decode_tokens(lane_idx, lane_res, outcome.rollback_pos, now_ms, events)?;
        if let Some(reason) = finish_reason {
            self.finish_lane(lane_idx, reason, now_ms, events)?;
        } else if !self.close_reasoning(lane_idx, now_ms, events)? {
            self.maybe_save_decode_checkpoint(lane_idx, now_ms);
        }
        assert!(outcome.accepted <= lane_res.draft_len);
        assert!(emitted_count >= 1);
        Ok(())
    }

    fn maybe_save_decode_checkpoint(&mut self, lane_idx: usize, now_ms: u64) {
        assert!(lane_idx < self.lanes.len());
        if !self.can_save_checkpoint() {
            return;
        }
        let Some(lane) = self.lanes[lane_idx].as_ref() else {
            return;
        };
        let cursor = lane.kv_pos;
        if cursor < KV_PAGE_TOKENS || !cursor.is_multiple_of(KV_PAGE_TOKENS) {
            return;
        }
        self.adopt_cached_pages(lane_idx, cursor, now_ms);
        let Ok(cursor_u) = usize::try_from(cursor) else {
            return;
        };
        let n_pages = usize::try_from(cursor / KV_PAGE_TOKENS).unwrap_or(0);
        let (prefix_hash, src_slot, prev_key, registered_all) = {
            let Some(lane) = self.lanes[lane_idx].as_mut() else {
                return;
            };
            if lane.history.len() < cursor_u || lane.kv_pages.len() < n_pages {
                return;
            }
            let prefix_hash = advance_running_prefix_hash(
                &mut lane.running_prefix_hash,
                &mut lane.running_hashed_len,
                &lane.history[..cursor_u],
            );
            if self.gdn_bank.find_checkpoint(prefix_hash, cursor).is_some() {
                return;
            }
            let Ok((node, blocks)) = self.kv_pool.register_prefix_from(
                &lane.history[..cursor_u],
                &lane.kv_pages[..n_pages],
                lane.radix_blocks,
                lane.radix_node,
                now_ms,
            ) else {
                return;
            };
            let prev_blocks = lane.radix_blocks;
            lane.radix_node = node;
            lane.radix_blocks = blocks;
            if blocks > prev_blocks {
                self.checkpoint_epoch = self.checkpoint_epoch.saturating_add(1);
                lane.last_prefix_check_epoch = self.checkpoint_epoch;
            }
            (
                prefix_hash,
                lane.slot_id,
                lane.decode_cp_key,
                blocks == n_pages,
            )
        };
        if !registered_all {
            return;
        }
        self.retire_own_checkpoint(prev_key, now_ms);
        let Ok(cp_slot) = self.alloc_state_slot_governed(now_ms, Eviction::SpareQueued) else {
            return;
        };
        if self
            .gdn_bank
            .save_checkpoint(cp_slot, prefix_hash, cursor, now_ms)
            .is_err()
        {
            let _ = self.free_state_slot_governed(cp_slot, now_ms);
            return;
        }
        self.pending_copies.push_back(SlotCopyOp {
            src_slot,
            dst_slot: cp_slot,
        });
        self.admission_recheck = true;
        self.checkpoint_epoch = self.checkpoint_epoch.saturating_add(1);
        if let Some(lane_mut) = self.lanes[lane_idx].as_mut() {
            lane_mut.decode_cp_key = Some((prefix_hash, cursor));
            lane_mut.last_prefix_check_epoch = self.checkpoint_epoch;
        }
        assert_eq!(
            self.gdn_bank.find_checkpoint(prefix_hash, cursor),
            Some(cp_slot)
        );
    }

    fn commit_decode_tokens(
        &mut self,
        lane_idx: usize,
        lane_res: &DecodeLaneResult,
        rollback_pos: u32,
        now_ms: u64,
        events: &mut Vec<RequestEvent>,
    ) -> Result<Option<FinishReason>, CoreError> {
        let (finish_reason, needed_pages, req_id, new_generated) = {
            let Some(lane) = self.lanes[lane_idx].as_mut() else {
                return Err(CoreError::UnknownRequest);
            };
            let RequestPhase::Decoding { mut generated } = lane.phase else {
                return Err(CoreError::InvalidState);
            };
            let mut finish: Option<FinishReason> = None;
            for token in &lane_res.emitted_tokens {
                let gen_idx = generated;
                generated = generated.saturating_add(1);
                lane.history.push(*token);
                lane.suffix_cache.push_token(*token);
                self.total_decode_tokens = self.total_decode_tokens.saturating_add(1);
                events.push(RequestEvent::Token {
                    request_id: lane.request_id,
                    token: *token,
                    generated_index: gen_idx,
                });
                let is_stop =
                    *token == self.config.eos_token_id || lane.stop_tokens.contains(token);
                if is_stop {
                    finish = Some(FinishReason::Stop);
                    break;
                }
                if generated >= lane.max_tokens {
                    finish = Some(FinishReason::Length);
                    break;
                }
                // Drafted tokens past this one are dropped, so the cut never depends on batching.
                if let Some(guard) = lane.reasoning.as_mut() {
                    guard.observe(*token);
                    let written = u32::try_from(guard.wrap_up().len()).unwrap_or(u32::MAX);
                    if guard.stop().is_some() && generated.saturating_add(written) < lane.max_tokens
                    {
                        break;
                    }
                }
            }
            lane.kv_pos = rollback_pos;
            lane.phase = RequestPhase::Decoding { generated };
            let needed = self.config.pages_for_tokens(lane.kv_pos);
            (finish, needed, lane.request_id, generated)
        };
        self.trim_lane_kv_pages(lane_idx, needed_pages, now_ms)?;
        let _ = self.phases.insert(
            req_id,
            RequestPhase::Decoding {
                generated: new_generated,
            },
        );
        assert!(new_generated >= 1);
        assert!(needed_pages <= self.config.max_kv_pages);
        Ok(finish_reason)
    }

    fn finish_lane(
        &mut self,
        lane_idx: usize,
        reason: FinishReason,
        now_ms: u64,
        events: &mut Vec<RequestEvent>,
    ) -> Result<(), CoreError> {
        let Some(lane) = self.lanes[lane_idx].take() else {
            return Err(CoreError::UnknownRequest);
        };
        let generated_tokens = match lane.phase {
            RequestPhase::Decoding { generated } => generated,
            _ => 0,
        };
        self.release_lane_resources(&lane, now_ms)?;
        self.record_terminal_phase(
            lane.request_id,
            RequestPhase::Completed {
                finish_reason: reason,
            },
        );
        self.total_completed = self.total_completed.saturating_add(1);
        events.push(RequestEvent::Completed {
            request_id: lane.request_id,
            finish_reason: reason,
            generated_tokens,
        });
        assert!(self.lanes[lane_idx].is_none());
        assert!(self.total_completed > 0);
        Ok(())
    }

    fn cancel_pending_copies_for_slot(&mut self, slot_id: SlotId, now_ms: u64) {
        assert!(slot_id.0 < self.config.max_state_slots);
        let mut kept = VecDeque::with_capacity(self.pending_copies.len());
        let mut orphan_checkpoints = Vec::new();
        while let Some(op) = self.pending_copies.pop_front() {
            if op.src_slot == slot_id {
                orphan_checkpoints.push(op.dst_slot);
            } else if op.dst_slot != slot_id {
                kept.push_back(op);
            }
        }
        self.pending_copies = kept;
        for cp_slot in orphan_checkpoints {
            let _ = self.free_state_slot_governed(cp_slot, now_ms);
        }
        assert!(self.state_resident_slots() <= self.config.max_state_slots);
    }

    fn release_lane_resources(&mut self, lane: &ActiveLane, now_ms: u64) -> Result<(), CoreError> {
        for page_id in lane.kv_pages.iter().rev() {
            self.release_kv_page_governed(*page_id, now_ms)?;
        }
        self.free_state_slot_governed(lane.slot_id, now_ms)?;
        let resumed_after = usize::try_from(lane.resumed_after.unwrap_or(0)).unwrap_or(0);
        self.park(&lane.history, lane.prompt_tokens.len() - resumed_after);
        self.admission_recheck = true;
        self.speculator.remove_lane(lane.request_id);
        assert!(self.speculator.lane_state(lane.request_id).is_none());
        assert!(lane.slot_id.0 < self.config.max_state_slots);
        Ok(())
    }

    fn ensure_lane_kv_pages(
        &mut self,
        lane_idx: usize,
        needed_pages: u32,
        eviction: Eviction,
        now_ms: u64,
    ) -> Result<(), CoreError> {
        let current_pages = match self.lanes[lane_idx].as_ref() {
            Some(lane) => u32::try_from(lane.kv_pages.len()).unwrap_or(u32::MAX),
            None => return Err(CoreError::UnknownRequest),
        };
        let mut allocated = Vec::new();
        for _ in current_pages..needed_pages {
            match self.alloc_kv_page_governed(now_ms, eviction) {
                Ok(page_id) => allocated.push(page_id),
                Err(err) => {
                    for pid in allocated {
                        let _ = self.release_kv_page_governed(pid, now_ms);
                    }
                    return Err(err);
                }
            }
        }
        if let Some(lane) = self.lanes[lane_idx].as_mut() {
            lane.kv_pages.extend(allocated);
            assert!(u32::try_from(lane.kv_pages.len()).unwrap_or(0) >= needed_pages);
        }
        assert!(needed_pages <= self.config.max_kv_pages);
        Ok(())
    }

    fn trim_lane_kv_pages(
        &mut self,
        lane_idx: usize,
        needed_pages: u32,
        now_ms: u64,
    ) -> Result<(), CoreError> {
        let keep = usize::try_from(needed_pages).unwrap_or(usize::MAX);
        let mut extra = Vec::new();
        if let Some(lane) = self.lanes[lane_idx].as_mut() {
            while lane.kv_pages.len() > keep {
                if let Some(pid) = lane.kv_pages.pop() {
                    extra.push(pid);
                }
            }
        }
        for pid in extra {
            self.release_kv_page_governed(pid, now_ms)?;
        }
        assert!(needed_pages <= self.config.max_kv_pages);
        assert!(lane_idx < self.lanes.len());
        Ok(())
    }

    fn refresh_queue_demand(&mut self) {
        if self.queue_demand.is_some() {
            return;
        }
        let mut demand = QueueDemand::default();
        if !self.canary.evict_queued_prefix {
            for queued in self.queue.iter().take(QUEUE_SHORT_SUFFIX_SCAN_LIMIT) {
                if let Some(best) = self.find_best_prefix(&queued.req.prompt_tokens) {
                    demand.pages.extend(best.pages);
                    let _ = demand.slots.insert(best.slot);
                }
            }
        }
        self.queue_demand = Some(demand);
    }

    /// Evicts one checkpoint. A slot whose contents a pending copy still has to read is never a
    /// victim, and a copy still due to land in the victim is dropped with it.
    fn evict_checkpoint(&mut self, eviction: Eviction) -> Result<bool, CoreError> {
        self.refresh_queue_demand();
        let copies = &self.pending_copies;
        let admitting = self.admitting_checkpoint;
        let ignore_copies = self.canary.stale_slot_copy;
        let in_use = |slot: SlotId| {
            admitting == Some(slot)
                || (!ignore_copies && copies.iter().any(|op| op.src_slot == slot))
        };
        let demand = self.queue_demand.as_ref();
        let demanded = |slot: SlotId| demand.is_some_and(|d| d.slots.contains(&slot));
        let mut victim = self
            .gdn_bank
            .evict_lru_checkpoint_where(|slot| !in_use(slot) && !demanded(slot));
        if victim.is_none() && eviction == Eviction::AllowQueued {
            victim = self
                .gdn_bank
                .evict_lru_checkpoint_where(|slot| !in_use(slot));
            if victim.is_some() {
                self.total_queued_prefix_evictions =
                    self.total_queued_prefix_evictions.saturating_add(1);
                self.queue_demand = None;
            }
        }
        let Some(victim) = victim else {
            return Ok(false);
        };
        if !ignore_copies {
            self.pending_copies.retain(|op| op.dst_slot != victim);
        }
        self.governor.release_state(self.config.state_slot_bytes)?;
        Ok(true)
    }

    fn evict_kv_page(&mut self, eviction: Eviction) -> Result<bool, CoreError> {
        self.refresh_queue_demand();
        let demand = self.queue_demand.as_ref();
        let mut evicted = self
            .kv_pool
            .evict_lru_where(1, |page| demand.is_none_or(|d| !d.pages.contains(&page)));
        if evicted == 0 && eviction == Eviction::AllowQueued {
            evicted = self.kv_pool.evict_lru(1);
            if evicted > 0 {
                self.total_queued_prefix_evictions =
                    self.total_queued_prefix_evictions.saturating_add(1);
                self.queue_demand = None;
            }
        }
        if evicted == 0 {
            return Ok(false);
        }
        self.spill_checked = 0;
        self.governor.release_kv(self.config.kv_page_bytes)?;
        Ok(true)
    }

    fn reclaim_budget_for(
        &mut self,
        needed_bytes: u64,
        prefer_state: bool,
        eviction: Eviction,
    ) -> Result<(), CoreError> {
        assert!(needed_bytes > 0);
        while !self.governor.can_allocate(needed_bytes) {
            let mut reclaimed = false;
            for policy in [Eviction::SpareQueued, eviction] {
                reclaimed = (prefer_state && self.evict_checkpoint(policy)?)
                    || self.evict_kv_page(policy)?
                    || (!prefer_state && self.evict_checkpoint(policy)?);
                if reclaimed {
                    break;
                }
            }
            if !reclaimed {
                return Err(CoreError::OutOfMemory);
            }
        }
        assert!(self.governor.can_allocate(needed_bytes));
        Ok(())
    }

    fn alloc_kv_page_governed(
        &mut self,
        now_ms: u64,
        eviction: Eviction,
    ) -> Result<PageId, CoreError> {
        if !self.governor.can_allocate(self.config.kv_page_bytes) {
            self.reclaim_budget_for(self.config.kv_page_bytes, false, eviction)?;
        }
        if self.kv_pool.free_pages() == 0 && !self.evict_kv_page(eviction)? {
            return Err(CoreError::OutOfMemory);
        }
        let before_resident = self.kv_resident_pages();
        let page_id = self.kv_pool.allocate_page(now_ms)?;
        let after_resident = self.kv_resident_pages();
        if after_resident > before_resident {
            let delta = u64::from(after_resident - before_resident)
                .saturating_mul(self.config.kv_page_bytes);
            if let Err(err) = self.governor.allocate_kv(delta) {
                let _ = self.kv_pool.release_page(page_id, now_ms);
                return Err(err);
            }
        }
        assert!(page_id.0 < self.config.max_kv_pages);
        assert!(self.kv_resident_pages() <= self.config.max_kv_pages);
        Ok(page_id)
    }

    fn release_kv_page_governed(&mut self, page_id: PageId, now_ms: u64) -> Result<(), CoreError> {
        let before_resident = self.kv_resident_pages();
        self.kv_pool.release_page(page_id, now_ms)?;
        let after_resident = self.kv_resident_pages();
        if before_resident > after_resident {
            let delta = u64::from(before_resident - after_resident)
                .saturating_mul(self.config.kv_page_bytes);
            self.governor.release_kv(delta)?;
        }
        assert!(page_id.0 < self.config.max_kv_pages);
        assert!(after_resident <= before_resident);
        Ok(())
    }

    fn alloc_state_slot_governed(
        &mut self,
        now_ms: u64,
        eviction: Eviction,
    ) -> Result<SlotId, CoreError> {
        if !self.governor.can_allocate(self.config.state_slot_bytes) {
            self.reclaim_budget_for(self.config.state_slot_bytes, true, eviction)?;
        }
        if self.gdn_bank.stats().free_slots == 0 && !self.evict_checkpoint(eviction)? {
            return Err(CoreError::OutOfMemory);
        }
        let before_resident = self.state_resident_slots();
        let slot_id = self.gdn_bank.alloc_slot(now_ms)?;
        let after_resident = self.state_resident_slots();
        if after_resident > before_resident {
            let delta = u64::from(after_resident - before_resident)
                .saturating_mul(self.config.state_slot_bytes);
            if let Err(err) = self.governor.allocate_state(delta) {
                let _ = self.gdn_bank.free_slot(slot_id, now_ms);
                return Err(err);
            }
        }
        assert!(slot_id.0 < self.config.max_state_slots);
        assert!(self.state_resident_slots() <= self.config.max_state_slots);
        Ok(slot_id)
    }

    fn free_state_slot_governed(&mut self, slot_id: SlotId, now_ms: u64) -> Result<(), CoreError> {
        let before_resident = self.state_resident_slots();
        self.gdn_bank.free_slot(slot_id, now_ms)?;
        let after_resident = self.state_resident_slots();
        if before_resident > after_resident {
            let delta = u64::from(before_resident - after_resident)
                .saturating_mul(self.config.state_slot_bytes);
            self.governor.release_state(delta)?;
        }
        assert!(slot_id.0 < self.config.max_state_slots);
        assert!(after_resident <= before_resident);
        Ok(())
    }

    fn kv_resident_pages(&self) -> u32 {
        let resident = self.kv_pool.resident_pages();
        assert!(resident <= self.config.max_kv_pages);
        resident
    }

    fn state_resident_slots(&self) -> u32 {
        let stats = self.gdn_bank.stats();
        let resident = stats.active_slots.saturating_add(stats.checkpoint_slots);
        assert!(resident <= self.config.max_state_slots);
        assert_eq!(stats.total_slots, self.config.max_state_slots);
        resident
    }

    fn active_lane_count(&self) -> u32 {
        let count = u32::try_from(self.lanes.iter().filter(|l| l.is_some()).count()).unwrap_or(0);
        assert!(count <= self.config.max_lanes);
        assert_eq!(
            self.lanes.len(),
            usize::try_from(self.config.max_lanes).unwrap_or(0)
        );
        count
    }

    fn request_kv_pos(&self, req_id: RequestId) -> Option<u32> {
        let lane = self.lanes[self.find_lane_index(req_id)?].as_ref()?;
        Some(lane.kv_pos)
    }

    fn find_lane_index(&self, req_id: RequestId) -> Option<usize> {
        assert!(req_id.0 > 0);
        let found = self
            .lanes
            .iter()
            .position(|slot| matches!(slot, Some(lane) if lane.request_id == req_id));
        if let Some(idx) = found {
            assert!(idx < self.lanes.len());
        }
        found
    }

    fn lane_remaining_prefill(lane: &ActiveLane) -> Option<u32> {
        assert!(!lane.prompt_tokens.is_empty());
        let RequestPhase::Prefilling { prompt_cursor } = lane.phase else {
            return None;
        };
        let prompt_len = u32::try_from(lane.prompt_tokens.len()).unwrap_or(u32::MAX);
        assert!(prompt_cursor <= prompt_len);
        Some(prompt_len.saturating_sub(prompt_cursor))
    }

    fn oldest_prefilling_lane(&self) -> Option<usize> {
        self.prefilling_lanes_by_age().first().map(|(_, idx)| *idx)
    }

    /// Prefilling lanes as (tokens remaining, lane index), oldest request first.
    fn prefilling_lanes_by_age(&self) -> Vec<(u32, usize)> {
        self.lanes_by_age()
            .into_iter()
            .filter_map(|idx| {
                let lane = self.lanes[idx].as_ref()?;
                Some((Self::lane_remaining_prefill(lane)?, idx))
            })
            .collect()
    }

    /// Oldest request first, except that a nearly finished prefill may go ahead of it a bounded
    /// number of times.
    fn find_prefilling_lane(&self) -> Option<usize> {
        let by_age = self.prefilling_lanes_by_age();
        let is_overdue = |idx: usize| {
            self.lanes[idx]
                .as_ref()
                .is_some_and(|lane| lane.bypassed >= MAX_REQUEST_BYPASS)
        };
        let overdue = by_age
            .iter()
            .find(|(_, idx)| is_overdue(*idx) && !self.canary.unfair_prefill);
        let short = by_age
            .iter()
            .filter(|(remaining, _)| *remaining <= SHORT_SUFFIX_PREFILL_TOKENS)
            .min_by_key(|(remaining, _)| *remaining);
        overdue.or(short).or(by_age.first()).map(|(_, idx)| *idx)
    }

    fn has_short_suffix_prefill(&self) -> bool {
        assert!(!self.lanes.is_empty());
        let has = self.lanes.iter().flatten().any(|lane| {
            Self::lane_remaining_prefill(lane).is_some_and(|rem| rem <= SHORT_SUFFIX_PREFILL_TOKENS)
        });
        assert!(self.lanes.len() <= usize::try_from(MAX_BATCH_LANES).unwrap_or(8));
        has
    }

    fn has_decoding_lane(&self) -> bool {
        assert!(!self.lanes.is_empty());
        let has = self.lanes.iter().any(|slot| {
            matches!(
                slot,
                Some(lane) if matches!(lane.phase, RequestPhase::Decoding { .. })
            )
        });
        assert!(self.lanes.len() <= usize::try_from(MAX_BATCH_LANES).unwrap_or(8));
        has
    }

    fn compute_expected_kv_refcount_sum(&self) -> u64 {
        assert!(!self.lanes.is_empty());
        let mut sum: u64 = 0;
        for lane in self.lanes.iter().flatten() {
            sum = sum.saturating_add(u64::try_from(lane.kv_pages.len()).unwrap_or(0));
        }
        assert!(sum <= u64::from(self.config.max_kv_pages) * u64::from(self.config.max_lanes));
        sum
    }

    fn check_spec_pos_consistent(&self) -> bool {
        assert!(!self.lanes.is_empty());
        let mut ok = true;
        for lane in self.lanes.iter().flatten() {
            let prompt_len = u32::try_from(lane.prompt_tokens.len()).unwrap_or(u32::MAX);
            match lane.phase {
                RequestPhase::Prefilling { prompt_cursor } => {
                    if lane.kv_pos != prompt_cursor {
                        ok = false;
                    }
                }
                RequestPhase::Decoding { generated } => {
                    let expected = prompt_len
                        .saturating_add(generated)
                        .saturating_sub(lane.resumed_after.unwrap_or(0))
                        .saturating_sub(1);
                    if lane.kv_pos != expected {
                        ok = false;
                    }
                }
                _ => {}
            }
        }
        assert!(self.config.max_lanes <= MAX_BATCH_LANES);
        ok
    }

    fn check_prefix_matches_valid(&self) -> bool {
        assert!(!self.lanes.is_empty());
        let mut ok = true;
        for lane in self.lanes.iter().flatten() {
            let prefix_pages = usize::try_from(lane.matched_prefix_pages).unwrap_or(0);
            if prefix_pages == 0 {
                continue;
            }
            if prefix_pages > lane.kv_pages.len() {
                ok = false;
                continue;
            }
            if !self
                .kv_pool
                .verify_prefix_pages(&lane.prompt_tokens, &lane.kv_pages[..prefix_pages])
            {
                ok = false;
            }
        }
        assert!(self.config.max_lanes <= MAX_BATCH_LANES);
        ok
    }
}

fn advance_running_prefix_hash(
    running_hash: &mut u64,
    hashed_len: &mut u32,
    tokens: &[u32],
) -> u64 {
    let target_len = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
    if target_len < *hashed_len {
        *running_hash = fnv1a_u32_slice(FNV1A_OFFSET_BASIS, tokens);
        *hashed_len = target_len;
        return *running_hash;
    }
    let start = usize::try_from(*hashed_len).unwrap_or(0);
    if start < tokens.len() {
        *running_hash = fnv1a_u32_slice(*running_hash, &tokens[start..]);
        *hashed_len = target_len;
    }
    *running_hash
}

fn normalize_prefix_hints(raw: &[u32], prompt_len: u32) -> Vec<u32> {
    assert!(prompt_len > 0);
    let mut hints: Vec<u32> = raw
        .iter()
        .copied()
        .filter(|&h| h >= KV_PAGE_TOKENS && h < prompt_len && h.is_multiple_of(KV_PAGE_TOKENS))
        .collect();
    hints.sort_unstable();
    hints.dedup();
    hints.truncate(4);
    assert!(hints.len() <= 4);
    hints
}
