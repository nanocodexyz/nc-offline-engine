use crate::device::extend_chains;
use crate::rng::SimRng;
use engine_core::ane_policy::{AnePolicyConfig, CircuitState};
use engine_core::radix_kv::DiskPrefixMeta;
use engine_core::scheduler::{DecodeLanePlan, InvariantSnapshot, PrefillPlan, RequestEvent};
use engine_core::types::{
    EngineConfig, FNV1A_OFFSET_BASIS, FinishReason, KV_PAGE_TOKENS, RequestId, WeightPhase,
    fnv1a_u32_slice,
};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InvariantViolation {
    pub(crate) kind: &'static str,
    pub(crate) detail: String,
    pub(crate) tick: u64,
    pub(crate) now_ms: u64,
}

impl InvariantViolation {
    pub(crate) fn new(kind: &'static str, detail: String, tick: u64, now_ms: u64) -> Self {
        assert!(!kind.is_empty());
        Self {
            kind,
            detail,
            tick,
            now_ms,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OracleState {
    Pending,
    Completed,
    Aborted,
}

#[derive(Debug, Clone)]
pub(crate) struct RequestOracle {
    pub(crate) prompt_tokens: Vec<u32>,
    pub(crate) expected_tokens: Vec<u32>,
    pub(crate) expected_finish: FinishReason,
    pub(crate) emitted_tokens: Vec<u32>,
    /// Prompt followed by everything emitted so far, with its page-boundary hashes.
    pub(crate) sequence: Vec<u32>,
    pub(crate) chains: Vec<u64>,
    pub(crate) state: OracleState,
}

impl RequestOracle {
    pub(crate) fn new(
        prompt_tokens: Vec<u32>,
        expected_tokens: Vec<u32>,
        expected_finish: FinishReason,
    ) -> Self {
        let sequence = prompt_tokens.clone();
        let mut chains = Vec::new();
        extend_chains(&mut chains, &sequence);
        Self {
            prompt_tokens,
            expected_tokens,
            expected_finish,
            emitted_tokens: Vec::new(),
            sequence,
            chains,
            state: OracleState::Pending,
        }
    }

    fn push_emitted(&mut self, token: u32) {
        self.emitted_tokens.push(token);
        self.sequence.push(token);
        extend_chains(&mut self.chains, &self.sequence);
    }

    pub(crate) fn prompt_len(&self) -> u32 {
        u32::try_from(self.prompt_tokens.len()).unwrap_or(u32::MAX)
    }

    pub(crate) fn emitted_len(&self) -> u32 {
        u32::try_from(self.emitted_tokens.len()).unwrap_or(u32::MAX)
    }

    pub(crate) fn expected_kv_pos(&self) -> u32 {
        let emitted = self.emitted_len();
        assert!(emitted >= 1);
        self.prompt_len().saturating_add(emitted).saturating_sub(1)
    }

    pub(crate) fn last_token(&self) -> u32 {
        if let Some(tok) = self.emitted_tokens.last() {
            return *tok;
        }
        self.prompt_tokens.last().copied().unwrap_or(0)
    }

    pub(crate) fn remaining_expected(&self) -> &[u32] {
        let emitted = self.emitted_tokens.len();
        if emitted >= self.expected_tokens.len() {
            return &[];
        }
        &self.expected_tokens[emitted..]
    }
}

pub(crate) fn check_tick_invariants(
    snap: &InvariantSnapshot,
    cfg: &EngineConfig,
    ane_cfg: &AnePolicyConfig,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    check_kv_invariants(snap, tick, now_ms)?;
    check_gdn_invariants(snap, tick, now_ms)?;
    check_budget_invariants(snap, cfg, tick, now_ms)?;
    check_prefix_and_spec_invariants(snap, tick, now_ms)?;
    check_ane_and_weight_invariants(snap, cfg, ane_cfg, tick, now_ms)?;
    check_accounting_invariants(snap, tick, now_ms)?;
    Ok(())
}

fn check_kv_invariants(
    snap: &InvariantSnapshot,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    let kv = snap.kv_stats;
    let live_total = kv
        .free_pages
        .saturating_add(kv.pinned_pages)
        .saturating_add(kv.cached_pages);
    if live_total != kv.total_pages {
        return Err(InvariantViolation::new(
            "kv_page_conservation",
            format!(
                "free={} pinned={} cached={} sum={} != total={}",
                kv.free_pages, kv.pinned_pages, kv.cached_pages, live_total, kv.total_pages
            ),
            tick,
            now_ms,
        ));
    }
    if kv.refcount_sum != snap.expected_kv_refcount_sum {
        return Err(InvariantViolation::new(
            "kv_refcount_mismatch",
            format!(
                "refcount_sum={} != expected={}",
                kv.refcount_sum, snap.expected_kv_refcount_sum
            ),
            tick,
            now_ms,
        ));
    }
    if !snap.kv_budget_matches {
        return Err(InvariantViolation::new(
            "kv_budget_drift",
            format!(
                "kv_bytes={} mismatched resident pages={}",
                snap.budget.kv_bytes,
                kv.pinned_pages + kv.cached_pages
            ),
            tick,
            now_ms,
        ));
    }
    Ok(())
}

fn check_gdn_invariants(
    snap: &InvariantSnapshot,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    let gdn = snap.gdn_stats;
    if gdn.double_free_detected {
        return Err(InvariantViolation::new(
            "gdn_double_free",
            format!("double_free_detected free={}", gdn.free_slots),
            tick,
            now_ms,
        ));
    }
    let slot_sum = gdn
        .free_slots
        .saturating_add(gdn.active_slots)
        .saturating_add(gdn.checkpoint_slots);
    if slot_sum != gdn.total_slots {
        return Err(InvariantViolation::new(
            "gdn_slot_conservation",
            format!(
                "free={} active={} checkpoint={} sum={} != total={}",
                gdn.free_slots, gdn.active_slots, gdn.checkpoint_slots, slot_sum, gdn.total_slots
            ),
            tick,
            now_ms,
        ));
    }
    if gdn.active_slots != snap.active_lanes {
        return Err(InvariantViolation::new(
            "gdn_active_lane_mismatch",
            format!(
                "active_slots={} != active_lanes={}",
                gdn.active_slots, snap.active_lanes
            ),
            tick,
            now_ms,
        ));
    }
    if !snap.state_budget_matches {
        return Err(InvariantViolation::new(
            "state_budget_drift",
            format!(
                "state_bytes={} mismatched resident slots={}",
                snap.budget.state_bytes,
                gdn.active_slots + gdn.checkpoint_slots
            ),
            tick,
            now_ms,
        ));
    }
    Ok(())
}

fn check_budget_invariants(
    snap: &InvariantSnapshot,
    cfg: &EngineConfig,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    let b = snap.budget;
    let sum = b
        .weights_bytes
        .saturating_add(b.ane_bytes)
        .saturating_add(b.kv_bytes)
        .saturating_add(b.state_bytes)
        .saturating_add(b.scratch_bytes);
    if sum != b.total_allocated_bytes {
        return Err(InvariantViolation::new(
            "budget_sum_mismatch",
            format!("sum={sum} != total_allocated={}", b.total_allocated_bytes),
            tick,
            now_ms,
        ));
    }
    if b.total_allocated_bytes > b.metal_budget_bytes {
        return Err(InvariantViolation::new(
            "memory_budget_exceeded",
            format!(
                "allocated={} > budget={}",
                b.total_allocated_bytes, b.metal_budget_bytes
            ),
            tick,
            now_ms,
        ));
    }
    if snap.weight_phase == WeightPhase::Released && (b.weights_bytes != 0 || b.ane_bytes != 0) {
        return Err(InvariantViolation::new(
            "released_weights_nonzero",
            format!(
                "weights={} ane={} while Released",
                b.weights_bytes, b.ane_bytes
            ),
            tick,
            now_ms,
        ));
    }
    if snap.weight_phase == WeightPhase::Loaded
        && (b.weights_bytes != cfg.weights_bytes || b.ane_bytes != cfg.ane_bytes)
    {
        return Err(InvariantViolation::new(
            "loaded_weights_mismatch",
            format!(
                "weights={} ane={} expected weights={} ane={}",
                b.weights_bytes, b.ane_bytes, cfg.weights_bytes, cfg.ane_bytes
            ),
            tick,
            now_ms,
        ));
    }
    Ok(())
}

fn check_prefix_and_spec_invariants(
    snap: &InvariantSnapshot,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    if !snap.prefix_match_valid {
        return Err(InvariantViolation::new(
            "corrupt_prefix_match",
            String::from("prefix_match_valid is false"),
            tick,
            now_ms,
        ));
    }
    if !snap.spec_pos_consistent {
        return Err(InvariantViolation::new(
            "spec_rollback_pos_mismatch",
            String::from("spec_pos_consistent is false"),
            tick,
            now_ms,
        ));
    }
    if snap.total_accepted_tokens > snap.total_drafted_tokens {
        return Err(InvariantViolation::new(
            "spec_accepted_exceeds_drafted",
            format!(
                "accepted={} > drafted={}",
                snap.total_accepted_tokens, snap.total_drafted_tokens
            ),
            tick,
            now_ms,
        ));
    }
    Ok(())
}

fn check_ane_and_weight_invariants(
    snap: &InvariantSnapshot,
    cfg: &EngineConfig,
    ane_cfg: &AnePolicyConfig,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    if snap.ane_stats.state == CircuitState::Closed
        && snap.ane_stats.consecutive_faults >= ane_cfg.fault_threshold
    {
        return Err(InvariantViolation::new(
            "ane_circuit_failed_to_trip",
            format!(
                "state=Closed consecutive_faults={} >= threshold={}",
                snap.ane_stats.consecutive_faults, ane_cfg.fault_threshold
            ),
            tick,
            now_ms,
        ));
    }
    if snap.ane_stats.probe_in_flight && !snap.prefill_in_flight {
        return Err(InvariantViolation::new(
            "ane_probe_leaked",
            String::from("ANE probe outstanding with no prefill in flight"),
            tick,
            now_ms,
        ));
    }
    if snap.weight_phase != WeightPhase::Loaded && snap.active_lanes > 0 {
        return Err(InvariantViolation::new(
            "release_while_active",
            format!(
                "weight_phase={:?} while active_lanes={}",
                snap.weight_phase, snap.active_lanes
            ),
            tick,
            now_ms,
        ));
    }
    if snap.active_lanes > cfg.max_lanes {
        return Err(InvariantViolation::new(
            "active_lanes_exceed_max",
            format!("active={} > max={}", snap.active_lanes, cfg.max_lanes),
            tick,
            now_ms,
        ));
    }
    Ok(())
}

fn check_accounting_invariants(
    snap: &InvariantSnapshot,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    let finished = snap.total_completed.saturating_add(snap.total_aborted);
    if finished > snap.total_submitted {
        return Err(InvariantViolation::new(
            "request_accounting_overflow",
            format!(
                "completed={} + aborted={} > submitted={}",
                snap.total_completed, snap.total_aborted, snap.total_submitted
            ),
            tick,
            now_ms,
        ));
    }
    Ok(())
}

pub(crate) fn check_prefill_plan(
    plan: &PrefillPlan,
    oracle: &RequestOracle,
    cfg: &EngineConfig,
    prev_ane_state: CircuitState,
    ane_cfg: &AnePolicyConfig,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    let start = usize::try_from(plan.start_pos).unwrap_or(usize::MAX);
    let end = start.saturating_add(plan.tokens.len());
    if end > oracle.sequence.len()
        || plan.tokens.as_slice() != &oracle.sequence[start..end]
        || plan.want_logits != (end == oracle.sequence.len())
    {
        return Err(InvariantViolation::new(
            "prefill_tokens_mismatch",
            format!(
                "req={} start={} len={} sequence_len={}",
                plan.request_id.0,
                plan.start_pos,
                plan.tokens.len(),
                oracle.sequence.len()
            ),
            tick,
            now_ms,
        ));
    }
    let end_u32 = u32::try_from(end).unwrap_or(u32::MAX);
    let needed = usize::try_from(cfg.pages_for_tokens(end_u32)).unwrap_or(usize::MAX);
    if plan.kv_pages.len() < needed {
        return Err(InvariantViolation::new(
            "prefill_pages_short",
            format!("kv_pages={} < needed={needed}", plan.kv_pages.len()),
            tick,
            now_ms,
        ));
    }
    if let CircuitState::Open { opened_at_ms } = prev_ane_state
        && now_ms.saturating_sub(opened_at_ms) < ane_cfg.cooldown_ms
        && plan.use_ane
    {
        return Err(InvariantViolation::new(
            "ane_used_while_open",
            format!(
                "use_ane=true while Open opened_at={opened_at_ms} now={now_ms} cooldown={}",
                ane_cfg.cooldown_ms
            ),
            tick,
            now_ms,
        ));
    }
    Ok(())
}

pub(crate) fn check_decode_plan(
    plan: &DecodeLanePlan,
    oracle: &RequestOracle,
    cfg: &EngineConfig,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    let expected_pos = oracle.expected_kv_pos();
    if plan.pos != expected_pos {
        return Err(InvariantViolation::new(
            "decode_pos_mismatch",
            format!(
                "req={} plan.pos={} != expected={expected_pos}",
                plan.request_id.0, plan.pos
            ),
            tick,
            now_ms,
        ));
    }
    let written = plan
        .pos
        .saturating_add(1)
        .saturating_add(plan.draft_horizon);
    let needed = usize::try_from(cfg.pages_for_tokens(written)).unwrap_or(usize::MAX);
    if plan.kv_pages.len() < needed {
        return Err(InvariantViolation::new(
            "decode_pages_short",
            format!("kv_pages={} < needed={needed}", plan.kv_pages.len()),
            tick,
            now_ms,
        ));
    }
    let expected_anchor = oracle.last_token();
    if plan.anchor_token != expected_anchor {
        return Err(InvariantViolation::new(
            "decode_anchor_mismatch",
            format!(
                "req={} anchor={} != expected={expected_anchor}",
                plan.request_id.0, plan.anchor_token
            ),
            tick,
            now_ms,
        ));
    }
    Ok(())
}

pub(crate) fn verify_events(
    events: &[RequestEvent],
    oracles: &mut BTreeMap<RequestId, RequestOracle>,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    for event in events {
        match *event {
            RequestEvent::Token {
                request_id,
                token,
                generated_index,
            } => verify_token_event(request_id, token, generated_index, oracles, tick, now_ms)?,
            RequestEvent::Completed {
                request_id,
                finish_reason,
                generated_tokens,
            } => verify_completed_event(
                request_id,
                finish_reason,
                generated_tokens,
                oracles,
                tick,
                now_ms,
            )?,
            RequestEvent::Aborted { request_id } => {
                if let Some(oracle) = oracles.get_mut(&request_id) {
                    oracle.state = OracleState::Aborted;
                }
            }
            RequestEvent::ReasoningClosed { .. } => {}
        }
    }
    Ok(())
}

fn verify_token_event(
    request_id: RequestId,
    token: u32,
    generated_index: u32,
    oracles: &mut BTreeMap<RequestId, RequestOracle>,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    let Some(oracle) = oracles.get_mut(&request_id) else {
        return Err(InvariantViolation::new(
            "unknown_token_request",
            format!("req={}", request_id.0),
            tick,
            now_ms,
        ));
    };
    let expected_idx = oracle.emitted_len();
    if generated_index != expected_idx {
        return Err(InvariantViolation::new(
            "token_index_mismatch",
            format!(
                "req={} got_idx={generated_index} expected_idx={expected_idx}",
                request_id.0
            ),
            tick,
            now_ms,
        ));
    }
    let idx = usize::try_from(generated_index).unwrap_or(usize::MAX);
    let Some(&expected_tok) = oracle.expected_tokens.get(idx) else {
        return Err(InvariantViolation::new(
            "token_past_expected_end",
            format!(
                "req={} idx={generated_index} expected_len={}",
                request_id.0,
                oracle.expected_tokens.len()
            ),
            tick,
            now_ms,
        ));
    };
    if token != expected_tok {
        return Err(InvariantViolation::new(
            "token_oracle_mismatch",
            format!(
                "req={} idx={generated_index} got={token} expected={expected_tok}",
                request_id.0
            ),
            tick,
            now_ms,
        ));
    }
    oracle.push_emitted(token);
    Ok(())
}

fn verify_completed_event(
    request_id: RequestId,
    finish_reason: FinishReason,
    generated_tokens: u32,
    oracles: &mut BTreeMap<RequestId, RequestOracle>,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    let Some(oracle) = oracles.get_mut(&request_id) else {
        return Err(InvariantViolation::new(
            "unknown_completed_request",
            format!("req={}", request_id.0),
            tick,
            now_ms,
        ));
    };
    if generated_tokens != oracle.emitted_len() {
        return Err(InvariantViolation::new(
            "completed_count_mismatch",
            format!(
                "req={} event_gen={generated_tokens} emitted={}",
                request_id.0,
                oracle.emitted_len()
            ),
            tick,
            now_ms,
        ));
    }
    if oracle.emitted_tokens != oracle.expected_tokens {
        return Err(InvariantViolation::new(
            "completed_tokens_mismatch",
            format!(
                "req={} emitted_len={} expected_len={}",
                request_id.0,
                oracle.emitted_tokens.len(),
                oracle.expected_tokens.len()
            ),
            tick,
            now_ms,
        ));
    }
    if finish_reason != oracle.expected_finish {
        return Err(InvariantViolation::new(
            "finish_reason_mismatch",
            format!(
                "req={} got={finish_reason:?} expected={:?}",
                request_id.0, oracle.expected_finish
            ),
            tick,
            now_ms,
        ));
    }
    oracle.state = OracleState::Completed;
    Ok(())
}

pub(crate) fn check_end_of_seed_invariants(
    snap: &InvariantSnapshot,
    oracles: &BTreeMap<RequestId, RequestOracle>,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    if snap.active_lanes != 0 || snap.queued_requests != 0 || snap.pending_slot_copies != 0 {
        return Err(InvariantViolation::new(
            "unfinished_work_at_end",
            format!(
                "active={} queued={} copies={}",
                snap.active_lanes, snap.queued_requests, snap.pending_slot_copies
            ),
            tick,
            now_ms,
        ));
    }
    if snap.kv_stats.pinned_pages != 0 || snap.kv_stats.refcount_sum != 0 {
        return Err(InvariantViolation::new(
            "kv_leak_at_end",
            format!(
                "pinned={} refcount_sum={}",
                snap.kv_stats.pinned_pages, snap.kv_stats.refcount_sum
            ),
            tick,
            now_ms,
        ));
    }
    if snap.gdn_stats.active_slots != 0 {
        return Err(InvariantViolation::new(
            "gdn_leak_at_end",
            format!("active_slots={}", snap.gdn_stats.active_slots),
            tick,
            now_ms,
        ));
    }
    if snap.total_completed.saturating_add(snap.total_aborted) != snap.total_submitted {
        return Err(InvariantViolation::new(
            "starvation_incomplete_requests",
            format!(
                "completed={} aborted={} submitted={}",
                snap.total_completed, snap.total_aborted, snap.total_submitted
            ),
            tick,
            now_ms,
        ));
    }
    for (req_id, oracle) in oracles {
        if oracle.state == OracleState::Pending {
            return Err(InvariantViolation::new(
                "request_starved",
                format!("req={} still Pending at end", req_id.0),
                tick,
                now_ms,
            ));
        }
        if oracle.state == OracleState::Completed && oracle.emitted_tokens != oracle.expected_tokens
        {
            return Err(InvariantViolation::new(
                "oracle_parity_failed",
                format!("req={} emitted != expected", req_id.0),
                tick,
                now_ms,
            ));
        }
    }
    Ok(())
}

pub(crate) fn verify_disk_prefix_checksums(
    tokens: &[u32],
    rng: &mut SimRng,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    let block_len = usize::try_from(KV_PAGE_TOKENS).unwrap_or(32);
    let full_blocks = tokens.len() / block_len;
    if full_blocks == 0 {
        return Ok(());
    }
    let prefix_len = full_blocks * block_len;
    let prefix_hash = fnv1a_u32_slice(FNV1A_OFFSET_BASIS, &tokens[..prefix_len]);
    let mut page_hashes = Vec::with_capacity(full_blocks);
    for chunk in tokens[..prefix_len].chunks_exact(block_len) {
        page_hashes.push(fnv1a_u32_slice(FNV1A_OFFSET_BASIS, chunk));
    }
    let token_len = u32::try_from(prefix_len).unwrap_or(0);
    let meta = DiskPrefixMeta::new(prefix_hash, token_len, page_hashes);
    if !meta.verify() {
        return Err(InvariantViolation::new(
            "disk_prefix_valid_rejected",
            format!("valid DiskPrefixMeta rejected token_len={token_len}"),
            tick,
            now_ms,
        ));
    }
    verify_tampered_meta(&meta, rng, tick, now_ms)
}

fn verify_tampered_meta(
    valid: &DiskPrefixMeta,
    rng: &mut SimRng,
    tick: u64,
    now_ms: u64,
) -> Result<(), InvariantViolation> {
    let bit = 1u64 << rng.range_u32(0, 64);
    let mut bad_page = valid.clone();
    let idx = rng.choose_index(bad_page.page_hashes.len());
    bad_page.page_hashes[idx] ^= bit;
    if bad_page.verify() {
        return Err(InvariantViolation::new(
            "disk_prefix_tamper_accepted",
            String::from("tampered page_hashes accepted"),
            tick,
            now_ms,
        ));
    }
    let mut bad_checksum = valid.clone();
    bad_checksum.checksum ^= bit;
    if bad_checksum.verify() {
        return Err(InvariantViolation::new(
            "disk_prefix_tamper_accepted",
            String::from("tampered checksum accepted"),
            tick,
            now_ms,
        ));
    }
    let mut bad_prefix = valid.clone();
    bad_prefix.prefix_hash ^= bit;
    if bad_prefix.verify() {
        return Err(InvariantViolation::new(
            "disk_prefix_tamper_accepted",
            String::from("tampered prefix_hash accepted"),
            tick,
            now_ms,
        ));
    }
    let mut bad_version = valid.clone();
    bad_version.version = bad_version.version.wrapping_add(1);
    bad_version.checksum = bad_version.compute_checksum();
    if bad_version.verify() {
        return Err(InvariantViolation::new(
            "disk_prefix_tamper_accepted",
            String::from("tampered version accepted"),
            tick,
            now_ms,
        ));
    }
    let mut bad_len = valid.clone();
    bad_len.token_len = bad_len.token_len.saturating_add(KV_PAGE_TOKENS);
    bad_len.checksum = bad_len.compute_checksum();
    if bad_len.verify() {
        return Err(InvariantViolation::new(
            "disk_prefix_tamper_accepted",
            String::from("tampered token_len accepted"),
            tick,
            now_ms,
        ));
    }
    Ok(())
}
