use crate::invariants::{
    InvariantViolation, OracleState, RequestOracle, check_decode_plan,
    check_end_of_seed_invariants, check_prefill_plan, check_tick_invariants,
    verify_disk_prefix_checksums, verify_events,
};
use crate::rng::{SimRng, VirtualClock};
use engine_core::CanaryFlags;
use engine_core::ane_policy::{AnePolicyConfig, CircuitState};
use engine_core::scheduler::{
    DecodeBatchPlan, DecodeBatchResult, DecodeLanePlan, DecodeLaneResult, HalOp, PrefillPlan,
    PrefillResult, Scheduler, SchedulerAction, SubmitRequest,
};
use engine_core::speculator::DraftStrategy;
use engine_core::types::{
    EngineConfig, FinishReason, KV_PAGE_TOKENS, MAX_DRAFT_TOKENS, RequestId, SamplingParams,
    SlotId, WeightPhase,
};
use std::collections::BTreeMap;

const MAX_TICKS_PER_SEED: u64 = 12_000;
const EOS_TOKEN: u32 = 151_645;
const STOP_TOKEN_ALT: u32 = 151_646;

#[derive(Debug, Clone)]
struct PlannedArrival {
    arrive_ms: u64,
    req: SubmitRequest,
    expected_tokens: Vec<u32>,
    expected_finish: FinishReason,
    abort_allowed: bool,
}

#[derive(Debug, Clone)]
struct SeedScenario {
    config: EngineConfig,
    ane_config: AnePolicyConfig,
    dflash_enabled: bool,
    arrivals: Vec<PlannedArrival>,
    abort_bps: u32,
    ane_transient_fault_bps: u32,
    sustained_fault_start: u32,
    sustained_fault_len: u32,
}

#[derive(Debug, Clone, Copy)]
struct SimSummary {
    ane_trips: u64,
    weights_released: u32,
    weights_restored: u32,
}

struct SimHal {
    slot_hashes: Vec<u64>,
    prefill_ane_calls: u32,
    sustained_start: u32,
    sustained_len: u32,
    transient_fault_bps: u32,
}

impl SimHal {
    fn new(max_slots: u32, scenario: &SeedScenario) -> Self {
        let cap = usize::try_from(max_slots).unwrap_or(16);
        Self {
            slot_hashes: vec![0u64; cap],
            prefill_ane_calls: 0,
            sustained_start: scenario.sustained_fault_start,
            sustained_len: scenario.sustained_fault_len,
            transient_fault_bps: scenario.ane_transient_fault_bps,
        }
    }

    fn apply_hal_ops(&mut self, ops: &[HalOp]) {
        for op in ops {
            match *op {
                HalOp::ResetSlot { slot_id } => self.reset_slot(slot_id),
                HalOp::CopySlot { src_slot, dst_slot } => self.copy_slot(src_slot, dst_slot),
                HalOp::ReleaseWeights | HalOp::RestoreWeights => {}
            }
        }
    }

    fn reset_slot(&mut self, slot: SlotId) {
        if let Ok(idx) = usize::try_from(slot.0)
            && idx < self.slot_hashes.len()
        {
            self.slot_hashes[idx] = 0;
        }
    }

    fn copy_slot(&mut self, src: SlotId, dst: SlotId) {
        if let (Ok(s), Ok(d)) = (usize::try_from(src.0), usize::try_from(dst.0))
            && s < self.slot_hashes.len()
            && d < self.slot_hashes.len()
        {
            self.slot_hashes[d] = self.slot_hashes[s];
        }
    }

    fn run_prefill(
        &mut self,
        plan: &PrefillPlan,
        oracle: &RequestOracle,
        rng: &mut SimRng,
    ) -> PrefillResult {
        if let Ok(idx) = usize::try_from(plan.slot_id.0)
            && idx < self.slot_hashes.len()
        {
            self.slot_hashes[idx] = self.slot_hashes[idx]
                .wrapping_mul(31)
                .wrapping_add(u64::from(plan.start_pos))
                .wrapping_add(u64::try_from(plan.tokens.len()).unwrap_or(0));
        }
        let next_token = if plan.want_logits {
            oracle.expected_tokens.first().copied().unwrap_or(EOS_TOKEN)
        } else {
            0
        };
        let chunk_us = u64::try_from(plan.tokens.len())
            .unwrap_or(1)
            .saturating_mul(12);
        if !plan.use_ane {
            return PrefillResult {
                next_token,
                ane_used: false,
                ane_faulted: false,
                gpu_us: chunk_us,
                ane_us: 0,
            };
        }
        let call_idx = self.prefill_ane_calls;
        self.prefill_ane_calls = self.prefill_ane_calls.saturating_add(1);
        let in_sustained = call_idx >= self.sustained_start
            && call_idx < self.sustained_start.saturating_add(self.sustained_len);
        let faulted = in_sustained || rng.chance_bps(self.transient_fault_bps);
        if faulted {
            PrefillResult {
                next_token,
                ane_used: false,
                ane_faulted: true,
                gpu_us: chunk_us.saturating_add(25),
                ane_us: 0,
            }
        } else {
            PrefillResult {
                next_token,
                ane_used: true,
                ane_faulted: false,
                gpu_us: 0,
                ane_us: (chunk_us / 2).max(10),
            }
        }
    }

    fn run_decode_batch(
        batch: &DecodeBatchPlan,
        oracles: &BTreeMap<RequestId, RequestOracle>,
        rng: &mut SimRng,
    ) -> DecodeBatchResult {
        let mut lanes = Vec::with_capacity(batch.lanes.len());
        for lane in &batch.lanes {
            if let Some(oracle) = oracles.get(&lane.request_id) {
                lanes.push(Self::run_decode_lane(lane, oracle, rng));
            }
        }
        let gpu_us = u64::try_from(lanes.len()).unwrap_or(1).saturating_mul(40);
        DecodeBatchResult { lanes, gpu_us }
    }

    fn run_decode_lane(
        lane: &DecodeLanePlan,
        oracle: &RequestOracle,
        rng: &mut SimRng,
    ) -> DecodeLaneResult {
        let remaining = oracle.remaining_expected();
        assert!(!remaining.is_empty());
        let (draft_len, accepted) = match lane.draft_strategy {
            DraftStrategy::None => (0u32, 0u32),
            DraftStrategy::Pld => {
                let dlen = u32::try_from(lane.draft_tokens.len())
                    .unwrap_or(0)
                    .min(MAX_DRAFT_TOKENS);
                let mut acc: u32 = 0;
                for (idx, draft_tok) in lane.draft_tokens.iter().enumerate() {
                    if idx + 1 >= remaining.len() {
                        break;
                    }
                    if *draft_tok == remaining[idx] {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                (dlen, acc)
            }
            DraftStrategy::DFlash2 { horizon } => {
                let dlen = horizon.min(MAX_DRAFT_TOKENS);
                let max_acc = u32::try_from(remaining.len().saturating_sub(1))
                    .unwrap_or(0)
                    .min(dlen);
                let acc = if max_acc == 0 || rng.chance_bps(3_500) {
                    0
                } else {
                    rng.range_u32(0, max_acc + 1)
                };
                (dlen, acc)
            }
        };
        let emit_len = usize::try_from(accepted + 1)
            .unwrap_or(1)
            .min(remaining.len());
        let emitted_tokens = remaining[..emit_len].to_vec();
        DecodeLaneResult {
            request_id: lane.request_id,
            draft_len,
            accepted_count: accepted,
            emitted_tokens,
        }
    }
}

pub(crate) fn run_seed(seed: u64, canary: CanaryFlags) -> Result<(), InvariantViolation> {
    let mut rng = SimRng::new(seed);
    let scenario = build_scenario(seed, canary, &mut rng);
    let mut clock = VirtualClock::new(1_000);
    let mut sched = Scheduler::new(
        scenario.config,
        scenario.ane_config,
        scenario.dflash_enabled,
        canary,
        clock.now_ms(),
    )
    .map_err(|err| InvariantViolation::new("scheduler_init_error", err.to_string(), 0, 1_000))?;
    let mut hal = SimHal::new(scenario.config.max_state_slots, &scenario);
    let mut oracles: BTreeMap<RequestId, RequestOracle> = BTreeMap::new();
    let mut next_arrival: usize = 0;
    let mut summary = SimSummary {
        ane_trips: 0,
        weights_released: 0,
        weights_restored: 0,
    };

    check_seed_disk_prefixes(&scenario, &mut rng, &clock)?;
    run_simulation_loop(
        &mut sched,
        &mut hal,
        &scenario,
        &mut oracles,
        &mut next_arrival,
        &mut summary,
        &mut rng,
        &mut clock,
    )?;

    let final_snap = sched.snapshot_invariants();
    check_tick_invariants(
        &final_snap,
        &scenario.config,
        &scenario.ane_config,
        clock.tick(),
        clock.now_ms(),
    )?;
    check_end_of_seed_invariants(&final_snap, &oracles, clock.tick(), clock.now_ms())?;
    verify_seed_coverage(&final_snap, summary, &clock)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_simulation_loop(
    sched: &mut Scheduler,
    hal: &mut SimHal,
    scenario: &SeedScenario,
    oracles: &mut BTreeMap<RequestId, RequestOracle>,
    next_arrival: &mut usize,
    summary: &mut SimSummary,
    rng: &mut SimRng,
    clock: &mut VirtualClock,
) -> Result<(), InvariantViolation> {
    while clock.tick() < MAX_TICKS_PER_SEED {
        submit_due_arrivals(sched, scenario, oracles, next_arrival, clock)?;
        let pre_snap = sched.snapshot_invariants();
        check_tick_invariants(
            &pre_snap,
            &scenario.config,
            &scenario.ane_config,
            clock.tick(),
            clock.now_ms(),
        )?;
        let prev_ane_state = pre_snap.ane_stats.state;
        let action = sched.next_action(clock.now_ms());
        let post_action_snap = sched.snapshot_invariants();
        check_tick_invariants(
            &post_action_snap,
            &scenario.config,
            &scenario.ane_config,
            clock.tick(),
            clock.now_ms(),
        )?;
        let done = execute_action(
            sched,
            hal,
            scenario,
            oracles,
            *next_arrival,
            prev_ane_state,
            action,
            summary,
            rng,
            clock,
        )?;
        if done {
            return Ok(());
        }
        let after_snap = sched.snapshot_invariants();
        summary.ane_trips = summary.ane_trips.max(after_snap.ane_stats.trips_open);
        check_tick_invariants(
            &after_snap,
            &scenario.config,
            &scenario.ane_config,
            clock.tick(),
            clock.now_ms(),
        )?;
    }
    Err(make_starvation_violation(sched, clock))
}

fn make_starvation_violation(sched: &Scheduler, clock: &VirtualClock) -> InvariantViolation {
    let snap = sched.snapshot_invariants();
    let avail = snap
        .budget
        .metal_budget_bytes
        .saturating_sub(snap.budget.total_allocated_bytes);
    InvariantViolation::new(
        "starvation_tick_limit",
        format!(
            "active={} queued={} phase={:?} kv={}/{}/{} gdn={}/{}/{} avail={avail}",
            snap.active_lanes,
            snap.queued_requests,
            snap.weight_phase,
            snap.kv_stats.free_pages,
            snap.kv_stats.pinned_pages,
            snap.kv_stats.cached_pages,
            snap.gdn_stats.free_slots,
            snap.gdn_stats.active_slots,
            snap.gdn_stats.checkpoint_slots,
        ),
        clock.tick(),
        clock.now_ms(),
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_action(
    sched: &mut Scheduler,
    hal: &mut SimHal,
    scenario: &SeedScenario,
    oracles: &mut BTreeMap<RequestId, RequestOracle>,
    next_arrival: usize,
    prev_ane_state: CircuitState,
    action: SchedulerAction,
    summary: &mut SimSummary,
    rng: &mut SimRng,
    clock: &mut VirtualClock,
) -> Result<bool, InvariantViolation> {
    match action {
        SchedulerAction::Idle => Ok(handle_idle(sched, scenario, next_arrival, clock)),
        SchedulerAction::ReleaseWeights => {
            clock.advance_ms(rng.range_u64(5, 25));
            sched
                .apply_weights_released(clock.now_ms())
                .map_err(|err| {
                    InvariantViolation::new(
                        "release_weights_err",
                        err.to_string(),
                        clock.tick(),
                        clock.now_ms(),
                    )
                })?;
            summary.weights_released = summary.weights_released.saturating_add(1);
            Ok(false)
        }
        SchedulerAction::RestoreWeights => {
            clock.advance_ms(rng.range_u64(10, 40));
            sched
                .apply_weights_restored(clock.now_ms())
                .map_err(|err| {
                    InvariantViolation::new(
                        "restore_weights_err",
                        err.to_string(),
                        clock.tick(),
                        clock.now_ms(),
                    )
                })?;
            summary.weights_restored = summary.weights_restored.saturating_add(1);
            Ok(false)
        }
        SchedulerAction::CopyStateSlot { src_slot, dst_slot } => {
            hal.copy_slot(src_slot, dst_slot);
            clock.advance_ms(1);
            Ok(false)
        }
        SchedulerAction::RunPrefill(plan) => {
            execute_prefill(
                sched,
                hal,
                scenario,
                oracles,
                prev_ane_state,
                &plan,
                rng,
                clock,
            )?;
            Ok(false)
        }
        SchedulerAction::RunDecodeBatch(batch) => {
            execute_decode(sched, hal, scenario, oracles, &batch, rng, clock)?;
            Ok(false)
        }
    }
}

fn handle_idle(
    sched: &Scheduler,
    scenario: &SeedScenario,
    next_arrival: usize,
    clock: &mut VirtualClock,
) -> bool {
    let snap = sched.snapshot_invariants();
    if next_arrival >= scenario.arrivals.len()
        && snap.active_lanes == 0
        && snap.queued_requests == 0
    {
        if snap.weight_phase == WeightPhase::Loaded {
            clock.advance_ms(scenario.config.idle_release_ms.saturating_add(50));
            return false;
        }
        return true;
    }
    if let Some(arrival) = scenario.arrivals.get(next_arrival)
        && arrival.arrive_ms > clock.now_ms()
    {
        let idle_gap = arrival.arrive_ms - clock.now_ms();
        if snap.active_lanes == 0
            && snap.queued_requests == 0
            && snap.weight_phase == WeightPhase::Loaded
            && idle_gap > scenario.config.idle_release_ms.saturating_add(100)
            && next_arrival.is_multiple_of(2)
        {
            let release_tick = clock
                .now_ms()
                .saturating_add(scenario.config.idle_release_ms)
                .saturating_add(10);
            clock.jump_to(release_tick.min(arrival.arrive_ms));
        } else {
            clock.jump_to(arrival.arrive_ms);
        }
        return false;
    }
    clock.advance_ms(5);
    false
}

#[allow(clippy::too_many_arguments)]
fn execute_prefill(
    sched: &mut Scheduler,
    hal: &mut SimHal,
    scenario: &SeedScenario,
    oracles: &mut BTreeMap<RequestId, RequestOracle>,
    prev_ane_state: CircuitState,
    plan: &PrefillPlan,
    rng: &mut SimRng,
    clock: &mut VirtualClock,
) -> Result<(), InvariantViolation> {
    let Some(oracle) = oracles.get(&plan.request_id) else {
        return Err(InvariantViolation::new(
            "missing_prefill_oracle",
            format!("req={}", plan.request_id.0),
            clock.tick(),
            clock.now_ms(),
        ));
    };
    check_prefill_plan(
        plan,
        oracle,
        &scenario.config,
        prev_ane_state,
        &scenario.ane_config,
        clock.tick(),
        clock.now_ms(),
    )?;
    let result = hal.run_prefill(plan, oracle, rng);
    clock.advance_ms(rng.range_u64(3, 25));
    maybe_abort_random_request(sched, hal, scenario, oracles, rng, clock)?;
    let events = sched
        .apply_prefill_result(plan.request_id, result, clock.now_ms())
        .map_err(|err| {
            InvariantViolation::new(
                "apply_prefill_err",
                err.to_string(),
                clock.tick(),
                clock.now_ms(),
            )
        })?;
    verify_events(&events, oracles, clock.tick(), clock.now_ms())
}

fn execute_decode(
    sched: &mut Scheduler,
    hal: &mut SimHal,
    scenario: &SeedScenario,
    oracles: &mut BTreeMap<RequestId, RequestOracle>,
    batch: &DecodeBatchPlan,
    rng: &mut SimRng,
    clock: &mut VirtualClock,
) -> Result<(), InvariantViolation> {
    for lane in &batch.lanes {
        let Some(oracle) = oracles.get(&lane.request_id) else {
            return Err(InvariantViolation::new(
                "missing_decode_oracle",
                format!("req={}", lane.request_id.0),
                clock.tick(),
                clock.now_ms(),
            ));
        };
        check_decode_plan(lane, oracle, clock.tick(), clock.now_ms())?;
    }
    let result = SimHal::run_decode_batch(batch, oracles, rng);
    clock.advance_ms(rng.range_u64(2, 18));
    maybe_abort_random_request(sched, hal, scenario, oracles, rng, clock)?;
    let events = sched
        .apply_decode_result(result, clock.now_ms())
        .map_err(|err| {
            InvariantViolation::new(
                "apply_decode_err",
                err.to_string(),
                clock.tick(),
                clock.now_ms(),
            )
        })?;
    verify_events(&events, oracles, clock.tick(), clock.now_ms())
}

fn submit_due_arrivals(
    sched: &mut Scheduler,
    scenario: &SeedScenario,
    oracles: &mut BTreeMap<RequestId, RequestOracle>,
    next_arrival: &mut usize,
    clock: &VirtualClock,
) -> Result<(), InvariantViolation> {
    while let Some(planned) = scenario.arrivals.get(*next_arrival) {
        if planned.arrive_ms > clock.now_ms() {
            break;
        }
        let req_id = sched
            .submit_request(planned.req.clone(), clock.now_ms())
            .map_err(|err| {
                InvariantViolation::new(
                    "submit_request_err",
                    err.to_string(),
                    clock.tick(),
                    clock.now_ms(),
                )
            })?;
        let oracle = RequestOracle {
            prompt_tokens: planned.req.prompt_tokens.clone(),
            expected_tokens: planned.expected_tokens.clone(),
            expected_finish: planned.expected_finish,
            emitted_tokens: Vec::new(),
            state: OracleState::Pending,
        };
        let _ = oracles.insert(req_id, oracle);
        *next_arrival += 1;
    }
    Ok(())
}

fn maybe_abort_random_request(
    sched: &mut Scheduler,
    hal: &mut SimHal,
    scenario: &SeedScenario,
    oracles: &mut BTreeMap<RequestId, RequestOracle>,
    rng: &mut SimRng,
    clock: &VirtualClock,
) -> Result<(), InvariantViolation> {
    if !rng.chance_bps(scenario.abort_bps) {
        return Ok(());
    }
    let mut candidates = Vec::new();
    for (req_id, oracle) in oracles.iter() {
        if oracle.state == OracleState::Pending {
            let idx = usize::try_from(req_id.0.saturating_sub(1)).unwrap_or(usize::MAX);
            if let Some(planned) = scenario.arrivals.get(idx)
                && planned.abort_allowed
            {
                candidates.push(*req_id);
            }
        }
    }
    if candidates.is_empty() {
        return Ok(());
    }
    let target = candidates[rng.choose_index(candidates.len())];
    let ops = sched.abort_request(target, clock.now_ms()).map_err(|err| {
        InvariantViolation::new(
            "abort_request_err",
            err.to_string(),
            clock.tick(),
            clock.now_ms(),
        )
    })?;
    hal.apply_hal_ops(&ops);
    if let Some(oracle) = oracles.get_mut(&target) {
        oracle.state = OracleState::Aborted;
    }
    Ok(())
}

fn check_seed_disk_prefixes(
    scenario: &SeedScenario,
    rng: &mut SimRng,
    clock: &VirtualClock,
) -> Result<(), InvariantViolation> {
    for arrival in scenario.arrivals.iter().take(4) {
        verify_disk_prefix_checksums(
            &arrival.req.prompt_tokens,
            rng,
            clock.tick(),
            clock.now_ms(),
        )?;
    }
    Ok(())
}

fn verify_seed_coverage(
    snap: &engine_core::scheduler::InvariantSnapshot,
    summary: SimSummary,
    clock: &VirtualClock,
) -> Result<(), InvariantViolation> {
    if snap.total_submitted == 0 {
        return Err(InvariantViolation::new(
            "empty_workload",
            String::from("zero requests submitted"),
            clock.tick(),
            clock.now_ms(),
        ));
    }
    if summary.weights_released == 0 {
        return Err(InvariantViolation::new(
            "idle_release_not_observed",
            String::from("weights never transitioned through ReleaseWeights"),
            clock.tick(),
            clock.now_ms(),
        ));
    }
    Ok(())
}

fn build_scenario(seed: u64, canary: CanaryFlags, rng: &mut SimRng) -> SeedScenario {
    let profile = seed % 4;
    let max_lanes = choose_max_lanes(profile, rng);
    let chunk_choices = [64u32, 128u32, 256u32, 512u32, 1024u32];
    let prefill_chunk_tokens = chunk_choices[rng.choose_index(chunk_choices.len())];
    let ane_min_tokens = 32u32;
    let idle_release_ms = rng.range_u64(400, 1_200);
    let fault_threshold = rng.range_u32(2, 4);
    let cooldown_ms = rng.range_u64(250, 750);
    let dflash_enabled = profile != 3 || rng.chance_bps(7_500);
    let shared_prefixes = build_shared_prefixes(profile, rng);
    let arrivals = build_arrivals(profile, &shared_prefixes, idle_release_ms, rng);
    let max_req_pages = compute_max_request_pages(&arrivals);
    let budget_kv_pages = max_lanes.saturating_mul(max_req_pages).saturating_add(16);
    let max_kv_pages = if !canary.exceed_memory_budget && profile == 2 && rng.chance_bps(4_000) {
        budget_kv_pages
    } else {
        budget_kv_pages.saturating_add(96)
    };
    let max_state_slots = max_lanes.saturating_add(6);
    let kv_page_bytes = 10_000u64;
    let state_slot_bytes = 20_000u64;
    let weights_bytes = 400_000u64;
    let ane_bytes = 100_000u64;
    let metal_budget_bytes = weights_bytes
        .saturating_add(ane_bytes)
        .saturating_add(u64::from(max_state_slots).saturating_mul(state_slot_bytes))
        .saturating_add(u64::from(budget_kv_pages).saturating_mul(kv_page_bytes));
    let config = EngineConfig {
        max_lanes,
        max_kv_pages,
        max_state_slots,
        kv_page_tokens: KV_PAGE_TOKENS,
        prefill_chunk_tokens,
        ane_min_tokens,
        idle_release_ms,
        metal_budget_bytes,
        host_reserve_bytes: 200_000,
        kv_page_bytes,
        state_slot_bytes,
        weights_bytes,
        ane_bytes,
        eos_token_id: EOS_TOKEN,
    };
    let ane_config = AnePolicyConfig {
        enabled: true,
        ane_min_tokens,
        fault_threshold,
        cooldown_ms,
    };
    let abort_bps = if profile == 2 { 1_200 } else { 450 };
    let ane_transient_fault_bps = if profile == 2 { 1_500 } else { 350 };
    SeedScenario {
        config,
        ane_config,
        dflash_enabled,
        arrivals,
        abort_bps,
        ane_transient_fault_bps,
        sustained_fault_start: rng.range_u32(1, 5),
        sustained_fault_len: fault_threshold.saturating_add(2),
    }
}

fn choose_max_lanes(profile: u64, rng: &mut SimRng) -> u32 {
    match profile {
        0 | 1 => rng.range_u32(2, 5),
        2 => rng.range_u32(3, 7),
        _ => rng.range_u32(4, 9),
    }
}

fn build_shared_prefixes(profile: u64, rng: &mut SimRng) -> Vec<Vec<u32>> {
    let count = usize::try_from(rng.range_u32(4, 7)).unwrap_or(5);
    let mut prefixes = Vec::with_capacity(count);
    for idx in 0..count {
        let blocks = match profile {
            1 => rng.range_u32(16, 129),
            0 => rng.range_u32(16, 33),
            _ => rng.range_u32(16, 49),
        };
        let len = blocks.saturating_mul(KV_PAGE_TOKENS);
        let tag = u32::try_from(idx + 1).unwrap_or(1);
        prefixes.push(make_token_sequence(tag, len, rng));
    }
    prefixes
}

fn build_arrivals(
    profile: u64,
    prefixes: &[Vec<u32>],
    idle_release_ms: u64,
    rng: &mut SimRng,
) -> Vec<PlannedArrival> {
    let mut arrivals = Vec::new();
    let mut cursor_ms = 1_000u64;
    push_shared_wave(&mut arrivals, &prefixes[0], cursor_ms, 3, true, rng);
    cursor_ms = cursor_ms.saturating_add(rng.range_u64(20, 80));
    for (idx, prefix) in prefixes.iter().enumerate().skip(1) {
        let fanout = if profile == 1 && idx == 1 {
            rng.range_u32(4, 9)
        } else {
            rng.range_u32(2, 4)
        };
        push_shared_wave(&mut arrivals, prefix, cursor_ms, fanout, true, rng);
        cursor_ms = cursor_ms.saturating_add(rng.range_u64(15, 90));
    }
    let extra_distinct = usize::try_from(rng.range_u32(8, 13)).unwrap_or(10);
    for idx in 0..extra_distinct {
        let blocks = match profile {
            1 => rng.range_u32(32, 97),
            _ => rng.range_u32(20, 44),
        };
        let len = blocks
            .saturating_mul(KV_PAGE_TOKENS)
            .saturating_add(rng.range_u32(1, KV_PAGE_TOKENS));
        let tag = u32::try_from(100 + idx).unwrap_or(100);
        let prompt = make_token_sequence(tag, len, rng);
        let arrive = cursor_ms;
        arrivals.push(make_arrival(prompt, arrive, true, rng));
        cursor_ms = cursor_ms.saturating_add(rng.range_u64(5, 45));
    }
    let gap1 = idle_release_ms.saturating_add(rng.range_u64(300, 900));
    cursor_ms = cursor_ms.saturating_add(gap1);
    let post_idle_prompt = extend_prefix(&prefixes[0], rng.range_u32(12, 96), rng);
    arrivals.push(make_arrival(post_idle_prompt, cursor_ms, false, rng));
    let gap2 = idle_release_ms.saturating_add(rng.range_u64(400, 1_100));
    cursor_ms = cursor_ms.saturating_add(gap2);
    let boundary_prompt = extend_prefix(&prefixes[1], rng.range_u32(16, 80), rng);
    arrivals.push(make_arrival(boundary_prompt, cursor_ms, false, rng));
    arrivals.sort_by_key(|a| a.arrive_ms);
    arrivals
}

fn push_shared_wave(
    out: &mut Vec<PlannedArrival>,
    prefix: &[u32],
    start_ms: u64,
    fanout: u32,
    abort_allowed: bool,
    rng: &mut SimRng,
) {
    let root_suffix = rng.range_u32(16, 96);
    let root_prompt = extend_prefix(prefix, root_suffix, rng);
    out.push(make_arrival(root_prompt, start_ms, false, rng));
    let mut t = start_ms.saturating_add(rng.range_u64(15, 60));
    for idx in 1..fanout {
        let suffix_len = rng.range_u32(8, 160);
        let prompt = extend_prefix(prefix, suffix_len, rng);
        let allow_abort = abort_allowed && idx > 1;
        out.push(make_arrival(prompt, t, allow_abort, rng));
        t = t.saturating_add(rng.range_u64(0, 25));
    }
}

fn make_token_sequence(tag: u32, len: u32, rng: &mut SimRng) -> Vec<u32> {
    assert!(len > 0);
    let cap = usize::try_from(len).unwrap_or(32);
    let mut out = Vec::with_capacity(cap);
    let base = tag.saturating_mul(10_000);
    for pos in 0..len {
        let tok = base
            .saturating_add(rng.range_u32(1, 5_000))
            .saturating_add(pos % 17);
        let safe_tok = if tok == EOS_TOKEN || tok == STOP_TOKEN_ALT {
            tok.saturating_add(7)
        } else {
            tok
        };
        out.push(safe_tok);
    }
    out
}

fn extend_prefix(prefix: &[u32], suffix_len: u32, rng: &mut SimRng) -> Vec<u32> {
    let mut prompt = Vec::with_capacity(prefix.len() + usize::try_from(suffix_len).unwrap_or(0));
    prompt.extend_from_slice(prefix);
    for _ in 0..suffix_len {
        let tok = rng.range_u32(20_000, 140_000);
        prompt.push(tok);
    }
    prompt
}

fn make_arrival(
    prompt: Vec<u32>,
    arrive_ms: u64,
    abort_allowed: bool,
    rng: &mut SimRng,
) -> PlannedArrival {
    let max_tokens = rng.range_u32(6, 28);
    let use_custom_stop = rng.chance_bps(3_000);
    let stop_tokens = if use_custom_stop {
        vec![STOP_TOKEN_ALT]
    } else {
        Vec::new()
    };
    let sampling = SamplingParams {
        temperature: if rng.chance_bps(5_000) { 0.0 } else { 0.7 },
        top_k: rng.range_u32(10, 80),
        top_p: if rng.chance_bps(5_000) { 1.0 } else { 0.9 },
        seed: rng.next_u64(),
    };
    let (expected_tokens, expected_finish) =
        build_expected_tokens(&prompt, max_tokens, &stop_tokens, rng);
    PlannedArrival {
        arrive_ms,
        req: SubmitRequest {
            prompt_tokens: prompt,
            max_tokens,
            sampling,
            stop_tokens,
            prefix_hints: Vec::new(),
        },
        expected_tokens,
        expected_finish,
        abort_allowed,
    }
}

fn build_expected_tokens(
    prompt: &[u32],
    max_tokens: u32,
    stop_tokens: &[u32],
    rng: &mut SimRng,
) -> (Vec<u32>, FinishReason) {
    assert!(max_tokens >= 1);
    let stop_early = max_tokens >= 5 && rng.chance_bps(3_000);
    let target_len = if stop_early {
        rng.range_u32(3, max_tokens)
    } else {
        max_tokens
    };
    let cap = usize::try_from(target_len).unwrap_or(1);
    let mut out = Vec::with_capacity(cap);
    let copy_pld = prompt.len() >= 16 && rng.chance_bps(4_000);
    let pld_start = if copy_pld {
        rng.choose_index(prompt.len().saturating_sub(12))
    } else {
        0
    };
    for idx in 0..target_len {
        if stop_early && idx + 1 == target_len {
            let stop_tok = if !stop_tokens.is_empty() && rng.chance_bps(5_000) {
                stop_tokens[0]
            } else {
                EOS_TOKEN
            };
            out.push(stop_tok);
            return (out, FinishReason::Stop);
        }
        let idx_u = usize::try_from(idx).unwrap_or(0);
        let tok = if copy_pld && pld_start + idx_u < prompt.len() {
            prompt[pld_start + idx_u]
        } else {
            rng.range_u32(100, 90_000)
        };
        let safe = if tok == EOS_TOKEN || stop_tokens.contains(&tok) {
            tok.saturating_add(13)
        } else {
            tok
        };
        out.push(safe);
    }
    (out, FinishReason::Length)
}

fn compute_max_request_pages(arrivals: &[PlannedArrival]) -> u32 {
    let mut max_pages: u32 = 1;
    for item in arrivals {
        let total_tokens = u32::try_from(item.req.prompt_tokens.len())
            .unwrap_or(0)
            .saturating_add(item.req.max_tokens)
            .saturating_add(MAX_DRAFT_TOKENS);
        let pages = total_tokens.div_ceil(KV_PAGE_TOKENS);
        if pages > max_pages {
            max_pages = pages;
        }
    }
    max_pages
}
