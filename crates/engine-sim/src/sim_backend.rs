use crate::device::{Device, extend_chains};
use crate::disk::Disk;
use crate::invariants::{
    InvariantViolation, OracleState, RequestOracle, check_decode_plan,
    check_end_of_seed_invariants, check_prefill_plan, check_tick_invariants,
    verify_disk_prefix_checksums, verify_events,
};
use crate::progress::Progress;
use crate::rng::{SimRng, VirtualClock};
use engine_core::CanaryFlags;
use engine_core::ane_policy::{AnePolicyConfig, CircuitState};
use engine_core::disk_index::MIN_SPILL_TOKENS;
use engine_core::reasoning::ReasoningLimit;
use engine_core::scheduler::{
    DecodeBatchPlan, DecodeBatchResult, DecodeLanePlan, DecodeLaneResult, HalOp, PrefillPlan,
    PrefillResult, Scheduler, SchedulerAction, SubmitRequest,
};
use engine_core::speculator::DraftStrategy;
use engine_core::types::{
    CoreError, EngineConfig, FinishReason, KV_PAGE_TOKENS, MAX_DRAFT_TOKENS, RequestId,
    SamplingParams, WeightPhase,
};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Outside every range the generated prompts and outputs draw from.
const REASONING_CLOSE: u32 = 200_001;
const MAX_TICKS_PER_SEED: u64 = 40_000;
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
    ssd_enabled: bool,
    disk_bytes: u64,
    arrivals: Vec<PlannedArrival>,
    /// Client disconnects while a HAL call runs, and between any two scheduler actions.
    abort_bps: u32,
    tick_abort_bps: u32,
    hal_failure_bps: u32,
    weight_failure_bps: u32,
    ane_unused_bps: u32,
    ane_transient_fault_bps: u32,
    sustained_fault_start: u32,
    sustained_fault_len: u32,
}

/// What a sweep exercised, so a workload that stops reaching a path shows up as a zero.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Coverage {
    completed: u64,
    aborted: u64,
    preempted: u64,
    ssd_hydrated: u64,
    spilled: u64,
    hal_failures: u64,
    weight_op_failures: u64,
    prefix_promises_kept: u64,
    queued_prefix_evictions: u64,
    weights_released: u64,
    async_ops_queued: u64,
    max_async_depth: u64,
}

impl Coverage {
    fn fields(&self) -> [(&'static str, u64); 12] {
        [
            ("completed", self.completed),
            ("aborted", self.aborted),
            ("preempted", self.preempted),
            ("ssd_hydrated", self.ssd_hydrated),
            ("spilled", self.spilled),
            ("hal_failures", self.hal_failures),
            ("weight_op_failures", self.weight_op_failures),
            ("prefix_promises_kept", self.prefix_promises_kept),
            ("queued_prefix_evictions", self.queued_prefix_evictions),
            ("weights_released", self.weights_released),
            ("async_ops_queued", self.async_ops_queued),
            ("max_async_depth", self.max_async_depth),
        ]
    }

    pub(crate) fn add(&mut self, other: &Self) {
        self.completed += other.completed;
        self.aborted += other.aborted;
        self.preempted += other.preempted;
        self.ssd_hydrated += other.ssd_hydrated;
        self.spilled += other.spilled;
        self.hal_failures += other.hal_failures;
        self.weight_op_failures += other.weight_op_failures;
        self.prefix_promises_kept += other.prefix_promises_kept;
        self.queued_prefix_evictions += other.queued_prefix_evictions;
        self.weights_released += other.weights_released;
        self.async_ops_queued += other.async_ops_queued;
        self.max_async_depth = self.max_async_depth.max(other.max_async_depth);
    }

    pub(crate) fn report(&self) -> String {
        let mut line = String::from("COVERAGE");
        for (name, value) in self.fields() {
            let _ = write!(line, " {name}={value}");
        }
        line.push('\n');
        line
    }
}

struct Sim<'a> {
    scenario: &'a SeedScenario,
    sched: Scheduler,
    device: Device,
    disk: Option<Disk>,
    oracles: BTreeMap<RequestId, RequestOracle>,
    next_arrival: usize,
    ane_calls: u32,
    progress: Progress,
    coverage: Coverage,
    rng: SimRng,
    clock: VirtualClock,
}

pub(crate) fn run_seed(seed: u64, canary: CanaryFlags) -> Result<Coverage, InvariantViolation> {
    let mut rng = SimRng::new(seed);
    let scenario = build_scenario(seed, canary, &mut rng);
    let clock = VirtualClock::new(1_000);
    let sched = Scheduler::new(
        scenario.config,
        scenario.ane_config,
        scenario.dflash_enabled,
        canary,
        clock.now_ms(),
    )
    .map_err(|err| InvariantViolation::new("scheduler_init_error", err.to_string(), 0, 1_000))?;
    check_seed_disk_prefixes(&scenario, &mut rng, &clock)?;
    let mut sim = Sim {
        scenario: &scenario,
        sched,
        device: Device::new(
            scenario.config.max_state_slots,
            scenario.config.max_kv_pages,
        ),
        disk: scenario.ssd_enabled.then(|| {
            Disk::new(
                scenario.disk_bytes,
                scenario.config.kv_page_bytes,
                scenario.config.state_slot_bytes,
            )
        }),
        oracles: BTreeMap::new(),
        next_arrival: 0,
        ane_calls: 0,
        progress: Progress::new(scenario.config.max_lanes, clock.now_ms()),
        coverage: Coverage::default(),
        rng,
        clock,
    };
    sim.run()?;
    sim.finish()
}

impl Sim<'_> {
    fn fail(&self, kind: &'static str, detail: impl Into<String>) -> InvariantViolation {
        InvariantViolation::new(kind, detail.into(), self.clock.tick(), self.clock.now_ms())
    }

    fn core_err(&self, kind: &'static str) -> impl Fn(CoreError) -> InvariantViolation + use<> {
        let (tick, now_ms) = (self.clock.tick(), self.clock.now_ms());
        move |err| InvariantViolation::new(kind, err.to_string(), tick, now_ms)
    }

    fn check_tick(&self) -> Result<(), InvariantViolation> {
        check_tick_invariants(
            &self.sched.snapshot_invariants(),
            &self.scenario.config,
            &self.scenario.ane_config,
            self.clock.tick(),
            self.clock.now_ms(),
        )
    }

    fn run(&mut self) -> Result<(), InvariantViolation> {
        while self.clock.tick() < MAX_TICKS_PER_SEED {
            self.submit_due_arrivals()?;
            self.maybe_abort(self.scenario.tick_abort_bps)?;
            self.use_disk()?;
            self.check_tick()?;
            let prev_ane_state = self.sched.snapshot_invariants().ane_stats.state;
            let action = self.sched.next_action(self.clock.now_ms());
            self.check_tick()?;
            self.progress.on_action(
                &self.sched,
                &self.oracles,
                &action,
                self.clock.tick(),
                self.clock.now_ms(),
            )?;
            if self.execute(action, prev_ane_state)? {
                return Ok(());
            }
            self.check_tick()?;
        }
        Err(self.starvation())
    }

    fn finish(mut self) -> Result<Coverage, InvariantViolation> {
        self.device
            .drain()
            .map_err(|detail| self.fail("async_drain_error", detail))?;
        self.check_tick()?;
        let snap = self.sched.snapshot_invariants();
        check_end_of_seed_invariants(&snap, &self.oracles, self.clock.tick(), self.clock.now_ms())?;
        if snap.total_submitted == 0 {
            return Err(self.fail("empty_workload", "zero requests submitted"));
        }
        if self.coverage.weights_released == 0 {
            return Err(self.fail(
                "idle_release_not_observed",
                "weights never transitioned through ReleaseWeights",
            ));
        }
        Ok(Coverage {
            completed: snap.total_completed,
            aborted: snap.total_aborted,
            preempted: snap.total_preempted,
            prefix_promises_kept: self.progress.promises_kept,
            queued_prefix_evictions: snap.total_queued_prefix_evictions,
            async_ops_queued: self.device.async_ops_queued(),
            max_async_depth: u64::try_from(self.device.max_async_depth()).unwrap_or(u64::MAX),
            ..self.coverage
        })
    }

    fn starvation(&self) -> InvariantViolation {
        let snap = self.sched.snapshot_invariants();
        self.fail(
            "starvation_tick_limit",
            format!(
                "active={} queued={} phase={:?} kv={}/{}/{} gdn={}/{}/{} preempted={}",
                snap.active_lanes,
                snap.queued_requests,
                snap.weight_phase,
                snap.kv_stats.free_pages,
                snap.kv_stats.pinned_pages,
                snap.kv_stats.cached_pages,
                snap.gdn_stats.free_slots,
                snap.gdn_stats.active_slots,
                snap.gdn_stats.checkpoint_slots,
                snap.total_preempted,
            ),
        )
    }

    /// Runs one action the way the server's worker thread does. Returns true when the seed is over.
    fn execute(
        &mut self,
        action: SchedulerAction,
        prev_ane_state: CircuitState,
    ) -> Result<bool, InvariantViolation> {
        match action {
            SchedulerAction::Idle => return Ok(self.idle()),
            SchedulerAction::ReleaseWeights => {
                let delay = self.rng.range_u64(5, 25);
                self.clock.advance_ms(delay);
                if self.weight_op_fails() {
                    return Ok(false);
                }
                self.device
                    .drain()
                    .map_err(|detail| self.fail("async_drain_error", detail))?;
                let result = self.sched.apply_weights_released(self.clock.now_ms());
                result.map_err(self.core_err("release_weights_err"))?;
                self.coverage.weights_released += 1;
            }
            SchedulerAction::RestoreWeights => {
                let delay = self.rng.range_u64(10, 40);
                self.clock.advance_ms(delay);
                if self.weight_op_fails() {
                    return Ok(false);
                }
                let result = self.sched.apply_weights_restored(self.clock.now_ms());
                result.map_err(self.core_err("restore_weights_err"))?;
            }
            SchedulerAction::CopyStateSlot { src_slot, dst_slot } => {
                self.device.copy_slot(src_slot, dst_slot);
                self.clock.advance_ms(1);
            }
            SchedulerAction::RunPrefill(plan) => self.prefill(&plan, prev_ane_state)?,
            SchedulerAction::RunDecodeBatch(batch) => self.decode(&batch)?,
        }
        Ok(false)
    }

    /// The server only acknowledges a weight operation the HAL reports as done.
    fn weight_op_fails(&mut self) -> bool {
        let fails = self.rng.chance_bps(self.scenario.weight_failure_bps);
        self.coverage.weight_op_failures += u64::from(fails);
        fails
    }

    fn idle(&mut self) -> bool {
        let snap = self.sched.snapshot_invariants();
        let config = &self.scenario.config;
        let has_work = snap.active_lanes > 0 || snap.queued_requests > 0;
        let transitioning = matches!(
            snap.weight_phase,
            WeightPhase::Releasing | WeightPhase::Restoring
        );
        if transitioning {
            self.clock.advance_ms(200);
            return false;
        }
        let Some(arrival) = self.scenario.arrivals.get(self.next_arrival) else {
            if !has_work && snap.weight_phase == WeightPhase::Released {
                return true;
            }
            self.clock
                .advance_ms(config.idle_release_ms.saturating_add(50));
            return false;
        };
        let now = self.clock.now_ms();
        let idle_gap = arrival.arrive_ms.saturating_sub(now);
        if snap.weight_phase == WeightPhase::Loaded
            && idle_gap > config.idle_release_ms.saturating_add(100)
            && self.next_arrival.is_multiple_of(2)
        {
            let release_at = now
                .saturating_add(config.idle_release_ms)
                .saturating_add(10);
            self.clock.jump_to(release_at.min(arrival.arrive_ms));
        } else {
            self.clock.jump_to(arrival.arrive_ms);
        }
        false
    }

    fn oracle(&self, id: RequestId) -> Result<&RequestOracle, InvariantViolation> {
        self.oracles
            .get(&id)
            .ok_or_else(|| self.fail("missing_oracle", format!("req={}", id.0)))
    }

    fn prefill(
        &mut self,
        plan: &PrefillPlan,
        prev_ane_state: CircuitState,
    ) -> Result<(), InvariantViolation> {
        let oracle = self.oracle(plan.request_id)?;
        check_prefill_plan(
            plan,
            oracle,
            &self.scenario.config,
            prev_ane_state,
            &self.scenario.ane_config,
            self.clock.tick(),
            self.clock.now_ms(),
        )?;
        let next_token = if plan.want_logits {
            oracle.remaining_expected().first().copied()
        } else {
            Some(0)
        };
        let Some(next_token) = next_token else {
            return Err(self.fail("prefill_past_end", format!("req={}", plan.request_id.0)));
        };
        if plan.reset_state {
            self.device.reset_slot(plan.slot_id);
        }
        let start = usize::try_from(plan.start_pos).unwrap_or(usize::MAX);
        let check_res = {
            let Some(oracle) = self.oracles.get(&plan.request_id) else {
                return Err(self.fail("missing_oracle", format!("req={}", plan.request_id.0)));
            };
            self.device.check(
                plan.slot_id,
                &plan.kv_pages,
                &oracle.sequence,
                &oracle.chains,
                start,
            )
        };
        check_res.map_err(|detail| {
            self.fail(
                "prefill_from_wrong_state",
                format!("req={} {detail}", plan.request_id.0),
            )
        })?;
        let ran = if let Some(cp) = plan.inline_checkpoint {
            let off = usize::try_from(cp.token_offset).unwrap_or(usize::MAX);
            if off == 0 || off >= plan.tokens.len() {
                Err(format!(
                    "invalid inline checkpoint offset {off} for chunk len {}",
                    plan.tokens.len()
                ))
            } else if plan.want_logits {
                self.device
                    .run(plan.slot_id, &plan.kv_pages, &plan.tokens[..off])
                    .and_then(|()| {
                        self.device.copy_slot(plan.slot_id, cp.slot_id);
                        self.device
                            .run(plan.slot_id, &plan.kv_pages, &plan.tokens[off..])
                    })
            } else {
                self.device
                    .enqueue_run(plan.slot_id, &plan.kv_pages, &plan.tokens[..off]);
                self.device.copy_slot(plan.slot_id, cp.slot_id);
                self.device
                    .enqueue_run(plan.slot_id, &plan.kv_pages, &plan.tokens[off..]);
                Ok(())
            }
        } else if plan.want_logits {
            self.device.run(plan.slot_id, &plan.kv_pages, &plan.tokens)
        } else {
            self.device
                .enqueue_run(plan.slot_id, &plan.kv_pages, &plan.tokens);
            Ok(())
        };
        ran.map_err(|detail| self.fail("prefill_write_error", detail))?;
        let delay = self.rng.range_u64(3, 25);
        self.clock.advance_ms(delay);
        if self.rng.chance_bps(self.scenario.hal_failure_bps) {
            self.device.poison(
                plan.slot_id,
                &plan.kv_pages,
                start / usize::try_from(KV_PAGE_TOKENS).unwrap_or(32),
            );
            self.fail_requests(&[plan.request_id])?;
            let dummy = PrefillResult {
                next_token: EOS_TOKEN,
                ane_used: false,
                ane_faulted: false,
                gpu_us: 0,
                ane_us: 0,
            };
            let _ = self
                .sched
                .apply_prefill_result(plan.request_id, dummy, self.clock.now_ms());
            return Ok(());
        }
        let result = self.ane_verdict(plan, next_token);
        self.maybe_abort(self.scenario.abort_bps)?;
        let applied = self
            .sched
            .apply_prefill_result(plan.request_id, result, self.clock.now_ms());
        let events = applied.map_err(self.core_err("apply_prefill_err"))?;
        self.persist_ssd_checkpoint()?;
        self.check_registered(plan)?;
        verify_events(
            &events,
            &mut self.oracles,
            self.clock.tick(),
            self.clock.now_ms(),
        )
    }

    fn ane_verdict(&mut self, plan: &PrefillPlan, next_token: u32) -> PrefillResult {
        let chunk_us = u64::try_from(plan.tokens.len()).unwrap_or(1) * 12;
        let mut result = PrefillResult {
            next_token,
            ane_used: false,
            ane_faulted: false,
            gpu_us: chunk_us,
            ane_us: 0,
        };
        if !plan.use_ane || self.rng.chance_bps(self.scenario.ane_unused_bps) {
            return result;
        }
        let call = self.ane_calls;
        self.ane_calls += 1;
        let first = self.scenario.sustained_fault_start;
        let sustained = (first..first + self.scenario.sustained_fault_len).contains(&call);
        if sustained || self.rng.chance_bps(self.scenario.ane_transient_fault_bps) {
            result.ane_faulted = true;
        } else {
            result.ane_used = true;
            result.gpu_us = 0;
            result.ane_us = (chunk_us / 2).max(10);
        }
        result
    }

    /// Every full block a request has prefilled must be reusable by the next turn.
    fn check_registered(&self, plan: &PrefillPlan) -> Result<(), InvariantViolation> {
        let still_active = self
            .sched
            .request_phase(plan.request_id)
            .is_some_and(engine_core::types::RequestPhase::is_active);
        if !still_active {
            return Ok(());
        }
        let oracle = self.oracle(plan.request_id)?;
        let end = usize::try_from(plan.start_pos).unwrap_or(0) + plan.tokens.len();
        let resident = self.sched.resident_prefix_len(&oracle.sequence[..end]);
        let full = u32::try_from(end).unwrap_or(0) / KV_PAGE_TOKENS * KV_PAGE_TOKENS;
        if resident < full {
            return Err(self.fail(
                "prefix_not_cached",
                format!(
                    "req={} prefilled {full} tokens but only {resident} are cached",
                    plan.request_id.0
                ),
            ));
        }
        Ok(())
    }

    fn decode(&mut self, batch: &DecodeBatchPlan) -> Result<(), InvariantViolation> {
        let mut lanes = Vec::with_capacity(batch.lanes.len());
        for lane in &batch.lanes {
            let Some(oracle) = self.oracles.get(&lane.request_id) else {
                return Err(self.fail("missing_oracle", format!("req={}", lane.request_id.0)));
            };
            check_decode_plan(
                lane,
                oracle,
                &self.scenario.config,
                self.clock.tick(),
                self.clock.now_ms(),
            )?;
            let pos = usize::try_from(lane.pos).unwrap_or(usize::MAX);
            self.device
                .check(
                    lane.slot_id,
                    &lane.kv_pages,
                    &oracle.sequence,
                    &oracle.chains,
                    pos,
                )
                .map_err(|detail| {
                    self.fail(
                        "decode_from_wrong_state",
                        format!("req={} {detail}", lane.request_id.0),
                    )
                })?;
            let result = decode_lane(lane, oracle, &mut self.rng);
            // The anchor and every accepted draft enter the state; the last emitted token does not.
            let mut fed = vec![lane.anchor_token];
            fed.extend_from_slice(&result.emitted_tokens[..result.emitted_tokens.len() - 1]);
            self.device
                .run(lane.slot_id, &lane.kv_pages, &fed)
                .map_err(|detail| self.fail("decode_write_error", detail))?;
            lanes.push(result);
        }
        let delay = self.rng.range_u64(2, 18);
        self.clock.advance_ms(delay);
        if self.rng.chance_bps(self.scenario.hal_failure_bps) {
            let ids: Vec<RequestId> = batch.lanes.iter().map(|lane| lane.request_id).collect();
            for lane in &batch.lanes {
                self.device.poison(lane.slot_id, &lane.kv_pages, usize::MAX);
            }
            self.fail_requests(&ids)?;
            let empty = DecodeBatchResult {
                lanes: Vec::new(),
                gpu_us: 0,
            };
            let _ = self.sched.apply_decode_result(empty, self.clock.now_ms());
            return Ok(());
        }
        self.maybe_abort(self.scenario.abort_bps)?;
        let gpu_us = 40 * u64::try_from(lanes.len()).unwrap_or(1);
        let applied = self
            .sched
            .apply_decode_result(DecodeBatchResult { lanes, gpu_us }, self.clock.now_ms());
        let events = applied.map_err(self.core_err("apply_decode_err"))?;
        verify_events(
            &events,
            &mut self.oracles,
            self.clock.tick(),
            self.clock.now_ms(),
        )
    }

    fn submit_due_arrivals(&mut self) -> Result<(), InvariantViolation> {
        while let Some(planned) = self.scenario.arrivals.get(self.next_arrival) {
            if planned.arrive_ms > self.clock.now_ms() {
                break;
            }
            // A prefix may also be loaded as soon as its request arrives, with slot copies pending.
            if self.rng.chance_bps(3_000)
                && let Some(disk) = self.disk.as_mut()
            {
                let (prompt, now) = (&planned.req.prompt_tokens, self.clock.now_ms());
                let loaded = disk.load(&mut self.device, &mut self.sched, prompt, now, || false);
                self.coverage.ssd_hydrated += u64::from(!loaded.is_empty());
                self.check_tick()?;
            }
            let cached = self
                .sched
                .find_ram_prefix_match_len(&planned.req.prompt_tokens);
            let submitted = self
                .sched
                .submit_request(planned.req.clone(), self.clock.now_ms());
            let id = submitted.map_err(self.core_err("submit_request_err"))?;
            let snap = self.sched.snapshot_invariants();
            self.progress.on_submit(id, cached, &snap);
            let oracle = RequestOracle::new(
                planned.req.prompt_tokens.clone(),
                planned.expected_tokens.clone(),
                planned.expected_finish,
            );
            let _ = self.oracles.insert(id, oracle);
            self.next_arrival += 1;
        }
        Ok(())
    }

    /// Mirrors the server: before each action, save what it would evict and load what it can use.
    fn use_disk(&mut self) -> Result<(), InvariantViolation> {
        let Some(mut disk) = self.disk.take() else {
            return Ok(());
        };
        let saved = disk.save_spills(&mut self.device, &mut self.sched, |device, spill| {
            let mut chains = Vec::new();
            extend_chains(&mut chains, &spill.tokens);
            let len = spill.tokens.len();
            device.check(spill.slot_id, &spill.kv_pages, &spill.tokens, &chains, len)
        });
        let saved = saved.map_err(|detail| self.fail("spill_wrong_state", detail))?;
        self.coverage.spilled += u64::try_from(saved.len()).unwrap_or(0);
        self.check_tick()?;
        let (rng, now) = (&mut self.rng, self.clock.now_ms());
        let loaded = disk.load_next(&mut self.device, &mut self.sched, now, || {
            rng.chance_bps(1_000)
        });
        self.coverage.ssd_hydrated += u64::from(!loaded.is_empty());
        self.disk = Some(disk);
        Ok(())
    }

    fn persist_ssd_checkpoint(&mut self) -> Result<(), InvariantViolation> {
        let Some(save) = self.sched.take_pending_ssd_save() else {
            return Ok(());
        };
        let Some(mut disk) = self.disk.take() else {
            return Ok(());
        };
        let len = usize::try_from(save.token_len).unwrap_or(usize::MAX);
        let owner = self.oracles.values().find(|oracle| {
            oracle.state == OracleState::Pending
                && oracle.sequence.len() >= len
                && oracle.chains.get(len / 32) == Some(&save.prefix_hash)
        });
        let Some(oracle) = owner else {
            return Err(self.fail("ssd_save_without_owner", format!("tokens={len}")));
        };
        let check_res = self.device.check(
            save.slot_id,
            &save.kv_pages,
            &oracle.sequence,
            &oracle.chains,
            len,
        );
        let tokens = oracle.sequence[..len].to_vec();
        check_res.map_err(|detail| self.fail("ssd_save_wrong_state", detail))?;
        let min_new = MIN_SPILL_TOKENS.min(save.token_len);
        let _ = disk.store(
            &mut self.device,
            &tokens,
            save.slot_id,
            &save.kv_pages,
            min_new,
        );
        self.disk = Some(disk);
        Ok(())
    }

    fn maybe_abort(&mut self, bps: u32) -> Result<(), InvariantViolation> {
        if !self.rng.chance_bps(bps) {
            return Ok(());
        }
        let mut candidates = Vec::new();
        for (id, oracle) in &self.oracles {
            let idx = usize::try_from(id.0.saturating_sub(1)).unwrap_or(usize::MAX);
            let planned = self.scenario.arrivals.get(idx);
            if oracle.state == OracleState::Pending && planned.is_some_and(|p| p.abort_allowed) {
                candidates.push(*id);
            }
        }
        if candidates.is_empty() {
            return Ok(());
        }
        let target = candidates[self.rng.choose_index(candidates.len())];
        self.abort(target)
    }

    fn abort(&mut self, id: RequestId) -> Result<(), InvariantViolation> {
        self.progress.on_abort(&self.sched.snapshot_invariants());
        let aborted = self.sched.abort_request(id, self.clock.now_ms());
        let ops = aborted.map_err(self.core_err("abort_request_err"))?;
        for op in ops {
            match op {
                HalOp::ResetSlot { slot_id } => self.device.reset_slot(slot_id),
                HalOp::CopySlot { src_slot, dst_slot } => {
                    self.device.copy_slot(src_slot, dst_slot);
                }
                HalOp::ReleaseWeights | HalOp::RestoreWeights => {}
            }
        }
        if let Some(oracle) = self.oracles.get_mut(&id) {
            oracle.state = OracleState::Aborted;
        }
        Ok(())
    }

    /// The server fails every request in a HAL call that errored, then reports an empty result.
    fn fail_requests(&mut self, ids: &[RequestId]) -> Result<(), InvariantViolation> {
        self.coverage.hal_failures += 1;
        ids.iter().try_for_each(|id| self.abort(*id))
    }
}

fn decode_lane(
    lane: &DecodeLanePlan,
    oracle: &RequestOracle,
    rng: &mut SimRng,
) -> DecodeLaneResult {
    let remaining = oracle.remaining_expected();
    assert!(!remaining.is_empty());
    let last = remaining.len() - 1;
    let (draft_len, accepted) = match lane.draft_strategy {
        DraftStrategy::None => (0, 0),
        DraftStrategy::Pld => {
            let pairs = lane.draft_tokens.iter().zip(&remaining[..last]);
            let accepted = pairs.take_while(|(draft, real)| draft == real).count();
            (lane.draft_tokens.len(), accepted)
        }
        DraftStrategy::DFlash2 { horizon } => {
            let drafted = usize::try_from(horizon.min(MAX_DRAFT_TOKENS)).unwrap_or(0);
            let most = last.min(drafted);
            let accepted = if most == 0 || rng.chance_bps(3_500) {
                0
            } else {
                rng.choose_index(most + 1)
            };
            (drafted, accepted)
        }
    };
    DecodeLaneResult {
        request_id: lane.request_id,
        draft_len: u32::try_from(draft_len).unwrap_or(0),
        accepted_count: u32::try_from(accepted).unwrap_or(0),
        emitted_tokens: remaining[..=accepted].to_vec(),
    }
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
    let mut arrivals = build_arrivals(profile, &shared_prefixes, idle_release_ms, rng);
    add_contention(&mut arrivals, &shared_prefixes, rng);
    let max_req_pages = compute_max_request_pages(&arrivals);
    // Like the server, where one request may use the whole pool: often barely room for the largest.
    let kv_scarce = !canary.exceed_memory_budget && rng.chance_bps(4_000);
    let budget_kv_pages = if kv_scarce {
        max_req_pages.saturating_add(rng.range_u32(0, max_req_pages))
    } else {
        max_lanes.saturating_mul(max_req_pages).saturating_add(16)
    };
    if kv_scarce {
        add_kv_hogs(&mut arrivals, budget_kv_pages, rng);
    }
    let max_kv_pages = if !canary.exceed_memory_budget && profile == 2 && rng.chance_bps(4_000) {
        budget_kv_pages
    } else {
        budget_kv_pages.saturating_add(96)
    };
    let slot_choices = [max_lanes, max_lanes + 2, max_lanes + 6, max_lanes * 2];
    let max_state_slots = slot_choices[rng.choose_index(slot_choices.len())];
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
    let abort_bps = if profile == 2 { 400 } else { 150 };
    let ane_transient_fault_bps = if profile == 2 { 1_500 } else { 350 };
    let hal_failure_bps = if rng.chance_bps(3_000) { 60 } else { 0 };
    let weight_failure_bps = if rng.chance_bps(3_000) { 5_000 } else { 0 };
    SeedScenario {
        config,
        ane_config,
        dflash_enabled,
        ssd_enabled: rng.chance_bps(5_000),
        // Often too small for every prefix of the seed.
        disk_bytes: u64::from(budget_kv_pages) * kv_page_bytes * (1 + seed / 4 % 4),
        arrivals,
        abort_bps,
        tick_abort_bps: rng.range_u32(0, 60),
        hal_failure_bps,
        weight_failure_bps,
        ane_unused_bps: if rng.chance_bps(3_000) { 2_000 } else { 0 },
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

/// Workloads that make requests compete: a burst on one prefix, a long prompt among a stream of
/// short ones, and follow-up turns that extend an earlier conversation.
fn add_contention(arrivals: &mut Vec<PlannedArrival>, prefixes: &[Vec<u32>], rng: &mut SimRng) {
    let start = arrivals[0].arrive_ms;
    let span = arrivals[arrivals.len() - 2].arrive_ms - start;
    let mut extra = Vec::new();
    if rng.chance_bps(5_000) {
        let prefix = make_token_sequence(60, KV_PAGE_TOKENS * rng.range_u32(9, 60), rng);
        let at = start + rng.range_u64(0, span / 2);
        for _ in 0..rng.range_u32(2, 10) {
            let suffix = rng.range_u32(1, 120);
            let mut arrival = make_arrival(extend_prefix(&prefix, suffix, rng), at, true, rng);
            arrival.req.prefix_hints = vec![len_u32(&prefix)];
            extra.push(arrival);
        }
    }
    if rng.chance_bps(4_000) {
        let prefix = &prefixes[rng.choose_index(prefixes.len())];
        let mut at = start + rng.range_u64(0, span / 2);
        let long_len = KV_PAGE_TOKENS * rng.range_u32(40, 200) + rng.range_u32(1, 32);
        let long = make_token_sequence(61, long_len, rng);
        extra.push(make_arrival(long, at + 10, false, rng));
        for _ in 0..rng.range_u32(20, 60) {
            let suffix = rng.range_u32(1, 60);
            let mut arrival = make_arrival(extend_prefix(prefix, suffix, rng), at, true, rng);
            arrival.req.prefix_hints = vec![len_u32(prefix)];
            if rng.chance_bps(5_000) {
                cap_output(&mut arrival, 1);
            }
            extra.push(arrival);
            at += rng.range_u64(0, 20);
        }
    }
    for _ in 0..rng.range_u32(0, 5) {
        let earlier = &arrivals[rng.choose_index(arrivals.len())];
        let mut history = earlier.req.prompt_tokens.clone();
        history.extend(earlier.expected_tokens.iter().filter(|t| **t != EOS_TOKEN));
        let at = earlier.arrive_ms + rng.range_u64(50, 2_000);
        let suffix = rng.range_u32(4, 200);
        let mut arrival = make_arrival(extend_prefix(&history, suffix, rng), at, true, rng);
        arrival.req.prefix_hints = vec![len_u32(&history) / KV_PAGE_TOKENS * KV_PAGE_TOKENS];
        extra.push(arrival);
    }
    arrivals.extend(extra);
    arrivals.sort_by_key(|arrival| arrival.arrive_ms);
}

/// Requests that each fit the KV pool and together outgrow it, mostly while decoding.
fn add_kv_hogs(arrivals: &mut Vec<PlannedArrival>, pool_pages: u32, rng: &mut SimRng) {
    let largest = compute_max_request_pages(arrivals);
    let count = rng.range_u32(2, 7);
    let wanted = pool_pages.saturating_mul(rng.range_u32(11, 18)) / 10 / count;
    let tokens = wanted.min(largest).saturating_sub(1).max(4) * KV_PAGE_TOKENS;
    let at = arrivals[rng.choose_index(arrivals.len() / 2)].arrive_ms;
    for idx in 0..count {
        let prompt_len = tokens / 10 * rng.range_u32(3, 8);
        let prompt = make_token_sequence(70 + idx, prompt_len, rng);
        let output = tokens - prompt_len - MAX_DRAFT_TOKENS;
        arrivals.push(arrival_with(prompt, at, output, false, rng));
    }
    arrivals.sort_by_key(|arrival| arrival.arrive_ms);
}

fn len_u32(tokens: &[u32]) -> u32 {
    u32::try_from(tokens.len()).unwrap_or(u32::MAX)
}

fn cap_output(arrival: &mut PlannedArrival, max_tokens: u32) {
    let keep = usize::try_from(max_tokens).unwrap_or(1);
    if arrival.expected_tokens.len() > keep {
        arrival.expected_tokens.truncate(keep);
        arrival.expected_finish = FinishReason::Length;
    }
    arrival.req.max_tokens = max_tokens;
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
    arrival_with(prompt, arrive_ms, max_tokens, abort_allowed, rng)
}

fn arrival_with(
    prompt: Vec<u32>,
    arrive_ms: u64,
    max_tokens: u32,
    abort_allowed: bool,
    rng: &mut SimRng,
) -> PlannedArrival {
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
    let (mut expected_tokens, expected_finish) =
        build_expected_tokens(&prompt, max_tokens, &stop_tokens, rng);
    let reasoning = (expected_finish == FinishReason::Length && rng.chance_bps(2_500))
        .then(|| cut_reasoning(&mut expected_tokens, max_tokens, rng))
        .flatten();
    PlannedArrival {
        arrive_ms,
        req: SubmitRequest {
            prompt_tokens: prompt,
            max_tokens,
            sampling,
            stop_tokens,
            prefix_hints: Vec::new(),
            reasoning,
        },
        expected_tokens,
        expected_finish,
        abort_allowed,
    }
}

/// Gives the request a reasoning budget that ends inside its output. The engine must write the
/// wrap-up at exactly that token, however the tokens before it were drafted or batched.
fn cut_reasoning(
    expected: &mut Vec<u32>,
    max_tokens: u32,
    rng: &mut SimRng,
) -> Option<ReasoningLimit> {
    let wrap_up = vec![REASONING_CLOSE + 1, REASONING_CLOSE, REASONING_CLOSE + 2];
    let written = len_u32(&wrap_up);
    let latest = max_tokens.checked_sub(written + 1).filter(|at| *at >= 1)?;
    let at = rng.range_u32(1, latest);
    let _ = expected.splice(
        usize::try_from(at).ok()?..usize::try_from(at).ok()?,
        wrap_up.iter().copied(),
    );
    expected.truncate(usize::try_from(max_tokens).ok()?);
    Some(ReasoningLimit {
        open_token: REASONING_CLOSE - 1,
        close_token: REASONING_CLOSE,
        starts_open: true,
        max_tokens: at,
        wrap_up,
    })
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
