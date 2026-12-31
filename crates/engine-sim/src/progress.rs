//! Watches the scheduler's choices over time: nobody waits forever, no cached work is thrown away.
use crate::invariants::{InvariantViolation, OracleState, RequestOracle};
use engine_core::scheduler::{
    InvariantSnapshot, MAX_REQUEST_BYPASS, PrefillPlan, Scheduler, SchedulerAction,
};
use engine_core::types::{RequestId, RequestPhase, WeightPhase};
use std::collections::BTreeMap;

/// The scheduler protects the cached prefixes of this many requests at the head of the queue.
const PROTECTED_QUEUE_LEN: u32 = 8;
const WEIGHT_OP_STUCK_MS: u64 = 3_000;

#[derive(Debug, Clone, Copy)]
struct PrefixPromise {
    tokens: u32,
    evictions_before: u64,
}

pub(crate) struct Progress {
    max_lanes: u32,
    promises: BTreeMap<RequestId, PrefixPromise>,
    queue_bypass: BTreeMap<RequestId, u32>,
    prefill_bypass: BTreeMap<RequestId, u32>,
    prefills_since_decode: u32,
    preempted_seen: u64,
    weight_phase_since: (WeightPhase, u64),
    pub(crate) promises_kept: u64,
}

type Oracles = BTreeMap<RequestId, RequestOracle>;

fn violation(kind: &'static str, detail: String, tick: u64, now_ms: u64) -> InvariantViolation {
    InvariantViolation::new(kind, detail, tick, now_ms)
}

fn pending_in(
    sched: &Scheduler,
    oracles: &Oracles,
    want: impl Fn(RequestPhase) -> bool,
) -> Vec<RequestId> {
    oracles
        .iter()
        .filter(|(_, oracle)| oracle.state == OracleState::Pending)
        .filter(|(id, _)| sched.request_phase(**id).is_some_and(&want))
        .map(|(id, _)| *id)
        .collect()
}

impl Progress {
    pub(crate) fn new(max_lanes: u32, now_ms: u64) -> Self {
        Self {
            max_lanes,
            promises: BTreeMap::new(),
            queue_bypass: BTreeMap::new(),
            prefill_bypass: BTreeMap::new(),
            prefills_since_decode: 0,
            preempted_seen: 0,
            weight_phase_since: (WeightPhase::Loaded, now_ms),
            promises_kept: 0,
        }
    }

    pub(crate) fn on_submit(&mut self, id: RequestId, cached: u32, snap: &InvariantSnapshot) {
        if cached > 0 && snap.queued_requests <= PROTECTED_QUEUE_LEN {
            let promise = PrefixPromise {
                tokens: cached,
                evictions_before: snap.total_queued_prefix_evictions,
            };
            let _ = self.promises.insert(id, promise);
        }
        let _ = self.queue_bypass.insert(id, 0);
    }

    /// Aborting a lane drops checkpoints whose copy had not run yet; they never became real.
    pub(crate) fn on_abort(&mut self, snap_before: &InvariantSnapshot) {
        if snap_before.pending_slot_copies > 0 {
            self.promises.clear();
        }
    }

    pub(crate) fn on_action(
        &mut self,
        sched: &Scheduler,
        oracles: &Oracles,
        action: &SchedulerAction,
        tick: u64,
        now_ms: u64,
    ) -> Result<(), InvariantViolation> {
        let snap = sched.snapshot_invariants();
        if snap.total_preempted != self.preempted_seen {
            self.preempted_seen = snap.total_preempted;
            self.queue_bypass.values_mut().for_each(|count| *count = 0);
            self.prefill_bypass.clear();
            self.promises.clear();
        }
        self.check_queue_order(sched, oracles, tick, now_ms)?;
        self.check_weight_phase(&snap, action, tick, now_ms)?;
        match action {
            SchedulerAction::RunPrefill(plan) => {
                self.check_prefill_turn(sched, oracles, plan, tick, now_ms)?;
                self.check_cache_used(sched, oracles, plan, &snap, tick, now_ms)
            }
            SchedulerAction::RunDecodeBatch(_) => {
                self.prefills_since_decode = 0;
                Ok(())
            }
            SchedulerAction::Idle => check_idle(&snap, tick, now_ms),
            _ => Ok(()),
        }
    }

    fn check_queue_order(
        &mut self,
        sched: &Scheduler,
        oracles: &Oracles,
        tick: u64,
        now_ms: u64,
    ) -> Result<(), InvariantViolation> {
        let queued = pending_in(sched, oracles, |phase| phase == RequestPhase::Queued);
        let admitted: Vec<RequestId> = self
            .queue_bypass
            .keys()
            .copied()
            .filter(|id| !queued.contains(id))
            .collect();
        for id in admitted {
            let _ = self.queue_bypass.remove(&id);
            if !sched.request_phase(id).is_some_and(RequestPhase::is_active) {
                continue;
            }
            for (waiting, count) in self.queue_bypass.range_mut(..id) {
                *count += 1;
                if *count > MAX_REQUEST_BYPASS {
                    return Err(violation(
                        "queue_starvation",
                        format!("req={} overtaken {count} times in the queue", waiting.0),
                        tick,
                        now_ms,
                    ));
                }
            }
        }
        for id in queued {
            let _ = self.queue_bypass.entry(id).or_insert(0);
        }
        Ok(())
    }

    fn check_prefill_turn(
        &mut self,
        sched: &Scheduler,
        oracles: &Oracles,
        plan: &PrefillPlan,
        tick: u64,
        now_ms: u64,
    ) -> Result<(), InvariantViolation> {
        let _ = self.prefill_bypass.remove(&plan.request_id);
        let prefilling = |phase| matches!(phase, RequestPhase::Prefilling { .. });
        for older in pending_in(sched, oracles, prefilling) {
            if older >= plan.request_id {
                break;
            }
            let count = self.prefill_bypass.entry(older).or_insert(0);
            *count += 1;
            if *count > MAX_REQUEST_BYPASS {
                return Err(violation(
                    "prefill_starvation",
                    format!("req={} overtaken {count} times while prefilling", older.0),
                    tick,
                    now_ms,
                ));
            }
        }
        let decoding = |phase| matches!(phase, RequestPhase::Decoding { .. });
        if pending_in(sched, oracles, decoding).is_empty() {
            self.prefills_since_decode = 0;
            return Ok(());
        }
        self.prefills_since_decode += 1;
        if self.prefills_since_decode > self.max_lanes {
            return Err(violation(
                "decode_starvation",
                format!(
                    "{} prefills in a row while requests were decoding",
                    self.prefills_since_decode
                ),
                tick,
                now_ms,
            ));
        }
        Ok(())
    }

    fn check_cache_used(
        &mut self,
        sched: &Scheduler,
        oracles: &Oracles,
        plan: &PrefillPlan,
        snap: &InvariantSnapshot,
        tick: u64,
        now_ms: u64,
    ) -> Result<(), InvariantViolation> {
        let Some(oracle) = oracles.get(&plan.request_id) else {
            return Ok(());
        };
        // The plan's own checkpoint is listed already but holds nothing until this prefill has run.
        let own = plan.inline_checkpoint.map_or(oracle.sequence.len(), |cp| {
            len_usize(plan.start_pos + cp.token_offset)
        });
        let deepest = sched.find_ram_prefix_match_len(&oracle.sequence);
        let cached = if len_usize(deepest) == own {
            sched.find_ram_prefix_match_len(&oracle.sequence[..own])
        } else {
            deepest
        };
        if cached > plan.start_pos {
            return Err(violation(
                "redundant_prefill",
                format!(
                    "req={} prefills from {} with {cached} tokens cached",
                    plan.request_id.0, plan.start_pos
                ),
                tick,
                now_ms,
            ));
        }
        let Some(promise) = self.promises.remove(&plan.request_id) else {
            return Ok(());
        };
        if plan.start_pos >= promise.tokens {
            self.promises_kept += 1;
            return Ok(());
        }
        if snap.total_queued_prefix_evictions > promise.evictions_before {
            return Ok(());
        }
        Err(violation(
            "promised_prefix_lost",
            format!(
                "req={} had {} tokens cached at submit but prefills from {}",
                plan.request_id.0, promise.tokens, plan.start_pos
            ),
            tick,
            now_ms,
        ))
    }

    fn check_weight_phase(
        &mut self,
        snap: &InvariantSnapshot,
        action: &SchedulerAction,
        tick: u64,
        now_ms: u64,
    ) -> Result<(), InvariantViolation> {
        let retried = matches!(
            action,
            SchedulerAction::ReleaseWeights | SchedulerAction::RestoreWeights
        );
        if snap.weight_phase != self.weight_phase_since.0 || retried {
            self.weight_phase_since = (snap.weight_phase, now_ms);
            return Ok(());
        }
        let (phase, since) = self.weight_phase_since;
        let in_transition = matches!(phase, WeightPhase::Releasing | WeightPhase::Restoring);
        if in_transition && now_ms.saturating_sub(since) > WEIGHT_OP_STUCK_MS {
            return Err(violation(
                "weight_op_stuck",
                format!("{phase:?} for {} ms with no retry", now_ms - since),
                tick,
                now_ms,
            ));
        }
        Ok(())
    }
}

/// Idle means nothing can be done. With work in a lane, something always can: nothing else would
/// ever change the scheduler's mind.
fn check_idle(snap: &InvariantSnapshot, tick: u64, now_ms: u64) -> Result<(), InvariantViolation> {
    let has_work = snap.active_lanes > 0 || snap.queued_requests > 0;
    if snap.weight_phase != WeightPhase::Loaded || !has_work {
        return Ok(());
    }
    Err(violation(
        "deadlock",
        format!(
            "idle with active={} queued={} free_pages={} pinned={}",
            snap.active_lanes,
            snap.queued_requests,
            snap.kv_stats.free_pages,
            snap.kv_stats.pinned_pages
        ),
        tick,
        now_ms,
    ))
}

fn len_usize(tokens: u32) -> usize {
    usize::try_from(tokens).unwrap_or(usize::MAX)
}
