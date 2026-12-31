//! Drives a scheduler the way the server's worker loop does. Shared by the regression tests for
//! the swarm/core bug hunt; every test using it failed on the scheduler before its fix.
#![allow(dead_code, clippy::panic)]
use engine_core::CanaryFlags;
use engine_core::ane_policy::AnePolicyConfig;
use engine_core::scheduler::{
    DecodeBatchResult, DecodeLaneResult, PrefillResult, RequestEvent, Scheduler, SchedulerAction,
    SubmitRequest,
};
use engine_core::types::{
    EngineConfig, FinishReason, KV_PAGE_TOKENS, RequestId, RequestPhase, SamplingParams,
};
use std::collections::BTreeMap;

pub(crate) fn config(max_lanes: u32, max_state_slots: u32, max_kv_pages: u32) -> EngineConfig {
    EngineConfig {
        max_lanes,
        max_kv_pages,
        max_state_slots,
        kv_page_tokens: KV_PAGE_TOKENS,
        prefill_chunk_tokens: 1024,
        ane_min_tokens: 64,
        idle_release_ms: 300_000,
        metal_budget_bytes: 1_000 + u64::from(max_kv_pages) * 10 + u64::from(max_state_slots) * 10,
        host_reserve_bytes: 0,
        kv_page_bytes: 10,
        state_slot_bytes: 10,
        weights_bytes: 900,
        ane_bytes: 100,
        eos_token_id: 999_999,
    }
}

pub(crate) fn scheduler(cfg: EngineConfig) -> Scheduler {
    let ane = AnePolicyConfig {
        enabled: false,
        ..AnePolicyConfig::default()
    };
    match Scheduler::new(cfg, ane, false, CanaryFlags::none(), 0) {
        Ok(sched) => sched,
        Err(err) => panic!("config rejected: {err}"),
    }
}

pub(crate) fn tokens(tag: u32, len: u32) -> Vec<u32> {
    (0..len).map(|i| tag * 100_000 + i + 1).collect()
}

pub(crate) fn with_suffix(prefix: &[u32], tag: u32, len: u32) -> Vec<u32> {
    let mut out = prefix.to_vec();
    out.extend(tokens(tag, len));
    out
}

pub(crate) fn submit(prompt: Vec<u32>, max_tokens: u32, hints: Vec<u32>) -> SubmitRequest {
    SubmitRequest {
        prompt_tokens: prompt,
        max_tokens,
        sampling: SamplingParams::default(),
        stop_tokens: Vec::new(),
        prefix_hints: hints,
        reasoning: None,
    }
}

pub(crate) const PREFILL_OK: PrefillResult = PrefillResult {
    next_token: 7,
    ane_used: false,
    ane_faulted: false,
    gpu_us: 1,
    ane_us: 0,
};

/// Drives a scheduler the way the server's worker loop does, one action per step.
pub(crate) struct Driver {
    pub(crate) sched: Scheduler,
    pub(crate) now: u64,
    pub(crate) step_ms: u64,
    pub(crate) prefills: Vec<(RequestId, u32, u32)>,
    pub(crate) decodes: Vec<Vec<RequestId>>,
    pub(crate) completed: BTreeMap<RequestId, (FinishReason, u32)>,
    pub(crate) emitted: BTreeMap<RequestId, Vec<u32>>,
    pub(crate) idle_with_active: u32,
}

impl Driver {
    pub(crate) fn new(sched: Scheduler, now: u64) -> Self {
        Self {
            sched,
            now,
            step_ms: 20,
            prefills: Vec::new(),
            decodes: Vec::new(),
            completed: BTreeMap::new(),
            emitted: BTreeMap::new(),
            idle_with_active: 0,
        }
    }

    pub(crate) fn submit(&mut self, req: SubmitRequest) -> RequestId {
        match self.sched.submit_request(req, self.now) {
            Ok(id) => id,
            Err(err) => panic!("submit failed: {err}"),
        }
    }

    pub(crate) fn record(&mut self, events: &[RequestEvent]) {
        for event in events {
            match *event {
                RequestEvent::Token {
                    request_id,
                    token,
                    generated_index,
                } => {
                    let out = self.emitted.entry(request_id).or_default();
                    assert_eq!(out.len(), usize::try_from(generated_index).unwrap_or(0));
                    out.push(token);
                }
                RequestEvent::Completed {
                    request_id,
                    finish_reason,
                    generated_tokens,
                } => {
                    let _ = self
                        .completed
                        .insert(request_id, (finish_reason, generated_tokens));
                }
                RequestEvent::Aborted { .. } | RequestEvent::ReasoningClosed { .. } => {}
            }
        }
    }

    pub(crate) fn step(&mut self) -> bool {
        self.now += self.step_ms;
        let now = self.now;
        match self.sched.next_action(now) {
            SchedulerAction::Idle => {
                if self.sched.snapshot_invariants().active_lanes > 0 {
                    self.idle_with_active += 1;
                }
                return false;
            }
            SchedulerAction::RunPrefill(plan) => {
                let len = u32::try_from(plan.tokens.len()).unwrap_or(0);
                self.prefills.push((plan.request_id, plan.start_pos, len));
                let res = self
                    .sched
                    .apply_prefill_result(plan.request_id, PREFILL_OK, now);
                self.record(&res.unwrap_or_default());
            }
            SchedulerAction::RunDecodeBatch(batch) => {
                self.decodes
                    .push(batch.lanes.iter().map(|l| l.request_id).collect());
                let lanes = batch
                    .lanes
                    .iter()
                    .map(|l| DecodeLaneResult {
                        request_id: l.request_id,
                        draft_len: 0,
                        accepted_count: 0,
                        emitted_tokens: vec![1_000 + l.pos],
                    })
                    .collect();
                let res = self
                    .sched
                    .apply_decode_result(DecodeBatchResult { lanes, gpu_us: 1 }, now);
                self.record(&res.unwrap_or_default());
            }
            SchedulerAction::ReleaseWeights => {
                let _ = self.sched.apply_weights_released(now);
            }
            SchedulerAction::RestoreWeights => {
                let _ = self.sched.apply_weights_restored(now);
            }
            SchedulerAction::CopyStateSlot { .. } => {}
        }
        true
    }

    pub(crate) fn run_until(
        &mut self,
        max_steps: u32,
        mut done: impl FnMut(&Self) -> bool,
    ) -> bool {
        for _ in 0..max_steps {
            if done(self) {
                return true;
            }
            let _ = self.step();
        }
        done(self)
    }

    pub(crate) fn first_start(&self, id: RequestId) -> Option<u32> {
        self.prefills
            .iter()
            .find(|(req, _, _)| *req == id)
            .map(|(_, start, _)| *start)
    }

    pub(crate) fn prefilled_tokens(&self, id: RequestId) -> u32 {
        self.prefills
            .iter()
            .filter(|(req, _, _)| *req == id)
            .map(|(_, _, len)| *len)
            .sum()
    }

    pub(crate) fn is_decoding(&self, id: RequestId) -> bool {
        matches!(
            self.sched.request_phase(id),
            Some(RequestPhase::Decoding { .. })
        )
    }
}
