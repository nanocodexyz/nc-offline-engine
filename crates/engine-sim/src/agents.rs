//! Agents that take turns: every step resends the whole conversation with a tool result added. Counts
//! the tokens computed again because their KV pages had to make room for another agent.
use crate::device::{Device, extend_chains};
use crate::disk::Disk;
use crate::rng::SimRng;
use engine_core::CanaryFlags;
use engine_core::ane_policy::AnePolicyConfig;
use engine_core::scheduler::{
    DecodeBatchResult, DecodeLaneResult, PrefillResult, RequestEvent, Scheduler, SchedulerAction,
    SubmitRequest,
};
use engine_core::types::{EngineConfig, KV_PAGE_TOKENS, RequestId, SamplingParams};

const SYSTEM_TOKENS: u32 = 12_160;
const SEED: u64 = 11;
const DISK_BYTES: u64 = 16 << 30;

/// Sizes and speeds of one model on the target machine.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ModelCost {
    pub(crate) name: &'static str,
    page_bytes: u64,
    slot_bytes: u64,
    prefill_tok_s: u64,
    write_mb_s: u64,
    read_mb_s: u64,
}

pub(crate) const MODELS: [ModelCost; 2] = [
    ModelCost {
        name: "inkling",
        page_bytes: 1_048_576,
        slot_bytes: 171_606_016,
        prefill_tok_s: 300,
        write_mb_s: 800,
        read_mb_s: 1_700,
    },
    ModelCost {
        name: "qwen",
        page_bytes: 204_800,
        slot_bytes: 43_580_416,
        prefill_tok_s: 600,
        write_mb_s: 800,
        read_mb_s: 1_700,
    },
];

#[derive(Debug, Clone, Copy)]
pub(crate) struct Workload {
    pub(crate) agents: u32,
    pub(crate) context: u32,
    pub(crate) steps: u32,
    pub(crate) pool_pages: u32,
    pub(crate) disk: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Totals {
    pub(crate) steps: u64,
    pub(crate) new_tokens: u64,
    pub(crate) prefilled: u64,
    pub(crate) written: u64,
    pub(crate) read: u64,
    pub(crate) writes: u64,
    pub(crate) reads: u64,
    pub(crate) longest_write_ms: u64,
    pub(crate) wall_ms: u64,
    pub(crate) ttft_ms: u64,
    pub(crate) preempted: u64,
}

impl Totals {
    pub(crate) fn recomputed(&self) -> u64 {
        self.prefilled.saturating_sub(self.new_tokens)
    }

    pub(crate) fn report(&self, load: Workload, cost: ModelCost, disk: bool) -> String {
        let per_step = |total: u64| total / self.steps.max(1);
        format!(
            "AGENTS model={} agents={} context={} pages={} disk={disk} steps={} new_tok/step={} recomputed_tok/step={} ttft_ms/step={} wall_s={} written_mb/step={} read_mb/step={} writes={} reads={} longest_write_ms={} preempted={}",
            cost.name,
            load.agents,
            load.context,
            load.pool_pages,
            self.steps,
            per_step(self.new_tokens),
            per_step(self.recomputed()),
            per_step(self.ttft_ms),
            self.wall_ms / 1_000,
            per_step(self.written / 1_000_000),
            per_step(self.read / 1_000_000),
            self.writes,
            self.reads,
            self.longest_write_ms,
            self.preempted,
        )
    }
}

struct Agent {
    history: Vec<u32>,
    /// Tokens of the history the model has already been through.
    computed: usize,
    next_at: u64,
    steps_done: u32,
    running: Option<Running>,
}

struct Running {
    id: RequestId,
    reply: Vec<u32>,
    sent: usize,
    chains: Vec<u64>,
    sequence: Vec<u32>,
    submitted_at: u64,
    first_token: bool,
}

struct Fleet {
    load: Workload,
    cost: ModelCost,
    sched: Scheduler,
    device: Device,
    disk: Option<Disk>,
    agents: Vec<Agent>,
    rng: SimRng,
    now: u64,
    totals: Totals,
    /// Steps before this one only build the contexts up.
    measuring: bool,
}

fn fresh(rng: &mut SimRng, len: u32) -> Vec<u32> {
    (0..len).map(|_| rng.range_u32(1_000, 140_000)).collect()
}

pub(crate) fn run(load: Workload, cost: ModelCost) -> Result<Totals, String> {
    let max_lanes = 8;
    let max_state_slots = 16;
    let config = EngineConfig {
        max_lanes,
        max_kv_pages: load.pool_pages,
        max_state_slots,
        kv_page_tokens: KV_PAGE_TOKENS,
        prefill_chunk_tokens: 1_024,
        ane_min_tokens: 64,
        idle_release_ms: u64::MAX,
        metal_budget_bytes: 2
            + u64::from(load.pool_pages) * cost.page_bytes
            + u64::from(max_state_slots) * cost.slot_bytes,
        host_reserve_bytes: 0,
        kv_page_bytes: cost.page_bytes,
        state_slot_bytes: cost.slot_bytes,
        weights_bytes: 1,
        ane_bytes: 1,
        eos_token_id: 151_645,
    };
    let ane = AnePolicyConfig {
        enabled: false,
        ..AnePolicyConfig::default()
    };
    let sched = Scheduler::new(config, ane, false, CanaryFlags::none(), 0)
        .map_err(|err| err.to_string())?;
    let mut rng = SimRng::new(SEED);
    let system = fresh(&mut rng, SYSTEM_TOKENS);
    let agents = (0..load.agents)
        .map(|idx| {
            let mut history = system.clone();
            history.extend(fresh(&mut rng, load.context - SYSTEM_TOKENS));
            Agent {
                history,
                computed: 0,
                next_at: u64::from(idx) * 500,
                steps_done: 0,
                running: None,
            }
        })
        .collect();
    let mut fleet = Fleet {
        load,
        cost,
        sched,
        device: Device::new(max_state_slots, load.pool_pages),
        disk: load
            .disk
            .then(|| Disk::new(DISK_BYTES, cost.page_bytes, cost.slot_bytes)),
        agents,
        rng,
        now: 0,
        totals: Totals::default(),
        measuring: false,
    };
    fleet.drive()?;
    Ok(fleet.totals)
}

impl Fleet {
    fn drive(&mut self) -> Result<(), String> {
        let mut started_at = 0;
        for _ in 0..50_000_000_u64 {
            // The first step of every agent fills the cache; count from the second on.
            if !self.measuring && self.agents.iter().all(|agent| agent.steps_done >= 1) {
                self.measuring = true;
                self.totals = Totals::default();
                started_at = self.now;
            }
            if self.agents.iter().all(|a| a.steps_done > self.load.steps) {
                self.totals.wall_ms = self.now - started_at;
                self.totals.preempted = self.sched.snapshot_invariants().total_preempted;
                return Ok(());
            }
            self.submit_due()?;
            self.use_disk()?;
            match self.sched.next_action(self.now) {
                SchedulerAction::Idle => {
                    let next = self.agents.iter().filter(|a| a.running.is_none());
                    let Some(at) = next.map(|a| a.next_at).min() else {
                        return Err(format!("idle with every agent waiting at {}", self.now));
                    };
                    self.now = self.now.max(at) + 1;
                }
                SchedulerAction::CopyStateSlot { src_slot, dst_slot } => {
                    self.device.copy_slot(src_slot, dst_slot);
                }
                SchedulerAction::RunPrefill(plan) => {
                    let (_, run) = self.find(plan.request_id)?;
                    let start = usize::try_from(plan.start_pos).unwrap_or(0);
                    let (sequence, chains) = (run.sequence.clone(), run.chains.clone());
                    let next = run.reply[run.sent];
                    if plan.reset_state {
                        self.device.reset_slot(plan.slot_id);
                    }
                    self.device
                        .check(plan.slot_id, &plan.kv_pages, &sequence, &chains, start)?;
                    let split = plan.inline_checkpoint.map_or(0, |cp| cp.token_offset);
                    let (head, tail) = plan.tokens.split_at(usize::try_from(split).unwrap_or(0));
                    self.device.run(plan.slot_id, &plan.kv_pages, head)?;
                    if let Some(cp) = plan.inline_checkpoint {
                        self.device.copy_slot(plan.slot_id, cp.slot_id);
                    }
                    self.device.run(plan.slot_id, &plan.kv_pages, tail)?;
                    let len = u64::try_from(plan.tokens.len()).unwrap_or(0);
                    self.totals.prefilled += len;
                    self.now += 20 + len * 1_000 / self.cost.prefill_tok_s;
                    let result = PrefillResult {
                        next_token: next,
                        ane_used: false,
                        ane_faulted: false,
                        gpu_us: 1,
                        ane_us: 0,
                    };
                    let events = self
                        .sched
                        .apply_prefill_result(plan.request_id, result, self.now)
                        .map_err(|err| err.to_string())?;
                    self.take_events(&events)?;
                }
                SchedulerAction::RunDecodeBatch(batch) => {
                    let mut lanes = Vec::new();
                    for lane in &batch.lanes {
                        let (_, run) = self.find(lane.request_id)?;
                        let pos = usize::try_from(lane.pos).unwrap_or(0);
                        let (sequence, chains) = (run.sequence.clone(), run.chains.clone());
                        let next = run.reply[run.sent];
                        self.device
                            .check(lane.slot_id, &lane.kv_pages, &sequence, &chains, pos)?;
                        self.device
                            .run(lane.slot_id, &lane.kv_pages, &[lane.anchor_token])?;
                        lanes.push(DecodeLaneResult {
                            request_id: lane.request_id,
                            draft_len: u32::try_from(lane.draft_tokens.len()).unwrap_or(0),
                            accepted_count: 0,
                            emitted_tokens: vec![next],
                        });
                    }
                    self.now += 10 + 18 * u64::try_from(lanes.len()).unwrap_or(1);
                    let events = self
                        .sched
                        .apply_decode_result(DecodeBatchResult { lanes, gpu_us: 1 }, self.now)
                        .map_err(|err| err.to_string())?;
                    self.take_events(&events)?;
                }
                SchedulerAction::ReleaseWeights | SchedulerAction::RestoreWeights => {
                    return Err("weights released in the middle of a run".to_owned());
                }
            }
        }
        Err("the fleet never finished".to_owned())
    }

    fn use_disk(&mut self) -> Result<(), String> {
        let Some(disk) = self.disk.as_mut() else {
            return Ok(());
        };
        // MB/s is the same as bytes per microsecond.
        let written = disk.save_spills(&mut self.device, &mut self.sched, |_, _| Ok(()))?;
        for bytes in written {
            let ms = bytes / self.cost.write_mb_s / 1_000;
            self.totals.written += bytes;
            self.totals.writes += 1;
            self.totals.longest_write_ms = self.totals.longest_write_ms.max(ms);
            self.now += ms;
        }
        let read = disk.load_next(&mut self.device, &mut self.sched, self.now, || false);
        for bytes in read {
            self.totals.read += bytes;
            self.totals.reads += 1;
            self.now += bytes / self.cost.read_mb_s / 1_000;
        }
        Ok(())
    }

    fn find(&self, id: RequestId) -> Result<(usize, &Running), String> {
        self.agents
            .iter()
            .enumerate()
            .find_map(|(idx, agent)| Some((idx, agent.running.as_ref().filter(|r| r.id == id)?)))
            .ok_or_else(|| format!("no agent runs request {}", id.0))
    }

    fn submit_due(&mut self) -> Result<(), String> {
        for idx in 0..self.agents.len() {
            if self.agents[idx].running.is_some() || self.agents[idx].next_at > self.now {
                continue;
            }
            // Sizes as in the recorded agent runs: short tool calls, now and then a long reply.
            let long = self.rng.chance_bps(1_000);
            let reply_len = self.rng.range_u32(40, if long { 1_600 } else { 400 });
            let reply = fresh(&mut self.rng, reply_len);
            let agent = &mut self.agents[idx];
            let prompt = agent.history.clone();
            self.totals.new_tokens += u64::try_from(prompt.len() - agent.computed).unwrap_or(0);
            let mut sequence = prompt.clone();
            sequence.extend_from_slice(&reply);
            let mut chains = Vec::new();
            extend_chains(&mut chains, &sequence);
            let request = SubmitRequest {
                prompt_tokens: prompt,
                max_tokens: reply_len,
                sampling: SamplingParams::default(),
                stop_tokens: Vec::new(),
                prefix_hints: vec![SYSTEM_TOKENS - 160, SYSTEM_TOKENS],
                reasoning: None,
            };
            let id = self
                .sched
                .submit_request(request, self.now)
                .map_err(|err| err.to_string())?;
            agent.running = Some(Running {
                id,
                reply,
                sent: 0,
                chains,
                sequence,
                submitted_at: self.now,
                first_token: false,
            });
        }
        Ok(())
    }

    fn take_events(&mut self, events: &[RequestEvent]) -> Result<(), String> {
        for event in events {
            match *event {
                RequestEvent::Token { request_id, .. } => {
                    let now = self.now;
                    let (idx, _) = self.find(request_id)?;
                    if let Some(run) = self.agents[idx].running.as_mut() {
                        run.sent += 1;
                        if !run.first_token {
                            run.first_token = true;
                            self.totals.ttft_ms += now - run.submitted_at;
                        }
                    }
                }
                RequestEvent::Completed { request_id, .. } => {
                    let (idx, _) = self.find(request_id)?;
                    let tool_ms = self.rng.range_u64(100, 1_500);
                    let result_len = self.rng.range_u32(40, 900);
                    let result = fresh(&mut self.rng, result_len);
                    let agent = &mut self.agents[idx];
                    let Some(run) = agent.running.take() else {
                        continue;
                    };
                    agent.history = run.sequence;
                    // The last token of a reply is only sampled, never fed back.
                    agent.computed = agent.history.len() - 1;
                    agent.history.extend(result);
                    agent.next_at = self.now + tool_ms;
                    agent.steps_done += 1;
                    self.totals.steps += 1;
                }
                RequestEvent::Aborted { .. } | RequestEvent::ReasoningClosed { .. } => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_a_disk_agents_that_fill_the_pool_compute_only_what_is_new() {
        for agents in [2, 4] {
            let [without, with] = [false, true].map(|disk| {
                let load = Workload {
                    agents,
                    context: 38_000,
                    steps: 4,
                    pool_pages: 2_048,
                    disk,
                };
                run(load, MODELS[0]).map(|totals| totals.recomputed() / totals.steps)
            });
            assert!(
                without.as_ref().is_ok_and(|tokens| *tokens > 10_000),
                "{without:?}"
            );
            assert!(with.as_ref().is_ok_and(|tokens| *tokens < 500), "{with:?}");
        }
    }
}
