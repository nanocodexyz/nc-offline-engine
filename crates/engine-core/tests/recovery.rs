//! A failed or inconclusive HAL call is retried, and finished requests are forgotten.
#![allow(clippy::panic)]

mod common;

use common::{PREFILL_OK, config, scheduler, submit, tokens};
use engine_core::CanaryFlags;
use engine_core::ane_policy::{AnePolicyConfig, CircuitState};
use engine_core::scheduler::{PrefillResult, Scheduler, SchedulerAction};
use engine_core::types::{RequestId, RequestPhase, WeightPhase};

#[test]
fn ane_probe_that_neither_succeeds_nor_faults_is_retried() {
    let mut cfg = config(1, 2, 512);
    cfg.prefill_chunk_tokens = 128;
    let ane = AnePolicyConfig {
        enabled: true,
        ane_min_tokens: 64,
        fault_threshold: 1,
        cooldown_ms: 100,
    };
    let Ok(mut sched) = Scheduler::new(cfg, ane, false, CanaryFlags::none(), 0) else {
        panic!("config rejected");
    };
    let _ = sched.submit_request(submit(tokens(1, 1_000), 1, Vec::new()), 0);
    let mut planned = Vec::new();
    for step in 0..12u64 {
        let t = 200 * (step + 1);
        if let SchedulerAction::RunPrefill(plan) = sched.next_action(t) {
            planned.push(plan.use_ane);
            // First ANE call faults and opens the breaker. Every later one comes back "not used":
            // what the server reports when the HAL prefill itself failed.
            let result = PrefillResult {
                ane_faulted: planned.len() == 1,
                ..PREFILL_OK
            };
            let _ = sched.apply_prefill_result(plan.request_id, result, t);
        }
    }
    let state = sched.snapshot_invariants().ane_stats.state;
    assert_eq!(state, CircuitState::HalfOpen);
    assert!(
        planned.iter().filter(|used| **used).count() > 2,
        "ANE permanently disabled after one inconclusive probe: {planned:?}"
    );
}

#[test]
fn failed_weight_restore_is_retried_instead_of_hanging_every_request() {
    let mut cfg = config(1, 2, 64);
    cfg.idle_release_ms = 100;
    let mut sched = scheduler(cfg);
    // The HAL fails, so the worker never calls apply_weights_released / apply_weights_restored.
    assert_eq!(sched.next_action(200), SchedulerAction::ReleaseWeights);
    let mut released = false;
    for t in (210..5_000).step_by(25) {
        if sched.next_action(t) == SchedulerAction::ReleaseWeights {
            assert!(sched.apply_weights_released(t).is_ok());
            released = true;
            break;
        }
    }
    assert!(released, "release never retried");
    let _ = sched.submit_request(submit(tokens(1, 40), 1, Vec::new()), 5_000);
    assert_eq!(sched.next_action(5_010), SchedulerAction::RestoreWeights);
    let mut restored = false;
    for t in (5_020..10_000).step_by(25) {
        if sched.next_action(t) == SchedulerAction::RestoreWeights {
            assert!(sched.apply_weights_restored(t).is_ok());
            restored = true;
            break;
        }
    }
    assert!(restored, "restore never retried: the request hangs forever");
    assert_eq!(
        sched.snapshot_invariants().weight_phase,
        WeightPhase::Loaded
    );
}

#[test]
fn finished_requests_do_not_accumulate_forever() {
    let mut sched = scheduler(config(1, 2, 16));
    for i in 0..20_000u64 {
        let Ok(id) = sched.submit_request(submit(vec![1, 2, 3], 1, Vec::new()), i) else {
            panic!("submit failed");
        };
        assert!(sched.abort_request(id, i).is_ok());
    }
    let tracked = (1..=20_000)
        .filter(|id| sched.request_phase(RequestId(*id)).is_some())
        .count();
    assert!(
        tracked <= 1_024,
        "{tracked} finished requests still tracked"
    );
    assert_eq!(
        sched.request_phase(RequestId(20_000)),
        Some(RequestPhase::Aborted)
    );
}
