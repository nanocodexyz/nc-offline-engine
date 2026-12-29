//! When requests want more KV than the pool holds, all of them still finish.
#![allow(clippy::panic)]

mod common;

use common::{Driver, config, scheduler, submit, tokens};
use engine_core::types::{CoreError, FinishReason, RequestId};

#[test]
fn two_long_prompts_that_overfill_the_kv_pool_both_finish() {
    // Server shape: one request may use the whole pool, so two 60% prompts must not deadlock.
    let mut d = Driver::new(scheduler(config(2, 4, 128)), 0);
    let a = d.submit(submit(tokens(1, 2_500), 700, Vec::new()));
    let b = d.submit(submit(tokens(2, 2_500), 700, Vec::new()));
    let finished = d.run_until(4_000, |d| d.completed.len() == 2);
    assert!(
        finished,
        "deadlock: completed={:?} idle_with_active={}",
        d.completed, d.idle_with_active
    );
    assert_eq!(d.completed[&a], (FinishReason::Length, 700));
    assert_eq!(d.completed[&b], (FinishReason::Length, 700));
}

#[test]
fn decoding_lanes_that_fill_the_kv_pool_keep_all_their_tokens() {
    let mut d = Driver::new(scheduler(config(4, 8, 64)), 0);
    let ids: Vec<RequestId> = (1..=4)
        .map(|tag| d.submit(submit(tokens(tag, 400), 400, Vec::new())))
        .collect();
    let finished = d.run_until(8_000, |d| d.completed.len() == 4);
    assert!(
        finished,
        "deadlock: completed={:?} idle_with_active={}",
        d.completed, d.idle_with_active
    );
    for id in ids {
        assert_eq!(d.completed[&id], (FinishReason::Length, 400));
        let out = &d.emitted[&id];
        assert_eq!(out.len(), 400);
        assert_eq!(d.idle_with_active, 0);
    }
}

#[test]
fn request_that_can_never_fit_is_refused_not_queued_forever() {
    let cfg = config(2, 4, 16);
    let mut sched = scheduler(cfg);
    let too_long = sched.submit_request(submit(tokens(1, 16 * 32 + 1), 4, Vec::new()), 0);
    assert_eq!(too_long, Err(CoreError::OutOfMemory));
    let mut d = Driver::new(sched, 0);
    let unlimited = d.submit(submit(tokens(2, 100), u32::MAX, Vec::new()));
    assert!(d.run_until(2_000, |d| d.completed.len() == 1), "hung");
    let (reason, generated) = d.completed[&unlimited];
    assert_eq!(reason, FinishReason::Length);
    assert_eq!(generated, 16 * 32 - 100 + 1);
}
