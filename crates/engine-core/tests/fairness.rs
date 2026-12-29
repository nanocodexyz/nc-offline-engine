//! No request waits forever while later ones are served.
#![allow(clippy::panic)]

mod common;

use common::{Driver, config, scheduler, submit, tokens, with_suffix};
use engine_core::types::{RequestId, RequestPhase};

#[test]
fn queue_head_is_not_starved_by_a_stream_of_short_suffix_requests() {
    let mut d = Driver::new(scheduler(config(2, 6, 1_024)), 0);
    let shared = tokens(1, 256);
    let warm = d.submit(submit(with_suffix(&shared, 2, 8), 2, vec![256]));
    assert!(d.run_until(50, |d| d.completed.contains_key(&warm)));
    for tag in 3..5 {
        let _ = d.submit(submit(with_suffix(&shared, tag, 8), 6, vec![256]));
    }
    let long = d.submit(submit(tokens(50, 2_000), 2, Vec::new()));
    let mut admitted_after = None;
    let mut submitted = 0;
    for tag in 100..500 {
        while d.sched.snapshot_invariants().queued_requests < 4 {
            let _ = d.submit(submit(with_suffix(&shared, tag, 8), 6, vec![256]));
            submitted += 1;
        }
        let _ = d.step();
        if d.sched.request_phase(long) != Some(RequestPhase::Queued) {
            admitted_after = Some(submitted);
            break;
        }
    }
    assert!(
        admitted_after.is_some(),
        "long request still queued after {} shorter requests overtook it",
        d.completed.len()
    );
}

#[test]
fn long_prefill_is_not_starved_by_later_requests() {
    let mut d = Driver::new(scheduler(config(3, 8, 2_048)), 0);
    let shared = tokens(1, 256);
    let warm = d.submit(submit(with_suffix(&shared, 2, 8), 2, vec![256]));
    assert!(d.run_until(50, |d| d.completed.contains_key(&warm)));
    let long = d.submit(submit(tokens(50, 4_000), 2, Vec::new()));
    for tag in 100..500 {
        while d.sched.snapshot_invariants().active_lanes
            + d.sched.snapshot_invariants().queued_requests
            < 6
        {
            let _ = d.submit(submit(with_suffix(&shared, tag, 8), 2, vec![256]));
        }
        let _ = d.step();
        if d.completed.contains_key(&long) {
            break;
        }
    }
    assert!(
        d.completed.contains_key(&long),
        "long prefill reached {} of 4000 tokens while {} later requests finished",
        d.prefilled_tokens(long),
        d.completed.len() - 1
    );
}

#[test]
fn long_prefills_run_in_arrival_order_not_lane_order() {
    let mut d = Driver::new(scheduler(config(3, 8, 2_048)), 0);
    let quick = d.submit(submit(tokens(1, 1_100), 1, Vec::new()));
    let early = d.submit(submit(tokens(2, 3_000), 2, Vec::new()));
    assert!(d.run_until(50, |d| d.completed.contains_key(&quick)));
    assert_eq!(d.prefilled_tokens(early), 0);
    // Lane 0 is free again; a later long prompt must not jump ahead of the one in lane 1.
    let late = d.submit(submit(tokens(3, 3_000), 2, Vec::new()));
    assert!(d.run_until(200, |d| d.completed.contains_key(&early)
        && d.completed.contains_key(&late)));
    let order: Vec<RequestId> = d
        .prefills
        .iter()
        .map(|(id, _, _)| *id)
        .filter(|id| *id != quick)
        .collect();
    assert_eq!(order.first(), Some(&early));
}

#[test]
fn running_decode_is_not_stalled_by_single_token_requests() {
    let mut d = Driver::new(scheduler(config(4, 8, 512)), 0);
    let running = d.submit(submit(tokens(1, 40), 50, Vec::new()));
    assert!(d.run_until(20, |d| d.is_decoding(running)));
    let decodes_before = d.decodes.len();
    for tag in 100..160 {
        while d.sched.snapshot_invariants().queued_requests < 3 {
            let _ = d.submit(submit(tokens(tag, 20), 1, Vec::new()));
        }
        let _ = d.step();
    }
    assert!(
        d.decodes.len() - decodes_before >= 6,
        "decode ran {} times in 60 steps",
        d.decodes.len() - decodes_before
    );
}
