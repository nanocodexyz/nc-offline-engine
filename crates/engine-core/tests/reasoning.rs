//! Reasoning that repeats or overruns is closed by the engine, and nothing else is touched.
#![allow(clippy::panic)]

mod common;

use common::{PREFILL_OK, config, scheduler, submit, tokens};
use engine_core::reasoning::{ReasoningLimit, ReasoningStop};
use engine_core::scheduler::{
    DecodeBatchResult, DecodeLaneResult, RequestEvent, Scheduler, SchedulerAction, SubmitRequest,
};
use engine_core::types::FinishReason;

const OPEN: u32 = 50;
const CLOSE: u32 = 51;
const WRAP_UP: [u32; 3] = [60, CLOSE, 61];
const REPLY: u32 = 70;

struct Outcome {
    out: Vec<u32>,
    causes: Vec<ReasoningStop>,
    finish: Option<(FinishReason, u32)>,
}

fn thinking(max_tokens: u32, budget: u32) -> SubmitRequest {
    SubmitRequest {
        reasoning: Some(ReasoningLimit {
            open_token: OPEN,
            close_token: CLOSE,
            starts_open: true,
            max_tokens: budget,
            wrap_up: WRAP_UP.to_vec(),
        }),
        ..submit(tokens(1, 100), max_tokens, Vec::new())
    }
}

/// Plays script as the model's output, step tokens at a time, with REPLY after a wrap-up.
fn play(
    sched: &mut Scheduler,
    req: SubmitRequest,
    step: usize,
    script: impl Fn(usize) -> u32,
) -> Outcome {
    let id = sched
        .submit_request(req, 0)
        .unwrap_or_else(|e| panic!("submit: {e}"));
    let mut seen = Outcome {
        out: Vec::new(),
        causes: Vec::new(),
        finish: None,
    };
    let mut now = 0;
    for _ in 0..50_000 {
        now += 1;
        let closed = !seen.causes.is_empty();
        let next = |i: usize| if closed { REPLY } else { script(i) };
        let events = match sched.next_action(now) {
            SchedulerAction::RunPrefill(plan) => {
                let mut result = PREFILL_OK;
                result.next_token = next(seen.out.len());
                sched.apply_prefill_result(plan.request_id, result, now)
            }
            SchedulerAction::RunDecodeBatch(batch) => {
                let horizon = usize::try_from(batch.lanes[0].draft_horizon).unwrap_or(0);
                let n = step.min(horizon + 1);
                let extra = u32::try_from(n - 1).unwrap_or(0);
                let lanes = vec![DecodeLaneResult {
                    request_id: id,
                    draft_len: batch.lanes[0].draft_horizon,
                    accepted_count: extra,
                    emitted_tokens: (0..n).map(|k| next(seen.out.len() + k)).collect(),
                }];
                sched.apply_decode_result(DecodeBatchResult { lanes, gpu_us: 1 }, now)
            }
            _ => continue,
        };
        for event in events.unwrap_or_else(|e| panic!("apply: {e}")) {
            match event {
                RequestEvent::Token {
                    token,
                    generated_index,
                    ..
                } => {
                    assert_eq!(usize::try_from(generated_index), Ok(seen.out.len()));
                    seen.out.push(token);
                }
                RequestEvent::ReasoningClosed { cause, .. } => seen.causes.push(cause),
                RequestEvent::Completed {
                    finish_reason,
                    generated_tokens,
                    ..
                } => {
                    seen.finish = Some((finish_reason, generated_tokens));
                }
                RequestEvent::Aborted { .. } => panic!("aborted"),
            }
        }
        if seen.finish.is_some() {
            return seen;
        }
    }
    panic!("never finished");
}

fn wrap_up_at(out: &[u32]) -> Option<usize> {
    out.windows(3).position(|w| w == WRAP_UP)
}

fn unique(i: usize) -> u32 {
    10_000 + u32::try_from(i).unwrap_or(0)
}

fn cycle(period: usize) -> impl Fn(usize) -> u32 {
    move |i| unique(i % period)
}

#[test]
fn a_loop_is_closed_after_the_fourth_pass_and_the_reply_follows() {
    for period in [1, 7, 200, 900] {
        let mut sched = scheduler(config(2, 6, 512));
        let got = play(&mut sched, thinking(6_000, 100_000), 1, cycle(period));
        assert_eq!(got.causes, [ReasoningStop::Loop], "period {period}");
        let at = wrap_up_at(&got.out).unwrap_or_else(|| panic!("no wrap-up"));
        assert_eq!(at, period + (period * 3).max(256), "period {period}");
        assert!(got.out[at + 3..].iter().all(|t| *t == REPLY));
        assert_eq!(got.finish, Some((FinishReason::Length, 6_000)));
    }
}

#[test]
fn three_passes_are_left_alone() {
    let mut sched = scheduler(config(2, 6, 512));
    let got = play(&mut sched, thinking(2_000, 100_000), 1, |i| {
        if i < 900 { unique(i % 300) } else { unique(i) }
    });
    assert_eq!(got.causes, []);
    assert_eq!(wrap_up_at(&got.out), None);
}

#[test]
fn the_budget_closes_reasoning_at_the_same_token_with_and_without_drafts() {
    for step in [1, 8] {
        let mut sched = scheduler(config(2, 6, 512));
        // Period 200 gives prompt lookup something to draft from before the loop rule applies.
        let got = play(&mut sched, thinking(900, 500), step, cycle(200));
        assert_eq!(got.causes, [ReasoningStop::Budget], "step {step}");
        assert_eq!(wrap_up_at(&got.out), Some(500), "step {step}");
        assert_eq!(got.finish, Some((FinishReason::Length, 900)));
    }
}

#[test]
fn a_budget_of_one_closes_after_the_first_token() {
    let mut sched = scheduler(config(2, 6, 512));
    let got = play(&mut sched, thinking(50, 1), 1, unique);
    assert_eq!(wrap_up_at(&got.out), Some(1));
    assert_eq!(got.finish, Some((FinishReason::Length, 50)));
}

#[test]
fn repeats_outside_reasoning_are_left_alone() {
    let mut sched = scheduler(config(2, 6, 512));
    let got = play(&mut sched, thinking(3_000, 400), 1, |i| {
        if i == 10 { CLOSE } else { unique(i % 5) }
    });
    assert_eq!(got.causes, []);
    let mut sched = scheduler(config(2, 6, 512));
    let plain = submit(tokens(1, 100), 3_000, Vec::new());
    assert_eq!(play(&mut sched, plain, 1, cycle(5)).causes, []);
}

#[test]
fn no_wrap_up_when_the_reply_would_not_fit_after_it() {
    let mut sched = scheduler(config(2, 6, 512));
    let got = play(&mut sched, thinking(503, 500), 1, unique);
    assert_eq!(got.causes, []);
    assert_eq!(got.finish, Some((FinishReason::Length, 503)));
}

#[test]
fn closed_start_waits_for_model_open_then_injects_block_end() {
    let mut sched = scheduler(config(2, 6, 512));
    let req = SubmitRequest {
        reasoning: Some(ReasoningLimit {
            starts_open: false,
            open_token: OPEN,
            close_token: CLOSE,
            max_tokens: 2,
            wrap_up: vec![CLOSE],
        }),
        ..submit(tokens(1, 100), 50, Vec::new())
    };
    let got = play(
        &mut sched,
        req,
        1,
        |i| if i == 8 { OPEN } else { unique(i) },
    );
    assert_eq!(got.causes, [ReasoningStop::Budget]);
    assert_eq!(got.out[8..13], [OPEN, unique(9), unique(10), CLOSE, REPLY]);
    assert_eq!(got.finish, Some((FinishReason::Length, 50)));
}
