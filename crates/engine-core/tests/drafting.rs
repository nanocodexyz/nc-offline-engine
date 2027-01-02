//! What drafting is worth: the choice of rows, and when the drafter runs at all.

use engine_core::CanaryFlags;
use engine_core::drafting::{
    Acceptance, CopyAcceptance, CostTable, DRAFT_CANDIDATES, DraftLattice, Proposal, StepCosts,
};
use engine_core::speculator::{
    DraftPlan, DraftStrategy, LaneDraft, LaneStep, LaneView, SpecController, SuffixCache,
};
use engine_core::types::{CoreError, RequestId};

/// A lattice whose best chain is `tokens`, each leading the other candidates by `lead` nats.
fn lattice(tokens: &[u32], lead: f32) -> DraftLattice {
    let mut made = DraftLattice::default();
    for token in tokens {
        let mut row = [0; DRAFT_CANDIDATES];
        for (slot, id) in row.iter_mut().zip(*token..) {
            *slot = id;
        }
        made.tokens.push(row);
        let mut scores = [0.0; DRAFT_CANDIDATES];
        scores[0] = lead;
        made.scores.push([scores; DRAFT_CANDIDATES]);
    }
    made
}

fn costs() -> StepCosts {
    StepCosts::new(CostTable::QWEN4)
}

#[test]
fn a_chain_follows_the_scores_after_the_token_chosen_before() {
    let mut drafted = lattice(&[10, 30, 50], 5.0);
    // The second candidate wins the first position, and after it the fourth wins the second.
    drafted.scores[0][0][1] = 9.0;
    drafted.scores[1][1][3] = 8.0;
    let chain = drafted.chain();
    let tokens: Vec<u32> = chain.iter().map(|p| p.token).collect();
    assert_eq!(tokens, [11, 33, 50]);
    assert!(
        chain
            .iter()
            .all(|p| p.probability > 0.0 && p.probability <= 1.0)
    );
    assert!(chain[0].probability > 0.9);

    // The same tokens get the same probabilities when they come from elsewhere.
    let probabilities: Vec<f32> = chain.iter().map(|p| p.probability).collect();
    assert_eq!(drafted.follow(&tokens), probabilities);
    // The drafter lists 10..26 first, so it knows 12, and nothing after 99.
    let followed = drafted.follow(&[12, 99, 50]);
    assert_eq!(followed.len(), 2);
    assert!(followed[0] > 0.0 && followed[1] == 0.0);
}

#[test]
fn a_step_takes_the_rows_that_pay_for_their_time() {
    let costs = costs();
    let plain = costs.step_ms(1, 0).recip();
    assert_eq!(costs.split(&[&[]], plain, 0, 8).proposals, [0]);
    assert_eq!(
        costs.split(&[&[0.1, 0.01, 0.0]], plain, 0, 8).proposals,
        [0]
    );
    let sure = costs.split(&[&[1.0; 7]], plain, 0, 8);
    assert_eq!(sure.proposals, [7]);
    assert!((sure.tokens - 8.0).abs() < 1e-3);
    // Whatever the chances are, the choice is never worse than a step without proposals.
    for first in [0.2_f32, 0.5, 0.8, 0.95] {
        let chances: Vec<f32> = (1..=7).map(|n| first.powi(n)).collect();
        let plain = costs.step_ms(1, 9_000).recip();
        let choice = costs.split(&[&chances], plain, 9_000, 64);
        assert!(choice.worth(plain) >= -1e-4, "{first}: {choice:?}");
    }
}

#[test]
fn lanes_share_the_rows_of_a_step_as_well_as_any_division() {
    let costs = costs();
    let lanes: [&[f32]; 3] = [
        &[0.9, 0.8, 0.7, 0.5, 0.2],
        &[0.6, 0.3, 0.1],
        &[0.95, 0.9, 0.1, 0.05],
    ];
    for rate in [0.05_f32, 0.07, 0.09, 0.12] {
        let chosen = costs.split(&lanes, rate, 500, 8);
        assert!(chosen.proposals.iter().sum::<usize>() <= 5);
        let mut best = f32::NEG_INFINITY;
        for a in 0..=5usize {
            for b in 0..=3usize {
                for c in 0..=4usize {
                    let Ok(rows) = u32::try_from(a + b + c + 3) else {
                        continue;
                    };
                    if rows <= 8 {
                        let part = |lane: usize, n: usize| lanes[lane][..n].iter().sum::<f32>();
                        let tokens = 3.0 + part(0, a) + part(1, b) + part(2, c);
                        best = best.max(tokens - rate * costs.step_ms(rows, 500));
                    }
                }
            }
        }
        assert!(
            (chosen.worth(rate) - best).abs() < 1e-4,
            "{rate}: {chosen:?}, best {best}"
        );
    }
}

#[test]
fn step_times_move_the_table_only_when_they_are_clearly_off() {
    let mut costs = costs();
    let (one, eight) = (costs.step_ms(1, 0), costs.step_ms(8, 0));
    for _ in 0..200 {
        costs.observe(1, 8, 0, 0, eight * 1.05);
        costs.observe(1, 1, 0, 0, one * 400.0);
        costs.observe(1, 1, 0, 0, one / 400.0);
    }
    assert!((costs.step_ms(8, 0) - eight).abs() < 1e-3);
    assert!((costs.step_ms(1, 0) - one).abs() < 1e-3);
    for _ in 0..200 {
        costs.observe(1, 1, 0, 0, one);
        costs.observe(1, 8, 0, 0, eight * 0.5);
    }
    assert!((costs.step_ms(8, 0) / eight - 0.5).abs() < 0.05);
    // A number of rows that never ran lies between its neighbours.
    let four = costs.step_ms(4, 0) / CostTable::QWEN4.steps[3].1;
    assert!(four > 0.55 && four < 0.95, "{four}");
    // One stalled step hardly counts.
    let before = costs.step_ms(8, 0);
    costs.observe(1, 8, 0, 0, eight * 4.0);
    assert!(costs.step_ms(8, 0) < before * 1.1);
}

#[test]
fn steps_with_a_draft_teach_their_whole_time() {
    let mut costs = costs();
    let (step, draft) = (costs.step_ms(8, 0), costs.draft_ms(0));
    for _ in 0..300 {
        costs.observe(1, 8, 1, 0, step * 0.7 + draft * 0.7);
    }
    let learned = costs.step_ms(8, 0) + costs.draft_ms(0);
    assert!(
        (learned / ((step + draft) * 0.7) - 1.0).abs() < 0.03,
        "{learned}"
    );
}

#[test]
fn lanes_without_proposals_have_times_of_their_own() {
    let mut costs = costs();
    let two = costs.step_ms(2, 0);
    assert!((costs.plain_ms(2, 0) - two).abs() < 1e-3);
    for _ in 0..50 {
        costs.observe(2, 2, 0, 0, two * 0.7);
    }
    assert!((costs.plain_ms(2, 0) / two - 0.7).abs() < 0.03);
    assert!((costs.step_ms(2, 0) - two).abs() < 1e-3);
    // Proposals have to beat the faster step now.
    let plain = 2.0 / costs.plain_ms(2, 0);
    let split = costs.split(&[&[], &[0.9]], plain, 0, 8);
    assert!((split.ms - two * 0.7).abs() < 1.0 && split.proposals == [0, 0]);
}

#[test]
fn acceptance_follows_the_request() {
    let chain = [Proposal {
        token: 1,
        probability: 0.8,
    }; 7];
    let fresh = Acceptance::default();
    let (mut agrees, mut differs) = (fresh, fresh);
    for _ in 0..40 {
        let _ = agrees.observe(&chain, 0, &[1; 7]);
        let _ = differs.observe(&chain, 0, &[2]);
    }
    let first = |a: Acceptance| a.chances(&chain)[0];
    assert!(first(differs) < first(fresh) && first(fresh) < first(agrees));
    let chances = agrees.chances(&chain);
    assert!(chances.windows(2).all(|w| w[1] <= w[0]));

    let mut copies = CopyAcceptance::default();
    assert!(copies.chances(32, 1, &[])[0] > copies.chances(4, 1, &[])[0]);
    // A drafter that agrees makes a copy surer, one that does not know the token less so.
    assert!(copies.chances(8, 1, &[0.95])[0] > copies.chances(8, 1, &[])[0]);
    assert!(copies.chances(8, 1, &[0.0])[0] < copies.chances(8, 1, &[])[0] / 2.0);
    let before = copies.chances(8, 7, &[])[6];
    for _ in 0..10 {
        copies.observe(8, 7, 0);
    }
    assert!(copies.chances(8, 7, &[])[6] < before / 2.0);
    // The other groups keep their own counts.
    assert_eq!(
        copies.chances(32, 7, &[]),
        CopyAcceptance::default().chances(32, 7, &[])
    );
}

/// Steps of lanes whose text the drafter knows `right[lane]` tokens ahead, with the drafter as sure as `lead` nats.
struct Play<'a> {
    right: &'a [usize],
    lead: f32,
}

#[derive(Debug, Default)]
struct Played {
    ms: f32,
    plain_ms: f32,
    /// Steps in which each lane ran the drafter, and the most rows of a step.
    runs: Vec<u32>,
    rows: u32,
}

impl Played {
    /// The share of time lost (won, when negative) against steps without proposals.
    fn lost(&self) -> f32 {
        self.ms / self.plain_ms - 1.0
    }
}

fn play(ctrl: &mut SpecController, text: &Play<'_>, steps: u32) -> Played {
    let cache = SuffixCache::new(64);
    let history: Vec<u32> = (100..140).collect();
    let ids: Vec<RequestId> = (1..).map(RequestId).take(text.right.len()).collect();
    let views: Vec<LaneView<'_>> = ids
        .iter()
        .map(|id| LaneView {
            req_id: *id,
            cache: &cache,
            history: &history,
            most: 4096,
        })
        .collect();
    // Each lane writes the numbers from 1 on. The drafter knows the next ones, and then others.
    let mut written = vec![0u32; ids.len()];
    let lanes = u32::try_from(ids.len()).unwrap_or(1);
    let mut played = Played {
        runs: vec![0; ids.len()],
        ..Played::default()
    };
    for _ in 0..steps {
        let plans = ctrl.plan_step(&views);
        let ran = |plan: &DraftPlan| matches!(plan.strategy, DraftStrategy::DFlash2 { .. });
        let made: Vec<DraftLattice> = written
            .iter()
            .zip(text.right)
            .map(|(last, right)| {
                let known = (last + 1..).take(*right);
                let all: Vec<u32> = known.chain((1_000_000..).step_by(20)).take(7).collect();
                lattice(&all, text.lead)
            })
            .collect();
        let drafts: Vec<LaneDraft<'_>> = plans
            .iter()
            .zip(ids.iter().zip(&made))
            .map(|(plan, (id, made))| LaneDraft {
                req_id: *id,
                lattice: ran(plan).then_some(made),
                pos: 40,
                most: plan.most(),
                stops: &[],
            })
            .collect();
        let chosen = ctrl.choose_step(&drafts);
        let mut done = Vec::new();
        let (mut rows, mut ms) = (0, 0.0);
        for (lane, proposals) in chosen.iter().enumerate() {
            played.runs[lane] += u32::from(ran(&plans[lane]));
            ms += if ran(&plans[lane]) {
                ctrl.costs().draft_ms(40)
            } else {
                0.0
            };
            let hits = text.right[lane].min(proposals.len());
            let wrote: Vec<u32> = (written[lane] + 1..).take(hits + 1).collect();
            written[lane] += u32::try_from(hits + 1).unwrap_or(1);
            ctrl.observe_tokens(ids[lane], &wrote);
            let count = |n: usize| u32::try_from(n).unwrap_or(0);
            rows += count(proposals.len()) + 1;
            done.push(LaneStep {
                req_id: ids[lane],
                proposals: count(proposals.len()),
                tokens: count(hits) + 1,
            });
        }
        ms += ctrl.costs().step_ms(rows, 40);
        ctrl.finish_step(&done, 40, ms);
        for step in &done {
            played.plain_ms += (0..step.tokens)
                .map(|_| ctrl.costs().step_ms(lanes, 40))
                .sum::<f32>()
                / (0..lanes).map(|_| 1.0).sum::<f32>();
            let hits = step.tokens - 1;
            assert!(
                ctrl.verify_and_update(step.req_id, 39, step.proposals, hits, step.tokens)
                    .is_ok()
            );
        }
        played.ms += ms;
        played.rows = played.rows.max(rows);
    }
    played
}

fn controller(lanes: u64) -> SpecController {
    let mut ctrl = SpecController::new(true, CanaryFlags::none());
    for id in 1..=lanes {
        ctrl.register_lane(RequestId(id));
    }
    ctrl
}

#[test]
fn hopeless_drafts_cost_next_to_nothing_and_good_ones_come_back() {
    for lead in [0.0, 3.0, 6.0, 12.0] {
        let mut ctrl = controller(1);
        let bad = play(&mut ctrl, &Play { right: &[0], lead }, 2_000);
        // However sure the drafter is of them.
        assert!(bad.lost() < 0.02, "lead {lead}: lost {}", bad.lost());
        assert!(
            bad.runs[0] >= 5,
            "lead {lead}: it must keep trying, {bad:?}"
        );
    }
    let mut ctrl = controller(1);
    let _ = play(
        &mut ctrl,
        &Play {
            right: &[0],
            lead: 3.0,
        },
        2_000,
    );
    // The text turns predictable: before long nearly every step drafts.
    let good = play(
        &mut ctrl,
        &Play {
            right: &[7],
            lead: 6.0,
        },
        400,
    );
    assert!(good.lost() < -0.3, "{good:?}");
    assert!(good.runs[0] > 250, "{good:?}");
}

#[test]
fn lanes_together_lose_at_most_two_percent_in_500_steps() {
    for lanes in 2..=4usize {
        for lead in [1.0, 3.0, 6.0, 12.0] {
            let mut ctrl = controller(4);
            let right = vec![0; lanes];
            let bad = play(
                &mut ctrl,
                &Play {
                    right: &right,
                    lead,
                },
                500,
            );
            assert!(
                bad.lost() < 0.02,
                "{lanes} lanes, lead {lead}: lost {}",
                bad.lost()
            );
            assert!(bad.runs.iter().all(|runs| *runs > 0), "{bad:?}");
        }
    }
}

#[test]
fn the_drafter_waits_until_steps_without_it_are_timed() {
    let cache = SuffixCache::new(64);
    let history: Vec<u32> = (100..140).collect();
    let view = LaneView {
        req_id: RequestId(1),
        cache: &cache,
        history: &history,
        most: 4096,
    };
    let mut ctrl = controller(1);
    let plain = ctrl.costs().step_ms(1, 40);
    let mut waited = 0;
    while ctrl.plan_step(&[view])[0].strategy == DraftStrategy::None {
        waited += 1;
        assert!(waited < 5);
        let step = LaneStep {
            req_id: RequestId(1),
            proposals: 0,
            tokens: 1,
        };
        ctrl.finish_step(&[step], 40, plain * 1.6);
        assert!(ctrl.verify_and_update(step.req_id, 39, 0, 0, 1).is_ok());
    }
    assert!(waited > 0);
    // It starts from what those steps took, not from the table.
    assert!(ctrl.costs().step_ms(1, 40) > plain * 1.3);
    // The next request need not find out again.
    ctrl.register_lane(RequestId(2));
    let next = LaneView {
        req_id: RequestId(2),
        ..view
    };
    assert!(matches!(
        ctrl.plan_step(&[next])[0].strategy,
        DraftStrategy::DFlash2 { .. }
    ));
}

#[test]
fn slow_first_steps_do_not_stay_the_measure_of_drafts() {
    let cache = SuffixCache::new(64);
    let history: Vec<u32> = (100..140).collect();
    let id = RequestId(1);
    let view = LaneView {
        req_id: id,
        cache: &cache,
        history: &history,
        most: 4096,
    };
    let truth = costs();
    let mut ctrl = controller(1);
    let mut plain_steps = 0;
    for _ in 0..200 {
        let drafts = ctrl.plan_step(&[view])[0].strategy != DraftStrategy::None;
        let made = lattice(&[1, 30, 50, 70, 90, 110, 130], 6.0);
        let draft = LaneDraft {
            req_id: id,
            lattice: drafts.then_some(&made),
            pos: 40,
            most: 7,
            stops: &[],
        };
        let chosen = ctrl.choose_step(&[draft]).pop().unwrap_or_default();
        let proposals = u32::try_from(chosen.len()).unwrap_or(0);
        // The weights are still on their way into memory during the first four steps.
        let slow = if plain_steps < 4 { 4.0 } else { 1.0 };
        plain_steps += u32::from(!drafts);
        let draft_ms = if drafts { truth.draft_ms(40) } else { 0.0 };
        let step = LaneStep {
            req_id: id,
            proposals,
            tokens: proposals + 1,
        };
        ctrl.finish_step(
            &[step],
            40,
            (truth.step_ms(proposals + 1, 40) + draft_ms) * slow,
        );
        ctrl.observe_tokens(id, &chosen);
        assert!(
            ctrl.verify_and_update(id, 39, proposals, proposals, proposals + 1)
                .is_ok()
        );
    }
    assert!((8..40).contains(&plain_steps), "{plain_steps}");
    let off = ctrl.costs().step_ms(1, 40) / truth.step_ms(1, 40);
    assert!((0.8..1.3).contains(&off), "{off}");
}

#[test]
fn lanes_draft_in_turn_and_only_where_it_pays() {
    for lanes in 2..=4usize {
        let mut ctrl = controller(4);
        let right = vec![5; lanes];
        let all = play(
            &mut ctrl,
            &Play {
                right: &right,
                lead: 6.0,
            },
            400,
        );
        assert!(all.rows <= 8, "{all:?}");
        assert!(all.lost() < -0.05, "{lanes} lanes: {all:?}");
        let (least, most) = (all.runs.iter().min(), all.runs.iter().max());
        assert!(
            least.zip(most).is_some_and(|(a, b)| a * 3 > b * 2),
            "{all:?}"
        );
    }
    let mut ctrl = controller(2);
    let mixed = play(
        &mut ctrl,
        &Play {
            right: &[6, 0],
            lead: 6.0,
        },
        400,
    );
    assert!(mixed.runs[0] > mixed.runs[1] * 4, "{mixed:?}");
    assert!(mixed.lost() < 0.0, "{mixed:?}");
    let mut ctrl = controller(3);
    let bad = play(
        &mut ctrl,
        &Play {
            right: &[0, 0, 0],
            lead: 1.0,
        },
        1_000,
    );
    assert!(bad.lost() < 0.03, "{bad:?}");
}

#[test]
fn nothing_is_verified_after_a_stop_token_or_past_the_budget() {
    let mut ctrl = controller(1);
    let sure = lattice(&[10, 30, 50, 70, 90, 110, 130], 12.0);
    let mut choose = |most: u32, stops: &[u32]| {
        let draft = LaneDraft {
            req_id: RequestId(1),
            lattice: Some(&sure),
            pos: 40,
            most,
            stops,
        };
        ctrl.choose_step(&[draft]).pop().unwrap_or_default()
    };
    assert_eq!(choose(7, &[]), [10, 30, 50, 70, 90, 110, 130]);
    let stopped = choose(7, &[50]);
    assert!(stopped.len() <= 2 && !stopped.contains(&50), "{stopped:?}");
    assert!(choose(2, &[]).len() <= 2);
    assert!(choose(0, &[]).is_empty());
}

#[test]
fn a_long_match_is_copied_without_the_drafter() -> Result<(), CoreError> {
    let mut cache = SuffixCache::new(256);
    let mut text: Vec<u32> = (1_000..1_060).collect();
    text.extend(1_000..1_034);
    cache.ingest(&text);
    let mut ctrl = controller(1);
    let id = RequestId(1);
    for _ in 0..3 {
        let plan = ctrl.plan_draft(id, &cache, &text, 64);
        assert_eq!(plan.strategy, DraftStrategy::Pld);
        assert_eq!(plan.draft_tokens, text[34..34 + plan.draft_tokens.len()]);
        let _ = ctrl.verify_and_update(id, 93, plan.horizon, plan.horizon, plan.horizon + 1)?;
    }
    // Copies that keep failing stop.
    for _ in 0..40 {
        let plan = ctrl.plan_draft(id, &cache, &text, 64);
        let accepted = 0;
        let count = if plan.strategy == DraftStrategy::Pld {
            plan.horizon
        } else {
            0
        };
        let _ = ctrl.verify_and_update(id, 93, count, accepted, 1)?;
    }
    let plan = ctrl.plan_draft(id, &cache, &text, 64);
    assert_ne!(plan.strategy, DraftStrategy::Pld);
    Ok(())
}

#[test]
fn copies_go_on_while_the_drafter_pauses() {
    let mut ctrl = controller(1);
    let bad = play(
        &mut ctrl,
        &Play {
            right: &[0],
            lead: 3.0,
        },
        500,
    );
    assert!(bad.runs[0] < 50, "{bad:?}");
    let mut text: Vec<u32> = (1_000..1_060).collect();
    text.extend(1_000..1_034);
    let mut cache = SuffixCache::new(256);
    cache.ingest(&text);
    let plan = ctrl.plan_draft(RequestId(1), &cache, &text, 64);
    assert_eq!(plan.strategy, DraftStrategy::Pld);
    assert!(plan.horizon >= 7);
}

#[test]
fn a_copy_is_judged_by_the_reply_even_when_it_was_not_verified() -> Result<(), CoreError> {
    let mut cache = SuffixCache::new(64);
    let text = [1, 2, 3, 4, 50, 51, 52, 53, 1, 2, 3, 4];
    cache.ingest(&text);
    let mut ctrl = controller(1);
    let id = RequestId(1);
    let chance = |ctrl: &SpecController| {
        let lane = ctrl.lane_state(id);
        lane.map_or(0.0, |l| l.copies.chances(4, 1, &[])[0])
    };
    let before = chance(&ctrl);
    for _ in 0..20 {
        let _ = ctrl.plan_draft(id, &cache, &text, 64);
        // A plain step, and the model writes what the copy would have proposed.
        ctrl.observe_tokens(id, &[50]);
        let _ = ctrl.verify_and_update(id, 11, 0, 0, 1)?;
    }
    assert!(
        chance(&ctrl) > before + 0.1,
        "{before} then {}",
        chance(&ctrl)
    );
    Ok(())
}
