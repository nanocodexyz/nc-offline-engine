//! Before cached state is evicted, the scheduler offers it once, complete, and in eviction order.
#![allow(clippy::panic)]

mod common;

use common::{Driver, config, scheduler, submit, tokens, with_suffix};
use engine_core::scheduler::Spill;

/// Runs one request to its end and returns everything the model has seen of it and after it.
fn turn(d: &mut Driver, prompt: Vec<u32>) -> Vec<u32> {
    let mut history = prompt.clone();
    let id = d.submit(submit(prompt, 40, Vec::new()));
    assert!(d.run_until(400, |d| d.completed.contains_key(&id)));
    history.extend(&d.emitted[&id]);
    history
}

fn spills(d: &mut Driver) -> Vec<Spill> {
    std::iter::from_fn(|| d.sched.next_spill()).collect()
}

#[test]
fn nothing_is_offered_while_the_pool_has_room() {
    let mut d = Driver::new(scheduler(config(2, 8, 256)), 0);
    let first = turn(&mut d, tokens(1, 2_000));
    assert_eq!(spills(&mut d).len(), 0);
    let _ = d.submit(submit(tokens(2, 2_000), 40, Vec::new()));
    assert_eq!(spills(&mut d).len(), 0);
    assert!(d.sched.find_ram_prefix_match_len(&first) >= 2_000);
}

#[test]
fn a_conversation_is_offered_with_all_its_pages_before_any_is_evicted() {
    let mut d = Driver::new(scheduler(config(2, 8, 128)), 0);
    let first = turn(&mut d, tokens(1, 2_000));
    let cached = d.sched.find_ram_prefix_match_len(&first);
    assert!(cached >= 2_000);
    let id = d.submit(submit(tokens(2, 3_000), 40, Vec::new()));
    let offered = spills(&mut d);
    // The newest state from the 2,000 tokens of the prompt, for a reply that comes back changed,
    // then the newest of all.
    let len = usize::try_from(cached).unwrap_or(0);
    assert_eq!(offered.len(), 2);
    for (spill, len) in offered.iter().zip([1_984, len]) {
        assert_eq!(spill.tokens, first[..len]);
        assert_eq!(spill.kv_pages.len(), len / 32);
    }
    assert_eq!(d.sched.find_ram_prefix_match_len(&first), cached);
    assert!(d.run_until(400, |d| d.completed.contains_key(&id)));
    assert!(d.sched.find_ram_prefix_match_len(&first) < cached);
}

#[test]
fn only_as_many_conversations_as_the_pool_needs_are_offered_oldest_first() {
    let mut d = Driver::new(scheduler(config(2, 16, 160)), 0);
    let all: Vec<Vec<u32>> = (1..=4)
        .map(|tag| turn(&mut d, tokens(tag, 1_000)))
        .collect();
    // 160 pages hold four conversations of 32 pages. The next prompt needs 63 and a few to grow.
    let _ = d.submit(submit(tokens(9, 2_000), 40, Vec::new()));
    let offered = spills(&mut d);
    assert_eq!(offered.len(), 4);
    for (pair, conversation) in offered.chunks(2).zip(&all) {
        assert!(pair.iter().all(|s| conversation.starts_with(&s.tokens)));
    }
}

#[test]
fn the_conversation_that_continues_is_not_offered_to_make_room_for_itself() {
    let mut d = Driver::new(scheduler(config(2, 8, 128)), 0);
    let first = turn(&mut d, tokens(1, 1_500));
    let second = turn(&mut d, tokens(2, 1_500));
    let _ = d.submit(submit(with_suffix(&first, 3, 1_200), 40, Vec::new()));
    let offered = spills(&mut d);
    assert_eq!(offered.len(), 2);
    assert!(offered.iter().all(|s| second.starts_with(&s.tokens)));
}

#[test]
fn a_preempted_request_is_offered_before_it_loses_its_pages() {
    let mut d = Driver::new(scheduler(config(2, 8, 128)), 0);
    let _ = d.submit(submit(tokens(1, 1_800), 900, Vec::new()));
    let _ = d.submit(submit(tokens(2, 1_800), 900, Vec::new()));
    let mut offered = Vec::new();
    while d.completed.len() < 2 {
        assert!(d.now < 100_000, "hung");
        let _ = d.step();
        // A slot that a copy has yet to fill holds nothing worth saving.
        let copying = d.sched.snapshot_invariants().pending_slot_copies > 0;
        let spills = spills(&mut d);
        assert!(!copying || spills.is_empty());
        offered.extend(spills);
    }
    assert!(d.sched.snapshot_invariants().total_preempted > 0);
    assert!(
        offered
            .iter()
            .any(|spill| spill.tokens.len() > 1_800 && spill.tokens[..1_800] == tokens(2, 1_800))
    );
    // What it had written before it was preempted does not count as its prompt.
    let _ = d.submit(submit(tokens(3, 3_500), 40, Vec::new()));
    let prompt = tokens(2, 1_800);
    assert!(spills(&mut d).iter().any(|s| prompt.starts_with(&s.tokens)));
}

#[test]
fn a_hinted_prefix_is_saved_again_when_only_its_state_is_still_cached() {
    let mut d = Driver::new(scheduler(config(2, 8, 128)), 0);
    let hint = 1_504;
    let saves_hint = |d: &mut Driver, prompt: Vec<u32>| {
        let id = d.submit(submit(prompt, 2, vec![hint]));
        let mut saved = false;
        while !d.completed.contains_key(&id) {
            assert!(d.now < 100_000, "hung");
            let _ = d.step();
            let save = d.sched.take_pending_ssd_save();
            saved |= save.is_some_and(|save| {
                save.token_len == hint && save.kv_pages.len() == hint as usize / 32
            });
        }
        saved
    };
    assert!(saves_hint(&mut d, tokens(1, 2_000)));
    let _ = turn(&mut d, tokens(2, 3_500));
    assert!(d.sched.resident_prefix_len(&tokens(1, 2_000)) < hint);
    assert!(saves_hint(&mut d, tokens(1, 2_000)));
}
