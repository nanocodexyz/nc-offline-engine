//! A cached prefix stays reusable, and a GDN slot never holds another request's state.
#![allow(clippy::panic)]

mod common;

use common::{Driver, PREFILL_OK, config, scheduler, submit, tokens, with_suffix};
use engine_core::scheduler::{DecodeBatchResult, DecodeLaneResult, SchedulerAction};
use engine_core::types::RequestId;

/// The measured record: prompt 9106, hints [8960, 9056], `ram_hit` 9056 at submit, then all 9106
/// tokens prefilled in 11 chunks because the checkpoint was evicted before admission.
#[test]
fn queued_request_keeps_the_prefix_hit_it_was_promised() {
    let mut d = Driver::new(scheduler(config(8, 16, 2_048)), 0);
    let shared = tokens(1, 9_060);
    let hints = vec![8_960, 9_056];
    let warm = d.submit(submit(with_suffix(&shared, 2, 40), 2, hints.clone()));
    assert!(d.run_until(200, |d| d.completed.contains_key(&warm)));
    for tag in 10..18 {
        let _ = d.submit(submit(tokens(tag, 200), 700, Vec::new()));
    }
    assert!(d.run_until(200, |d| {
        d.sched.snapshot_invariants().active_lanes == 8
            && d.sched.snapshot_invariants().queued_requests == 0
    }));
    let prompt = with_suffix(&shared, 3, 46);
    assert_eq!(prompt.len(), 9_106);
    assert_eq!(d.sched.find_ram_prefix_match_len(&prompt), 9_056);
    let id = d.submit(submit(prompt, 4, hints));
    assert!(d.run_until(4_000, |d| d.completed.contains_key(&id)));
    let chunks = d.prefills.iter().filter(|(req, _, _)| *req == id).count();
    assert_eq!(
        (d.first_start(id), d.prefilled_tokens(id)),
        (Some(9_056), 50),
        "promised 9056 cached tokens, prefilled in {chunks} chunks"
    );
}

#[test]
fn admission_never_evicts_the_checkpoint_it_is_about_to_use() {
    let mut d = Driver::new(scheduler(config(2, 4, 512)), 0);
    let shared = tokens(1, 1_024);
    let warm = d.submit(submit(with_suffix(&shared, 2, 10), 2, vec![1_024]));
    assert!(d.run_until(50, |d| d.completed.contains_key(&warm)));
    // Newer, unrelated checkpoints fill the bank; the shared one is now the eviction candidate.
    d.now += 10_000;
    let other = d.submit(submit(tokens(3, 270), 2, vec![128, 256]));
    assert!(d.run_until(50, |d| d.completed.contains_key(&other)));
    let busy = d.submit(submit(tokens(4, 20), 60, Vec::new()));
    assert!(d.run_until(20, |d| d.is_decoding(busy)));
    let snap = d.sched.snapshot_invariants();
    assert_eq!(snap.gdn_stats.free_slots, 0);
    let prompt = with_suffix(&shared, 9, 20);
    assert_eq!(d.sched.find_ram_prefix_match_len(&prompt), 1_024);
    let id = d.submit(submit(prompt, 2, Vec::new()));
    assert!(d.run_until(50, |d| d.completed.contains_key(&id)));
    assert_eq!(d.first_start(id), Some(1_024));
}

#[test]
fn aborting_a_new_lane_never_frees_another_lanes_slot() {
    let mut d = Driver::new(scheduler(config(3, 4, 512)), 0);
    let deep = tokens(1, 512);
    let shallow = tokens(2, 256);
    for (prefix, hint) in [(&deep, 512), (&shallow, 256)] {
        let id = d.submit(submit(with_suffix(prefix, 3, 10), 2, vec![hint]));
        assert!(d.run_until(50, |d| d.completed.contains_key(&id)));
    }
    // Two free slots, three admissions: the third takes the checkpoint slot the second copies from.
    assert_eq!(d.sched.snapshot_invariants().gdn_stats.free_slots, 2);
    let a = d.submit(submit(with_suffix(&deep, 5, 9), 4, Vec::new()));
    let b = d.submit(submit(with_suffix(&shallow, 6, 9), 4, Vec::new()));
    let c = d.submit(submit(tokens(7, 100), 4, Vec::new()));
    d.now += 20;
    assert!(matches!(
        d.sched.next_action(d.now),
        SchedulerAction::CopyStateSlot { .. }
    ));
    assert!(d.sched.abort_request(c, d.now).is_ok());
    let snap = d.sched.snapshot_invariants();
    assert_eq!(
        snap.gdn_stats.active_slots, snap.active_lanes,
        "an active lane lost its GDN slot"
    );
    assert!(d.run_until(200, |d| d.completed.contains_key(&a)
        && d.completed.contains_key(&b)));
    assert_eq!((d.first_start(a), d.first_start(b)), (Some(512), Some(256)));
}

/// The server hydrates while draining commands, which can fall between a checkpoint save and the
/// slot copy that fills it.
#[test]
fn ssd_hydrate_never_lands_in_a_slot_with_a_pending_copy() {
    let mut d = Driver::new(scheduler(config(2, 4, 512)), 0);
    let mut slots: Vec<Vec<u32>> = vec![Vec::new(); 4];
    let warm = d.submit(submit(tokens(8, 520), 2, vec![512]));
    assert!(d.run_until(50, |d| d.completed.contains_key(&warm)));
    let _ = d.submit(submit(tokens(2, 20), 60, Vec::new()));
    let _ = d.submit(submit(tokens(1, 1_100), 4, vec![256]));
    let hydrated = tokens(9, 256);
    let mut hydrate_slot = None;
    for _ in 0..12 {
        d.now += 10;
        let now = d.now;
        match d.sched.next_action(now) {
            SchedulerAction::CopyStateSlot { src_slot, dst_slot } => {
                let src = usize::try_from(src_slot.0).unwrap_or(0);
                let dst = usize::try_from(dst_slot.0).unwrap_or(0);
                slots[dst] = slots[src].clone();
            }
            SchedulerAction::RunPrefill(plan) => {
                let idx = usize::try_from(plan.slot_id.0).unwrap_or(0);
                if plan.start_pos == 0 {
                    slots[idx].clear();
                }
                slots[idx].extend_from_slice(&plan.tokens);
                let _ = d
                    .sched
                    .apply_prefill_result(plan.request_id, PREFILL_OK, now);
                let snap = d.sched.snapshot_invariants();
                if hydrate_slot.is_none()
                    && snap.pending_slot_copies > 0
                    && snap.gdn_stats.free_slots == 0
                    && let Some((slot, pages)) = d.sched.prepare_ssd_prefix_hydrate(&hydrated, now)
                {
                    let h = usize::try_from(slot.0).unwrap_or(0);
                    slots[h].clone_from(&hydrated);
                    d.sched
                        .commit_ssd_prefix_hydrate(&hydrated, slot, &pages, now);
                    hydrate_slot = Some(h);
                }
            }
            SchedulerAction::RunDecodeBatch(batch) => {
                let lanes = batch
                    .lanes
                    .iter()
                    .map(|l| DecodeLaneResult {
                        request_id: l.request_id,
                        draft_len: 0,
                        accepted_count: 0,
                        emitted_tokens: vec![3],
                    })
                    .collect();
                let _ = d
                    .sched
                    .apply_decode_result(DecodeBatchResult { lanes, gpu_us: 1 }, now);
            }
            _ => {}
        }
    }
    let Some(h) = hydrate_slot else {
        panic!("scenario never hydrated with a pending copy");
    };
    let probe = with_suffix(&hydrated, 5, 1);
    assert_eq!(d.sched.find_ram_prefix_match_len(&probe), 256);
    assert_eq!(
        slots[h], hydrated,
        "the hydrated prefix's checkpoint holds another request's state"
    );
}

#[test]
fn simultaneous_requests_prefill_a_shared_prefix_once() {
    let mut d = Driver::new(scheduler(config(8, 16, 2_048)), 0);
    let shared = tokens(1, 9_060);
    let hints = vec![8_960, 9_056];
    let ids: Vec<RequestId> = (0..8)
        .map(|i| d.submit(submit(with_suffix(&shared, 20 + i, 40), 2, hints.clone())))
        .collect();
    assert!(d.run_until(2_000, |d| d.completed.len() == 8));
    let total: u32 = ids.iter().map(|id| d.prefilled_tokens(*id)).sum();
    assert_eq!(
        total,
        9_100 + 7 * 44,
        "8 lanes prefilled {total} tokens for one 9056-token prefix"
    );
}

#[test]
fn conversation_stays_cached_when_its_prefix_pages_were_computed_twice() {
    // KV pages outlive GDN checkpoints: 16 slots against 2048 pages.
    let mut d = Driver::new(scheduler(config(1, 3, 1_024)), 0);
    let system = tokens(1, 512);
    let first = d.submit(submit(with_suffix(&system, 2, 20), 2, vec![512]));
    assert!(d.run_until(50, |d| d.completed.contains_key(&first)));
    d.now += 10_000;
    for tag in 3..6 {
        let id = d.submit(submit(tokens(tag, 300), 2, vec![288]));
        assert!(d.run_until(50, |d| d.completed.contains_key(&id)));
    }
    let turn_one = with_suffix(&system, 7, 795);
    assert_eq!(d.sched.find_ram_prefix_match_len(&turn_one), 0);
    let id = d.submit(submit(turn_one.clone(), 2, vec![1_280]));
    assert!(d.run_until(50, |d| d.completed.contains_key(&id)));
    let turn_two = with_suffix(&turn_one, 8, 40);
    assert_eq!(
        d.sched.find_ram_prefix_match_len(&turn_two),
        1_280,
        "turn two cannot reuse turn one"
    );
}

#[test]
fn incremental_decode_checkpoints_match_and_resident_pages_stays_exact() {
    use engine_core::CanaryFlags;
    use engine_core::radix_kv::RadixKvPool;

    // 1. RadixKvPool::resident_pages() and register_prefix_from() match full scans across evictions.
    let mut pool = RadixKvPool::new(16, CanaryFlags::none());
    let prompt = tokens(77, 128);
    let mut pages = Vec::new();
    for _ in 0..4 {
        let p = pool.allocate_page(1).unwrap_or_else(|e| panic!("{e}"));
        pages.push(p);
    }
    let (node2, b2) = pool
        .register_prefix_from(&prompt[..64], &pages[..2], 0, 0, 1)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(b2, 2);
    let (node4, b4) = pool
        .register_prefix_from(&prompt, &pages, b2, node2, 2)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(b4, 4);
    assert_eq!(pool.match_prefix(&prompt).matched_tokens, 128);
    let st = pool.stats();
    assert_eq!(pool.resident_pages(), st.pinned_pages + st.cached_pages);
    for &p in &pages {
        pool.release_page(p, 3).unwrap_or_else(|e| panic!("{e}"));
    }
    assert_eq!(pool.evict_lru(2), 2);
    // Hinting stale node4 falls back cleanly to root.
    let p_new = pool.allocate_page(4).unwrap_or_else(|e| panic!("{e}"));
    let p_new2 = pool.allocate_page(4).unwrap_or_else(|e| panic!("{e}"));
    pages[2] = p_new;
    pages[3] = p_new2;
    let (_, b_re) = pool
        .register_prefix_from(&prompt, &pages, 4, node4, 5)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(b_re, 4);
    let st2 = pool.stats();
    assert_eq!(pool.resident_pages(), st2.pinned_pages + st2.cached_pages);

    // 2. Multi-chunk prefill + decode checkpoint saving produces reusable checkpoints at 32-token boundaries.
    let mut d = Driver::new(scheduler(config(2, 6, 512)), 0);
    let base_prompt = tokens(42, 65);
    let first = d.submit(submit(base_prompt.clone(), 40, Vec::new()));
    assert!(d.run_until(200, |d| d.completed.contains_key(&first)));
    let mut follow_up = base_prompt;
    follow_up.extend_from_slice(&d.emitted[&first][..31]);
    follow_up.push(999_999);
    assert_eq!(d.sched.find_ram_prefix_match_len(&follow_up), 96);
}

#[test]
fn one_long_prompt_does_not_flush_other_conversations() {
    let mut d = Driver::new(scheduler(config(8, 16, 4_096)), 0);
    let mut prompts = Vec::new();
    for tag in 1..=6 {
        let prompt = tokens(tag, 400);
        let id = d.submit(submit(prompt.clone(), 2, vec![384]));
        assert!(d.run_until(50, |d| d.completed.contains_key(&id)));
        prompts.push(prompt);
    }
    d.now += 5_000;
    let long = d.submit(submit(tokens(40, 60_000), 2, Vec::new()));
    assert!(d.run_until(300, |d| d.completed.contains_key(&long)));
    let kept = prompts
        .iter()
        .filter(|p| d.sched.find_ram_prefix_match_len(p) == 384)
        .count();
    assert!(
        kept >= 5,
        "one 60k prompt left {kept} of 6 conversations cached"
    );
}

#[test]
fn inline_checkpoint_avoids_tail_split_and_cleans_up_on_abort() {
    let mut d = Driver::new(scheduler(config(4, 8, 512)), 0);
    let prompt = tokens(11, 79);
    let id = d.submit(submit(prompt.clone(), 2, Vec::new()));
    assert!(d.run_until(50, |d| d.completed.contains_key(&id)));
    let chunks: Vec<_> = d
        .prefills
        .iter()
        .filter(|(req, _, _)| *req == id)
        .copied()
        .collect();
    assert_eq!(chunks, vec![(id, 0, 79)], "expected single unsplit chunk");
    let followup = with_suffix(&prompt[..64], 12, 20);
    assert_eq!(d.sched.find_ram_prefix_match_len(&followup), 64);

    // Aborting an in-flight prefill with an inline checkpoint must release the reserved slot.
    let mut sched = scheduler(config(2, 4, 256));
    let Ok(req) = sched.submit_request(submit(tokens(22, 108), 2, Vec::new()), 10) else {
        panic!("submit failed");
    };
    let plan = match sched.next_action(20) {
        SchedulerAction::RunPrefill(p) => p,
        other => panic!("expected RunPrefill, got {other:?}"),
    };
    let Some(cp) = plan.inline_checkpoint else {
        panic!("expected inline checkpoint");
    };
    assert_eq!(cp.token_offset, 96);
    assert_eq!(plan.tokens.len(), 108);
    assert!(sched.abort_request(req, 30).is_ok());
    let snap = sched.snapshot_invariants();
    assert_eq!(snap.gdn_stats.active_slots, 0);
    assert_eq!(snap.gdn_stats.checkpoint_slots, 0);
    assert_eq!(snap.gdn_stats.free_slots, 4);
}

#[test]
fn suffix_cache_tail_slice_matches_full_ingest() {
    use engine_core::speculator::{DEFAULT_SUFFIX_CAPACITY, SuffixCache};

    let cap = usize::try_from(DEFAULT_SUFFIX_CAPACITY).unwrap_or(4096);
    let half = (cap / 2).max(1);
    let lens = [128usize, cap - 1, cap, cap + 1, cap + half, cap + half + 1];
    for len in lens {
        // Mix unique tokens with repeated 4-grams across compaction boundaries.
        let prompt: Vec<u32> = (0..len)
            .map(|i| {
                if i % 64 < 8 {
                    10_000 + u32::try_from(i % 8).unwrap_or(0)
                } else {
                    100 + u32::try_from(i).unwrap_or(0)
                }
            })
            .collect();
        let mut full = SuffixCache::new(DEFAULT_SUFFIX_CAPACITY);
        full.ingest(&prompt);
        let slice = if prompt.len() > cap {
            let drops = (prompt.len() - cap - 1) / half + 1;
            &prompt[drops * half..]
        } else {
            &prompt
        };
        let mut sliced = SuffixCache::new(DEFAULT_SUFFIX_CAPACITY);
        sliced.ingest(slice);
        assert_eq!(full.len(), sliced.len(), "len mismatch at prompt len {len}");
        // Verify identical PLD drafts for queries from dropped prefix, boundary, repeated grams, and tail.
        let probes = [
            &prompt[0..4],
            &prompt[len / 2..len / 2 + 4],
            &prompt[len.saturating_sub(64)..len.saturating_sub(60)],
            &prompt[len.saturating_sub(12)..len.saturating_sub(8)],
        ];
        for probe in probes {
            assert_eq!(
                full.draft_pld(probe, 7),
                sliced.draft_pld(probe, 7),
                "draft_pld mismatch at prompt len {len}"
            );
        }
    }
}
