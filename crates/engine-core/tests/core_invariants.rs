use engine_core::CanaryFlags;
use engine_core::ane_policy::{AnePolicy, AnePolicyConfig, CircuitState};
use engine_core::budget::{MemoryGovernor, PressureLevel};
use engine_core::gdn_bank::GdnBank;
use engine_core::radix_kv::{DiskPrefixMeta, RadixKvPool};
use engine_core::scheduler::{
    DecodeBatchResult, DecodeLaneResult, PrefillResult, RequestEvent, Scheduler, SchedulerAction,
    SubmitRequest,
};
use engine_core::speculator::{DraftStrategy, SpecController, SuffixCache};
use engine_core::types::{
    CoreError, EngineConfig, FinishReason, KV_PAGE_TOKENS, RequestId, RequestPhase, SamplingParams,
    WeightPhase,
};

fn test_config() -> EngineConfig {
    let cfg = EngineConfig {
        max_lanes: 4,
        max_kv_pages: 32,
        max_state_slots: 8,
        kv_page_tokens: KV_PAGE_TOKENS,
        prefill_chunk_tokens: 64,
        ane_min_tokens: 32,
        idle_release_ms: 1_000,
        metal_budget_bytes: 1_000_000,
        host_reserve_bytes: 100_000,
        kv_page_bytes: 10_000,
        state_slot_bytes: 20_000,
        weights_bytes: 400_000,
        ane_bytes: 100_000,
        eos_token_id: 999_999,
    };
    assert!(cfg.validate().is_ok());
    assert_eq!(cfg.kv_page_tokens, 32);
    cfg
}

fn make_prompt(seed: u32, len: u32) -> Vec<u32> {
    assert!(len > 0);
    let mut tokens = Vec::new();
    for idx in 0..len {
        tokens.push(seed.saturating_mul(1000).saturating_add(idx + 1));
    }
    assert_eq!(u32::try_from(tokens.len()).unwrap_or(0), len);
    tokens
}

fn assert_clean_invariants(sched: &Scheduler) {
    let snap = sched.snapshot_invariants();
    assert!(snap.budget.total_allocated_bytes <= snap.budget.metal_budget_bytes);
    assert_eq!(
        snap.kv_stats.free_pages + snap.kv_stats.pinned_pages + snap.kv_stats.cached_pages,
        snap.kv_stats.total_pages
    );
    assert_eq!(
        snap.gdn_stats.free_slots + snap.gdn_stats.active_slots + snap.gdn_stats.checkpoint_slots,
        snap.gdn_stats.total_slots
    );
    assert!(!snap.gdn_stats.double_free_detected);
    assert_eq!(snap.kv_stats.refcount_sum, snap.expected_kv_refcount_sum);
    assert!(snap.spec_pos_consistent);
    assert!(snap.prefix_match_valid);
    assert!(snap.kv_budget_matches);
    assert!(snap.state_budget_matches);
    if snap.weight_phase != WeightPhase::Loaded {
        assert_eq!(snap.active_lanes, 0);
    }
}

fn drive_until_complete(sched: &mut Scheduler, start_ms: u64) -> Result<(u64, bool), CoreError> {
    assert!(start_ms < u64::MAX - 10_000);
    let mut now = start_ms;
    let mut saw_copy = false;
    let mut completed = false;
    for _ in 0..32 {
        now += 10;
        let action = sched.next_action(now);
        assert_clean_invariants(sched);
        match action {
            SchedulerAction::CopyStateSlot { .. } => saw_copy = true,
            SchedulerAction::RunPrefill(plan) => {
                let events = sched.apply_prefill_result(
                    plan.request_id,
                    PrefillResult {
                        next_token: 42,
                        ane_used: plan.use_ane,
                        ane_faulted: false,
                        gpu_us: 100,
                        ane_us: 80,
                    },
                    now,
                )?;
                if events
                    .iter()
                    .any(|e| matches!(e, RequestEvent::Completed { .. }))
                {
                    completed = true;
                }
            }
            SchedulerAction::RunDecodeBatch(batch) => {
                let lanes = batch
                    .lanes
                    .iter()
                    .map(|l| {
                        let accepted = l.draft_horizon.min(1);
                        let count = usize::try_from(accepted + 1).unwrap_or(1);
                        DecodeLaneResult {
                            request_id: l.request_id,
                            draft_len: l.draft_horizon,
                            accepted_count: accepted,
                            emitted_tokens: vec![77, 78][..count].to_vec(),
                        }
                    })
                    .collect();
                let events =
                    sched.apply_decode_result(DecodeBatchResult { lanes, gpu_us: 50 }, now)?;
                if events
                    .iter()
                    .any(|e| matches!(e, RequestEvent::Completed { .. }))
                {
                    completed = true;
                }
            }
            SchedulerAction::Idle => {
                if completed {
                    break;
                }
            }
            SchedulerAction::ReleaseWeights | SchedulerAction::RestoreWeights => {}
        }
    }
    assert!(completed);
    Ok((now, saw_copy))
}

#[test]
fn budget_governor_tracks_allocations_and_canary() -> Result<(), CoreError> {
    let cfg = test_config();
    let mut gov = MemoryGovernor::new(&cfg, CanaryFlags::none())?;
    assert_eq!(gov.pressure_level(), PressureLevel::Normal);
    gov.allocate_kv(300_000)?;
    assert_eq!(gov.pressure_level(), PressureLevel::Elevated);
    gov.allocate_state(150_000)?;
    assert_eq!(gov.pressure_level(), PressureLevel::Critical);
    assert_eq!(gov.allocate_scratch(100_000), Err(CoreError::OutOfMemory));
    gov.release_kv(300_000)?;
    gov.release_state(150_000)?;

    let canary = CanaryFlags {
        exceed_memory_budget: true,
        ..CanaryFlags::none()
    };
    let mut cgov = MemoryGovernor::new(&cfg, canary)?;
    cgov.allocate_kv(900_000)?;
    assert!(!cgov.within_budget());
    Ok(())
}

#[test]
fn radix_kv_prefix_sharing_lru_and_disk_meta() -> Result<(), CoreError> {
    let mut pool = RadixKvPool::new(4, CanaryFlags::none());
    let prompt = make_prompt(7, 64);
    let p0 = pool.allocate_page(10)?;
    let p1 = pool.allocate_page(10)?;
    let _ = pool.register_prefix(&prompt, &[p0, p1], 10)?;
    let matched = pool.match_prefix(&prompt);
    assert_eq!(matched.matched_tokens, 64);
    assert_eq!(matched.page_ids, vec![p0, p1]);
    assert!(pool.verify_prefix_pages(&prompt, &matched.page_ids));
    pool.release_page(p0, 20)?;
    pool.release_page(p1, 20)?;
    assert_eq!(pool.stats().cached_pages, 2);
    assert_eq!(pool.evict_lru(1), 1);
    assert_eq!(pool.stats().cached_pages, 1);

    let mut meta = DiskPrefixMeta::new(0x1234, 64, vec![11, 22]);
    assert!(meta.verify());
    meta.page_hashes[0] = 99;
    assert!(!meta.verify());
    Ok(())
}

#[test]
fn gdn_bank_checkpoints_lru_and_double_free_canary() -> Result<(), CoreError> {
    let mut bank = GdnBank::new(2, CanaryFlags::none());
    let s0 = bank.alloc_slot(1)?;
    let s1 = bank.alloc_slot(2)?;
    bank.save_checkpoint(s0, 0xABCD, 64, 5)?;
    assert_eq!(bank.find_checkpoint(0xABCD, 64), Some(s0));
    let _ = bank.copy_plan(s0, s1)?;
    let s2 = bank.alloc_slot(10)?;
    assert_eq!(s2, s0);
    assert_eq!(bank.find_checkpoint(0xABCD, 64), None);

    let canary = CanaryFlags {
        double_free_slot: true,
        ..CanaryFlags::none()
    };
    let mut cbank = GdnBank::new(2, canary);
    let cs0 = cbank.alloc_slot(1)?;
    cbank.free_slot(cs0, 2)?;
    assert!(cbank.stats().double_free_detected);
    assert!(cbank.stats().free_slots > cbank.stats().total_slots);
    Ok(())
}

#[test]
fn ane_policy_circuit_breaker_and_canary() {
    let cfg = AnePolicyConfig {
        enabled: true,
        ane_min_tokens: 64,
        fault_threshold: 2,
        cooldown_ms: 500,
    };
    let mut policy = AnePolicy::new(cfg, CanaryFlags::none());
    assert!(!policy.should_use_ane(32, 0));
    assert!(policy.should_use_ane(64, 0));
    policy.record_fault(10);
    assert_eq!(policy.state(), CircuitState::Closed);
    policy.record_fault(20);
    assert_eq!(policy.state(), CircuitState::Open { opened_at_ms: 20 });
    assert!(!policy.should_use_ane(128, 100));
    assert!(policy.should_use_ane(128, 520));
    assert_eq!(policy.state(), CircuitState::HalfOpen);
    assert!(!policy.should_use_ane(128, 521));
    policy.record_success(400);
    assert_eq!(policy.state(), CircuitState::Closed);

    let canary = CanaryFlags {
        skip_ane_fallback: true,
        ..CanaryFlags::none()
    };
    let mut cpolicy = AnePolicy::new(cfg, canary);
    cpolicy.record_fault(10);
    cpolicy.record_fault(20);
    assert_eq!(cpolicy.state(), CircuitState::Closed);
    assert!(cpolicy.should_use_ane(128, 30));
}

#[test]
fn speculator_pld_dflash_and_rollback_canary() -> Result<(), CoreError> {
    let mut cache = SuffixCache::new(64);
    let prompt = vec![10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40];
    cache.ingest(&prompt);
    let draft = cache.draft_pld(&prompt, 7);
    assert_eq!(draft, vec![50, 60, 70, 80, 10, 20, 30]);

    let mut ctrl = SpecController::new(true, CanaryFlags::none());
    let req_id = RequestId(1);
    ctrl.register_lane(req_id);
    let plan = ctrl.plan_draft(req_id, &cache, &prompt, 10);
    assert_eq!(plan.strategy, DraftStrategy::Pld);
    assert_eq!(plan.horizon, 7);
    let outcome = ctrl.verify_and_update(req_id, 12, 4, 2, 3)?;
    assert_eq!(outcome.rollback_tokens, 2);
    assert_eq!(outcome.rollback_pos, 15);

    let canary = CanaryFlags {
        bad_spec_rollback: true,
        ..CanaryFlags::none()
    };
    let mut cctrl = SpecController::new(true, canary);
    cctrl.register_lane(req_id);
    let coutcome = cctrl.verify_and_update(req_id, 12, 4, 1, 2)?;
    assert_ne!(coutcome.rollback_pos, 14);
    Ok(())
}

#[test]
fn scheduler_prefix_reuse_and_abort() -> Result<(), CoreError> {
    let cfg = test_config();
    let mut sched = Scheduler::new(
        cfg,
        AnePolicyConfig::default(),
        true,
        CanaryFlags::none(),
        0,
    )?;
    let shared_prefix = make_prompt(1, 64);
    let mut p1 = shared_prefix.clone();
    p1.extend_from_slice(&[500, 501, 502]);
    let r1 = sched.submit_request(
        SubmitRequest {
            prompt_tokens: p1,
            max_tokens: 4,
            sampling: SamplingParams::default(),
            stop_tokens: Vec::new(),
            prefix_hints: Vec::new(),
            reasoning: None,
        },
        10,
    )?;
    let (now, saw_copy) = drive_until_complete(&mut sched, 10)?;
    assert!(saw_copy);
    assert_eq!(
        sched.request_phase(r1),
        Some(RequestPhase::Completed {
            finish_reason: FinishReason::Length,
        })
    );

    let mut p2 = shared_prefix;
    p2.extend_from_slice(&[600, 601]);
    let r2 = sched.submit_request(
        SubmitRequest {
            prompt_tokens: p2,
            max_tokens: 2,
            sampling: SamplingParams::default(),
            stop_tokens: Vec::new(),
            prefix_hints: Vec::new(),
            reasoning: None,
        },
        now + 10,
    )?;
    assert!(matches!(
        sched.next_action(now + 20),
        SchedulerAction::CopyStateSlot { .. }
    ));
    let SchedulerAction::RunPrefill(plan2) = sched.next_action(now + 30) else {
        return Err(CoreError::InvalidState);
    };
    assert_eq!(plan2.request_id, r2);
    assert_eq!(plan2.start_pos, 64);
    assert_eq!(plan2.tokens.len(), 2);
    let _ = sched.abort_request(r2, now + 40)?;
    let _ = sched.apply_prefill_result(
        r2,
        PrefillResult {
            next_token: 1,
            ane_used: false,
            ane_faulted: false,
            gpu_us: 10,
            ane_us: 0,
        },
        now + 45,
    )?;
    assert_clean_invariants(&sched);
    Ok(())
}

#[test]
fn scheduler_idle_weight_release_and_restore() -> Result<(), CoreError> {
    let cfg = test_config();
    let mut sched = Scheduler::new(
        cfg,
        AnePolicyConfig::default(),
        false,
        CanaryFlags::none(),
        0,
    )?;
    assert_eq!(sched.next_action(500), SchedulerAction::Idle);
    assert_eq!(sched.next_action(1_500), SchedulerAction::ReleaseWeights);
    sched.apply_weights_released(1_510)?;
    assert_clean_invariants(&sched);
    assert_eq!(
        sched.snapshot_invariants().weight_phase,
        WeightPhase::Released
    );

    let _ = sched.submit_request(
        SubmitRequest {
            prompt_tokens: make_prompt(3, 16),
            max_tokens: 1,
            sampling: SamplingParams::default(),
            stop_tokens: Vec::new(),
            prefix_hints: Vec::new(),
            reasoning: None,
        },
        1_520,
    )?;
    assert_eq!(sched.next_action(1_530), SchedulerAction::RestoreWeights);
    sched.apply_weights_restored(1_540)?;
    assert_eq!(
        sched.snapshot_invariants().weight_phase,
        WeightPhase::Loaded
    );
    assert_clean_invariants(&sched);
    Ok(())
}

#[test]
fn scheduler_canaries_trigger_invariant_violations() -> Result<(), CoreError> {
    let cfg = test_config();
    let release_canary = CanaryFlags {
        release_while_active: true,
        ..CanaryFlags::none()
    };
    let mut sched = Scheduler::new(cfg, AnePolicyConfig::default(), false, release_canary, 0)?;
    let _ = sched.submit_request(
        SubmitRequest {
            prompt_tokens: make_prompt(2, 16),
            max_tokens: 4,
            sampling: SamplingParams::default(),
            stop_tokens: Vec::new(),
            prefix_hints: Vec::new(),
            reasoning: None,
        },
        0,
    )?;
    assert_eq!(sched.next_action(2_000), SchedulerAction::ReleaseWeights);
    let snap = sched.snapshot_invariants();
    assert_eq!(snap.weight_phase, WeightPhase::Releasing);
    assert_eq!(snap.active_lanes, 1);

    let leak_canary = CanaryFlags {
        leak_kv_page: true,
        ..CanaryFlags::none()
    };
    let mut pool = RadixKvPool::new(4, leak_canary);
    let p0 = pool.allocate_page(1)?;
    pool.release_page(p0, 2)?;
    let stats = pool.stats();
    assert!(stats.free_pages + stats.pinned_pages + stats.cached_pages < stats.total_pages);

    let drop_canary = CanaryFlags {
        drop_refcount: true,
        ..CanaryFlags::none()
    };
    let mut rpool = RadixKvPool::new(4, drop_canary);
    let rp0 = rpool.allocate_page(1)?;
    rpool.retain_page(rp0)?;
    assert_eq!(rpool.stats().refcount_sum, 1);

    let corrupt_canary = CanaryFlags {
        corrupt_prefix_match: true,
        ..CanaryFlags::none()
    };
    let mut cpool = RadixKvPool::new(4, corrupt_canary);
    let p_a = make_prompt(1, 32);
    let p_b = make_prompt(9, 32);
    let cp0 = cpool.allocate_page(1)?;
    let _ = cpool.register_prefix(&p_a, &[cp0], 1)?;
    let bad_match = cpool.match_prefix(&p_b);
    assert_eq!(bad_match.matched_tokens, 32);
    assert!(!cpool.verify_prefix_pages(&p_b, &bad_match.page_ids));
    Ok(())
}

#[test]
fn scheduler_tight_budget_eviction_keeps_governor_synced() -> Result<(), CoreError> {
    let mut cfg = test_config();
    cfg.max_lanes = 2;
    cfg.max_kv_pages = 16;
    cfg.max_state_slots = 6;
    cfg.metal_budget_bytes = cfg.weights_bytes + cfg.ane_bytes + 70_000;
    let mut sched = Scheduler::new(
        cfg,
        AnePolicyConfig::default(),
        false,
        CanaryFlags::none(),
        0,
    )?;
    let mut now = 0u64;
    for seed in 1u32..=6 {
        let _ = sched.submit_request(
            SubmitRequest {
                prompt_tokens: make_prompt(seed, 64),
                max_tokens: 2,
                sampling: SamplingParams::default(),
                stop_tokens: Vec::new(),
                prefix_hints: Vec::new(),
                reasoning: None,
            },
            now,
        )?;
        let (next_now, _) = drive_until_complete(&mut sched, now)?;
        now = next_now + 10;
        assert_clean_invariants(&sched);
    }
    assert_eq!(sched.snapshot_invariants().total_completed, 6);
    Ok(())
}

#[test]
fn radix_kv_unretained_prefix_never_pins_cached_ancestor() -> Result<(), CoreError> {
    let mut pool = RadixKvPool::new(4, CanaryFlags::none());
    let prompt_a = make_prompt(1, 32);
    let p0 = pool.allocate_page(1)?;
    let _ = pool.register_prefix(&prompt_a, &[p0], 1)?;
    pool.release_page(p0, 2)?;
    assert_eq!(pool.stats().cached_pages, 1);

    let mut prompt_b = prompt_a;
    prompt_b.extend_from_slice(&make_prompt(2, 32));
    let p1 = pool.allocate_page(3)?;
    let p2 = pool.allocate_page(3)?;
    let _ = pool.register_prefix(&prompt_b, &[p1, p2], 3)?;
    assert_eq!(pool.stats().cached_pages, 1);
    assert_eq!(pool.evict_lru(1), 1);
    assert_eq!(pool.stats().cached_pages, 0);
    pool.release_page(p2, 4)?;
    pool.release_page(p1, 4)?;
    assert_eq!(pool.stats().free_pages, 4);
    Ok(())
}

fn drive_recording_last_prefill(
    sched: &mut Scheduler,
    start_ms: u64,
) -> Result<(u64, u32, usize), CoreError> {
    assert!(start_ms < u64::MAX - 10_000);
    let mut now = start_ms;
    let mut last_start = 0u32;
    let mut last_len = 0usize;
    let mut completed = false;
    for _ in 0..64 {
        now += 10;
        match sched.next_action(now) {
            SchedulerAction::RunPrefill(plan) => {
                last_start = plan.start_pos;
                last_len = plan.tokens.len();
                let ev = sched.apply_prefill_result(
                    plan.request_id,
                    PrefillResult {
                        next_token: 42,
                        ane_used: false,
                        ane_faulted: false,
                        gpu_us: 100,
                        ane_us: 0,
                    },
                    now,
                )?;
                completed |= ev
                    .iter()
                    .any(|e| matches!(e, RequestEvent::Completed { .. }));
            }
            SchedulerAction::RunDecodeBatch(batch) => {
                let lanes = batch
                    .lanes
                    .iter()
                    .map(|l| DecodeLaneResult {
                        request_id: l.request_id,
                        draft_len: 0,
                        accepted_count: 0,
                        emitted_tokens: vec![77],
                    })
                    .collect();
                let ev = sched.apply_decode_result(DecodeBatchResult { lanes, gpu_us: 50 }, now)?;
                completed |= ev
                    .iter()
                    .any(|e| matches!(e, RequestEvent::Completed { .. }));
            }
            SchedulerAction::Idle if completed => break,
            _ => {}
        }
    }
    assert!(completed);
    Ok((now, last_start, last_len))
}

#[test]
fn fine_grained_prefix_checkpoint_and_metrics_with_1024_chunks() -> Result<(), CoreError> {
    let mut cfg = test_config();
    cfg.max_kv_pages = 300;
    cfg.max_state_slots = 10;
    cfg.prefill_chunk_tokens = 1024;
    cfg.metal_budget_bytes = 20_000_000;
    let mut sched = Scheduler::new(
        cfg,
        AnePolicyConfig::default(),
        true,
        CanaryFlags::none(),
        0,
    )?;
    let shared_6904 = make_prompt(11, 6904);
    let _ = sched.submit_request(
        SubmitRequest {
            prompt_tokens: shared_6904.clone(),
            max_tokens: 2,
            sampling: SamplingParams::default(),
            stop_tokens: Vec::new(),
            prefix_hints: Vec::new(),
            reasoning: None,
        },
        10,
    )?;
    let (now, last_start, last_len) = drive_recording_last_prefill(&mut sched, 10)?;
    assert_eq!(last_start, 6880);
    assert_eq!(last_len, 24);
    let r2 = sched.submit_request(
        SubmitRequest {
            prompt_tokens: shared_6904,
            max_tokens: 2,
            sampling: SamplingParams::default(),
            stop_tokens: Vec::new(),
            prefix_hints: Vec::new(),
            reasoning: None,
        },
        now + 10,
    )?;
    assert!(matches!(
        sched.next_action(now + 20),
        SchedulerAction::CopyStateSlot { .. }
    ));
    let SchedulerAction::RunPrefill(plan2) = sched.next_action(now + 30) else {
        return Err(CoreError::InvalidState);
    };
    assert_eq!(plan2.request_id, r2);
    assert_eq!(plan2.start_pos, 6880);
    assert_eq!(plan2.tokens.len(), 24);
    assert!(plan2.want_logits);
    let snap = sched.snapshot_invariants();
    assert_eq!(snap.total_prefix_hit_tokens, 6880);
    assert_eq!(snap.total_prefix_prompt_tokens, 6904 * 2);
    assert_clean_invariants(&sched);
    Ok(())
}

#[test]
fn gdn_bank_evicts_older_and_shallow_checkpoints_never_active() -> Result<(), CoreError> {
    let mut bank = GdnBank::new(4, CanaryFlags::none());
    let active = bank.alloc_slot(10)?;
    let deep = bank.alloc_slot(10)?;
    let shallow = bank.alloc_slot(10)?;
    let medium = bank.alloc_slot(10)?;
    bank.save_checkpoint(deep, 0x1001, 4096, 100)?;
    bank.save_checkpoint(shallow, 0x1002, 256, 200)?;
    bank.save_checkpoint(medium, 0x1003, 1024, 300)?;
    let evicted1 = bank.evict_lru_checkpoint();
    assert_eq!(evicted1, Some(shallow));
    assert!(bank.is_active(active));
    assert_eq!(bank.find_checkpoint(0x1001, 4096), Some(deep));

    let fresh = bank.alloc_slot(10_000)?;
    bank.save_checkpoint(fresh, 0x1004, 128, 10_000)?;
    let evicted2 = bank.evict_lru_checkpoint();
    assert_eq!(evicted2, Some(medium));
    let evicted3 = bank.evict_lru_checkpoint();
    assert_eq!(evicted3, Some(deep));
    assert!(bank.is_active(active));
    assert_eq!(bank.find_checkpoint(0x1004, 128), Some(fresh));
    Ok(())
}

fn make_submit(prompt_tokens: Vec<u32>, max_tokens: u32) -> SubmitRequest {
    assert!(!prompt_tokens.is_empty());
    assert!(max_tokens > 0);
    SubmitRequest {
        prompt_tokens,
        max_tokens,
        sampling: SamplingParams::default(),
        stop_tokens: Vec::new(),
        prefix_hints: Vec::new(),
        reasoning: None,
    }
}

#[test]
fn scheduler_prioritizes_short_suffix_prefills_for_batched_decode() -> Result<(), CoreError> {
    let mut cfg = test_config();
    cfg.max_lanes = 4;
    cfg.max_kv_pages = 64;
    cfg.max_state_slots = 10;
    cfg.prefill_chunk_tokens = 128;
    cfg.metal_budget_bytes = 5_000_000;
    let mut sched = Scheduler::new(
        cfg,
        AnePolicyConfig::default(),
        false,
        CanaryFlags::none(),
        0,
    )?;
    let shared = make_prompt(21, 128);
    let mut warm_seed = shared.clone();
    warm_seed.extend_from_slice(&[901, 902, 903, 904]);
    let _ = sched.submit_request(make_submit(warm_seed, 2), 10)?;
    let (now, _) = drive_until_complete(&mut sched, 10)?;
    let mut p_a = shared.clone();
    p_a.extend_from_slice(&[910, 911, 912]);
    let mut p_b = shared;
    p_b.extend_from_slice(&[920, 921, 922]);
    let r_a = sched.submit_request(make_submit(p_a, 4), now + 10)?;
    let r_b = sched.submit_request(make_submit(p_b, 4), now + 10)?;
    let mut t = now + 20;
    let mut prefilled = Vec::new();
    let mut first_decode_lanes = 0usize;
    for _ in 0..10 {
        t += 5;
        match sched.next_action(t) {
            SchedulerAction::RunPrefill(plan) => {
                prefilled.push(plan.request_id);
                let res = PrefillResult {
                    next_token: 55,
                    ane_used: false,
                    ane_faulted: false,
                    gpu_us: 20,
                    ane_us: 0,
                };
                let _ = sched.apply_prefill_result(plan.request_id, res, t)?;
            }
            SchedulerAction::RunDecodeBatch(batch) => {
                first_decode_lanes = batch.lanes.len();
                break;
            }
            _ => {}
        }
    }
    assert_eq!(prefilled, vec![r_a, r_b]);
    assert_eq!(first_decode_lanes, 2);
    assert_clean_invariants(&sched);
    Ok(())
}

#[test]
fn speculator_dflash_cooldown_and_cheap_probe() -> Result<(), CoreError> {
    let cache = SuffixCache::new(64);
    let history = vec![1, 2, 3, 4, 5, 6];
    let mut ctrl = SpecController::new(true, CanaryFlags::none());
    let req_id = RequestId(9);
    ctrl.register_lane(req_id);
    let initial = ctrl.plan_draft(req_id, &cache, &history, 32);
    assert_eq!(initial.strategy, DraftStrategy::DFlash2 { horizon: 7 });
    let _ = ctrl.verify_and_update(req_id, 6, 7, 0, 1)?;
    for _ in 0..12 {
        let plan = ctrl.plan_draft(req_id, &cache, &history, 32);
        assert_eq!(plan.strategy, DraftStrategy::None);
    }
    let probe = ctrl.plan_draft(req_id, &cache, &history, 32);
    assert_eq!(probe.strategy, DraftStrategy::DFlash2 { horizon: 1 });
    Ok(())
}

fn assert_dflash_probe_after_cooldown(
    ctrl: &mut SpecController,
    req_id: RequestId,
    cache: &SuffixCache,
    history: &[u32],
    expected_steps: u32,
) {
    assert!(expected_steps > 0);
    for _ in 0..expected_steps {
        let plan = ctrl.plan_draft(req_id, cache, history, 32);
        assert_eq!(plan.strategy, DraftStrategy::None);
    }
    let probe = ctrl.plan_draft(req_id, cache, history, 32);
    assert_eq!(probe.strategy, DraftStrategy::DFlash2 { horizon: 1 });
}

#[test]
fn speculator_dflash_probe_backoff_promotion_and_marginal_tolerance() -> Result<(), CoreError> {
    let cache = SuffixCache::new(64);
    let history = vec![1, 2, 3, 4, 5, 6];
    let mut ctrl = SpecController::new(true, CanaryFlags::none());
    let req_id = RequestId(10);
    ctrl.register_lane(req_id);

    let first = ctrl.plan_draft(req_id, &cache, &history, 32);
    assert_eq!(first.strategy, DraftStrategy::DFlash2 { horizon: 7 });

    let _ = ctrl.verify_and_update(req_id, 8, 7, 1, 2)?;
    let state1 = ctrl.lane_state(req_id).ok_or(CoreError::UnknownRequest)?;
    assert_eq!(state1.low_accept_streak, 1);
    assert_eq!(state1.cooldown_steps, 12);
    assert!(state1.probe_next);
    assert_dflash_probe_after_cooldown(&mut ctrl, req_id, &cache, &history, 12);

    // Failed cheap probe backs off to 36 steps.
    let _ = ctrl.verify_and_update(req_id, 21, 1, 0, 1)?;
    let state2 = ctrl.lane_state(req_id).ok_or(CoreError::UnknownRequest)?;
    assert_eq!(state2.low_accept_streak, 2);
    assert_eq!(state2.cooldown_steps, 36);
    assert_dflash_probe_after_cooldown(&mut ctrl, req_id, &cache, &history, 36);

    // Another failed probe backs off to 108 steps (cap).
    let _ = ctrl.verify_and_update(req_id, 58, 1, 0, 1)?;
    let state3 = ctrl.lane_state(req_id).ok_or(CoreError::UnknownRequest)?;
    assert_eq!(state3.low_accept_streak, 3);
    assert_eq!(state3.cooldown_steps, 108);
    assert_dflash_probe_after_cooldown(&mut ctrl, req_id, &cache, &history, 108);

    // At streak >= 2, promotion requires two consecutive K=1 probe hits.
    let _ = ctrl.verify_and_update(req_id, 167, 1, 1, 2)?;
    let confirm = ctrl.plan_draft(req_id, &cache, &history, 32);
    assert_eq!(confirm.strategy, DraftStrategy::DFlash2 { horizon: 1 });
    let _ = ctrl.verify_and_update(req_id, 169, 1, 1, 2)?;
    let promoted = ctrl.lane_state(req_id).ok_or(CoreError::UnknownRequest)?;
    assert!(!promoted.probe_next);
    assert_eq!(promoted.cooldown_steps, 0);
    let full = ctrl.plan_draft(req_id, &cache, &history, 32);
    assert_eq!(full.strategy, DraftStrategy::DFlash2 { horizon: 7 });

    // Hot streak tolerates a single marginal (accepted=3) without cooling down.
    let _ = ctrl.verify_and_update(req_id, 171, 7, 7, 8)?;
    let _ = ctrl.verify_and_update(req_id, 179, 7, 7, 8)?;
    let _ = ctrl.verify_and_update(req_id, 187, 7, 3, 4)?;
    let after_marginal = ctrl.lane_state(req_id).ok_or(CoreError::UnknownRequest)?;
    assert_eq!(after_marginal.cooldown_steps, 0);
    assert_eq!(after_marginal.marginal_streak, 1);
    let stay_hot = ctrl.plan_draft(req_id, &cache, &history, 32);
    assert_eq!(stay_hot.strategy, DraftStrategy::DFlash2 { horizon: 7 });

    // A second consecutive marginal step triggers cooldown.
    let _ = ctrl.verify_and_update(req_id, 191, 7, 3, 4)?;
    let cooled = ctrl.lane_state(req_id).ok_or(CoreError::UnknownRequest)?;
    assert_eq!(cooled.cooldown_steps, 12);
    assert!(cooled.probe_next);
    Ok(())
}

#[test]
fn speculator_pld_longest_match_and_cooldown_bypass() -> Result<(), CoreError> {
    let mut cache = SuffixCache::new(128);
    // Earlier occurrence matches 7 tokens (1..=7) -> continuation [901, 902, 903, 904];
    // later occurrence matches only 4 tokens (4..=7) -> continuation [801, 802, 803, 804].
    let prompt = vec![
        1, 2, 3, 4, 5, 6, 7, 901, 902, 903, 904, 99, 98, 4, 5, 6, 7, 801, 802, 803, 804, 1, 2, 3,
        4, 5, 6, 7,
    ];
    cache.ingest(&prompt);
    let (draft, match_len) = cache.draft_pld_with_match(&prompt, 4);
    assert_eq!(match_len, 7);
    assert_eq!(draft, vec![901, 902, 903, 904]);

    // Strong >=8-token context match bypasses PLD cooldown.
    let mut cache2 = SuffixCache::new(128);
    let p2 = vec![
        10, 11, 12, 13, 14, 15, 16, 17, 500, 501, 502, 503, 10, 11, 12, 13, 14, 15, 16, 17,
    ];
    cache2.ingest(&p2);
    let mut ctrl = SpecController::new(true, CanaryFlags::none());
    let req_id = RequestId(12);
    ctrl.register_lane(req_id);
    // Put PLD in cooldown via a failed PLD step.
    let _ = ctrl.plan_draft(req_id, &cache, &prompt, 32);
    let _ = ctrl.verify_and_update(req_id, 28, 4, 0, 1)?;
    let cooled = ctrl.lane_state(req_id).ok_or(CoreError::UnknownRequest)?;
    assert_eq!(cooled.pld_cooldown_steps, 4);
    // Strong 8-token match still drafts immediately.
    let plan = ctrl.plan_draft(req_id, &cache2, &p2, 32);
    assert_eq!(plan.strategy, DraftStrategy::Pld);
    assert_eq!(plan.draft_tokens, vec![500, 501, 502, 503, 10, 11, 12]);
    Ok(())
}

#[test]
fn speculator_pld_escalates_on_long_copies_and_skips_cliff() -> Result<(), CoreError> {
    let mut cache = SuffixCache::new(512);
    // 100-token unique source followed by its first 14 tokens repeated at the tail.
    let mut prompt: Vec<u32> = (1000..1100).collect();
    prompt.extend(1000..1014);
    cache.ingest(&prompt);
    let mut ctrl = SpecController::new(true, CanaryFlags::none());
    let req_id = RequestId(13);
    ctrl.register_lane(req_id);

    // Step 1 starts cautiously at horizon 7.
    let p1 = ctrl.plan_draft(req_id, &cache, &prompt, 128);
    assert_eq!(p1.strategy, DraftStrategy::Pld);
    assert_eq!(p1.horizon, 7);
    let _ = ctrl.verify_and_update(req_id, 114, 7, 7, 8)?;

    // Step 2 escalates to 31 (M=32).
    let p2 = ctrl.plan_draft(req_id, &cache, &prompt, 128);
    assert_eq!(p2.strategy, DraftStrategy::Pld);
    assert_eq!(p2.horizon, 31);

    // When remaining tokens fall inside the 8..=23 cliff, stay at 7 instead of 15.
    let p_cliff = ctrl.plan_draft(req_id, &cache, &prompt, 16);
    assert_eq!(p_cliff.strategy, DraftStrategy::Pld);
    assert_eq!(p_cliff.horizon, 7);

    // After accepting >=22 of 31, escalate to 63 (M=64).
    let _ = ctrl.verify_and_update(req_id, 122, 31, 31, 32)?;
    let p3 = ctrl.plan_draft(req_id, &cache, &prompt, 128);
    assert_eq!(p3.strategy, DraftStrategy::Pld);
    assert_eq!(p3.horizon, 63);

    // Partial acceptance drops back to horizon 7.
    let _ = ctrl.verify_and_update(req_id, 154, 63, 10, 11)?;
    let p4 = ctrl.plan_draft(req_id, &cache, &prompt, 128);
    assert_eq!(p4.strategy, DraftStrategy::Pld);
    assert_eq!(p4.horizon, 7);
    Ok(())
}

#[test]
fn scheduler_multistream_spec_budget_stays_within_eight_rows() -> Result<(), CoreError> {
    let mut cfg = test_config();
    cfg.max_lanes = 8;
    cfg.max_state_slots = 16;
    cfg.max_kv_pages = 256;
    let mut sched = Scheduler::new(
        cfg,
        AnePolicyConfig::default(),
        true,
        CanaryFlags::none(),
        0,
    )?;

    // Submit 2 requests with >=6-token repeated suffixes so both can use multi-stream PLD.
    let mut prompt = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    prompt.extend_from_slice(&[20, 30, 40, 50, 60, 70]);
    for i in 0..2u32 {
        let mut p = prompt.clone();
        p[0] = 10 + i;
        let _ = sched.submit_request(
            SubmitRequest {
                prompt_tokens: p,
                max_tokens: 64,
                sampling: SamplingParams::default(),
                stop_tokens: Vec::new(),
                prefix_hints: Vec::new(),
                reasoning: None,
            },
            u64::from(i),
        )?;
    }

    // Complete prefills until we see a 2-lane decode batch.
    let mut now = 10u64;
    let batch2 = loop {
        match sched.next_action(now) {
            SchedulerAction::RunPrefill(plan) => {
                let _ = sched.apply_prefill_result(
                    plan.request_id,
                    PrefillResult {
                        next_token: 80,
                        ane_used: false,
                        ane_faulted: false,
                        gpu_us: 100,
                        ane_us: 0,
                    },
                    now,
                )?;
            }
            SchedulerAction::RunDecodeBatch(batch) if batch.lanes.len() == 2 => break batch,
            SchedulerAction::RunDecodeBatch(batch) => {
                let lanes = batch
                    .lanes
                    .iter()
                    .map(|l| DecodeLaneResult {
                        request_id: l.request_id,
                        draft_len: l.draft_horizon,
                        accepted_count: 0,
                        emitted_tokens: vec![77],
                    })
                    .collect();
                let _ = sched.apply_decode_result(DecodeBatchResult { lanes, gpu_us: 100 }, now)?;
            }
            SchedulerAction::CopyStateSlot { .. } | SchedulerAction::Idle => {}
            _ => return Err(CoreError::InvalidState),
        }
        now += 1;
    };
    let total_rows_2: u32 = batch2.lanes.iter().map(|l| 1 + l.draft_horizon).sum();
    assert!(total_rows_2 <= 8, "B=2 total_M={total_rows_2} exceeded 8");
    assert!(
        batch2.lanes.iter().any(|l| l.draft_horizon > 0),
        "expected speculation at B=2"
    );
    Ok(())
}

#[test]
fn speculator_pld_unaffected_by_dflash_backoff() -> Result<(), CoreError> {
    let mut cache = SuffixCache::new(64);
    let prompt = vec![10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40];
    cache.ingest(&prompt);
    let mut ctrl = SpecController::new(true, CanaryFlags::none());
    let req_id = RequestId(11);
    ctrl.register_lane(req_id);
    let _ = ctrl.verify_and_update(req_id, 12, 7, 0, 1)?;
    let state = ctrl.lane_state(req_id).ok_or(CoreError::UnknownRequest)?;
    assert_eq!(state.cooldown_steps, 12);
    let plan = ctrl.plan_draft(req_id, &cache, &prompt, 32);
    assert_eq!(plan.strategy, DraftStrategy::Pld);
    let _ = ctrl.verify_and_update(req_id, 12, 4, 3, 4)?;
    let after = ctrl.lane_state(req_id).ok_or(CoreError::UnknownRequest)?;
    assert_eq!(after.low_accept_streak, 1);
    assert_eq!(after.cooldown_steps, 12);
    Ok(())
}

#[test]
fn ssd_prefix_hydrate_commit_and_abort_preserve_invariants() -> Result<(), CoreError> {
    let mut cfg = test_config();
    cfg.max_kv_pages = 64;
    cfg.max_state_slots = 8;
    cfg.prefill_chunk_tokens = 256;
    cfg.metal_budget_bytes = 5_000_000;
    let mut sched = Scheduler::new(
        cfg,
        AnePolicyConfig::default(),
        false,
        CanaryFlags::none(),
        0,
    )?;
    let prefix = make_prompt(77, 256);
    assert_eq!(sched.find_ram_prefix_match_len(&prefix), 0);

    let abort_prep = sched.prepare_ssd_prefix_hydrate(&prefix, 10);
    assert!(abort_prep.is_some());
    if let Some((slot_id, pages)) = abort_prep {
        assert_eq!(pages.len(), 8);
        sched.abort_ssd_prefix_hydrate(slot_id, &pages);
    }
    assert_clean_invariants(&sched);
    assert_eq!(sched.snapshot_invariants().kv_stats.cached_pages, 0);
    assert_eq!(sched.snapshot_invariants().gdn_stats.checkpoint_slots, 0);

    let commit_prep = sched.prepare_ssd_prefix_hydrate(&prefix, 20);
    assert!(commit_prep.is_some());
    if let Some((slot_id, pages)) = commit_prep {
        sched.commit_ssd_prefix_hydrate(&prefix, slot_id, &pages, 20);
    }
    assert_clean_invariants(&sched);
    let mut full_prompt = prefix.clone();
    full_prompt.extend_from_slice(&[11, 22, 33, 44]);
    assert_eq!(sched.find_ram_prefix_match_len(&full_prompt), 256);

    let req_id = sched.submit_request(make_submit(full_prompt, 2), 30)?;
    assert!(matches!(
        sched.next_action(40),
        SchedulerAction::CopyStateSlot { .. }
    ));
    let SchedulerAction::RunPrefill(plan) = sched.next_action(50) else {
        return Err(CoreError::InvalidState);
    };
    assert_eq!(plan.request_id, req_id);
    assert_eq!(plan.start_pos, 256);
    assert_eq!(plan.tokens.len(), 4);
    assert_clean_invariants(&sched);
    Ok(())
}

#[test]
fn ssd_prefix_save_emits_pending_checkpoint_at_256_plus() -> Result<(), CoreError> {
    let mut cfg = test_config();
    cfg.max_kv_pages = 64;
    cfg.max_state_slots = 8;
    cfg.prefill_chunk_tokens = 512;
    cfg.metal_budget_bytes = 5_000_000;
    let mut sched = Scheduler::new(
        cfg,
        AnePolicyConfig::default(),
        false,
        CanaryFlags::none(),
        0,
    )?;
    let prompt = make_prompt(88, 300);
    let _ = sched.submit_request(make_submit(prompt, 2), 10)?;
    let SchedulerAction::RunPrefill(plan) = sched.next_action(20) else {
        return Err(CoreError::InvalidState);
    };
    assert_eq!(plan.tokens.len(), 288);
    let _ = sched.apply_prefill_result(
        plan.request_id,
        PrefillResult {
            next_token: 42,
            ane_used: false,
            ane_faulted: false,
            gpu_us: 100,
            ane_us: 0,
        },
        30,
    )?;
    let latest = sched.latest_saved_checkpoint();
    assert!(latest.is_some());
    if let Some((_, slot_id, pages, token_len)) = latest {
        assert_eq!(slot_id, plan.slot_id);
        assert_eq!(token_len, 288);
        assert_eq!(pages.len(), 9);
    }
    let taken = sched.take_pending_ssd_save();
    assert!(taken.is_some());
    assert!(sched.latest_saved_checkpoint().is_none());
    assert_clean_invariants(&sched);
    Ok(())
}

#[test]
fn scheduler_decode_checkpoints_reuse_assistant_tokens_on_followup() -> Result<(), CoreError> {
    let mut cfg = test_config();
    cfg.max_kv_pages = 64;
    cfg.max_state_slots = 8;
    cfg.prefill_chunk_tokens = 128;
    cfg.metal_budget_bytes = 5_000_000;
    let mut sched = Scheduler::new(
        cfg,
        AnePolicyConfig::default(),
        false,
        CanaryFlags::none(),
        0,
    )?;
    let prompt1 = make_prompt(91, 60);
    let _ = sched.submit_request(make_submit(prompt1.clone(), 40), 10)?;
    let mut now = 10u64;
    let mut emitted = Vec::new();
    let mut completed = false;
    for step in 0..80u32 {
        now += 10;
        match sched.next_action(now) {
            SchedulerAction::RunPrefill(plan) => {
                let tok = 5000 + step;
                let ev = sched.apply_prefill_result(
                    plan.request_id,
                    PrefillResult {
                        next_token: tok,
                        ane_used: false,
                        ane_faulted: false,
                        gpu_us: 100,
                        ane_us: 0,
                    },
                    now,
                )?;
                for e in ev {
                    if let RequestEvent::Token { token, .. } = e {
                        emitted.push(token);
                    }
                    if matches!(e, RequestEvent::Completed { .. }) {
                        completed = true;
                    }
                }
            }
            SchedulerAction::RunDecodeBatch(batch) => {
                let tok = 6000 + step;
                let lanes = batch
                    .lanes
                    .iter()
                    .map(|l| DecodeLaneResult {
                        request_id: l.request_id,
                        draft_len: 0,
                        accepted_count: 0,
                        emitted_tokens: vec![tok],
                    })
                    .collect();
                let ev = sched.apply_decode_result(DecodeBatchResult { lanes, gpu_us: 50 }, now)?;
                for e in ev {
                    if let RequestEvent::Token { token, .. } = e {
                        emitted.push(token);
                    }
                    if matches!(e, RequestEvent::Completed { .. }) {
                        completed = true;
                    }
                }
            }
            SchedulerAction::Idle if completed => break,
            _ => {}
        }
    }
    assert!(completed);
    assert_eq!(emitted.len(), 40);
    let mut followup = prompt1;
    followup.extend_from_slice(&emitted);
    followup.extend_from_slice(&[9001, 9002, 9003]);
    assert_eq!(sched.find_ram_prefix_match_len(&followup), 96);
    assert_clean_invariants(&sched);
    Ok(())
}

#[test]
fn prefix_hints_checkpoint_before_dynamic_suffix() -> Result<(), CoreError> {
    let mut cfg = test_config();
    cfg.max_kv_pages = 128;
    cfg.metal_budget_bytes = 3_000_000;
    cfg.prefill_chunk_tokens = 1024;
    let mut sched = Scheduler::new(
        cfg,
        AnePolicyConfig::default(),
        false,
        CanaryFlags::default(),
        0,
    )?;
    let mut p1 = make_prompt(77, 1500);
    p1[1450..].fill(999);
    let _ = sched.submit_request(
        SubmitRequest {
            prompt_tokens: p1.clone(),
            max_tokens: 2,
            sampling: SamplingParams::default(),
            stop_tokens: Vec::new(),
            prefix_hints: vec![1344, 1440],
            reasoning: None,
        },
        10,
    )?;
    let (now, _) = drive_until_complete(&mut sched, 10)?;
    let mut p2 = p1.clone();
    p2[1445..].fill(888);
    let _ = sched.submit_request(
        SubmitRequest {
            prompt_tokens: p2,
            max_tokens: 2,
            sampling: SamplingParams::default(),
            stop_tokens: Vec::new(),
            prefix_hints: vec![1344, 1440],
            reasoning: None,
        },
        now + 10,
    )?;
    let (now2, last_start, last_len) = drive_recording_last_prefill(&mut sched, now + 10)?;
    assert_eq!(last_start, 1440);
    assert_eq!(last_len, 60);
    let mut p3 = p1;
    p3[1350..].fill(777);
    let _ = sched.submit_request(
        SubmitRequest {
            prompt_tokens: p3,
            max_tokens: 2,
            sampling: SamplingParams::default(),
            stop_tokens: Vec::new(),
            prefix_hints: vec![1344, 1440],
            reasoning: None,
        },
        now2 + 10,
    )?;
    let prefill_before = sched.snapshot_invariants().total_prefill_tokens;
    let (_, last_start3, last_len3) = drive_recording_last_prefill(&mut sched, now2 + 10)?;
    let prefill_delta = sched.snapshot_invariants().total_prefill_tokens - prefill_before;
    assert_eq!(prefill_delta, 156);
    assert_eq!(last_start3, 1440);
    assert_eq!(last_len3, 60);
    assert_clean_invariants(&sched);
    Ok(())
}
