use std::collections::BTreeMap;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use engine_codec::chat_template::{
    PromptTokenCache, ReasoningEffort, TemplateOptions, encode_chat_prompt_cached,
};
use engine_codec::format::ModelStream;
use engine_codec::gguf_vocab::{GgufVocab, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL};
use engine_codec::openai::{ChatCompletionRequest, FinishReason as CodecFinishReason};
use engine_codec::stop::StopMatcher;
use engine_codec::stream_parser::StreamDelta;
use engine_codec::tokenizer::{StreamingDecoder, Tokenizer, build_gpt2_tables};
use engine_codec::tool_args::ToolSchemas;
use engine_core::CanaryFlags;
use engine_core::ane_policy::AnePolicyConfig;
use engine_core::disk_index::MIN_SPILL_TOKENS;
use engine_core::reasoning::{ReasoningLimit, ReasoningStop};
use engine_core::scheduler::{
    DecodeBatchPlan, DecodeBatchResult, DecodeLanePlan, DecodeLaneResult, HalOp,
    MIN_SSD_PREFIX_TOKENS, PrefillPlan, PrefillResult, RequestEvent, Scheduler, SchedulerAction,
    SubmitRequest,
};
use engine_core::speculator::DraftStrategy;
use engine_core::types::{
    EngineConfig, FNV1A_OFFSET_BASIS, FinishReason as CoreFinishReason, KV_PAGE_TOKENS,
    MAX_DRAFT_TOKENS, MAX_PLD_DRAFT_TOKENS, RequestId, SamplingParams, fnv1a_u32_slice,
};
use serde::Serialize;

use crate::cli::{ResolvedModelPaths, ServerConfig};
use crate::hal_ffi::{
    DecodeLaneArgs, HalHandle, HalInitConfig, PrefillArgs, Q4_MAX_SPEC_TOKENS, Q4ModelInfo,
    shutdown_requested,
};
use crate::prefix_cache::PrefixCache;

const IDLE_POLL_MS: u64 = 25;
/// How long the GPU keeps 23 GB wired after the last compute. Afterwards macOS may reclaim the weights, and the next
/// request pays for whatever it took. Long enough for a pause between turns, short enough to give the memory back.
const DEFAULT_RESIDENCY_HOLD_SECS: u64 = 60;
/// Metal unwires idle allocations after about two seconds unless residency is requested again.
const RESIDENCY_BEAT_MS: u64 = 500;
const PREFILL_CHUNK_TOKENS: u32 = 1024;
const DEFAULT_ANE_MIN_TOKENS: u32 = 64;

pub(crate) struct SharedState {
    pub ready: AtomicBool,
    pub load_failed: AtomicBool,
    pub ane_ready: AtomicBool,
    pub dflash_ready: AtomicBool,
    pub residency_held: AtomicBool,
    pub context_window: AtomicU32,
    pub request_seq: AtomicU64,
    /// Requests whose response has not been written completely.
    pub open_requests: Arc<AtomicU32>,
    pub tokenizer: OnceLock<Arc<Tokenizer>>,
    pub prompt_cache: PromptTokenCache,
    pub stop_tokens: OnceLock<Vec<u32>>,
    pub started_at: Instant,
    /// When the worker last began a step for any request, in milliseconds since `started_at`.
    pub last_step_ms: AtomicU64,
    pub created_epoch_secs: u64,
}

impl SharedState {
    pub(crate) fn new(initial_context_window: u32) -> Self {
        let created_epoch_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        Self {
            ready: AtomicBool::new(false),
            load_failed: AtomicBool::new(false),
            ane_ready: AtomicBool::new(false),
            dflash_ready: AtomicBool::new(false),
            residency_held: AtomicBool::new(false),
            context_window: AtomicU32::new(initial_context_window),
            request_seq: AtomicU64::new(1),
            open_requests: Arc::new(AtomicU32::new(0)),
            tokenizer: OnceLock::new(),
            prompt_cache: PromptTokenCache::new(),
            stop_tokens: OnceLock::new(),
            started_at: Instant::now(),
            last_step_ms: AtomicU64::new(0),
            created_epoch_secs,
        }
    }

    pub(crate) fn uptime_seconds(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    pub(crate) fn uptime_ms(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    pub(crate) fn next_id(&self, prefix: &str) -> String {
        let seq = self.request_seq.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{seq}")
    }

    pub(crate) fn tokenizer(&self) -> Option<Arc<Tokenizer>> {
        self.tokenizer.get().cloned()
    }

    pub(crate) fn stop_tokens(&self) -> Vec<u32> {
        self.stop_tokens.get().cloned().unwrap_or_default()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RequestTraceMeta {
    pub n_msgs: u32,
    pub n_tools: u32,
    pub effort: &'static str,
    pub tokenize_ms: u64,
    pub temperature: f32,
    pub max_tokens: u32,
}

/// Why a request was refused, in the terms of the API error object.
#[derive(Debug, Clone)]
pub(crate) struct RequestError {
    pub status: u16,
    pub code: Option<&'static str>,
    pub message: String,
}

impl RequestError {
    fn new(status: u16, message: &(impl ToString + ?Sized)) -> Self {
        Self {
            status,
            code: None,
            message: message.to_string(),
        }
    }
}

pub(crate) struct PreparedSubmit {
    pub submit: SubmitRequest,
    pub thinking: bool,
    pub tool_schemas: ToolSchemas,
    pub stop_sequences: Vec<String>,
    pub meta: RequestTraceMeta,
}

pub(crate) fn prepare_submit_request(
    shared: &SharedState,
    req: &ChatCompletionRequest,
) -> Result<PreparedSubmit, RequestError> {
    let tok_start = Instant::now();
    let Some(tokenizer) = shared.tokenizer() else {
        return Err(RequestError::new(503, "model is still loading"));
    };
    req.validate().map_err(|e| RequestError::new(400, &e))?;
    let context_window = shared.context_window.load(Ordering::Acquire);
    let effort = ReasoningEffort::resolve(req.reasoning_effort.as_deref(), req.enable_thinking)
        .map_err(|e| RequestError::new(400, &e))?;
    let tools = req.offered_tools();
    let opts = TemplateOptions {
        reasoning_effort: effort,
        add_generation_prompt: true,
        preserve_thinking: true,
    };
    let encoded = encode_chat_prompt_cached(
        &tokenizer,
        Some(&shared.prompt_cache),
        &req.messages,
        tools,
        opts,
    )
    .map_err(|e| RequestError::new(400, &e))?;
    let tokenize_ms = u64::try_from(tok_start.elapsed().as_millis()).unwrap_or(u64::MAX);
    let prompt_tokens = encoded.tokens;
    let prefix_hints = encoded.checkpoint_hints;
    let prompt_len = u32::try_from(prompt_tokens.len()).unwrap_or(u32::MAX);
    if prompt_len == 0 {
        return Err(RequestError::new(400, "encoded prompt must not be empty"));
    }
    if prompt_len >= context_window {
        // Clients compact their history and retry when they see this code.
        return Err(RequestError {
            status: 400,
            code: Some("context_length_exceeded"),
            message: format!(
                "the prompt has {prompt_len} tokens, which exceeds the context window of \
                 {context_window} tokens"
            ),
        });
    }
    let max_allowed = context_window.saturating_sub(prompt_len).max(1);
    // Like OpenAI, no limit means the rest of the context window. A hidden lower cap would cut long
    // replies, and tool calls that write whole files, in the middle.
    let max_tokens = req
        .effective_max_tokens()
        .unwrap_or(max_allowed)
        .clamp(1, max_allowed);
    let sampling = build_sampling_params(req);
    sampling
        .validate()
        .map_err(|e| RequestError::new(400, &e))?;
    let mut stop_tokens = shared.stop_tokens();
    if stop_tokens.is_empty() {
        stop_tokens.push(tokenizer.eos_token_id());
    }
    let submit = SubmitRequest {
        prompt_tokens,
        max_tokens,
        sampling,
        stop_tokens,
        prefix_hints,
        reasoning: reasoning_limit(&tokenizer, effort, req.thinking_budget),
    };
    let meta = RequestTraceMeta {
        n_msgs: u32::try_from(req.messages.len()).unwrap_or(u32::MAX),
        n_tools: u32::try_from(tools.len()).unwrap_or(u32::MAX),
        effort: effort.as_str(),
        tokenize_ms,
        temperature: sampling.temperature,
        max_tokens,
    };
    Ok(PreparedSubmit {
        submit,
        thinking: effort.is_thinking_enabled(),
        tool_schemas: ToolSchemas::new(tools),
        stop_sequences: req.stop_sequences(),
        meta,
    })
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct StatusSnapshot {
    pub ready: bool,
    pub model: String,
    pub active_lanes: u32,
    pub queued_requests: u32,
    pub kv_pages_free: u32,
    pub kv_pages_total: u32,
    pub metal_allocated_bytes: u64,
    pub ane_calls: u64,
    pub ane_faults: u64,
    pub weights_loaded: bool,
    pub prefill_tokens_total: u64,
    pub decode_tokens_total: u64,
    pub dflash_accepted_total: u64,
    pub prefix_hit_tokens_total: u64,
    pub prefix_prompt_tokens_total: u64,
    pub ssd_prefix_hits: u64,
    pub ssd_prefix_saves: u64,
    pub uptime_seconds: u64,
    #[serde(flatten)]
    pub residency: ResidencyStatus,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub(crate) struct ResidencyStatus {
    /// True while the GPU keeps weights wired, so a request starts warm.
    pub residency_held: bool,
    /// 0 when weights are anonymous memory, which macOS can only swap out.
    pub weights_mapped_bytes: u64,
    pub weights_resident_bytes: u64,
    pub cold_starts_total: u64,
    pub last_cold_start_ms: u64,
    pub last_cold_start_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HoldStep {
    None,
    Beat,
    Drop,
}

/// Decides when an idle worker keeps, or gives up, wired memory.
#[derive(Debug, Clone, Copy)]
struct ResidencyHold {
    hold_ms: u64,
    held: bool,
    last_compute_ms: u64,
    last_beat_ms: u64,
}

impl ResidencyHold {
    fn new(hold_ms: u64) -> Self {
        Self {
            hold_ms,
            held: false,
            last_compute_ms: 0,
            last_beat_ms: 0,
        }
    }

    fn on_compute(&mut self, now_ms: u64) {
        self.held = true;
        self.last_compute_ms = now_ms;
        self.last_beat_ms = now_ms;
    }

    fn on_idle(&mut self, now_ms: u64) -> HoldStep {
        if !self.held {
            return HoldStep::None;
        }
        if now_ms.saturating_sub(self.last_compute_ms) >= self.hold_ms {
            self.held = false;
            return HoldStep::Drop;
        }
        if now_ms.saturating_sub(self.last_beat_ms) < RESIDENCY_BEAT_MS {
            return HoldStep::None;
        }
        self.last_beat_ms = now_ms;
        HoldStep::Beat
    }
}

pub(crate) enum WorkerCommand {
    Submit {
        prepared: Box<PreparedSubmit>,
        // Unbounded on purpose: the worker serves every lane, so it must never wait for one slow
        // reader. A request can buffer at most its own max_tokens deltas.
        stream_tx: Sender<StreamEvent>,
    },
    Abort {
        request_id: RequestId,
    },
    Prefetch,
    Status {
        reply_tx: SyncSender<StatusSnapshot>,
    },
    Shutdown,
}

#[derive(Debug, Clone)]
pub(crate) enum StreamEvent {
    Accepted {
        request_id: RequestId,
    },
    Delta(StreamDelta),
    Finished {
        finish_reason: CodecFinishReason,
        prompt_tokens: u32,
        completion_tokens: u32,
    },
    Error {
        status: u16,
        message: String,
    },
}

/// Tokens of reasoning the engine allows when the request sets no `thinking_budget`. In agent runs
/// at low effort, steps that ended by themselves used at most 6,500; the rest never ended. Half of
/// a 64k context stays free for the reply even at xhigh.
const fn default_thinking_budget(effort: ReasoningEffort) -> u32 {
    match effort {
        ReasoningEffort::Off => 0,
        ReasoningEffort::Low => 8_192,
        ReasoningEffort::High => 16_384,
        ReasoningEffort::XHigh => 32_768,
    }
}

fn reasoning_limit(
    tokenizer: &Tokenizer,
    effort: ReasoningEffort,
    budget: Option<u32>,
) -> Option<ReasoningLimit> {
    if !effort.is_thinking_enabled() {
        return None;
    }
    let protocol = tokenizer.format().thinking(tokenizer)?;
    Some(ReasoningLimit {
        open_token: protocol.open,
        close_token: protocol.close,
        starts_open: protocol.starts_open,
        max_tokens: budget.unwrap_or(default_thinking_budget(effort)),
        wrap_up: protocol.wrap_up,
    })
}

struct StopFilter {
    eos: u32,
    pad: u32,
    terminal: Vec<u32>,
    hidden: Vec<u32>,
}

impl StopFilter {
    fn new(tokenizer: &Tokenizer, info: &Q4ModelInfo) -> Self {
        let (controls, mut hidden) = tokenizer.format().controls(tokenizer);
        hidden.extend_from_slice(&controls);
        let mut terminal = vec![info.eos_token_id];
        for id in std::iter::once(tokenizer.eos_token_id()).chain(controls) {
            if !terminal.contains(&id) {
                terminal.push(id);
            }
        }
        Self {
            eos: info.eos_token_id,
            pad: info.pad_token_id,
            terminal,
            hidden,
        }
    }

    fn is_filtered(&self, token_id: u32) -> bool {
        token_id == self.eos || token_id == self.pad || self.hidden.contains(&token_id)
    }
}

struct RequestTrace {
    meta: RequestTraceMeta,
    submitted_at: Instant,
    first_token_at: Option<Instant>,
    first_visible_at: Option<Instant>,
    ram_hit_tok: u32,
    ssd_hit_tok: u32,
    ssd_load_ms: u64,
    ssd_save_ms: u64,
    idle_ms: u64,
    cold_ms: u64,
    cold_bytes: u64,
    hints: Vec<u32>,
    prefill_tok: u32,
    prefill_chunks: u32,
    prefill_gpu_us: u64,
    prefill_wall_ms: u64,
    decode_steps: u32,
    decode_gpu_us: u64,
    dflash_steps: u32,
    dflash_drafted: u32,
    dflash_acc: u32,
    pld_steps: u32,
    pld_acc: u32,
    max_batch: u32,
    think_chars: u32,
    think_stop: &'static str,
    content_chars: u32,
    tool_calls: u32,
    emitted_ids: Vec<u32>,
    prompt_ids: Vec<u32>,
}

struct ActiveStream {
    tx: Sender<StreamEvent>,
    decoder: StreamingDecoder,
    parser: ModelStream,
    prompt_tokens: u32,
    completion_tokens: u32,
    emitted_tool_calls: bool,
    stop: StopMatcher,
    trace: RequestTrace,
}

struct HardwareWorker {
    hal: HalHandle,
    scheduler: Scheduler,
    tokenizer: Arc<Tokenizer>,
    stop_filter: StopFilter,
    shared: Arc<SharedState>,
    active: BTreeMap<RequestId, ActiveStream>,
    dflash_ready: bool,
    context_window: u32,
    prefix_cache: Option<PrefixCache>,
    ssd_prefix_hits: u64,
    ssd_prefix_saves: u64,
    started_at: Instant,
    trace_tx: Sender<TraceLogJob>,
    hold: ResidencyHold,
    residency: ResidencyStatus,
    prefetched_cold: Option<(u64, u64)>,
    restore_failed: bool,
}

pub(crate) fn run_worker_thread(
    cfg: &ServerConfig,
    paths: &ResolvedModelPaths,
    shared: &Arc<SharedState>,
    cmd_rx: &Receiver<WorkerCommand>,
) -> Result<(), String> {
    let mut worker = HardwareWorker::init(cfg, paths, Arc::clone(shared))?;
    let _ = shared.tokenizer.set(Arc::clone(&worker.tokenizer));
    let _ = shared.stop_tokens.set(worker.stop_filter.terminal.clone());
    shared
        .ane_ready
        .store(worker.hal.info().ane_ready != 0, Ordering::Release);
    shared
        .dflash_ready
        .store(worker.dflash_ready, Ordering::Release);
    shared
        .context_window
        .store(worker.context_window, Ordering::Release);
    shared.ready.store(true, Ordering::Release);
    worker.run_loop(cmd_rx);
    Ok(())
}

impl HardwareWorker {
    fn init(
        cfg: &ServerConfig,
        paths: &ResolvedModelPaths,
        shared: Arc<SharedState>,
    ) -> Result<Self, String> {
        let max_state_slots = cfg.max_concurrent.saturating_mul(2).max(4);
        let hal_cfg = HalInitConfig {
            gguf_shard1_path: paths.shard1.to_string_lossy().into_owned(),
            gguf_shard2_path: paths
                .shard2
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            draft_dir_path: paths
                .draft_dir
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            metallib_path: paths.metallib.to_string_lossy().into_owned(),
            // One more than the scheduler knows of, for the prefix cache.
            max_kv_pages: cfg.max_kv_pages.saturating_add(1),
            max_state_slots,
            enable_ane: cfg.ane_enabled,
            ane_min_tokens: DEFAULT_ANE_MIN_TOKENS,
            enable_dflash: cfg.dflash_enabled,
            enable_fp16_ane: false,
            metal_budget_bytes: cfg.metal_budget_bytes(),
            expert_memory_bytes: cfg.expert_memory_bytes(),
            loop_count: cfg.loop_count,
        };
        let (hal, tokenizer) = std::thread::scope(|s| {
            let tok_job = s.spawn(|| load_tokenizer(paths));
            let hal_res = HalHandle::create(&hal_cfg);
            let tok_res = tok_job
                .join()
                .map_err(|_| "tokenizer loader thread panicked".to_owned())?;
            Ok::<_, String>((hal_res?, Arc::new(tok_res?)))
        })?;
        let info = hal.info();
        let stop_filter = StopFilter::new(&tokenizer, &info);
        let dflash_ready = cfg.dflash_enabled && info.dflash_ready != 0;
        let kv_context = cfg.max_kv_pages.saturating_mul(KV_PAGE_TOKENS);
        let context_window = if info.max_context > 0 {
            kv_context.min(info.max_context)
        } else {
            kv_context
        };
        let prefix_cache = cfg.prefix_cache_dir.as_deref().and_then(|dir| {
            let model_tag = build_model_tag(paths, dflash_ready, cfg.loop_count);
            PrefixCache::open(dir, model_tag, cfg.prefix_cache_bytes(), cfg.max_kv_pages)
        });

        let engine_cfg = build_engine_config(cfg, &info, max_state_slots);
        let ane_cfg = AnePolicyConfig {
            enabled: cfg.ane_enabled && info.ane_ready != 0,
            ane_min_tokens: DEFAULT_ANE_MIN_TOKENS,
            ..AnePolicyConfig::default()
        };
        let started_at = Instant::now();
        let scheduler = Scheduler::new(engine_cfg, ane_cfg, dflash_ready, CanaryFlags::none(), 0)
            .map_err(|e| format!("scheduler init failed: {e}"))?;
        let trace_tx = spawn_trace_logger(Arc::clone(&tokenizer));

        Ok(Self {
            hal,
            scheduler,
            tokenizer,
            stop_filter,
            shared,
            active: BTreeMap::new(),
            dflash_ready,
            context_window,
            prefix_cache,
            ssd_prefix_hits: 0,
            ssd_prefix_saves: 0,
            started_at,
            trace_tx,
            hold: ResidencyHold::new(residency_hold_ms()),
            residency: ResidencyStatus::default(),
            prefetched_cold: None,
            restore_failed: false,
        })
    }

    /// Every path that computes goes through here first. Returns what a cold start cost.
    fn ensure_resident(&mut self) -> (u64, u64) {
        if self.hold.held {
            self.hold.on_compute(self.now_ms());
            return (0, 0);
        }
        // On failure the request still runs: the GPU faults the weights in itself, only slower.
        let Ok(res) = self.hal.acquire_residency() else {
            return (0, 0);
        };
        self.hold.on_compute(self.now_ms());
        self.shared.residency_held.store(true, Ordering::Release);
        let cold_ms = res.elapsed_us / 1000;
        if res.paged_in_bytes > 0 {
            self.residency.cold_starts_total = self.residency.cold_starts_total.saturating_add(1);
            self.residency.last_cold_start_ms = cold_ms;
            self.residency.last_cold_start_bytes = res.paged_in_bytes;
        }
        (cold_ms, res.paged_in_bytes)
    }

    fn step_residency_hold(&mut self) {
        match self.hold.on_idle(self.now_ms()) {
            HoldStep::None => {}
            HoldStep::Beat => {
                self.hold.held = self.hal.keep_residency();
                self.shared
                    .residency_held
                    .store(self.hold.held, Ordering::Release);
            }
            HoldStep::Drop => {
                self.hal.drop_residency();
                self.shared.residency_held.store(false, Ordering::Release);
                self.prefetched_cold = None;
            }
        }
    }

    #[cfg(all(test, stub_hal))]
    fn warm_metal_tables(&mut self) {
        let _ = self.ensure_resident();
        let tok = [self.stop_filter.pad];
        let pages = [0_u32];
        let args = PrefillArgs {
            slot_id: 0,
            start_pos: 0,
            tokens: &tok,
            kv_pages: &pages,
            use_ane: false,
            want_logits: false,
            prev_token_1: self.stop_filter.pad,
            prev_token_2: self.stop_filter.pad,
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            rng_seed: 0,
            next_tokens: &[],
            checkpoint_slot_id: 0,
            checkpoint_offset: 0,
        };
        let _ = self.hal.prefill(&args);
        let _ = self.hal.reset_slot(0);
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn run_loop(&mut self, cmd_rx: &Receiver<WorkerCommand>) {
        loop {
            if shutdown_requested() {
                break;
            }
            if self.drain_commands(cmd_rx) {
                break;
            }
            if self.step(cmd_rx) {
                break;
            }
        }
        // Shutting down. Say so now: releasing the model takes a while.
        for stream in std::mem::take(&mut self.active).into_values() {
            let _ = stream.tx.send(StreamEvent::Error {
                status: 503,
                message: "the server is shutting down".to_owned(),
            });
        }
    }

    /// Carries out one scheduler action, or waits for a command when there is none. Returns true
    /// when the worker has to stop.
    fn step(&mut self, cmd_rx: &Receiver<WorkerCommand>) -> bool {
        self.use_prefix_cache();
        let now = self.now_ms();
        let action = self.scheduler.next_action(now);
        if !matches!(action, SchedulerAction::Idle) {
            let now = self.shared.uptime_ms();
            self.shared.last_step_ms.store(now, Ordering::Release);
        }
        match action {
            SchedulerAction::Idle => {
                self.step_residency_hold();
                return self.wait_for_command(cmd_rx);
            }
            SchedulerAction::ReleaseWeights => self.handle_release_weights(),
            SchedulerAction::RestoreWeights => self.handle_restore_weights(),
            SchedulerAction::CopyStateSlot { src_slot, dst_slot } => {
                let _ = self.hal.copy_slot(src_slot.0, dst_slot.0);
            }
            SchedulerAction::RunPrefill(plan) => self.handle_prefill(&plan),
            SchedulerAction::RunDecodeBatch(batch) => self.handle_decode_batch(&batch),
        }
        false
    }

    fn drain_commands(&mut self, cmd_rx: &Receiver<WorkerCommand>) -> bool {
        while let Ok(cmd) = cmd_rx.try_recv() {
            if self.dispatch_command(cmd) {
                return true;
            }
        }
        false
    }

    fn wait_for_command(&mut self, cmd_rx: &Receiver<WorkerCommand>) -> bool {
        match cmd_rx.recv_timeout(Duration::from_millis(IDLE_POLL_MS)) {
            Ok(cmd) => self.dispatch_command(cmd),
            Err(RecvTimeoutError::Timeout) => false,
            Err(RecvTimeoutError::Disconnected) => true,
        }
    }

    fn dispatch_command(&mut self, cmd: WorkerCommand) -> bool {
        match cmd {
            WorkerCommand::Submit {
                prepared,
                stream_tx,
            } => {
                self.handle_submit(*prepared, stream_tx);
                false
            }
            WorkerCommand::Abort { request_id } => {
                self.handle_abort(request_id);
                false
            }
            WorkerCommand::Prefetch => {
                if !self.hold.held && self.weights_loaded() {
                    let (cold_ms, cold_bytes) = self.ensure_resident();
                    if cold_bytes > 0 || cold_ms > 0 {
                        self.prefetched_cold = Some((cold_ms, cold_bytes));
                    }
                }
                false
            }
            WorkerCommand::Status { reply_tx } => {
                let snap = self.build_status_snapshot();
                let _ = reply_tx.try_send(snap);
                false
            }
            WorkerCommand::Shutdown => true,
        }
    }

    fn handle_submit(&mut self, prepared: PreparedSubmit, tx: Sender<StreamEvent>) {
        let PreparedSubmit {
            submit,
            thinking,
            tool_schemas,
            stop_sequences,
            meta,
        } = prepared;
        let submitted_at = Instant::now();
        let idle_ms = self.now_ms().saturating_sub(self.hold.last_compute_ms);
        let prompt_len = u32::try_from(submit.prompt_tokens.len()).unwrap_or(u32::MAX);
        let hints = submit.prefix_hints.clone();
        let prompt_ids = submit.prompt_tokens.clone();
        let now = self.now_ms();
        // Released weights are restored by the scheduler, which charges the cost to this request.
        let (cold_ms, cold_bytes) = if let Some(pre) = self.prefetched_cold.take() {
            let (extra_ms, extra_bytes) = if self.weights_loaded() {
                self.ensure_resident()
            } else {
                (0, 0)
            };
            (
                pre.0.saturating_add(extra_ms),
                pre.1.saturating_add(extra_bytes),
            )
        } else if self.weights_loaded() {
            self.ensure_resident()
        } else {
            (0, 0)
        };
        let req_id = match self.scheduler.submit_request(submit, now) {
            Ok(id) => id,
            Err(err) => {
                let _ = tx.send(StreamEvent::Error {
                    status: 503,
                    message: err.to_string(),
                });
                return;
            }
        };
        if tx
            .send(StreamEvent::Accepted { request_id: req_id })
            .is_err()
        {
            self.handle_abort(req_id);
            return;
        }
        let trace = RequestTrace {
            meta,
            submitted_at,
            first_token_at: None,
            first_visible_at: None,
            ram_hit_tok: 0,
            ssd_hit_tok: 0,
            ssd_load_ms: 0,
            ssd_save_ms: 0,
            idle_ms,
            cold_ms,
            cold_bytes,
            hints,
            prefill_tok: 0,
            prefill_chunks: 0,
            prefill_gpu_us: 0,
            prefill_wall_ms: 0,
            decode_steps: 0,
            decode_gpu_us: 0,
            dflash_steps: 0,
            dflash_drafted: 0,
            dflash_acc: 0,
            pld_steps: 0,
            pld_acc: 0,
            max_batch: 0,
            think_chars: 0,
            think_stop: "model",
            content_chars: 0,
            tool_calls: 0,
            emitted_ids: Vec::new(),
            prompt_ids,
        };
        let stream = ActiveStream {
            tx,
            decoder: StreamingDecoder::new(false),
            parser: self.tokenizer.format().stream(
                thinking,
                format!("call_{}_{}", self.shared.created_epoch_secs, req_id.0),
                tool_schemas,
            ),
            prompt_tokens: prompt_len,
            completion_tokens: 0,
            emitted_tool_calls: false,
            stop: StopMatcher::new(stop_sequences),
            trace,
        };
        let _ = self.active.insert(req_id, stream);
        if self.restore_failed {
            self.handle_restore_weights();
        }
    }

    fn weights_loaded(&self) -> bool {
        self.hold.held || self.hal.stats().is_ok_and(|s| s.weights_loaded != 0)
    }

    /// Saves what the next action would evict, then loads what the disk has of the request it starts.
    fn use_prefix_cache(&mut self) {
        let Some(cache) = self.prefix_cache.as_mut() else {
            return;
        };
        let save_t0 = Instant::now();
        while let Some(spill) = self.scheduler.next_spill() {
            let saved = cache.store(
                &self.hal,
                &spill.tokens,
                spill.slot_id,
                &spill.kv_pages,
                MIN_SPILL_TOKENS,
            );
            self.ssd_prefix_saves += u64::from(saved);
        }
        let save_ms = elapsed_ms(save_t0);
        let next = self.scheduler.next_admission();
        let Some((request_id, prompt)) = next.map(|(id, prompt)| (id, prompt.to_vec())) else {
            return;
        };
        let now = u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let load_t0 = Instant::now();
        let hit_tok = cache.load(&self.hal, &mut self.scheduler, &prompt, now);
        self.ssd_prefix_hits += u64::from(hit_tok > 0);
        if let Some(stream) = self.active.get_mut(&request_id) {
            let trace = &mut stream.trace;
            trace.ssd_save_ms = trace.ssd_save_ms.saturating_add(save_ms);
            if hit_tok > 0 {
                trace.ssd_hit_tok = hit_tok;
                trace.ssd_load_ms = trace.ssd_load_ms.saturating_add(elapsed_ms(load_t0));
            }
        }
    }

    /// Saves a prefix that later requests are likely to share, such as the system prompt.
    fn maybe_persist_ssd_checkpoint(&mut self) {
        let Some(save) = self.scheduler.take_pending_ssd_save() else {
            return;
        };
        let Some(cache) = self.prefix_cache.as_mut() else {
            return;
        };
        let len = usize::try_from(save.token_len).unwrap_or(usize::MAX);
        let prefix = self.active.values().find_map(|stream| {
            let prefix = stream.trace.prompt_ids.get(..len)?;
            (stream.trace.hints.contains(&save.token_len)
                && fnv1a_u32_slice(FNV1A_OFFSET_BASIS, prefix) == save.prefix_hash)
                .then_some(prefix)
        });
        if let Some(prefix) = prefix {
            // On top of other files it has to be worth the write, like any other state.
            let min_new = MIN_SPILL_TOKENS.min(save.token_len);
            let saved = cache.store(&self.hal, prefix, save.slot_id, &save.kv_pages, min_new);
            self.ssd_prefix_saves += u64::from(saved);
        }
    }

    fn handle_abort(&mut self, request_id: RequestId) {
        let _ = self.active.remove(&request_id);
        let now = self.now_ms();
        if let Ok(ops) = self.scheduler.abort_request(request_id, now) {
            self.exec_hal_ops(&ops);
        }
    }

    fn exec_hal_ops(&mut self, ops: &[HalOp]) {
        for op in ops {
            match *op {
                HalOp::ResetSlot { slot_id } => {
                    let _ = self.hal.reset_slot(slot_id.0);
                }
                HalOp::CopySlot { src_slot, dst_slot } => {
                    let _ = self.hal.copy_slot(src_slot.0, dst_slot.0);
                }
                HalOp::ReleaseWeights => {
                    let _ = self.hal.release_weights();
                }
                HalOp::RestoreWeights => {
                    let _ = self.hal.restore_weights();
                }
            }
        }
    }

    fn handle_release_weights(&mut self) {
        if self.hal.release_weights().is_ok() {
            self.hold.held = false;
            self.shared.residency_held.store(false, Ordering::Release);
            self.prefetched_cold = None;
            let _ = self.scheduler.apply_weights_released(self.now_ms());
        }
    }

    fn handle_restore_weights(&mut self) {
        let t0 = Instant::now();
        if let Err(err) = self.hal.restore_weights() {
            // The scheduler stays in its restoring phase and would never answer. Fail these requests and let the
            // next one try again.
            self.restore_failed = true;
            let waiting: Vec<RequestId> = self.active.keys().copied().collect();
            for request_id in waiting {
                self.fail_request(request_id, err.clone());
            }
            return;
        }
        self.restore_failed = false;
        let (_, cold_bytes) = self.ensure_resident();
        let cold_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        for stream in self.active.values_mut() {
            stream.trace.cold_ms = stream.trace.cold_ms.saturating_add(cold_ms);
            stream.trace.cold_bytes = stream.trace.cold_bytes.saturating_add(cold_bytes);
        }
        let _ = self.scheduler.apply_weights_restored(self.now_ms());
    }

    fn handle_prefill(&mut self, plan: &PrefillPlan) {
        let page_ids: Vec<u32> = plan.kv_pages.iter().map(|p| p.0).collect();
        let next_tokens: Vec<u32> = if plan.want_logits {
            Vec::new()
        } else {
            self.active
                .get(&plan.request_id)
                .map(|stream| {
                    let end_pos = usize::try_from(plan.start_pos)
                        .unwrap_or(0)
                        .saturating_add(plan.tokens.len());
                    let prompt = &stream.trace.prompt_ids;
                    if end_pos >= prompt.len() {
                        return Vec::new();
                    }
                    let chunk = usize::try_from(PREFILL_CHUNK_TOKENS).unwrap_or(1024);
                    let mut next_end = end_pos.saturating_add(chunk).min(prompt.len());
                    if let Some(&hint) = stream.trace.hints.iter().find(|&&h| {
                        let hu = usize::try_from(h).unwrap_or(0);
                        end_pos < hu && hu < next_end
                    }) {
                        next_end = usize::try_from(hint).unwrap_or(next_end);
                    } else if stream.trace.hints.is_empty()
                        && prompt.len() >= usize::try_from(MIN_SSD_PREFIX_TOKENS).unwrap_or(256)
                        && !prompt
                            .len()
                            .is_multiple_of(usize::try_from(KV_PAGE_TOKENS).unwrap_or(32))
                    {
                        let page = usize::try_from(KV_PAGE_TOKENS).unwrap_or(32);
                        let aligned = (prompt.len().saturating_sub(1)) & !(page - 1);
                        if end_pos < aligned && aligned < next_end {
                            next_end = aligned;
                        }
                    }
                    prompt[end_pos..next_end].to_vec()
                })
                .unwrap_or_default()
        };
        let (checkpoint_slot_id, checkpoint_offset) = plan
            .inline_checkpoint
            .map_or((0, 0), |cp| (cp.slot_id.0, cp.token_offset));
        let args = PrefillArgs {
            slot_id: plan.slot_id.0,
            start_pos: plan.start_pos,
            tokens: &plan.tokens,
            kv_pages: &page_ids,
            use_ane: plan.use_ane,
            want_logits: plan.want_logits,
            prev_token_1: plan.prev_token_1,
            prev_token_2: plan.prev_token_2,
            temperature: plan.sampling.temperature,
            top_k: plan.sampling.top_k,
            top_p: plan.sampling.top_p,
            rng_seed: plan.sampling.seed,
            next_tokens: &next_tokens,
            checkpoint_slot_id,
            checkpoint_offset,
        };
        let _ = self.ensure_resident();
        let now = self.now_ms();
        let pf_t0 = Instant::now();
        // The HAL carries recurrent state per slot and never clears it by itself. Without a reset,
        // a prompt that starts from scratch would continue from the slot's previous request.
        let ready = if plan.start_pos == 0 {
            self.hal.reset_slot(plan.slot_id.0)
        } else {
            Ok(())
        };
        match ready.and_then(|()| self.hal.prefill(&args)) {
            Ok(out) => {
                let pf_ms = u64::try_from(pf_t0.elapsed().as_millis()).unwrap_or(u64::MAX);
                if let Some(stream) = self.active.get_mut(&plan.request_id) {
                    if stream.trace.prefill_chunks == 0 && stream.trace.ssd_hit_tok == 0 {
                        stream.trace.ram_hit_tok = plan.start_pos;
                    }
                    stream.trace.prefill_tok = stream
                        .trace
                        .prefill_tok
                        .saturating_add(u32::try_from(plan.tokens.len()).unwrap_or(0));
                    stream.trace.prefill_chunks = stream.trace.prefill_chunks.saturating_add(1);
                    stream.trace.prefill_gpu_us =
                        stream.trace.prefill_gpu_us.saturating_add(out.gpu_us);
                    stream.trace.prefill_wall_ms =
                        stream.trace.prefill_wall_ms.saturating_add(pf_ms);
                }
                let res = PrefillResult {
                    next_token: out.next_token,
                    ane_used: out.ane_used != 0,
                    ane_faulted: out.ane_faulted != 0,
                    gpu_us: out.gpu_us,
                    ane_us: out.ane_us,
                };
                if let Ok(events) = self
                    .scheduler
                    .apply_prefill_result(plan.request_id, res, now)
                {
                    let save_t0 = Instant::now();
                    self.maybe_persist_ssd_checkpoint();
                    let save_ms = u64::try_from(save_t0.elapsed().as_millis()).unwrap_or(0);
                    if save_ms > 0
                        && let Some(stream) = self.active.get_mut(&plan.request_id)
                    {
                        stream.trace.ssd_save_ms = stream.trace.ssd_save_ms.saturating_add(save_ms);
                    }
                    self.process_request_events(&events);
                }
            }
            Err(err) => {
                self.fail_request(plan.request_id, err);
                let dummy = PrefillResult {
                    next_token: self.stop_filter.eos,
                    ane_used: false,
                    ane_faulted: false,
                    gpu_us: 0,
                    ane_us: 0,
                };
                let _ = self
                    .scheduler
                    .apply_prefill_result(plan.request_id, dummy, now);
            }
        }
    }

    fn handle_decode_batch(&mut self, batch: &DecodeBatchPlan) {
        let prepared = self.prepare_decode_lanes(&batch.lanes);
        let lane_args: Vec<DecodeLaneArgs<'_>> = batch
            .lanes
            .iter()
            .zip(prepared.iter())
            .map(|(plan, prep)| DecodeLaneArgs {
                slot_id: plan.slot_id.0,
                pos: plan.pos,
                tokens: &prep.tokens,
                prev_token_1: plan.prev_token_1,
                prev_token_2: plan.prev_token_2,
                kv_pages: &prep.kv_pages,
                temperature: plan.sampling.temperature,
                top_k: plan.sampling.top_k,
                top_p: plan.sampling.top_p,
                rng_seed: plan.sampling.seed,
            })
            .collect();

        let _ = self.ensure_resident();
        let now = self.now_ms();
        match self.hal.decode_batch(&lane_args) {
            Ok(out) => {
                let mut results = Vec::with_capacity(batch.lanes.len());
                for (idx, (plan, prep)) in batch.lanes.iter().zip(prepared.iter()).enumerate() {
                    let lane_out = out.lanes[idx];
                    let draft_len = u32::try_from(prep.tokens.len().saturating_sub(1))
                        .unwrap_or(0)
                        .min(MAX_PLD_DRAFT_TOKENS);
                    let accepted_count = lane_out.accepted_count.min(draft_len);
                    let max_emit = accepted_count
                        .saturating_add(1)
                        .min(u32::try_from(Q4_MAX_SPEC_TOKENS).unwrap_or(64));
                    let emit_n =
                        usize::try_from(lane_out.emitted_count.clamp(1, max_emit)).unwrap_or(1);
                    if let Some(stream) = self.active.get_mut(&plan.request_id) {
                        let b_sz = u32::try_from(batch.lanes.len()).unwrap_or(1);
                        stream.trace.decode_steps = stream.trace.decode_steps.saturating_add(1);
                        stream.trace.decode_gpu_us =
                            stream.trace.decode_gpu_us.saturating_add(out.gpu_us);
                        stream.trace.max_batch = stream.trace.max_batch.max(b_sz);
                        if draft_len > 0 {
                            match plan.draft_strategy {
                                DraftStrategy::DFlash2 { .. } => {
                                    stream.trace.dflash_steps =
                                        stream.trace.dflash_steps.saturating_add(1);
                                    stream.trace.dflash_drafted =
                                        stream.trace.dflash_drafted.saturating_add(draft_len);
                                    stream.trace.dflash_acc =
                                        stream.trace.dflash_acc.saturating_add(accepted_count);
                                }
                                DraftStrategy::Pld => {
                                    stream.trace.pld_steps =
                                        stream.trace.pld_steps.saturating_add(1);
                                    stream.trace.pld_acc =
                                        stream.trace.pld_acc.saturating_add(accepted_count);
                                }
                                DraftStrategy::None => {}
                            }
                        }
                    }
                    results.push(DecodeLaneResult {
                        request_id: plan.request_id,
                        draft_len,
                        accepted_count,
                        emitted_tokens: lane_out.emitted_tokens[..emit_n].to_vec(),
                    });
                }
                let batch_res = DecodeBatchResult {
                    lanes: results,
                    gpu_us: out.gpu_us,
                };
                if let Ok(events) = self.scheduler.apply_decode_result(batch_res, now) {
                    self.process_request_events(&events);
                }
            }
            Err(err) => {
                for plan in &batch.lanes {
                    self.fail_request(plan.request_id, err.clone());
                }
                let empty = DecodeBatchResult {
                    lanes: Vec::new(),
                    gpu_us: 0,
                };
                let _ = self.scheduler.apply_decode_result(empty, now);
            }
        }
    }

    fn prepare_decode_lanes(&mut self, lanes: &[DecodeLanePlan]) -> Vec<PreparedDecodeLane> {
        let mut prepared = Vec::with_capacity(lanes.len());
        let allow_spec = lanes.len() <= 4;
        let mut multi_budget = if lanes.len() >= 2 && lanes.len() <= 4 {
            8usize.saturating_sub(lanes.len())
        } else {
            usize::MAX
        };
        for plan in lanes {
            let mut tokens = Vec::with_capacity(Q4_MAX_SPEC_TOKENS);
            tokens.push(plan.anchor_token);
            match plan.draft_strategy {
                DraftStrategy::Pld if allow_spec => {
                    let max_pld = usize::try_from(plan.draft_horizon.min(MAX_PLD_DRAFT_TOKENS))
                        .unwrap_or(0)
                        .min(multi_budget);
                    let take = plan.draft_tokens.len().min(max_pld);
                    tokens.extend_from_slice(&plan.draft_tokens[..take]);
                }
                DraftStrategy::None | DraftStrategy::Pld => {}
                DraftStrategy::DFlash2 { horizon } => {
                    let max_df = usize::try_from(plan.draft_horizon.min(MAX_DRAFT_TOKENS))
                        .unwrap_or(0)
                        .min(multi_budget);
                    if allow_spec && self.dflash_ready && max_df > 0 {
                        let effective = u32::try_from(max_df)
                            .unwrap_or(0)
                            .min(horizon)
                            .min(MAX_DRAFT_TOKENS);
                        let block_size = effective.saturating_add(1).clamp(2, 8);
                        if let Ok(draft) = self.hal.dflash_draft(
                            plan.slot_id.0,
                            plan.anchor_token,
                            plan.pos,
                            block_size,
                        ) {
                            let take = draft.len().min(max_df);
                            tokens.extend_from_slice(&draft[..take]);
                        }
                    }
                }
            }
            if lanes.len() >= 2 {
                multi_budget = multi_budget.saturating_sub(tokens.len().saturating_sub(1));
            }
            let kv_pages = plan.kv_pages.iter().map(|p| p.0).collect();
            prepared.push(PreparedDecodeLane { tokens, kv_pages });
        }
        prepared
    }

    fn process_request_events(&mut self, events: &[RequestEvent]) {
        for event in events {
            match *event {
                RequestEvent::Token {
                    request_id, token, ..
                } => self.emit_token(request_id, token),
                RequestEvent::Completed {
                    request_id,
                    finish_reason,
                    generated_tokens,
                } => self.finish_stream(request_id, finish_reason, generated_tokens),
                RequestEvent::Aborted { request_id } => {
                    let _ = self.active.remove(&request_id);
                }
                RequestEvent::ReasoningClosed { request_id, cause } => {
                    if let Some(stream) = self.active.get_mut(&request_id) {
                        stream.trace.think_stop = match cause {
                            ReasoningStop::Loop => "loop",
                            ReasoningStop::Budget => "budget",
                        };
                    }
                }
            }
        }
    }

    fn emit_token(&mut self, request_id: RequestId, token: u32) {
        let (abort_now, hit_stop_seq) = {
            let Some(stream) = self.active.get_mut(&request_id) else {
                return;
            };
            stream.completion_tokens = stream.completion_tokens.saturating_add(1);
            if stream.trace.first_token_at.is_none() {
                stream.trace.first_token_at = Some(Instant::now());
            }
            stream.trace.emitted_ids.push(token);
            if self.stop_filter.is_filtered(token) {
                return;
            }
            let deltas = stream
                .parser
                .push_token(&mut stream.decoder, &self.tokenizer, token);
            deliver_deltas(stream, &deltas)
        };
        if hit_stop_seq {
            self.finish_stream_early_stop(request_id);
        } else if abort_now {
            self.handle_abort(request_id);
        }
    }

    fn finish_stream_early_stop(&mut self, request_id: RequestId) {
        if let Some(stream) = self.active.remove(&request_id) {
            let reason = if stream.emitted_tool_calls {
                CodecFinishReason::ToolCalls
            } else {
                CodecFinishReason::Stop
            };
            let _ = stream.tx.send(StreamEvent::Finished {
                finish_reason: reason,
                prompt_tokens: stream.prompt_tokens,
                completion_tokens: stream.completion_tokens,
            });
            let comp_tok = stream.completion_tokens;
            self.record_and_log_trace(request_id, stream, comp_tok, "early_stop");
        }
        let now = self.now_ms();
        if let Ok(ops) = self.scheduler.abort_request(request_id, now) {
            self.exec_hal_ops(&ops);
        }
    }

    fn finish_stream(
        &mut self,
        request_id: RequestId,
        core_reason: CoreFinishReason,
        generated_tokens: u32,
    ) {
        let Some(mut stream) = self.active.remove(&request_id) else {
            return;
        };
        // Before the client can send the next turn.
        let trace = &stream.trace;
        self.shared
            .prompt_cache
            .replies
            .remember(&trace.prompt_ids, &trace.emitted_ids);
        let truncated = core_reason == CoreFinishReason::Length;
        let tail_text = stream.decoder.finish();
        let mut deltas = stream.parser.push(&tail_text, false);
        deltas.extend(stream.parser.finish(truncated));
        let (_, hit_stop_seq) = deliver_deltas(&mut stream, &deltas);
        if !hit_stop_seq {
            let held = stream.stop.finish();
            let _ = send_content(&stream.tx, held);
        }

        let finish_reason = match core_reason {
            CoreFinishReason::Length if !hit_stop_seq => CodecFinishReason::Length,
            CoreFinishReason::Length | CoreFinishReason::Stop | CoreFinishReason::Aborted => {
                if stream.emitted_tool_calls {
                    CodecFinishReason::ToolCalls
                } else {
                    CodecFinishReason::Stop
                }
            }
        };
        let _ = stream.tx.send(StreamEvent::Finished {
            finish_reason,
            prompt_tokens: stream.prompt_tokens,
            completion_tokens: generated_tokens,
        });
        let label = match finish_reason {
            CodecFinishReason::ToolCalls => "tool_calls",
            CodecFinishReason::Length => "length",
            CodecFinishReason::Stop => "stop",
        };
        self.record_and_log_trace(request_id, stream, generated_tokens, label);
    }

    fn record_and_log_trace(
        &self,
        request_id: RequestId,
        stream: ActiveStream,
        gen_tok: u32,
        finish: &'static str,
    ) {
        let total_ms =
            u64::try_from(stream.trace.submitted_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let _ = self.trace_tx.send(TraceLogJob {
            request_id,
            prompt_tokens: stream.prompt_tokens,
            trace: stream.trace,
            total_ms,
            gen_tok,
            finish,
        });
    }

    fn fail_request(&mut self, request_id: RequestId, message: String) {
        if let Some(stream) = self.active.remove(&request_id) {
            let _ = stream.tx.send(StreamEvent::Error {
                status: 500,
                message,
            });
        }
        let now = self.now_ms();
        if let Ok(ops) = self.scheduler.abort_request(request_id, now) {
            self.exec_hal_ops(&ops);
        }
    }

    fn build_status_snapshot(&self) -> StatusSnapshot {
        let sched = self.scheduler.snapshot_invariants();
        let hal_stats = self.hal.stats().unwrap_or_default();
        StatusSnapshot {
            ready: self.shared.ready.load(Ordering::Acquire),
            model: "offline".to_owned(),
            active_lanes: sched.active_lanes,
            queued_requests: sched.queued_requests,
            kv_pages_free: sched.kv_stats.free_pages,
            kv_pages_total: sched.kv_stats.total_pages,
            metal_allocated_bytes: hal_stats.metal_allocated_bytes,
            ane_calls: hal_stats.ane_calls,
            ane_faults: hal_stats.ane_faults,
            weights_loaded: hal_stats.weights_loaded != 0,
            prefill_tokens_total: hal_stats.prefill_tokens_total,
            decode_tokens_total: hal_stats.decode_tokens_total,
            dflash_accepted_total: hal_stats.dflash_accepted_total,
            prefix_hit_tokens_total: sched.total_prefix_hit_tokens,
            prefix_prompt_tokens_total: sched.total_prefix_prompt_tokens,
            ssd_prefix_hits: self.ssd_prefix_hits,
            ssd_prefix_saves: self.ssd_prefix_saves,
            uptime_seconds: self.shared.uptime_seconds(),
            residency: ResidencyStatus {
                residency_held: hal_stats.residency_held != 0,
                weights_mapped_bytes: hal_stats.weights_mapped_bytes,
                weights_resident_bytes: hal_stats.weights_resident_bytes,
                ..self.residency
            },
        }
    }
}

struct PreparedDecodeLane {
    tokens: Vec<u32>,
    kv_pages: Vec<u32>,
}

fn deliver_deltas(stream: &mut ActiveStream, deltas: &[StreamDelta]) -> (bool, bool) {
    for delta in deltas {
        match delta {
            StreamDelta::Reasoning(text) => {
                stream.trace.think_chars = stream
                    .trace
                    .think_chars
                    .saturating_add(u32::try_from(text.len()).unwrap_or(0));
            }
            StreamDelta::Content(text) => {
                if !text.is_empty() && stream.trace.first_visible_at.is_none() {
                    stream.trace.first_visible_at = Some(Instant::now());
                }
                stream.trace.content_chars = stream
                    .trace
                    .content_chars
                    .saturating_add(u32::try_from(text.len()).unwrap_or(0));
            }
            StreamDelta::ToolCall { .. } => {
                if stream.trace.first_visible_at.is_none() {
                    stream.trace.first_visible_at = Some(Instant::now());
                }
                stream.emitted_tool_calls = true;
                stream.trace.tool_calls = stream.trace.tool_calls.saturating_add(1);
            }
        }
        let sent = match delta {
            StreamDelta::Content(text) => {
                let (piece, hit_stop_seq) = stream.stop.push(text);
                let sent = send_content(&stream.tx, piece);
                if hit_stop_seq {
                    return (false, true);
                }
                sent
            }
            StreamDelta::Reasoning(_) | StreamDelta::ToolCall { .. } => {
                // Content ended here, so what was held back is no stop sequence.
                let held = stream.stop.finish();
                send_content(&stream.tx, held)
                    && stream.tx.send(StreamEvent::Delta(delta.clone())).is_ok()
            }
        };
        if !sent {
            return (true, false);
        }
    }
    (false, false)
}

fn send_content(tx: &Sender<StreamEvent>, text: String) -> bool {
    text.is_empty()
        || tx
            .send(StreamEvent::Delta(StreamDelta::Content(text)))
            .is_ok()
}

/// `NC_OFFLINE_RESIDENCY_HOLD_SECS` overrides the hold; 0 gives memory back as soon as the server is idle.
fn residency_hold_ms() -> u64 {
    std::env::var("NC_OFFLINE_RESIDENCY_HOLD_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_RESIDENCY_HOLD_SECS)
        .saturating_mul(1000)
}

/// Expects a validated request. Greedy unless the client asks for sampling, while the default in
/// the original API is temperature 1. See the README.
fn build_sampling_params(req: &ChatCompletionRequest) -> SamplingParams {
    let top_p = req.top_p.unwrap_or(1.0);
    let temperature = req.temperature.unwrap_or(0.0);
    let (temperature, top_p) = if top_p > 0.0 {
        (temperature, top_p)
    } else {
        // An empty nucleus still keeps the best token, which is greedy decoding.
        (0.0, 1.0)
    };
    SamplingParams {
        temperature,
        top_k: req.top_k.unwrap_or(40),
        top_p,
        seed: sampling_seed(req.seed),
    }
}

/// The same seed always gives the same value; without one every request gets its own.
///
/// The HAL adds the token position to the seed. Mixing first keeps seeds 1 and 2 from producing
/// the same random numbers, one position apart.
fn sampling_seed(seed: Option<i64>) -> u64 {
    let raw = seed.map_or_else(
        || RandomState::new().build_hasher().finish(),
        i64::cast_unsigned,
    );
    let mut z = raw.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn build_engine_config(
    cfg: &ServerConfig,
    info: &Q4ModelInfo,
    max_state_slots: u32,
) -> EngineConfig {
    let hal_pages = u64::from(cfg.max_kv_pages).saturating_add(1);
    let kv_page_bytes = (info.kv_pool_bytes / hal_pages).max(1);
    let state_slot_bytes = (info.state_pool_bytes / u64::from(max_state_slots.max(1))).max(1);
    let pool_bytes = kv_page_bytes
        .saturating_mul(u64::from(cfg.max_kv_pages))
        .saturating_add(state_slot_bytes.saturating_mul(u64::from(max_state_slots)));
    let min_budget = info
        .weights_bytes
        .saturating_add(info.ane_weights_bytes)
        .saturating_add(pool_bytes)
        .max(1);
    let metal_budget_bytes = cfg.metal_budget_bytes().max(min_budget);
    EngineConfig {
        max_lanes: cfg.max_concurrent,
        max_kv_pages: cfg.max_kv_pages,
        max_state_slots,
        kv_page_tokens: KV_PAGE_TOKENS,
        prefill_chunk_tokens: PREFILL_CHUNK_TOKENS,
        ane_min_tokens: DEFAULT_ANE_MIN_TOKENS,
        idle_release_ms: cfg.idle_release_ms(),
        metal_budget_bytes,
        host_reserve_bytes: 0,
        kv_page_bytes,
        state_slot_bytes,
        weights_bytes: info.weights_bytes,
        ane_bytes: info.ane_weights_bytes,
        eos_token_id: info.eos_token_id,
    }
}

fn load_tokenizer(paths: &ResolvedModelPaths) -> Result<Tokenizer, String> {
    if paths.has_real_gguf {
        return Tokenizer::from_gguf_path(&paths.shard1).map_err(|e| {
            format!(
                "failed to load tokenizer from {}: {e}",
                paths.shard1.display()
            )
        });
    }
    build_stub_tokenizer()
}

pub(crate) fn build_stub_tokenizer() -> Result<Tokenizer, String> {
    let (b2c, _) = build_gpt2_tables();
    let mut tokens = Vec::with_capacity(264);
    let mut token_types = Vec::with_capacity(264);
    for ch in b2c {
        tokens.push(ch.to_string());
        token_types.push(TOKEN_TYPE_NORMAL);
    }
    let controls = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];
    for ctrl in controls {
        tokens.push(ctrl.to_owned());
        token_types.push(TOKEN_TYPE_CONTROL);
    }
    let vocab = GgufVocab {
        tokens,
        merges: Vec::new(),
        token_types,
        eos_token_id: 257,
        padding_token_id: 258,
        chat_template: None,
        model_name: Some("offline-stub".to_owned()),
        pre_tokenizer: None,
        architecture: None,
    };
    Tokenizer::from_vocab(vocab).map_err(|e| format!("stub tokenizer init failed: {e}"))
}

fn build_model_tag(paths: &ResolvedModelPaths, dflash_ready: bool, loop_count: u32) -> String {
    let raw_stem = paths
        .shard1
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let mut sanitized = String::with_capacity(raw_stem.len() + 4);
    for ch in raw_stem.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' {
            sanitized.push(ch);
        } else {
            sanitized.push('-');
        }
    }
    if sanitized.is_empty() {
        sanitized.push_str("model");
    }
    let df = if dflash_ready { "1" } else { "0" };
    // State from another loop count is useless, so it gets its own files.
    let loops = if loop_count == 0 {
        String::new()
    } else {
        format!("-l{loop_count}")
    };
    format!("{sanitized}-df{df}{loops}")
}

fn elapsed_ms(since: Instant) -> u64 {
    u64::try_from(since.elapsed().as_millis()).unwrap_or(u64::MAX)
}

struct TraceLogJob {
    request_id: RequestId,
    prompt_tokens: u32,
    trace: RequestTrace,
    total_ms: u64,
    gen_tok: u32,
    finish: &'static str,
}

fn spawn_trace_logger(tokenizer: Arc<Tokenizer>) -> Sender<TraceLogJob> {
    let (tx, rx) = std::sync::mpsc::channel::<TraceLogJob>();
    let _ = std::thread::Builder::new()
        .name("trace-log".to_owned())
        .spawn(move || {
            let mut last_prompt_tokens: Vec<u32> = Vec::new();
            let mut last_full_tokens: Vec<u32> = Vec::new();
            for job in rx {
                let prev_lcp = longest_common_prefix(&last_prompt_tokens, &job.trace.prompt_ids);
                let prev_full_lcp = longest_common_prefix(&last_full_tokens, &job.trace.prompt_ids);
                let diff_snippet =
                    format_diff_snippet(&tokenizer, &job.trace.prompt_ids, prev_lcp, prev_full_lcp);
                let entry = build_trace_json(
                    &job,
                    u32::try_from(prev_lcp).unwrap_or(u32::MAX),
                    u32::try_from(prev_full_lcp).unwrap_or(u32::MAX),
                    &diff_snippet,
                );
                let _ = writeln!(std::io::stderr(), "{entry}");
                last_full_tokens.clear();
                last_full_tokens.extend_from_slice(&job.trace.prompt_ids);
                last_full_tokens.extend_from_slice(&job.trace.emitted_ids);
                last_prompt_tokens = job.trace.prompt_ids;
            }
        });
    tx
}

fn build_trace_json(
    job: &TraceLogJob,
    prev_lcp_tok: u32,
    prev_full_lcp_tok: u32,
    diff_snippet: &str,
) -> serde_json::Value {
    let t = &job.trace;
    let total_ms = job.total_ms;
    let gen_tok = job.gen_tok;
    let ttft_ms = t.first_token_at.map_or(total_ms, |ft| {
        u64::try_from(ft.duration_since(t.submitted_at).as_millis()).unwrap_or(0)
    });
    let tt_vis_ms = t.first_visible_at.map_or(total_ms, |fv| {
        u64::try_from(fv.duration_since(t.submitted_at).as_millis()).unwrap_or(0)
    });
    let decode_ms = total_ms.saturating_sub(ttft_ms);
    let decode_tok_s = rate_tok_s(gen_tok.saturating_sub(1), decode_ms);
    let pf_tok_s = rate_tok_s(t.prefill_tok, t.prefill_wall_ms);
    let mut entry = serde_json::json!({
        "event": "req_done", "req_id": job.request_id.0, "n_msgs": t.meta.n_msgs,
        "n_tools": t.meta.n_tools, "effort": t.meta.effort, "temp": t.meta.temperature,
        "max_tok": t.meta.max_tokens, "prompt_tok": job.prompt_tokens, "ram_hit": t.ram_hit_tok,
        "ssd_hit": t.ssd_hit_tok, "prev_lcp": prev_lcp_tok, "prev_full_lcp": prev_full_lcp_tok,
        "hints": t.hints, "suffix_pre": t.prefill_tok, "pre_chunks": t.prefill_chunks,
        "tok_ms": t.meta.tokenize_ms, "ssd_load_ms": t.ssd_load_ms, "ssd_save_ms": t.ssd_save_ms,
        "pre_ms": t.prefill_wall_ms, "pre_gpu_ms": t.prefill_gpu_us / 1000,
        "pre_tok_s": pf_tok_s, "ttft_ms": ttft_ms, "tt_vis_ms": tt_vis_ms,
        "decode_ms": decode_ms, "total_ms": total_ms, "gen_tok": gen_tok,
        "decode_tok_s": decode_tok_s, "dec_steps": t.decode_steps, "max_batch": t.max_batch,
        "df_steps": t.dflash_steps, "df_drafted": t.dflash_drafted, "df_acc": t.dflash_acc,
        "pld_steps": t.pld_steps, "pld_acc": t.pld_acc, "think_ch": t.think_chars,
        "content_ch": t.content_chars, "tools_out": t.tool_calls, "finish": job.finish,
        "diff_at": diff_snippet,
    });
    // Added separately: one more key in the literal above exceeds the macro recursion limit.
    if let Some(map) = entry.as_object_mut() {
        for (key, value) in [
            ("idle_ms", t.idle_ms),
            ("cold_ms", t.cold_ms),
            ("cold_mb", t.cold_bytes / 1_000_000),
        ] {
            let _ = map.insert(key.to_owned(), value.into());
        }
        let _ = map.insert("think_stop".to_owned(), t.think_stop.into());
    }
    entry
}

fn rate_tok_s(tokens: u32, ms: u64) -> f64 {
    if ms == 0 || tokens == 0 {
        return 0.0;
    }
    let raw = (f64::from(tokens) * 1000.0) / f64::from(u32::try_from(ms).unwrap_or(u32::MAX));
    (raw * 10.0).round() / 10.0
}

fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    let limit = a.len().min(b.len());
    let mut idx = 0;
    while idx < limit && a[idx] == b[idx] {
        idx += 1;
    }
    idx
}

fn format_diff_snippet(
    tokenizer: &Tokenizer,
    prompt: &[u32],
    prev_lcp: usize,
    prev_full_lcp: usize,
) -> String {
    let idx = prev_full_lcp.max(prev_lcp);
    if idx == 0 || idx >= prompt.len() {
        return String::new();
    }
    let start = idx.saturating_sub(8);
    let end = (idx + 24).min(prompt.len());
    let mut dec = StreamingDecoder::new(false);
    let mut text = String::new();
    for &tok in &prompt[start..end] {
        text.push_str(&dec.push_token(tokenizer, tok));
    }
    text.push_str(&dec.finish());
    let cleaned: String = text
        .chars()
        .map(|c| if c == char::from(10) { ' ' } else { c })
        .take(120)
        .collect();
    format!("@{idx}: {cleaned}")
}

#[cfg(test)]
mod residency_hold_tests {
    use super::{HoldStep, RESIDENCY_BEAT_MS, ResidencyHold};

    #[test]
    fn hold_beats_while_idle_then_gives_memory_back_once() {
        let mut hold = ResidencyHold::new(60_000);
        assert_eq!(hold.on_idle(0), HoldStep::None);
        hold.on_compute(1_000);
        let (mut last_beat, mut drops) = (1_000, Vec::new());
        for now in (1_000..200_000).step_by(25) {
            match hold.on_idle(now) {
                HoldStep::Beat => {
                    // Metal unwires after about two seconds without a beat.
                    assert!(now - last_beat <= 2 * RESIDENCY_BEAT_MS);
                    last_beat = now;
                }
                HoldStep::Drop => drops.push(now),
                HoldStep::None => {}
            }
        }
        assert_eq!(drops, vec![61_000]);
        assert!(last_beat >= 60_000);
        assert!(!hold.held);
    }

    #[test]
    fn compute_extends_the_hold_and_zero_drops_at_once() {
        let mut hold = ResidencyHold::new(1_000);
        hold.on_compute(0);
        hold.on_compute(900);
        assert_ne!(hold.on_idle(1_500), HoldStep::Drop);
        assert_eq!(hold.on_idle(1_900), HoldStep::Drop);
        let mut none = ResidencyHold::new(0);
        none.on_compute(5);
        assert_eq!(none.on_idle(5), HoldStep::Drop);
    }
}

/// Idle-then-request cycles through the real worker loop. The stub refuses to compute without residency and forgets
/// every page when the hold ends.
#[cfg(all(test, stub_hal))]
mod idle_cycle_tests {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::mpsc::{Receiver, SyncSender, channel, sync_channel};
    use std::thread;
    use std::time::Duration;

    use engine_core::scheduler::SubmitRequest;
    use engine_core::types::SamplingParams;

    use super::{
        HardwareWorker, PreparedSubmit, RequestTraceMeta, ResidencyHold, SharedState,
        StatusSnapshot, StreamEvent, WorkerCommand,
    };
    use crate::cli::{ResolvedModelPaths, ServerConfig};

    struct StopOnDrop<'a>(&'a SyncSender<WorkerCommand>);

    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            let _ = self.0.send(WorkerCommand::Shutdown);
        }
    }

    fn with_worker(
        hold_ms: u64,
        idle_release_secs: u64,
        metallib: &str,
        drive: impl FnOnce(&SyncSender<WorkerCommand>),
    ) {
        let cfg = ServerConfig {
            idle_release_secs,
            ..ServerConfig::default()
        };
        let paths = ResolvedModelPaths {
            shard1: PathBuf::from("stub.gguf"),
            shard2: None,
            draft_dir: None,
            metallib: PathBuf::from(metallib),
            has_real_gguf: false,
        };
        let (tx, rx) = sync_channel(16);
        thread::scope(|s| {
            let _ = s.spawn(move || {
                let worker = HardwareWorker::init(&cfg, &paths, Arc::new(SharedState::new(4096)));
                assert!(worker.is_ok());
                if let Ok(mut worker) = worker {
                    worker.hold = ResidencyHold::new(hold_ms);
                    worker.warm_metal_tables();
                    worker.run_loop(&rx);
                }
            });
            // Also stops the worker when an assertion in drive panics; the scope would otherwise wait forever.
            let _stop = StopOnDrop(&tx);
            drive(&tx);
        });
    }

    fn submit(tx: &SyncSender<WorkerCommand>) -> Receiver<StreamEvent> {
        let (stream_tx, stream_rx) = channel();
        let sent = tx.send(WorkerCommand::Submit {
            prepared: Box::new(PreparedSubmit {
                submit: SubmitRequest {
                    prompt_tokens: b"hello".iter().map(|&b| u32::from(b)).collect(),
                    max_tokens: 32,
                    sampling: SamplingParams {
                        temperature: 0.0,
                        top_k: 1,
                        top_p: 1.0,
                        seed: 0,
                    },
                    stop_tokens: vec![257],
                    prefix_hints: Vec::new(),
                    reasoning: None,
                },
                thinking: false,
                tool_schemas: super::ToolSchemas::default(),
                stop_sequences: Vec::new(),
                meta: RequestTraceMeta {
                    n_msgs: 1,
                    n_tools: 0,
                    effort: "none",
                    tokenize_ms: 0,
                    temperature: 0.0,
                    max_tokens: 32,
                },
            }),
            stream_tx,
        });
        assert!(sent.is_ok());
        stream_rx
    }

    /// True when the request finished, false when it failed. Never answering fails the test.
    fn outcome(rx: &Receiver<StreamEvent>) -> bool {
        loop {
            match rx.recv_timeout(Duration::from_secs(5)) {
                Ok(StreamEvent::Finished { .. }) => return true,
                Ok(StreamEvent::Error { .. }) => return false,
                Ok(_) => {}
                Err(err) => {
                    assert!(err.to_string().is_empty(), "request never answered: {err}");
                    return false;
                }
            }
        }
    }

    fn status_when(
        tx: &SyncSender<WorkerCommand>,
        ready: impl Fn(&StatusSnapshot) -> bool,
    ) -> Option<StatusSnapshot> {
        for _ in 0..200 {
            let (reply_tx, reply_rx) = sync_channel(1);
            let _ = tx.send(WorkerCommand::Status { reply_tx });
            if let Ok(snap) = reply_rx.recv_timeout(Duration::from_secs(5))
                && ready(&snap)
            {
                return Some(snap);
            }
            thread::sleep(Duration::from_millis(20));
        }
        None
    }

    #[test]
    fn request_after_the_hold_pages_weights_in_before_computing() {
        with_worker(100, 0, "stub", |tx| {
            assert!(outcome(&submit(tx)));
            let idle = status_when(tx, |s| !s.residency.residency_held);
            assert!(idle.is_some_and(|s| s.weights_loaded
                && s.residency.weights_resident_bytes == 0
                && s.residency.cold_starts_total == 0));
            assert!(outcome(&submit(tx)));
            let after = status_when(tx, |s| s.residency.cold_starts_total == 1);
            assert!(after.is_some_and(|s| s.residency.last_cold_start_bytes > 0));
        });
    }

    #[test]
    fn requests_inside_the_hold_stay_warm() {
        with_worker(60_000, 0, "stub", |tx| {
            for _ in 0..3 {
                assert!(outcome(&submit(tx)));
                thread::sleep(Duration::from_millis(60));
            }
            let snap = status_when(tx, |_| true);
            assert!(
                snap.is_some_and(
                    |s| s.residency.residency_held && s.residency.cold_starts_total == 0
                )
            );
        });
    }

    #[test]
    fn full_release_drops_everything_and_the_next_request_restores_it() {
        with_worker(100, 1, "stub", |tx| {
            assert!(outcome(&submit(tx)));
            let released = status_when(tx, |s| !s.weights_loaded);
            assert!(released.is_some_and(
                |s| !s.residency.residency_held && s.residency.weights_mapped_bytes == 0
            ));
            assert!(outcome(&submit(tx)));
            let snap = status_when(tx, |s| s.residency.cold_starts_total == 1);
            assert!(snap.is_some_and(|s| s.weights_loaded));
        });
    }

    #[test]
    fn failed_restore_answers_with_an_error_and_the_next_request_retries() {
        with_worker(100, 1, "fail-next-restore", |tx| {
            assert!(outcome(&submit(tx)));
            assert!(status_when(tx, |s| !s.weights_loaded).is_some());
            assert!(!outcome(&submit(tx)));
            assert!(outcome(&submit(tx)));
        });
    }

    #[test]
    fn early_prefetch_warms_residency_and_preserves_cold_accounting() {
        with_worker(100, 0, "stub", |tx| {
            assert!(outcome(&submit(tx)));
            let idle = status_when(tx, |s| !s.residency.residency_held);
            assert!(idle.is_some_and(|s| s.residency.weights_resident_bytes == 0));

            let _ = tx.send(WorkerCommand::Prefetch);
            let warmed = status_when(tx, |s| {
                s.residency.residency_held && s.residency.cold_starts_total == 1
            });
            assert!(warmed.is_some_and(|s| s.residency.last_cold_start_bytes > 0));

            assert!(outcome(&submit(tx)));
            let after = status_when(tx, |_| true);
            assert!(after.is_some_and(|s| s.residency.cold_starts_total == 1));
        });
    }
}

/// Long conversations taking turns in a KV pool that cannot hold them together. The stub refuses to
/// compute on state or KV of any other history, so a wrong restore fails the request.
#[cfg(all(test, stub_hal))]
mod prefix_cache_tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::mpsc::{Receiver, channel, sync_channel};

    use engine_core::scheduler::SubmitRequest;
    use engine_core::types::SamplingParams;

    use super::{HardwareWorker, PreparedSubmit, RequestTraceMeta, SharedState, StreamEvent};
    use crate::cli::{ResolvedModelPaths, ServerConfig};

    const SYSTEM_TOKENS: u32 = 2_048;
    const CONTEXT_TOKENS: u32 = 35_000;
    const RESULT_TOKENS: u32 = 600;
    const REPLY: &[u8] = b"Hello from stub.";

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("nc-prefix-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            Self(dir)
        }

        fn files(&self) -> Vec<PathBuf> {
            let entries = fs::read_dir(&self.0).into_iter().flatten().flatten();
            entries.map(|entry| entry.path()).collect()
        }

        fn bytes(&self) -> u64 {
            let files = self.files();
            files
                .iter()
                .filter_map(|f| Some(f.metadata().ok()?.len()))
                .sum()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Lowercase letters, so nothing in the prompt is a directive for the stub.
    fn letters(tag: u32, len: u32) -> Vec<u32> {
        let mut x = tag.wrapping_mul(2_654_435_761).wrapping_add(1);
        let next = |_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            97 + (x >> 16) % 26
        };
        (0..len).map(next).collect()
    }

    fn conversations(count: u32) -> Vec<Vec<u32>> {
        let start = |tag| {
            let mut tokens = letters(0, SYSTEM_TOKENS);
            tokens.extend(letters(tag, CONTEXT_TOKENS - SYSTEM_TOKENS));
            tokens
        };
        (1..=count).map(start).collect()
    }

    struct Engine {
        worker: HardwareWorker,
    }

    impl Engine {
        fn start(dir: Option<&Path>) -> Self {
            let cfg = ServerConfig {
                prefix_cache_dir: dir.map(Path::to_path_buf),
                ..ServerConfig::default()
            };
            let paths = ResolvedModelPaths {
                shard1: PathBuf::from("stub.gguf"),
                shard2: None,
                draft_dir: None,
                metallib: PathBuf::from("stub"),
                has_real_gguf: false,
            };
            let shared = Arc::new(SharedState::new(4096));
            let worker = HardwareWorker::init(&cfg, &paths, shared);
            assert!(worker.is_ok());
            let Ok(worker) = worker else {
                unreachable!();
            };
            Self { worker }
        }

        fn submit(&mut self, prompt: &[u32]) -> Receiver<StreamEvent> {
            let (stream_tx, stream_rx) = channel();
            let submit = SubmitRequest {
                prompt_tokens: prompt.to_vec(),
                max_tokens: 64,
                sampling: SamplingParams::default(),
                stop_tokens: vec![257],
                prefix_hints: vec![SYSTEM_TOKENS],
                reasoning: None,
            };
            let prepared = PreparedSubmit {
                submit,
                thinking: false,
                tool_schemas: super::ToolSchemas::default(),
                stop_sequences: Vec::new(),
                meta: RequestTraceMeta {
                    n_msgs: 1,
                    n_tools: 0,
                    effort: "none",
                    tokenize_ms: 0,
                    temperature: 0.0,
                    max_tokens: 64,
                },
            };
            self.worker.handle_submit(prepared, stream_tx);
            stream_rx
        }

        /// One step of every conversation, all submitted at once. Returns the tokens it computed.
        fn step_all(&mut self, conversations: &mut [Vec<u32>], step: u32) -> u64 {
            let before = self.computed();
            let waiting: Vec<_> = conversations.iter().map(|c| self.submit(c)).collect();
            let (tx, rx) = sync_channel(1);
            let mut actions = 0;
            while !self.worker.active.is_empty() {
                actions += 1;
                assert!(actions < 10_000, "a request hangs");
                self.worker.step(&rx);
            }
            drop(tx);
            for (idx, events) in (0_u32..).zip(waiting) {
                let events: Vec<StreamEvent> = events.try_iter().collect();
                let finished = matches!(events.last(), Some(StreamEvent::Finished { .. }));
                assert!(
                    finished,
                    "conversation {idx} step {step}: {:?}",
                    events.last()
                );
                let conversation = &mut conversations[idx as usize];
                conversation.extend(REPLY.iter().map(|b| u32::from(*b)));
                conversation.extend(letters(1_000 + step * 10 + idx, RESULT_TOKENS));
            }
            self.computed() - before
        }

        fn computed(&self) -> u64 {
            self.worker
                .hal
                .stats()
                .map_or(0, |stats| stats.prefill_tokens_total)
        }
    }

    #[test]
    fn conversations_that_evict_each_other_do_not_recompute_their_prompts() {
        for count in [2, 4] {
            let dir = TempDir::new(&format!("turns-{count}"));
            let steps = 4;
            let per_step = [None, Some(dir.0.as_path())].map(|cache| {
                let mut engine = Engine::start(cache);
                let mut all = conversations(count);
                let _ = engine.step_all(&mut all, 0);
                let computed: u64 = (1..=steps).map(|s| engine.step_all(&mut all, s)).sum();
                computed / u64::from(steps * count)
            });
            let [without, with] = per_step;
            assert!(
                without > 8_000,
                "{count}: the pool was never full: {without}"
            );
            assert!(
                with < 1_200,
                "{count}: {with} tokens per step, {RESULT_TOKENS} are new"
            );
        }
    }

    #[test]
    fn a_restarted_server_continues_a_conversation_from_disk() {
        let dir = TempDir::new("restart");
        let mut all = conversations(2);
        let mut engine = Engine::start(Some(&dir.0));
        for step in 0..3 {
            let _ = engine.step_all(&mut all, step);
        }
        assert!(engine.worker.ssd_prefix_saves > 2);
        drop(engine);
        let mut engine = Engine::start(Some(&dir.0));
        let computed = engine.step_all(&mut all[..1], 3);
        assert!(computed < 4_000, "computed {computed} tokens");
        assert_eq!(engine.worker.ssd_prefix_hits, 1);
    }

    #[test]
    fn damaged_files_are_deleted_and_their_tokens_computed_again() {
        let dir = TempDir::new("damaged");
        let mut all = conversations(3);
        let mut engine = Engine::start(Some(&dir.0));
        for step in 0..6 {
            let _ = engine.step_all(&mut all, step);
            let files = dir.files();
            let victim = &files[step as usize * 7 % files.len()];
            if step % 2 == 0 {
                assert!(fs::write(victim, b"STUBKV01 cut short").is_ok());
            } else {
                assert!(fs::remove_file(victim).is_ok());
            }
        }
        assert!(engine.worker.ssd_prefix_hits > 0);
    }

    #[test]
    fn files_stay_private_and_within_the_limit() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new("limit");
        let mut all = conversations(3);
        let mut engine = Engine::start(Some(&dir.0));
        let max_bytes = 250_000;
        if let Some(cache) = engine.worker.prefix_cache.as_mut() {
            cache.max_bytes = max_bytes;
        }
        for step in 0..5 {
            let _ = engine.step_all(&mut all, step);
            assert!(dir.bytes() <= max_bytes, "{} bytes", dir.bytes());
        }
        assert!(engine.worker.ssd_prefix_saves > 5);
        for file in dir.files() {
            let mode = file.metadata().map_or(0, |meta| meta.permissions().mode());
            assert_eq!(mode & 0o777, 0o600);
        }
    }
}
