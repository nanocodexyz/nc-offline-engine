use std::collections::BTreeMap;
use std::fs::{self, File};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use engine_codec::chat_template::{
    ReasoningEffort, TemplateOptions, encode_chat_prompt_with_hints,
};
use engine_codec::gguf_vocab::{GgufVocab, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL};
use engine_codec::openai::{ChatCompletionRequest, FinishReason as CodecFinishReason};
use engine_codec::stop::StopMatcher;
use engine_codec::stream_parser::{StreamDelta, StreamParser};
use engine_codec::tokenizer::{StreamingDecoder, Tokenizer, build_gpt2_tables};
use engine_codec::tool_args::ToolSchemas;
use engine_core::CanaryFlags;
use engine_core::ane_policy::AnePolicyConfig;
use engine_core::scheduler::{
    DecodeBatchPlan, DecodeBatchResult, DecodeLanePlan, DecodeLaneResult, HalOp,
    MIN_SSD_PREFIX_TOKENS, PrefillPlan, PrefillResult, RequestEvent, Scheduler, SchedulerAction,
    SubmitRequest,
};
use engine_core::speculator::DraftStrategy;
use engine_core::types::{
    EngineConfig, FNV1A_OFFSET_BASIS, FinishReason as CoreFinishReason, KV_PAGE_TOKENS,
    MAX_DRAFT_TOKENS, RequestId, SamplingParams, fnv1a_u32_slice,
};
use serde::Serialize;

use crate::cli::{ResolvedModelPaths, ServerConfig};
use crate::hal_ffi::{
    DecodeLaneArgs, HalHandle, HalInitConfig, PrefillArgs, Q4_MAX_SPEC_TOKENS, Q4ModelInfo,
    shutdown_requested,
};

const IDLE_POLL_MS: u64 = 25;
const PREFILL_CHUNK_TOKENS: u32 = 1024;
const DEFAULT_ANE_MIN_TOKENS: u32 = 64;
const MIN_SSD_PREFIX_PAGES: u32 = MIN_SSD_PREFIX_TOKENS / KV_PAGE_TOKENS;
const SSD_PREFIX_MAX_FILES: usize = 20;

pub(crate) struct SharedState {
    pub ready: AtomicBool,
    pub load_failed: AtomicBool,
    pub ane_ready: AtomicBool,
    pub dflash_ready: AtomicBool,
    pub context_window: AtomicU32,
    pub request_seq: AtomicU64,
    /// Requests whose response has not been written completely.
    pub open_requests: Arc<AtomicU32>,
    pub tokenizer: OnceLock<Arc<Tokenizer>>,
    pub stop_tokens: OnceLock<Vec<u32>>,
    pub started_at: Instant,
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
            context_window: AtomicU32::new(initial_context_window),
            request_seq: AtomicU64::new(1),
            open_requests: Arc::new(AtomicU32::new(0)),
            tokenizer: OnceLock::new(),
            stop_tokens: OnceLock::new(),
            started_at: Instant::now(),
            created_epoch_secs,
        }
    }

    pub(crate) fn uptime_seconds(&self) -> u64 {
        self.started_at.elapsed().as_secs()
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
    let encoded = encode_chat_prompt_with_hints(&tokenizer, &req.messages, tools, opts)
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
    pub uptime_seconds: u64,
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

struct StopFilter {
    eos: u32,
    pad: u32,
    im_start: Option<u32>,
    im_end: Option<u32>,
    endoftext: Option<u32>,
}

impl StopFilter {
    fn new(tokenizer: &Tokenizer, info: &Q4ModelInfo) -> Self {
        Self {
            eos: info.eos_token_id,
            pad: info.pad_token_id,
            im_start: tokenizer.special_token_id("<|im_start|>"),
            im_end: tokenizer.special_token_id("<|im_end|>"),
            endoftext: tokenizer.special_token_id("<|endoftext|>"),
        }
    }

    fn is_filtered(&self, token_id: u32) -> bool {
        token_id == self.eos
            || token_id == self.pad
            || self.im_start == Some(token_id)
            || self.im_end == Some(token_id)
            || self.endoftext == Some(token_id)
    }

    fn stop_tokens(&self, tokenizer_eos: u32) -> Vec<u32> {
        let mut stops = vec![self.eos];
        for cand in [Some(tokenizer_eos), self.im_end, self.endoftext]
            .into_iter()
            .flatten()
        {
            if !stops.contains(&cand) {
                stops.push(cand);
            }
        }
        stops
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
    prev_lcp_tok: u32,
    prev_full_lcp_tok: u32,
    diff_snippet: String,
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
    content_chars: u32,
    tool_calls: u32,
    emitted_ids: Vec<u32>,
    prompt_ids: Vec<u32>,
}

struct ActiveStream {
    tx: Sender<StreamEvent>,
    decoder: StreamingDecoder,
    parser: StreamParser,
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
    prefix_cache_dir: Option<PathBuf>,
    model_tag: String,
    ssd_index: BTreeMap<(u32, u64), PathBuf>,
    ssd_prefix_hits: u64,
    started_at: Instant,
    last_prompt_tokens: Vec<u32>,
    last_full_tokens: Vec<u32>,
}

pub(crate) fn run_worker_thread(
    cfg: &ServerConfig,
    paths: &ResolvedModelPaths,
    shared: &Arc<SharedState>,
    cmd_rx: &Receiver<WorkerCommand>,
) -> Result<(), String> {
    let mut worker = HardwareWorker::init(cfg, paths, Arc::clone(shared))?;
    let _ = shared.tokenizer.set(Arc::clone(&worker.tokenizer));
    let _ = shared.stop_tokens.set(
        worker
            .stop_filter
            .stop_tokens(worker.tokenizer.eos_token_id()),
    );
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
    worker.warm_metal_tables();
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
            max_kv_pages: cfg.max_kv_pages,
            max_state_slots,
            enable_ane: cfg.ane_enabled,
            ane_min_tokens: DEFAULT_ANE_MIN_TOKENS,
            enable_dflash: cfg.dflash_enabled,
            enable_fp16_ane: false,
            metal_budget_bytes: cfg.metal_budget_bytes(),
        };
        let hal = HalHandle::create(&hal_cfg)?;
        let info = hal.info();
        let tokenizer = Arc::new(load_tokenizer(paths)?);
        let stop_filter = StopFilter::new(&tokenizer, &info);
        let dflash_ready = cfg.dflash_enabled && info.dflash_ready != 0;
        let kv_context = cfg.max_kv_pages.saturating_mul(KV_PAGE_TOKENS);
        let context_window = if info.max_context > 0 {
            kv_context.min(info.max_context)
        } else {
            kv_context
        };
        let model_tag = build_model_tag(paths, dflash_ready);
        let (prefix_cache_dir, ssd_index) =
            init_ssd_prefix_cache(cfg.prefix_cache_dir.as_deref(), &model_tag);

        let engine_cfg = build_engine_config(cfg, &info, max_state_slots);
        let ane_cfg = AnePolicyConfig {
            enabled: cfg.ane_enabled && info.ane_ready != 0,
            ane_min_tokens: DEFAULT_ANE_MIN_TOKENS,
            ..AnePolicyConfig::default()
        };
        let started_at = Instant::now();
        let scheduler = Scheduler::new(engine_cfg, ane_cfg, dflash_ready, CanaryFlags::none(), 0)
            .map_err(|e| format!("scheduler init failed: {e}"))?;

        Ok(Self {
            hal,
            scheduler,
            tokenizer,
            stop_filter,
            shared,
            active: BTreeMap::new(),
            dflash_ready,
            context_window,
            prefix_cache_dir,
            model_tag,
            ssd_index,
            ssd_prefix_hits: 0,
            started_at,
            last_prompt_tokens: Vec::new(),
            last_full_tokens: Vec::new(),
        })
    }

    fn warm_metal_tables(&mut self) {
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
            let now = self.now_ms();
            let action = self.scheduler.next_action(now);
            match action {
                SchedulerAction::Idle => {
                    if self.wait_for_command(cmd_rx) {
                        break;
                    }
                }
                SchedulerAction::ReleaseWeights => self.handle_release_weights(),
                SchedulerAction::RestoreWeights => self.handle_restore_weights(),
                SchedulerAction::CopyStateSlot { src_slot, dst_slot } => {
                    let _ = self.hal.copy_slot(src_slot.0, dst_slot.0);
                }
                SchedulerAction::RunPrefill(plan) => self.handle_prefill(&plan),
                SchedulerAction::RunDecodeBatch(batch) => self.handle_decode_batch(&batch),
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
        let prompt_len = u32::try_from(submit.prompt_tokens.len()).unwrap_or(u32::MAX);
        let hints = submit.prefix_hints.clone();
        let prompt_ids = submit.prompt_tokens.clone();
        let prev_lcp = longest_common_prefix(&self.last_prompt_tokens, &prompt_ids);
        let prev_full_lcp = longest_common_prefix(&self.last_full_tokens, &prompt_ids);
        let diff_snippet =
            format_diff_snippet(&self.tokenizer, &prompt_ids, prev_lcp, prev_full_lcp);
        let now = self.now_ms();
        let ram_hit_before = self
            .scheduler
            .find_ram_prefix_match_len(&submit.prompt_tokens);
        let (ssd_hit_tok, ssd_load_ms) = self.try_hydrate_ssd_prefix(&submit.prompt_tokens, now);
        let ram_hit_tok = if ssd_hit_tok > 0 { 0 } else { ram_hit_before };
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
            ram_hit_tok,
            ssd_hit_tok,
            ssd_load_ms,
            ssd_save_ms: 0,
            prev_lcp_tok: u32::try_from(prev_lcp).unwrap_or(u32::MAX),
            prev_full_lcp_tok: u32::try_from(prev_full_lcp).unwrap_or(u32::MAX),
            diff_snippet,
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
            content_chars: 0,
            tool_calls: 0,
            emitted_ids: Vec::new(),
            prompt_ids,
        };
        let stream = ActiveStream {
            tx,
            decoder: StreamingDecoder::new(false),
            parser: StreamParser::with_tools(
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
    }

    fn try_hydrate_ssd_prefix(&mut self, prompt_tokens: &[u32], now_ms: u64) -> (u32, u64) {
        let min_tokens = usize::try_from(MIN_SSD_PREFIX_TOKENS).unwrap_or(256);
        if self.prefix_cache_dir.is_none()
            || self.ssd_index.is_empty()
            || prompt_tokens.len() < min_tokens
        {
            return (0, 0);
        }
        if self.scheduler.find_ram_prefix_match_len(prompt_tokens) >= MIN_SSD_PREFIX_TOKENS {
            return (0, 0);
        }
        let Some((n_pages, hash, path)) = find_longest_ssd_match(&self.ssd_index, prompt_tokens)
        else {
            return (0, 0);
        };
        let prefix_len_u32 = n_pages.saturating_mul(KV_PAGE_TOKENS);
        let prefix_len = usize::try_from(prefix_len_u32).unwrap_or(0);
        let Some((slot_id, kv_pages)) = self
            .scheduler
            .prepare_ssd_prefix_hydrate(&prompt_tokens[..prefix_len], now_ms)
        else {
            return (0, 0);
        };
        let page_ids: Vec<u32> = kv_pages.iter().map(|p| p.0).collect();
        let t0 = Instant::now();
        if self
            .hal
            .load_prefix_cache(slot_id.0, &page_ids, &path)
            .is_ok()
        {
            let load_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
            self.scheduler.commit_ssd_prefix_hydrate(
                &prompt_tokens[..prefix_len],
                slot_id,
                &kv_pages,
                now_ms,
            );
            self.ssd_prefix_hits = self.ssd_prefix_hits.saturating_add(1);
            touch_file_mtime(&path);
            (prefix_len_u32, load_ms)
        } else {
            self.scheduler.abort_ssd_prefix_hydrate(slot_id, &kv_pages);
            let _ = self.ssd_index.remove(&(n_pages, hash));
            let _ = fs::remove_file(&path);
            (0, 0)
        }
    }

    fn maybe_persist_ssd_checkpoint(&mut self) {
        let Some(save) = self.scheduler.take_pending_ssd_save() else {
            return;
        };
        let is_reusable_hint = self
            .active
            .values()
            .any(|s| s.trace.hints.contains(&save.token_len));
        if !is_reusable_hint {
            return;
        }
        let Some(dir) = self.prefix_cache_dir.clone() else {
            return;
        };
        let n_pages = save.token_len / KV_PAGE_TOKENS;
        if n_pages < MIN_SSD_PREFIX_PAGES
            || self.ssd_index.contains_key(&(n_pages, save.prefix_hash))
        {
            return;
        }
        let final_path = dir.join(format!(
            "{}_{:016x}_{n_pages}.q4kv",
            self.model_tag, save.prefix_hash
        ));
        let tmp_path = dir.join(format!(
            ".{}_{:016x}_{n_pages}.q4kv.tmp",
            self.model_tag, save.prefix_hash
        ));
        let page_ids: Vec<u32> = save.kv_pages.iter().map(|p| p.0).collect();
        if self
            .hal
            .save_prefix_cache(save.slot_id.0, &page_ids, &tmp_path)
            .is_err()
        {
            let _ = fs::remove_file(&tmp_path);
            return;
        }
        if tmp_path.is_file() && fs::rename(&tmp_path, &final_path).is_err() {
            let _ = fs::remove_file(&tmp_path);
            return;
        }
        let _ = self
            .ssd_index
            .insert((n_pages, save.prefix_hash), final_path);
        self.enforce_ssd_lru_cap(&dir);
    }

    fn enforce_ssd_lru_cap(&mut self, dir: &Path) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        let mut files: Vec<(SystemTime, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file()
                && path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e == "q4kv")
            {
                let mtime = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(UNIX_EPOCH);
                files.push((mtime, path));
            }
        }
        if files.len() <= SSD_PREFIX_MAX_FILES {
            return;
        }
        files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let remove_count = files.len().saturating_sub(SSD_PREFIX_MAX_FILES);
        for (_, victim) in files.into_iter().take(remove_count) {
            let _ = fs::remove_file(&victim);
            self.ssd_index.retain(|_, path| path != &victim);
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
            let _ = self.scheduler.apply_weights_released(self.now_ms());
        }
    }

    fn handle_restore_weights(&mut self) {
        if self.hal.restore_weights().is_ok() {
            let _ = self.scheduler.apply_weights_restored(self.now_ms());
        }
    }

    fn handle_prefill(&mut self, plan: &PrefillPlan) {
        let page_ids: Vec<u32> = plan.kv_pages.iter().map(|p| p.0).collect();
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
        };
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

        let now = self.now_ms();
        match self.hal.decode_batch(&lane_args) {
            Ok(out) => {
                let mut results = Vec::with_capacity(batch.lanes.len());
                for (idx, (plan, prep)) in batch.lanes.iter().zip(prepared.iter()).enumerate() {
                    let lane_out = out.lanes[idx];
                    let draft_len = u32::try_from(prep.tokens.len().saturating_sub(1))
                        .unwrap_or(0)
                        .min(MAX_DRAFT_TOKENS);
                    let accepted_count = lane_out.accepted_count.min(draft_len);
                    let max_emit = accepted_count
                        .saturating_add(1)
                        .min(u32::try_from(Q4_MAX_SPEC_TOKENS).unwrap_or(9));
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
        for plan in lanes {
            let mut tokens = Vec::with_capacity(Q4_MAX_SPEC_TOKENS);
            tokens.push(plan.anchor_token);
            let max_draft = usize::try_from(plan.draft_horizon.min(MAX_DRAFT_TOKENS)).unwrap_or(0);
            let allow_spec = lanes.len() == 1;
            match plan.draft_strategy {
                DraftStrategy::Pld if allow_spec => {
                    let take = plan.draft_tokens.len().min(max_draft);
                    tokens.extend_from_slice(&plan.draft_tokens[..take]);
                }
                DraftStrategy::None | DraftStrategy::Pld => {}
                DraftStrategy::DFlash2 { horizon } => {
                    if allow_spec && self.dflash_ready && plan.draft_horizon > 0 {
                        let effective = plan.draft_horizon.min(horizon);
                        let block_size = effective.saturating_add(1).clamp(2, 8);
                        if let Ok(draft) = self.hal.dflash_draft(
                            plan.slot_id.0,
                            plan.anchor_token,
                            plan.pos,
                            block_size,
                        ) {
                            let take = draft.len().min(max_draft);
                            tokens.extend_from_slice(&draft[..take]);
                        }
                    }
                }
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
            let piece = stream.decoder.push_token(&self.tokenizer, token);
            if piece.is_empty() {
                return;
            }
            let deltas = stream.parser.push(&piece);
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
            self.record_and_log_trace(request_id, &stream, stream.completion_tokens, "early_stop");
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
        let truncated = core_reason == CoreFinishReason::Length;
        let tail_text = stream.decoder.finish();
        let mut deltas = stream.parser.push(&tail_text);
        deltas.extend(stream.parser.finish_with(truncated));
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
        self.record_and_log_trace(request_id, &stream, generated_tokens, label);
    }

    fn record_and_log_trace(
        &mut self,
        request_id: RequestId,
        stream: &ActiveStream,
        gen_tok: u32,
        finish: &str,
    ) {
        let t = &stream.trace;
        let entry = build_trace_json(request_id, stream.prompt_tokens, t, gen_tok, finish);
        let _ = writeln!(std::io::stderr(), "{entry}");
        self.last_prompt_tokens.clone_from(&t.prompt_ids);
        self.last_full_tokens.clear();
        self.last_full_tokens.extend_from_slice(&t.prompt_ids);
        self.last_full_tokens.extend_from_slice(&t.emitted_ids);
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
            uptime_seconds: self.shared.uptime_seconds(),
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
    let kv_page_bytes = (info.kv_pool_bytes / u64::from(cfg.max_kv_pages.max(1))).max(1);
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
    };
    Tokenizer::from_vocab(vocab).map_err(|e| format!("stub tokenizer init failed: {e}"))
}

fn build_model_tag(paths: &ResolvedModelPaths, dflash_ready: bool) -> String {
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
    format!("{sanitized}-df{df}")
}

fn init_ssd_prefix_cache(
    dir_opt: Option<&Path>,
    model_tag: &str,
) -> (Option<PathBuf>, BTreeMap<(u32, u64), PathBuf>) {
    let Some(dir) = dir_opt else {
        return (None, BTreeMap::new());
    };
    if fs::create_dir_all(dir).is_err() {
        return (None, BTreeMap::new());
    }
    let mut index = BTreeMap::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return (Some(dir.to_path_buf()), index);
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if let Some((n_pages, hash)) = parse_ssd_cache_filename(name, model_tag) {
            let _ = index.insert((n_pages, hash), path);
        }
    }
    (Some(dir.to_path_buf()), index)
}

fn parse_ssd_cache_filename(name: &str, model_tag: &str) -> Option<(u32, u64)> {
    let stem = name.strip_suffix(".q4kv")?;
    let rest = stem.strip_prefix(model_tag)?.strip_prefix('_')?;
    let (hash_hex, n_pages_str) = rest.split_once('_')?;
    if hash_hex.is_empty() || n_pages_str.is_empty() {
        return None;
    }
    let hash = u64::from_str_radix(hash_hex, 16).ok()?;
    let n_pages = n_pages_str.parse::<u32>().ok()?;
    if n_pages < MIN_SSD_PREFIX_PAGES {
        return None;
    }
    Some((n_pages, hash))
}

fn find_longest_ssd_match(
    index: &BTreeMap<(u32, u64), PathBuf>,
    prompt_tokens: &[u32],
) -> Option<(u32, u64, PathBuf)> {
    let usable_len = prompt_tokens.len().saturating_sub(1);
    let page_tokens = usize::try_from(KV_PAGE_TOKENS).unwrap_or(32);
    let mut hash = FNV1A_OFFSET_BASIS;
    let mut best: Option<(u32, u64, PathBuf)> = None;
    for (page_idx, chunk) in prompt_tokens[..usable_len]
        .chunks_exact(page_tokens)
        .enumerate()
    {
        hash = fnv1a_u32_slice(hash, chunk);
        let n_pages = u32::try_from(page_idx.saturating_add(1)).unwrap_or(u32::MAX);
        if n_pages < MIN_SSD_PREFIX_PAGES {
            continue;
        }
        if let Some(path) = index.get(&(n_pages, hash)) {
            best = Some((n_pages, hash, path.clone()));
        }
    }
    best
}

fn touch_file_mtime(path: &Path) {
    if let Ok(file) = File::options().write(true).open(path) {
        let _ = file.set_modified(SystemTime::now());
    }
}

fn build_trace_json(
    request_id: RequestId,
    prompt_tokens: u32,
    t: &RequestTrace,
    gen_tok: u32,
    finish: &str,
) -> serde_json::Value {
    let total_ms = u64::try_from(t.submitted_at.elapsed().as_millis()).unwrap_or(u64::MAX);
    let ttft_ms = t.first_token_at.map_or(total_ms, |ft| {
        u64::try_from(ft.duration_since(t.submitted_at).as_millis()).unwrap_or(0)
    });
    let tt_vis_ms = t.first_visible_at.map_or(total_ms, |fv| {
        u64::try_from(fv.duration_since(t.submitted_at).as_millis()).unwrap_or(0)
    });
    let decode_ms = total_ms.saturating_sub(ttft_ms);
    let decode_tok_s = rate_tok_s(gen_tok.saturating_sub(1), decode_ms);
    let pf_tok_s = rate_tok_s(t.prefill_tok, t.prefill_wall_ms);
    serde_json::json!({
        "event": "req_done", "req_id": request_id.0, "n_msgs": t.meta.n_msgs,
        "n_tools": t.meta.n_tools, "effort": t.meta.effort, "temp": t.meta.temperature,
        "max_tok": t.meta.max_tokens, "prompt_tok": prompt_tokens, "ram_hit": t.ram_hit_tok,
        "ssd_hit": t.ssd_hit_tok, "prev_lcp": t.prev_lcp_tok, "prev_full_lcp": t.prev_full_lcp_tok,
        "hints": t.hints, "suffix_pre": t.prefill_tok, "pre_chunks": t.prefill_chunks,
        "tok_ms": t.meta.tokenize_ms, "ssd_load_ms": t.ssd_load_ms, "ssd_save_ms": t.ssd_save_ms,
        "pre_ms": t.prefill_wall_ms, "pre_gpu_ms": t.prefill_gpu_us / 1000,
        "pre_tok_s": pf_tok_s, "ttft_ms": ttft_ms, "tt_vis_ms": tt_vis_ms,
        "decode_ms": decode_ms, "total_ms": total_ms, "gen_tok": gen_tok,
        "decode_tok_s": decode_tok_s, "dec_steps": t.decode_steps, "max_batch": t.max_batch,
        "df_steps": t.dflash_steps, "df_drafted": t.dflash_drafted, "df_acc": t.dflash_acc,
        "pld_steps": t.pld_steps, "pld_acc": t.pld_acc, "think_ch": t.think_chars,
        "content_ch": t.content_chars, "tools_out": t.tool_calls, "finish": finish,
        "diff_at": t.diff_snippet,
    })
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
