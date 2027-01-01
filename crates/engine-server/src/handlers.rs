use std::io;
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use engine_codec::openai::{
    AssistantOutput, AssistantToolCall, ChatCompletionDelta, ChatCompletionRequest, FinishReason,
    FunctionCallPayload, ResponsesRequest, SseChatChunkWriter, Usage,
    build_chat_completion_response, format_sse_delta, format_sse_done, format_sse_usage,
};
use engine_codec::responses_stream::ResponsesEncoder;
use engine_codec::stream_parser::StreamDelta;
use engine_core::types::RequestId;
use serde::Serialize;

use crate::CountGuard;
use crate::http::{
    DisconnectProbe, HttpRequest, SSE_HEADERS, close_gracefully, error_payload, read_http_request,
    write_empty_response, write_error_response, write_json_response, write_sse_bytes,
};
use crate::worker::{
    ResidencyStatus, SharedState, StatusSnapshot, StreamEvent, WorkerCommand,
    prepare_submit_request,
};

const DISCONNECT_POLL_MS: u64 = 25;
const SSE_BATCH_MAX: usize = 32;
const STATUS_TIMEOUT_SECS: u64 = 10;
/// Well below the 120 to 300 seconds of silence after which clients give a stream up.
const DEFAULT_KEEP_ALIVE_MS: u64 = 15_000;
/// An SSE comment. It is no event, so clients skip it, but its bytes restart their read timeout.
const KEEP_ALIVE: &[u8] = b": keep-alive\n\n";
/// Without a worker step for this long the engine counts as hung, and comments stop, so that the
/// client's own timeout applies. The longest normal step is a cold load of the weights, 10 to 30 s.
const DEFAULT_STEP_LIMIT_MS: u64 = 120_000;
const SHUTTING_DOWN: &str = "the server is shutting down";

#[derive(Serialize)]
struct HealthBody {
    status: &'static str,
}

#[derive(Serialize)]
struct ReadyBody {
    ready: bool,
    model: &'static str,
    ane_ready: bool,
    dflash_ready: bool,
    context_window: u32,
}

#[derive(Serialize)]
struct ModelEntry {
    id: &'static str,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
    context_window: u32,
    context_length: u32,
    max_model_len: u32,
}

#[derive(Serialize)]
struct ModelsListBody {
    object: &'static str,
    data: Vec<ModelEntry>,
}

pub(crate) fn handle_connection(
    mut stream: TcpStream,
    shared: &Arc<SharedState>,
    cmd_tx: &SyncSender<WorkerCommand>,
) {
    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(err) => {
            let _ = write_error_response(&mut stream, err.status, &err.message);
            close_gracefully(&stream, true);
            return;
        }
    };
    let _open = CountGuard::new(&shared.open_requests);
    if req.method == "OPTIONS" {
        let _ = write_empty_response(&mut stream, 204);
    } else {
        route_request(&mut stream, &req, shared, cmd_tx);
    }
    close_gracefully(&stream, false);
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn route_request(
    stream: &mut TcpStream,
    req: &HttpRequest,
    shared: &Arc<SharedState>,
    cmd_tx: &SyncSender<WorkerCommand>,
) {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let _ = write_json_response(stream, 200, &HealthBody { status: "ok" });
        }
        ("GET", "/ready") => handle_ready(stream, shared),
        ("GET", "/status") => handle_status(stream, shared, cmd_tx),
        ("GET", "/v1/models") => handle_models(stream, shared),
        ("POST", "/v1/chat/completions") => handle_chat_completions(stream, req, shared, cmd_tx),
        ("POST", "/v1/responses") => handle_responses(stream, req, shared, cmd_tx),
        (
            _,
            "/health"
            | "/ready"
            | "/status"
            | "/v1/models"
            | "/v1/chat/completions"
            | "/v1/responses",
        ) => {
            let _ = write_error_response(stream, 405, "method not allowed");
        }
        _ => {
            let _ = write_error_response(stream, 404, "not found");
        }
    }
}

fn handle_ready(stream: &mut TcpStream, shared: &Arc<SharedState>) {
    let ready = shared.ready.load(Ordering::Acquire);
    let body = ReadyBody {
        ready,
        model: "offline",
        ane_ready: ready && shared.ane_ready.load(Ordering::Acquire),
        dflash_ready: ready && shared.dflash_ready.load(Ordering::Acquire),
        context_window: shared.context_window.load(Ordering::Acquire),
    };
    let status = if ready { 200 } else { 503 };
    let _ = write_json_response(stream, status, &body);
}

fn handle_status(
    stream: &mut TcpStream,
    shared: &Arc<SharedState>,
    cmd_tx: &SyncSender<WorkerCommand>,
) {
    if !shared.ready.load(Ordering::Acquire) {
        let body = StatusSnapshot {
            ready: false,
            model: "offline".to_owned(),
            active_lanes: 0,
            queued_requests: 0,
            kv_pages_free: 0,
            kv_pages_total: 0,
            metal_allocated_bytes: 0,
            ane_calls: 0,
            ane_faults: 0,
            weights_loaded: false,
            prefill_tokens_total: 0,
            decode_tokens_total: 0,
            dflash_accepted_total: 0,
            prefix_hit_tokens_total: 0,
            prefix_prompt_tokens_total: 0,
            ssd_prefix_hits: 0,
            ssd_prefix_saves: 0,
            uptime_seconds: shared.uptime_seconds(),
            residency: ResidencyStatus::default(),
        };
        let _ = write_json_response(stream, 200, &body);
        return;
    }
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    if cmd_tx.send(WorkerCommand::Status { reply_tx }).is_err() {
        let _ = write_error_response(stream, 503, "worker unavailable");
        return;
    }
    match reply_rx.recv_timeout(Duration::from_secs(STATUS_TIMEOUT_SECS)) {
        Ok(snap) => {
            let _ = write_json_response(stream, 200, &snap);
        }
        Err(_) => {
            let _ = write_error_response(stream, 503, "status query timed out");
        }
    }
}

fn handle_models(stream: &mut TcpStream, shared: &Arc<SharedState>) {
    let ctx = shared.context_window.load(Ordering::Acquire);
    let body = ModelsListBody {
        object: "list",
        data: vec![ModelEntry {
            id: "offline",
            object: "model",
            created: shared.created_epoch_secs,
            owned_by: "nanocode",
            context_window: ctx,
            context_length: ctx,
            max_model_len: ctx,
        }],
    };
    let _ = write_json_response(stream, 200, &body);
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    shared: &Arc<SharedState>,
    cmd_tx: &SyncSender<WorkerCommand>,
) {
    if !shared.ready.load(Ordering::Acquire) {
        let _ = write_error_response(stream, 503, "model is still loading");
        return;
    }
    if !shared.residency_held.load(Ordering::Acquire) {
        let _ = cmd_tx.try_send(WorkerCommand::Prefetch);
    }
    let chat_req: ChatCompletionRequest = match serde_json::from_slice(&req.body) {
        Ok(parsed) => parsed,
        Err(err) => {
            let _ = write_error_response(stream, 400, &format!("invalid request json: {err}"));
            return;
        }
    };
    let model = if chat_req.model.is_empty() {
        "offline".to_owned()
    } else {
        chat_req.model.clone()
    };
    let Some(mut events) = submit_to_worker(stream, shared, &chat_req, cmd_tx) else {
        return;
    };
    let reply = ChatReply {
        id: shared.next_id("chatcmpl"),
        created: now_epoch_secs(),
        model,
        usage_chunk: chat_req.wants_usage_chunk(),
    };
    if chat_req.stream.unwrap_or(false) {
        // An error means the client is gone. Dropping the event source frees the lane.
        let _ = stream_chat_sse(stream, &mut events, &reply);
    } else {
        collect_chat_json(stream, &mut events, reply);
    }
}

fn handle_responses(
    stream: &mut TcpStream,
    req: &HttpRequest,
    shared: &Arc<SharedState>,
    cmd_tx: &SyncSender<WorkerCommand>,
) {
    if !shared.ready.load(Ordering::Acquire) {
        let _ = write_error_response(stream, 503, "model is still loading");
        return;
    }
    if !shared.residency_held.load(Ordering::Acquire) {
        let _ = cmd_tx.try_send(WorkerCommand::Prefetch);
    }
    let resp_req: ResponsesRequest = match serde_json::from_slice(&req.body) {
        Ok(parsed) => parsed,
        Err(err) => {
            let _ = write_error_response(stream, 400, &format!("invalid responses json: {err}"));
            return;
        }
    };
    let chat_req = match resp_req.to_chat_request() {
        Ok(converted) => converted,
        Err(err) => {
            let _ = write_error_response(stream, 400, &err.to_string());
            return;
        }
    };
    let Some(mut events) = submit_to_worker(stream, shared, &chat_req, cmd_tx) else {
        return;
    };
    let encoder = ResponsesEncoder::new(shared.next_id("resp"), now_epoch_secs(), chat_req.model);
    if resp_req.stream.unwrap_or(false) {
        let _ = stream_responses_sse(stream, &mut events, encoder);
    } else {
        collect_responses_json(stream, &mut events, encoder);
    }
}

fn submit_to_worker(
    stream: &mut TcpStream,
    shared: &Arc<SharedState>,
    chat_req: &ChatCompletionRequest,
    cmd_tx: &SyncSender<WorkerCommand>,
) -> Option<EventSource> {
    let prepared = match prepare_submit_request(shared, chat_req) {
        Ok(prepared) => prepared,
        Err(err) => {
            let payload = error_payload(err.status, err.code, &err.message);
            let _ = write_json_response(stream, err.status, &payload);
            return None;
        }
    };
    let (stream_tx, rx) = mpsc::channel();
    let submit = WorkerCommand::Submit {
        prepared: Box::new(prepared),
        stream_tx,
    };
    if cmd_tx.send(submit).is_err() {
        let _ = write_error_response(stream, 503, "hardware worker unavailable");
        return None;
    }
    match rx.recv() {
        Ok(StreamEvent::Accepted { request_id }) => Some(EventSource {
            rx,
            cmd_tx: cmd_tx.clone(),
            request_id,
            probe: DisconnectProbe::new(stream),
            keep_alive: Duration::from_millis(env_ms(
                "NC_OFFLINE_KEEP_ALIVE_MS",
                DEFAULT_KEEP_ALIVE_MS,
            )),
            step_limit_ms: env_ms("NC_OFFLINE_STEP_LIMIT_MS", DEFAULT_STEP_LIMIT_MS),
            accepted_ms: shared.uptime_ms(),
            shared: Arc::clone(shared),
            over: false,
        }),
        Ok(StreamEvent::Error { status, message }) => {
            let _ = write_error_response(stream, status, &message);
            None
        }
        Ok(StreamEvent::Delta(_) | StreamEvent::Finished { .. }) => {
            let _ = write_error_response(stream, 500, "unexpected worker response");
            None
        }
        // The worker stopped before it took the request.
        Err(_) => {
            let _ = write_error_response(stream, 503, SHUTTING_DOWN);
            None
        }
    }
}

/// A time in milliseconds that an environment variable can override.
fn env_ms(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

enum Event {
    /// Nothing happened for the keep-alive interval, but the worker makes progress: the request is
    /// queued, in prefill, or writing a tool call, which is only sent once it is complete.
    Quiet,
    Delta(StreamDelta),
    Finished(FinishReason, Usage),
    Error(u16, String),
    ClientGone,
}

/// The events of one running request. Dropping it before the end aborts the request, so that no
/// way out of a handler can leave a lane occupied.
struct EventSource {
    rx: Receiver<StreamEvent>,
    cmd_tx: SyncSender<WorkerCommand>,
    request_id: RequestId,
    probe: DisconnectProbe,
    keep_alive: Duration,
    step_limit_ms: u64,
    accepted_ms: u64,
    shared: Arc<SharedState>,
    over: bool,
}

impl EventSource {
    /// Steps for other requests count too. An idle worker makes none, so time starts at the
    /// acceptance of this request at the earliest.
    fn worker_progresses(&self) -> bool {
        let last = self.shared.last_step_ms.load(Ordering::Acquire);
        let now = self.shared.uptime_ms();
        now.saturating_sub(last.max(self.accepted_ms)) < self.step_limit_ms
    }

    fn next(&mut self, stream: &TcpStream) -> Event {
        let start = Instant::now();
        loop {
            // Checked before every event: a fast request may never leave the queue empty.
            if self.probe.is_closed(stream) {
                return Event::ClientGone;
            }
            match self
                .rx
                .recv_timeout(Duration::from_millis(DISCONNECT_POLL_MS))
            {
                Ok(StreamEvent::Delta(delta)) => return Event::Delta(delta),
                Ok(StreamEvent::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                }) => {
                    self.over = true;
                    let usage = Usage::new(prompt_tokens, completion_tokens);
                    return Event::Finished(finish_reason, usage);
                }
                Ok(StreamEvent::Error { status, message }) => {
                    self.over = true;
                    return Event::Error(status, message);
                }
                Err(RecvTimeoutError::Disconnected) => {
                    self.over = true;
                    return Event::Error(500, "the engine dropped the request".to_owned());
                }
                Err(RecvTimeoutError::Timeout)
                    if start.elapsed() >= self.keep_alive && self.worker_progresses() =>
                {
                    return Event::Quiet;
                }
                Ok(StreamEvent::Accepted { .. }) | Err(RecvTimeoutError::Timeout) => {}
            }
        }
    }

    /// Waits for the next event without delay, then drains any already-queued events so bursts
    /// (such as speculative multi-token steps) coalesce into one socket write.
    fn next_batch(&mut self, stream: &TcpStream, out: &mut Vec<Event>) {
        out.clear();
        let first = self.next(stream);
        let can_drain = matches!(first, Event::Delta(_));
        out.push(first);
        if !can_drain {
            return;
        }
        while out.len() < SSE_BATCH_MAX {
            match self.rx.try_recv() {
                Ok(StreamEvent::Delta(delta)) => out.push(Event::Delta(delta)),
                Ok(StreamEvent::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                }) => {
                    self.over = true;
                    let usage = Usage::new(prompt_tokens, completion_tokens);
                    out.push(Event::Finished(finish_reason, usage));
                    break;
                }
                Ok(StreamEvent::Error { status, message }) => {
                    self.over = true;
                    out.push(Event::Error(status, message));
                    break;
                }
                Ok(StreamEvent::Accepted { .. }) => {}
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.over = true;
                    out.push(Event::Error(
                        500,
                        "the engine dropped the request".to_owned(),
                    ));
                    break;
                }
            }
        }
    }
}

impl Drop for EventSource {
    fn drop(&mut self) {
        if !self.over {
            let _ = self.cmd_tx.send(WorkerCommand::Abort {
                request_id: self.request_id,
            });
        }
    }
}

struct ChatReply {
    id: String,
    created: u64,
    model: String,
    usage_chunk: bool,
}

impl ChatReply {
    fn chunk(
        &self,
        delta: ChatCompletionDelta,
        finish_reason: Option<FinishReason>,
        usage: Option<Usage>,
    ) -> io::Result<String> {
        format_sse_delta(
            &self.id,
            self.created,
            &self.model,
            delta,
            finish_reason,
            usage,
        )
        .map_err(io::Error::other)
    }
}

fn stream_chat_sse(
    stream: &mut TcpStream,
    events: &mut EventSource,
    reply: &ChatReply,
) -> io::Result<()> {
    let writer = SseChatChunkWriter::new(&reply.id, reply.created, &reply.model)
        .map_err(io::Error::other)?;
    let mut buf = Vec::with_capacity(1024);
    buf.extend_from_slice(SSE_HEADERS);
    writer.write_role_assistant(&mut buf);
    write_sse_bytes(stream, &buf)?;

    let mut batch = Vec::with_capacity(SSE_BATCH_MAX);
    let mut tool_idx: u32 = 0;
    loop {
        events.next_batch(stream, &mut batch);
        buf.clear();
        let mut terminal = false;
        for event in batch.drain(..) {
            match event {
                Event::Quiet => buf.extend_from_slice(KEEP_ALIVE),
                Event::Delta(delta) => {
                    writer
                        .write_stream_delta(&mut buf, &mut tool_idx, &delta)
                        .map_err(io::Error::other)?;
                }
                Event::Finished(reason, usage) => {
                    let delta = ChatCompletionDelta::default();
                    if reply.usage_chunk {
                        buf.extend_from_slice(reply.chunk(delta, Some(reason), None)?.as_bytes());
                        let frame = format_sse_usage(&reply.id, reply.created, &reply.model, usage)
                            .map_err(io::Error::other)?;
                        buf.extend_from_slice(frame.as_bytes());
                    } else {
                        buf.extend_from_slice(
                            reply.chunk(delta, Some(reason), Some(usage))?.as_bytes(),
                        );
                    }
                    buf.extend_from_slice(format_sse_done().as_bytes());
                    terminal = true;
                }
                Event::Error(status, message) => {
                    // The 200 is already sent. Without this event a failure would look like the end.
                    let payload = error_payload(status, None, &message);
                    buf.extend_from_slice(format!("data: {payload}\n\n").as_bytes());
                    buf.extend_from_slice(format_sse_done().as_bytes());
                    terminal = true;
                }
                Event::ClientGone => return Ok(()),
            }
        }
        write_sse_bytes(stream, &buf)?;
        if terminal {
            return Ok(());
        }
    }
}

fn collect_chat_json(stream: &mut TcpStream, events: &mut EventSource, reply: ChatReply) {
    let mut acc = OutputAccumulator::default();
    loop {
        match events.next(stream) {
            Event::Quiet => {}
            Event::Delta(delta) => acc.push_delta(delta),
            Event::Finished(reason, usage) => {
                let output = acc.into_output(reason, usage);
                let resp =
                    build_chat_completion_response(reply.id, reply.created, reply.model, output);
                let _ = write_json_response(stream, 200, &resp);
                return;
            }
            Event::Error(status, message) => {
                let _ = write_error_response(stream, status, &message);
                return;
            }
            Event::ClientGone => return,
        }
    }
}

fn stream_responses_sse(
    stream: &mut TcpStream,
    events: &mut EventSource,
    mut encoder: ResponsesEncoder,
) -> io::Result<()> {
    let mut buf = Vec::with_capacity(1024);
    buf.extend_from_slice(SSE_HEADERS);
    buf.extend_from_slice(encoder.start().map_err(io::Error::other)?.as_bytes());
    write_sse_bytes(stream, &buf)?;

    let mut batch = Vec::with_capacity(SSE_BATCH_MAX);
    loop {
        events.next_batch(stream, &mut batch);
        buf.clear();
        for event in batch.drain(..) {
            match event {
                Event::Quiet => buf.extend_from_slice(KEEP_ALIVE),
                Event::Delta(delta) => {
                    let frames = encoder.push(&delta).map_err(io::Error::other)?;
                    buf.extend_from_slice(frames.as_bytes());
                }
                Event::Finished(reason, usage) => {
                    let (frames, _) = encoder.finish(reason, &usage).map_err(io::Error::other)?;
                    buf.extend_from_slice(frames.as_bytes());
                    return write_sse_bytes(stream, &buf);
                }
                Event::Error(_, message) => {
                    let frames = encoder.fail(&message).map_err(io::Error::other)?;
                    buf.extend_from_slice(frames.as_bytes());
                    return write_sse_bytes(stream, &buf);
                }
                Event::ClientGone => return Ok(()),
            }
        }
        write_sse_bytes(stream, &buf)?;
    }
}

fn collect_responses_json(
    stream: &mut TcpStream,
    events: &mut EventSource,
    mut encoder: ResponsesEncoder,
) {
    let result = loop {
        match events.next(stream) {
            Event::Quiet => {}
            Event::Delta(delta) => {
                if let Err(err) = encoder.push(&delta) {
                    break Err((500, err.to_string()));
                }
            }
            Event::Finished(reason, usage) => {
                break encoder
                    .finish(reason, &usage)
                    .map(|(_, response)| response)
                    .map_err(|err| (500, err.to_string()));
            }
            Event::Error(status, message) => break Err((status, message)),
            Event::ClientGone => return,
        }
    };
    let _ = match result {
        Ok(response) => write_json_response(stream, 200, &response),
        Err((status, message)) => write_error_response(stream, status, &message),
    };
}

#[derive(Default)]
struct OutputAccumulator {
    reasoning: String,
    content: String,
    tool_calls: Vec<AssistantToolCall>,
}

impl OutputAccumulator {
    fn push_delta(&mut self, delta: StreamDelta) {
        match delta {
            StreamDelta::Reasoning(text) => self.reasoning.push_str(&text),
            StreamDelta::Content(text) => self.content.push_str(&text),
            StreamDelta::ToolCall {
                id,
                name,
                arguments_json,
            } => {
                self.tool_calls.push(AssistantToolCall {
                    id,
                    call_type: "function".to_owned(),
                    function: FunctionCallPayload {
                        name,
                        arguments: arguments_json,
                    },
                });
            }
        }
    }

    fn into_output(self, finish_reason: FinishReason, usage: Usage) -> AssistantOutput {
        let reasoning_content = if self.reasoning.is_empty() {
            None
        } else {
            Some(self.reasoning)
        };
        let content = if self.content.is_empty() && !self.tool_calls.is_empty() {
            None
        } else {
            Some(self.content)
        };
        AssistantOutput {
            reasoning_content,
            content,
            tool_calls: self.tool_calls,
            finish_reason,
            usage,
        }
    }
}
