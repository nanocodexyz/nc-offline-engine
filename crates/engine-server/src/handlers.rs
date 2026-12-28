use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::time::Duration;

use engine_codec::openai::{
    AssistantOutput, AssistantToolCall, ChatCompletionDelta, ChatCompletionRequest, FinishReason,
    FunctionCallPayload, ResponsesRequest, Usage, build_chat_completion_response,
    build_responses_response, format_responses_completed_event, format_responses_sse_event,
    format_responses_stream_delta, format_sse_delta, format_sse_done, format_sse_from_stream_delta,
};
use engine_codec::stream_parser::StreamDelta;
use engine_core::types::RequestId;
use serde::Serialize;
use serde_json::json;

use crate::http::{
    HttpRequest, is_peer_closed, make_disconnect_probe, read_http_request, write_empty_response,
    write_error_response, write_json_response, write_sse_frame, write_sse_headers,
};
use crate::worker::{
    SharedState, StatusSnapshot, StreamEvent, WorkerCommand, prepare_submit_request,
};

const STREAM_CHANNEL_CAP: usize = 512;
const DISCONNECT_POLL_MS: u64 = 25;
const STATUS_TIMEOUT_SECS: u64 = 10;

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
            return;
        }
    };
    if req.method == "OPTIONS" {
        let _ = write_empty_response(&mut stream, 204);
        return;
    }
    route_request(&mut stream, &req, shared, cmd_tx);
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
            uptime_seconds: shared.uptime_seconds(),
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
    let chat_req: ChatCompletionRequest = match serde_json::from_slice(&req.body) {
        Ok(parsed) => parsed,
        Err(err) => {
            let _ = write_error_response(stream, 400, &format!("invalid request json: {err}"));
            return;
        }
    };
    let streaming = chat_req.stream.unwrap_or(false);
    let model = if chat_req.model.is_empty() {
        "offline".to_owned()
    } else {
        chat_req.model.clone()
    };
    let Some((req_id, rx)) = submit_to_worker(stream, shared, &chat_req, cmd_tx) else {
        return;
    };
    let completion_id = shared.next_id("chatcmpl");
    let created = shared.created_epoch_secs;
    if streaming {
        stream_chat_sse(stream, &rx, cmd_tx, req_id, &completion_id, created, &model);
    } else {
        collect_chat_json(stream, &rx, cmd_tx, req_id, completion_id, created, model);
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
    let resp_req: ResponsesRequest = match serde_json::from_slice(&req.body) {
        Ok(parsed) => parsed,
        Err(err) => {
            let _ = write_error_response(stream, 400, &format!("invalid responses json: {err}"));
            return;
        }
    };
    let streaming = resp_req.stream.unwrap_or(false);
    let chat_req = match resp_req.to_chat_request() {
        Ok(converted) => converted,
        Err(err) => {
            let _ = write_error_response(stream, 400, &err.to_string());
            return;
        }
    };
    let model = chat_req.model.clone();
    let Some((req_id, rx)) = submit_to_worker(stream, shared, &chat_req, cmd_tx) else {
        return;
    };
    let response_id = shared.next_id("resp");
    let created = shared.created_epoch_secs;
    if streaming {
        stream_responses_sse(stream, &rx, cmd_tx, req_id, &response_id, created, &model);
    } else {
        collect_responses_json(stream, &rx, cmd_tx, req_id, response_id, created, model);
    }
}

fn submit_to_worker(
    stream: &mut TcpStream,
    shared: &Arc<SharedState>,
    chat_req: &ChatCompletionRequest,
    cmd_tx: &SyncSender<WorkerCommand>,
) -> Option<(RequestId, Receiver<StreamEvent>)> {
    let prepared = match prepare_submit_request(shared, chat_req) {
        Ok(prepared) => prepared,
        Err((status, message)) => {
            let _ = write_error_response(stream, status, &message);
            return None;
        }
    };
    let (stream_tx, stream_rx) = mpsc::sync_channel(STREAM_CHANNEL_CAP);
    if cmd_tx
        .send(WorkerCommand::Submit {
            submit: Box::new(prepared.submit),
            thinking: prepared.thinking,
            stop_sequences: prepared.stop_sequences,
            meta: prepared.meta,
            stream_tx,
        })
        .is_err()
    {
        let _ = write_error_response(stream, 503, "hardware worker unavailable");
        return None;
    }
    match stream_rx.recv() {
        Ok(StreamEvent::Accepted { request_id }) => Some((request_id, stream_rx)),
        Ok(StreamEvent::Error { status, message }) => {
            let _ = write_error_response(stream, status, &message);
            None
        }
        _ => {
            let _ = write_error_response(stream, 500, "unexpected worker response");
            None
        }
    }
}

fn send_abort(cmd_tx: &SyncSender<WorkerCommand>, request_id: RequestId) {
    let _ = cmd_tx.send(WorkerCommand::Abort { request_id });
}

fn start_chat_sse(stream: &mut TcpStream, completion_id: &str, created: u64, model: &str) -> bool {
    if write_sse_headers(stream).is_err() {
        return false;
    }
    let role_delta = ChatCompletionDelta {
        role: Some("assistant".to_owned()),
        ..ChatCompletionDelta::default()
    };
    if let Ok(frame) = format_sse_delta(completion_id, created, model, role_delta, None, None) {
        return write_sse_frame(stream, &frame).is_ok();
    }
    true
}

fn finish_chat_sse(
    stream: &mut TcpStream,
    completion_id: &str,
    created: u64,
    model: &str,
    finish_reason: FinishReason,
    usage: Usage,
) {
    if let Ok(frame) = format_sse_delta(
        completion_id,
        created,
        model,
        ChatCompletionDelta::default(),
        Some(finish_reason),
        Some(usage),
    ) {
        let _ = write_sse_frame(stream, &frame);
    }
    let _ = write_sse_frame(stream, format_sse_done());
}

fn stream_chat_sse(
    stream: &mut TcpStream,
    rx: &Receiver<StreamEvent>,
    cmd_tx: &SyncSender<WorkerCommand>,
    req_id: RequestId,
    completion_id: &str,
    created: u64,
    model: &str,
) {
    let probe = make_disconnect_probe(stream);
    if !start_chat_sse(stream, completion_id, created, model) {
        send_abort(cmd_tx, req_id);
        return;
    }
    let mut tool_idx: u32 = 0;
    loop {
        match rx.recv_timeout(Duration::from_millis(DISCONNECT_POLL_MS)) {
            Ok(StreamEvent::Delta(delta)) => {
                let frame = format_sse_from_stream_delta(
                    completion_id,
                    created,
                    model,
                    &mut tool_idx,
                    &delta,
                );
                if let Ok(f) = frame
                    && write_sse_frame(stream, &f).is_err()
                {
                    send_abort(cmd_tx, req_id);
                    return;
                }
            }
            Ok(StreamEvent::Finished {
                finish_reason,
                prompt_tokens,
                completion_tokens,
            }) => {
                let usage = Usage::new(prompt_tokens, completion_tokens);
                finish_chat_sse(stream, completion_id, created, model, finish_reason, usage);
                return;
            }
            Ok(StreamEvent::Error { .. }) | Err(RecvTimeoutError::Disconnected) => {
                let _ = write_sse_frame(stream, format_sse_done());
                return;
            }
            Ok(StreamEvent::Accepted { .. }) => {}
            Err(RecvTimeoutError::Timeout) => {
                if probe.as_ref().is_some_and(is_peer_closed) {
                    send_abort(cmd_tx, req_id);
                    return;
                }
            }
        }
    }
}

fn collect_chat_json(
    stream: &mut TcpStream,
    rx: &Receiver<StreamEvent>,
    cmd_tx: &SyncSender<WorkerCommand>,
    req_id: RequestId,
    completion_id: String,
    created: u64,
    model: String,
) {
    match collect_assistant_output(stream, rx, cmd_tx, req_id) {
        CollectOutcome::Output(output) => {
            let resp = build_chat_completion_response(completion_id, created, model, output);
            let _ = write_json_response(stream, 200, &resp);
        }
        CollectOutcome::Error(status, msg) => {
            let _ = write_error_response(stream, status, &msg);
        }
        CollectOutcome::ClientDisconnected => {}
    }
}

fn start_responses_sse(
    stream: &mut TcpStream,
    response_id: &str,
    created: u64,
    model: &str,
) -> bool {
    if write_sse_headers(stream).is_err() {
        return false;
    }
    let payload = json!({
        "type": "response.created",
        "response": {
            "id": response_id,
            "object": "response",
            "created_at": created,
            "status": "in_progress",
            "model": model,
            "output": [],
        }
    });
    if let Ok(frame) = format_responses_sse_event("response.created", &payload) {
        return write_sse_frame(stream, &frame).is_ok();
    }
    true
}

fn emit_responses_delta(
    stream: &mut TcpStream,
    response_id: &str,
    output_index: &mut u32,
    delta: &StreamDelta,
) -> bool {
    let item_id = responses_item_id(response_id, *output_index, delta);
    let idx = if matches!(delta, StreamDelta::ToolCall { .. }) {
        let cur = *output_index;
        *output_index = output_index.saturating_add(1);
        cur
    } else {
        *output_index
    };
    if let Ok(frames) = format_responses_stream_delta(&item_id, idx, delta) {
        for frame in frames {
            if write_sse_frame(stream, &frame).is_err() {
                return false;
            }
        }
    }
    true
}

fn stream_responses_sse(
    stream: &mut TcpStream,
    rx: &Receiver<StreamEvent>,
    cmd_tx: &SyncSender<WorkerCommand>,
    req_id: RequestId,
    response_id: &str,
    created: u64,
    model: &str,
) {
    let probe = make_disconnect_probe(stream);
    if !start_responses_sse(stream, response_id, created, model) {
        send_abort(cmd_tx, req_id);
        return;
    }
    let mut acc = OutputAccumulator::default();
    let mut output_index: u32 = 0;
    loop {
        match rx.recv_timeout(Duration::from_millis(DISCONNECT_POLL_MS)) {
            Ok(StreamEvent::Delta(delta)) => {
                acc.push_delta(&delta);
                if !emit_responses_delta(stream, response_id, &mut output_index, &delta) {
                    send_abort(cmd_tx, req_id);
                    return;
                }
            }
            Ok(StreamEvent::Finished {
                finish_reason,
                prompt_tokens,
                completion_tokens,
            }) => {
                let out = acc.into_output(finish_reason, prompt_tokens, completion_tokens);
                let resp = build_responses_response(
                    response_id.to_owned(),
                    created,
                    model.to_owned(),
                    out,
                );
                if let Ok(frame) = format_responses_completed_event(&resp) {
                    let _ = write_sse_frame(stream, &frame);
                }
                return;
            }
            Ok(StreamEvent::Error { .. }) | Err(RecvTimeoutError::Disconnected) => return,
            Ok(StreamEvent::Accepted { .. }) => {}
            Err(RecvTimeoutError::Timeout) => {
                if probe.as_ref().is_some_and(is_peer_closed) {
                    send_abort(cmd_tx, req_id);
                    return;
                }
            }
        }
    }
}

fn responses_item_id(response_id: &str, index: u32, delta: &StreamDelta) -> String {
    match delta {
        StreamDelta::Reasoning(_) => format!("rs_{response_id}"),
        StreamDelta::Content(_) => format!("msg_{response_id}"),
        StreamDelta::ToolCall { .. } => format!("fc_{response_id}_{index}"),
    }
}

fn collect_responses_json(
    stream: &mut TcpStream,
    rx: &Receiver<StreamEvent>,
    cmd_tx: &SyncSender<WorkerCommand>,
    req_id: RequestId,
    response_id: String,
    created: u64,
    model: String,
) {
    match collect_assistant_output(stream, rx, cmd_tx, req_id) {
        CollectOutcome::Output(output) => {
            let resp = build_responses_response(response_id, created, model, output);
            let _ = write_json_response(stream, 200, &resp);
        }
        CollectOutcome::Error(status, msg) => {
            let _ = write_error_response(stream, status, &msg);
        }
        CollectOutcome::ClientDisconnected => {}
    }
}

enum CollectOutcome {
    Output(AssistantOutput),
    Error(u16, String),
    ClientDisconnected,
}

#[derive(Default)]
struct OutputAccumulator {
    reasoning: String,
    content: String,
    tool_calls: Vec<AssistantToolCall>,
}

impl OutputAccumulator {
    fn push_delta(&mut self, delta: &StreamDelta) {
        match delta {
            StreamDelta::Reasoning(text) => self.reasoning.push_str(text),
            StreamDelta::Content(text) => self.content.push_str(text),
            StreamDelta::ToolCall {
                id,
                name,
                arguments_json,
            } => {
                self.tool_calls.push(AssistantToolCall {
                    id: id.clone(),
                    call_type: "function".to_owned(),
                    function: FunctionCallPayload {
                        name: name.clone(),
                        arguments: arguments_json.clone(),
                    },
                });
            }
        }
    }

    fn into_output(
        self,
        finish_reason: FinishReason,
        prompt_tokens: u32,
        completion_tokens: u32,
    ) -> AssistantOutput {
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
            usage: Usage::new(prompt_tokens, completion_tokens),
        }
    }
}

fn collect_assistant_output(
    stream: &TcpStream,
    rx: &Receiver<StreamEvent>,
    cmd_tx: &SyncSender<WorkerCommand>,
    req_id: RequestId,
) -> CollectOutcome {
    let probe = make_disconnect_probe(stream);
    let mut acc = OutputAccumulator::default();
    loop {
        match rx.recv_timeout(Duration::from_millis(DISCONNECT_POLL_MS)) {
            Ok(StreamEvent::Delta(delta)) => acc.push_delta(&delta),
            Ok(StreamEvent::Finished {
                finish_reason,
                prompt_tokens,
                completion_tokens,
            }) => {
                return CollectOutcome::Output(acc.into_output(
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                ));
            }
            Ok(StreamEvent::Error { status, message }) => {
                return CollectOutcome::Error(status, message);
            }
            Ok(StreamEvent::Accepted { .. }) => {}
            Err(RecvTimeoutError::Disconnected) => {
                return CollectOutcome::Error(500, "worker stream closed unexpectedly".to_owned());
            }
            Err(RecvTimeoutError::Timeout) => {
                if probe.as_ref().is_some_and(is_peer_closed) {
                    send_abort(cmd_tx, req_id);
                    return CollectOutcome::ClientDisconnected;
                }
            }
        }
    }
}
