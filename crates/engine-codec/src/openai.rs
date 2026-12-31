use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::CodecError;
use crate::stream_parser::StreamDelta;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<StopCondition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    /// Extension with Qwen's name: the most reasoning tokens before the reply has to start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct StreamOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,
}

impl ChatCompletionRequest {
    /// Rejects values that would otherwise be silently replaced or ignored.
    pub fn validate(&self) -> Result<(), CodecError> {
        let reject = |message: &str| Err(CodecError::InvalidRequest(message.to_owned()));
        if self.messages.is_empty() {
            return reject("messages must not be empty");
        }
        if self.effective_max_tokens() == Some(0) {
            return reject("the maximum number of output tokens must be at least 1");
        }
        if self.thinking_budget == Some(0) {
            return reject(
                "thinking_budget must be at least 1; reasoning_effort none turns it off",
            );
        }
        if self.temperature.is_some_and(|t| !(0.0..=2.0).contains(&t)) {
            return reject("temperature must be between 0 and 2");
        }
        if self.top_p.is_some_and(|p| !(0.0..=1.0).contains(&p)) {
            return reject("top_p must be between 0 and 1");
        }
        if self.n.is_some_and(|n| n != 1) {
            return reject("only n = 1 is supported");
        }
        let tools = self.tools.as_deref().unwrap_or(&[]);
        if tools.iter().any(|t| t.function.name.is_empty()) {
            return reject("tool missing function name");
        }
        Ok(())
    }

    /// The tools to offer to the model: none when `tool_choice` is "none".
    pub fn offered_tools(&self) -> &[ToolDefinition] {
        let forbidden = self.tool_choice.as_ref().and_then(Value::as_str) == Some("none");
        if forbidden {
            return &[];
        }
        self.tools.as_deref().unwrap_or(&[])
    }

    pub fn wants_usage_chunk(&self) -> bool {
        self.stream_options.and_then(|o| o.include_usage) == Some(true)
    }

    pub fn effective_max_tokens(&self) -> Option<u32> {
        let limit = self.max_completion_tokens.or(self.max_tokens);
        let has_either = self.max_completion_tokens.is_some() || self.max_tokens.is_some();
        assert_eq!(limit.is_some(), has_either);
        if self.max_completion_tokens.is_some() {
            assert_eq!(limit, self.max_completion_tokens);
        }
        limit
    }

    pub fn stop_sequences(&self) -> Vec<String> {
        let seqs = match &self.stop {
            None => Vec::new(),
            Some(StopCondition::Single(s)) => vec![s.clone()],
            Some(StopCondition::Multiple(list)) => list.clone(),
        };
        if self.stop.is_none() {
            assert!(seqs.is_empty());
        }
        if matches!(self.stop, Some(StopCondition::Single(_))) {
            assert_eq!(seqs.len(), 1);
        }
        seqs
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum StopCondition {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<AssistantToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub part_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionDefinition,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AssistantToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: FunctionCallPayload,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FunctionCallPayload {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    ToolCalls,
    Length,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

impl Usage {
    pub fn new(prompt_tokens: u32, completion_tokens: u32) -> Self {
        let total_tokens = prompt_tokens.saturating_add(completion_tokens);
        assert!(total_tokens >= prompt_tokens);
        assert!(total_tokens >= completion_tokens);
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssistantOutput {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<AssistantToolCall>,
    pub finish_reason: FinishReason,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AssistantResponseMessage {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<AssistantToolCall>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatCompletionChoice {
    pub index: u32,
    pub message: AssistantResponseMessage,
    pub finish_reason: FinishReason,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatCompletionChunkChoice {
    pub index: u32,
    pub delta: ChatCompletionDelta,
    pub finish_reason: Option<FinishReason>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatCompletionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCallDelta {
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub call_type: Option<String>,
    pub function: FunctionCallDelta,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FunctionCallDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponsesRequest {
    pub model: String,
    pub input: ResponsesInput,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ResponsesReasoningConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    /// Extension with Qwen's name: the most reasoning tokens before the reply has to start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResponsesReasoningConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum ResponsesInput {
    Text(String),
    Items(Vec<ResponsesInputItem>),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponsesInputItem {
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub item_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<MessageContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<Vec<ContentPart>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResponsesUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResponsesOutputText {
    #[serde(rename = "type")]
    pub part_type: String,
    pub text: String,
    /// Present, and empty, on output text only: the API schema requires it there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Vec<Value>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResponsesError {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResponsesIncompleteDetails {
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponsesOutputItem {
    Reasoning {
        id: String,
        summary: Vec<ResponsesOutputText>,
    },
    Message {
        id: String,
        status: String,
        role: String,
        content: Vec<ResponsesOutputText>,
    },
    FunctionCall {
        id: String,
        status: String,
        call_id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResponsesResponse {
    pub id: String,
    pub object: String,
    pub created_at: u64,
    pub status: String,
    pub model: String,
    pub output: Vec<ResponsesOutputItem>,
    pub usage: Option<ResponsesUsage>,
    pub error: Option<ResponsesError>,
    pub incomplete_details: Option<ResponsesIncompleteDetails>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelCard {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelListResponse {
    pub object: String,
    pub data: Vec<ModelCard>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HealthResponse {
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReadyResponse {
    pub ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StatusResponse {
    pub status: String,
    pub ready: bool,
    pub model: String,
    pub vocab_size: u32,
    pub active_requests: u32,
    pub uptime_seconds: u64,
}

pub fn build_chat_completion_response(
    id: String,
    created: u64,
    model: String,
    output: AssistantOutput,
) -> ChatCompletionResponse {
    assert!(!id.is_empty());
    assert!(!model.is_empty());
    let tool_calls_opt = if output.tool_calls.is_empty() {
        None
    } else {
        Some(output.tool_calls)
    };
    let resp = ChatCompletionResponse {
        id,
        object: "chat.completion".to_owned(),
        created,
        model,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: AssistantResponseMessage {
                role: "assistant".to_owned(),
                content: output.content,
                reasoning_content: output.reasoning_content,
                tool_calls: tool_calls_opt,
            },
            finish_reason: output.finish_reason,
        }],
        usage: output.usage,
    };
    assert_eq!(resp.choices.len(), 1);
    resp
}

pub fn format_sse_chunk(chunk: &ChatCompletionChunk) -> Result<String, CodecError> {
    assert!(!chunk.id.is_empty());
    let encoded = serde_json::to_string(chunk)?;
    let line = format!("data: {encoded}\n\n");
    assert!(line.starts_with("data: "));
    assert!(line.ends_with("\n\n"));
    Ok(line)
}

pub fn format_sse_delta(
    id: &str,
    created: u64,
    model: &str,
    delta: ChatCompletionDelta,
    finish_reason: Option<FinishReason>,
    usage: Option<Usage>,
) -> Result<String, CodecError> {
    assert!(!id.is_empty());
    assert!(!model.is_empty());
    let chunk = ChatCompletionChunk {
        id: id.to_owned(),
        object: "chat.completion.chunk".to_owned(),
        created,
        model: model.to_owned(),
        choices: vec![ChatCompletionChunkChoice {
            index: 0,
            delta,
            finish_reason,
        }],
        usage,
    };
    format_sse_chunk(&chunk)
}

/// The extra chunk that `stream_options.include_usage` asks for: usage and no choices.
pub fn format_sse_usage(
    id: &str,
    created: u64,
    model: &str,
    usage: Usage,
) -> Result<String, CodecError> {
    format_sse_chunk(&ChatCompletionChunk {
        id: id.to_owned(),
        object: "chat.completion.chunk".to_owned(),
        created,
        model: model.to_owned(),
        choices: Vec::new(),
        usage: Some(usage),
    })
}

pub fn format_sse_from_stream_delta(
    id: &str,
    created: u64,
    model: &str,
    tool_call_index: &mut u32,
    delta: &StreamDelta,
) -> Result<String, CodecError> {
    assert!(!id.is_empty());
    assert!(!model.is_empty());
    let wire_delta = match delta {
        StreamDelta::Reasoning(text) => ChatCompletionDelta {
            reasoning_content: Some(text.clone()),
            ..ChatCompletionDelta::default()
        },
        StreamDelta::Content(text) => ChatCompletionDelta {
            content: Some(text.clone()),
            ..ChatCompletionDelta::default()
        },
        StreamDelta::ToolCall {
            id: call_id,
            name,
            arguments_json,
        } => {
            let idx = *tool_call_index;
            *tool_call_index = tool_call_index.saturating_add(1);
            ChatCompletionDelta {
                tool_calls: Some(vec![ToolCallDelta {
                    index: idx,
                    id: Some(call_id.clone()),
                    call_type: Some("function".to_owned()),
                    function: FunctionCallDelta {
                        name: Some(name.clone()),
                        arguments: Some(arguments_json.clone()),
                    },
                }]),
                ..ChatCompletionDelta::default()
            }
        }
    };
    format_sse_delta(id, created, model, wire_delta, None, None)
}

/// Pre-encoded SSE frame prefix for streaming `/v1/chat/completions` chunks into a reusable byte
/// buffer without per-token `String` or `ChatCompletionChunk` allocations.
#[derive(Debug, Clone)]
pub struct SseChatChunkWriter {
    delta_prefix: Vec<u8>,
    id: String,
    created: u64,
    model: String,
}

impl SseChatChunkWriter {
    pub fn new(id: &str, created: u64, model: &str) -> Result<Self, CodecError> {
        assert!(!id.is_empty());
        assert!(!model.is_empty());
        let mut delta_prefix = Vec::with_capacity(id.len() + model.len() + 128);
        delta_prefix.extend_from_slice(br#"data: {"id":"#);
        serde_json::to_writer(&mut delta_prefix, id)?;
        delta_prefix.extend_from_slice(br#","object":"chat.completion.chunk","created":"#);
        let created_str = created.to_string();
        delta_prefix.extend_from_slice(created_str.as_bytes());
        delta_prefix.extend_from_slice(br#","model":"#);
        serde_json::to_writer(&mut delta_prefix, model)?;
        delta_prefix.extend_from_slice(br#","choices":[{"index":0,"delta":{"#);
        Ok(Self {
            delta_prefix,
            id: id.to_owned(),
            created,
            model: model.to_owned(),
        })
    }

    pub fn write_role_assistant(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.delta_prefix);
        out.extend_from_slice(br#""role":"assistant"},"finish_reason":null}]}"#);
        out.extend_from_slice(b"\n\n");
    }

    pub fn write_stream_delta(
        &self,
        out: &mut Vec<u8>,
        tool_call_index: &mut u32,
        delta: &StreamDelta,
    ) -> Result<(), CodecError> {
        match delta {
            StreamDelta::Reasoning(text) => {
                out.extend_from_slice(&self.delta_prefix);
                out.extend_from_slice(br#""reasoning_content":"#);
                serde_json::to_writer(&mut *out, text)?;
                out.extend_from_slice(br#"},"finish_reason":null}]}"#);
                out.extend_from_slice(b"\n\n");
                Ok(())
            }
            StreamDelta::Content(text) => {
                out.extend_from_slice(&self.delta_prefix);
                out.extend_from_slice(br#""content":"#);
                serde_json::to_writer(&mut *out, text)?;
                out.extend_from_slice(br#"},"finish_reason":null}]}"#);
                out.extend_from_slice(b"\n\n");
                Ok(())
            }
            StreamDelta::ToolCall { .. } => {
                let frame = format_sse_from_stream_delta(
                    &self.id,
                    self.created,
                    &self.model,
                    tool_call_index,
                    delta,
                )?;
                out.extend_from_slice(frame.as_bytes());
                Ok(())
            }
        }
    }
}

pub fn format_sse_done() -> &'static str {
    let done = "data: [DONE]\n\n";
    assert!(done.starts_with("data: "));
    assert!(done.ends_with("\n\n"));
    done
}

impl ResponsesRequest {
    pub fn to_chat_request(&self) -> Result<ChatCompletionRequest, CodecError> {
        if self.model.is_empty() {
            return Err(CodecError::InvalidRequest("missing model".to_owned()));
        }
        if self.previous_response_id.is_some() {
            return Err(CodecError::InvalidRequest(
                "previous_response_id is not supported: responses are not stored, send the full \
                 input instead"
                    .to_owned(),
            ));
        }
        let mut messages = Vec::new();
        if let Some(instructions) = &self.instructions
            && !instructions.is_empty()
        {
            messages.push(ChatMessage {
                role: "system".to_owned(),
                content: Some(MessageContent::Text(instructions.clone())),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
        }
        append_responses_input(&self.input, &mut messages)?;
        let tools = match &self.tools {
            Some(raw_tools) => Some(convert_responses_tools(raw_tools)?),
            None => None,
        };
        let reasoning_effort = self
            .reasoning_effort
            .clone()
            .or_else(|| self.reasoning.as_ref().and_then(|r| r.effort.clone()));

        assert!(!self.model.is_empty());
        assert!(!messages.is_empty());
        Ok(ChatCompletionRequest {
            model: self.model.clone(),
            messages,
            tools,
            tool_choice: self.tool_choice.clone(),
            max_tokens: None,
            max_completion_tokens: self.max_output_tokens,
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            stream: self.stream,
            stop: None,
            reasoning_effort,
            enable_thinking: self.enable_thinking,
            thinking_budget: self.thinking_budget,
            seed: self.seed,
            n: None,
            stream_options: None,
        })
    }
}

fn append_responses_input(
    input: &ResponsesInput,
    messages: &mut Vec<ChatMessage>,
) -> Result<(), CodecError> {
    let before = messages.len();
    match input {
        ResponsesInput::Text(text) => {
            messages.push(ChatMessage {
                role: "user".to_owned(),
                content: Some(MessageContent::Text(text.clone())),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
        }
        ResponsesInput::Items(items) => {
            if items.is_empty() {
                return Err(CodecError::InvalidRequest(
                    "empty responses input".to_owned(),
                ));
            }
            for item in items {
                push_assistant_merged(messages, convert_responses_item(item)?);
            }
        }
    }
    assert!(messages.len() > before);
    assert!(!messages.is_empty());
    Ok(())
}

/// Responses input lists reasoning, text and calls of one assistant turn as separate items. The
/// chat template needs them as one message, which is also what the model generated.
fn push_assistant_merged(messages: &mut Vec<ChatMessage>, next: ChatMessage) {
    if next.role == "assistant"
        && let Some(last) = messages.last_mut()
        && last.role == "assistant"
        && next.reasoning_content.is_none()
        && (next.content.is_none() || (last.content.is_none() && last.tool_calls.is_none()))
    {
        if next.content.is_some() {
            last.content = next.content;
        }
        if let Some(calls) = next.tool_calls {
            last.tool_calls.get_or_insert_default().extend(calls);
        }
        return;
    }
    messages.push(next);
}

fn required(value: Option<&String>, what: &str) -> Result<String, CodecError> {
    value
        .filter(|v| !v.is_empty())
        .cloned()
        .ok_or_else(|| CodecError::InvalidRequest(format!("{what} is missing or empty")))
}

fn convert_responses_item(item: &ResponsesInputItem) -> Result<ChatMessage, CodecError> {
    let item_type = item.item_type.as_deref().unwrap_or("message");
    match item_type {
        "message" => {
            let role = item.role.clone().unwrap_or_else(|| "user".to_owned());
            let content = item.content.as_ref().map(normalize_responses_content);
            Ok(ChatMessage {
                role,
                content,
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            })
        }
        "function_call" => {
            let call_id = required(item.call_id.as_ref(), "function_call call_id")?;
            let name = required(item.name.as_ref(), "function_call name")?;
            let arguments = item.arguments.clone().unwrap_or_else(|| "{}".to_owned());
            Ok(ChatMessage {
                role: "assistant".to_owned(),
                content: None,
                reasoning_content: None,
                reasoning: None,
                tool_calls: Some(vec![AssistantToolCall {
                    id: call_id,
                    call_type: "function".to_owned(),
                    function: FunctionCallPayload { name, arguments },
                }]),
                tool_call_id: None,
                name: None,
            })
        }
        "function_call_output" => {
            let call_id = required(item.call_id.as_ref(), "function_call_output call_id")?;
            Ok(ChatMessage {
                role: "tool".to_owned(),
                content: item.output.as_ref().map(normalize_responses_content),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: Some(call_id),
                name: None,
            })
        }
        "reasoning" => {
            let mut texts: Vec<&str> = Vec::new();
            if let Some(MessageContent::Parts(parts)) = &item.content {
                texts.extend(parts.iter().filter_map(|p| p.text.as_deref()));
            }
            if texts.is_empty() {
                let summary = item.summary.iter().flatten();
                texts.extend(summary.filter_map(|p| p.text.as_deref()));
            }
            Ok(ChatMessage {
                role: "assistant".to_owned(),
                content: None,
                reasoning_content: Some(texts.join("\n")),
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            })
        }
        other => Err(CodecError::InvalidRequest(format!(
            "unsupported responses item type: {other}"
        ))),
    }
}

fn normalize_responses_content(content: &MessageContent) -> MessageContent {
    match content {
        MessageContent::Text(s) => {
            assert_eq!(s.len(), content_text_len(s));
            MessageContent::Text(s.clone())
        }
        MessageContent::Parts(parts) => {
            let mut normalized = Vec::with_capacity(parts.len());
            for part in parts {
                let part_type = match part.part_type.as_str() {
                    "input_text" | "output_text" => "text".to_owned(),
                    other => other.to_owned(),
                };
                normalized.push(ContentPart {
                    part_type,
                    text: part.text.clone(),
                });
            }
            assert_eq!(normalized.len(), parts.len());
            MessageContent::Parts(normalized)
        }
    }
}

fn content_text_len(s: &str) -> usize {
    let len = s.len();
    assert_eq!(len == 0, s.is_empty());
    assert!(s.is_char_boundary(len));
    len
}

fn convert_responses_tools(raw_tools: &[Value]) -> Result<Vec<ToolDefinition>, CodecError> {
    let mut out = Vec::with_capacity(raw_tools.len());
    for raw in raw_tools {
        let Some(obj) = raw.as_object() else {
            return Err(CodecError::InvalidRequest(
                "tool definition must be a json object".to_owned(),
            ));
        };
        if let Some(func_val) = obj.get("function") {
            let function: FunctionDefinition = serde_json::from_value(func_val.clone())?;
            out.push(ToolDefinition {
                tool_type: "function".to_owned(),
                function,
            });
        } else {
            let function = parse_flat_function_tool(obj)?;
            out.push(ToolDefinition {
                tool_type: "function".to_owned(),
                function,
            });
        }
    }
    assert_eq!(out.len(), raw_tools.len());
    assert!(out.len() <= raw_tools.len());
    Ok(out)
}

fn parse_flat_function_tool(obj: &Map<String, Value>) -> Result<FunctionDefinition, CodecError> {
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| CodecError::InvalidRequest("tool missing function name".to_owned()))?
        .to_owned();
    let description = obj
        .get("description")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let parameters = obj.get("parameters").cloned();
    assert!(!name.is_empty());
    assert_eq!(parameters.is_some(), obj.contains_key("parameters"));
    Ok(FunctionDefinition {
        name,
        description,
        parameters,
    })
}

pub fn format_responses_sse_event(event_name: &str, payload: &Value) -> Result<String, CodecError> {
    assert!(!event_name.is_empty());
    let body = serde_json::to_string(payload)?;
    let frame = format!("event: {event_name}\ndata: {body}\n\n");
    assert!(frame.starts_with("event: "));
    assert!(frame.ends_with("\n\n"));
    Ok(frame)
}

pub fn build_model_list(model_id: &str, created: u64, owned_by: &str) -> ModelListResponse {
    assert!(!model_id.is_empty());
    assert!(!owned_by.is_empty());
    ModelListResponse {
        object: "list".to_owned(),
        data: vec![ModelCard {
            id: model_id.to_owned(),
            object: "model".to_owned(),
            created,
            owned_by: owned_by.to_owned(),
        }],
    }
}
