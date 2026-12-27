use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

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
}

impl ChatCompletionRequest {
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
    pub output: Option<String>,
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
    pub usage: ResponsesUsage,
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
                messages.push(convert_responses_item(item)?);
            }
        }
    }
    assert!(messages.len() > before);
    assert!(!messages.is_empty());
    Ok(())
}

fn convert_responses_item(item: &ResponsesInputItem) -> Result<ChatMessage, CodecError> {
    let item_type = item.item_type.as_deref().unwrap_or("message");
    assert!(!item_type.is_empty());
    match item_type {
        "message" => {
            let role = item.role.clone().unwrap_or_else(|| "user".to_owned());
            let content = item.content.as_ref().map(normalize_responses_content);
            assert!(!role.is_empty());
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
            let call_id = item.call_id.clone().ok_or_else(|| {
                CodecError::InvalidRequest("function_call missing call_id".to_owned())
            })?;
            let name = item.name.clone().ok_or_else(|| {
                CodecError::InvalidRequest("function_call missing name".to_owned())
            })?;
            let arguments = item.arguments.clone().unwrap_or_else(|| "{}".to_owned());
            assert!(!call_id.is_empty());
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
            let call_id = item.call_id.clone().ok_or_else(|| {
                CodecError::InvalidRequest("function_call_output missing call_id".to_owned())
            })?;
            let output = item.output.clone().unwrap_or_default();
            assert!(!call_id.is_empty());
            Ok(ChatMessage {
                role: "tool".to_owned(),
                content: Some(MessageContent::Text(output)),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: Some(call_id),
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

pub fn build_responses_response(
    id: String,
    created_at: u64,
    model: String,
    output_data: AssistantOutput,
) -> ResponsesResponse {
    assert!(!id.is_empty());
    assert!(!model.is_empty());
    let mut output = Vec::new();
    if let Some(reasoning) = output_data.reasoning_content
        && !reasoning.is_empty()
    {
        output.push(ResponsesOutputItem::Reasoning {
            id: format!("rs_{id}"),
            summary: vec![ResponsesOutputText {
                part_type: "summary_text".to_owned(),
                text: reasoning,
            }],
        });
    }
    if let Some(text) = output_data.content
        && !text.is_empty()
    {
        output.push(ResponsesOutputItem::Message {
            id: format!("msg_{id}"),
            status: "completed".to_owned(),
            role: "assistant".to_owned(),
            content: vec![ResponsesOutputText {
                part_type: "output_text".to_owned(),
                text,
            }],
        });
    }
    for (idx, call) in output_data.tool_calls.into_iter().enumerate() {
        output.push(ResponsesOutputItem::FunctionCall {
            id: format!("fc_{id}_{idx}"),
            status: "completed".to_owned(),
            call_id: call.id,
            name: call.function.name,
            arguments: call.function.arguments,
        });
    }
    let status = match output_data.finish_reason {
        FinishReason::Length => "incomplete".to_owned(),
        FinishReason::Stop | FinishReason::ToolCalls => "completed".to_owned(),
    };
    let resp = ResponsesResponse {
        id,
        object: "response".to_owned(),
        created_at,
        status,
        model,
        output,
        usage: ResponsesUsage {
            input_tokens: output_data.usage.prompt_tokens,
            output_tokens: output_data.usage.completion_tokens,
            total_tokens: output_data.usage.total_tokens,
        },
    };
    assert_eq!(resp.object, "response");
    resp
}

pub fn format_responses_sse_event(event_name: &str, payload: &Value) -> Result<String, CodecError> {
    assert!(!event_name.is_empty());
    let body = serde_json::to_string(payload)?;
    let frame = format!("event: {event_name}\ndata: {body}\n\n");
    assert!(frame.starts_with("event: "));
    assert!(frame.ends_with("\n\n"));
    Ok(frame)
}

pub fn format_responses_stream_delta(
    item_id: &str,
    output_index: u32,
    delta: &StreamDelta,
) -> Result<Vec<String>, CodecError> {
    assert!(!item_id.is_empty());
    let frames = match delta {
        StreamDelta::Reasoning(text) => {
            let payload = json!({
                "type": "response.reasoning_summary_text.delta",
                "item_id": item_id,
                "output_index": output_index,
                "summary_index": 0,
                "delta": text,
            });
            vec![format_responses_sse_event(
                "response.reasoning_summary_text.delta",
                &payload,
            )?]
        }
        StreamDelta::Content(text) => {
            let payload = json!({
                "type": "response.output_text.delta",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": text,
            });
            vec![format_responses_sse_event(
                "response.output_text.delta",
                &payload,
            )?]
        }
        StreamDelta::ToolCall {
            id: call_id,
            name,
            arguments_json,
        } => {
            format_responses_tool_call_events(item_id, output_index, call_id, name, arguments_json)?
        }
    };
    assert!(!frames.is_empty());
    Ok(frames)
}

fn format_responses_tool_call_events(
    item_id: &str,
    output_index: u32,
    call_id: &str,
    name: &str,
    arguments_json: &str,
) -> Result<Vec<String>, CodecError> {
    assert!(!item_id.is_empty());
    assert!(!name.is_empty());
    let added = json!({
        "type": "response.output_item.added",
        "output_index": output_index,
        "item": {
            "type": "function_call",
            "id": item_id,
            "call_id": call_id,
            "name": name,
            "arguments": "",
            "status": "in_progress",
        },
    });
    let done_args = json!({
        "type": "response.function_call_arguments.done",
        "item_id": item_id,
        "output_index": output_index,
        "arguments": arguments_json,
    });
    let done_item = json!({
        "type": "response.output_item.done",
        "output_index": output_index,
        "item": {
            "type": "function_call",
            "id": item_id,
            "call_id": call_id,
            "name": name,
            "arguments": arguments_json,
            "status": "completed",
        },
    });
    let frames = vec![
        format_responses_sse_event("response.output_item.added", &added)?,
        format_responses_sse_event("response.function_call_arguments.done", &done_args)?,
        format_responses_sse_event("response.output_item.done", &done_item)?,
    ];
    assert_eq!(frames.len(), 3);
    Ok(frames)
}

pub fn format_responses_completed_event(
    response: &ResponsesResponse,
) -> Result<String, CodecError> {
    assert!(!response.id.is_empty());
    let payload = json!({
        "type": "response.completed",
        "response": response,
    });
    let frame = format_responses_sse_event("response.completed", &payload)?;
    assert!(frame.contains("response.completed"));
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
