use std::ops::Range;

use serde::Deserialize;
use serde_json::{Value, json, value::RawValue};

use crate::chat_template::{PromptSegment, ReasoningEffort, TemplateOptions};
use crate::error::CodecError;
use crate::openai::{ChatMessage, MessageContent, ToolDefinition};
use crate::stream_parser::StreamDelta;
use crate::tool_args::OrderedArgs;

pub(crate) const MODEL: &str = "<|message_model|>";
const SYSTEM: &str = "<|message_system|>";
const USER: &str = "<|message_user|>";
const TOOL: &str = "<|message_tool|>";
const TEXT: &str = "<|content_text|>";
pub(crate) const THINK: &str = "<|content_thinking|>";
const INVOKE: &str = "<|content_invoke_tool_json|>";
pub(crate) const END: &str = "<|end_message|>";
pub(crate) const END_SAMPLING: &str = "<|content_model_end_sampling|>";

fn effort(level: ReasoningEffort) -> &'static str {
    match level {
        ReasoningEffort::Off => "0",
        ReasoningEffort::Low => "0.2",
        ReasoningEffort::High => "0.9",
        ReasoningEffort::XHigh => "0.99",
    }
}

/// A place in the rendered segments.
pub(crate) enum Mark {
    /// Later prompts are likely to share everything before it: the end of the system part, or the
    /// start of the last user message.
    Reusable(usize),
    /// One assistant message.
    Reply(Range<usize>),
}

/// Renders the chat. The marks are in order.
pub(crate) fn render(
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    options: TemplateOptions,
) -> Result<(Vec<PromptSegment>, Vec<Mark>), CodecError> {
    let mut out = Vec::new();
    let mut marks = Vec::with_capacity(messages.len());
    if !tools.is_empty() {
        let specs: Vec<_> = tools
            .iter()
            .map(|tool| {
                let fun = &tool.function;
                let params = fun.parameters.as_ref().filter(|v| !v.is_null());
                json!({
                    "description": fun.description.as_deref().unwrap_or(""),
                    "name": fun.name,
                    "parameters": params.cloned().unwrap_or_else(|| json!({})),
                    "type": if tool.tool_type.is_empty() { "function" } else { &tool.tool_type },
                })
            })
            .collect();
        frame(&mut out, format!("{SYSTEM}tool_declare<|content_xml|>"));
        data(&mut out, compact_sorted(&Value::Array(specs))?);
        frame(&mut out, END);
    }
    let mut effort_emitted = false;
    let last_user = messages.iter().rposition(|m| m.role == "user");
    for (index, message) in messages.iter().enumerate() {
        let role = match message.role.as_str() {
            "system" | "developer" => SYSTEM,
            "user" => USER,
            "assistant" => MODEL,
            "tool" => TOOL,
            other => return Err(invalid(format!("unsupported message role: {other}"))),
        };
        if !effort_emitted && role != SYSTEM {
            emit_effort(&mut out, options.reasoning_effort);
            effort_emitted = true;
            marks.push(Mark::Reusable(out.len()));
        }
        if last_user == Some(index) {
            marks.push(Mark::Reusable(out.len()));
        }
        let start = out.len();
        let name = header_name(messages, message);
        let reasoning = if role == MODEL
            && (options.preserve_thinking || last_user.is_none_or(|i| index >= i))
        {
            message
                .reasoning_content
                .as_deref()
                .or(message.reasoning.as_deref())
                .unwrap_or("")
        } else {
            ""
        };
        let calls = message.tool_calls.as_deref().unwrap_or_default();
        if !reasoning.is_empty() {
            block(&mut out, role, &name, THINK, reasoning);
        }
        match &message.content {
            Some(MessageContent::Text(content)) => {
                if !content.is_empty()
                    || role != MODEL
                    || (calls.is_empty() && reasoning.is_empty())
                {
                    block(&mut out, role, &name, TEXT, content);
                }
            }
            Some(MessageContent::Parts(parts)) => {
                for part in parts {
                    match part.part_type.as_str() {
                        "text" | "input_text" => block(
                            &mut out,
                            role,
                            &name,
                            TEXT,
                            part.text.as_deref().unwrap_or(""),
                        ),
                        other => {
                            return Err(invalid(format!(
                                "Inkling text engine does not support content type {other}"
                            )));
                        }
                    }
                }
            }
            None => {}
        }

        if role == MODEL {
            for call in calls {
                let function = &call.function;
                if !name.is_empty() && name != function.name {
                    return Err(invalid(format!(
                        "assistant name {name} does not match its tool call {}",
                        function.name
                    )));
                }
                let payload = format!(
                    r#"{{"name":{},"args":{}}}"#,
                    serde_json::to_string(&function.name)?,
                    render_arguments(&function.arguments)?,
                );
                block(&mut out, MODEL, &function.name, INVOKE, &payload);
            }
            frame(&mut out, END_SAMPLING);
            marks.push(Mark::Reply(start..out.len()));
        }
    }
    if !effort_emitted {
        emit_effort(&mut out, options.reasoning_effort);
    }
    // The official template has no generation suffix. The model emits its own first header.
    Ok((out, marks))
}

fn invalid(message: impl Into<String>) -> CodecError {
    CodecError::InvalidRequest(message.into())
}

fn frame(out: &mut Vec<PromptSegment>, text: impl Into<String>) {
    out.push(PromptSegment::Framing(text.into()));
}

fn data(out: &mut Vec<PromptSegment>, text: impl Into<String>) {
    out.push(PromptSegment::Data(text.into()));
}

fn emit_effort(out: &mut Vec<PromptSegment>, level: ReasoningEffort) {
    frame(
        out,
        format!(
            "{SYSTEM}{TEXT}Thinking effort level: {}{END}",
            effort(level)
        ),
    );
}

fn block(out: &mut Vec<PromptSegment>, role: &str, name: &str, kind: &str, body: &str) {
    frame(out, role);
    if !name.is_empty() {
        data(out, name);
    }
    frame(out, kind);
    data(out, body);
    frame(out, END);
}

fn header_name(messages: &[ChatMessage], message: &ChatMessage) -> String {
    if !matches!(message.role.as_str(), "assistant" | "tool") {
        return String::new();
    }
    if let Some(name) = message.name.as_ref().filter(|s| !s.is_empty()) {
        return name.clone();
    }
    if message.role != "tool" {
        return String::new();
    }
    let Some(id) = &message.tool_call_id else {
        return String::new();
    };
    messages
        .iter()
        .filter(|m| m.role == "assistant")
        .flat_map(|m| m.tool_calls.iter().flatten())
        .filter(|call| &call.id == id)
        .map(|call| call.function.name.as_str())
        .collect()
}

fn render_arguments(raw: &str) -> Result<String, CodecError> {
    let raw = raw.trim();
    if raw.is_empty() || raw == "null" {
        return Ok("{}".to_owned());
    }
    if !raw.starts_with('{') {
        return Err(invalid("tool_call arguments must be a JSON object"));
    }
    let mut args: OrderedArgs = serde_json::from_str(raw)?;
    // The template sorts only the outer argument keys. Preserve nested object order.
    args.0.sort_by(|a, b| a.0.cmp(&b.0));
    compact_object(args)
}

fn compact_object(args: OrderedArgs) -> Result<String, CodecError> {
    let mut out = String::from("{");
    for (i, (key, value)) in args.0.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&serde_json::to_string(&key)?);
        out.push(':');
        out.push_str(&compact_raw(value.get())?);
    }
    out.push('}');
    Ok(out)
}

fn compact_raw(raw: &str) -> Result<String, CodecError> {
    match raw.as_bytes().first() {
        Some(b'{') => compact_object(serde_json::from_str(raw)?),
        Some(b'[') => {
            let items: Vec<&RawValue> = serde_json::from_str(raw)?;
            let compact = items
                .iter()
                .map(|v| compact_raw(v.get()))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(format!("[{}]", compact.join(",")))
        }
        _ => compact_sorted(&serde_json::from_str(raw)?),
    }
}

fn compact_sorted(value: &Value) -> Result<String, CodecError> {
    // The official template uses Transformers' json.dumps filter (UTF-8, compact).
    Ok(match value {
        Value::Number(n) if n.is_f64() => {
            let text = format!("{:?}", n.as_f64().unwrap_or_default());
            if let Some((mantissa, exp)) = text.split_once('e') {
                let exp = exp.parse::<i32>().unwrap_or_default();
                format!("{mantissa}e{exp:+03}")
            } else {
                text
            }
        }
        Value::Array(items) => {
            let compact = items
                .iter()
                .map(compact_sorted)
                .collect::<Result<Vec<_>, _>>()?;
            format!("[{}]", compact.join(","))
        }
        Value::Object(obj) => {
            let mut entries: Vec<_> = obj.iter().collect();
            entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
            let mut compact = Vec::with_capacity(entries.len());
            for (k, v) in entries {
                compact.push(format!(
                    "{}:{}",
                    serde_json::to_string(k)?,
                    compact_sorted(v)?
                ));
            }
            format!("{{{}}}", compact.join(","))
        }
        _ => serde_json::to_string(value)?,
    })
}

#[derive(Debug, Default)]
enum Block {
    #[default]
    Between,
    Header,
    Thinking,
    Text,
    Json(String),
}

pub(crate) struct InklingStream {
    state: Block,
    id_prefix: String,
    calls: u32,
}

#[derive(Deserialize)]
struct JsonCall {
    name: String,
    args: Box<RawValue>,
}

impl InklingStream {
    pub(crate) fn new(id_prefix: String) -> Self {
        Self {
            state: Block::Between,
            id_prefix,
            calls: 0,
        }
    }

    pub(crate) fn push(&mut self, text: &str, control: bool) -> Vec<StreamDelta> {
        if text.is_empty() {
            return Vec::new();
        }
        if !control {
            return match &mut self.state {
                Block::Thinking => vec![StreamDelta::Reasoning(text.to_owned())],
                Block::Text | Block::Between => vec![StreamDelta::Content(text.to_owned())],
                Block::Json(json) => {
                    json.push_str(text);
                    Vec::new()
                }
                // The name in the header is decorative; the reference uses the JSON name.
                Block::Header => Vec::new(),
            };
        }

        let next = match (&self.state, text) {
            (_, MODEL) => Block::Header,
            (Block::Header, THINK) => Block::Thinking,
            (Block::Header, TEXT) => Block::Text,
            (Block::Header, INVOKE) => Block::Json(String::new()),
            (_, END | END_SAMPLING) => Block::Between,
            _ => return Vec::new(),
        };
        let old = std::mem::replace(&mut self.state, next);
        if let Block::Json(body) = old {
            if text == END
                && let Ok(call) = serde_json::from_str::<JsonCall>(&body)
                && !call.name.is_empty()
                && call.args.get().starts_with('{')
            {
                let id = format!("{}_{:}", self.id_prefix, self.calls);
                self.calls = self.calls.saturating_add(1);
                return vec![StreamDelta::ToolCall {
                    id,
                    name: call.name,
                    arguments_json: call.args.get().to_owned(),
                }];
            }
            // An invalid or interrupted JSON body must never become an executable call.
            return vec![StreamDelta::Content(body)];
        }
        Vec::new()
    }

    pub(crate) fn finish(&mut self) -> Vec<StreamDelta> {
        if let Block::Json(body) = std::mem::take(&mut self.state)
            && !body.is_empty()
        {
            return vec![StreamDelta::Content(body)];
        }
        Vec::new()
    }
}
