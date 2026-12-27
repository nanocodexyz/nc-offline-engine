use serde_json::{Map, Value};

use crate::error::CodecError;
use crate::openai::{AssistantToolCall, ChatMessage, MessageContent, ToolDefinition};
use crate::tokenizer::Tokenizer;

const TOOLS_HEADER: &str = "# Tools\n\nYou may call one or more functions to assist with the user \
query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";

const TOOLS_FOOTER: &str = "</tools>\n\nIf you choose to call a function, use exactly this \
format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n\
</parameter>\n</function>\n</tool_call>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        let label = match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh => "xhigh",
        };
        assert!(!label.is_empty());
        assert!(label.len() <= 5);
        label
    }

    pub fn is_thinking_enabled(self) -> bool {
        let enabled = self != Self::Off;
        assert_eq!(enabled, !matches!(self, Self::Off));
        assert!(!self.as_str().is_empty());
        enabled
    }

    pub fn parse_label(label: &str) -> Result<Self, CodecError> {
        let effort = match label {
            "off" => Self::Off,
            "low" => Self::Low,
            "high" => Self::High,
            "xhigh" => Self::XHigh,
            _ => {
                return Err(CodecError::InvalidRequest(format!(
                    "unsupported reasoning_effort: {label}"
                )));
            }
        };
        assert_eq!(effort.as_str(), label);
        assert!(!label.is_empty());
        Ok(effort)
    }

    pub fn resolve(
        reasoning_effort: Option<&str>,
        enable_thinking: Option<bool>,
    ) -> Result<Self, CodecError> {
        let parsed = match reasoning_effort {
            Some(label) => Some(Self::parse_label(label)?),
            None => None,
        };
        let resolved = match (enable_thinking, parsed) {
            (None | Some(true), None) => Self::High,
            (Some(true), Some(Self::Off)) => {
                return Err(CodecError::InvalidRequest(
                    "conflicting enable_thinking=true with reasoning_effort=off".to_owned(),
                ));
            }
            (None | Some(true), Some(effort)) => effort,
            (Some(false), None | Some(Self::Off)) => Self::Off,
            (Some(false), Some(effort)) => {
                return Err(CodecError::InvalidRequest(format!(
                    "conflicting enable_thinking=false with reasoning_effort={}",
                    effort.as_str()
                )));
            }
        };
        assert!(!resolved.as_str().is_empty());
        if enable_thinking == Some(false) {
            assert_eq!(resolved, Self::Off);
        }
        Ok(resolved)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemplateOptions {
    pub reasoning_effort: ReasoningEffort,
    pub add_generation_prompt: bool,
    pub preserve_thinking: bool,
}

impl Default for TemplateOptions {
    fn default() -> Self {
        let opts = Self {
            reasoning_effort: ReasoningEffort::High,
            add_generation_prompt: true,
            preserve_thinking: true,
        };
        assert!(opts.add_generation_prompt);
        assert!(opts.preserve_thinking);
        opts
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptSegment {
    Framing(String),
    Data(String),
}

pub fn render_chat_segments(
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    options: TemplateOptions,
) -> Result<Vec<PromptSegment>, CodecError> {
    let mut segments = Vec::with_capacity(messages.len() * 4 + 8);
    push_system_preamble(&mut segments, tools, options.reasoning_effort)?;

    let ordered = reorder_tool_result_runs(messages);
    assert_eq!(ordered.len(), messages.len());
    let last_user_idx = find_last_user_index(&ordered);

    for (idx, message) in ordered.iter().enumerate() {
        let keep_reasoning = options.preserve_thinking || last_user_idx.is_none_or(|lu| idx >= lu);
        render_message_segments(&mut segments, message, keep_reasoning)?;
    }

    if options.add_generation_prompt {
        let gen_prompt = if options.reasoning_effort == ReasoningEffort::Off {
            "<|im_start|>assistant\n<think></think>"
        } else {
            "<|im_start|>assistant\n<think>"
        };
        segments.push(PromptSegment::Framing(gen_prompt.to_owned()));
    }

    assert!(!segments.is_empty());
    Ok(segments)
}

pub fn render_chat_prompt(
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    options: TemplateOptions,
) -> Result<String, CodecError> {
    let segments = render_chat_segments(messages, tools, options)?;
    assert!(!segments.is_empty());
    let mut out = String::new();
    for seg in &segments {
        match seg {
            PromptSegment::Framing(s) | PromptSegment::Data(s) => out.push_str(s),
        }
    }
    assert!(out.starts_with("<|im_start|>system\n"));
    Ok(out)
}

const CHECKPOINT_ALIGN_TOKENS: usize = 32;
const ENV_CONTEXT_TAG: &str = "<environment_context>";
const MAX_CHECKPOINT_HINTS: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedPrompt {
    pub tokens: Vec<u32>,
    pub checkpoint_hints: Vec<u32>,
}

pub fn encode_chat_prompt(
    tokenizer: &Tokenizer,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    options: TemplateOptions,
) -> Result<Vec<u32>, CodecError> {
    assert!(tokenizer.vocab_size() > 0);
    let encoded = encode_chat_prompt_with_hints(tokenizer, messages, tools, options)?;
    assert!(!encoded.tokens.is_empty());
    Ok(encoded.tokens)
}

pub fn encode_chat_prompt_with_hints(
    tokenizer: &Tokenizer,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    options: TemplateOptions,
) -> Result<EncodedPrompt, CodecError> {
    assert!(tokenizer.vocab_size() > 0);
    let mut preamble = Vec::with_capacity(tools.len() * 2 + 4);
    push_system_preamble(&mut preamble, tools, options.reasoning_effort)?;
    let ordered = reorder_tool_result_runs(messages);
    assert_eq!(ordered.len(), messages.len());
    let last_user_idx = find_last_user_index(&ordered);
    let mut token_ids = Vec::with_capacity(messages.len() * 64 + 64);
    let mut hints = Vec::with_capacity(MAX_CHECKPOINT_HINTS);
    encode_segments_into(tokenizer, &preamble, &mut token_ids, &mut hints);
    let mut saw_non_system = false;
    for (idx, message) in ordered.iter().enumerate() {
        let is_system = message.role == "system" || message.role == "developer";
        if !is_system && !saw_non_system {
            saw_non_system = true;
            push_aligned_hint(&mut hints, token_ids.len());
        }
        if last_user_idx == Some(idx) {
            push_aligned_hint(&mut hints, token_ids.len());
        }
        let keep_reasoning = options.preserve_thinking || last_user_idx.is_none_or(|lu| idx >= lu);
        let mut msg_segments = Vec::with_capacity(8);
        render_message_segments(&mut msg_segments, message, keep_reasoning)?;
        encode_segments_into(tokenizer, &msg_segments, &mut token_ids, &mut hints);
    }
    if options.add_generation_prompt {
        let gen_prompt = if options.reasoning_effort == ReasoningEffort::Off {
            "<|im_start|>assistant\n<think></think>"
        } else {
            "<|im_start|>assistant\n<think>"
        };
        tokenizer.encode_into(gen_prompt, true, &mut token_ids);
    }
    let prompt_len = u32::try_from(token_ids.len()).unwrap_or(u32::MAX);
    hints.retain(|&h| h >= 32 && h < prompt_len);
    hints.sort_unstable();
    hints.dedup();
    hints.truncate(MAX_CHECKPOINT_HINTS);
    assert!(!token_ids.is_empty());
    Ok(EncodedPrompt {
        tokens: token_ids,
        checkpoint_hints: hints,
    })
}

fn encode_segments_into(
    tokenizer: &Tokenizer,
    segments: &[PromptSegment],
    token_ids: &mut Vec<u32>,
    hints: &mut Vec<u32>,
) {
    let start_len = token_ids.len();
    for seg in segments {
        match seg {
            PromptSegment::Framing(text) => tokenizer.encode_into(text, true, token_ids),
            PromptSegment::Data(text) => {
                if let Some(byte_pos) = text.find(ENV_CONTEXT_TAG) {
                    if byte_pos == 0 {
                        push_aligned_hint(hints, token_ids.len());
                    } else {
                        let mut before = Vec::new();
                        tokenizer.encode_into(&text[..byte_pos], false, &mut before);
                        let safe = token_ids
                            .len()
                            .saturating_add(before.len())
                            .saturating_sub(CHECKPOINT_ALIGN_TOKENS);
                        push_aligned_hint(hints, safe);
                    }
                }
                tokenizer.encode_into(text, false, token_ids);
            }
        }
    }
    assert!(token_ids.len() >= start_len);
    assert!(hints.len() <= MAX_CHECKPOINT_HINTS * 4);
}

fn push_aligned_hint(hints: &mut Vec<u32>, raw_len: usize) {
    let aligned = raw_len & !(CHECKPOINT_ALIGN_TOKENS - 1);
    assert_eq!(aligned % CHECKPOINT_ALIGN_TOKENS, 0);
    if aligned >= CHECKPOINT_ALIGN_TOKENS
        && let Ok(val) = u32::try_from(aligned)
        && hints.len() < MAX_CHECKPOINT_HINTS * 4
    {
        hints.push(val);
    }
    assert!(aligned <= raw_len);
}

fn push_system_preamble(
    segments: &mut Vec<PromptSegment>,
    tools: &[ToolDefinition],
    effort: ReasoningEffort,
) -> Result<(), CodecError> {
    let before = segments.len();
    segments.push(PromptSegment::Framing(format!(
        "<|im_start|>system\nReasoning effort is set to {}.",
        effort.as_str()
    )));
    if !tools.is_empty() {
        segments.push(PromptSegment::Framing(format!("\n\n{TOOLS_HEADER}")));
        for tool in tools {
            let tool_json = serde_json::to_string(tool)?;
            segments.push(PromptSegment::Data(tool_json));
            segments.push(PromptSegment::Framing("\n".to_owned()));
        }
        segments.push(PromptSegment::Framing(TOOLS_FOOTER.to_owned()));
    }
    segments.push(PromptSegment::Framing("<|im_end|>\n".to_owned()));
    assert!(segments.len() > before);
    assert!(segments.len() >= before + 2);
    Ok(())
}

fn render_message_segments(
    segments: &mut Vec<PromptSegment>,
    message: &ChatMessage,
    keep_reasoning: bool,
) -> Result<(), CodecError> {
    let before = segments.len();
    let role = if message.role == "developer" {
        "system"
    } else {
        message.role.as_str()
    };

    match role {
        "system" | "user" => {
            segments.push(PromptSegment::Framing(format!("<|im_start|>{role}\n")));
            render_content_segments(segments, message.content.as_ref(), false)?;
            segments.push(PromptSegment::Framing("<|im_end|>\n".to_owned()));
        }
        "assistant" => {
            render_assistant_segments(segments, message, keep_reasoning)?;
        }
        "tool" => {
            segments.push(PromptSegment::Framing("<|im_start|>tool\n".to_owned()));
            render_content_segments(segments, message.content.as_ref(), false)?;
            segments.push(PromptSegment::Framing("\n<|im_end|>\n".to_owned()));
        }
        other => {
            return Err(CodecError::InvalidRequest(format!(
                "unsupported message role: {other}"
            )));
        }
    }

    assert!(segments.len() > before);
    assert!(segments.len() >= before + 2);
    Ok(())
}

fn render_assistant_segments(
    segments: &mut Vec<PromptSegment>,
    message: &ChatMessage,
    keep_reasoning: bool,
) -> Result<(), CodecError> {
    let before = segments.len();
    let reasoning = if keep_reasoning {
        message
            .reasoning_content
            .as_deref()
            .or(message.reasoning.as_deref())
            .unwrap_or("")
            .trim()
    } else {
        ""
    };

    segments.push(PromptSegment::Framing(
        "<|im_start|>assistant\n<think>".to_owned(),
    ));
    if !reasoning.is_empty() {
        segments.push(PromptSegment::Data(reasoning.to_owned()));
    }
    segments.push(PromptSegment::Framing("</think>".to_owned()));
    render_content_segments(segments, message.content.as_ref(), true)?;

    if let Some(calls) = &message.tool_calls {
        for call in calls {
            render_tool_call_segments(segments, call)?;
        }
    }

    segments.push(PromptSegment::Framing("<|im_end|>\n".to_owned()));
    assert!(segments.len() > before);
    assert!(segments.len() >= before + 3);
    Ok(())
}

fn render_tool_call_segments(
    segments: &mut Vec<PromptSegment>,
    call: &AssistantToolCall,
) -> Result<(), CodecError> {
    let before = segments.len();
    segments.push(PromptSegment::Framing("<tool_call>\n<function=".to_owned()));
    segments.push(PromptSegment::Data(call.function.name.clone()));
    segments.push(PromptSegment::Framing(">\n".to_owned()));

    let arg_map = parse_tool_arguments(&call.function.arguments)?;
    for (arg_name, arg_value) in &arg_map {
        segments.push(PromptSegment::Framing("<parameter=".to_owned()));
        segments.push(PromptSegment::Data(arg_name.clone()));
        segments.push(PromptSegment::Framing(">\n".to_owned()));
        let rendered_val = match arg_value {
            Value::String(s) => s.clone(),
            other => serde_json::to_string(other)?,
        };
        segments.push(PromptSegment::Data(rendered_val));
        segments.push(PromptSegment::Framing("\n</parameter>\n".to_owned()));
    }

    segments.push(PromptSegment::Framing(
        "</function>\n</tool_call>".to_owned(),
    ));
    assert!(segments.len() > before);
    assert!(segments.len() >= before + 4);
    Ok(())
}

fn parse_tool_arguments(raw: &str) -> Result<Map<String, Value>, CodecError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        let empty = Map::new();
        assert!(empty.is_empty());
        assert!(trimmed.is_empty());
        return Ok(empty);
    }
    let parsed: Value = serde_json::from_str(trimmed)?;
    match parsed {
        Value::Object(map) => {
            assert!(!trimmed.is_empty());
            assert!(trimmed.starts_with('{'));
            Ok(map)
        }
        Value::Null => {
            let empty = Map::new();
            assert!(empty.is_empty());
            assert_eq!(trimmed, "null");
            Ok(empty)
        }
        _ => Err(CodecError::InvalidRequest(
            "tool_call arguments must be a json object".to_owned(),
        )),
    }
}

fn render_content_segments(
    segments: &mut Vec<PromptSegment>,
    content: Option<&MessageContent>,
    trim_text: bool,
) -> Result<(), CodecError> {
    let before = segments.len();
    let Some(content) = content else {
        assert_eq!(segments.len(), before);
        return Ok(());
    };
    match content {
        MessageContent::Text(text) => {
            let piece = if trim_text {
                text.trim()
            } else {
                text.as_str()
            };
            if !piece.is_empty() {
                segments.push(PromptSegment::Data(piece.to_owned()));
            }
        }
        MessageContent::Parts(parts) => {
            for part in parts {
                match part.part_type.as_str() {
                    "text" => {
                        let raw = part.text.as_deref().unwrap_or("");
                        let piece = if trim_text { raw.trim() } else { raw };
                        if !piece.is_empty() {
                            segments.push(PromptSegment::Data(piece.to_owned()));
                        }
                    }
                    "image" | "image_url" => {
                        segments.push(PromptSegment::Framing(
                            "<|vision_start|><|image_pad|><|vision_end|>".to_owned(),
                        ));
                    }
                    "video" | "video_url" => {
                        segments.push(PromptSegment::Framing(
                            "<|vision_start|><|video_pad|><|vision_end|>".to_owned(),
                        ));
                    }
                    "audio" | "audio_url" => {
                        segments.push(PromptSegment::Framing(
                            "<|audio_start|><|audio_pad|><|audio_end|>".to_owned(),
                        ));
                    }
                    other => {
                        return Err(CodecError::InvalidRequest(format!(
                            "unsupported content part type: {other}"
                        )));
                    }
                }
            }
        }
    }
    assert!(segments.len() >= before);
    Ok(())
}

fn reorder_tool_result_runs(messages: &[ChatMessage]) -> Vec<&ChatMessage> {
    let mut ordered = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<&str> = Vec::new();
    let mut pending: Vec<(Option<usize>, &ChatMessage)> = Vec::new();
    let mut unresolved = false;

    for msg in messages {
        if msg.role == "tool" {
            if !is_text_only_content(msg.content.as_ref()) {
                unresolved = true;
            }
            let pos = msg
                .tool_call_id
                .as_deref()
                .and_then(|cid| call_ids.iter().position(|&id| id == cid));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, msg));
            continue;
        }
        flush_pending_tools(&mut pending, unresolved, &mut ordered);
        unresolved = false;
        if msg.role == "assistant" {
            call_ids.clear();
            if let Some(calls) = &msg.tool_calls {
                for call in calls {
                    call_ids.push(call.id.as_str());
                }
            }
        }
        ordered.push(msg);
    }
    flush_pending_tools(&mut pending, unresolved, &mut ordered);

    assert!(pending.is_empty());
    assert_eq!(ordered.len(), messages.len());
    ordered
}

fn flush_pending_tools<'a>(
    pending: &mut Vec<(Option<usize>, &'a ChatMessage)>,
    unresolved: bool,
    ordered: &mut Vec<&'a ChatMessage>,
) {
    let count = pending.len();
    let before = ordered.len();
    if !unresolved {
        pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
    }
    for (_, msg) in pending.drain(..) {
        ordered.push(msg);
    }
    assert!(pending.is_empty());
    assert_eq!(ordered.len(), before + count);
}

fn is_text_only_content(content: Option<&MessageContent>) -> bool {
    let text_only = match content {
        None | Some(MessageContent::Text(_)) => true,
        Some(MessageContent::Parts(parts)) => parts.iter().all(|p| p.part_type == "text"),
    };
    if content.is_none() {
        assert!(text_only);
    }
    if !text_only {
        assert!(content.is_some());
    }
    text_only
}

fn find_last_user_index(messages: &[&ChatMessage]) -> Option<usize> {
    let mut last: Option<usize> = None;
    for (idx, msg) in messages.iter().enumerate() {
        if msg.role == "user" {
            last = Some(idx);
        }
    }
    assert!(last.is_none_or(|i| i < messages.len()));
    assert!(last.is_none_or(|i| messages[i].role == "user"));
    last
}
