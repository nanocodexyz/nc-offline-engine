use std::ops::Range;
use std::sync::{Arc, Mutex};

use crate::error::CodecError;
use crate::format::ChatFormat;
use crate::inkling::Mark;
use crate::openai::{AssistantToolCall, ChatMessage, MessageContent, ToolDefinition};
use crate::replies::{ReplyEncoder, ReplyMemory};
use crate::tokenizer::Tokenizer;
use crate::tool_args::OrderedArgs;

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

    /// Accepts the usual API names too. The model only knows off, low, high and xhigh, so
    /// the others map to the nearest: "medium", the default there, becomes "high", the default here.
    pub fn parse_label(label: &str) -> Result<Self, CodecError> {
        let effort = match label {
            "off" | "none" => Self::Off,
            "low" | "minimal" => Self::Low,
            "high" | "medium" => Self::High,
            "xhigh" => Self::XHigh,
            _ => {
                return Err(CodecError::InvalidRequest(format!(
                    "unsupported reasoning_effort: {label}"
                )));
            }
        };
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
        let text = generation_prompt(options.reasoning_effort);
        segments.push(PromptSegment::Framing(text.to_owned()));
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
const PREAMBLE_CACHE_SLOTS: usize = 16;
const MESSAGE_CACHE_SLOTS: usize = 512;
pub(crate) const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[derive(Debug, Clone)]
struct CachedPreamble {
    hash: u64,
    effort: ReasoningEffort,
    tools: Vec<ToolDefinition>,
    tokens: Arc<[u32]>,
}

type CachedMessageHit = (Arc<[u32]>, Arc<[(usize, bool)]>);

#[derive(Debug, Clone)]
struct CachedMessage {
    hash: u64,
    keep_reasoning: bool,
    message: ChatMessage,
    tokens: Arc<[u32]>,
    /// Relative token offsets inside `tokens` where `<environment_context>` hints occurred,
    /// paired with `subtract_align` (true when `byte_pos > 0`).
    env_hints: Arc<[(usize, bool)]>,
}

#[derive(Debug, Default)]
struct TokenCacheInner {
    preambles: Vec<Option<CachedPreamble>>,
    messages: Vec<Option<CachedMessage>>,
}

/// Thread-safe, exact-equality cache for tokenized chat preambles and individual messages.
///
/// Each message in the Qwen4 chat template is framed by special control tokens that never merge
/// across message boundaries, so reusing cached per-message tokens produces bit-identical output.
#[derive(Debug, Default)]
pub struct PromptTokenCache {
    inner: Mutex<TokenCacheInner>,
    pub replies: ReplyMemory,
}

impl PromptTokenCache {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(TokenCacheInner {
                preambles: vec![None; PREAMBLE_CACHE_SLOTS],
                messages: vec![None; MESSAGE_CACHE_SLOTS],
            }),
            replies: ReplyMemory::default(),
        }
    }

    fn lookup_preamble(
        &self,
        hash: u64,
        effort: ReasoningEffort,
        tools: &[ToolDefinition],
    ) -> Option<Arc<[u32]>> {
        let slot = usize::try_from(hash).unwrap_or(0) % PREAMBLE_CACHE_SLOTS;
        let guard = self.inner.lock().ok()?;
        let entry = guard.preambles.get(slot)?.as_ref()?;
        if entry.hash == hash && entry.effort == effort && entry.tools.as_slice() == tools {
            Some(Arc::clone(&entry.tokens))
        } else {
            None
        }
    }

    fn store_preamble(
        &self,
        hash: u64,
        effort: ReasoningEffort,
        tools: &[ToolDefinition],
        tokens: Arc<[u32]>,
    ) {
        let slot = usize::try_from(hash).unwrap_or(0) % PREAMBLE_CACHE_SLOTS;
        if let Ok(mut guard) = self.inner.lock() {
            if guard.preambles.len() != PREAMBLE_CACHE_SLOTS {
                guard.preambles.resize(PREAMBLE_CACHE_SLOTS, None);
            }
            guard.preambles[slot] = Some(CachedPreamble {
                hash,
                effort,
                tools: tools.to_vec(),
                tokens,
            });
        }
    }

    fn lookup_message(
        &self,
        hash: u64,
        keep_reasoning: bool,
        message: &ChatMessage,
    ) -> Option<CachedMessageHit> {
        let slot = usize::try_from(hash).unwrap_or(0) % MESSAGE_CACHE_SLOTS;
        let guard = self.inner.lock().ok()?;
        let entry = guard.messages.get(slot)?.as_ref()?;
        if entry.hash == hash
            && entry.keep_reasoning == keep_reasoning
            && message_render_eq(&entry.message, message, keep_reasoning)
        {
            Some((Arc::clone(&entry.tokens), Arc::clone(&entry.env_hints)))
        } else {
            None
        }
    }

    fn store_message(
        &self,
        hash: u64,
        keep_reasoning: bool,
        message: &ChatMessage,
        tokens: Arc<[u32]>,
        env_hints: Arc<[(usize, bool)]>,
    ) {
        let slot = usize::try_from(hash).unwrap_or(0) % MESSAGE_CACHE_SLOTS;
        if let Ok(mut guard) = self.inner.lock() {
            if guard.messages.len() != MESSAGE_CACHE_SLOTS {
                guard.messages.resize(MESSAGE_CACHE_SLOTS, None);
            }
            guard.messages[slot] = Some(CachedMessage {
                hash,
                keep_reasoning,
                message: message.clone(),
                tokens,
                env_hints,
            });
        }
    }
}

pub(crate) fn fnv_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn fnv_str(h: u64, s: &str) -> u64 {
    let h = fnv_bytes(h, &s.len().to_le_bytes());
    fnv_bytes(h, s.as_bytes())
}

fn hash_preamble(effort: ReasoningEffort, tools: &[ToolDefinition]) -> u64 {
    let mut h = fnv_str(FNV_OFFSET, effort.as_str());
    h = fnv_bytes(h, &tools.len().to_le_bytes());
    for t in tools {
        h = fnv_str(h, &t.tool_type);
        h = fnv_str(h, &t.function.name);
        if let Some(desc) = &t.function.description {
            h = fnv_str(h, desc);
        }
        if let Some(params) = &t.function.parameters {
            h = fnv_str(h, &params.to_string());
        }
    }
    h
}

fn hash_message(message: &ChatMessage, keep_reasoning: bool) -> u64 {
    let mut h = fnv_bytes(FNV_OFFSET, &[u8::from(keep_reasoning)]);
    h = fnv_str(h, &message.role);
    match &message.content {
        None => h = fnv_bytes(h, &[0]),
        Some(MessageContent::Text(s)) => {
            h = fnv_bytes(h, &[1]);
            h = fnv_str(h, s);
        }
        Some(MessageContent::Parts(parts)) => {
            h = fnv_bytes(h, &[2]);
            h = fnv_bytes(h, &parts.len().to_le_bytes());
            for p in parts {
                h = fnv_str(h, &p.part_type);
                if let Some(t) = &p.text {
                    h = fnv_str(h, t);
                }
            }
        }
    }
    if keep_reasoning {
        if let Some(r) = &message.reasoning_content {
            h = fnv_bytes(h, &[3]);
            h = fnv_str(h, r);
        }
        if let Some(r) = &message.reasoning {
            h = fnv_bytes(h, &[4]);
            h = fnv_str(h, r);
        }
    }
    if let Some(calls) = &message.tool_calls {
        h = fnv_bytes(h, &[5]);
        h = fnv_bytes(h, &calls.len().to_le_bytes());
        for c in calls {
            h = fnv_str(h, &c.function.name);
            h = fnv_str(h, &c.function.arguments);
        }
    }
    h
}

fn message_render_eq(a: &ChatMessage, b: &ChatMessage, keep_reasoning: bool) -> bool {
    a.role == b.role
        && a.content == b.content
        && a.tool_calls == b.tool_calls
        && (!keep_reasoning
            || (a.reasoning_content == b.reasoning_content && a.reasoning == b.reasoning))
}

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
    encode_chat_prompt_cached(tokenizer, None, messages, tools, options)
}

pub fn encode_chat_prompt_cached(
    tokenizer: &Tokenizer,
    cache: Option<&PromptTokenCache>,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    options: TemplateOptions,
) -> Result<EncodedPrompt, CodecError> {
    assert!(tokenizer.vocab_size() > 0);
    if tokenizer.format() == ChatFormat::Inkling {
        let (segments, marks) = crate::inkling::render(messages, tools, options)?;
        // The model writes the header of its message itself, so there is no generation prompt.
        let mut replies = cache.map(|c| ReplyEncoder::new(&c.replies, &[]));
        let mut tokens = Vec::new();
        let mut hints = Vec::with_capacity(MAX_CHECKPOINT_HINTS);
        let mut start = 0;
        for mark in marks {
            let (Mark::Reusable(end) | Mark::Reply(Range { start: end, .. })) = mark;
            encode_segments_into(
                tokenizer,
                &segments[start..end],
                &mut tokens,
                &mut hints,
                None,
            );
            start = end;
            match (mark, &mut replies) {
                (Mark::Reusable(_), _) => push_aligned_hint(&mut hints, tokens.len()),
                (Mark::Reply(reply), Some(replies)) => {
                    if replies.append(tokenizer, &segments[reply.clone()], &mut tokens) {
                        start = reply.end;
                    }
                }
                (Mark::Reply(_), None) => {}
            }
        }
        encode_segments_into(tokenizer, &segments[start..], &mut tokens, &mut hints, None);
        return Ok(finish_prompt(tokens, hints));
    }
    let ordered = reorder_tool_result_runs(messages);
    assert_eq!(ordered.len(), messages.len());
    let last_user_idx = find_last_user_index(&ordered);
    let mut token_ids = Vec::with_capacity(messages.len() * 64 + 64);
    let mut hints = Vec::with_capacity(MAX_CHECKPOINT_HINTS);
    let generation_prompt = tokenizer.encode(generation_prompt(options.reasoning_effort), true);
    let mut replies = cache.map(|c| ReplyEncoder::new(&c.replies, &generation_prompt));

    // 1. System preamble + tools (cached by exact effort + tool definitions)
    if let Some(cache) = cache {
        let pre_hash = hash_preamble(options.reasoning_effort, tools);
        if let Some(cached) = cache.lookup_preamble(pre_hash, options.reasoning_effort, tools) {
            token_ids.extend_from_slice(&cached);
        } else {
            let mut preamble = Vec::with_capacity(tools.len() * 2 + 4);
            push_system_preamble(&mut preamble, tools, options.reasoning_effort)?;
            let start = token_ids.len();
            encode_segments_into(tokenizer, &preamble, &mut token_ids, &mut hints, None);
            let cached: Arc<[u32]> = Arc::from(&token_ids[start..]);
            cache.store_preamble(pre_hash, options.reasoning_effort, tools, cached);
        }
    } else {
        let mut preamble = Vec::with_capacity(tools.len() * 2 + 4);
        push_system_preamble(&mut preamble, tools, options.reasoning_effort)?;
        encode_segments_into(tokenizer, &preamble, &mut token_ids, &mut hints, None);
    }

    // 2. Messages (each message is framed by special tokens, so cached tokens compose identically)
    let mut saw_non_system = false;
    let mut msg_segments = Vec::with_capacity(8);
    let mut rel_env_hints = Vec::new();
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
        if message.role == "assistant"
            && let Some(replies) = &mut replies
        {
            msg_segments.clear();
            render_message_segments(&mut msg_segments, message, keep_reasoning)?;
            if replies.append(tokenizer, &msg_segments, &mut token_ids) {
                continue;
            }
        }
        if let Some(cache) = cache {
            let msg_hash = hash_message(message, keep_reasoning);
            if let Some((cached_toks, cached_hints)) =
                cache.lookup_message(msg_hash, keep_reasoning, message)
            {
                let base = token_ids.len();
                for &(rel, sub_align) in cached_hints.iter() {
                    let pos = base.saturating_add(rel);
                    let raw = if sub_align {
                        pos.saturating_sub(CHECKPOINT_ALIGN_TOKENS)
                    } else {
                        pos
                    };
                    push_aligned_hint(&mut hints, raw);
                }
                token_ids.extend_from_slice(&cached_toks);
                continue;
            }
            msg_segments.clear();
            render_message_segments(&mut msg_segments, message, keep_reasoning)?;
            let start = token_ids.len();
            rel_env_hints.clear();
            encode_segments_into(
                tokenizer,
                &msg_segments,
                &mut token_ids,
                &mut hints,
                Some((start, &mut rel_env_hints)),
            );
            let cached_toks: Arc<[u32]> = Arc::from(&token_ids[start..]);
            let cached_hints: Arc<[(usize, bool)]> = Arc::from(rel_env_hints.as_slice());
            cache.store_message(msg_hash, keep_reasoning, message, cached_toks, cached_hints);
        } else {
            msg_segments.clear();
            render_message_segments(&mut msg_segments, message, keep_reasoning)?;
            encode_segments_into(tokenizer, &msg_segments, &mut token_ids, &mut hints, None);
        }
    }

    if options.add_generation_prompt {
        token_ids.extend_from_slice(&generation_prompt);
    }
    assert!(!token_ids.is_empty());
    Ok(finish_prompt(token_ids, hints))
}

fn generation_prompt(effort: ReasoningEffort) -> &'static str {
    if effort == ReasoningEffort::Off {
        "<|im_start|>assistant\n<think></think>"
    } else {
        "<|im_start|>assistant\n<think>"
    }
}

fn finish_prompt(tokens: Vec<u32>, mut hints: Vec<u32>) -> EncodedPrompt {
    let prompt_len = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
    hints.retain(|&h| h >= 32 && h < prompt_len);
    hints.sort_unstable();
    hints.dedup();
    hints.truncate(MAX_CHECKPOINT_HINTS);
    EncodedPrompt {
        tokens,
        checkpoint_hints: hints,
    }
}

fn encode_segments_into(
    tokenizer: &Tokenizer,
    segments: &[PromptSegment],
    token_ids: &mut Vec<u32>,
    hints: &mut Vec<u32>,
    mut rel_hints: Option<(usize, &mut Vec<(usize, bool)>)>,
) {
    let start_len = token_ids.len();
    for seg in segments {
        match seg {
            PromptSegment::Framing(text) => tokenizer.encode_into(text, true, token_ids),
            PromptSegment::Data(text) => {
                if let Some(byte_pos) = text.find(ENV_CONTEXT_TAG) {
                    if byte_pos == 0 {
                        let abs = token_ids.len();
                        push_aligned_hint(hints, abs);
                        if let Some((base, ref mut rel)) = rel_hints {
                            rel.push((abs - base, false));
                        }
                        tokenizer.encode_into(text, false, token_ids);
                    } else if matches!(text.as_bytes()[byte_pos - 1], b'\n' | b'\r') {
                        // CR/LF is a guaranteed pretoken boundary before '<', avoiding double-encoding.
                        tokenizer.encode_into(&text[..byte_pos], false, token_ids);
                        let abs = token_ids.len();
                        let safe = abs.saturating_sub(CHECKPOINT_ALIGN_TOKENS);
                        push_aligned_hint(hints, safe);
                        if let Some((base, ref mut rel)) = rel_hints {
                            rel.push((abs - base, true));
                        }
                        tokenizer.encode_into(&text[byte_pos..], false, token_ids);
                    } else {
                        let mut before = Vec::new();
                        tokenizer.encode_into(&text[..byte_pos], false, &mut before);
                        let abs = token_ids.len().saturating_add(before.len());
                        let safe = abs.saturating_sub(CHECKPOINT_ALIGN_TOKENS);
                        push_aligned_hint(hints, safe);
                        if let Some((base, ref mut rel)) = rel_hints {
                            rel.push((abs - base, true));
                        }
                        tokenizer.encode_into(text, false, token_ids);
                    }
                } else {
                    tokenizer.encode_into(text, false, token_ids);
                }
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
    for (arg_name, arg_value) in &arg_map.0 {
        segments.push(PromptSegment::Framing("<parameter=".to_owned()));
        segments.push(PromptSegment::Data(arg_name.clone()));
        segments.push(PromptSegment::Framing(">\n".to_owned()));
        let rendered_val = if arg_value.get().starts_with('"') {
            serde_json::from_str::<String>(arg_value.get())?
        } else {
            arg_value.get().to_owned()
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

fn parse_tool_arguments(raw: &str) -> Result<OrderedArgs, CodecError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return Ok(OrderedArgs::default());
    }
    if !trimmed.starts_with('{') {
        return Err(CodecError::InvalidRequest(
            "tool_call arguments must be a json object".to_owned(),
        ));
    }
    Ok(serde_json::from_str(trimmed)?)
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
