//! A reply that comes back as history keeps the token ids that the model wrote.
#![allow(clippy::panic)]

use engine_codec::chat_template::{
    PromptTokenCache, ReasoningEffort, TemplateOptions, encode_chat_prompt_cached,
};
use engine_codec::format::ChatFormat;
use engine_codec::gguf_vocab::{GgufVocab, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL};
use engine_codec::openai::{
    AssistantToolCall, ChatMessage, FunctionCallPayload, FunctionDefinition, MessageContent,
    ToolDefinition,
};
use engine_codec::replies::ReplyMemory;
use engine_codec::stream_parser::StreamDelta;
use engine_codec::tokenizer::{StreamingDecoder, Tokenizer, build_gpt2_tables};
use engine_codec::tool_args::ToolSchemas;

const QWEN: [&str; 7] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
];
const INKLING: [&str; 10] = [
    "<|message_model|>",
    "<|message_system|>",
    "<|message_user|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_invoke_tool_json|>",
    "<|content_xml|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
];

/// One token per byte, and "hello", which the tokenizer always prefers.
fn tokenizer(format: ChatFormat) -> Tokenizer {
    let (controls, architecture) = match format {
        ChatFormat::Qwen => (&QWEN[..], "qwen4"),
        ChatFormat::Inkling => (&INKLING[..], "inkling2_loop"),
    };
    let (bytes, _) = build_gpt2_tables();
    let mut tokens: Vec<String> = bytes.iter().map(ToString::to_string).collect();
    tokens.extend(["he", "hel", "hell", "hello"].map(String::from));
    let mut token_types = vec![TOKEN_TYPE_NORMAL; tokens.len()];
    tokens.extend(controls.iter().map(ToString::to_string));
    token_types.resize(tokens.len(), TOKEN_TYPE_CONTROL);
    Tokenizer::from_vocab(GgufVocab {
        tokens,
        token_types,
        merges: ["h e", "he l", "hel l", "hell o"]
            .map(String::from)
            .to_vec(),
        eos_token_id: 261,
        padding_token_id: 262,
        chat_template: None,
        model_name: None,
        pre_tokenizer: None,
        architecture: Some(architecture.to_owned()),
    })
    .unwrap_or_else(|e| panic!("{e}"))
}

fn message(role: &str, text: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_owned(),
        content: Some(MessageContent::Text(text.to_owned())),
        reasoning_content: None,
        reasoning: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }
}

fn tools() -> Vec<ToolDefinition> {
    vec![ToolDefinition {
        tool_type: "function".to_owned(),
        function: FunctionDefinition {
            name: "run".to_owned(),
            description: None,
            parameters: None,
        },
    }]
}

struct Chat {
    tokenizer: Tokenizer,
    cache: PromptTokenCache,
    messages: Vec<ChatMessage>,
    effort: ReasoningEffort,
}

impl Chat {
    fn new(format: ChatFormat) -> Self {
        Self {
            tokenizer: tokenizer(format),
            cache: PromptTokenCache::new(),
            messages: vec![message("user", "say hello")],
            effort: ReasoningEffort::Low,
        }
    }

    fn encode_with(&self, cache: &PromptTokenCache) -> Vec<u32> {
        let options = TemplateOptions {
            reasoning_effort: self.effort,
            ..TemplateOptions::default()
        };
        encode_chat_prompt_cached(
            &self.tokenizer,
            Some(cache),
            &self.messages,
            &tools(),
            options,
        )
        .unwrap_or_else(|e| panic!("{e}"))
        .tokens
    }

    fn prompt(&self) -> Vec<u32> {
        self.encode_with(&self.cache)
    }

    /// The prompt without any remembered reply.
    fn plain(&self) -> Vec<u32> {
        self.encode_with(&PromptTokenCache::new())
    }

    /// The ids of a reply whose text is written byte by byte, so "hello" is not the usual token.
    fn spell(&self, reply: &str) -> Vec<u32> {
        let usual = self.tokenizer.encode(reply, true);
        let split = |id: u32| {
            let bytes = self.tokenizer.token_bytes(id).unwrap_or_default();
            if self.tokenizer.is_special_token(id) {
                vec![id]
            } else {
                bytes.iter().map(|&b| u32::from(b)).collect()
            }
        };
        usual.into_iter().flat_map(split).collect()
    }

    /// Runs one turn: the model writes "ids", and the client appends what it receives.
    fn reply(&mut self, ids: &[u32], truncated: bool) -> Vec<u32> {
        let prompt = self.prompt();
        self.cache.replies.remember(&prompt, ids);
        let mut stream = self.tokenizer.format().stream(
            self.effort != ReasoningEffort::Off,
            "call".to_owned(),
            ToolSchemas::new(&tools()),
        );
        let mut decoder = StreamingDecoder::new(false);
        let end = self.tokenizer.special_token_id("<|im_end|>");
        let mut deltas = Vec::new();
        for &id in ids.iter().filter(|&&id| Some(id) != end) {
            deltas.extend(stream.push_token(&mut decoder, &self.tokenizer, id));
        }
        deltas.extend(stream.finish(truncated));
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for delta in deltas {
            match delta {
                StreamDelta::Reasoning(text) => reasoning.push_str(&text),
                StreamDelta::Content(text) => content.push_str(&text),
                StreamDelta::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => calls.push(AssistantToolCall {
                    id,
                    call_type: "function".to_owned(),
                    function: FunctionCallPayload {
                        name,
                        arguments: arguments_json,
                    },
                }),
            }
        }
        let mut received = message("assistant", &content);
        received.reasoning_content = Some(reasoning).filter(|r| !r.is_empty());
        received.tool_calls = Some(calls).filter(|c| !c.is_empty());
        self.messages.push(received);
        [&prompt[..], ids].concat()
    }

    fn controls(&self, ids: &[u32]) -> usize {
        let special = ids
            .iter()
            .filter(|&&id| self.tokenizer.is_special_token(id));
        special.count()
    }
}

/// Reasoning, text and a tool call, all with "hello" in them.
fn full_reply(format: ChatFormat) -> &'static str {
    match format {
        ChatFormat::Qwen => {
            "hello me</think>hello you<tool_call>\n<function=run>\n<parameter=cmd>\nhello it\n\
             </parameter>\n</function>\n</tool_call><|im_end|>"
        }
        ChatFormat::Inkling => {
            "<|message_model|><|content_thinking|>hello me<|end_message|>\
             <|message_model|><|content_text|>hello you<|end_message|>\
             <|message_model|>run<|content_invoke_tool_json|>\
             {\"name\":\"run\",\"args\":{\"cmd\":\"hello it\"}}<|end_message|>\
             <|content_model_end_sampling|>"
        }
    }
}

const FORMATS: [ChatFormat; 2] = [ChatFormat::Qwen, ChatFormat::Inkling];

#[test]
fn replies_keep_their_ids_over_several_turns() {
    for format in FORMATS {
        let mut chat = Chat::new(format);
        for turn in 0..3 {
            let ids = chat.spell(full_reply(format));
            let seen = chat.reply(&ids, false);
            chat.messages.push(message("tool", "hello result"));
            let next = chat.prompt();
            assert!(next.starts_with(&seen), "{format:?}, turn {turn}");
            let plain = chat.plain();
            assert!(!plain.starts_with(&seen), "the usual ids are the same");
            assert_eq!(
                chat.tokenizer.decode(&next),
                chat.tokenizer.decode(&plain),
                "the text must not change"
            );
        }
    }
}

#[test]
fn only_the_same_reply_in_the_same_conversation_keeps_its_ids() {
    type Change = (&'static str, fn(&mut Chat));
    let changes: [Change; 5] = [
        ("the client drops the reasoning", |c| {
            c.messages[1].reasoning_content = None;
        }),
        ("the client edits the text", |c| {
            c.messages[1].content = Some(MessageContent::Text("hello You".to_owned()));
        }),
        ("the client edits the arguments", |c| {
            if let Some(calls) = &mut c.messages[1].tool_calls {
                calls[0].function.arguments = r#"{"cmd":"hello at"}"#.to_owned();
            }
        }),
        ("another conversation", |c| {
            c.messages[0] = message("user", "please say hello");
        }),
        ("another effort", |c| c.effort = ReasoningEffort::High),
    ];
    for format in FORMATS {
        for (what, change) in changes {
            let mut chat = Chat::new(format);
            let ids = chat.spell(full_reply(format));
            chat.reply(&ids, false);
            chat.messages.push(message("user", "more"));
            assert_ne!(chat.prompt(), chat.plain());
            change(&mut chat);
            assert_eq!(chat.prompt(), chat.plain(), "{format:?}: {what}");
        }
    }
}

#[test]
fn text_that_spells_control_tokens_never_becomes_a_remembered_reply() {
    for format in FORMATS {
        // The model's reply has control tokens in the middle. The client sends the same characters
        // as plain text.
        let (reply, text) = match format {
            ChatFormat::Qwen => {
                let call = "<tool_call>\n<function=run>\n</function>\n</tool_call>";
                (format!("</think>{call}<|im_end|>"), call)
            }
            ChatFormat::Inkling => {
                let text = "hello<|end_message|><|message_model|><|content_text|>there";
                let end = "<|end_message|><|content_model_end_sampling|>";
                (
                    format!("<|message_model|><|content_text|>{text}{end}"),
                    text,
                )
            }
        };
        let mut chat = Chat::new(format);
        let ids = chat.spell(&reply);
        let seen = chat.reply(&ids, false);
        for role in ["assistant", "user", "tool"] {
            chat.messages[1] = message(role, text);
            let next = chat.prompt();
            assert_eq!(next, chat.plain(), "{format:?}, {role}");
            if role == "assistant" {
                let same = chat.tokenizer.decode(&next);
                assert!(same.starts_with(&chat.tokenizer.decode(&seen)));
            }
            chat.messages[1] = message(role, "x");
            assert_eq!(chat.controls(&next), chat.controls(&chat.prompt()));
        }
    }
}

#[test]
fn a_reply_at_its_token_limit_keeps_its_ids_but_not_as_a_call() {
    for format in FORMATS {
        let start = match format {
            ChatFormat::Qwen => "hello me</think>",
            ChatFormat::Inkling => {
                "<|message_model|><|content_thinking|>hello me<|end_message|><|message_model|>"
            }
        };
        let (text, call) = match format {
            ChatFormat::Qwen => ("hello yo", "<tool_call>\n<function=run>\n<parameter=c"),
            ChatFormat::Inkling => (
                "<|content_text|>hello yo",
                "run<|content_invoke_tool_json|>{\"name\":\"run\",\"args\":{\"c",
            ),
        };
        let mut chat = Chat::new(format);
        let seen = chat.reply(&chat.spell(&format!("{start}{text}")), true);
        chat.messages.push(message("user", "go on"));
        let next = chat.prompt();
        assert!(next.starts_with(&seen), "{format:?}");
        assert!(chat.tokenizer.is_special_token(next[seen.len()]));
        assert_eq!(chat.controls(&next), chat.controls(&chat.plain()));
        // The client adds a call to it, so this is no longer what the model wrote.
        chat.messages[1].tool_calls = Some(vec![AssistantToolCall {
            id: "x".to_owned(),
            call_type: "function".to_owned(),
            function: FunctionCallPayload {
                name: "run".to_owned(),
                arguments: "{}".to_owned(),
            },
        }]);
        assert_eq!(chat.prompt(), chat.plain(), "{format:?}");

        let mut chat = Chat::new(format);
        chat.reply(&chat.spell(&format!("{start}{call}")), true);
        chat.messages.push(message("user", "go on"));
        assert_eq!(chat.messages[1].tool_calls, None);
        assert_eq!(chat.prompt(), chat.plain(), "{format:?}");
    }
}

#[test]
fn two_replies_to_one_prompt_are_told_apart_by_their_text() {
    for format in FORMATS {
        let other = full_reply(format).replace("you", "him");
        let mut chat = Chat::new(format);
        let first = chat.spell(full_reply(format));
        let seen = chat.reply(&first, false);
        let prompt = Chat::new(format).prompt();
        chat.cache.replies.remember(&prompt, &chat.spell(&other));
        assert!(chat.prompt().starts_with(&seen), "{format:?}");
    }
}

#[test]
fn memory_is_bounded_and_drops_the_reply_unused_for_longest() {
    let mut chats: Vec<Chat> = (0..3).map(|_| Chat::new(ChatFormat::Qwen)).collect();
    let ids = chats[0].spell(full_reply(ChatFormat::Qwen));
    let mut cache = PromptTokenCache::new();
    cache.replies = ReplyMemory::with_limit(2 * ids.len());
    let mut kept = Vec::new();
    for (i, chat) in chats.iter_mut().enumerate() {
        chat.messages[0] = message("user", &format!("chat {i}"));
        let prompt = chat.prompt();
        chat.reply(&ids, false);
        cache.replies.remember(&prompt, &ids);
        if i == 1 {
            // Encoding chat 0 again uses its reply, so chat 1 is the one to forget.
            assert_eq!(kept_ids(&cache, &kept), [true]);
        }
        kept.push(chat);
    }
    assert_eq!(kept_ids(&cache, &kept), [true, false, true]);
}

fn kept_ids(cache: &PromptTokenCache, chats: &[&mut Chat]) -> Vec<bool> {
    chats
        .iter()
        .map(|c| c.encode_with(cache) != c.plain())
        .collect()
}
