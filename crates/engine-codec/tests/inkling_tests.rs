#![allow(clippy::panic)]

use engine_codec::chat_template::{
    ReasoningEffort, TemplateOptions, encode_chat_prompt, encode_chat_prompt_with_hints,
};
use engine_codec::format::ChatFormat;
use engine_codec::gguf_vocab::{GgufVocab, TOKEN_TYPE_UNUSED};
use engine_codec::openai::{ChatMessage, ToolDefinition};
use engine_codec::stream_parser::StreamDelta;
use engine_codec::tokenizer::{StreamingDecoder, Tokenizer};
use engine_codec::tool_args::ToolSchemas;
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct Fixture {
    architecture: String,
    pre: String,
    eos: u32,
    pad: u32,
    eog: Vec<u32>,
    size: usize,
    vocab: Vec<(usize, String, i32)>,
    merges: Vec<String>,
    tokenizer: Vec<TokenCase>,
    chat: Vec<ChatCase>,
}

#[derive(Deserialize)]
struct TokenCase {
    text: String,
    special: bool,
    ids: Vec<u32>,
}

#[derive(Deserialize)]
struct ChatCase {
    messages: Vec<ChatMessage>,
    tools: Vec<ToolDefinition>,
    effort: String,
    rendered: String,
    prompt_ids: Vec<u32>,
}

fn fixtures() -> Fixture {
    serde_json::from_str(include_str!("fixtures/inkling.json")).unwrap_or_else(|e| panic!("{e}"))
}

fn fixture_tokenizer(fixture: &Fixture) -> Tokenizer {
    let mut tokens = vec![String::new(); fixture.size];
    let mut token_types = vec![TOKEN_TYPE_UNUSED; fixture.size];
    for (id, token, ty) in &fixture.vocab {
        tokens[*id].clone_from(token);
        token_types[*id] = *ty;
    }
    Tokenizer::from_vocab(GgufVocab {
        tokens,
        token_types,
        merges: fixture.merges.clone(),
        eos_token_id: fixture.eos,
        padding_token_id: fixture.pad,
        chat_template: None,
        model_name: None,
        pre_tokenizer: Some(fixture.pre.clone()),
        architecture: Some(fixture.architecture.clone()),
    })
    .unwrap_or_else(|e| panic!("{e}"))
}

fn assert_reference_tokenization(tokenizer: &Tokenizer, cases: &[TokenCase]) {
    for case in cases {
        let ids = tokenizer.encode(&case.text, case.special);
        assert_eq!(ids, case.ids, "tokenize {:?}", case.text);
        assert_eq!(tokenizer.decode(&ids), case.text);
        if !case.special {
            assert!(ids.iter().all(|&id| !tokenizer.is_special_token(id)));
        }
    }
}

fn assert_reference_chat(tokenizer: &Tokenizer, cases: &[ChatCase]) {
    for (i, case) in cases.iter().enumerate() {
        let options = TemplateOptions {
            reasoning_effort: ReasoningEffort::parse_label(&case.effort)
                .unwrap_or_else(|e| panic!("{e}")),
            ..TemplateOptions::default()
        };
        assert_eq!(
            tokenizer
                .format()
                .render(&case.messages, &case.tools, options)
                .unwrap_or_else(|e| panic!("{e}")),
            case.rendered,
            "chat fixture {i}",
        );
        let tokens = encode_chat_prompt(tokenizer, &case.messages, &case.tools, options)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(tokens, case.prompt_ids, "chat prompt IDs {i}");
    }
}

#[test]
fn matches_reference_token_ids_and_jinja_without_weights() {
    let fixture = fixtures();
    let tokenizer = fixture_tokenizer(&fixture);
    assert_eq!(tokenizer.format(), ChatFormat::Inkling);
    assert_reference_tokenization(&tokenizer, &fixture.tokenizer);
    assert_reference_chat(&tokenizer, &fixture.chat);
    let (mut terminal, hidden) = tokenizer.format().controls(&tokenizer);
    terminal.sort_unstable();
    assert_eq!(terminal, fixture.eog);
    assert!(hidden.is_empty());
    println!(
        "{} tokenizer cases, {} Jinja renders and {} prompt ID comparisons",
        fixture.tokenizer.len(),
        fixture.chat.len(),
        fixture.chat.len()
    );
}

#[test]
fn matches_reference_on_optional_full_gguf_vocabulary() {
    let Some(path) = std::env::var_os("INKLING_CODEC_GGUF") else {
        return;
    };
    let fixture = fixtures();
    let tokenizer = Tokenizer::from_gguf_path(Path::new(&path)).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(tokenizer.format(), ChatFormat::Inkling);
    assert_reference_tokenization(&tokenizer, &fixture.tokenizer);
    assert_reference_chat(&tokenizer, &fixture.chat);
}

#[test]
fn cap_closes_only_the_thinking_block_then_reply_and_json_calls_stream() {
    let fixture = fixtures();
    let tokenizer = fixture_tokenizer(&fixture);
    let thinking = tokenizer
        .format()
        .thinking(&tokenizer)
        .unwrap_or_else(|| panic!("thinking controls unavailable"));
    assert!(!thinking.starts_open);
    assert_eq!(thinking.wrap_up, [thinking.close]);
    assert_eq!(tokenizer.decode(&thinking.wrap_up), "<|end_message|>");
    let mut tokens = tokenizer.encode("<|message_model|><|content_thinking|>", true);
    assert_eq!(tokens.last(), Some(&thinking.open));
    tokens.extend(tokenizer.encode("Plan 🫡 ", false));
    tokens.extend(thinking.wrap_up);
    tokens.extend(tokenizer.encode("<|message_model|><|content_text|>", true));
    tokens.extend(tokenizer.encode("Literal <|end_message|> ok!", false));
    tokens.extend(tokenizer.encode(
        "<|end_message|><|message_model|>lookup<|content_invoke_tool_json|>",
        true,
    ));
    tokens.extend(tokenizer.encode(
        r#"{"name":"lookup","args":{"q":"JSON <|end_message|> 😀"}}"#,
        false,
    ));
    tokens.extend(tokenizer.encode(
        "<|end_message|><|message_model|><|content_invoke_tool_json|>",
        true,
    ));
    tokens.extend(tokenizer.encode(r#"{"name":"clock","args":{}}"#, false));
    tokens.extend(tokenizer.encode("<|end_message|>", true));

    let mut parser = tokenizer
        .format()
        .stream(true, "call".to_owned(), ToolSchemas::default());
    let mut decoder = StreamingDecoder::new(false);
    let mut thought = String::new();
    let mut reply = String::new();
    let mut calls = Vec::new();
    for token in tokens {
        for delta in parser.push_token(&mut decoder, &tokenizer, token) {
            match delta {
                StreamDelta::Reasoning(text) => thought.push_str(&text),
                StreamDelta::Content(text) => reply.push_str(&text),
                StreamDelta::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => calls.push((id, name, arguments_json)),
            }
        }
    }
    assert!(parser.finish(false).is_empty());
    assert_eq!(thought, "Plan 🫡 ");
    assert_eq!(reply, "Literal <|end_message|> ok!");
    assert_eq!(
        calls,
        [
            (
                "call_0".to_owned(),
                "lookup".to_owned(),
                r#"{"q":"JSON <|end_message|> 😀"}"#.to_owned()
            ),
            ("call_1".to_owned(), "clock".to_owned(), "{}".to_owned()),
        ]
    );
}

#[test]
fn never_executes_incomplete_or_malformed_inkling_tool_calls() {
    let mut parser = ChatFormat::Inkling.stream(false, "call".to_owned(), ToolSchemas::default());
    let cases = [
        (r#"{"name":"clock","args":{}}"#, false),
        (r#"{"name":"clock","args":42}"#, true),
        (r#"{"name":"clock","args":{"incomplete":"#, true),
    ];
    for (json, closed) in cases {
        assert!(parser.push("<|message_model|>", true).is_empty());
        assert!(parser.push("<|content_invoke_tool_json|>", true).is_empty());
        assert!(parser.push(json, false).is_empty());
        let events = if closed {
            parser.push("<|end_message|>", true)
        } else {
            parser.finish(true)
        };
        assert_eq!(events, [StreamDelta::Content(json.to_owned())]);
    }
}

#[test]
fn hints_mark_the_shared_system_prompt_and_the_last_user_message() {
    let tokenizer = fixture_tokenizer(&fixtures());
    let message = |role: &str, text: &str| -> ChatMessage {
        serde_json::from_value(serde_json::json!({"role": role, "content": text}))
            .unwrap_or_else(|e| panic!("{e}"))
    };
    let encode = |messages: &[ChatMessage]| {
        encode_chat_prompt_with_hints(&tokenizer, messages, &[], TemplateOptions::default())
            .unwrap_or_else(|e| panic!("{e}"))
    };
    let system = message("system", &"careful ".repeat(80));
    let one = encode(&[system.clone(), message("user", "Alpha")]);
    let two = encode(&[system.clone(), message("user", "Beta")]);
    assert_eq!(one.checkpoint_hints.len(), 1);
    assert_eq!(one.checkpoint_hints, two.checkpoint_hints);
    let shared = usize::try_from(one.checkpoint_hints[0]).unwrap_or_else(|e| panic!("{e}"));
    assert!(shared.is_multiple_of(32) && shared > 64);
    assert_eq!(one.tokens[..shared], two.tokens[..shared]);

    let long = message("user", &"question ".repeat(80));
    let turns = encode(&[
        system,
        long,
        message("assistant", "Yes."),
        message("user", "Next"),
    ]);
    assert_eq!(turns.checkpoint_hints.len(), 2);
    assert_eq!(turns.checkpoint_hints[0], one.checkpoint_hints[0]);
    assert!(turns.checkpoint_hints[1] > turns.checkpoint_hints[0]);
}
