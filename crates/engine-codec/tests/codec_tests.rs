use std::io::Cursor;

use engine_codec::chat_template::{
    PromptSegment, PromptTokenCache, ReasoningEffort, TemplateOptions, encode_chat_prompt,
    encode_chat_prompt_cached, encode_chat_prompt_with_hints, render_chat_prompt,
    render_chat_segments,
};
use engine_codec::error::CodecError;
use engine_codec::gguf_vocab::{
    GgufVocab, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL, TOKEN_TYPE_UNUSED,
};
use engine_codec::openai::{
    AssistantOutput, AssistantToolCall, ChatCompletionRequest, ChatMessage, ContentPart,
    FinishReason, FunctionCallPayload, FunctionDefinition, HealthResponse, MessageContent,
    ReadyResponse, ResponsesInput, ResponsesInputItem, ResponsesReasoningConfig, ResponsesRequest,
    StatusResponse, StopCondition, ToolDefinition, Usage, build_chat_completion_response,
    build_model_list, format_sse_done, format_sse_from_stream_delta,
};
use engine_codec::responses_stream::ResponsesEncoder;
use engine_codec::stream_parser::{StreamDelta, StreamParser};
use engine_codec::tokenizer::{StreamingDecoder, Tokenizer, build_gpt2_tables, split_pretokens};
use serde_json::{Value, json};

fn build_synthetic_vocab() -> GgufVocab {
    let (b2c, _) = build_gpt2_tables();
    let mut tokens = Vec::with_capacity(270);
    let mut token_types = Vec::with_capacity(270);
    for ch in b2c {
        tokens.push(ch.to_string());
        token_types.push(TOKEN_TYPE_NORMAL);
    }
    for tok in ["he", "lo", "hel", "hello"] {
        tokens.push(tok.to_owned());
        token_types.push(TOKEN_TYPE_NORMAL);
    }
    let specials = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<tool_call>",
        "</tool_call>",
        "<think>",
        "</think>",
    ];
    for sp in specials {
        tokens.push(sp.to_owned());
        token_types.push(TOKEN_TYPE_CONTROL);
    }
    tokens.push("[PAD]".to_owned());
    token_types.push(TOKEN_TYPE_UNUSED);

    let merges = vec![
        "h e".to_owned(),
        "l o".to_owned(),
        "he l".to_owned(),
        "hel lo".to_owned(),
    ];

    assert_eq!(tokens.len(), token_types.len());
    assert_eq!(merges.len(), 4);
    GgufVocab {
        tokens,
        merges,
        token_types,
        eos_token_id: 262,
        padding_token_id: 260,
        chat_template: None,
        model_name: Some("synthetic".to_owned()),
        pre_tokenizer: Some("qwen4".to_owned()),
        architecture: None,
    }
}

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    let len = u64::try_from(s.len()).unwrap_or(0);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    assert_eq!(len, u64::try_from(s.len()).unwrap_or(u64::MAX));
    assert!(buf.len() >= s.len());
}

fn write_str_array_kv(buf: &mut Vec<u8>, key: &str, items: &[String]) {
    write_gguf_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    let len = u64::try_from(items.len()).unwrap_or(0);
    buf.extend_from_slice(&len.to_le_bytes());
    for item in items {
        write_gguf_str(buf, item);
    }
    assert!(!key.is_empty());
    assert_eq!(len, u64::try_from(items.len()).unwrap_or(u64::MAX));
}

fn build_synthetic_gguf_bytes() -> Vec<u8> {
    let vocab = build_synthetic_vocab();
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&7u64.to_le_bytes());

    write_gguf_str(&mut buf, "general.name");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "qwen4-test");

    write_gguf_str(&mut buf, "general.sampling.temp");
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&1.0f32.to_le_bytes());

    write_str_array_kv(&mut buf, "tokenizer.ggml.tokens", &vocab.tokens);
    write_str_array_kv(&mut buf, "tokenizer.ggml.merges", &vocab.merges);

    write_gguf_str(&mut buf, "tokenizer.ggml.token_type");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    let tok_len = u64::try_from(vocab.token_types.len()).unwrap_or(0);
    buf.extend_from_slice(&tok_len.to_le_bytes());
    for ty in &vocab.token_types {
        buf.extend_from_slice(&ty.to_le_bytes());
    }

    write_gguf_str(&mut buf, "tokenizer.ggml.eos_token_id");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&vocab.eos_token_id.to_le_bytes());

    write_gguf_str(&mut buf, "tokenizer.ggml.padding_token_id");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&vocab.padding_token_id.to_le_bytes());

    assert!(buf.starts_with(b"GGUF"));
    assert!(buf.len() > 24);
    buf
}

#[test]
fn gguf_parser_valid_and_errors() -> Result<(), CodecError> {
    let raw = build_synthetic_gguf_bytes();
    let parsed = GgufVocab::load_from_reader(Cursor::new(&raw))?;
    assert_eq!(parsed.vocab_size(), 268);
    assert_eq!(parsed.eos_token_id, 262);
    assert_eq!(parsed.padding_token_id, 260);
    assert_eq!(parsed.model_name.as_deref(), Some("qwen4-test"));
    assert_eq!(parsed.control_tokens().len(), 7);
    assert!(parsed.is_special_token(262));
    assert!(!parsed.is_special_token(0));

    let bad_magic = GgufVocab::load_from_reader(Cursor::new(b"NOPE\x03\x00\x00\x00"));
    assert!(matches!(bad_magic, Err(CodecError::InvalidGguf(_))));

    let mut bad_ver = Vec::new();
    bad_ver.extend_from_slice(b"GGUF");
    bad_ver.extend_from_slice(&2u32.to_le_bytes());
    bad_ver.extend_from_slice(&0u64.to_le_bytes());
    bad_ver.extend_from_slice(&0u64.to_le_bytes());
    assert!(matches!(
        GgufVocab::load_from_reader(Cursor::new(bad_ver)),
        Err(CodecError::InvalidGguf(_))
    ));

    let mut empty_kv = Vec::new();
    empty_kv.extend_from_slice(b"GGUF");
    empty_kv.extend_from_slice(&3u32.to_le_bytes());
    empty_kv.extend_from_slice(&0u64.to_le_bytes());
    empty_kv.extend_from_slice(&0u64.to_le_bytes());
    assert!(matches!(
        GgufVocab::load_from_reader(Cursor::new(empty_kv)),
        Err(CodecError::MissingMetadata(_))
    ));
    Ok(())
}

#[test]
fn tokenizer_pretokenization_and_streaming_utf8() -> Result<(), CodecError> {
    let (b2c, c2b) = build_gpt2_tables();
    for byte in 0..=255u8 {
        let ch = b2c[usize::from(byte)];
        let back = c2b[usize::try_from(u32::from(ch)).unwrap_or(0)];
        assert_eq!(back, u16::from(byte));
    }

    assert_eq!(
        split_pretokens("don't YOU'RE 123"),
        vec!["don", "'t", " YOU", "'RE", " ", "1", "2", "3"]
    );
    assert_eq!(split_pretokens("   !"), vec!["  ", " !"]);
    assert_eq!(split_pretokens("  \n\n  hi"), vec!["  \n\n", " ", " hi"]);

    let tok = Tokenizer::from_vocab(build_synthetic_vocab())?;
    let merged = tok.encode("hello", false);
    assert_eq!(merged.len(), 1);
    assert_eq!(tok.decode(&merged), "hello");

    let sample = "hello 🦀 日本語 café";
    let ids = tok.encode(sample, false);
    let mut dec = StreamingDecoder::new(false);
    let mut out = String::new();
    for &id in &ids {
        let piece = dec.push_token(&tok, id);
        assert!(!piece.contains('\u{FFFD}'));
        out.push_str(&piece);
    }
    out.push_str(&dec.finish());
    assert_eq!(out, sample);

    let with_ctrl = tok.encode("<|im_start|>hello<|im_end|>", true);
    assert_eq!(tok.decode_skip_special(&with_ctrl), "hello");
    let no_ctrl = tok.encode("<|im_start|>hello<|im_end|>", false);
    for id in &no_ctrl {
        assert!(!tok.is_special_token(*id));
    }
    Ok(())
}

fn simple_msg(role: &str, text: &str, reasoning: Option<&str>) -> ChatMessage {
    assert!(!role.is_empty());
    assert!(!text.is_empty());
    ChatMessage {
        role: role.to_owned(),
        content: Some(MessageContent::Text(text.to_owned())),
        reasoning_content: reasoning.map(ToOwned::to_owned),
        reasoning: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }
}

#[test]
fn chat_template_efforts_developer_and_preserve_thinking() -> Result<(), CodecError> {
    assert_eq!(ReasoningEffort::resolve(None, None)?, ReasoningEffort::High);
    assert_eq!(
        ReasoningEffort::resolve(None, Some(false))?,
        ReasoningEffort::Off
    );
    assert_eq!(
        ReasoningEffort::resolve(Some("xhigh"), Some(true))?,
        ReasoningEffort::XHigh
    );
    assert!(ReasoningEffort::resolve(Some("off"), Some(true)).is_err());
    assert!(ReasoningEffort::resolve(Some("low"), Some(false)).is_err());
    // Names from OpenAI's API that nc and other clients send.
    assert_eq!(
        ReasoningEffort::resolve(Some("none"), Some(false))?,
        ReasoningEffort::Off
    );
    assert_eq!(
        ReasoningEffort::resolve(Some("minimal"), None)?,
        ReasoningEffort::Low
    );
    assert_eq!(
        ReasoningEffort::resolve(Some("medium"), None)?,
        ReasoningEffort::High
    );
    assert!(ReasoningEffort::resolve(Some("none"), Some(true)).is_err());
    assert!(ReasoningEffort::resolve(Some("extreme"), None).is_err());

    let msgs = vec![
        simple_msg("developer", "Rule 1", None),
        simple_msg("user", "First", None),
        simple_msg("assistant", "Ans 1", Some("Old thought")),
        simple_msg("user", "Second", None),
    ];

    let opts_off = TemplateOptions {
        reasoning_effort: ReasoningEffort::Off,
        add_generation_prompt: true,
        preserve_thinking: false,
    };
    let rendered = render_chat_prompt(&msgs, &[], opts_off)?;
    assert!(rendered.contains("<|im_start|>system\nRule 1<|im_end|>\n"));
    assert!(!rendered.contains("Old thought"));
    assert!(rendered.ends_with("<|im_start|>assistant\n<think></think>"));

    let tok = Tokenizer::from_vocab(build_synthetic_vocab())?;
    let segs = render_chat_segments(&msgs, &[], opts_off)?;
    assert!(
        segs.iter()
            .any(|s| matches!(s, PromptSegment::Data(d) if d == "Rule 1"))
    );
    let encoded = encode_chat_prompt(&tok, &msgs, &[], opts_off)?;
    assert_eq!(tok.decode(&encoded), rendered);
    Ok(())
}

#[test]
fn stream_parser_edge_cases_and_code_preservation() -> Result<(), CodecError> {
    let mut no_think = StreamParser::new(false);
    assert!(!no_think.is_in_think());
    let d1 = no_think.push("Hello world");
    assert_eq!(d1, vec![StreamDelta::Content("Hello world".to_owned())]);

    let mut parser = StreamParser::new(true);
    let payload = "Plan</think>Intro<tool_call>\n<function=write_file>\n<parameter=code>\n\
                   fn main() {\n    let x = 1;\n\n    println!(\"{x}\");\n}\n</parameter>\n\
                   <parameter=overwrite>\nfalse\n</parameter>\n</function>\n</tool_call>\
                   <tool_call>\n{\"name\":\"ping\",\"arguments\":{\"n\":3}}\n</tool_call>";
    let mut calls = Vec::new();
    let mut content = String::new();
    for ch in payload.chars() {
        let mut buf = [0u8; 4];
        for d in parser.push(ch.encode_utf8(&mut buf)) {
            match d {
                StreamDelta::Content(c) => content.push_str(&c),
                StreamDelta::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => calls.push((id, name, arguments_json)),
                StreamDelta::Reasoning(_) => {}
            }
        }
    }
    assert!(parser.finish().is_empty());
    assert_eq!(content, "Intro");
    assert_eq!(calls.len(), 2);
    let v0: Value = serde_json::from_str(&calls[0].2)?;
    assert_eq!(
        v0["code"],
        json!("fn main() {\n    let x = 1;\n\n    println!(\"{x}\");\n}")
    );
    assert_eq!(v0["overwrite"], json!(false));
    assert_eq!(calls[1].0, "call_1");
    assert_eq!(calls[1].1, "ping");

    let mut unclosed = StreamParser::new(true);
    let mut flushed = unclosed.push("partial</th");
    flushed.extend(unclosed.finish());
    let combined: String = flushed
        .into_iter()
        .filter_map(|d| match d {
            StreamDelta::Reasoning(s) => Some(s),
            StreamDelta::Content(_) | StreamDelta::ToolCall { .. } => None,
        })
        .collect();
    assert_eq!(combined, "partial</th");
    Ok(())
}

fn sample_responses_request() -> Result<ResponsesRequest, CodecError> {
    let req = ResponsesRequest {
        model: "qwen4-35b-a3b".to_owned(),
        input: ResponsesInput::Items(vec![
            ResponsesInputItem {
                item_type: Some("message".to_owned()),
                role: Some("user".to_owned()),
                content: Some(MessageContent::Parts(vec![ContentPart {
                    part_type: "input_text".to_owned(),
                    text: Some("Run tool".to_owned()),
                }])),
                call_id: None,
                name: None,
                arguments: None,
                output: None,
                summary: None,
            },
            ResponsesInputItem {
                item_type: Some("function_call".to_owned()),
                role: None,
                content: None,
                call_id: Some("c1".to_owned()),
                name: Some("ls".to_owned()),
                arguments: Some("{}".to_owned()),
                output: None,
                summary: None,
            },
            ResponsesInputItem {
                item_type: Some("function_call_output".to_owned()),
                role: None,
                content: None,
                call_id: Some("c1".to_owned()),
                name: None,
                arguments: None,
                output: Some(MessageContent::Text("Cargo.toml".to_owned())),
                summary: None,
            },
        ]),
        instructions: Some("Sys".to_owned()),
        tools: Some(vec![
            json!({"type":"function","name":"ls","parameters":{"type":"object"}}),
            serde_json::to_value(ToolDefinition {
                tool_type: "function".to_owned(),
                function: FunctionDefinition {
                    name: "cat".to_owned(),
                    description: None,
                    parameters: None,
                },
            })?,
        ]),
        tool_choice: None,
        max_output_tokens: Some(512),
        temperature: Some(0.2),
        top_p: None,
        top_k: None,
        stream: Some(false),
        reasoning: Some(ResponsesReasoningConfig {
            effort: Some("xhigh".to_owned()),
        }),
        reasoning_effort: None,
        enable_thinking: None,
        thinking_budget: None,
        seed: None,
        previous_response_id: None,
    };
    assert_eq!(req.model, "qwen4-35b-a3b");
    assert_eq!(req.max_output_tokens, Some(512));
    Ok(req)
}

#[test]
fn openai_chat_and_responses_adapter() -> Result<(), CodecError> {
    let raw_chat = json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 64,
        "max_completion_tokens": 256,
        "stop": ["END", "STOP"],
        "stream": true
    });
    let chat_req: ChatCompletionRequest = serde_json::from_value(raw_chat)?;
    assert_eq!(chat_req.effective_max_tokens(), Some(256));
    assert_eq!(chat_req.stop_sequences(), vec!["END", "STOP"]);
    assert_eq!(
        StopCondition::Single("X".to_owned()),
        serde_json::from_str::<StopCondition>("\"X\"")?
    );

    let resp_req = sample_responses_request()?;
    let adapted = resp_req.to_chat_request()?;
    assert_eq!(adapted.messages.len(), 4);
    assert_eq!(adapted.reasoning_effort.as_deref(), Some("xhigh"));
    assert_eq!(adapted.tools.as_ref().map(Vec::len), Some(2));
    Ok(())
}

#[test]
fn openai_sse_responses_and_health_endpoints() -> Result<(), CodecError> {
    let mut tc_idx = 0u32;
    let tc_delta = StreamDelta::ToolCall {
        id: "call_0".to_owned(),
        name: "ls".to_owned(),
        arguments_json: "{}".to_owned(),
    };
    let sse_tc = format_sse_from_stream_delta("c", 1, "m", &mut tc_idx, &tc_delta)?;
    assert!(sse_tc.contains("\"tool_calls\""));
    assert_eq!(tc_idx, 1);
    assert_eq!(format_sse_done(), "data: [DONE]\n\n");

    let mut encoder = ResponsesEncoder::new("id2".to_owned(), 1, "m".to_owned());
    let r_events = encoder.push(&tc_delta)?;
    let names: Vec<&str> = r_events
        .lines()
        .filter_map(|l| l.strip_prefix("event: "))
        .collect();
    assert_eq!(
        names,
        [
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
        ]
    );

    let out = AssistantOutput {
        reasoning_content: Some("r".to_owned()),
        content: Some("c".to_owned()),
        tool_calls: vec![AssistantToolCall {
            id: "call_0".to_owned(),
            call_type: "function".to_owned(),
            function: FunctionCallPayload {
                name: "ls".to_owned(),
                arguments: "{}".to_owned(),
            },
        }],
        finish_reason: FinishReason::ToolCalls,
        usage: Usage::new(5, 7),
    };
    let c_resp = build_chat_completion_response("id1".to_owned(), 1, "m".to_owned(), out);
    assert_eq!(c_resp.choices[0].finish_reason, FinishReason::ToolCalls);
    let mut encoder = ResponsesEncoder::new("id2".to_owned(), 1, "m".to_owned());
    encoder.push(&StreamDelta::Reasoning("r".to_owned()))?;
    encoder.push(&StreamDelta::Content("c".to_owned()))?;
    encoder.push(&tc_delta)?;
    let (frames, r_resp) = encoder.finish(FinishReason::ToolCalls, &Usage::new(5, 7))?;
    assert_eq!(r_resp.output.len(), 3);
    assert!(frames.contains("response.completed"));

    let models = build_model_list("qwen4", 1, "local");
    assert_eq!(models.data.len(), 1);
    let health = serde_json::to_string(&HealthResponse {
        status: "ok".to_owned(),
    })?;
    let ready = serde_json::to_string(&ReadyResponse {
        ready: true,
        model: Some("qwen4".to_owned()),
    })?;
    let status = serde_json::to_string(&StatusResponse {
        status: "ok".to_owned(),
        ready: true,
        model: "qwen4".to_owned(),
        vocab_size: 248_320,
        active_requests: 0,
        uptime_seconds: 12,
    })?;
    assert!(health.contains("ok"));
    assert!(ready.contains("true"));
    assert!(status.contains("248320"));
    Ok(())
}

#[test]
fn prompt_token_cache_matches_uncached_tokens_and_hints() -> Result<(), CodecError> {
    let tok = Tokenizer::from_vocab(build_synthetic_vocab())?;
    let cache = PromptTokenCache::new();
    let tools = vec![ToolDefinition {
        tool_type: "function".to_owned(),
        function: FunctionDefinition {
            name: "read".to_owned(),
            description: Some("Read file".to_owned()),
            parameters: Some(json!({"type": "object", "properties": {"path": {"type": "string"}}})),
        },
    }];
    let base_msgs = vec![
        ChatMessage {
            role: "system".to_owned(),
            content: Some(MessageContent::Text("System guidelines ".repeat(6))),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "user".to_owned(),
            content: Some(MessageContent::Text("hello world! ".repeat(5))),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "assistant".to_owned(),
            content: Some(MessageContent::Text("Reading file.".to_owned())),
            reasoning_content: Some("Need to inspect a.rs".to_owned()),
            reasoning: None,
            tool_calls: Some(vec![AssistantToolCall {
                id: "c1".to_owned(),
                call_type: "function".to_owned(),
                function: FunctionCallPayload {
                    name: "read".to_owned(),
                    arguments: r#"{"path":"a.rs"}"#.to_owned(),
                },
            }]),
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "tool".to_owned(),
            content: Some(MessageContent::Text(
                "fn main() {}
"
                .repeat(6),
            )),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: Some("c1".to_owned()),
            name: None,
        },
    ];
    for preserve_thinking in [true, false] {
        let opts = TemplateOptions {
            reasoning_effort: ReasoningEffort::Low,
            add_generation_prompt: true,
            preserve_thinking,
        };
        for suffix in [
            "<environment_context>
cwd=/tmp
</environment_context>
Question 1",
            "Prefix line
<environment_context>
cwd=/tmp
</environment_context>
Question 2",
            "Inline!<environment_context>
cwd=/tmp
</environment_context>
Question 3",
        ] {
            let mut msgs = base_msgs.clone();
            msgs.push(ChatMessage {
                role: "user".to_owned(),
                content: Some(MessageContent::Text(suffix.to_owned())),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
            let uncached = encode_chat_prompt_with_hints(&tok, &msgs, &tools, opts)?;
            let cached_miss = encode_chat_prompt_cached(&tok, Some(&cache), &msgs, &tools, opts)?;
            let cached_hit = encode_chat_prompt_cached(&tok, Some(&cache), &msgs, &tools, opts)?;
            assert_eq!(cached_miss, uncached);
            assert_eq!(cached_hit, uncached);
        }
    }
    // Verify pretokenizer across contractions, ASCII punctuation, newlines, digits, and Unicode.
    let mixed = "It's 1234 -> foo_bar!
  	  café 🦀 日本語 'RE 'll 't";
    let joined: String = split_pretokens(mixed).into_iter().collect();
    assert_eq!(joined, mixed);
    Ok(())
}
