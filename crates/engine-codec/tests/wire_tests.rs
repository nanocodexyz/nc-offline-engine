//! Codec-level checks for the parts of the wire format that clients depend on.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use engine_codec::chat_template::{ReasoningEffort, TemplateOptions, render_chat_prompt};
use engine_codec::error::CodecError;
use engine_codec::gguf_vocab::{GgufVocab, TOKEN_TYPE_NORMAL};
use engine_codec::openai::{
    ChatCompletionDelta, ChatCompletionRequest, ResponsesRequest, SseChatChunkWriter,
    ToolDefinition, format_sse_delta, format_sse_from_stream_delta,
};
use engine_codec::stop::StopMatcher;
use engine_codec::stream_parser::{StreamDelta, StreamParser};
use engine_codec::tokenizer::{StreamingDecoder, Tokenizer, build_gpt2_tables};
use engine_codec::tool_args::ToolSchemas;
use serde_json::{Value, json};

fn chat(extra: Value) -> Result<ChatCompletionRequest, CodecError> {
    let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    if let Value::Object(extra) = extra {
        for (key, value) in extra {
            body[key] = value;
        }
    }
    let request: ChatCompletionRequest = serde_json::from_value(body)?;
    request.validate()?;
    Ok(request)
}

#[test]
fn request_validation_rejects_what_would_be_ignored() {
    for good in [
        json!({}),
        json!({"temperature": 0, "top_p": 0, "seed": -5, "n": 1}),
        json!({"temperature": 2, "top_p": 1, "max_tokens": 1, "tools": []}),
        json!({"temperature": null, "stop": null, "seed": null}),
    ] {
        assert!(chat(good.clone()).is_ok(), "{good}");
    }
    for bad in [
        json!({"messages": []}),
        json!({"max_tokens": 0}),
        json!({"max_tokens": 5, "max_completion_tokens": 0}),
        json!({"temperature": -1}),
        json!({"temperature": 1e300}),
        json!({"top_p": 1.5}),
        json!({"n": 2}),
        json!({"tools": [{"type": "function", "function": {"name": ""}}]}),
    ] {
        assert!(chat(bad.clone()).is_err(), "{bad}");
    }
}

#[test]
fn stop_matcher_gives_the_same_result_for_every_split() {
    let run = |chunks: &[&str], stops: &[&str]| {
        let mut matcher = StopMatcher::new(stops.iter().map(|s| (*s).to_owned()).collect());
        let mut out = String::new();
        for chunk in chunks {
            let (text, hit) = matcher.push(chunk);
            out.push_str(&text);
            if hit {
                return (out, true);
            }
        }
        out.push_str(&matcher.finish());
        (out, false)
    };
    let long = "ab".repeat(200) + "!";
    let cases: [(&str, &[&str], &str, bool); 7] = [
        ("one STOP two", &["STOP"], "one ", true),
        ("aaab", &["aab"], "a", true),
        ("x日本y", &["本"], "x日", true),
        ("no match ST", &["STOP"], "no match ST", false),
        ("first END then STOP", &["STOP", "END"], "first ", true),
        ("text", &[""], "text", false),
        (&format!("p{long}q"), &[&long], "p", true),
    ];
    for (text, stops, want, hit) in cases {
        for (at, _) in text.char_indices() {
            let got = run(&[&text[..at], &text[at..]], stops);
            assert_eq!(got, (want.to_owned(), hit), "{text:?} split at {at}");
        }
        let singles: Vec<String> = text.chars().map(String::from).collect();
        let singles: Vec<&str> = singles.iter().map(String::as_str).collect();
        assert_eq!(run(&singles, stops), (want.to_owned(), hit), "{text:?}");
    }
}

fn parse(text: &str, tools: &Value, truncated: bool) -> Result<Vec<StreamDelta>, CodecError> {
    let tools: Vec<ToolDefinition> = serde_json::from_value(tools.clone())?;
    let mut parser = StreamParser::with_tools(false, "call".to_owned(), ToolSchemas::new(&tools));
    let mut deltas = parser.push(text);
    deltas.extend(parser.finish_with(truncated));
    Ok(deltas)
}

fn call_arguments(deltas: &[StreamDelta]) -> Option<&str> {
    deltas.iter().find_map(|d| match d {
        StreamDelta::ToolCall { arguments_json, .. } => Some(arguments_json.as_str()),
        StreamDelta::Content(_) | StreamDelta::Reasoning(_) => None,
    })
}

#[test]
fn parameter_types_come_from_the_schema() -> Result<(), CodecError> {
    let string = json!({"type": "string"});
    let optional = json!({"anyOf": [{"type": "string"}, {"type": "null"}]});
    let either = json!({"type": ["string", "integer"]});
    let object = json!({"type": "object"});
    let choice = json!({"enum": ["1", "2"]});
    let unknown = json!({"$ref": "#/x"});
    let cases = [
        (&string, "42", json!("42")),
        (&string, "true", json!("true")),
        (&string, "null", json!("null")),
        (&string, "{\"a\": 1}", json!("{\"a\": 1}")),
        (&string, "  indented\n", json!("  indented\n")),
        (&optional, "null", Value::Null),
        (&optional, "7", json!("7")),
        (&either, "7", json!(7)),
        (&object, "{\"b\": 1, \"a\": [2]}", json!({"b": 1, "a": [2]})),
        (&object, "not json", json!("not json")),
        (&choice, "1", json!("1")),
        (&unknown, "7", json!(7)),
        (&unknown, "\"quoted\"", json!("\"quoted\"")),
    ];
    for (schema, raw, want) in cases {
        let tools = json!([{"type": "function", "function": {
            "name": "f", "parameters": {"type": "object", "properties": {"p": schema}}}}]);
        let text = format!(
            "<tool_call>\n<function=f>\n<parameter=p>\n{raw}\n</parameter>\n</function>\n</tool_call>"
        );
        let deltas = parse(&text, &tools, false)?;
        let args: Value = serde_json::from_str(call_arguments(&deltas).unwrap_or_default())?;
        assert_eq!(args["p"], want, "{raw:?} as {schema}");
    }
    Ok(())
}

#[test]
fn a_replayed_tool_call_renders_exactly_as_generated() -> Result<(), CodecError> {
    // The prefix cache only helps an agent if this holds.
    let generated = "<tool_call>\n<function=edit>\n<parameter=path>\nz.rs\n</parameter>\n\
        <parameter=lines>\n[ 3,  1 ]\n</parameter>\n<parameter=body>\nline 1\n\n  \"x\" 日本\n\
        </parameter>\n<parameter=all>\ntrue\n</parameter>\n</function>\n</tool_call>";
    let deltas = parse(generated, &json!([]), false)?;
    let arguments = call_arguments(&deltas).unwrap_or_default();
    let messages = serde_json::from_value::<ChatCompletionRequest>(json!({
        "model": "m",
        "messages": [{"role": "assistant", "content": null, "tool_calls": [{
            "id": "c", "type": "function", "function": {"name": "edit", "arguments": arguments},
        }]}],
    }))?
    .messages;
    let options = TemplateOptions {
        reasoning_effort: ReasoningEffort::Off,
        ..TemplateOptions::default()
    };
    let prompt = render_chat_prompt(&messages, &[], options)?;
    assert!(
        prompt.contains(&format!("</think>{generated}<|im_end|>")),
        "{prompt}"
    );
    Ok(())
}

#[test]
fn every_truncation_of_a_tool_call_is_text_and_never_a_partial_call() -> Result<(), CodecError> {
    let full = "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n\
                </parameter>\n</function>\n</tool_call>";
    for end in 1..full.len() {
        let deltas = parse(&full[..end], &json!([]), true)?;
        assert_eq!(call_arguments(&deltas), None, "cut at {end}");
    }
    assert_eq!(
        call_arguments(&parse(full, &json!([]), true)?),
        Some("{\"a\":1,\"b\":2}")
    );
    // The model ended its turn by itself and only forgot the last tag.
    let unclosed = full.trim_end_matches("</tool_call>");
    assert!(call_arguments(&parse(unclosed, &json!([]), false)?).is_some());
    Ok(())
}

#[test]
fn json_tool_calls_need_object_arguments() -> Result<(), CodecError> {
    for (arguments, want) in [
        ("{\"a\":1}", Some("{\"a\":1}")),
        ("\"{\\\"a\\\":1}\"", Some("{\"a\":1}")),
        ("null", Some("{}")),
        ("[1]", None),
        ("\"oops\"", None),
        ("5", None),
    ] {
        let text = format!("<tool_call>{{\"name\":\"f\",\"arguments\":{arguments}}}</tool_call>");
        assert_eq!(
            call_arguments(&parse(&text, &json!([]), false)?),
            want,
            "{arguments}"
        );
    }
    Ok(())
}

#[test]
fn a_responses_turn_becomes_one_assistant_message() -> Result<(), CodecError> {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": [
            {"role": "user", "content": "go"},
            {"type": "reasoning", "id": "rs", "summary": [{"type": "summary_text", "text": "think"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]},
            {"type": "function_call", "call_id": "a", "name": "f", "arguments": "{}"},
            {"type": "function_call", "call_id": "b", "name": "g", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "b", "output": "B"},
            {"type": "function_call_output", "call_id": "a", "output": [{"type": "input_text", "text": "A"}]},
            {"type": "message", "role": "assistant", "content": "done"},
        ],
    }))?;
    let messages = request.to_chat_request()?.messages;
    let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
    assert_eq!(roles, ["user", "assistant", "tool", "tool", "assistant"]);
    assert_eq!(messages[1].reasoning_content.as_deref(), Some("think"));
    assert_eq!(messages[1].tool_calls.as_ref().map(Vec::len), Some(2));
    let prompt = render_chat_prompt(&messages, &[], TemplateOptions::default())?;
    assert!(
        prompt.contains("<think>think</think>ok<tool_call>"),
        "{prompt}"
    );
    assert!(
        prompt.find("\nA\n") < prompt.find("\nB\n"),
        "results follow the call order"
    );
    Ok(())
}

type Ranks = HashMap<(String, String), usize>;

/// Bytes, plus one token for each of the first merges, like a trained vocabulary.
fn merging_tokenizer(merge_count: usize) -> Result<(Tokenizer, Ranks), CodecError> {
    let (byte_chars, _) = build_gpt2_tables();
    let mut tokens: Vec<String> = byte_chars.iter().map(ToString::to_string).collect();
    let mut merges = Vec::new();
    let mut ranks = Ranks::new();
    let mut state = 7_usize;
    while merges.len() < merge_count {
        let mut pick = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let at = (state >> 33) % (26 + tokens.len() - 256);
            if at < 26 {
                usize::from(b'a') + at
            } else {
                256 + at - 26
            }
        };
        let (left, right) = (pick(), pick());
        let merged = format!("{}{}", tokens[left], tokens[right]);
        if merged.len() <= 8 && !tokens.contains(&merged) {
            ranks.insert((tokens[left].clone(), tokens[right].clone()), merges.len());
            merges.push(format!("{} {}", tokens[left], tokens[right]));
            tokens.push(merged);
        }
    }
    let tokenizer = Tokenizer::from_vocab(GgufVocab {
        token_types: vec![TOKEN_TYPE_NORMAL; tokens.len()],
        tokens,
        merges,
        eos_token_id: 0,
        padding_token_id: 0,
        chat_template: None,
        model_name: None,
        pre_tokenizer: None,
        architecture: None,
    })?;
    Ok((tokenizer, ranks))
}

fn random_letters(len: usize) -> String {
    let mut state = 1_u32;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            char::from(b'a' + u8::try_from((state >> 16) % 26).unwrap_or(0))
        })
        .collect()
}

#[test]
fn long_unbroken_text_tokenizes_quickly_and_correctly() -> Result<(), CodecError> {
    let (tokenizer, ranks) = merging_tokenizer(2000)?;
    // Reference: apply the lowest-ranked merge everywhere, then look again.
    let reference = |text: &str| {
        let mut parts: Vec<String> = text.chars().map(String::from).collect();
        loop {
            let best = parts
                .windows(2)
                .filter_map(|w| ranks.get(&(w[0].clone(), w[1].clone())).copied())
                .min();
            let Some(best) = best else { break };
            let mut merged: Vec<String> = Vec::with_capacity(parts.len());
            let mut at = 0;
            while at < parts.len() {
                let pair = parts.get(at + 1).map(|r| (parts[at].clone(), r.clone()));
                if pair.is_some_and(|p| ranks.get(&p) == Some(&best)) {
                    merged.push(parts[at].clone() + &parts[at + 1]);
                    at += 2;
                } else {
                    merged.push(parts[at].clone());
                    at += 1;
                }
            }
            parts = merged;
        }
        parts
    };
    for len in [2, 100, 128, 129, 130, 700] {
        let text = random_letters(len);
        let got: Vec<String> = tokenizer
            .encode(&text, false)
            .iter()
            .map(|&id| tokenizer.decode(&[id]))
            .collect();
        assert_eq!(got, reference(&text), "length {len}");
    }
    // Quadratic work would take minutes here in a debug build.
    let text = random_letters(400_000);
    let start = Instant::now();
    let ids = tokenizer.encode(&text, false);
    assert!(
        start.elapsed() < Duration::from_secs(20),
        "took {:?}",
        start.elapsed()
    );
    assert_eq!(tokenizer.decode(&ids), text);
    Ok(())
}

#[test]
fn every_split_of_multibyte_text_decodes_to_the_same_string() -> Result<(), CodecError> {
    let (tokenizer, _) = merging_tokenizer(0)?;
    let text = "é 日本 🦀 \u{0}\u{10FFFF}";
    let mut decoder = StreamingDecoder::new(false);
    let mut out = String::new();
    for id in tokenizer.encode(text, false) {
        let piece = decoder.push_token(&tokenizer, id);
        assert!(!piece.contains('\u{FFFD}'));
        let _ = write!(out, "{piece}");
    }
    out.push_str(&decoder.finish());
    assert_eq!(out, text);
    Ok(())
}

#[test]
fn sse_chat_chunk_writer_matches_serde_format_byte_for_byte() -> Result<(), CodecError> {
    let writer = SseChatChunkWriter::new("chatcmpl-42", 1_700_000_001, "offline")?;
    let mut buf = Vec::new();
    writer.write_role_assistant(&mut buf);
    let expected_role = format_sse_delta(
        "chatcmpl-42",
        1_700_000_001,
        "offline",
        ChatCompletionDelta {
            role: Some("assistant".to_owned()),
            ..ChatCompletionDelta::default()
        },
        None,
        None,
    )?;
    assert_eq!(buf, expected_role.as_bytes());

    let deltas = [
        StreamDelta::Reasoning("step 1: \"quote\"\n\t🦀".to_owned()),
        StreamDelta::Content("hello \\ world </script> 日本語".to_owned()),
        StreamDelta::ToolCall {
            id: "call_1".to_owned(),
            name: "read".to_owned(),
            arguments_json: r#"{"path":"a.rs"}"#.to_owned(),
        },
    ];
    let mut idx_a = 0_u32;
    let mut idx_b = 0_u32;
    for delta in &deltas {
        buf.clear();
        writer.write_stream_delta(&mut buf, &mut idx_a, delta)?;
        let expected = format_sse_from_stream_delta(
            "chatcmpl-42",
            1_700_000_001,
            "offline",
            &mut idx_b,
            delta,
        )?;
        assert_eq!(buf, expected.as_bytes());
        assert_eq!(idx_a, idx_b);
    }
    Ok(())
}
