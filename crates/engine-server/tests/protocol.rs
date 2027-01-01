//! End-to-end HTTP protocol tests against the stub HAL. No GPU or model files needed.
#![allow(
    clippy::doc_markdown,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines
)]

mod common;

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream, UdpSocket};
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use common::{
    Response, Server, chat_body, emit, inkling_tokenizer_dir, post_bytes, with, word_tokenizer_dir,
};
use serde_json::{Value, json};

const CHAT: &str = "/v1/chat/completions";
const RESPONSES: &str = "/v1/responses";

/// Runs the request with and without streaming and returns (content, finish_reason, usage) of each.
fn both_modes(server: &Server, body: &Value) -> [(String, String, Value); 2] {
    let plain = server.chat(body).json();
    let choice = &plain["choices"][0];
    let streamed = server.chat(&with(body.clone(), json!({"stream": true})));
    assert!(streamed.done(), "{}", streamed.text());
    let usage = streamed
        .events()
        .iter()
        .rev()
        .find_map(|e| e.get("usage").filter(|u| u.is_object()).cloned())
        .unwrap_or_else(|| panic!("no usage: {}", streamed.text()));
    [
        (
            choice["message"]["content"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            choice["finish_reason"].as_str().unwrap().to_owned(),
            plain["usage"].clone(),
        ),
        (
            streamed.joined("content"),
            streamed.finish_reason().unwrap(),
            usage,
        ),
    ]
}

// ---------------------------------------------------------------- basics

#[test]
fn listens_on_loopback_only_by_default() {
    let server = Server::start();
    assert!(server.addr.ip().is_loopback());
    let probe = UdpSocket::bind("0.0.0.0:0").unwrap();
    if probe.connect("192.0.2.1:9").is_ok() {
        let own_ip = probe.local_addr().unwrap().ip();
        if !own_ip.is_loopback() && !own_ip.is_unspecified() {
            let reached = TcpStream::connect_timeout(
                &(own_ip, server.addr.port()).into(),
                Duration::from_secs(2),
            );
            assert!(reached.is_err(), "reachable from the network at {own_ip}");
        }
    }
}

#[test]
fn ipv6_loopback_host_is_accepted() {
    if std::net::TcpListener::bind("[::1]:0").is_err() {
        return; // this machine has no IPv6 loopback
    }
    let server = Server::start_with(&["--host", "::1"]);
    assert_eq!(server.get("/health").status, 200);
}

#[test]
fn chat_separates_reasoning_from_content_and_counts_tokens() {
    let server = Server::start();
    let body = json!({"model": "offline", "messages": [{"role": "user", "content": "hi"}]});
    let started = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let resp = server.chat(&body).json();
    let message = &resp["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], "plan");
    assert_eq!(message["content"], "Hello from stub.");
    assert_eq!(resp["choices"][0]["finish_reason"], "stop");
    // "plan", </think>, "Hello from stub." and EOS.
    assert_eq!(resp["usage"]["completion_tokens"], 4 + 1 + 16 + 1);
    assert!(resp["created"].as_u64().unwrap() >= started);

    let stream = server.chat(&with(body, json!({"stream": true})));
    assert!(stream.head.contains("text/event-stream"));
    assert_eq!(
        stream.events()[0]["choices"][0]["delta"]["role"],
        "assistant"
    );
    assert_eq!(stream.joined("reasoning_content"), "plan");
    assert_eq!(stream.joined("content"), "Hello from stub.");
    assert_eq!(stream.finish_reason().as_deref(), Some("stop"));
    assert!(stream.done());
    let usage = stream
        .events()
        .iter()
        .rev()
        .find_map(|e| e.get("usage").cloned())
        .unwrap();
    assert_eq!(usage, resp["usage"]);
}

#[test]
fn created_is_the_request_time_not_the_server_start_time() {
    let server = Server::start();
    thread::sleep(Duration::from_millis(2100));
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let created = server.chat(&chat_body("hi")).json()["created"]
        .as_u64()
        .unwrap();
    assert!(
        created >= now,
        "created {created} is {}s old",
        now - created
    );
}

#[test]
fn stream_options_include_usage_adds_a_final_usage_chunk() {
    let server = Server::start();
    let body = with(
        chat_body("hi"),
        json!({"stream": true, "stream_options": {"include_usage": true}}),
    );
    let events = server.chat(&body).events();
    let last = events.last().unwrap();
    assert_eq!(last["choices"], json!([]), "{last}");
    assert!(last["usage"]["total_tokens"].as_u64().unwrap() > 0);
}

#[test]
fn reasoning_effort_names_that_clients_send_are_accepted() {
    let server = Server::start();
    for (effort, thinks) in [
        ("none", false),
        ("low", true),
        ("medium", true),
        ("high", true),
    ] {
        let body = json!({
            "model": "offline",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": effort,
        });
        let resp = server.chat(&body);
        assert_eq!(resp.status, 200, "{effort}: {}", resp.text());
        let has_reasoning = resp.json()["choices"][0]["message"]["reasoning_content"].is_string();
        assert_eq!(has_reasoning, thinks, "{effort}");
    }
}

#[test]
fn reasoning_past_its_budget_is_closed_and_a_reply_follows() {
    let server = Server::start();
    let body = json!({
        "model": "offline",
        "messages": [{"role": "user", "content": format!("{} stub_loop", emit("abcdefghij"))}],
        "thinking_budget": 25,
        "max_tokens": 400,
    });
    let plain = server.chat(&body).json();
    let message = &plain["choices"][0]["message"];
    let streamed = server.chat(&with(body, json!({"stream": true})));
    assert!(streamed.done(), "{}", streamed.text());
    for (reasoning, content) in [
        (
            message["reasoning_content"].as_str().unwrap().to_owned(),
            message["content"].as_str().unwrap().to_owned(),
        ),
        (
            streamed.joined("reasoning_content"),
            streamed.joined("content"),
        ),
    ] {
        let (before, wrap_up) = reasoning.split_once("Considering").unwrap();
        assert_eq!(before.trim_end().len(), 25, "{reasoning}");
        assert!(wrap_up.trim_end().ends_with("directly now."), "{reasoning}");
        assert!(!content.trim().is_empty() && !content.contains("think>"));
    }
    let zero = with(chat_body("hi"), json!({"thinking_budget": 0}));
    let _ = server.chat(&zero).assert_error(400);
}

// ---------------------------------------------------------------- slots

#[test]
fn a_recycled_slot_is_reset_before_an_unrelated_prompt() {
    // The stub refuses a prefill at position 0 in a slot that still holds recurrent state.
    let model = word_tokenizer_dir("recycled-slot");
    let server = Server::start_with(&["--model-dir", model.to_str().unwrap()]);
    for i in 0..26_u8 {
        let want = format!("reply {i}");
        // Different from the first letter on, so that no cached prefix is long enough to be used.
        let letter = char::from(b'a' + i).to_string();
        let resp = server.chat(&chat_body(&format!("{}{}", letter.repeat(40), emit(&want))));
        assert_eq!(resp.status, 200, "request {i}: {}", resp.text());
        assert_eq!(resp.json()["choices"][0]["message"]["content"], want);
    }
    assert_eq!(
        server.status()["prefix_hit_tokens_total"],
        0,
        "the test no longer starts at 0"
    );
}

// ---------------------------------------------------------------- stop, max_tokens

#[test]
fn stop_sequences_never_leak_even_when_split_over_tokens() {
    let server = Server::start();
    let body = with(
        chat_body(&emit("alpha STOP beta")),
        json!({"stop": ["STOP"]}),
    );
    for (content, finish, _) in both_modes(&server, &body) {
        assert_eq!(content, "alpha ");
        assert_eq!(finish, "stop");
    }
    // A partial match that does not complete must still be delivered, including at the end.
    let body = with(chat_body(&emit("STOX and STO")), json!({"stop": "STOP"}));
    for (content, finish, _) in both_modes(&server, &body) {
        assert_eq!(content, "STOX and STO");
        assert_eq!(finish, "stop");
    }
    // Longer than any internal window.
    let stop = "x".repeat(300);
    let reply = format!("ok {stop} tail");
    let body = with(chat_body(&emit(reply)), json!({"stop": [stop]}));
    for (content, _, _) in both_modes(&server, &body) {
        assert_eq!(content, "ok ");
    }
    server.wait_active(0);
}

#[test]
fn max_tokens_zero_is_rejected_one_works_and_huge_is_clamped() {
    let server = Server::start();
    for field in ["max_tokens", "max_completion_tokens"] {
        let zero = server.chat(&with(chat_body("hi"), json!({field: 0})));
        zero.assert_error(400);
        for (content, finish, usage) in
            both_modes(&server, &with(chat_body(&emit("abc")), json!({field: 1})))
        {
            assert_eq!((content.as_str(), finish.as_str()), ("a", "length"));
            assert_eq!(usage["completion_tokens"], 1);
        }
        for (content, finish, _) in both_modes(
            &server,
            &with(chat_body(&emit("abc")), json!({field: u32::MAX})),
        ) {
            assert_eq!((content.as_str(), finish.as_str()), ("abc", "stop"));
        }
    }
    server
        .chat(&with(chat_body("hi"), json!({"max_tokens": -1})))
        .assert_error(400);
    server
        .responses(&json!({"model": "offline", "input": "hi", "max_output_tokens": 0}))
        .assert_error(400);
}

#[test]
fn an_omitted_max_tokens_means_the_rest_of_the_context_window() {
    let server = Server::start_with(&["--max-kv-pages", "256"]); // 8192 tokens
    let body = chat_body(&format!("stub_loop {}", emit("0123456789")));
    let resp = server.chat(&body).json();
    let usage = &resp["usage"];
    assert_eq!(resp["choices"][0]["finish_reason"], "length");
    assert_eq!(usage["total_tokens"], 8192, "{usage}");
}

#[test]
fn a_prompt_over_the_context_window_gets_the_openai_error_code() {
    let server = Server::start_with(&["--max-kv-pages", "16"]); // 512 tokens
    let error = server
        .chat(&chat_body(&"word ".repeat(400)))
        .assert_error(400);
    assert_eq!(error["code"], "context_length_exceeded", "{error}");
    let error = server
        .responses(&json!({"model": "offline", "input": "word ".repeat(400)}))
        .assert_error(400);
    assert_eq!(error["code"], "context_length_exceeded", "{error}");
}

// ---------------------------------------------------------------- UTF-8

#[test]
fn multibyte_characters_split_over_tokens_arrive_whole() {
    let server = Server::start();
    let want = "日本語 🦀 café e\u{301}";
    for (content, _, _) in both_modes(&server, &chat_body(&emit(want))) {
        assert_eq!(content, want);
    }
    let stream = server.chat(&with(chat_body(&emit(want)), json!({"stream": true})));
    assert!(!stream.text().contains('\u{fffd}'));
}

#[test]
fn invalid_model_bytes_become_replacement_characters() {
    let server = Server::start();
    for (content, _, _) in both_modes(&server, &chat_body(&emit(b"a\xffb\xe6\x97"))) {
        assert_eq!(content, "a\u{fffd}b\u{fffd}");
    }
}

// ---------------------------------------------------------------- bad requests

#[test]
fn malformed_requests_get_a_clean_json_error() {
    let server = Server::start();
    let deep = format!("{}{}", "[".repeat(200_000), "]".repeat(200_000));
    let bodies: [&[u8]; 8] = [
        b"",
        b"{",
        b"null",
        b"[]",
        b"{\"model\":\"offline\",\"messages\":\"hi\"}",
        b"{\"model\":\"offline\",\"messages\":[]}",
        b"{\"model\":\"offline\",\"messages\":[{\"role\":\"user\",\"content\":\"\xff\xfe\"}]}",
        deep.as_bytes(),
    ];
    for body in bodies {
        let resp = server.raw(&post_bytes(CHAT, body));
        assert_eq!(resp.assert_error(400)["type"], "invalid_request_error");
    }
    for raw in [
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: abc\r\n\r\n",
        "POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nZZ\r\n",
        "\r\n\r\n",
    ] {
        server.raw(raw.as_bytes()).assert_error(400);
    }
    server.get("/nope").assert_error(404);
    server.get(CHAT).assert_error(405);
}

#[test]
fn values_that_used_to_panic_a_connection_thread_are_rejected() {
    let server = Server::start();
    let input = |item: Value| json!({"model": "offline", "input": [item]});
    let bad = [
        json!({"model": "offline", "input": "hi", "tools": [{"type": "function", "name": ""}]}),
        input(json!({"role": "", "content": "x"})),
        input(json!({"type": "", "role": "user", "content": "x"})),
        input(json!({"type": "function_call", "call_id": "", "name": "f", "arguments": "{}"})),
        input(json!({"type": "function_call_output", "call_id": "", "output": "x"})),
        json!({"model": "", "input": "hi"}),
    ];
    // More rounds than the connection limit: a leaked connection slot would lock everyone out.
    for round in 0..27 {
        for body in &bad {
            let raw = server.open(RESPONSES, body);
            let resp = Response::read(raw);
            assert_eq!(resp.status, 400, "round {round} {body}");
        }
    }
    assert_eq!(server.chat(&chat_body("hi")).status, 200);
}

#[test]
fn a_body_over_the_limit_gets_413_and_not_a_reset() {
    let server = Server::start();
    let body = vec![b' '; 17 * 1024 * 1024];
    let mut stream = server.connect();
    let mut writer = stream.try_clone().unwrap();
    let sender = thread::spawn(move || {
        let _ = writer.write_all(&post_bytes(CHAT, &body));
    });
    let mut raw = Vec::new();
    let io_error = stream.read_to_end(&mut raw).err().map(|e| e.kind());
    Response::parse(&raw, io_error).assert_error(413);
    sender.join().unwrap();
}

#[test]
fn an_endless_header_line_is_refused_at_the_limit() {
    let server = Server::start();
    let mut raw = b"GET /health HTTP/1.1\r\nX: ".to_vec();
    raw.resize(1024 * 1024, b'a');
    let stream = server.send_raw(&raw); // no newline, and the connection stays open
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    Response::read(stream).assert_error(431);
}

#[test]
fn a_request_cut_off_inside_its_headers_is_not_executed() {
    let server = Server::start();
    let stream = server.send_raw(b"GET /health HTTP/1.1\r\nHost: x\r\n");
    stream.shutdown(Shutdown::Write).unwrap();
    assert_eq!(Response::read(stream).status, 400);
}

#[test]
fn chunked_and_expect_continue_uploads_work() {
    let server = Server::start();
    let body = chat_body("hi").to_string();
    let (a, b) = body.split_at(10);
    let raw = format!(
        "POST {CHAT} HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{a}\r\n{:x};ext=1\r\n{b}\r\n0\r\n\r\n",
        a.len(),
        b.len()
    );
    assert_eq!(server.raw(raw.as_bytes()).status, 200);

    let mut stream = server.send_raw(
        format!(
            "POST {CHAT} HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .as_bytes(),
    );
    let mut interim = [0_u8; 25];
    stream.read_exact(&mut interim).unwrap();
    assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
    stream.write_all(body.as_bytes()).unwrap();
    assert_eq!(Response::read(stream).status, 200);
}

// ---------------------------------------------------------------- sampling

/// The sampling parameters that reached the HAL.
fn sampling(server: &Server, extra: Value) -> String {
    let resp = server.chat(&with(chat_body("stub_params"), extra));
    assert_eq!(resp.status, 200, "{}", resp.text());
    resp.json()["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[test]
fn seed_is_honoured_and_random_when_absent() {
    let server = Server::start();
    let seeded = |seed: Value| sampling(&server, json!({"temperature": 1.0, "seed": seed}));
    assert_eq!(seeded(json!(7)), seeded(json!(7)));
    assert_ne!(seeded(json!(7)), seeded(json!(8)));
    assert_ne!(seeded(json!(-1)), seeded(json!(1)));
    let unseeded: BTreeSet<String> = (0..8)
        .map(|_| sampling(&server, json!({"temperature": 1.0})))
        .collect();
    assert_eq!(
        unseeded.len(),
        8,
        "requests without a seed share one: {unseeded:?}"
    );
    let other = Server::start();
    assert!(!unseeded.contains(&sampling(&other, json!({"temperature": 1.0}))));
}

#[test]
fn sampling_values_are_passed_on_and_bad_ones_rejected() {
    let server = Server::start();
    let got = sampling(
        &server,
        json!({"temperature": 0.5, "top_p": 0.25, "top_k": 5}),
    );
    assert!(got.ends_with("temperature=0.5 top_k=5 top_p=0.25"), "{got}");
    // Documented difference from OpenAI: greedy unless the client asks for sampling.
    let got = sampling(&server, json!({}));
    assert!(got.contains("temperature=0 "), "{got}");
    let got = sampling(&server, json!({"temperature": 1, "top_p": 0}));
    assert!(
        got.contains("temperature=0 "),
        "top_p 0 keeps only the best token: {got}"
    );
    for bad in [
        json!({"temperature": -0.1}),
        json!({"temperature": 2.1}),
        json!({"temperature": 1e300}),
        json!({"temperature": "hot"}),
        json!({"top_p": -0.1}),
        json!({"top_p": 1.1}),
        json!({"top_k": -5}),
        json!({"seed": "x"}),
    ] {
        server
            .chat(&with(chat_body("hi"), bad.clone()))
            .assert_error(400);
        let responses = with(json!({"model": "offline", "input": "hi"}), bad);
        server.responses(&responses).assert_error(400);
    }
}

/// A reply that starts with "Reasoning" in single letters, while the tokenizer has one token for it.
/// The rest is random, so that drafts do not jump over the places where the scheduler saves state.
fn unusual_reply() -> String {
    let mut state = 7_u32;
    let random = (0..340).map(|_| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        char::from(b'a' + u8::try_from((state >> 16) % 26).unwrap())
    });
    "Reasoning\n".chars().chain(random).collect()
}

/// Prompt tokens of all requests so far that the prefix cache did not have.
fn prompt_tokens_computed(server: &Server) -> u64 {
    let status = server.status();
    let total = |key: &str| status[key].as_u64().unwrap();
    total("prefix_prompt_tokens_total") - total("prefix_hit_tokens_total")
}

/// The next turn must find the whole reply in the prefix cache.
fn check_next_turn_reuses_the_reply(model: &Path, reply: &[u8], text: &str) {
    let server = Server::start_with(&["--dflash", "off", "--model-dir", model.to_str().unwrap()]);
    // The stub reads its instruction from one prefill chunk, and the last tokens are a chunk of
    // their own.
    let ask = json!({"role": "user", "content": emit(reply) + &".".repeat(64)});
    let first = server
        .chat(&with(chat_body(""), json!({"messages": [ask]})))
        .json();
    let message = first["choices"][0]["message"].clone();
    assert_eq!(message["content"], text);
    let before = prompt_tokens_computed(&server);
    let next = json!({"role": "user", "content": "and now?"});
    let second = with(chat_body(""), json!({"messages": [ask, message, next]}));
    assert_eq!(server.chat(&second).status, 200);
    let computed = prompt_tokens_computed(&server) - before;
    assert!(
        computed < 150,
        "{computed} tokens computed again after a reply of {} tokens",
        reply.len()
    );
}

#[test]
fn the_next_turn_reuses_a_reply_that_the_tokenizer_would_split_otherwise() {
    let text = unusual_reply();
    let model = word_tokenizer_dir("reply-ids");
    check_next_turn_reuses_the_reply(&model, text.as_bytes(), &text);
}

#[test]
fn the_next_turn_reuses_an_inkling_reply_that_the_tokenizer_would_split_otherwise() {
    let text = unusual_reply();
    let reply = [b"\xf0\xf4", text.as_bytes(), b"\xf7"].concat();
    check_next_turn_reuses_the_reply(&inkling_tokenizer_dir("inkling-reply-ids"), &reply, &text);
}

/// Three conversations take turns in a pool that holds two. Every reply ends inside its reasoning.
fn check_turns_through_the_disk(name: &str, return_reasoning: bool) {
    let model = inkling_tokenizer_dir(name);
    let cache = model.join("prefix-cache");
    let _ = std::fs::remove_dir_all(&cache);
    let server = Server::start_with(&[
        "--dflash",
        "off",
        "--max-kv-pages",
        "512",
        "--model-dir",
        model.to_str().unwrap(),
        "--prefix-cache-dir",
        cache.to_str().unwrap(),
    ]);
    let reasoning = &unusual_reply()[..80];
    let script = emit([b"\xf0\xf5", reasoning.as_bytes()].concat()) + &".".repeat(40);
    let user = |word: &str, len: usize| {
        let filler = word.repeat(len / word.len() + 1);
        json!({"role": "user", "content": filler[..len - script.len()].to_owned() + &script})
    };
    // Prompts of 7,011, 6,963 and 6,997 tokens: the newest state after 23 more is in the prompt for
    // the first and in the reply for the others.
    let mut talks = [("stone ", 6_981), ("iron ", 6_933), ("river ", 6_967)]
        .map(|(word, len)| (vec![user(word, len)], 0));
    for turn in 0..4 {
        for (messages, prompt_before) in &mut talks {
            let computed_before = prompt_tokens_computed(&server);
            let body = json!({"messages": messages, "max_tokens": 24});
            let resp = server.chat(&with(chat_body(""), body)).json();
            let mut message = resp["choices"][0]["message"].clone();
            assert!(reasoning.starts_with(message["reasoning_content"].as_str().unwrap()));
            if !return_reasoning {
                message.as_object_mut().unwrap().remove("reasoning_content");
            }
            messages.push(message);
            messages.push(user("market ", 800));
            let prompt = resp["usage"]["prompt_tokens"].as_u64().unwrap();
            let computed = prompt_tokens_computed(&server) - computed_before;
            let new = prompt - *prompt_before;
            *prompt_before = prompt;
            // The newest state may be a prompt chunk behind the end of the prompt.
            assert!(
                turn == 0 || computed < new + 1_100,
                "turn {turn}: computed {computed} of {prompt} tokens, {new} are new"
            );
        }
    }
    // A file on top of another one holds at least 512 tokens: each carries a whole recurrent state.
    for file in std::fs::read_dir(&cache).unwrap() {
        let name = file.unwrap().file_name().into_string().unwrap();
        let mut numbers = name.trim_end_matches(".q4kv").rsplit('_');
        let [base, pages] = [0, 1].map(|_| numbers.next().unwrap().parse::<u32>());
        if let (Ok(base), Ok(pages)) = (base, pages) {
            assert!(pages - base >= 16, "{name}");
        }
    }
}

#[test]
fn turns_through_the_disk_compute_little_when_the_client_drops_the_reasoning() {
    check_turns_through_the_disk("turns-reasoning-dropped", false);
}

#[test]
fn turns_through_the_disk_compute_little_when_the_client_returns_the_reasoning() {
    check_turns_through_the_disk("turns-reasoning-returned", true);
}

// ---------------------------------------------------------------- tools

fn write_file_tool() -> Value {
    json!([{"type": "function", "function": {
        "name": "write_file",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
            "mode": {"type": "integer"},
            "tags": {"type": "array"},
        }},
    }}])
}

const TOOL_REPLY: &str = "<tool_call>\n<function=write_file>\n<parameter=path>\n42\n</parameter>\n\
    <parameter=content>\n{\"name\": \"x\"}\n</parameter>\n<parameter=mode>\n420\n</parameter>\n\
    <parameter=tags>\n[\"a\"]\n</parameter>\n</function>\n</tool_call>";

#[test]
fn tool_arguments_follow_the_declared_types_and_the_generated_order() {
    let server = Server::start();
    let body = with(
        chat_body(&emit(TOOL_REPLY)),
        json!({"tools": write_file_tool()}),
    );
    let want = r#"{"path":"42","content":"{\"name\": \"x\"}","mode":420,"tags":["a"]}"#;

    let resp = server.chat(&body).json();
    let choice = &resp["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], Value::Null);
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "write_file");
    assert_eq!(call["function"]["arguments"], want);

    let stream = server.chat(&with(body, json!({"stream": true})));
    assert_eq!(stream.finish_reason().as_deref(), Some("tool_calls"));
    let events = stream.events();
    let call = events
        .iter()
        .find_map(|e| e["choices"][0]["delta"]["tool_calls"].get(0))
        .unwrap();
    assert_eq!(call["index"], 0);
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["arguments"], want);
}

#[test]
fn a_tool_call_cut_off_by_max_tokens_is_not_reported_as_a_call() {
    let server = Server::start();
    let cut = TOOL_REPLY.find("420").unwrap();
    let body = with(
        chat_body(&emit(TOOL_REPLY)),
        json!({"tools": write_file_tool(), "max_tokens": cut}),
    );
    let resp = server.chat(&body).json();
    assert_eq!(resp["choices"][0]["finish_reason"], "length");
    assert_eq!(
        resp["choices"][0]["message"].get("tool_calls"),
        None,
        "{resp}"
    );
}

/// Sends a tool call that takes about a second to write to clients that give up after half a second
/// without a byte. With one lane, all but the first also wait in the queue for longer than that.
fn check_slow_tool_call(args: &[&str], reply: &[u8]) {
    let server = Server::start_with_env(
        &[&["--max-concurrent", "1", "--dflash", "off"], args].concat(),
        &[("NC_OFFLINE_KEEP_ALIVE_MS", "50")],
    );
    let prompt = format!("stub_delay_ms:12; {}", emit(reply));
    let chat = with(
        chat_body(&prompt),
        json!({"tools": write_file_tool(), "stream": true}),
    );
    let responses = json!({
        "model": "offline", "input": prompt, "enable_thinking": false, "stream": true,
        "tools": [{"type": "function", "name": "write_file",
            "parameters": write_file_tool()[0]["function"]["parameters"]}],
    });
    let [first, second, cut] = [
        server.open(CHAT, &chat),
        server.open(RESPONSES, &responses),
        server.open(CHAT, &with(chat, json!({"max_tokens": reply.len() - 20}))),
    ]
    .map(|stream| {
        stream
            .set_read_timeout(Some(Duration::from_millis(500)))
            .unwrap();
        thread::spawn(move || Response::read(stream))
    })
    .map(|reader| reader.join().unwrap());
    for resp in [&first, &second, &cut] {
        assert_eq!(resp.io_error, None, "silent after: {}", resp.text());
    }

    let calls = |resp: &Response| -> Vec<Value> {
        let events = resp.events();
        let deltas = events.iter().map(|e| &e["choices"][0]["delta"]);
        deltas
            .filter_map(|d| d["tool_calls"].as_array())
            .flatten()
            .cloned()
            .collect()
    };
    let call = calls(&first);
    assert_eq!(call.len(), 1, "a call is sent in one piece");
    assert_eq!(call[0]["function"]["arguments"], SLOW_ARGS);
    assert_eq!(first.finish_reason().as_deref(), Some("tool_calls"));
    let fin = check_responses_stream(&second);
    assert_eq!(output_shape(&fin), ["function_call"]);
    assert_eq!(fin["output"][0]["arguments"], SLOW_ARGS);
    assert_eq!(calls(&cut), Vec::<Value>::new());
    assert_eq!(cut.finish_reason().as_deref(), Some("length"));
}

#[test]
fn comments_stop_while_the_worker_hangs_and_go_on_while_it_serves_others() {
    let server = Server::start_with_env(
        &["--max-concurrent", "1", "--dflash", "off"],
        &[
            ("NC_OFFLINE_KEEP_ALIVE_MS", "50"),
            ("NC_OFFLINE_STEP_LIMIT_MS", "300"),
        ],
    );
    let open = |body: &Value| {
        let stream = server.open(CHAT, &with(body.clone(), json!({"stream": true})));
        let silence = Duration::from_millis(600);
        stream.set_read_timeout(Some(silence)).unwrap();
        stream
    };

    // Many short steps for another request: comments go on for five times the limit.
    let running = open(&endless());
    server.wait_active(1);
    let mut queued = open(&chat_body("hi"));
    let start = Instant::now();
    let mut got = Vec::new();
    while start.elapsed() < Duration::from_millis(1500) {
        let mut buf = [0; 4096];
        let n = queued.read(&mut buf).expect("silent while the worker runs");
        assert_ne!(n, 0, "the stream ended");
        got.extend_from_slice(&buf[..n]);
    }
    let got = Response::parse(&got, None);
    assert_eq!(got.events().len(), 1, "still queued: {}", got.text());
    drop((running, queued));
    server.wait_active(0);

    // One step far over the limit: comments, then silence until the client gives up.
    let hung = Response::read(open(&chat_body(&format!(
        "stub_delay_ms:2000; {}",
        emit("x")
    ))));
    assert!(hung.text().contains(": keep-alive"), "{}", hung.text());
    assert!(hung.io_error.is_some(), "never silent: {}", hung.text());
}

const SLOW_ARGS: &str = r#"{"path":"a.txt","content":"The quick brown fox jumps"}"#;

#[test]
fn a_slow_tool_call_keeps_the_stream_alive_and_arrives_whole() {
    let reply = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n\
        <parameter=content>\nThe quick brown fox jumps\n</parameter>\n</function>\n</tool_call>";
    check_slow_tool_call(&[], reply.as_bytes());
}

#[test]
fn a_slow_inkling_tool_call_keeps_the_stream_alive_and_arrives_whole() {
    let model = inkling_tokenizer_dir("slow-inkling-call");
    let call = format!(r#"{{"name":"write_file","args":{SLOW_ARGS}}}"#);
    // Message, tool name, tool call, arguments, end of message.
    let reply = [b"\xf0write_file\xf6", call.as_bytes(), b"\xf7"].concat();
    check_slow_tool_call(&["--model-dir", model.to_str().unwrap()], &reply);
}

#[test]
fn tool_choice_none_hides_the_tools() {
    let server = Server::start();
    let tools = json!([{"type": "function", "function": {"name": "get_weather"}}]);
    let body = with(chat_body("hi"), json!({"tools": tools}));
    let auto = server.chat(&body).json();
    assert_eq!(auto["choices"][0]["finish_reason"], "tool_calls");
    let none = server
        .chat(&with(body, json!({"tool_choice": "none"})))
        .json();
    assert_eq!(none["choices"][0]["finish_reason"], "stop");
}

// ---------------------------------------------------------------- lanes, disconnects, slow readers

/// A reply that never ends and produces a delta every few milliseconds.
fn endless() -> Value {
    let body = chat_body(&format!(
        "stub_loop stub_delay_ms:5; {}",
        emit("0123456789")
    ));
    with(body, json!({"max_tokens": 60_000}))
}

#[test]
fn a_disconnect_frees_the_lane_in_both_modes() {
    let server = Server::start();
    for stream in [true, false] {
        let conn = server.open(CHAT, &with(endless(), json!({"stream": stream})));
        server.wait_active(1);
        drop(conn);
        server.wait_active(0);
        let conn = server.open(
            RESPONSES,
            &json!({
                "model": "offline", "stream": stream, "enable_thinking": false,
                "input": endless()["messages"][0]["content"],
            }),
        );
        server.wait_active(1);
        drop(conn);
        server.wait_active(0);
    }
}

#[test]
fn a_disconnect_after_extra_request_bytes_still_frees_the_lane() {
    let server = Server::start();
    let mut raw = post_bytes(CHAT, endless().to_string().as_bytes());
    raw.extend_from_slice(b"GET /health HTTP/1.1\r\n\r\n");
    let mut conn = server.send_raw(&raw);
    server.wait_active(1);
    conn.write_all(b"\r\n").unwrap();
    drop(conn);
    server.wait_active(0);
}

#[test]
fn a_queued_request_leaves_the_queue_when_its_client_goes_away() {
    let server = Server::start_with(&["--max-concurrent", "1"]);
    let running = server.open(CHAT, &endless());
    server.wait_active(1);
    let queued = server.open(CHAT, &endless());
    server.wait_for("queued", |s| s.status()["queued_requests"] == 1);
    drop(queued);
    server.wait_for("dequeued", |s| s.status()["queued_requests"] == 0);
    drop(running);
    server.wait_active(0);
}

/// Reads nothing for a while, so that the socket buffers fill up, then drains the response.
fn read_after(stream: TcpStream, pause: Duration) -> Response {
    thread::sleep(pause);
    Response::read(stream)
}

#[test]
fn a_reader_that_pauses_still_gets_the_whole_stream_and_blocks_nobody() {
    let server = Server::start();
    let body = with(
        chat_body(&format!("stub_loop {}", emit("0123456789"))),
        json!({"stream": true, "max_tokens": 60_000}),
    );
    let slow = server.open(CHAT, &body);
    // Everyone else keeps being served while that client reads nothing.
    let mut worst = Duration::ZERO;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(2) {
        let t = Instant::now();
        assert_eq!(server.chat(&chat_body("hi")).status, 200);
        worst = worst.max(t.elapsed());
        thread::sleep(Duration::from_millis(50));
    }
    assert!(
        worst < Duration::from_secs(1),
        "a slow reader stalled others for {worst:?}"
    );
    let resp = read_after(slow, Duration::from_secs(1));
    assert_eq!(
        resp.finish_reason().as_deref(),
        Some("length"),
        "stream was cut short"
    );
    assert_eq!(resp.joined("content").len(), 60_000);
    assert!(resp.done());
}

#[test]
fn a_large_json_response_reaches_a_slow_reader_whole() {
    let server = Server::start();
    // Six JSON bytes per generated byte, so the body is larger than the socket buffers.
    let body = with(
        chat_body(&format!("stub_loop {}", emit([1_u8; 512]))),
        json!({"max_tokens": 60_000}),
    );
    let conn = server.open(CHAT, &body);
    // A fast machine can finish between two polls, so wait for the work and not for the lane.
    server.wait_for("60000 tokens generated", |s| {
        s.get("/status").json()["decode_tokens_total"].as_u64() >= Some(59_999)
    });
    server.wait_active(0);
    let resp = read_after(conn, Duration::from_millis(500));
    let content = resp.json()["choices"][0]["message"]["content"].clone();
    assert_eq!(content.as_str().unwrap().len(), 60_000);
}

#[test]
fn a_burst_over_capacity_is_queued_and_all_requests_finish() {
    let server = Server::start();
    thread::scope(|scope| {
        for i in 0..100 {
            let server = &server;
            scope.spawn(move || {
                let want = format!("reply number {i}");
                let body = with(chat_body(&emit(&want)), json!({"stream": i % 2 == 0}));
                let resp = server.chat(&body);
                assert_eq!(resp.status, 200, "{}", resp.text());
                let got = if i % 2 == 0 {
                    assert!(resp.done());
                    resp.joined("content")
                } else {
                    resp.json()["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap()
                        .to_owned()
                };
                assert_eq!(got, want);
            });
        }
    });
    server.wait_active(0);
}

#[test]
fn connections_over_the_limit_get_503_and_the_server_recovers() {
    let server = Server::start();
    let idle: Vec<TcpStream> = (0..128).map(|_| server.connect()).collect();
    server.wait_for("connection limit", |s| {
        let resp = s.get("/health");
        assert_eq!(resp.io_error, None, "the 503 was cut off by a reset");
        resp.status == 503
    });
    drop(idle);
    server.wait_for("recovery", |s| s.get("/health").status == 200);
}

#[test]
fn a_pipelined_second_request_does_not_damage_the_first_response() {
    let server = Server::start();
    let one = post_bytes(CHAT, chat_body("hi").to_string().as_bytes());
    let resp = server.raw(&[one.clone(), one].concat());
    assert_eq!(resp.status, 200);
    assert!(resp.head.contains("Connection: close"), "{}", resp.head);
    assert_eq!(resp.io_error, None);
    let len: usize = resp
        .head
        .lines()
        .find_map(|l| l.strip_prefix("Content-Length: "))
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(resp.body.len(), len);
}

// ---------------------------------------------------------------- failures and shutdown

#[test]
fn a_failure_during_a_stream_is_reported_not_disguised_as_success() {
    let server = Server::start();
    let prompt = format!("stub_fail_at:3; {}", emit("0123456789"));
    let plain = server.chat(&chat_body(&prompt));
    assert_eq!(plain.assert_error(500)["type"], "server_error");

    let stream = server.chat(&with(chat_body(&prompt), json!({"stream": true})));
    let last = stream.events().pop().unwrap();
    assert_eq!(last["error"]["type"], "server_error", "{}", stream.text());
    assert_eq!(stream.finish_reason(), None);

    let body =
        json!({"model": "offline", "input": prompt, "enable_thinking": false, "stream": true});
    let last = server.responses(&body).events().pop().unwrap();
    assert_eq!(last["type"], "response.failed", "{last}");
    assert_eq!(last["response"]["status"], "failed");
    assert_eq!(last["response"]["error"]["code"], "server_error");
    server.wait_active(0);
    assert_eq!(server.chat(&chat_body("hi")).status, 200);
}

#[test]
fn sigterm_with_active_requests_ends_streams_with_an_error_and_exits_cleanly() {
    let mut server = Server::start_with(&["--max-concurrent", "2"]);
    let stream = server.open(CHAT, &with(endless(), json!({"stream": true})));
    let plain = server.open(CHAT, &endless());
    let queued = server.open(CHAT, &endless());
    server.wait_active(2);
    server.wait_for("queued", |s| s.status()["queued_requests"] == 1);
    let idle = server.connect();
    server.terminate();
    let stream = Response::read(stream);
    assert_eq!(stream.io_error, None);
    let last = stream.events().pop().unwrap();
    assert!(
        last["error"].is_object(),
        "stream ended as if complete: {last}"
    );
    Response::read(plain).assert_error(503);
    Response::read(queued).assert_error(503);
    let status = server.wait_exit(Duration::from_secs(5));
    assert!(status.success(), "{status}");
    drop(idle);
}

// ---------------------------------------------------------------- /v1/responses

/// Checks the event grammar that OpenAI's SDK relies on and returns the final response.
fn check_responses_stream(resp: &Response) -> Value {
    let events = resp.events();
    let kind = |e: &Value| e["type"].as_str().unwrap().to_owned();
    for (i, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], i, "{event}");
    }
    assert_eq!(kind(&events[0]), "response.created");
    let mut items: Vec<Value> = Vec::new();
    let mut open: Option<(usize, String, String)> = None;
    for event in &events {
        let index = event["output_index"]
            .as_u64()
            .map(|i| usize::try_from(i).unwrap());
        match kind(event).as_str() {
            "response.output_item.added" => {
                assert!(open.is_none(), "item added inside another item");
                assert_eq!(index, Some(items.len()), "output_index must count up");
                let id = event["item"]["id"].as_str().unwrap().to_owned();
                open = Some((items.len(), id, String::new()));
            }
            "response.output_item.done" => {
                let (at, id, text) = open.take().expect("done without added");
                assert_eq!(index, Some(at));
                assert_eq!(event["item"]["id"], id);
                let item = &event["item"];
                let full = match item["type"].as_str().unwrap() {
                    "message" => &item["content"][0]["text"],
                    "reasoning" => &item["summary"][0]["text"],
                    _ => &item["arguments"],
                };
                assert_eq!(full, &text);
                items.push(item.clone());
            }
            "response.output_text.delta"
            | "response.reasoning_summary_text.delta"
            | "response.function_call_arguments.delta" => {
                let (at, id, text) = open.as_mut().expect("delta outside an item");
                assert_eq!(index, Some(*at));
                assert_eq!(event["item_id"], *id);
                text.push_str(event["delta"].as_str().unwrap());
            }
            _ => {}
        }
    }
    assert!(open.is_none());
    let last = events.last().unwrap();
    assert_eq!(
        kind(last),
        format!("response.{}", last["response"]["status"].as_str().unwrap())
    );
    assert_eq!(last["response"]["output"], json!(items));
    last["response"].clone()
}

fn output_shape(resp: &Value) -> Vec<&str> {
    resp["output"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["type"].as_str().unwrap())
        .collect()
}

#[test]
fn responses_stream_follows_the_event_grammar() {
    let server = Server::start();
    let body = json!({"model": "offline", "input": "hi", "stream": true});
    let fin = check_responses_stream(&server.responses(&body));
    assert_eq!(output_shape(&fin), ["reasoning", "message"]);
    assert_eq!(fin["output"][1]["content"][0]["text"], "Hello from stub.");
    assert_eq!(fin["output"][1]["content"][0]["annotations"], json!([]));

    // Text, a call, more text: items must stay in generation order in both modes.
    let mixed = format!("before{TOOL_REPLY}after");
    let body = json!({
        "model": "offline", "input": emit(mixed), "enable_thinking": false,
        "tools": [{"type": "function", "name": "write_file",
            "parameters": write_file_tool()[0]["function"]["parameters"]}],
    });
    let fin =
        check_responses_stream(&server.responses(&with(body.clone(), json!({"stream": true}))));
    assert_eq!(output_shape(&fin), ["message", "function_call", "message"]);
    let args: Value =
        serde_json::from_str(fin["output"][1]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["path"], "42");
    let plain = server.responses(&body).json();
    assert_eq!(
        output_shape(&plain),
        ["message", "function_call", "message"]
    );
    assert_eq!(plain["usage"], fin["usage"]);
    let ids: BTreeSet<&str> = fin["output"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids.len(), 3, "item ids must be unique");
}

#[test]
fn responses_cut_off_by_max_output_tokens_are_incomplete() {
    let server = Server::start();
    let body = json!({
        "model": "offline", "input": emit("abcdef"), "enable_thinking": false, "max_output_tokens": 3,
    });
    let plain = server.responses(&body).json();
    let streamed = check_responses_stream(&server.responses(&with(body, json!({"stream": true}))));
    for resp in [plain, streamed] {
        assert_eq!(resp["status"], "incomplete");
        assert_eq!(resp["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(resp["output"][0]["content"][0]["text"], "abc");
    }
}

#[test]
fn responses_output_can_be_sent_back_as_input() {
    let server = Server::start();
    let tools =
        json!([{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]);
    let user = json!({"role": "user", "content": "weather?"});
    let body = json!({"model": "offline", "input": [user], "tools": tools});
    let first = server.responses(&body).json();
    assert_eq!(output_shape(&first), ["reasoning", "function_call"]);
    let mut input = vec![user];
    input.extend(first["output"].as_array().unwrap().iter().cloned());
    input.push(json!({
        "type": "function_call_output",
        "call_id": first["output"][1]["call_id"],
        "output": [{"type": "input_text", "text": "sunny"}],
    }));
    let resp = server.responses(&json!({"model": "offline", "input": input, "tools": tools}));
    assert_eq!(resp.status, 200, "{}", resp.text());
}

#[test]
fn previous_response_id_is_refused_because_nothing_is_stored() {
    let server = Server::start();
    let body = json!({"model": "offline", "input": "hi", "previous_response_id": "resp_1"});
    server.responses(&body).assert_error(400);
}

#[test]
fn a_small_kv_pool_shared_by_many_requests_still_finishes_all_of_them() {
    let server = Server::start_with(&["--max-kv-pages", "40"]);
    thread::scope(|scope| {
        for i in 0..24 {
            let server = &server;
            scope.spawn(move || {
                let body = with(
                    chat_body(&format!("{i} stub_loop {}", emit("0123456789"))),
                    json!({"max_tokens": 200}),
                );
                let resp = server.chat(&body);
                assert_eq!(resp.status, 200, "{}", resp.text());
                assert_eq!(resp.json()["usage"]["completion_tokens"], 200);
            });
        }
    });
    assert_eq!(server.chat(&chat_body("hi")).status, 200);
}
