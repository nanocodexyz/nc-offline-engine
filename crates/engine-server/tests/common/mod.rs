//! Starts the real server binary on an ephemeral port and talks to it over raw TCP sockets.
#![allow(
    clippy::doc_markdown,
    clippy::format_collect,
    clippy::needless_pass_by_value
)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::OnceLock;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use engine_codec::gguf_vocab::{TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL};
use engine_codec::tokenizer::build_gpt2_tables;
use serde_json::{Value, json};

const IO_TIMEOUT: Duration = Duration::from_secs(30);

/// The stub build of the server. When this package was built against the real HAL (macOS default),
/// build a second, stub-linked copy so that a plain "cargo test" still runs every protocol test.
fn server_binary() -> &'static PathBuf {
    static BINARY: OnceLock<PathBuf> = OnceLock::new();
    BINARY.get_or_init(|| {
        let built = PathBuf::from(env!("CARGO_BIN_EXE_nc-offline-server"));
        if cfg!(stub_hal) {
            return built;
        }
        let target = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("stub-hal");
        let status = Command::new(env!("CARGO"))
            .args(["build", "--quiet", "-p", "engine-server", "--manifest-path"])
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
            .arg("--target-dir")
            .arg(&target)
            .env("NC_OFFLINE_STUB_HAL", "1")
            .status()
            .expect("run cargo for the stub server");
        assert!(status.success(), "building the stub server failed");
        target.join("debug").join("nc-offline-server")
    })
}

pub(crate) struct Server {
    child: Child,
    pub(crate) addr: SocketAddr,
}

impl Server {
    pub(crate) fn start() -> Self {
        Self::start_with(&[])
    }

    pub(crate) fn start_with(args: &[&str]) -> Self {
        Self::start_with_env(args, &[])
    }

    pub(crate) fn start_with_env(args: &[&str], env: &[(&str, &str)]) -> Self {
        let mut child = Command::new(server_binary())
            .args(["--port", "0"])
            .args(args)
            .envs(env.iter().copied())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn server");
        let (tx, log) = mpsc::channel();
        let stderr = BufReader::new(child.stderr.take().unwrap());
        thread::spawn(move || {
            // Keep reading after the first line so that the server never blocks on a full pipe.
            for line in stderr.lines().map_while(Result::ok) {
                let _ = tx.send(line);
            }
        });
        let line = log
            .recv_timeout(IO_TIMEOUT)
            .expect("server printed nothing");
        let addr = line
            .rsplit_once("http://")
            .unwrap_or_else(|| panic!("unexpected first log line: {line}"))
            .1
            .parse()
            .expect("listen address");
        let server = Self { child, addr };
        server.wait_for("ready", |s| s.get("/ready").status == 200);
        server
    }

    pub(crate) fn wait_for(&self, what: &str, mut done: impl FnMut(&Self) -> bool) {
        let start = Instant::now();
        while !done(self) {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "timed out: {what}"
            );
            thread::sleep(Duration::from_millis(50));
        }
    }

    pub(crate) fn connect(&self) -> TcpStream {
        // A machine with a full connection tracking table drops loopback SYN packets, and the kernel
        // waits 1, 3, 7... seconds to resend one. Retrying sooner keeps that out of the timings.
        let stream = (0..120)
            .find_map(|_| TcpStream::connect_timeout(&self.addr, Duration::from_millis(250)).ok())
            .expect("connect");
        stream.set_read_timeout(Some(IO_TIMEOUT)).unwrap();
        stream
    }

    pub(crate) fn send_raw(&self, bytes: &[u8]) -> TcpStream {
        let mut stream = self.connect();
        // The server may answer and close before it has read everything.
        let _ = stream.write_all(bytes);
        stream
    }

    pub(crate) fn raw(&self, bytes: &[u8]) -> Response {
        Response::read(self.send_raw(bytes))
    }

    pub(crate) fn get(&self, path: &str) -> Response {
        self.raw(format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes())
    }

    pub(crate) fn open(&self, path: &str, body: &Value) -> TcpStream {
        self.send_raw(&post_bytes(path, body.to_string().as_bytes()))
    }

    pub(crate) fn post(&self, path: &str, body: &Value) -> Response {
        Response::read(self.open(path, body))
    }

    pub(crate) fn chat(&self, body: &Value) -> Response {
        self.post("/v1/chat/completions", body)
    }

    pub(crate) fn responses(&self, body: &Value) -> Response {
        self.post("/v1/responses", body)
    }

    pub(crate) fn status(&self) -> Value {
        self.get("/status").json()
    }

    pub(crate) fn active_lanes(&self) -> u64 {
        self.status()["active_lanes"].as_u64().unwrap()
    }

    pub(crate) fn wait_active(&self, n: u64) {
        self.wait_for(&format!("active_lanes == {n}"), |s| s.active_lanes() == n);
    }

    pub(crate) fn terminate(&self) {
        let pid = self.child.id().to_string();
        let status = Command::new("kill").args(["-TERM", &pid]).status().unwrap();
        assert!(status.success());
    }

    pub(crate) fn wait_exit(&mut self, limit: Duration) -> ExitStatus {
        let start = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            assert!(
                start.elapsed() < limit,
                "server still running after {limit:?}"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Writes a tokenizer-only GGUF file into a new directory and returns the directory.
///
/// It is the built-in stub tokenizer plus one token for each word of the fixed system preamble. The
/// built-in one spends 35 byte tokens there, so all its prompts share a cached 32-token page and
/// never start from position 0 again. With the real vocabulary, and with this one, they can.
pub(crate) fn word_tokenizer_dir(name: &str) -> PathBuf {
    let (byte_chars, _) = build_gpt2_tables();
    let mut tokens: Vec<String> = byte_chars.iter().map(ToString::to_string).collect();
    let mut types = vec![TOKEN_TYPE_NORMAL; tokens.len()];
    for control in [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ] {
        tokens.push(control.to_owned());
        types.push(TOKEN_TYPE_CONTROL);
    }
    let mut merges = Vec::new();
    for word in [
        "system",
        "Reasoning",
        "\u{120}effort",
        "\u{120}is",
        "\u{120}set",
        "\u{120}to",
    ] {
        let chars: Vec<String> = word.chars().map(String::from).collect();
        for end in 1..chars.len() {
            merges.push(format!("{} {}", chars[..end].concat(), chars[end]));
            tokens.push(chars[..=end].concat());
            types.push(TOKEN_TYPE_NORMAL);
        }
    }
    write_tokenizer(name, "qwen4", &tokens, &types, &merges)
}

/// Inkling's control tokens, each at the id of a byte that is never part of a test's text, so that
/// `emit` can write them.
pub(crate) const INKLING_CONTROLS: [(u8, &str); 8] = [
    (0xf0, "<|message_model|>"),
    (0xf1, "<|message_system|>"),
    (0xf2, "<|message_user|>"),
    (0xf3, "<|message_tool|>"),
    (0xf4, "<|content_text|>"),
    (0xf5, "<|content_thinking|>"),
    (0xf6, "<|content_invoke_tool_json|>"),
    (0xf7, "<|end_message|>"),
];

/// Like the built-in stub tokenizer, but for the Inkling format.
pub(crate) fn inkling_tokenizer_dir(name: &str) -> PathBuf {
    let (byte_chars, _) = build_gpt2_tables();
    let mut tokens: Vec<String> = byte_chars.iter().map(ToString::to_string).collect();
    let mut types = vec![TOKEN_TYPE_NORMAL; tokens.len()];
    for control in [
        "<|content_xml|>",
        "<|content_model_end_sampling|>",
        "<|endoftext|>",
    ] {
        tokens.push(control.to_owned());
        types.push(TOKEN_TYPE_CONTROL);
    }
    for (id, control) in INKLING_CONTROLS {
        // The tokenizer needs a token for every byte, so the displaced one moves to the end.
        let end = tokens.len();
        tokens.push(control.to_owned());
        types.push(TOKEN_TYPE_CONTROL);
        tokens.swap(usize::from(id), end);
        types.swap(usize::from(id), end);
    }
    tokens.push("Reasoning".to_owned());
    types.push(TOKEN_TYPE_NORMAL);
    write_tokenizer(name, "inkling2_loop", &tokens, &types, &[])
}

fn write_tokenizer(
    name: &str,
    architecture: &str,
    tokens: &[String],
    types: &[i32],
    merges: &[String],
) -> PathBuf {
    let text = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
    let array = |key: &str, kind: u32, len: usize| {
        let mut out = text(key);
        out.extend_from_slice(&9_u32.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&(len as u64).to_le_bytes());
        out
    };
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&3_u32.to_le_bytes());
    gguf.extend_from_slice(&0_u64.to_le_bytes());
    gguf.extend_from_slice(&6_u64.to_le_bytes());
    gguf.extend(text("general.architecture"));
    gguf.extend_from_slice(&8_u32.to_le_bytes());
    gguf.extend(text(architecture));
    for (key, items) in [
        ("tokenizer.ggml.tokens", tokens),
        ("tokenizer.ggml.merges", merges),
    ] {
        gguf.extend(array(key, 8, items.len()));
        for item in items {
            gguf.extend(text(item));
        }
    }
    gguf.extend(array("tokenizer.ggml.token_type", 5, types.len()));
    for kind in types {
        gguf.extend_from_slice(&kind.to_le_bytes());
    }
    for (key, id) in [("eos", 257_u32), ("padding", 258)] {
        gguf.extend(text(&format!("tokenizer.ggml.{key}_token_id")));
        gguf.extend_from_slice(&4_u32.to_le_bytes());
        gguf.extend_from_slice(&id.to_le_bytes());
    }

    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tokenizer.gguf"), gguf).unwrap();
    dir
}

pub(crate) fn post_bytes(path: &str, body: &[u8]) -> Vec<u8> {
    let mut out = format!(
        "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )
    .into_bytes();
    out.extend_from_slice(body);
    out
}

/// A user message that makes the stub HAL reply with exactly these bytes, one token per byte.
pub(crate) fn emit(reply: impl AsRef<[u8]>) -> String {
    let hex: String = reply.as_ref().iter().map(|b| format!("{b:02x}")).collect();
    format!("stub_emit:{hex};")
}

/// A non-thinking chat request with one user message.
pub(crate) fn chat_body(user: &str) -> Value {
    json!({
        "model": "offline",
        "messages": [{"role": "user", "content": user}],
        "enable_thinking": false,
    })
}

pub(crate) fn with(mut body: Value, extra: Value) -> Value {
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

pub(crate) struct Response {
    pub(crate) status: u16,
    pub(crate) head: String,
    pub(crate) body: Vec<u8>,
    /// Set when the connection ended with an error (for example a reset) instead of a clean close.
    pub(crate) io_error: Option<ErrorKind>,
}

impl Response {
    pub(crate) fn read(mut stream: TcpStream) -> Self {
        let mut raw = Vec::new();
        let io_error = stream.read_to_end(&mut raw).err().map(|e| e.kind());
        Self::parse(&raw, io_error)
    }

    pub(crate) fn parse(raw: &[u8], io_error: Option<ErrorKind>) -> Self {
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap_or_else(|| {
                panic!(
                    "no response head ({io_error:?}): {:?}",
                    String::from_utf8_lossy(raw)
                )
            });
        let head = String::from_utf8(raw[..split].to_vec()).unwrap();
        let status = head.split(' ').nth(1).unwrap().parse().unwrap();
        Self {
            status,
            head,
            body: raw[split + 4..].to_vec(),
            io_error,
        }
    }

    pub(crate) fn text(&self) -> &str {
        std::str::from_utf8(&self.body).expect("response body is UTF-8")
    }

    pub(crate) fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("bad json ({e}, {:?}): {}", self.io_error, self.text()))
    }

    /// The "data:" payloads, without the final [DONE].
    pub(crate) fn events(&self) -> Vec<Value> {
        self.text()
            .split("\n\n")
            .filter_map(|frame| frame.lines().find_map(|l| l.strip_prefix("data: ")))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str(data).expect("event json"))
            .collect()
    }

    pub(crate) fn done(&self) -> bool {
        self.text().ends_with("data: [DONE]\n\n")
    }

    /// Joins one string field over all chat deltas.
    pub(crate) fn joined(&self, field: &str) -> String {
        self.events()
            .iter()
            .filter_map(|e| e["choices"][0]["delta"][field].as_str())
            .collect()
    }

    pub(crate) fn finish_reason(&self) -> Option<String> {
        self.events().iter().find_map(|e| {
            e["choices"][0]["finish_reason"]
                .as_str()
                .map(ToOwned::to_owned)
        })
    }

    pub(crate) fn assert_error(&self, status: u16) -> Value {
        assert_eq!(self.status, status, "{}", self.text());
        assert_eq!(self.io_error, None, "error response was cut off by a reset");
        let error = self.json()["error"].clone();
        assert!(
            error["message"].as_str().is_some_and(|m| !m.is_empty()),
            "{error}"
        );
        error
    }
}
