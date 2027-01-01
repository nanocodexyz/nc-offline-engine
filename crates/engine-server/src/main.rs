#[forbid(unsafe_code)]
mod cli;
mod hal_ffi;
#[forbid(unsafe_code)]
mod handlers;
#[forbid(unsafe_code)]
mod http;
#[forbid(unsafe_code)]
mod prefix_cache;
#[forbid(unsafe_code)]
mod worker;

use std::collections::VecDeque;
use std::env;
use std::io::{ErrorKind, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use engine_core::types::KV_PAGE_TOKENS;

use crate::cli::{ParseOutcome, ServerConfig, parse_args};
use crate::hal_ffi::{install_signal_handlers, poll_readable, shutdown_requested};
use crate::handlers::handle_connection;
use crate::http::{close_gracefully, write_error_response};
use crate::worker::{SharedState, WorkerCommand, run_worker_thread};

const CMD_CHANNEL_CAP: usize = 256;
const MAX_ACTIVE_CONNS: u32 = 128;
const CONN_POOL_THREADS: usize = 16;
const ACCEPT_POLL_MS: i32 = 50;
const SHUTDOWN_POLL_MS: u64 = 10;
const REJECT_QUEUE_CAP: usize = 64;
const SHUTDOWN_DRAIN: Duration = Duration::from_secs(2);

/// Counts one unit until dropped, also when its thread panics.
pub(crate) struct CountGuard(Arc<AtomicU32>);

impl CountGuard {
    pub(crate) fn new(counter: &Arc<AtomicU32>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}

impl Drop for CountGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn log_stderr(msg: &str) {
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(msg.as_bytes());
    let _ = err.write_all(b"\n");
}

fn log_stdout(msg: &str) {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(msg.as_bytes());
    let _ = out.write_all(b"\n");
}

fn run_server(cfg: ServerConfig) -> Result<(), String> {
    let paths = cfg.resolve_paths()?;
    install_signal_handlers();

    let bind_addr = cfg.bind_addr();
    let listener =
        TcpListener::bind(&bind_addr).map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed to set nonblocking listener: {e}"))?;

    let initial_ctx = cfg.max_kv_pages.saturating_mul(KV_PAGE_TOKENS);
    let shared = Arc::new(SharedState::new(initial_ctx));
    let (cmd_tx, cmd_rx) = mpsc::sync_channel::<WorkerCommand>(CMD_CHANNEL_CAP);

    let worker_shared = Arc::clone(&shared);
    let worker_handle = thread::Builder::new()
        .name("hal-worker".to_owned())
        .spawn(move || {
            if let Err(err) = run_worker_thread(&cfg, &paths, &worker_shared, &cmd_rx) {
                log_stderr(&format!("worker fatal error: {err}"));
                worker_shared.load_failed.store(true, Ordering::Release);
            }
        })
        .map_err(|e| format!("failed to spawn worker thread: {e}"))?;

    // Log the address the kernel gave us: with --port 0 it differs from the configured one.
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("failed to read listener address: {e}"))?;
    log_stderr(&format!(
        "nc-offline-server listening on http://{local_addr}"
    ));
    accept_loop(&listener, &shared, &cmd_tx, &worker_handle);

    let _ = cmd_tx.send(WorkerCommand::Shutdown);
    let worker_result = worker_handle.join();

    // The worker has told every request that it is over. Let the handlers pass that on.
    let start = Instant::now();
    while shared.open_requests.load(Ordering::Acquire) > 0 && start.elapsed() < SHUTDOWN_DRAIN {
        thread::sleep(Duration::from_millis(SHUTDOWN_POLL_MS));
    }

    if worker_result.is_err() {
        return Err("hardware worker panicked".to_owned());
    }
    if shared.load_failed.load(Ordering::Acquire) {
        return Err("hardware worker failed during initialization".to_owned());
    }
    Ok(())
}

/// Answers connections over the limit. One thread is enough, and it keeps the accept loop from
/// waiting for a client that is slow to take its refusal.
fn spawn_rejecter() -> mpsc::SyncSender<TcpStream> {
    let (tx, rx) = mpsc::sync_channel::<TcpStream>(REJECT_QUEUE_CAP);
    let _ = thread::Builder::new()
        .name("http-reject".to_owned())
        .spawn(move || {
            for mut stream in rx {
                let _ = write_error_response(&mut stream, 503, "too many open connections");
                close_gracefully(&stream, true);
            }
        });
    tx
}

struct ConnQueue {
    items: VecDeque<(TcpStream, CountGuard)>,
    idle_workers: usize,
    closed: bool,
}

struct ConnPool {
    state: Arc<(Mutex<ConnQueue>, Condvar)>,
}

impl ConnPool {
    fn new(shared: &Arc<SharedState>, cmd_tx: &mpsc::SyncSender<WorkerCommand>) -> Self {
        let state = Arc::new((
            Mutex::new(ConnQueue {
                items: VecDeque::with_capacity(CONN_POOL_THREADS),
                idle_workers: 0,
                closed: false,
            }),
            Condvar::new(),
        ));
        for _ in 0..CONN_POOL_THREADS {
            let q = Arc::clone(&state);
            let conn_shared = Arc::clone(shared);
            let conn_tx = cmd_tx.clone();
            let _ = thread::Builder::new()
                .name("http-conn".to_owned())
                .spawn(move || {
                    let (lock, cv) = &*q;
                    loop {
                        let job = {
                            let Ok(mut guard) = lock.lock() else {
                                break;
                            };
                            guard.idle_workers = guard.idle_workers.saturating_add(1);
                            while guard.items.is_empty() && !guard.closed {
                                guard = match cv.wait(guard) {
                                    Ok(g) => g,
                                    Err(_) => return,
                                };
                            }
                            guard.idle_workers = guard.idle_workers.saturating_sub(1);
                            guard.items.pop_front()
                        };
                        let Some((stream, _active_guard)) = job else {
                            break;
                        };
                        handle_connection(stream, &conn_shared, &conn_tx);
                    }
                });
        }
        Self { state }
    }

    fn dispatch(
        &self,
        stream: TcpStream,
        guard: CountGuard,
        shared: &Arc<SharedState>,
        cmd_tx: &mpsc::SyncSender<WorkerCommand>,
    ) {
        let (lock, cv) = &*self.state;
        let queued = if let Ok(mut q) = lock.lock() {
            if !q.closed && q.idle_workers > 0 {
                q.items.push_back((stream, guard));
                cv.notify_one();
                return;
            }
            Some((stream, guard))
        } else {
            Some((stream, guard))
        };
        if let Some((stream, guard)) = queued {
            let conn_shared = Arc::clone(shared);
            let conn_tx = cmd_tx.clone();
            let _ = thread::Builder::new()
                .name("http-conn".to_owned())
                .spawn(move || {
                    let _guard = guard;
                    handle_connection(stream, &conn_shared, &conn_tx);
                });
        }
    }
}

impl Drop for ConnPool {
    fn drop(&mut self) {
        let (lock, cv) = &*self.state;
        if let Ok(mut q) = lock.lock() {
            q.closed = true;
            cv.notify_all();
        }
    }
}

fn accept_loop(
    listener: &TcpListener,
    shared: &Arc<SharedState>,
    cmd_tx: &mpsc::SyncSender<WorkerCommand>,
    worker: &thread::JoinHandle<()>,
) {
    let active_conns = Arc::new(AtomicU32::new(0));
    let rejecter = spawn_rejecter();
    let pool = ConnPool::new(shared, cmd_tx);
    let listener_fd = listener.as_raw_fd();
    // Without its worker the server can only return errors. Exit, so that a supervisor restarts it.
    while !shutdown_requested() && !worker.is_finished() {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                if active_conns.load(Ordering::Acquire) >= MAX_ACTIVE_CONNS {
                    let _ = rejecter.try_send(stream);
                    continue;
                }
                let guard = CountGuard::new(&active_conns);
                pool.dispatch(stream, guard, shared, cmd_tx);
            }
            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                let _ = poll_readable(listener_fd, ACCEPT_POLL_MS);
            }
            Err(_) => {
                let _ = poll_readable(listener_fd, ACCEPT_POLL_MS);
            }
        }
    }
}

fn main() -> ExitCode {
    match parse_args(env::args()) {
        Ok(ParseOutcome::Help(text)) => {
            log_stdout(&text);
            ExitCode::SUCCESS
        }
        Ok(ParseOutcome::Config(cfg)) => match run_server(cfg) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                log_stderr(&format!("error: {err}"));
                ExitCode::FAILURE
            }
        },
        Err(err) => {
            log_stderr(&format!("argument error: {err}"));
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::cli::{ParseOutcome, find_gguf_files, parse_args};
    use super::worker::{SharedState, build_stub_tokenizer, prepare_submit_request};
    use engine_codec::openai::ChatCompletionRequest;
    use engine_codec::stream_parser::{StreamDelta, StreamParser};
    use engine_codec::tokenizer::StreamingDecoder;

    #[test]
    fn cli_idle_release_zero_maps_to_u64_max() {
        let args = vec![
            "nc-offline-server".to_owned(),
            "--port".to_owned(),
            "9090".to_owned(),
            "--idle-release-secs".to_owned(),
            "0".to_owned(),
            "--ane".to_owned(),
            "off".to_owned(),
            "--dflash".to_owned(),
            "on".to_owned(),
            "--max-concurrent".to_owned(),
            "4".to_owned(),
        ];
        let parsed = parse_args(args);
        assert!(parsed.is_ok());
        if let Ok(ParseOutcome::Config(cfg)) = parsed {
            assert_eq!(cfg.port, 9090);
            assert_eq!(cfg.idle_release_ms(), u64::MAX);
            assert!(!cfg.ane_enabled);
            assert!(cfg.dflash_enabled);
            assert_eq!(cfg.max_concurrent, 4);
        }
    }

    #[test]
    fn stub_tokenizer_preserves_think_and_tool_call_tags() {
        let tok_res = build_stub_tokenizer();
        assert!(tok_res.is_ok());
        let Ok(tok) = tok_res else {
            return;
        };
        let mut decoder = StreamingDecoder::new(false);
        let mut parser = StreamParser::new(true);
        let think_close = tok.special_token_id("</think>").unwrap_or(0);
        let tool_open = tok.special_token_id("<tool_call>").unwrap_or(0);
        let tool_close = tok.special_token_id("</tool_call>").unwrap_or(0);
        assert!(think_close > 0);
        assert!(tool_open > 0);
        assert!(tool_close > 0);

        let mut tokens: Vec<u32> = b"step1".iter().map(|&b| u32::from(b)).collect();
        tokens.push(think_close);
        tokens.push(tool_open);
        tokens.extend(
            b"\n<function=ping>\n<parameter=x>\n1\n</parameter>\n</function>\n"
                .iter()
                .map(|&b| u32::from(b)),
        );
        tokens.push(tool_close);

        let mut saw_reasoning = false;
        let mut saw_tool = false;
        for id in tokens {
            let text = decoder.push_token(&tok, id);
            for delta in parser.push(&text) {
                match delta {
                    StreamDelta::Reasoning(r) if !r.is_empty() => saw_reasoning = true,
                    StreamDelta::ToolCall { name, .. } if name == "ping" => saw_tool = true,
                    _ => {}
                }
            }
        }
        assert!(saw_reasoning);
        assert!(saw_tool);
    }

    #[test]
    fn cli_prefix_cache_dir_and_shard_order() {
        let args = vec![
            "nc-offline-server".to_owned(),
            "--prefix-cache-dir".to_owned(),
            "/tmp/nc-prefix-test".to_owned(),
        ];
        let parsed = parse_args(args);
        assert!(parsed.is_ok());
        if let Ok(ParseOutcome::Config(cfg)) = parsed {
            assert_eq!(
                cfg.prefix_cache_dir,
                Some(PathBuf::from("/tmp/nc-prefix-test"))
            );
        }

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!("nc-shard-order-{stamp}"));
        let _ = fs::create_dir_all(&dir);
        let core = dir.join("Qwen4-35B-A3B-uncensored-IQ4_XS-no-ple.gguf");
        let ple = dir.join("ple-Qwen4-35B-A3B-uncensored-Q4_0.gguf");
        let _ = fs::write(&core, vec![1u8; 64]);
        let _ = fs::write(&ple, vec![2u8; 32]);
        let found = find_gguf_files(&dir);
        assert_eq!(found, vec![core, ple]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn decoupled_prepare_submit_uses_shared_tokenizer() {
        let tok_res = build_stub_tokenizer();
        assert!(tok_res.is_ok());
        let Ok(tok) = tok_res else {
            return;
        };
        let shared = SharedState::new(4096);
        let _ = shared.tokenizer.set(Arc::new(tok));
        let _ = shared.stop_tokens.set(vec![257]);
        let body = concat!(
            r#"{"model":"offline","messages":[{"role":"user","content":"hello"}],"#,
            r#""max_tokens":32,"enable_thinking":false}"#
        );
        let parsed: Result<ChatCompletionRequest, _> = serde_json::from_str(body);
        assert!(parsed.is_ok());
        let Ok(req) = parsed else {
            return;
        };
        let prepared = prepare_submit_request(&shared, &req);
        assert!(prepared.is_ok());
        if let Ok(p) = prepared {
            assert!(!p.submit.prompt_tokens.is_empty());
            assert!(!p.thinking);
            assert_eq!(p.submit.max_tokens, 32);
        }
    }
}
