# nc-offline-engine

Custom Rust + Metal inference server (nc-offline-server) for nc --model offline (Qwen4-35B-A3B / Spellbreaker v2 on Apple Silicon).

## Architecture

- crates/engine-core: lock-free, #![forbid(unsafe_code)] continuous-batching scheduler, 32-token aligned GDN/KV prefix cache with semantic checkpoint hints, persistent SSD prefix cache hooks, memory governor, and bimodal DFlash2 speculative decoding controller.
- crates/engine-sim: deterministic simulation testing harness (8 invariant canaries, multi-thousand-seed sweep).
- crates/engine-codec: GGUF BPE tokenizer, Qwen4 chat template, OpenAI /v1/chat/completions and /v1/responses streaming codec.
- crates/engine-server: HTTP server with decoupled tokenization, zero-copy mmap weight startup, and persistent SSD prefix KV+GDN caching.
- hal/: Metal compute kernels (exact Cauchy-Schwarz 4-bit WHT_32 LM-head pruning, IQ4_SOA32 MoE, fused HC MMA, Split-KV GQA-8 attention, QSA top-512 indexer, DFlash2 draft).

## Build & Install (macOS Apple Silicon)

    make -C hal -j lib
    cargo build --release -p engine-server
    install -m 755 target/release/nc-offline-server ~/.cargo/bin/nc-offline-server
    install -m 644 hal/build/qwen4.metallib ~/.cargo/bin/qwen4.metallib

Then run:

    nc --model offline

## Less memory

By default the whole model is in memory. For Qwen4-35B-A3B in IQ4_XS that is about 20 GB, of which about 18 GB are its experts. On a Mac with less to spare, give the experts a limit:

    nc-offline-server --expert-memory-gb 6

Each layer then keeps the experts it used last in memory and reads the others from the SSD when a token needs them. Replies are the same, but slower: the GPU waits for the SSD at every layer that misses an expert. A higher limit means fewer reads. Long prompts read most experts of every layer.

## HTTP API

GET /health, /ready, /status and /v1/models. POST /v1/chat/completions and /v1/responses, both with or without "stream". The server listens on 127.0.0.1 unless --host says otherwise. It has no authentication, so keep it there.

It follows the OpenAI API, with these differences:

- temperature defaults to 0 (greedy), not 1. Greedy decoding is the fastest path. Send a temperature to sample.
- top_k is an extension. It defaults to 40, and the engine caps it at 64.
- reasoning_effort is off, low, high or xhigh. "none" means off, "minimal" means low, "medium" means high. The default is high.
- thinking_budget is an extension: the most reasoning tokens before the reply has to start. It defaults to 8192 at low, 16384 at high and 32768 at xhigh. The engine also ends reasoning that repeats the same passage four times in a row. Either way it writes a closing sentence and the model goes on to its reply.
- tool_choice "none" is honoured. "required" and a named tool are treated as "auto".
- response_format, logprobs and the penalties are ignored. n other than 1 is refused.
- /v1/responses does not store responses, so previous_response_id is refused.
- The connection closes after every response. There is no keep-alive.

Without "seed" every request gets a random one. Without a token limit a reply may use the rest of the context window.

## Verification

    scripts/check            # formatting, lints, tests, simulator; on macOS also the GPU kernel and residency tests
    scripts/check --model    # also the real model: isolation between requests, sampled speed, first request after a pause

crates/engine-server/tests/protocol.rs starts the real server binary with a stub HAL on a free port and tests it over HTTP. It needs no GPU and no model. SEEDS=20000 scripts/check widens the simulator sweep.
