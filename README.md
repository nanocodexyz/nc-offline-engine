# nc-offline-engine

Custom Rust + Metal inference server (nc-offline-server) for nc --model offline (Qwen4-35B-A3B / Spellbreaker v2 on Apple Silicon).

## Architecture

- crates/engine-core: lock-free, #![forbid(unsafe_code)] continuous-batching scheduler, 32-token aligned GDN/KV prefix cache with semantic checkpoint hints, persistent SSD prefix cache hooks, memory governor, and speculative decoding (DFlash2 drafts and copies from the context) that verifies as many rows as their expected tokens are worth in step time.
- crates/engine-sim: deterministic simulation testing harness (8 invariant canaries, multi-thousand-seed sweep).
- crates/engine-codec: GGUF BPE tokenizer, Qwen4 chat template, OpenAI /v1/chat/completions and /v1/responses streaming codec.
- crates/engine-server: HTTP server with decoupled tokenization, zero-copy mmap weight startup, and persistent SSD prefix KV+GDN caching.
- hal/: Metal compute kernels (exact Cauchy-Schwarz 4-bit WHT_32 LM-head pruning, IQ4_SOA32 MoE, fused HC MMA, Split-KV GQA-8 attention, QSA top-512 indexer, DFlash2 draft).

## Models

The HAL picks a backend from general.architecture in the GGUF:

- anything but the next one: the Qwen4 backend (hal/src/qwen4_engine.mm).
- inkling2_loop, such as Inkling 2 Mini: the Inkling backend (hal/src/inkling_engine.mm, hal/kernels/inkling.metal). It maps the GGUF as it is, without a repacked copy, and reads F32, Q8_0 and IQ4_NL tensors. Every pass over the core layers has its own KV and convolution state. Sliding-window layers keep a ring of 1,024 tokens per slot; only the full-attention layers use KV pages. --loop-count sets the number of passes (1 to 6), for models trained with a variable loop. The ANE does not apply to it, and it refuses --expert-memory-gb. Its DFlash 2 drafter (incoai/Inkling-2-Mini-DFlash2: config.json and model.safetensors) is read from the folder draft beside the GGUF or from --draft-dir; without one, or with another number of passes than the drafter was trained for, only copies of earlier text are drafted. The drafter adds 0.5 GB and 42 MB per slot.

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

## Prefix cache on disk

    nc-offline-server --prefix-cache-dir ~/.cache/nc-offline --prefix-cache-gb 16

All requests share one pool of KV pages, 65,536 tokens by default. When conversations no longer fit in it together, the server saves the one that has to make room and loads it back for its next turn, instead of computing the prompt again. It also keeps the system prompt, so the first request after a start is fast. A conversation that grows writes only what it added, plus one recurrent state: 44 MB for Qwen4 and 172 MB for Inkling 2 Mini. After a long reply it can write a second one, from the prompt, for clients that leave the reasoning out of the reply they send back. A token takes 6.4 KB and 33 KB. The files used least recently are deleted once all of them exceed --prefix-cache-gb. They are derived from the prompts, and only their owner can read them.

Without --prefix-cache-dir nothing is written. --max-kv-pages makes the pool larger: 4096 pages take 0.4 GB more for Qwen4 and 2.1 GB more for Inkling 2 Mini. It also raises the context window the server reports.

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
- A stream with nothing to send for 15 seconds (a queued request, a long prompt, a tool call that is not complete yet) gets an SSE comment, so that clients do not take it for dead. The comments stop once the engine has made no step for 120 seconds. NC_OFFLINE_KEEP_ALIVE_MS and NC_OFFLINE_STEP_LIMIT_MS change the two times.
- The connection closes after every response. There is no HTTP keep-alive.

Without "seed" every request gets a random one. Without a token limit a reply may use the rest of the context window.

## Verification

    scripts/check            # formatting, lints, tests, simulator; on macOS also the GPU kernel and residency tests
    scripts/check --model    # also the real model: isolation between requests, sampled speed, first request after a pause

The Inkling kernels have a test without a model (make -C hal test-inkling, part of scripts/check). With the model, hal/tests/test_inkling_parity compares greedy output with a reference run, test_inkling_state checks slot reuse, checkpoints, the prefix cache file, batches and drafts, and test_inkling_bench measures speed. test_inkling_draft runs the drafter in the loop and times steps of several rows, and test_inkling_draft_taps runs it alone on recorded hidden states. Build them with make -C hal build/test_inkling_parity and so on. INK_DUMP, INK_PROFILE and INK_TIMING print what the backend does.

crates/engine-sim also runs agents that take turns with long contexts: engine-sim --agents 4,35000,12,2048 prints the tokens each step computes again, without and with the prefix cache on disk.

crates/engine-server/tests/protocol.rs starts the real server binary with a stub HAL on a free port and tests it over HTTP. It needs no GPU and no model. SEEDS=20000 scripts/check widens the simulator sweep.
