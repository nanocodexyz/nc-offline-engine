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

## Verification

    cargo test --workspace
    cargo build --release -p engine-sim
    ./target/release/engine-sim --all-canaries
    ./crates/engine-sim/sweep.sh 0 2000 6
