# Inkling codec reference fixtures

`inkling.json` is generated from the Apache-2.0 thinkingmachines/Inkling-2-Mini
vocabulary and official chat template. The sparse vocabulary preserves original
token IDs and relative merge ranks for the corpus. It contains no tensor data.

The tokenizer reference is llama.cpp `b13852`: the helper loads only GGUF metadata,
with no GPU device or weights. The prompt reference executes the upstream Jinja
template with the Transformers-style `tojson` filter and canonicalized tool
argument objects. The generator checks that the template matches GGUF metadata.
Expected IDs for prompts with literal controls in user text are assembled from
separate reference calls for framing and user data.

From the repository root, regenerate with:

    curl -fL https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/main/chat_template.jinja \
      -o /tmp/inkling-chat-template.jinja
    uv run --no-project --with jinja2==3.1.6 python \
      crates/engine-codec/tests/fixtures/inkling-reference.py \
      /path/to/Inkling-2-Mini-IQ4_NL.gguf \
      /path/to/llama.cpp-b13852 /path/to/llama-b13852 \
      /tmp/inkling-chat-template.jinja

The template used has SHA-256
`53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc`.
The normal crate tests need only the generated fixture. Set `INKLING_CODEC_GGUF`
to also exercise the GGUF reader and full vocabulary on the same corpus:

    INKLING_CODEC_GGUF=/path/to/Inkling-2-Mini-IQ4_NL.gguf \
      cargo test -p engine-codec --release --test inkling_tests -- --nocapture
