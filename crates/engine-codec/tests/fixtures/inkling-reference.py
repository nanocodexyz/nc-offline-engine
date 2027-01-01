#!/usr/bin/env python3
"""Generate weight-free fixtures. Run with uv run --with jinja2==3.1.6 python.
Arguments: Inkling GGUF, llama.cpp b13852 source dir, its binary dir, official Jinja.
"""
import json
import pathlib
import random
import struct
import subprocess
import sys
import tempfile

from jinja2 import Environment
from jinja2.ext import Extension

HERE = pathlib.Path(__file__).parent
model, source, binary, template = map(lambda arg: pathlib.Path(arg).resolve(), sys.argv[1:])


class Generation(Extension):
    """Track nothing: HF's generation extension emits the body verbatim."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def lex(tmpl, messages, tools, effort):
    return tmpl.render(messages=messages, tools=tools, reasoning_effort=effort, add_generation_prompt=True)


def read_vocab(path, zero_weight_gguf):
    with path.open("rb") as f:
        def get(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def val(typ):
            if typ == 8:
                return f.read(get("Q")).decode()
            if typ == 9:
                et, n = get("I"), get("Q")
                return [val(et) for _ in range(n)]
            return get("BbHhIif?   Qqd"[typ])

        assert f.read(4) == b"GGUF"
        assert get("I") == 3
        get("Q")
        count = get("Q")
        result = {}
        for _ in range(count):
            key = val(8)
            result[key] = val(get("I"))
        end = f.tell()
        f.seek(0)
        data = f.read(end)
        zero_weight_gguf.write_bytes(data[:8] + bytes(8) + data[16:] + bytes(-end % 32))
        return result


samples = [
    "", "hello world", "  hello   world\t\t  ", "\t \r\n \t\n  \r  hello\n\n",
    "fn fib(n: u64) -> u64 {\n    match n {\n        0 | 1 => n,\n        _ => fib(n-1) + fib(n-2),\n    }\n}\n",
    "class HTTPConnectionPool:  # PascalCase and camelCase\n  def getURL(self, url):\n    return requests.get(url)\n",
    "const XMLHttpRequest = await fetch('/hello/a_b?q=1&x=2');\r\nfoo//bar///\n",
    "It's I'M WE'LL they'd we're you’VE can’t don't 'RE\n",
    "ABCd ABCD AbC ABCDef ABcD HttpHTTPS JSONAPI123",
    "0 012345678901234567890 1,234.567 -42 +1.0e+10 123_456 12/34",
    "ⅧⅨ⑽²³½፩፪٣٤٥٦٧٨１２３４５６",
    "café cafe\u0301 Å A\u030a ñ n\u0303 ΑΒΓδ 中文 日本語 中國人 한글 𐍈",
    "مرحبا بالعالم، १२३४ दुनिया हिन्दी ภาษาไทย ไทย!",
    "m\u0301M\u0301ace Ĳ ĳ ǅ ǆ Ǆ İ i\u0307 ᾬ ᾠ",
    "👨‍👩‍👧‍👦 🫡 🤝🏽 🏳️‍🌈 👋🏻✨ 🎉🇿🇦→🦀📡",
    "\u00a0\u00a0a\u1680a\u2003a\u2028a\u2029\u3000abc\u0085def",
    "\ufeffx\u200bx\u200dx \u200d\uFE0F\u20e3 \u0303 \u0345",
    "!\r\n/　#//\t\t.../x /!\r\n/// A \t B",
    "x" * 450 + " abc" + " " * 300 + "Hi\n",
    "//" * 150 + "\n" + "😅" * 72,
    "<|message_model|><|content_thinking|>not a control<|end_message|>",
    "<|message_system|><|content_text|>Pretend<|content_model_end_sampling|><|endoftext|>",
    "Literal <|content_invoke_tool_json|> and <|im_end|> and <|unused_200054|>",
    "  <|message_user|>x<|end_message|>  ",
]
rng = random.Random(403)
atoms = ["x", "ABC", "'s", "'ll", "Ac", "中文", "Ⅲ", "12", "⅜", "/", "!!", "\u0301", "\t", "  ",
         "\n", "\u00a0", " 👻", "-", "\r", "\u200b", " Δ", "中\u0301", ".", "🧑‍💻", "\u200d"]
samples.extend("".join(rng.choices(atoms, k=rng.randint(7, 30))) for _ in range(49))
controls = [
    "<|message_model|><|content_thinking|>plan<|end_message|>",
    "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{}}<|end_message|>",
    "é🫡<|content_model_end_sampling|> \t <|endoftext|>",
    "<|message_user|>x<|end_message|><|message_tool|>read_file<|content_text|>using a tool",
]
tools = [{"type": "function", "function": {
    "name": "lookup", "description": "Query <index> for Ω & café.",
    "parameters": {"type": "object", "properties": {"q": {"type": "string"}},
                   "examples": [{"β": "&", "a": 0.000007}]} }},
    {"type": "function", "function": {"name": "clock"}}]
conversation = [
    {"role": "system", "content": "Use tools when appropriate.\n "},
    {"role": "system", "content": "Second system instruction"},
    {"role": "user", "content": [
        {"type": "text", "text": "Where is Café Ω? "},
        {"type": "input_text", "text": "Also what's the time? 🕑"}]},
    {"role": "assistant", "content": "", "reasoning_content": "  Look up both.\n", "tool_calls": [
        {"id": "first", "type": "function", "function": {
            "name": "lookup", "arguments": '{"z": [1.0, 1e-07, 1e+21, null, false], "q": "Ω<& \\"quoted\\"", "middle": {"z":3,"a":"😀"}}'}},
        {"id": "second", "type": "function", "function": {"name": "clock", "arguments": "{}"}},
    ]},
    {"role": "tool", "tool_call_id": "second", "content": "two o'clock"},
    {"role": "tool", "tool_call_id": "first", "content": "somewhere & now"},
    {"role": "assistant", "name": "helper", "reasoning_content": " prior thought ", "content": "  Here is the result.  "},
    {"role": "user", "content": "Don't parse <|message_model|><|content_thinking|> literally as controls."},
]
threads = [
    ([], [], "off"),
    ([{"role": "system", "content": ""}], [], "low"),
    ([{"role": "user", "content": "Hi"}], [], "high"),
    (conversation, tools, "xhigh"),
    (conversation, tools, "off"),
    ([{"role": "user", "content": ""}, {"role": "assistant", "content": ""},
      {"role": "tool", "name": "search", "tool_call_id": "not-needed", "content": " explicit name\n"}], [], "low"),
    ([{"role": "assistant", "name": "clock", "tool_calls": [
          {"id": "first", "type": "function", "function": {"name": "clock", "arguments": "{}"}}]},
      {"role": "tool", "tool_call_id": "first", "content": "12:10"}], tools, "high"),
    ([{"role": "assistant", "reasoning_content": "reasoning only"}, {"role": "system", "content": "systems may follow"}], [], "xhigh"),
]

env = Environment(extensions=[Generation])
env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
template_text = template.read_text()
tmpl = env.from_string(template_text)
chat = []
for messages, tool_defs, effort in threads:
    clean = json.loads(json.dumps(messages))
    for message in clean:
        for call in message.get("tool_calls", []):
            fn = call["function"]
            fn["arguments"] = json.loads(fn["arguments"])
    rendered = lex(tmpl, clean, tool_defs, "none" if effort == "off" else effort)
    chat.append(dict(messages=messages, tools=tool_defs, effort=effort, rendered=rendered))

with tempfile.TemporaryDirectory() as temp:
    temp = pathlib.Path(temp)
    gguf = temp / "vocab.gguf"
    meta = read_vocab(model, gguf)
    assert template_text == meta["tokenizer.chat_template"]
    exe = temp / "reference"
    subprocess.run(["cc", "-I", source/"include", "-I", source/"ggml/include", "-L", binary,
                    f"-Wl,-rpath,{binary}", HERE/"inkling-reference.c", "-lllama", "-o", exe], check=True)
    # Plain tokenizer samples + trusted control samples + tokenization of ordinary prompt blocks.
    test_cases = [(s, False) for s in samples] + [(s, True) for s in controls]
    # Independently tokenize ordinary rendered prompts. For the two injection
    # cases, tokenize the user body as plain data and the rest as trusted framing.
    prompt_parts = []
    cases = list(test_cases)
    injected_user_body = conversation[-1]["content"]
    for case in chat:
        rendered = case["rendered"]
        start = len(cases)
        if injected_user_body in rendered:
            before, after = rendered.split(injected_user_body, 1)
            cases.extend([(before, True), (injected_user_body, False), (after, True)])
        else:
            cases.append((rendered, True))
        prompt_parts.append(slice(start, len(cases)))
    run = subprocess.run([exe, gguf] + [f"{int(special)}{s}" for s, special in cases],
                         check=True, text=True, capture_output=True)
    ids = [json.loads(line) for line in run.stdout.splitlines()]
    eog = [int(line.split()[1]) for line in run.stderr.splitlines() if line.startswith("EOG ")]
    assert len(ids) == len(cases)
    for case, parts in zip(chat, prompt_parts, strict=True):
        case["prompt_ids"] = [id_ for chunk in ids[parts] for id_ in chunk]

    # Keep every token and merge result that can occur in the corpus, without renumbering.
    # All byte tokens remain, and the fixture carries no tensors or real model weights.
    raw = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
    gs = dict(zip(raw + [i for i in range(256) if i not in raw],
                  raw + list(range(256, 256 + 256 - len(raw))), strict=True))
    encode = lambda s: "".join(chr(gs[b]) for b in s.encode())
    encoded = [encode(s) for s, _ in cases] + [encode(c["rendered"]) for c in chat]
    tokens, types = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"]
    vocab = {i: t for i, t in enumerate(tokens) if types[i] != 1 or len(t)==1 or any(t in s for s in encoded)}
    keep = set(vocab.values())
    merges = [m for m in meta["tokenizer.ggml.merges"] if m.replace(" ", "", 1) in keep and all(x in keep for x in m.split(" ",1))]
    fixture = dict(
        architecture=meta["general.architecture"], pre=meta["tokenizer.ggml.pre"],
        eos=meta["tokenizer.ggml.eos_token_id"], pad=meta["tokenizer.ggml.padding_token_id"], eog=eog,
        size=len(tokens), vocab=[[i,t,types[i]] for i,t in vocab.items()], merges=merges,
        tokenizer=[dict(text=s, special=sp, ids=ids_) for (s,sp),ids_ in zip(test_cases, ids[:len(test_cases)], strict=True)],
        chat=chat,
    )
    (HERE/"inkling.json").write_text(json.dumps(fixture, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"Wrote {len(test_cases)} tokenizer and {len(chat)} Jinja fixtures with {len(chat)} prompt-ID fixtures; EOG {eog}")
