#!/usr/bin/env python3
"""Real-model gate for the prefix cache on disk: conversations that do not fit in the KV pool together take turns.

    prefix_cache_gate.py --server target/release/nc-offline-server --metallib hal/build/qwen4.metallib --model-dir DIR

Each turn must load its conversation from disk instead of computing it again, and reply exactly as a server whose pool
holds them all. Prints what saving, loading and computing took. The defaults take a minute or two; for the size agents
reach, use --context 35000 --pages 2048 --reference-pages 0, which skips the comparison and its larger pool.
The client sends back only the content of a reply. With --return-reasoning it also sends the reasoning.
"""
import argparse, json, os, random, subprocess, sys, tempfile, time, urllib.request

WORDS = ("stone iron bridge river north south town winter harvest market engine signal copper harbor letter "
         "forest island garden mirror window ladder candle hammer needle basket").split()


def text(rng, tokens):
    return " ".join(rng.choice(WORDS) for _ in range(tokens))


def ask(url, messages, max_tokens):
    body = {"model": "offline", "temperature": 0, "reasoning_effort": "off", "max_tokens": max_tokens,
            "messages": messages}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    message = json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["message"]
    return message["content"] or "", message.get("reasoning_content") or ""


def run(a, pages, cache_dir):
    url = f"http://127.0.0.1:{a.port}"
    log = tempfile.NamedTemporaryFile(prefix=f"prefix-cache-{pages}-", suffix=".log", delete=False)
    args = [a.server, "--port", str(a.port), "--metallib", a.metallib, "--model-dir", os.path.expanduser(a.model_dir),
            "--ane", "off", "--max-kv-pages", str(pages)]
    if cache_dir:
        args += ["--prefix-cache-dir", cache_dir]
    server = subprocess.Popen(args, stdout=log, stderr=log)
    try:
        for _ in range(240):
            assert server.poll() is None, f"server exited, see {log.name}"
            try:
                if json.load(urllib.request.urlopen(url + "/status", timeout=5)).get("ready"):
                    break
            except OSError:
                pass
            time.sleep(0.5)
        else:
            raise AssertionError(f"server never became ready, see {log.name}")
        rng = random.Random(5)
        talks = [[{"role": "user", "content": f"Notes {i}: {text(rng, a.context)}\nReply with the third word."}]
                 for i in range(a.conversations)]
        replies = []
        for _ in range(a.turns):
            for talk in talks:
                replies.append(ask(url, talk, 24))
                content, reasoning = replies[-1]
                talk.append({"role": "assistant", "content": content})
                if a.return_reasoning and reasoning:
                    talk[-1]["reasoning_content"] = reasoning
                talk.append({"role": "user", "content": f"More: {text(rng, 700)}\nReply with the last word."})
        time.sleep(1)
    finally:
        server.terminate()
        server.wait(timeout=60)
    with open(log.name) as lines:
        return replies, [json.loads(line) for line in lines if '"req_done"' in line]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--metallib", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--port", type=int, default=59239)
    ap.add_argument("--context", type=int, default=6000, help="about this many tokens per conversation at the start")
    ap.add_argument("--conversations", type=int, default=3)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--pages", type=int, default=512)
    ap.add_argument("--reference-pages", type=int, default=2048, help="0 skips the comparison")
    ap.add_argument("--return-reasoning", action="store_true", help="send reasoning back with each reply")
    a = ap.parse_args()
    failures = []
    with tempfile.TemporaryDirectory(prefix="prefix-cache-gate-") as cache_dir:
        replies, done = run(a, a.pages, cache_dir)
        sizes = [entry.stat().st_size for entry in os.scandir(cache_dir)]
    print("turn  prompt  from_disk  computed  save_ms  load_ms  compute_ms  first_token_ms")
    for i, r in enumerate(done):
        print(f"{i // a.conversations:4}  {r['prompt_tok']:6}  {r['ssd_hit']:9}  {r['suffix_pre']:8}  {r['ssd_save_ms']:7}  "
              f"{r['ssd_load_ms']:7}  {r['pre_ms']:10}  {r['ttft_ms']:14}")
    print(f"{len(sizes)} files, {sum(sizes) / 1e6:.0f} MB in all, the largest {max(sizes, default=0) / 1e6:.0f} MB")
    if len(done) != a.conversations * a.turns:
        failures.append(f"{len(done)} requests in the log")
    for before, r in zip(done, done[a.conversations:]):
        new = r["prompt_tok"] - before["prompt_tok"]
        # The newest checkpoint may be a prompt chunk behind, and less than 512 tokens are not saved.
        if r["ssd_hit"] == 0 or r["suffix_pre"] > new + 1600:
            failures.append(f"request {r['req_id']} computed {r['suffix_pre']} tokens, {new} are new")
    if a.reference_pages:
        expected, _ = run(a, a.reference_pages, None)
        same = sum(x == y for x, y in zip(replies, expected))
        print(f"{same} of {len(expected)} replies equal those of a server that keeps everything in memory")
        if same != len(expected):
            failures.append("a reply changed")
    for failure in failures:
        print("FAIL", failure)
    print("FAIL" if failures else "PASS")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
