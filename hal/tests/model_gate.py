#!/usr/bin/env python3
"""Real-model gate for state isolation and decode speed.

    model_gate.py --server target/release/nc-offline-server --metallib hal/build/qwen4.metallib --model-dir DIR

Isolation: a greedy prompt must give the same reply in a fresh server and after unrelated requests have used every slot.
Speed: sampled decode must keep up with greedy decode of the same prompt. Runs alternate, so both see the same machine.
"""
import argparse, json, os, statistics, subprocess, sys, tempfile, time, urllib.request


def post(url, prompt, max_tokens, temperature):
    body = {"model": "offline", "temperature": temperature, "reasoning_effort": "low", "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    text, first, last, tokens = "", None, None, 0
    for line in urllib.request.urlopen(req, timeout=120):
        if not line.startswith(b"data: ") or b"[DONE]" in line:
            continue
        event = json.loads(line[6:])
        assert "error" not in event, event
        tokens = (event.get("usage") or {}).get("completion_tokens", tokens)
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
            if piece:
                last = time.monotonic()
                first = first or last
                text += piece
    assert tokens > 1 and last > first, "empty reply"
    return text, (tokens - 1) / (last - first)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--metallib", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--port", type=int, default=59237)
    ap.add_argument("--min-sampled-ratio", type=float, default=0.8)
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    log = tempfile.NamedTemporaryFile(prefix="model-gate-", suffix=".log", delete=False)
    server = subprocess.Popen([a.server, "--port", str(a.port), "--metallib", a.metallib, "--model-dir",
                               os.path.expanduser(a.model_dir), "--ane", "off"], stdout=log, stderr=log)
    failures = []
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

        question = "Q1: name the capital of France and one river there."
        fresh, _ = post(url, question, 60, 0)
        for i in range(17):
            post(url, f"Filler {i}. Recite facts about number {i * 37} at length.", 24, 0)
        reused, _ = post(url, question, 60, 0)
        print(f"isolation: {'same reply' if reused == fresh else 'DIFFERENT reply'} after 17 unrelated requests")
        if reused != fresh:
            failures.append(f"state leaked between requests\n  fresh:  {fresh!r}\n  reused: {reused!r}")

        essay = "Write a detailed 1000 word essay about the history of bridges."
        greedy, sampled = [], []
        for _ in range(5):
            greedy.append(post(url, essay, 96, 0)[1])
            sampled.append(post(url, essay, 96, 0.7)[1])
        g, s = statistics.median(greedy), statistics.median(sampled)
        print(f"speed: greedy {g:.1f} tok/s, sampled {s:.1f} tok/s, ratio {s / g:.2f} (at least {a.min_sampled_ratio})")
        if s < a.min_sampled_ratio * g:
            failures.append("sampled decode is slower than allowed")
    finally:
        server.terminate()
        server.wait(timeout=30)
    for failure in failures:
        print("FAIL", failure)
    print("FAIL" if failures else "PASS")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
