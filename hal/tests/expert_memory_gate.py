#!/usr/bin/env python3
"""Real-model gate for --expert-memory-gb: a limit may cost speed, never change a reply.

    expert_memory_gate.py --server target/release/nc-offline-server --metallib hal/build/qwen4.metallib --model-dir DIR

Starts the server once per limit (0 = all experts in memory) and compares greedy replies: a short prompt, a long one,
the short one again, and two at once. On a Mac that cannot hold all experts, leave out 0: --limits 6,2.
"""
import argparse, json, os, subprocess, sys, tempfile, threading, time, urllib.request

from model_gate import post

WORDS = "The bridge was built of stone in the north and of iron in the south, and every town paid a part of it. "
CASES = {
    "short": "Q1: name the capital of France and one river there.",
    "long": "Summarize this in one sentence.\n" + "".join(f"{i}. {WORDS}" for i in range(80)),
    "again": "Q1: name the capital of France and one river there.",
}
TOGETHER = ["List five uses of copper.", "Explain what a tide is."]


def run(a, limit):
    url = f"http://127.0.0.1:{a.port}"
    log = tempfile.NamedTemporaryFile(prefix=f"expert-memory-{limit}-", suffix=".log", delete=False)
    args = [a.server, "--port", str(a.port), "--metallib", a.metallib, "--model-dir", os.path.expanduser(a.model_dir),
            "--ane", "off", "--expert-memory-gb", str(limit)]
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
        replies, speeds = {}, {}
        for name, prompt in CASES.items():
            replies[name], speeds[name] = post(url, prompt, a.tokens, 0)

        def ask(i):
            replies[f"together {i}"], speeds[f"together {i}"] = post(url, TOGETHER[i], a.tokens, 0)
        threads = [threading.Thread(target=ask, args=(i,)) for i in range(len(TOGETHER))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        memory = subprocess.run(["footprint", "-p", str(server.pid)], capture_output=True, text=True).stdout
        peak = next((x.strip() for x in memory.splitlines() if "phys_footprint_peak" in x), "footprint unknown")
        # Weights used straight from the file are not in the footprint, so both numbers belong together.
        status = json.load(urllib.request.urlopen(url + "/status", timeout=5))
        mapped = status.get("weights_resident_bytes", 0) / 1e9
        print(f"limit {limit} GB: " + ", ".join(f"{k} {v:.1f} tok/s" for k, v in speeds.items())
              + f"; {peak}, and {mapped:.1f} GB of the weight file in memory")
        return replies
    finally:
        server.terminate()
        server.wait(timeout=30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--metallib", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--port", type=int, default=59239)
    ap.add_argument("--limits", default="0,6,2")
    ap.add_argument("--tokens", type=int, default=64)
    a = ap.parse_args()
    limits = [int(x) for x in a.limits.split(",")]
    assert len(limits) > 1, "nothing to compare"
    expected, failed = None, False
    for limit in limits:
        replies = run(a, limit)
        assert len(replies) == len(CASES) + len(TOGETHER), "a request failed"
        expected = expected or replies
        for name, text in replies.items():
            if text != expected[name]:
                failed = True
                print(f"FAIL {name}: limit {limit} GB replied\n  {text!r}\nlimit {limits[0]} GB replied\n  {expected[name]!r}")
    print("FAIL" if failed else "PASS")
    return failed


if __name__ == "__main__":
    sys.exit(main())
