#!/usr/bin/env python3
"""Idle-then-request gate against the real model. Fails when the first request after a pause gets slow, or when the
weights become memory that macOS has to swap.

    idle_gate.py --server target/release/nc-offline-server --metallib hal/build/qwen4.metallib --model-dir DIR

Phases: warm, inside the residency hold, after the hold, after the hold with every weight page evicted (what a busy Mac
does eventually), and after a full release. Eviction drops clean cached pages of the weight file only; it puts no
pressure on other applications and writes nothing.
"""
import argparse, ctypes, glob, json, os, re, signal, subprocess, sys, tempfile, time, urllib.request

PAGE = 16384
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]


def evict(path):
    fd = os.open(path, os.O_RDONLY)
    size = os.fstat(fd).st_size
    base = libc.mmap(None, size, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
    assert base not in (None, ctypes.c_void_p(-1).value), "mmap failed"
    libc.msync(base, size, 2)  # MS_INVALIDATE
    libc.munmap(base, size)
    os.close(fd)


def swapouts():
    out = subprocess.check_output(["vm_stat"], text=True)
    return int(re.search(r"Swapouts:\s+(\d+)", out).group(1)) * PAGE / 1e9


def wired():
    out = subprocess.check_output(["vm_stat"], text=True)
    return int(re.search(r"wired down:\s+(\d+)", out).group(1)) * PAGE / 1e9


def footprint(pid):
    out = subprocess.run(["footprint", "-p", str(pid), "-f", "bytes"], capture_output=True, text=True).stdout
    m = re.search(r"phys_footprint:\s+(\d+)", out)
    return int(m.group(1)) / 1e9 if m else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--metallib", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--port", type=int, default=59238)
    ap.add_argument("--hold", type=int, default=20)
    ap.add_argument("--idle", type=int, default=60, help="seconds to idle past the hold")
    ap.add_argument("--release", type=int, default=0, help="also test full release after this many idle seconds")
    ap.add_argument("--max-held-ttft", type=float, default=1.0)
    ap.add_argument("--max-cold-ttft", type=float, default=8.0)
    ap.add_argument("--max-footprint", type=float, default=6.0, help="GB of memory that can only be swapped")
    ap.add_argument("--report-only", action="store_true", help="print, never fail (for older builds)")
    a = ap.parse_args()
    # A timeout or hangup must still stop the server: it holds 23 GB.
    for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda n, _: sys.exit("stopped by signal %d" % n))
    url = "http://127.0.0.1:%d" % a.port
    log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
    env = dict(os.environ, NC_OFFLINE_RESIDENCY_HOLD_SECS=str(a.hold))
    t0 = time.time()
    srv = subprocess.Popen(
        [a.server, "--host", "127.0.0.1", "--port", str(a.port), "--model-dir", a.model_dir, "--metallib", a.metallib,
         "--max-concurrent", "8", "--idle-release-secs", str(a.release or 0), "--ane", "off", "--dflash", "on"],
        stderr=log, stdout=log, env=env)
    bad = []

    def status():
        return json.load(urllib.request.urlopen(url + "/status", timeout=60))

    def request(label, i, limit):
        st, sw = status(), swapouts()
        body = json.dumps({"model": "offline", "stream": True, "temperature": 0, "reasoning_effort": "low", "max_tokens": 24,
                           "messages": [{"role": "user", "content": "Variant %d. Name one bridge and say why it matters." % i}]})
        t = time.time()
        first = None
        with urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", body.encode(),
                                                           {"content-type": "application/json"}), timeout=200) as r:
            for line in r:
                if line.startswith(b"data: ") and b"[DONE]" not in line and first is None:
                    delta = (json.loads(line[6:]).get("choices") or [{}])[0].get("delta") or {}
                    if any(delta.get(k) for k in ("content", "reasoning_content", "reasoning")):
                        first = time.time() - t
        time.sleep(0.2)
        done = [json.loads(l) for l in open(log.name) if '"req_done"' in l][-1]
        print("%-28s ttft %6.2f s | loaded %-5s in memory before %5.1f GB | cold_ms %-6s cold_mb %-6s pre_ms %-6s | "
              "footprint %5.2f GB wired %5.2f GB" % (label, first or -1, st["weights_loaded"],
              st.get("weights_resident_bytes", 0) / 1e9, done.get("cold_ms"), done.get("cold_mb"), done["pre_ms"],
              footprint(srv.pid), wired()), flush=True)
        if first is None or first > limit:
            bad.append("%s: first token after %s s, limit %s s" % (label, first, limit))
        return done

    def idle(sec, why):
        s0 = swapouts()
        time.sleep(sec)
        print("  idle %3d s (%s): system swap writes %.2f GB, server footprint %.2f GB, wired %.2f GB" %
              (sec, why, swapouts() - s0, footprint(srv.pid), wired()), flush=True)

    try:
        while True:
            try:
                if status()["ready"]:
                    break
            except OSError:
                pass
            if srv.poll() is not None or time.time() - t0 > 90:
                sys.exit("server did not start:\n" + open(log.name).read()[-2000:])
            time.sleep(0.1)
        print("ready after %.1f s" % (time.time() - t0))
        request("first", 0, a.max_cold_ttft)
        request("warm", 1, a.max_held_ttft)
        idle(max(3, a.hold // 2), "inside hold")
        request("inside hold", 2, a.max_held_ttft)
        idle(a.hold + a.idle, "past hold")
        request("past hold", 3, a.max_cold_ttft)
        cache = glob.glob(os.path.join(a.model_dir, "*.soa-v*.bin"))
        if status().get("weights_mapped_bytes"):
            idle(a.hold + 4, "past hold, then evict")
            for path in cache:
                evict(path)
            done = request("past hold, evicted", 4, a.max_cold_ttft)
            if not done.get("cold_mb"):
                bad.append("eviction was not reported as a cold start")
        fp = footprint(srv.pid)
        if fp > a.max_footprint:
            bad.append("footprint %.1f GB: weights are swappable memory again" % fp)
        if a.release:
            before = wired()
            idle(a.release + 5, "release")
            st = status()
            if st["weights_loaded"] or st.get("weights_mapped_bytes"):
                bad.append("weights were not released")
            print("  released: metal %.2f GB, wired %.2f -> %.2f GB" % (st["metal_allocated_bytes"] / 1e9, before, wired()))
            for path in cache:
                evict(path)
            request("after release, evicted", 5, a.max_cold_ttft)
    finally:
        srv.terminate()
        try:
            srv.wait(20)
        except subprocess.TimeoutExpired:
            srv.kill()
        os.unlink(log.name)
    for b in bad:
        print("FAIL " + b)
    if bad and not a.report_only:
        sys.exit(1)
    print("report only" if a.report_only else "PASS")


main()
