"""Time the fixed greedy request only after warm-up and compare with a local CPU run."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.request

from ask import complete, format_timing

HERE = Path(__file__).resolve().parent
LLM = HERE.parents[1] / "llm"


def cpu_limit():
    status = subprocess.check_output(["pmset", "-g", "therm"], text=True)
    match = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", status)
    if not match:
        raise RuntimeError("CPU speed limit unavailable")
    return int(match[1])


def check_gpu(env):
    result = subprocess.check_output(
        [LLM / "kt/ssm", LLM / "ptx/ssm-conv.ptx"], env=env, text=True, timeout=30
    )
    if not result.startswith("nan 0 bad 0 of 65536,"):
        raise RuntimeError(result)
    return result.splitlines()[0]


def check_experts(path):
    log = path.read_text(errors="replace")
    groups = re.findall(r"impl:\s+(\d+) layers, \w+:\s+(\d+) slots", log)
    # At most eight tokens select eight experts each in one layer.
    if ("CUDA0 MoE cache size" not in log or not re.search(r"n_ubatch\s*=\s*8\b", log)
            or sum(int(n) for n, _ in groups) != 40
            or any(int(slots) < 64 for _, slots in groups)):
        raise RuntimeError(f"Incomplete GPU expert cache, inspect {path}")
    stats = re.search(r"llama_moe_cache: ubatch <= 8: hits = \d+, misses = [1-9]\d* \(0 on the CPU\).*", log)
    if not stats:
        raise RuntimeError(f"GPU expert execution unconfirmed, inspect {path}")
    print(stats.group(), flush=True)


def wait_ready(server, port):
    deadline = time.monotonic() + 120
    while server.poll() is None and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                if json.load(response)["status"] == "ok":
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError("Server failed to start, check the server log")


def wait_for_cpu(seconds):
    deadline = time.monotonic() + seconds
    limit = cpu_limit()
    print("CPU speed limit", limit, flush=True)
    while limit < 100 and time.monotonic() < deadline:
        time.sleep(3)
        limit = cpu_limit()
    if limit < 100:
        print("CPU throttled, recording a diagnostic run", flush=True)


def measure(args, mode, env, out, reference):
    wait_for_cpu(args.cooldown)
    before = check_gpu(env) if mode != "cpu" else None
    start = cpu_limit()
    try:
        result = complete(args.port, args.tokens, timeout=180)
        end = cpu_limit()
    finally:
        after = check_gpu(env) if mode != "cpu" else None
    content = result["content"].encode()
    out.write_bytes(content)
    timings = result["timings"]
    if not content or timings["predicted_n"] != args.tokens:
        raise RuntimeError(f"Incomplete response: {format_timing(timings)}")
    if reference is None:
        reference = content
    record = dict(output=out.name, model=Path(env["QWEN_MODEL"]).name if env.get("QWEN_MODEL") else "UD-IQ3_XXS",
                  fa=args.fa, timing=format_timing(timings),
                  cpu_limit=[start, end], matches_cpu=content == reference,
                  before=before, after=after)
    print(json.dumps(record), flush=True)
    with (args.output / "results.jsonl").open("a") as results:
        print(json.dumps(record), file=results)
    return reference, content == reference


def run(args, mode, reference):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TELLUDA_")}
    env.update(MODE=mode, PORT=str(args.port), T=str(args.threads), SPEC="", FA=args.fa,
               TELLUDA_DEVICE="amd", TELLUDA_ROUTE="gpu", TELLUDA_HEAP_MB="3500", NCPUMOE="99")
    if mode in ("direct", "router", "control", "stream", "experts", "resident"):
        env["TELLUDA_NARROW_DIRECT"] = "1"
    prefix = args.output / f"{mode}-{args.threads}-{args.poll}"
    cmd = [HERE / "serve.sh", "-np", "1", "--poll", str(args.poll)]
    print("Starting", prefix, flush=True)
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            raise RuntimeError(f"Port {args.port} already in use")
    with prefix.with_suffix(".log").open("w") as log:
        server = subprocess.Popen(cmd, env=dict(env, TELLUDA_STATS="1"), stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(server, args.port)
            # Cold Metal compilation of the expert kernels can take minutes.
            complete(args.port, 4, timeout=360 if mode in ("experts", "resident") else 180)
            if mode == "resident":
                warmup = prefix.with_suffix(".log").read_text(errors="replace")
                if ("CUDA0 model buffer size" not in warmup
                        or not re.search(r"sched_reserve: graph: .*splits = 2,", warmup)):
                    raise RuntimeError(f"Expected two CPU/GPU graph segments, inspect {prefix}.log")
            if mode in ("stream", "control"):
                warmup = prefix.with_suffix(".log").read_text(errors="replace")
                counts = re.findall(r"Telluda splits: .* reuse=(\d+)", warmup)
                expected = "40" if mode == "stream" else "0"
                if not counts or counts[-1] != expected:
                    raise RuntimeError(f"Unexpected scheduler activity, inspect {prefix}.log")
            for i in range(args.repeats):
                out = Path(f"{prefix}-{i}.txt")
                reference, matched = measure(args, mode, env, out, reference)
                if not matched:
                    print(f"Greedy output differs from CPU, inspect {out}", flush=True)
                    break
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    if mode == "experts":
        check_experts(prefix.with_suffix(".log"))
    return reference, matched


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--modes", nargs="+", choices=["cpu", "gpu", "direct", "head", "router", "control", "stream", "experts", "resident"],
                        default=["cpu", "router"])
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--fa", choices=["on", "off"], default="on")
    parser.add_argument("--poll", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--cooldown", type=int, default=120, help="Maximum wait in seconds for CPU limit 100")
    parser.add_argument("--port", type=int, default=18099)
    options = parser.parse_args()
    if options.tokens < 2 or options.repeats < 1 or options.threads < 1:
        parser.error("Use at least two tokens, one repeat and one thread")
    if len(set(options.modes)) != len(options.modes):
        parser.error("Use --repeats to repeat a mode")
    if options.modes[0] != "cpu" and not options.reference:
        parser.error("Start with cpu or supply --reference from a CPU run")
    options.output.mkdir(parents=True, exist_ok=False)
    expected = options.reference.read_bytes() if options.reference else None
    mismatches = []
    for name in options.modes:
        expected, matches = run(options, name, expected)
        if not matches:
            mismatches.append(name)
    if mismatches:
        raise SystemExit(f"Output mismatch in {', '.join(mismatches)}")
