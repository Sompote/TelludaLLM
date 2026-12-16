"""Time the fixed greedy request only after warm-up and compare with a local CPU run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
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
MTP_MODES = ("mtp", "mtp-dense")
WORKER_MODES = ("workers", "rowpack", "dense", *MTP_MODES, "repacked", "fused", "iqk", "iqk-all", "profile")
RESIDENT_MODES = ("resident", *WORKER_MODES)


def cpu_limit():
    status = subprocess.check_output(["pmset", "-g", "therm"], text=True)
    match = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", status)
    if not match:
        raise RuntimeError("CPU speed limit unavailable")
    return int(match[1])


def check_gpu(env):
    # The check runs alongside the server. Only a few MiB of scratch are needed.
    env = dict(env, TELLUDA_HEAP_MB="64")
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


def warmup_log(path, mtp, timeout=3):
    # The completion response can arrive before the async logger writes
    # speculative stats. Wait for the final record before checking dispatch.
    deadline = time.monotonic() + timeout
    while True:
        log = path.read_text(errors="replace")
        if not mtp or "draft acceptance =" in log or time.monotonic() >= deadline:
            return log
        time.sleep(0.025)


def wait_for_cpu(seconds):
    deadline = time.monotonic() + seconds
    limit = cpu_limit()
    print("CPU speed limit", limit, flush=True)
    while limit < 100 and time.monotonic() < deadline:
        time.sleep(3)
        limit = cpu_limit()
    if limit < 100:
        print("CPU throttled, recording a diagnostic run", flush=True)


def check_resident(log, mtp=False):
    plan = re.search(r"Telluda resident: (\d+) active GPU blocks", log)
    actual = re.search(r"load_tensors: offloaded (\d+)/42 layers to GPU", log)
    buffers = {int(i): float(mb) for i, mb in re.findall(
        r"CUDA(\d+) model buffer size\s*=\s*([\d.]+) MiB", log)}
    if not plan or not actual or int(plan[1]) + 2 != int(actual[1]):
        raise RuntimeError("Unexpected resident GPU placement, inspect the server log")
    blocks = int(plan[1])
    pools = 2 if blocks == 14 or mtp else 1
    if pools == 2 and "Telluda pool 1, VRAM" not in log:
        raise RuntimeError("Missing private Radeon pool for CUDA1")
    if (set(buffers) != set(range(pools)) or min(buffers.values()) <= 0
            or not re.search(rf"sched_reserve: graph: .*splits = {pools+1},", log)):
        raise RuntimeError("Unexpected GPU buffers or split count, inspect the server log")
    placement = dict(resident_blocks=blocks, gpu_model_mib=round(sum(buffers.values()), 2))
    if pools > 1:
        placement["gpu_pool_model_mib"] = [buffers[i] for i in range(pools)]
    return placement


def request_batch(args, tokens, timeout):
    if args.parallel == 1:
        return [complete(args.port, tokens, timeout=timeout)]
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = [pool.submit(complete, args.port, tokens, timeout) for _ in range(args.parallel)]
        return [task.result() for task in futures]


def measure(args, mode, env, out, reference, placement):
    wait_for_cpu(args.cooldown)
    before = check_gpu(env) if mode != "cpu" else None
    start = cpu_limit()
    try:
        t0 = time.monotonic()
        batch = request_batch(args, args.tokens, timeout=180)
        elapsed = time.monotonic() - t0
        end = cpu_limit()
    finally:
        after = check_gpu(env) if mode != "cpu" else None
    matched = True
    for i, result in enumerate(batch):
        path = out if args.parallel == 1 else out.with_name(f"{out.stem}-request{i}.txt")
        content = result["content"].encode()
        path.write_bytes(content)
        timings = result["timings"]
        if mode in MTP_MODES and (not timings.get("draft_n") or "draft_n_accepted" not in timings):
            raise RuntimeError("No speculative draft statistics")
        if not content or timings["predicted_n"] != args.tokens:
            raise RuntimeError(f"Incomplete response: {format_timing(timings)}")
        if reference is None:
            reference = content
        matched &= content == reference
        record = dict(output=path.name, model=Path(env.get("QWEN_MODEL") or "UD-IQ3_XXS").name,
                      fa=args.fa, timing=format_timing(timings), slot=result.get("id_slot"),
                      cpu_limit=[start, end], matches_cpu=content == reference,
                      before=before, after=after, **placement)
        print(json.dumps(record), flush=True)
        with (args.output / "results.jsonl").open("a") as results:
            print(json.dumps(record), file=results)
    # Wall time includes prefill, queuing and HTTP. Do not add per-slot decode rates.
    summary = dict(batch=out.stem, requests=len(batch), seconds=elapsed, matches_cpu=matched,
                   total_tokens=args.tokens * len(batch), tokens_per_second=args.tokens * len(batch) / elapsed)
    with (args.output / "batches.jsonl").open("a") as results:
        print(json.dumps(summary), file=results)
    return reference, matched


def run(args, mode, reference):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TELLUDA_")}
    env.update(MODE=mode, PORT=str(args.port), T=str(args.threads), SPEC="", FA=args.fa,
               TELLUDA_DEVICE="amd", TELLUDA_ROUTE="gpu", TELLUDA_HEAP_MB="3500", NCPUMOE="99")
    if mode in ("direct", "router", "control", "stream", "experts", *RESIDENT_MODES):
        env["TELLUDA_NARROW_DIRECT"] = "1"
    if args.blocks:
        env["RESIDENT_BLOCKS"] = str(args.blocks)
    if mode in MTP_MODES:
        env["DRAFT_MAX"] = str(args.draft_max)
    if args.probe_logits:
        env["TELLUDA_PROBE_LOGITS"] = "1"
    prefix = args.output / f"{mode}-{args.threads}-{args.poll}"
    cmd = [HERE / "serve.sh", "-np", str(args.parallel), "--poll", str(args.poll)]
    print("Starting", prefix, flush=True)
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            raise RuntimeError(f"Port {args.port} already in use")
    with prefix.with_suffix(".log").open("w") as log:
        server = subprocess.Popen(cmd, env=dict(env, TELLUDA_STATS="1"), stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(server, args.port)
            # Cold Metal compilation of the expert kernels can take minutes.
            request_batch(args, 4, timeout=360 if mode in ("experts", *RESIDENT_MODES) else 180)
            placement = {}
            if mode in RESIDENT_MODES:
                warmup = warmup_log(prefix.with_suffix(".log"), mode in MTP_MODES)
                placement = check_resident(warmup, mode in MTP_MODES)
                if args.blocks and placement["resident_blocks"] != args.blocks:
                    raise RuntimeError(f"Unexpected active GPU block count, inspect {prefix}.log")
                if mode == "profile" and not all(tag in warmup for tag in
                        ("TTRACE op ", "TTRACE split CPU ", "TTRACE split CUDA0 ", "TTRACE get CUDA0 ")):
                    raise RuntimeError(f"Incomplete profile, inspect {prefix}.log")
                if mode == "profile" and ("TTRACE drain " in warmup) != args.probe_logits:
                    raise RuntimeError(f"Unexpected logits probe state, inspect {prefix}.log")
                packed_ops = sorted(set(re.findall(r"Telluda row packing: (dense|expert)", warmup)))
                if packed_ops != (["dense", "expert"] if mode == "rowpack" else []):
                    raise RuntimeError(f"Unexpected row packing paths {packed_ops}, inspect {prefix}.log")
                if packed_ops:
                    placement["row_packing"] = packed_ops
                if mode in ("dense", "mtp-dense"):
                    # A warm-up has both prompt batches and decode steps.
                    # Require the single-token dispatch in ordinary mode.
                    pattern = r"[1-4]" if mode in MTP_MODES else "1"
                    widths = sorted(set(re.findall(rf"Telluda AVX2: (q[46]_K), {pattern} tokens", warmup)))
                    if widths != ["q4_K", "q6_K"]:
                        raise RuntimeError(f"Missing AVX2 dense kernels, inspect {prefix}.log")
                    placement["dense_kernels"] = widths
                if mode in MTP_MODES:
                    required = ("creating MTP draft context", "target h rows on the device: yes",
                                f"n_max={args.draft_max}, n_min=1",
                                f"Telluda batch queue: {args.threads} workers,", "draft acceptance =")
                    missing = [tag for tag in required if tag not in warmup]
                    if missing or "cudaMalloc failed" in warmup:
                        reason = f"missing {missing}" if missing else "cudaMalloc failed"
                        raise RuntimeError(f"Incomplete MTP setup ({reason}), inspect {prefix}.log")
                    placement["draft_max"] = args.draft_max
                elif mode in WORKER_MODES and f"Telluda CPU expert queue: {args.threads} workers," not in warmup:
                    raise RuntimeError(f"CPU expert queue inactive, inspect {prefix}.log")
                fused = f"Telluda fused MoE: gate + up + SwiGLU, {args.threads} workers" in warmup
                if fused != (mode == "fused"):
                    raise RuntimeError(f"Unexpected MoE fusion state, inspect {prefix}.log")
                placement["fused_moe"] = fused
                kernels = sorted(set(re.findall(r"Telluda IQK: (\w+) matvec active", warmup)))
                expected = {"iqk": ["expert"], "iqk-all": ["Q4_K", "Q6_K", "expert"]}.get(mode, [])
                if kernels != expected:
                    raise RuntimeError(f"Unexpected IQK kernels {kernels}, inspect {prefix}.log")
                placement["iqk_kernels"] = kernels
                packed = sum(map(float, re.findall(r"CPU_REPACK model buffer size\s*=\s*([\d.]+) MiB", warmup)))
                if (packed > 0) != (mode == "repacked"):
                    raise RuntimeError(f"Unexpected CPU weight repacking, inspect {prefix}.log")
                placement["cpu_repacked_mib"] = round(packed, 2)
                print(placement, flush=True)
            if mode in ("stream", "control"):
                warmup = prefix.with_suffix(".log").read_text(errors="replace")
                counts = re.findall(r"Telluda splits: .* reuse=(\d+)", warmup)
                expected = "40" if mode == "stream" else "0"
                if not counts or counts[-1] != expected:
                    raise RuntimeError(f"Unexpected scheduler activity, inspect {prefix}.log")
            for i in range(args.repeats):
                out = Path(f"{prefix}-{i}.txt")
                reference, matched = measure(args, mode, env, out, reference, placement)
                if not matched:
                    print(f"Greedy output differs from CPU, inspect {prefix}*.txt", flush=True)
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
    parser.add_argument("--modes", nargs="+", choices=["cpu", "gpu", "direct", "head", "router", "control", "stream", "experts", *RESIDENT_MODES],
                        default=["cpu", "router"])
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--draft-max", type=int, choices=(1, 2, 3), default=3,
                        help="Maximum speculative tokens per step in MTP modes")
    parser.add_argument("--parallel", type=int, choices=(1, 2), default=1,
                        help="Simultaneous copies of the fixed request and number of server slots")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--fa", choices=["on", "off"], default="on")
    parser.add_argument("--poll", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--cooldown", type=int, default=120, help="Maximum wait in seconds for CPU limit 100")
    parser.add_argument("--port", type=int, default=18099)
    parser.add_argument("--blocks", type=int, choices=(10, 11, 14),
                        help="IQ2 GPU blocks. 14 uses two private Telluda pools")
    parser.add_argument("--probe-logits", action="store_true",
                        help="Drain pending Telluda work with a four-byte read before copying IQ2 logits")
    options = parser.parse_args()
    if options.blocks and (not set(options.modes).issubset(RESIDENT_MODES)
                           or ("profile" in options.modes and options.blocks not in (10, 11))):
        parser.error("--blocks requires resident modes and profiling requires ten or eleven blocks")
    if set(MTP_MODES).intersection(options.modes) and (options.blocks not in (None, 11) or options.tokens < 4):
        parser.error("MTP requires eleven GPU blocks and at least four output tokens")
    if options.draft_max != 3 and not set(MTP_MODES).intersection(options.modes):
        parser.error("--draft-max requires an MTP mode")
    if options.probe_logits and options.modes != ["profile"]:
        parser.error("--probe-logits requires --modes profile alone")
    if set(WORKER_MODES).intersection(options.modes) and options.parallel != 1:
        parser.error("The expert queue is specific to single-token decoding. Use --parallel 1 for workers")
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
