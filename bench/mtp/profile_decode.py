"""Summarize single-stream MODE=profile traces and reconcile with decode time."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median


def requests(log):
    frames = []
    frame = None
    warmup = True
    for line in log.splitlines():
        if "processing task, is_child" in line:
            frames = []
            frame = Counter()
        if line == "TTRACE overflow":
            raise ValueError("CPU profiler ran out of operator buckets")
        if line.startswith("TTRACE "):
            if frame is None:
                continue
            _, kind, *parts = line.split()
            if kind == "vm":
                frame["faults"], frame["pageins"] = map(int, parts)
            elif kind == "op":
                op, dtype, tensor, count, us, wait = parts
                frame["nodes"] += int(count)
                frame["node_us"] += int(us)
                frame["barrier_us"] += int(wait)
                if op == "MUL_MAT_ID":
                    group = "expert"
                    frame["expert_ops"] += int(count)
                elif op == "MUL_MAT":
                    group = dtype if dtype in ("q4_K", "q6_K", "q8_0") else "other_mat"
                else:
                    group = "other_op"
                frame[group + "_us"] += int(us)
                frame["op/" + (tensor if tensor != "-" else op)] += int(us)
            elif kind == "split":
                backend, index, inputs, prep, execution = parts
                if backend == "CPU" and index == "0":
                    frame["cpu_us"] = int(execution)
                elif backend == "CUDA0" and index == "1":
                    frame["handoff_us"] = int(prep)
                    frame["submit_us"] = int(execution)
                else:
                    raise ValueError(f"Unexpected split: {parts}")
            elif kind == "get":
                backend, size, us = parts
                if backend != "CUDA0" or int(size) != 993280:
                    raise ValueError(f"Unexpected logits read: {parts}")
                frame["get_us"] = int(us)
                frames.append(frame)
                frame = Counter()
            elif kind == "drain":
                frame["drain_us"] = int(parts[0])
        match = re.search(r'\|\s+eval time =\s*([.0-9]+) ms /\s*(\d+) tokens', line)
        if match:
            ms, n = float(match[1]), int(match[2])
            if len(frames) != n:
                raise ValueError(f"Expected {n} logits reads, got {len(frames)}")
            # Only the last prompt microbatch produced logits. The remaining
            # reads each correspond to one timed autoregressive decode step.
            if warmup:
                if n != 4:
                    raise ValueError("Expected a four-token warmup")
                warmup = False
            else:
                yield ms, frames[1:]
            frames = []
            frame = None


def analyze(path):
    rows = []
    records = {r["output"]: r for r in map(json.loads, (path.parent / "results.jsonl").read_text().splitlines())}
    records = {k: v for k, v in records.items() if k.startswith(path.stem + "-")}
    log = path.read_text()
    probe = "TTRACE drain " in log
    for i, (ms, frames) in enumerate(requests(log)):
        record = records.pop(f"{path.stem}-{i}.txt")
        if not all(record[k].startswith("nan 0 bad 0 of 65536,") for k in ("before", "after")):
            raise ValueError("GPU validation failed")
        blocks = record.get("resident_blocks")
        if blocks not in (10, 11) or not record["matches_cpu"]:
            raise ValueError("Expected verified IQ2 output with ten or eleven GPU blocks")
        expected = 3 * (40 - blocks)
        if any(f["expert_ops"] != expected for f in frames):
            raise ValueError(f"Expected {expected} CPU expert projections per step")
        if abs(float(record["timing"].split("tg ")[1].split()[0]) - len(frames)*1000/ms) > .006:
            raise ValueError("Log and result rates differ")
        for j, f in enumerate(frames):
            f["cpu_misc_us"] = f["cpu_us"] - f["node_us"]
            f["accounted_us"] = sum(f[k] for k in ("cpu_us", "handoff_us", "submit_us", "drain_us", "get_us"))
            if f["cpu_misc_us"] < 0 or "submit_us" not in f or ("drain_us" in f) != probe:
                raise ValueError("Incomplete CPU or GPU timing")
            rows.append(dict(request=i, step=j+1, **f))
        total = ms / len(frames)
        avg = {k: mean(f[k] for f in frames)/1000 for k in frames[0] if k.endswith("_us")}
        missing = total - avg["accounted_us"]
        if missing < -0.01 or missing > total*.1:
            raise ValueError(f"Unexplained time per step: {missing:.3f} ms")
        print(f"Request {i}, {len(frames)} steps, CPU limit {record['cpu_limit']}, {total:.3f} ms/step")
        for k in ("cpu_us", "expert_us", "q4_K_us", "q6_K_us", "q8_0_us", "other_mat_us",
                  "other_op_us", "cpu_misc_us", "handoff_us", "submit_us", "drain_us", "get_us", "barrier_us"):
            if k in avg:
                print(f"  {k[:-3]:12} {avg[k]:7.3f} ms   {100*avg[k]/total:5.1f}%")
        print(f"  residual     {missing:7.3f} ms   (barrier time is already included in CPU)")
        print("  Top operations (ms/step)")
        ops = {k:mean(f[k] for f in frames)/1000 for k in frames[0] if k.startswith("op/")}
        for k in sorted(ops, key=ops.get, reverse=True)[:8]:
            print(f"    {k[3:]:32} {ops[k]:7.3f}")
        print("  Median expert ms", round(median(f["expert_us"] for f in frames)/1000,3))
        if all("pageins" in f for f in frames):
            print("  Task VM totals", {k:sum(f[k] for f in frames) for k in ("faults", "pageins")})
    if not rows or records:
        raise ValueError("Missing measured requests")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = analyze(args.log)
    if args.csv:
        with args.csv.open("w", newline="") as out:
            keys = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(out, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
