"""Rebuild the checked 32-token Qwen4 comparison from saved responses and server logs."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import re
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE / "checked"
REFS = {
    ("IQ2", "off"): "quant2/cpu-8-10-0.txt",
    ("IQ3", "off"): "off/cpu-8-50-0.txt",
    ("IQ3", "on"): "base/cpu-8-50-0.txt",
}


def read_rows():
    for file in sorted(ROOT.glob("*/results.jsonl")):
        folder = file.parent
        run = folder.name
        batches = folder / "batches.jsonl"
        wall = {}
        if batches.exists():
            for item in map(json.loads, batches.read_text().splitlines()):
                if item["requests"] == 1:
                    wall[item["batch"]] = item["seconds"]
        for row in map(json.loads, file.read_text().splitlines()):
            if " n=32 " not in row["timing"]:
                continue
            name = Path(row["output"]).stem
            prefix, _, request = name.partition("-request")
            key, repeat = prefix.rsplit("-", 1)
            mode, threads, poll = key.rsplit("-", 2)
            model = "IQ2" if "IQ2" in row.get("model", "") else "IQ3"
            fa = row.get("fa", "off" if run == "off" else "on")
            ref = ROOT / REFS[model, fa]
            matched = (folder / row["output"]).read_bytes() == ref.read_bytes()
            if matched != row["matches_cpu"]:
                raise ValueError(f"Reference mismatch in {run}/{name}")
            if mode != "cpu" and not all(row[k].startswith("nan 0 bad 0 of 65536") for k in ("before", "after")):
                raise ValueError(f"GPU check failed in {run}/{name}")
            log = (folder / (key + ".log")).read_text(errors="replace")
            slot = row.get("slot") or 0
            ms = re.findall(rf"id\s+{slot}\s+\|\s+task\s+\d+\s+\|\s+eval time =\s*([.0-9]+) ms /\s*32 tokens", log)
            rate = 31000 / float(ms[int(repeat)])
            if abs(rate - float(row["timing"].split("tg ")[1].split()[0])) > .006:
                raise ValueError(f"Decode time mismatch in {run}/{name}")
            blocks = row.get("resident_blocks")
            if mode == "resident" and blocks is None:
                blocks = int(re.search(r"offloaded (\d+)/42 layers", log)[1]) - 2
            if mode == "experts":
                mode = "experts-640" if run == "experts" else "experts-896"
            if mode == "fused" and run == "ab":
                mode = "legacy-fused"
            yield dict(run=run, model=model, mode=mode, threads=int(threads), poll=int(poll),
                       fa=fa, blocks=blocks, slots=2 if request else 1,
                       cpu_start=row["cpu_limit"][0], cpu_end=row["cpu_limit"][1],
                       matches_cpu=matched, prompt_tps=float(row["timing"].split()[1]),
                       decode_tps=rate, request_seconds=wall.get(prefix), output=row["output"])


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["slots"] == 1 and r["matches_cpu"] and r["cpu_start"] == r["cpu_end"] == 100:
            groups[r["model"], r["mode"], r["threads"], r["blocks"]].append(r)
    for key, items in sorted(groups.items()):
        speeds = [i["decode_tps"] for i in items]
        seconds = [i["request_seconds"] for i in items]
        total = 32*len(items)/sum(seconds) if all(seconds) else None
        print(key, len(items), "prompt", round(mean(i["prompt_tps"] for i in items), 2),
              "decode", round(mean(speeds), 2), "range", round(min(speeds), 2), round(max(speeds), 2),
              "end-to-end", round(total, 2) if total else "-")
    print("rows", len(rows), "matches", sum(r["matches_cpu"] for r in rows))


if __name__ == "__main__":
    rows = list(read_rows())
    summary(rows)
    with (HERE / "comparison.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
