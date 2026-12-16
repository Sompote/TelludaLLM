"""Median paired CPU projection time ratios. Values above one favor the tested plugin."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def report(path):
    groups = defaultdict(dict)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        plugin = "rowpack" if "rowpack_us" in (reader.fieldnames or []) else "dense"
        for row in reader:
            key = (row["type"], int(row["width"]), int(row["rows"]), int(row["threads"]), int(row["tokens"]))
            pair = int(row["pair"])
            if pair in groups[key]:
                raise ValueError(f"Duplicate measurement {key}, pair {pair}")
            groups[key][pair] = (float(row["workers_us"]), float(row[plugin + "_us"]))
    expected = 8 if plugin == "rowpack" else 20
    if len(groups) != expected or any(set(group) != set(range(10)) for group in groups.values()):
        raise ValueError(f"Expected ten pairs for each of {expected} projection cases")

    print(f"{path}  (median microseconds per projection)")
    print(f"type    width   rows  threads tokens   workers  {plugin:>7}  ratio  wins/10")
    for (kind, width, rows, threads, tokens), group in groups.items():
        ref, fast = zip(*group.values())
        ratios = [a/b for a, b in group.values()]
        print(f"{kind:7} {width:5} {rows:6} {threads:8} {tokens:6} {median(ref):9.1f} {median(fast):8.1f}"
              f" {median(ratios):6.3f} {sum(r > 1 for r in ratios):6}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    for path in parser.parse_args().results:
        report(path)
