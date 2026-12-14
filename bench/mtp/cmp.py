# Pair the tensor dumps of two eval-callback runs by name and print the first ones that disagree.
import re, sys
def load(fn):
    out, name = [], None
    for line in open(fn, errors="replace"):
        m = re.match(r"common_debug_cb_eval:\s+(\S+) = \((\w+)\) (\w+)\((.*?)\) = \{", line) or re.match(r"ggml_debug:\s+(\S+) = \((\w+)\) (\w+)\((.*?)\) = \{", line)
        if m: name = (m.group(1), m.group(3), m.group(4)[:90]); continue
        m = re.match(r"\s+sum = (\S+)", line)
        if m and name: out.append((name, m.group(1))); name = None
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
print(len(a), len(b))
bm = {}
for n, s in b: bm.setdefault(n[0], []).append((n, s))
seen = {}
bad = 0
for n, s in a:
    k = seen.get(n[0], 0); seen[n[0]] = k + 1
    lst = bm.get(n[0], [])
    if k >= len(lst): continue
    s2 = lst[k][1]
    try: x, y = float(s), float(s2); ok = abs(x - y) <= 1e-2 * max(1.0, abs(x))
    except: ok = s == s2
    if not ok:
        print(f"{n[0]:28s} {n[1]:14s} cpu {s:>14s} gpu {s2:>14s}  {lst[k][0][2]}")
        bad += 1
        if bad > 25: break
