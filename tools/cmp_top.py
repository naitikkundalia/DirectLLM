#!/usr/bin/env python3
"""Compare per-position top-1 (ours: test_m6 top or the UEFI chat log CHAT.IDS; ref: tools/llama_top.c).
Positions are matched by (segment, pos); "reset" lines start a new segment. Only positions where both files have
a top-1 are compared (the chat log has top-1 only where logits were computed).
PASS = our top-1 equals llama.cpp's at every position where llama.cpp's margin >= --conf.
--ranges prints one line per position range (agreement and max top-logit diff) to show drift with length.
usage: cmp_top.py <ours> <llama> [--conf 0.3] [--ranges]"""
import re, sys
conf = float(sys.argv[sys.argv.index("--conf") + 1]) if "--conf" in sys.argv else 0.3
pat = re.compile(r"pos\s+(\d+) in\s+(\d+)(?: \| top\s+(\d+)\s+(\S+) \| 2nd\s+(\d+)\s+(\S+) \| margin (\S+))?")
def rd(p):
    d, seg = {}, 0
    for l in open(p, errors="replace"):
        if l.startswith("reset"): seg += 1; continue
        m = pat.match(l)
        if m: d[(seg, int(m[1]))] = (int(m[2]),) + (tuple(float(x) for x in m.groups()[2:]) if m[3] else ())
    return d
a, b = rd(sys.argv[1]), rd(sys.argv[2])
keys = sorted(k for k in a if k in b)
missing = [k for k in a if k not in b]
for k in keys:
    if a[k][0] != b[k][0]:
        print(f"input token mismatch at seg {k[0]} pos {k[1]}: ours {a[k][0]} llama {b[k][0]} FAIL"); sys.exit(1)
keys = [k for k in keys if len(a[k]) > 1 and len(b[k]) > 1]
edges = [0, 128, 512, 1024, 2048, 1 << 30]
rng = {e: [0, 0, 0, 0.0] for e in edges[:-1]}   # agree, near-tie flips, confident mismatches, max diff
bad, ties, md = [], [], 0.0
for k in keys:
    r = rng[max(e for e in edges[:-1] if k[1] >= e)]
    x, y = a[k], b[k]
    if x[1] == y[1]:
        d = abs(x[2] - y[2]); md = max(md, d); r[0] += 1; r[3] = max(r[3], d)
    elif y[5] >= conf:
        bad.append(k); r[2] += 1
    else:
        ties.append(f"{k[1]}(m={y[5]:.3f})"); r[1] += 1
if "--ranges" in sys.argv:
    for i, e in enumerate(edges[:-1]):
        r = rng[e]
        if sum(r[:3]): print(f"  pos {e}-{edges[i+1] - 1 if edges[i+1] < 1 << 30 else 'end'}: {r[0]}/{sum(r[:3])} agree, "
                             f"{r[1]} near-tie, {r[2]} confident mismatch, max |top logit diff| {r[3]:.3f}")
n = len(keys)
ok = n > 0 and not missing and not bad
tl = " ".join(ties[:12]) + (" ..." if len(ties) > 12 else "")
print(f"top-1 vs llama.cpp: {n - len(bad) - len(ties)}/{n} agree (last pos {max((k[1] for k in keys), default=0)}), "
      f"{len(ties)} near-tie flips {tl}, {len(bad)} confident mismatches {[k[1] for k in bad][:20]}, "
      f"{len(missing)} positions missing in llama file, max |top logit diff| {md:.3f} {'PASS' if ok else 'FAIL'}")
