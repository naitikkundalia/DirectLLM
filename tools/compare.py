#!/usr/bin/env python3
"""Compare our dumped tensors against ref/. One PASS/FAIL line per tensor.

usage: compare.py <ref_dir> <our_dir> [--tol 1e-3] [--only L3.]
Our dir needs the same file names (raw f32/i32); shapes come from ref manifest.
Metric: max |a-b| / (max |ref| + 1e-6)  (relative to tensor scale).
"""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("ref"); ap.add_argument("ours")
ap.add_argument("--tol", type=float, default=1e-3)
ap.add_argument("--only", default="")
a = ap.parse_args()

fails = n = 0
for line in open(os.path.join(a.ref, "manifest.txt")):
    f, dt, *shape = line.split()
    if a.only not in f:
        continue
    p = os.path.join(a.ours, f)
    if not os.path.exists(p):
        continue
    dtype = np.float32 if dt == "f32" else np.int32
    r = np.fromfile(os.path.join(a.ref, f), dtype)
    o = np.fromfile(p, dtype)
    n += 1
    if r.size != o.size:
        print(f"{f}: size {o.size} != ref {r.size} FAIL"); fails += 1; continue
    if dtype == np.int32:
        bad = int((r != o).sum())
        ok = bad == 0
        print(f"{f}: {bad} mismatches {'PASS' if ok else 'FAIL'}")
    else:
        d = np.abs(r - o).max() / (np.abs(r).max() + 1e-6)
        ok = d < a.tol
        print(f"{f}: rel diff {d:.2e} {'PASS' if ok else 'FAIL'}")
    fails += not ok
print(f"{n - fails}/{n} PASS" if n else "no matching files")
