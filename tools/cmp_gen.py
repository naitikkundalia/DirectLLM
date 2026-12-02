#!/usr/bin/env python3
"""Compare our greedy text with llama.cpp's (llama-simple stdout). One PASS/FAIL line.
usage: cmp_gen.py <ours.txt> <llama.txt> <prompt>"""
import sys
a = open(sys.argv[1], "rb").read().decode("utf-8", "replace").strip()
b = open(sys.argv[2], "rb").read().decode("utf-8", "replace").strip()
p = sys.argv[3]
i = b.find(p)
b = b[i:] if i >= 0 else b                 # drop any banner before the prompt echo
n = min(len(a), len(b))
k = next((j for j in range(n) if a[j] != b[j]), n)
gen_len = max(len(a), len(b)) - len(p)
if k >= n and abs(len(a) - len(b)) <= 0:
    print(f"greedy text vs llama.cpp: identical ({len(a) - len(p)} chars generated) PASS")
else:
    ok = k - len(p)
    print(f"greedy text vs llama.cpp: first diff at generated char {ok}/{gen_len} FAIL")
    print(f"  ours : {a[max(k - 40, 0):k + 40]!r}")
    print(f"  llama: {b[max(k - 40, 0):k + 40]!r}")
