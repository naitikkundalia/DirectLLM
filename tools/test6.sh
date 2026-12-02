#!/bin/bash
# M6 check vs llama.cpp on the same GGUF. usage: tools/test6.sh <model.dlm> <model.gguf> [threads]
# 1) kernels (dequant vs gguf-py, NASM vs C)  2) llama.cpp greedy text, then both engines read that text
# token by token: top-1 must agree wherever llama.cpp is confident  3) our free-running greedy (info)
DLM=$1; GGUF=$2; TH=${3:-4}
B=build; L=${LLAMA:-$HOME/llama.cpp/build/bin}; PY=${PYTHON:-$HOME/venv/bin/python}
P="${PROMPT:-The capital of France is}"; N=${NGEN:-32}
$PY tools/dequant_ref.py "$DLM" $B/qref > /dev/null
./$B/test_m6 kern "$DLM" $B/qref $TH | grep -v threads
$L/llama-simple -m "$GGUF" -n $N "$P" > $B/llama6.txt 2> /dev/null
T="$(cat $B/llama6.txt)"
./$B/llama_top "$GGUF" "$T" > $B/ltop6.txt
./$B/test_m6 top "$DLM" "$T" > $B/otop6.txt
$PY tools/cmp_top.py $B/otop6.txt $B/ltop6.txt
./$B/test_m6 gen "$DLM" "$P" $N $TH > $B/gen6.txt 2> $B/gen6.log; grep decode $B/gen6.log
$PY tools/cmp_gen.py $B/gen6.txt $B/llama6.txt "$P" | sed 's/ FAIL$/ (info)/'
