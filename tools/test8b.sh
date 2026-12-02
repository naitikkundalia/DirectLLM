#!/bin/bash
# M8b long-context top-1 check vs llama.cpp (teacher forcing: both engines read the same tokens).
#   host:  tools/test8b.sh host <model.dlm> <model.gguf>   (0.8B) a) chat prompt + llama.cpp greedy reply (NGEN8B tok)
#          b) a long plain document (8 KB of PLAN.md, ~2.8K tokens). Ours = test_m6 top, ref = llama_top one token at a time.
#   chat:  tools/test8b.sh chat <model.gguf> <CHAT.IDS>    (27B) the UEFI chat log; ref = llama_top ids (batched).
B=build; L=${LLAMA:-$HOME/llama.cpp/build/bin}; PY=${PYTHON:-$HOME/venv/bin/python}; KV=${KV8B:-f32kv}
if [ "$1" = chat ]; then
    GGUF=$2; IDS=$3
    echo "chat log: $(grep -c '| top' "$IDS") scored positions, $(grep -c '^reset' "$IDS") resets"
    ./$B/llama_top "$GGUF" ids "$IDS" $KV > $B/ltop8b_chat.txt || { echo "llama_top ids FAIL"; exit 1; }
    $PY tools/cmp_top.py "$IDS" $B/ltop8b_chat.txt --ranges
    exit
fi
DLM=$2; GGUF=$3; N=${NGEN8B:-1200}
P=$'<|im_start|>user\nWrite a Python program that reads a CSV file of sales (date, region, product, amount), prints the total per region and the best month, and handles bad rows. Then explain how it works step by step.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
$L/llama-simple -m "$GGUF" -n $N "$P" > $B/llama8b.txt 2> /dev/null
for t in chat doc; do
    if [ $t = chat ]; then F=$B/llama8b.txt; else F=$B/doc8b.txt; head -c 8000 PLAN.md > $F; fi
    ./$B/llama_top "$GGUF" @$F $KV > $B/ltop8b_$t.txt
    ./$B/test_m6 top "$DLM" @$F > $B/otop8b_$t.txt
    echo "== $t ($(grep -c '^pos' $B/otop8b_$t.txt) positions)"
    $PY tools/cmp_top.py $B/otop8b_$t.txt $B/ltop8b_$t.txt --ranges
done
