#!/bin/bash
# Decode speed, ours vs llama.cpp, alternating runs so thermal drift hits both equally.
# usage: tools/bench6.sh <name> [rounds] [threads]   (expects ~/models/<name>.dlm and .gguf)
N=$1; R=${2:-3}; T=${3:-4}; L=${LLAMA:-$HOME/llama.cpp/build/bin}
for i in $(seq $R); do
  o=$(./build/test_m6 bench ~/models/$N.dlm 64 $T 2>&1 | grep -o 'decode.*' | awk '{print $4}')
  l=$($L/llama-bench -m ~/models/$N.gguf -t $T -p 0 -n 64 -r 1 2>/dev/null | grep tg | awk -F'|' '{print $(NF-1)}' | awk '{print $1}')
  echo "round $i: ours $o tok/s | llama.cpp $l tok/s"
done
