#!/usr/bin/env bash
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$P"
echo "== tmux"; tmux ls 2>/dev/null | grep bp06 || echo "(no bp06 sessions)"
echo "== GPUs"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
for run in pilot main; do
  [[ -d results/$run/raw ]] || continue
  echo "== results/$run (lines per file; errors in brackets)"
  find results/$run/raw -name '*.jsonl' | sort | while read -r f; do
    n=$(wc -l < "$f"); e=$(grep -c '"error": "' "$f" || true)
    printf "%-70s %6d [%d]\n" "${f#results/$run/raw/}" "$n" "$e"
  done
done
