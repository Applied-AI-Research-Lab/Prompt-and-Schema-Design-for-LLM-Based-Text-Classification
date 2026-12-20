#!/usr/bin/env bash
set -uo pipefail
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="$P/scripts/round1.sh"
STAGE=${1:-all}
cd "$P" || exit 1
mkdir -p logs results/round1 results/round1_pilot
WORKERS="gpu0 gpu1 gpu2 gpu3 jev pplxapi openai"

R1="setenv BP06_ROUND1 1 && setenv VLLM_MAX_MODEL_LEN 16384"
PY="source activate_project.csh && $R1"
CLEF="source activate_clef.csh && $R1"
PPLX="source activate_pplx.csh && $R1"
VLLM="setenv VLLM_USE_DEEP_GEMM 0 && python -m bp06.runners.vllm_llm --mode readout"

say() { echo "[$(date '+%d %b %H:%M:%S')] $*" | tee -a logs/round1_driver.log; }

progress() {
  for r in results/round1_pilot results/round1; do
    [[ -d $r/raw ]] || continue
    echo "== $r (answered rows / error rows per system)"
    for d in "$r"/raw/*/; do
      printf "  %-16s %7d %5d\n" "$(basename "$d")" "$(find "$d" -name '*.jsonl' -exec cat {} + | grep -c '"error": null')" \
        "$(find "$d" -name '*.jsonl' -exec cat {} + | grep -c '"error": "')"
    done
  done
}

if [[ "$STAGE" == "status" ]]; then
  tmux ls 2>/dev/null | grep bp06r1 || echo "no bp06r1 sessions"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
  tail -n 5 logs/round1_driver.log 2>/dev/null
  progress
  exit 0
fi

if [[ "$STAGE" == "all" ]]; then
  if tmux has-session -t =bp06r1-driver 2>/dev/null; then echo "bp06r1-driver is already running: bash scripts/round1.sh status"; exit 1; fi
  tmux new-session -d -s bp06r1-driver "bash $SELF drive"
  echo "started. Progress: bash scripts/round1.sh status   |   tail -f logs/round1_driver.log"
  exit 0
fi
[[ "$STAGE" == "drive" ]] || { echo "usage: round1.sh [all|status]"; exit 1; }

stop() { say "ROUND1-STOPPED: $*"; exit 1; }

step() {
  tcsh -c "$2" 2>&1 | tee -a "logs/round1_$1.log"
  return "${PIPESTATUS[0]}"
}

start() {
  local run=$1 name=$2; shift 2
  local f="logs/${run}_cmd_${name}.sh"
  { echo "#!/usr/bin/env bash"; echo "cd $P"; } > "$f"
  while [[ $# -ge 3 ]]; do
    local env=$1 gpu=$2 cmd=$3; shift 3
    local pre="$env"
    [[ "$gpu" != "-" ]] && pre="$pre && setenv CUDA_VISIBLE_DEVICES $gpu"
    printf "tcsh -c '%s && %s' 2>&1 | tee -a logs/%s_%s.log\n" "$pre" "$cmd" "$run" "$name" >> "$f"
  done
  echo "echo SESSION-END $name \$(date) | tee -a logs/${run}_$name.log" >> "$f"
  tmux new-session -d -s "bp06r1-$name" "bash $f"
}

wait_workers() {
  sleep 20
  while true; do
    local alive=""
    for w in $WORKERS; do tmux has-session -t "=bp06r1-$w" 2>/dev/null && alive="$alive $w"; done
    [[ -z "$alive" ]] && break
    sleep 30
  done
}

cleanup_gpu() {
  local pid
  for pid in $(pgrep -u "$USER" -f "VLLM::EngineCore|bp06.runners.vllm_llm"); do
    [[ "$(readlink "/proc/$pid/cwd")" == "$P" ]] && kill "$pid" 2>/dev/null
  done
  sleep 10
}

api_cmd() { echo "python -m bp06.runners.api --provider $1 --run-name $2 $3"; }

api_alive() {
  [[ "$2" == "round1_pilot" ]] && return 0
  python3 -c "import json,sys; sys.exit(0 if json.load(open('results/round1_pilot/api_status.json'))['$1']['answered'] else 1)" && return 0
  say "$1 answered nothing in the pilot: skipped"; return 1
}

launch() {
  local run=$1 lim=$2 limq=$3
  local qwen="$VLLM --llm qwen --run-name $run $limq"
  start "$run" gpu0 "$CLEF" 0 "python -m bp06.runners.clef --variant clef --batch-size 4 --run-name $run $lim" \
                    "$PY" 0 "$qwen --shard 0,1,2,3,4,5,6/32"
  start "$run" gpu1 "$PY" 1 "$qwen --shard 7,8,9,10,11,12,13,14,15,16/32"
  start "$run" gpu2 "$PY" 2 "$VLLM --llm gemma --run-name $run $lim" \
                    "$PY" 2 "$qwen --shard 17,18,19,20,21,22,23,24/32"
  start "$run" gpu3 "$PPLX" 3 "python -m bp06.runners.pplx --run-name $run $lim" \
                    "$PY" 3 "$qwen --shard 25,26,27,28,29,30,31/32"
  api_alive jev "$run" && start "$run" jev "$PY" - "$(api_cmd jev "$run" "$lim")"
  api_alive pplx_api "$run" && start "$run" pplxapi "$PY" - "$(api_cmd pplx_api "$run" "$lim")"
  api_alive openai "$run" && start "$run" openai "$PY" - "$(api_cmd openai "$run" "$lim")"
  return 0
}

say "ROUND1 start"
for w in $WORKERS; do tmux has-session -t "=bp06r1-$w" 2>/dev/null && stop "session bp06r1-$w is still running (tmux kill-session -t bp06r1-$w)"; done
df -h /local | tail -1 | tee -a logs/round1_driver.log
busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 > 4000 {print $1}' | xargs)
[[ -n "$busy" ]] && stop "GPUs in use: $busy"

if [[ ! -f data/records_round1/PREPARED ]]; then
  say "prepare: inputs (snapshot pool, CLINC150), records, input lengths, unit tests"
  step prepare "$PY && python -m bp06.data_round1" || stop "inputs (logs/round1_prepare.log)"
  step prepare "$PY && python -m bp06.records_round1" || stop "records (logs/round1_prepare.log)"
  step prepare "$PY && python -m bp06.check_tokens_round1" || stop "input lengths (logs/round1_prepare.log)"
  step prepare "$PY && python -m pytest -q -p no:cacheprovider tests" || stop "unit tests (logs/round1_prepare.log)"
  touch data/records_round1/PREPARED
fi
find bp06 scripts tests external -type f \( -name '*.py' -o -name '*.sh' -o -name '*.json' \) | sort | xargs sha256sum > results/round1/CODE_MANIFEST.txt
sha256sum data/tasks_round1/manifest_round1.json data/records_round1/*/*.jsonl >> results/round1/CODE_MANIFEST.txt

PILOT_OK=results/round1_pilot/PILOT_OK
if [[ ! -f $PILOT_OK ]]; then
  say "pilot"
  launch round1_pilot "--limit 6" "--limit 6"
  wait_workers; cleanup_gpu
  step pilot_check "$PY && python -m bp06.check_round1 --run-name round1_pilot --limit 6" || stop "pilot incomplete (logs/round1_pilot_check.log, logs/round1_pilot_*.log)"
  step pilot_check "$PY && python -m bp06.analyze_round1 --run-name round1_pilot --n-boot 200" || stop "pilot analysis failed (logs/round1_pilot_check.log)"
  touch $PILOT_OK
  say "pilot OK: $(tr -d '\n ' < results/round1_pilot/api_status.json)"
fi

full_done=0
for attempt in 1 2 3; do
  say "full run, pass $attempt"
  launch round1 "" ""
  wait_workers; cleanup_gpu
  if step full_check "$PY && python -m bp06.check_round1 --run-name round1"; then full_done=1; break; fi
  say "pass $attempt incomplete (logs/round1_full_check.log)"
done
for prov in jev pplx_api openai; do
  api_alive $prov round1 || continue
  step api_retry "$PY && setenv JEV_CONCURRENCY 4 && setenv PPLX_CONCURRENCY 4 && setenv OPENAI_CONCURRENCY 4 && $(api_cmd $prov round1 '')"
done
step full_check "$PY && python -m bp06.check_round1 --run-name round1"
[[ $full_done == 1 ]] && say "full run complete" || say "WARNING: full run still incomplete, continuing with what exists"

say "analysis"
step analyze "$PY && python -m bp06.analyze_round1 --run-name round1" || say "WARNING: analysis failed (logs/round1_analyze.log); the raw results are complete"
progress > logs/round1_status_final.txt
tar czf round1-results.tar.gz results/round1 data/tasks_round1 data/records_round1 logs/round1*
say "archive: $P/round1-results.tar.gz ($(du -h round1-results.tar.gz | cut -f1))"
say "ROUND1-ALL-DONE"
