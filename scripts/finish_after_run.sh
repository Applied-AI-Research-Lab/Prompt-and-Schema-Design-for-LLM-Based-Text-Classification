#!/usr/bin/env bash
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$P"
idle=0
while [ $idle -lt 4 ]; do
  if pgrep -u "$USER" -f "[p]ython -m bp06.runners" >/dev/null; then idle=0; else idle=$((idle+1)); fi
  sleep 30
done
echo "runners finished $(date)"
tcsh -c 'source activate_project.csh && setenv PPLX_CONCURRENCY 4 && setenv JEV_CONCURRENCY 4 && python -m bp06.runners.api --provider pplx_api --run-name main && python -m bp06.runners.api --provider jev --run-name main && setenv OPENAI_CONCURRENCY 4 && python -m bp06.runners.api --provider openai --run-name main' |& tee -a logs/full_api_resume.log
tcsh -c 'source activate_project.csh && python scripts/pplx_verify.py main 300' |& tee -a logs/full_pplx_verify.log
bash scripts/status.sh > logs/full_status_final.txt
tcsh -c 'source activate_project.csh && python -m bp06.analyze --run-name main' |& tee -a logs/full_analyze.log
echo "FINISH-DONE $(date)" | tee -a logs/full_analyze.log
