#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
PY=${PY:-python}
DS=data/datasets/webshop_test100.jsonl
L=logs/runs
TOTAL=100

run() {  # $1=run_id  $2=flag
  echo "START $1 $(date +%H:%M)"
  $PY scripts/run_episode_eval.py --dataset $DS --run_id "$1" \
      --variant full "$2" --seed 42 >> "$L/$1.out" 2>&1
  local n; n=$(wc -l < "$L/$1/results.jsonl" 2>/dev/null || echo 0)
  echo "DONE $1 = $n/$TOTAL $(date +%H:%M)"
  if [ "$n" -lt "$TOTAL" ]; then
echo "WS_GEAR_ABORT $1 incomplete (probably API interrupted) - aborting "; exit 1
  fi
}

run ws_gear_no_budget  --no_gear_budget
run ws_gear_no_repeat  --no_gear_repeat
echo "WS_GEAR_ALL_DONE $(date +%H:%M)"
