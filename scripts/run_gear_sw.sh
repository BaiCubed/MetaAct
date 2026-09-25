#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
PY=${PY:-python}
DS=data/datasets/sciworld_test.jsonl
L=logs/runs
TOTAL=60

run() {  # $1=run_id  $2=flag
  $PY scripts/run_episode_eval.py --dataset $DS --run_id "$1" \
      --variant full "$2" --seed 42 >> "$L/$1.out" 2>&1
}

echo "SW_GEAR start $(date +%H:%M)"
run sw_gear_no_focus  --no_gear_focus  &
run sw_gear_no_repeat --no_gear_repeat &
wait
for r in sw_gear_no_focus sw_gear_no_repeat; do
  n=$(wc -l < "$L/$r/results.jsonl" 2>/dev/null || echo 0)
  echo "  $r = $n/$TOTAL"
[ "$n" -lt "$TOTAL" ] && { echo "SW_GEAR_ABORT $r incomplete "; exit 1; }
done
echo "SW_GEAR_ALL_DONE $(date +%H:%M)"
