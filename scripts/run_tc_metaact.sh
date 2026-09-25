#!/bin/bash
#
#
#
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
set -a; [ -f .env ] && source .env; set +a
PY=${PY:-python}
CFG=configs/textcraft.yaml
L=logs/runs

case "${1:-oracle}" in
  oracle)
      echo "START tc_oracle_test60 $(date +%H:%M)"
      $PY scripts/run_episode_eval.py --config $CFG \
          --dataset data/datasets/textcraft_test60.jsonl \
          --run_id tc_oracle_test60 --variant full --seed 42 \
          >> $L/tc_oracle_test60.out 2>&1
      echo "DONE tc_oracle_test60 = $(wc -l < $L/tc_oracle_test60/results.jsonl 2>/dev/null || echo 0)/60 $(date +%H:%M)" ;;
  synthsrc)
      echo "START tc_synthsrc $(date +%H:%M)"
      $PY scripts/run_episode_eval.py --config $CFG \
          --dataset data/datasets/textcraft_train60.jsonl \
          --run_id tc_synthsrc --variant full --no_gear_repeat --seed 42 \
          >> $L/tc_synthsrc.out 2>&1
      echo "DONE tc_synthsrc = $(wc -l < $L/tc_synthsrc/results.jsonl 2>/dev/null || echo 0)/60 $(date +%H:%M)" ;;
esac
