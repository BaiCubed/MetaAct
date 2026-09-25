#!/bin/bash
#
#
#
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
set -a; [ -f .env ] && source .env; set +a
PY=${PY:-python}
CFG=configs/textcraft.yaml
DS=data/datasets/textcraft_test60.jsonl
L=logs/runs
TOTAL=60

bal() {
  curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
    https://api.deepseek.com/user/balance | grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*'
}

base() {
echo "START $2 ($1) $(date +%H:%M) balance =$(bal)"
  $PY scripts/run_episode_baselines.py --config $CFG --baseline "$1" \
      --dataset $DS --run_id "$2" >> "$L/$2.out" 2>&1
  echo "DONE $2 = $(wc -l < "$L/$2/results.jsonl" 2>/dev/null || echo 0)/$TOTAL $(date +%H:%M)"
}

case "${1:-a}" in
  a)  base react      tc_react_test60
      base adaplanner tc_adaplanner_test60
      base reflact    tc_reflact_test60 ;;
  b)  base react_sc   tc_reactsc_test60
      base metagpt    tc_metagpt_test60 ;;
esac
echo "TC_GROUP_${1:-a}_DONE $(date +%H:%M) balance =$(bal)"
