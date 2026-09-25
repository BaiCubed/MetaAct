#!/bin/bash
#
#
#   "w/o repeat": ["ws_gear_no_repeat"]
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
PY=${PY:-python}
DS=data/datasets/webshop_test100.jsonl
L=logs/runs
TOTAL=100

[ -f .env ] && { set -a; source .env; set +a; }
bal=$(curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
      https://api.deepseek.com/user/balance | grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*')
echo "BALANCE_BEFORE = $bal CNY $(date +%H:%M)"
if [ -z "$bal" ] || [ "$(echo "$bal < 20" | bc)" = "1" ]; then
echo "WS_WO_ABORT insufficient balance ($bal)"; exit 1
fi

run() {  # $1=run_id  $2=seed
  local rid="$1" sd="$2"
  local done_n; done_n=$(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)
echo "START $rid seed=$sd (done $done_n/$TOTAL) $(date +%H:%M)"
  $PY scripts/run_episode_eval.py --dataset $DS --run_id "$rid" \
      --variant full --no_gear_repeat --seed "$sd" >> "$L/$rid.out" 2>&1
  local n; n=$(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)
  echo "DONE $rid = $n/$TOTAL $(date +%H:%M)"
  if [ "$n" -lt "$TOTAL" ]; then
echo "WS_WO_ABORT $rid incomplete (probably API interrupted / bridge died) - aborting "; exit 1
  fi
}

run ws_gear_no_repeat_s43 43
run ws_gear_no_repeat_s44 44

echo "WS_WO_ALL_DONE balance =$(curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
  https://api.deepseek.com/user/balance | grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*') $(date +%H:%M)"
