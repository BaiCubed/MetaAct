#!/bin/bash
#
#
#
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
set -a; [ -f .env ] && source .env; set +a
PY=${PY:-python}
CFG=configs/alfworld.yaml
L=logs/runs

bal=$(curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
      https://api.deepseek.com/user/balance | grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*')
echo "BALANCE_BEFORE = $bal CNY $(date +%H:%M)"
[ -z "$bal" ] || [ "$(echo "$bal < 30" | bc)" = "1" ] && { echo "ACE_ABORT insufficient balance ($bal)"; exit 1; }

run() {
  local rid="$1" ds="$2" lim="$3" tot="$4"
  echo "START $rid $(date +%H:%M)"
  $PY scripts/run_episode_baselines.py --config $CFG --baseline ace \
      --dataset "$ds" --run_id "$rid" ${lim:+--limit $lim} >> "$L/$rid.out" 2>&1
  local n; n=$(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)
  echo "DONE $rid = $n/$tot $(date +%H:%M)"
  [ -f "$L/$rid/ace_playbook.jsonl" ] && \
echo " playbook count = $(wc -l < "$L/$rid/ace_playbook.jsonl")"
}

WS=data/datasets/webshop_test100.jsonl
SW=data/datasets/sciworld_test.jsonl

case "${1:-smoke}" in
  smoke) run ace_ws_smoke "$WS" 2 2
         run ace_sw_smoke "$SW" 2 2 ;;
  full)  run ace_ws_test100 "$WS" "" 100
         run ace_sw_test60  "$SW" "" 60 ;;
esac
echo "ACE_${1:-smoke}_DONE balance =$(curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
  https://api.deepseek.com/user/balance | grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*') $(date +%H:%M)"
