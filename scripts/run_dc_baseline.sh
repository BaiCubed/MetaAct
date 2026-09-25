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
[ -z "$bal" ] || [ "$(echo "$bal < 30" | bc)" = "1" ] && { echo "DC_ABORT insufficient balance ($bal)"; exit 1; }

run() {
  local rid="$1" ds="$2" lim="$3" tot="$4"
  echo "START $rid $(date +%H:%M)"
  $PY scripts/run_episode_baselines.py --config $CFG --baseline dc \
      --dataset "$ds" --run_id "$rid" ${lim:+--limit $lim} >> "$L/$rid.out" 2>&1
  local n; n=$(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)
  echo "DONE $rid = $n/$tot $(date +%H:%M)"
  if [ -f "$L/$rid/dc_cheatsheet.txt" ]; then
    echo "  cheatsheet = $(wc -c < "$L/$rid/dc_cheatsheet.txt") chars / $(wc -l < "$L/$rid/dc_cheatsheet.txt") lines"
  else
echo " WARNING: no dc_cheatsheet.txt - curator x succeeded, ran as act-only"
  fi
grep -c "\[dc\] curator returned empty" "$L/$rid.out" 2>/dev/null | sed 's/^/ empty replies = /'
}

WS=data/datasets/webshop_test100.jsonl
SW=data/datasets/sciworld_test.jsonl

case "${1:-smoke}" in
  smoke) run dc_ws_smoke "$WS" 2 2
         run dc_sw_smoke "$SW" 2 2 ;;
  full)  run dc_ws_test100 "$WS" "" 100
         run dc_sw_test60  "$SW" "" 60 ;;
esac
echo "DC_${1:-smoke}_DONE balance =$(curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
  https://api.deepseek.com/user/balance | grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*') $(date +%H:%M)"
