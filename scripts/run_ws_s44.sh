#!/bin/bash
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
echo "WS_S44_ABORT insufficient balance ($bal)"; exit 1
fi

run() {
  local rid="$1"; shift
  echo "START $rid $(date +%H:%M)"
  $PY scripts/run_episode_eval.py --dataset $DS --run_id "$rid" \
      --variant full --seed 44 "$@" >> "$L/$rid.out" 2>&1
  local n; n=$(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)
  echo "DONE $rid = $n/$TOTAL $(date +%H:%M)"
  if [ "$n" -lt "$TOTAL" ]; then
echo "WS_S44_ABORT $rid incomplete (probably API interrupted / bridge died) - aborting "; exit 1
  fi
}

run ws_synth_test100_v2_s44 --gear_synth logs/gear_cache/ws_synth.jsonl \
                            --gear_synth_replaces repeat
run ws_fullv2_test100_s44

echo "WS_S44_ALL_DONE $(date +%H:%M)"
