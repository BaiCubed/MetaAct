#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
PY=${PY:-python}
[ -f .env ] && { set -a; source .env; set +a; }
bal() { curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
        https://api.deepseek.com/user/balance | grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*'; }
B=$(bal); echo "BALANCE_BEFORE=$B $(date +%H:%M)"
if [ -z "$B" ] || [ "$(echo "$B < 30" | bc)" = "1" ]; then echo "REFLACT_ABORT insufficient balance ($B)"; exit 1; fi
$PY scripts/run_episode_baselines.py --baseline reflact \
    --dataset data/datasets/sciworld_test.jsonl --run_id sw_reflact_test60 \
    >> logs/runs/sw_reflact_test60.out 2>&1
n=$(wc -l < logs/runs/sw_reflact_test60/results.jsonl 2>/dev/null || echo 0)
echo "REFLACT_DONE $n/60  BALANCE_AFTER=$(bal) $(date +%H:%M)"
