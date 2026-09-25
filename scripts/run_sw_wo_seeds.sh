#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
PY=${PY:-python}
[ -f .env ] && { set -a; source .env; set +a; }
bal() { curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
        https://api.deepseek.com/user/balance | grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*'; }
for S in 43 44; do
B=$(bal); echo "START w/o seed$S (balance $B) $(date +%H:%M)"
if [ -z "$B" ] || [ "$(echo "$B < 30" | bc)" = "1" ]; then echo "WO_ABORT insufficient balance ($B)"; exit 1; fi
  $PY scripts/run_episode_eval.py --dataset data/datasets/sciworld_test.jsonl \
      --run_id sw_gear_no_focus_s$S --variant full --no_gear_focus --seed $S \
      >> logs/runs/sw_gear_no_focus_s$S.out 2>&1
  n=$(wc -l < logs/runs/sw_gear_no_focus_s$S/results.jsonl 2>/dev/null || echo 0)
  echo "DONE w/o seed$S = $n/60 $(date +%H:%M)"
[ "$n" -lt 60 ] && { echo "WO_ABORT seed$S incomplete "; exit 1; }
done
echo "WO_ALL_DONE balance =$(bal) $(date +%H:%M)"
