#!/bin/bash
#
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
PY=${PY:-python}
L=logs/runs
RID=ws_prompt_test100

[ -f .env ] && { set -a; source .env; set +a; }
bal=$(curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
      https://api.deepseek.com/user/balance | grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*')
echo "BALANCE_BEFORE = $bal CNY $(date +%H:%M)"
if [ -z "$bal" ] || [ "$(echo "$bal < 20" | bc)" = "1" ]; then
echo "WS_G1_ABORT insufficient balance ($bal)"; exit 1
fi

echo "START distill $(date +%H:%M)"
$PY scripts/gear_prompt_baseline.py --runs $L/ws_synthsrc_dev20 --dataset webshop \
    --out_run $RID --max_lessons 3 >> $L/${RID}_distill.out 2>&1 || {
echo "WS_G1_ABORT distillation failed "; exit 1; }
n_les=$(wc -l < $L/$RID/lessons.jsonl 2>/dev/null || echo 0)
echo "DONE distill = $n_les lesson $(date +%H:%M)"
if [ "$n_les" -lt 1 ]; then echo "WS_G1_ABORT distilled 0 lesson"; exit 1; fi

echo "START $RID $(date +%H:%M)"
$PY scripts/run_episode_eval.py --dataset data/datasets/webshop_test100.jsonl \
    --run_id $RID --variant full --seed 42 --no_gear_repeat >> $L/$RID.out 2>&1
n=$(wc -l < $L/$RID/results.jsonl 2>/dev/null || echo 0)
echo "DONE $RID = $n/100 $(date +%H:%M)"
[ "$n" -lt 100 ] && { echo "WS_G1_ABORT $RID incomplete "; exit 1; }
echo "WS_G1_ALL_DONE $(date +%H:%M)"
