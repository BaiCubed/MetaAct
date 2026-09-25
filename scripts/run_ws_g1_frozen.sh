#!/bin/bash
#
#
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
PY=${PY:-python}
L=logs/runs
RID=ws_prompt_frozen_test100
SEED_LESSONS=data/g1/ws_g1_lessons_seed.jsonl

while [ "$(wc -l < $L/ws_prompt_test100/results.jsonl 2>/dev/null || echo 0)" -lt 100 ]; do
pgrep -f "run_ws_g1.sh" >/dev/null || { echo "WS_G1F_ABORT before "; exit 1; }
  sleep 120
done
echo " before prompt-evolve variant run $(date +%H:%M)"

[ -f .env ] && { set -a; source .env; set +a; }
bal=$(curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
      https://api.deepseek.com/user/balance | grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*')
echo "BALANCE_BEFORE = $bal CNY"
if [ -z "$bal" ] || [ "$(echo "$bal < 20" | bc)" = "1" ]; then
echo "WS_G1F_ABORT insufficient balance ($bal)"; exit 1
fi

mkdir -p $L/$RID
cp $SEED_LESSONS $L/$RID/lessons.jsonl
echo " preset $(wc -l < $L/$RID/lessons.jsonl) lesson(frozen, not not)"

echo "START $RID $(date +%H:%M)"
$PY scripts/run_episode_eval.py --dataset data/datasets/webshop_test100.jsonl \
    --run_id $RID --variant full --seed 42 --no_gear_repeat --freeze_lessons \
    >> $L/$RID.out 2>&1
n=$(wc -l < $L/$RID/results.jsonl 2>/dev/null || echo 0)
echo "DONE $RID = $n/100 $(date +%H:%M)"
[ "$n" -lt 100 ] && { echo "WS_G1F_ABORT $RID incomplete "; exit 1; }

$PY - "$SEED_LESSONS" "$L/$RID/lessons.jsonl" <<'PYEOF'
import json, sys
txt = lambda p: [json.loads(l)["lesson"] for l in open(p, encoding="utf-8") if l.strip()]
a, b = txt(sys.argv[1]), txt(sys.argv[2])
if a == b:
print(f" frozen ✅ {len(a)} lesson ")
else:
print(f" frozen WARNING: has seed={len(a)} / ={len(b)} ")
    for x in b:
print(":", x[:110])
PYEOF
echo "WS_G1F_ALL_DONE $(date +%H:%M)"
