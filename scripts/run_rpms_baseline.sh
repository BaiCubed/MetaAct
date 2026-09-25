#!/bin/bash
#
#
#
#
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
set -a; [ -f .env ] && source .env; set +a
PY=${PY:-python}
CFG=configs/alfworld.yaml
L=logs/runs
M=logs/rpms_mem

bal=$(curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
      https://api.deepseek.com/user/balance | grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*')
echo "BALANCE_BEFORE = $bal CNY $(date +%H:%M)"
[ -z "$bal" ] || [ "$(echo "$bal < 25" | bc)" = "1" ] && { echo "RPMS_ABORT insufficient balance ($bal)"; exit 1; }

learn() {  # $1=run_id $2=dataset $3=memfile $4=total
  echo "START learn $1 $(date +%H:%M)"
  $PY scripts/run_episode_baselines.py --config $CFG --baseline rpms \
      --dataset "$2" --run_id "$1" --rpms_memory "$3" --rpms_learn >> "$L/$1.out" 2>&1
  echo "DONE learn $1 = $(wc -l < "$L/$1/results.jsonl" 2>/dev/null || echo 0)/$4 $(date +%H:%M)"
echo " memory = $(wc -l < "$3" 2>/dev/null || echo 0)"
  $PY - "$3" <<'EOF'
import json,sys,collections
try:
    rows=[json.loads(l) for l in open(sys.argv[1])]
print(" score:", dict(collections.Counter(r["kind"] for r in rows)))
except Exception as e: print(" (read memory failed:", e, ")")
EOF
}

eval_arm() {  # $1=run_id $2=dataset $3=memfile $4=total
  echo "START eval $1 $(date +%H:%M)"
  $PY scripts/run_episode_baselines.py --config $CFG --baseline rpms \
      --dataset "$2" --run_id "$1" --rpms_memory "$3" >> "$L/$1.out" 2>&1
  echo "DONE eval $1 = $(wc -l < "$L/$1/results.jsonl" 2>/dev/null || echo 0)/$4 $(date +%H:%M)"
}

case "${1:-sw}" in
  ws)
    learn    rpms_ws_learn data/datasets/webshop_dev20.jsonl   "$M/ws.jsonl" 20
    eval_arm rpms_ws_test100 data/datasets/webshop_test100.jsonl "$M/ws.jsonl" 100 ;;
  sw)
    learn    rpms_sw_learn data/datasets/sciworld_train30.jsonl "$M/sw.jsonl" 30
    eval_arm rpms_sw_test60 data/datasets/sciworld_test.jsonl   "$M/sw.jsonl" 60 ;;
esac
echo "RPMS_${1}_DONE balance =$(curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
  https://api.deepseek.com/user/balance | grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*') $(date +%H:%M)"
