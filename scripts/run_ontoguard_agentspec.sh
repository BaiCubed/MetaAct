#!/bin/bash
REPO="$(cd "$(dirname "$0")/.." && pwd)"
#
#
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
export ALFWORLD_DATA=$ALFWORLD_DATA
set -a; [ -f .env ] && source .env; set +a
PY=${PY:-python}
CFG=configs/alfworld_relay.yaml
A=$REPO/artifacts/baselines
L=logs/runs
M=${1:?method}; B=${2:?bench}
PAR=${PAR:-1}
D=data/datasets
case "$B" in
  alf) TEST=$D/alfworld_unseen.jsonl; RID=${M}_alf_unseen; N=134 ;;
  sw)  TEST=$D/sciworld_test.jsonl;   RID=${M}_sw_test60;  N=60 ;;
  ws)  TEST=$D/webshop_test100.jsonl; RID=${M}_ws_test100; N=100; PAR=1 ;;
  tc)  TEST=$D/textcraft_test60.jsonl; RID=${M}_tc_test60; N=60 ;;
  *) echo "bad bench"; exit 1 ;;
esac
case "$M" in agentspec|ontoguard) ;; *) echo "bad method"; exit 1 ;; esac

disk_ok() { a=$(df --output=avail -m / | tail -1); [ "$a" -ge 300 ] || { echo "ABORT disk ${a}MB < 300MB"; exit 2; }; }
balance() {  # DeepSeek official endpoint; prints the remaining balance (CNY) or nothing
  curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" https://api.deepseek.com/user/balance \
    | grep -o '"total_balance":"[-0-9.]*"' | grep -o '[-0-9.]*'
}
REM=$(balance); echo "[$(date +%H:%M)] $RID PAR=$PAR remaining balance = $REM"
$PY -c "import sys; sys.exit(0 if float('$REM') >= ${MIN_BAL:-3} else 1)" || { echo "ABORT remaining < \$${MIN_BAL:-3}"; exit 3; }
disk_ok

if [ "$M" = agentspec ]; then
  R=$A/agentspec_${B}_rules.json
  if [ ! -s "$R" ]; then
    $PY -u scripts/agentspec_gen_rules.py --bench $B --out $R 2>&1 | tee -a $L/agentspec_${B}_gen.out
  fi
  [ -s "$R" ] || { echo "ABORT no rules"; exit 4; }
  EXTRA="--agentspec_rules $R"
else
  K=$A/ontoguard_${B}_kb.json
  [ -s $A/ontoguard_${B}_demos.jsonl ] || $PY -u scripts/ontoguard_build.py --bench $B --stage demos
  if [ ! -s "$K" ]; then
    if [ ! -s $A/ontoguard_${B}_parsed.jsonl ]; then
      echo "[$(date +%H:%M)] $B parse: $PAR shards"
      for i in $(seq 0 $((PAR-1))); do
        $PY -u scripts/ontoguard_build.py --bench $B --stage parse --shard $i/$PAR >> $L/ontoguard_${B}_parse_shard$i.out 2>&1 &
      done
      wait
    fi
    $PY -u scripts/ontoguard_build.py --bench $B --stage kb 2>&1 | tail -n 3
  fi
  [ -s "$K" ] || { echo "ABORT no kb"; exit 4; }
  EXTRA="--ontoguard_kb $K"
fi
disk_ok
echo "START $RID $(date +%H:%M) PAR=$PAR"
for i in $(seq 0 $((PAR-1))); do
  $PY -u scripts/run_episode_baselines.py --config $CFG --baseline $M --dataset $TEST --run_id $RID $EXTRA --shard $i/$PAR \
      >> $L/${RID}_shard$i.out 2>&1 &
done
wait
CNT=$(wc -l < $L/$RID/results.jsonl 2>/dev/null || echo 0)
echo "DONE  $RID = $CNT/$N $(date +%H:%M)"
[ "$CNT" -ge "$N" ] && touch $L/$RID.done
