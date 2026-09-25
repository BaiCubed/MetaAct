#!/bin/bash
#
#
#
#
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
set -a; [ -f .env ] && source .env; set +a
PY=${PY:-python}
CFG=${CFG:-configs/alfworld.yaml}
L=logs/runs
BENCH="${1:-ws}"
ARMS="${2:-static online}"

case "$BENCH" in
  ws) DS=data/datasets/webshop_test100.jsonl; TOTAL=100
      WO_FLAG=--no_gear_repeat; FAMILY="--online_family webshop" ;;
  sw) DS=data/datasets/sciworld_test.jsonl;   TOTAL=60
      WO_FLAG=--no_gear_focus;  FAMILY="" ;;
*) echo " usage: run_exp02_online.sh ws|sw [static|online]"; exit 1;;
esac

run() {
  local rid="$1"; shift
  local n0; n0=$(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)
if [ "$n0" -ge "$TOTAL" ]; then echo "SKIP $rid has $n0/$TOTAL"; return 0; fi
echo "START $rid done $n0/$TOTAL $(date '+%m-%d %H:%M') [$CFG] $*"
  $PY scripts/run_episode_eval.py --config "$CFG" --dataset $DS --run_id "$rid" \
      --variant full --seed 42 ${LIMIT:+--limit $LIMIT} "$@" >> "$L/$rid.out" 2>&1
  echo "DONE $rid = $(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)/$TOTAL $(date '+%m-%d %H:%M')"
}

echo "===== EXP02 bench=$BENCH arms='$ARMS' $(date '+%m-%d %H:%M') ====="
for a in $ARMS; do
  case "$a" in
    static) run "exp02_${BENCH}_static" $WO_FLAG --no_memory ;;
    online) run "exp02_${BENCH}_online" --online_synth $FAMILY --online_trigger_fails 3 ;;
*) echo " unknown variant $a"; exit 1;;
  esac
done
echo "EXP02_${BENCH}_DONE $(date '+%m-%d %H:%M')"
