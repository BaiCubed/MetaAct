#!/bin/bash
#
#
#   bash scripts/run_skillrl_baseline.sh alf     # ALFWorld  seen140  -> unseen134
#   bash scripts/run_skillrl_baseline.sh sw      # SciWorld  train30  -> test60
#   bash scripts/run_skillrl_baseline.sh ws      # WebShop   dev20    -> test100
#   bash scripts/run_skillrl_baseline.sh tc      # TextCraft train60  -> test60
#
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
export ALFWORLD_DATA=$ALFWORLD_DATA
set -a; [ -f .env ] && source .env; set +a
PY=${PY:-python}
CFG=${SKILLRL_CFG:-configs/alfworld_relay.yaml}
L=logs/runs
B=logs/skillrl
mkdir -p "$B"

D=data/datasets
case "${1:-tc}" in
  alf) ENVNAME=ALFWorld;  TRAIN=$D/alfworld_seen.jsonl;    TEST=$D/alfworld_unseen.jsonl;  TAG=alf; NTR=140; NTE=134 ;;
  sw)  ENVNAME=ScienceWorld; TRAIN=$D/sciworld_train30.jsonl; TEST=$D/sciworld_test.jsonl; TAG=sw;  NTR=30;  NTE=60 ;;
  ws)  ENVNAME=WebShop;   TRAIN=$D/webshop_dev20.jsonl;    TEST=$D/webshop_test100.jsonl;  TAG=ws;  NTR=20;  NTE=100 ;;
  tc)  ENVNAME=TextCraft; TRAIN=$D/textcraft_train60.jsonl; TEST=$D/textcraft_test60.jsonl; TAG=tc; NTR=60;  NTE=60 ;;
  *)   echo "usage: $0 alf|sw|ws|tc"; exit 1 ;;
esac
BANK=$B/$TAG.jsonl

run_ep() {
  echo "START $1 $(date +%H:%M)"
  $PY -u scripts/run_episode_baselines.py --config $CFG --baseline skillrl \
      --dataset "$2" --run_id "$1" --skillrl_bank "$3" >> "$L/$1.out" 2>&1
  echo "DONE  $1 = $(wc -l < "$L/$1/results.jsonl" 2>/dev/null || echo 0)/$4 $(date +%H:%M)"
}

gate_bank() {
  n=$(wc -l < "$BANK" 2>/dev/null || echo 0)
  if [ "$n" -lt 1 ]; then
echo "SKILLRL_ABORT [$1] SkillBank = ($BANK) - distillation failed. "
echo " run val/eval equals act-only, not is. distillation. "
    exit 1
  fi
  echo "  gate[$1] OK: bank = $n skills"
}

echo "=== SkillRL-SB / $ENVNAME / bank=$BANK / cfg=$CFG ==="

run_ep skillrl_${TAG}_collect "$TRAIN" "" $NTR

if [ "$(wc -l < "$BANK" 2>/dev/null || echo 0)" -ge 1 ]; then
echo " skip distill: bank exists ($(wc -l < "$BANK") skills)"
else
  $PY -u scripts/skillrl_distill.py --config $CFG --init \
      --from $L/skillrl_${TAG}_collect --bank "$BANK" --env $ENVNAME \
      2>&1 | tee -a "$L/skillrl_${TAG}_distill.out"
fi
gate_bank distill

run_ep skillrl_${TAG}_val "$TRAIN" "$BANK" $NTR

$PY -u scripts/skillrl_distill.py --config $CFG --evolve --round 1 \
    --from $L/skillrl_${TAG}_val --bank "$BANK" --env $ENVNAME \
    2>&1 | tee -a "$L/skillrl_${TAG}_evolve.out"
gate_bank evolve

case "$TAG" in
  alf) OUT=skillrl_alf_unseen ;;
  sw)  OUT=skillrl_sw_test60 ;;
  ws)  OUT=skillrl_ws_test100 ;;
  tc)  OUT=skillrl_tc_test60 ;;
esac
run_ep $OUT "$TEST" "$BANK" $NTE

echo "SKILLRL_${TAG}_DONE $(date +%H:%M)"
echo "bank: $(wc -l < "$BANK" 2>/dev/null || echo 0) skills"
echo "teacher cost: ${BANK%.jsonl}_teacher_cost.jsonl"
