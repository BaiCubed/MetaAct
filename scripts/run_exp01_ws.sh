#!/bin/bash
#
#
#
#
#   bash scripts/run_exp01_ws.sh <tag> <config> [arm ...]
#       bash scripts/run_exp01_ws.sh g41m    configs/gpt41mini.yaml wo prompt synth oracle
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
set -a; [ -f .env ] && source .env; set +a
PY=${PY:-python}
L=logs/runs
DS=data/datasets/webshop_test100.jsonl
SEED_LESSONS=data/g1/ws_g1_lessons_seed.jsonl
CACHE=logs/gear_cache/ws_synth.jsonl

TAG="$1"; CFG="$2"; shift 2
ARMS="${*:-wo prompt synth oracle}"
TOTAL=${LIMIT:-100}
[ -z "$TAG" ] || [ -z "$CFG" ] && { echo " usage: run_exp01_ws.sh <tag> <config> [arms...]"; exit 1; }
[ -f "$CFG" ] || { echo "EXP01_ABORT config not found $CFG"; exit 1; }

ours() {
  local rid="$1"; shift
  local n0; n0=$(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)
if [ "$n0" -ge "$TOTAL" ]; then echo "SKIP $rid has $n0/$TOTAL"; return 0; fi
echo "START $rid done $n0/$TOTAL $(date +%H:%M) [$CFG] $*"
  $PY scripts/run_episode_eval.py --config "$CFG" --dataset $DS --run_id "$rid" \
      --variant full --seed 42 ${LIMIT:+--limit $LIMIT} "$@" >> "$L/$rid.out" 2>&1
  local n; n=$(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)
  echo "DONE $rid = $n/$TOTAL $(date +%H:%M)"
if [ "$n" -lt "$TOTAL" ]; then echo "EXP01_ABORT $rid incomplete - aborting "; exit 1; fi
}

echo "===== EXP01-WS tag=$TAG cfg=$CFG arms='$ARMS' TOTAL=$TOTAL  $(date '+%m-%d %H:%M') ====="
for a in $ARMS; do
  case "$a" in
    wo)     ours "${TAG}_ws_wo" --no_gear_repeat ;;
    prompt) mkdir -p "$L/${TAG}_ws_prompt"
            [ -s "$L/${TAG}_ws_prompt/lessons.jsonl" ] || cp $SEED_LESSONS "$L/${TAG}_ws_prompt/lessons.jsonl"
echo " preset $(wc -l < "$L/${TAG}_ws_prompt/lessons.jsonl") lesson(frozen)"
            ours "${TAG}_ws_prompt" --no_gear_repeat --freeze_lessons ;;
    synth)  ours "${TAG}_ws_synth" --gear_synth $CACHE --gear_synth_replaces repeat ;;
    oracle) ours "${TAG}_ws_oracle" ;;
*) echo " unknown variant $a"; exit 1;;
  esac
done
echo "EXP01_WS_${TAG}_ALL_DONE $(date '+%m-%d %H:%M')"
