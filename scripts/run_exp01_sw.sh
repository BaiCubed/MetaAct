#!/bin/bash
#
#
#
#   bash scripts/run_exp01_sw.sh <tag> <config> [arm ...]
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
set -a; [ -f .env ] && source .env; set +a
PY=${PY:-python}
L=logs/runs
SRC=data/datasets/sciworld_test.jsonl
CACHE=logs/gear_cache/sw_synth.jsonl
mkdir -p data/datasets/_split
[ -s data/datasets/_split/sciworld_test_a.jsonl ] || head -30 $SRC > data/datasets/_split/sciworld_test_a.jsonl
[ -s data/datasets/_split/sciworld_test_b.jsonl ] || tail -n +31 $SRC > data/datasets/_split/sciworld_test_b.jsonl

TAG="$1"; CFG="$2"; shift 2
ARMS="${*:-wo prompt synth oracle}"
HALF=${LIMIT:-30}
[ -z "$TAG" ] || [ -z "$CFG" ] && { echo " usage: run_exp01_sw.sh <tag> <config> [arms...]"; exit 1; }
[ -f "$CFG" ] || { echo "EXP01_ABORT config not found $CFG"; exit 1; }

half() {
  local rid="$1"; local h="$2"; shift 2
  local n0; n0=$(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)
if [ "$n0" -ge "$HALF" ]; then echo "SKIP $rid has $n0/$HALF"; return 0; fi
echo "START $rid done $n0/$HALF $(date +%H:%M) [$CFG] $*"
  $PY scripts/run_episode_eval.py --config "$CFG" \
      --dataset data/datasets/_split/sciworld_test_$h.jsonl --run_id "$rid" \
      --variant full --seed 42 ${LIMIT:+--limit $LIMIT} "$@" >> "$L/$rid.out" 2>&1
  echo "DONE $rid = $(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)/$HALF $(date +%H:%M)"
}

merge() {
  local arm="$1"; local out="$L/${TAG}_sw_${arm}"
  mkdir -p "$out/traj"
  cat "$L/${TAG}_sw_${arm}_a/results.jsonl" "$L/${TAG}_sw_${arm}_b/results.jsonl" > "$out/results.jsonl" 2>/dev/null
  cp "$L/${TAG}_sw_${arm}_a"/traj/* "$L/${TAG}_sw_${arm}_b"/traj/* "$out/traj/" 2>/dev/null
  cat "$L/${TAG}_sw_${arm}_a/cost.jsonl" "$L/${TAG}_sw_${arm}_b/cost.jsonl" > "$out/cost.jsonl" 2>/dev/null
  echo "MERGED ${TAG}_sw_${arm} = $(wc -l < "$out/results.jsonl" 2>/dev/null || echo 0)/$((HALF*2))"
}

echo "===== EXP01-SW tag=$TAG cfg=$CFG arms='$ARMS' $(date '+%m-%d %H:%M') ====="
for a in $ARMS; do
  case "$a" in
    wo)     half "${TAG}_sw_wo_a" a --no_gear_focus & half "${TAG}_sw_wo_b" b --no_gear_focus & wait
            merge wo ;;
    prompt) for h in a b; do
              mkdir -p "$L/${TAG}_sw_prompt_$h"
              [ -s "$L/${TAG}_sw_prompt_$h/lessons.jsonl" ] || cp "data/g1/sw_g1_lessons_seed_$h.jsonl" "$L/${TAG}_sw_prompt_$h/lessons.jsonl"
            done
            half "${TAG}_sw_prompt_a" a --no_gear_focus --freeze_lessons &
            half "${TAG}_sw_prompt_b" b --no_gear_focus --freeze_lessons & wait
            merge prompt ;;
    synth)  half "${TAG}_sw_synth_a" a --gear_synth $CACHE --gear_synth_replaces focus &
            half "${TAG}_sw_synth_b" b --gear_synth $CACHE --gear_synth_replaces focus & wait
            merge synth ;;
    oracle) half "${TAG}_sw_oracle_a" a & half "${TAG}_sw_oracle_b" b & wait
            merge oracle ;;
*) echo " unknown variant $a"; exit 1;;
  esac
done
echo "EXP01_SW_${TAG}_ALL_DONE $(date '+%m-%d %H:%M')"
