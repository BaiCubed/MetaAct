#!/bin/bash
#
#
#   pruned       = --gear_synth logs/gear_cache/sw_synth_pruned.jsonl
#
#
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
set -a; [ -f .env ] && source .env; set +a
PY=${PY:-python}
CFG=${CFG:-configs/alfworld.yaml}
TAG=${TAG:-glm}
L=logs/runs
CACHE=logs/gear_cache/sw_synth.jsonl
PRUNED=logs/gear_cache/sw_synth_pruned.jsonl
PAR=${PAR:-4}
ARMS="${*:-msgonly maskonly pruned}"
mkdir -p data/datasets/_split
[ -s data/datasets/_split/sciworld_test_a.jsonl ] || head -30 data/datasets/sciworld_test.jsonl > data/datasets/_split/sciworld_test_a.jsonl
[ -s data/datasets/_split/sciworld_test_b.jsonl ] || tail -n +31 data/datasets/sciworld_test.jsonl > data/datasets/_split/sciworld_test_b.jsonl

half() {
  local base="$1" h="$2"; shift 2
  local rid="${base}_${h}"
  local n0; n0=$(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)
if [ "$n0" -ge 30 ]; then echo "SKIP $rid has $n0/30"; return 0; fi
echo "START $rid done $n0/30 $(date '+%m-%d %H:%M') $*"
  $PY scripts/run_episode_eval.py --config "$CFG" \
      --dataset data/datasets/_split/sciworld_test_$h.jsonl --run_id "$rid" \
      --variant full --seed 42 "$@" >> "$L/$rid.out" 2>&1
  echo "DONE $rid = $(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)/30 $(date '+%m-%d %H:%M')"
}

merge() {
  local base="$1"; mkdir -p "$L/$base/traj"
  cat "$L/${base}_a/results.jsonl" "$L/${base}_b/results.jsonl" > "$L/$base/results.jsonl" 2>/dev/null
  cp "$L/${base}_a"/traj/* "$L/${base}_b"/traj/* "$L/$base/traj/" 2>/dev/null
  cat "$L/${base}_a/cost.jsonl" "$L/${base}_b/cost.jsonl" > "$L/$base/cost.jsonl" 2>/dev/null
  echo "MERGED $base = $(wc -l < "$L/$base/results.jsonl" 2>/dev/null || echo 0)/60"
}

echo "===== MECH-SW arms='$ARMS' cfg=$CFG $(date '+%m-%d %H:%M') ====="
for a in $ARMS; do
  case "$a" in
    msgonly)  base=${TAG}_sw_msgonly
              for h in a b; do
                while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 30; done
                half $base $h --gear_synth $CACHE --gear_synth_replaces focus --no_synth_mask &
              done ;;
    maskonly) base=${TAG}_sw_maskonly
              for h in a b; do
                while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 30; done
                half $base $h --gear_synth $CACHE --gear_synth_replaces focus --no_synth_message &
              done ;;
pruned) [ -s "$PRUNED" ] || { echo "MISS $PRUNED(run first exp08_prune.py --emit)"; continue; }
              base=${TAG}_sw_pruned
              for h in a b; do
                while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 30; done
                half $base $h --gear_synth $PRUNED --gear_synth_replaces focus &
              done ;;
*) echo " unknown variant $a"; exit 1;;
  esac
done
wait
for a in $ARMS; do
  case "$a" in
    msgonly)  merge ${TAG}_sw_msgonly ;;
    maskonly) merge ${TAG}_sw_maskonly ;;
    pruned)   [ -d "$L/${TAG}_sw_pruned_a" ] && merge ${TAG}_sw_pruned ;;
  esac
done
echo "MECH_SW_DONE $(date '+%m-%d %H:%M')"
