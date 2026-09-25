#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
PY=${PY:-python}
L=logs/runs
mkdir -p data/datasets/_split

SRC=data/datasets/sciworld_train30.jsonl
head -15 $SRC > data/datasets/_split/sciworld_train30_a.jsonl
tail -n +16 $SRC > data/datasets/_split/sciworld_train30_b.jsonl

echo "SYNTH_COLLECT start $(date +%H:%M)"
$PY scripts/run_episode_eval.py --dataset data/datasets/_split/sciworld_train30_a.jsonl \
    --run_id sw_synthsrc_a --variant full --no_gear_focus --seed 42 >> $L/sw_synthsrc_a.out 2>&1 &
$PY scripts/run_episode_eval.py --dataset data/datasets/_split/sciworld_train30_b.jsonl \
    --run_id sw_synthsrc_b --variant full --no_gear_focus --seed 42 >> $L/sw_synthsrc_b.out 2>&1 &
$PY scripts/run_episode_eval.py --dataset data/datasets/webshop_dev20.jsonl \
    --run_id ws_synthsrc_dev20 --variant full --no_gear_repeat --seed 42 >> $L/ws_synthsrc_dev20.out 2>&1 &
wait
for r in sw_synthsrc_a sw_synthsrc_b ws_synthsrc_dev20; do
  echo "  $r = $(wc -l < $L/$r/results.jsonl 2>/dev/null || echo 0)"
done
echo "SYNTH_COLLECT_DONE $(date +%H:%M)"
