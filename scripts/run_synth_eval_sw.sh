#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
PY=${PY:-python}
L=logs/runs
mkdir -p data/datasets/_split

SRC=data/datasets/sciworld_test.jsonl
head -30 $SRC > data/datasets/_split/sciworld_test_a.jsonl
tail -n +31 $SRC > data/datasets/_split/sciworld_test_b.jsonl

run() {  # $1=a|b
  $PY scripts/run_episode_eval.py --dataset data/datasets/_split/sciworld_test_$1.jsonl \
      --run_id sw_synth_test60_$1 --variant full --seed 42 \
      --gear_synth logs/gear_cache/sw_synth.jsonl --gear_synth_replaces focus \
      >> $L/sw_synth_test60_$1.out 2>&1
}

echo "SW_SYNTH_EVAL start $(date +%H:%M)"
run a & run b & wait
na=$(wc -l < $L/sw_synth_test60_a/results.jsonl 2>/dev/null || echo 0)
nb=$(wc -l < $L/sw_synth_test60_b/results.jsonl 2>/dev/null || echo 0)
echo "  a=$na/30 b=$nb/30"
mkdir -p $L/sw_synth_test60
cat $L/sw_synth_test60_a/results.jsonl $L/sw_synth_test60_b/results.jsonl \
    > $L/sw_synth_test60/results.jsonl 2>/dev/null
mkdir -p $L/sw_synth_test60/traj
cp $L/sw_synth_test60_a/traj/* $L/sw_synth_test60_b/traj/* $L/sw_synth_test60/traj/ 2>/dev/null
echo "SW_SYNTH_EVAL done = $((na+nb))/60 $(date +%H:%M)"
