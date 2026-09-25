#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
PY=${PY:-python}
L=logs/runs

case "$1" in
  ws)
    echo "WS_SYNTH start $(date +%H:%M)"
    $PY scripts/run_episode_eval.py --dataset data/datasets/webshop_test100.jsonl \
        --run_id ws_synth_test100 --variant full --seed 42 \
        --gear_synth logs/gear_cache/ws_synth.jsonl --gear_synth_replaces repeat \
        >> $L/ws_synth_test100.out 2>&1
    n=$(wc -l < $L/ws_synth_test100/results.jsonl 2>/dev/null || echo 0)
    echo "WS_SYNTH done = $n/100 $(date +%H:%M)"
    ;;
  sw)
    echo "SW_SYNTH start $(date +%H:%M)"
    $PY scripts/run_episode_eval.py --dataset data/datasets/sciworld_test.jsonl \
        --run_id sw_synth_test60 --variant full --seed 42 \
        --gear_synth logs/gear_cache/sw_synth.jsonl --gear_synth_replaces focus \
        >> $L/sw_synth_test60.out 2>&1
    n=$(wc -l < $L/sw_synth_test60/results.jsonl 2>/dev/null || echo 0)
    echo "SW_SYNTH done = $n/60 $(date +%H:%M)"
    ;;
*) echo " usage: $0 ws|sw"; exit 1;;
esac
