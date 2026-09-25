#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export TMPDIR=${TMPDIR:-/tmp}
PY=${PY:-python}
set -a; . .env; set +a

balance() {
  curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
    https://api.deepseek.com/user/balance |
    grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*'
}

MIN_BAL=25

run_arm() {
  local bal; bal=$(balance)
echo "[ gate ] $3 enable run before balance = ${bal} CNY ($(date +%H:%M))"
  if [ -z "$bal" ] || [ "$(echo "$bal < $MIN_BAL" | bc)" -eq 1 ]; then
echo "[ gate ] balance below ${MIN_BAL}, skip $3 - not run variant "; return 1
  fi
  $PY -u scripts/run_episode_eval.py \
    --dataset data/datasets/alfworld_unseen.jsonl --run_id "$1" \
    --variant static --no_admissible_list --no_grounding --react_fewshot \
    --gear_synth "$2" --gear_synth_replaces repeat \
    --limit 134 --seed 42
echo "[] $3 -> $(wc -l < "logs/runs/$1/results.jsonl") episodes; balance $(balance) CNY ($(date +%H:%M))"
}

run_arm alf_noadm_synth_s42 logs/gear_cache/alf_noadm_synth.jsonl "synth(synthesized,)"
echo "[ALL DONE] $(date +%H:%M)"
