#!/bin/bash
#
#
#
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
set -a; [ -f .env ] && source .env; set +a
PY=${PY:-python}
CFG=configs/alfworld.yaml
DS=data/datasets/alfworld_unseen.jsonl
L=logs/runs

bal() { curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
        https://api.deepseek.com/user/balance \
        | grep -o '"total_balance":"-\?[0-9.]*"' | grep -o -- '-\?[0-9.]*'; }

B=$(bal); echo "BALANCE_BEFORE = $B CNY $(date +%H:%M)"
if [ -z "$B" ]; then echo "ALF3_ABORT cannot read balance "; exit 1; fi
case "$B" in -*) echo "ALF3_ABORT negative balance ($B)"; exit 1;; esac
if [ "$(echo "$B < 30" | bc)" = "1" ]; then echo "ALF3_ABORT insufficient balance ($B)"; exit 1; fi

$PY - <<'EOF' || { echo "ALF3_ABORT dataset self-check failed "; exit 1; }
import json, os, sys
rows = [json.loads(l) for l in open("data/datasets/alfworld_unseen.jsonl") if l.strip()]
miss = [r for r in rows if not os.path.exists(r.get("game_file", ""))]
bad_ds = {r.get("dataset") for r in rows} - {"alfworld"}
print(f"  dataset self-check: {len(rows)} episodes, {len(miss)} missing game_file, extra dataset={bad_ds or 'none'}")
sys.exit(1 if (len(rows) != 134 or miss or bad_ds) else 0)
EOF

cnt() { local n; n=$(grep -c "$1" "$2" 2>/dev/null); echo "${n:-0}"; }
cntj() { local n; n=$(cat "$1"/traj/*.txt 2>/dev/null | grep -c "$2"); echo "${n:-0}"; }

run() {
  local bl="$1" rid="$2" lim="$3" tot="$4"
  echo "START $rid ($bl) $(date +%H:%M)"
  $PY scripts/run_episode_baselines.py --config $CFG --baseline "$bl" \
      --dataset "$DS" --run_id "$rid" ${lim:+--limit $lim} >> "$L/$rid.out" 2>&1
  local n; n=$(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)
  echo "DONE $rid = $n/$tot $(date +%H:%M)"

  case "$bl" in
    ace)
      if [ -f "$L/$rid/ace_playbook.jsonl" ]; then
echo " PLAYBOOK count = $(wc -l < "$L/$rid/ace_playbook.jsonl") (0 or no file = act-only)"
      else
echo " WARNING: no ace_playbook.jsonl - reflector x succeeded, ran as act-only"
      fi
echo " empty replies = $(cnt '\[ace\] reflector returned empty' "$L/$rid.out")"
echo " x = $(cnt '\[ace\] playbook update skipped' "$L/$rid.out")"
      ;;
    dc)
      if [ -f "$L/$rid/dc_cheatsheet.txt" ]; then
echo " CHEATSHEET = $(wc -c < "$L/$rid/dc_cheatsheet.txt") chars / $(wc -l < "$L/$rid/dc_cheatsheet.txt") lines (missing file = act-only)"
      else
echo " WARNING: no dc_cheatsheet.txt - curator x succeeded, ran as act-only"
      fi
echo " empty replies = $(cnt '\[dc\] curator returned empty' "$L/$rid.out")"
echo " x = $(cnt '\[dc\] cheatsheet.* > MAX_CHARS' "$L/$rid.out")"
echo " x = $(cnt '\[dc\] cheatsheet update skipped' "$L/$rid.out")"
      ;;
    reflact)
      local th rf tl
      th=$(cntj "$L/$rid" '^> think:')
      rf=$(cntj "$L/$rid" '^> reflect:')
      tl=$(cntj "$L/$rid" '^> ')
echo " THINK_LEAK = $th (= 0; >0 note think actions step, invalid +)"
echo " REFLECT/TOTAL = $rf/$tl (≈0.5 note 49 round, only ReAct)"
      ;;
  esac
  $PY - "$L/$rid/results.jsonl" <<'EOF'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1])] if __import__("os").path.exists(sys.argv[1]) else []
if rows:
    st = sum(r["steps"] for r in rows)
print(" SR=%.3f steps/ep=%.1f turns/ep=%.1f steps/turns=%.2f invalid_rate=%.3f tok/ep=%.0f tok=%d" % (
        sum(r["success"] for r in rows) / len(rows),
        statistics.mean(r["steps"] for r in rows),
        statistics.mean(r["turns"] for r in rows),
        st / max(1, sum(r["turns"] for r in rows)),
        sum(r["invalid_actions"] for r in rows) / max(1, st),
        statistics.mean(r["total_tokens"] for r in rows),
        sum(r["total_tokens"] for r in rows)))
print(" balance: variant tok=%d ≈ ¥%.1f(¥2.04/M)" % (
        sum(r["total_tokens"] for r in rows), sum(r["total_tokens"] for r in rows) / 1e6 * 2.04))
EOF
  echo "  BALANCE_NOW = $(bal) $(date +%H:%M)"
}

case "${1:-smoke}" in
  smoke)
    run ace     ace_alf_smoke     2 2
    run dc      dc_alf_smoke      2 2
    run reflact reflact_alf_smoke 2 2
    echo
echo "(on full):"
echo " 1) variant = 2/2, results.jsonl no missing "
echo " 2) ACE: PLAYBOOK count > 0 empty replies = 0"
echo " 3) DC: dc_cheatsheet.txt in chars > 0, empty replies = 0"
echo " 4) ReflAct: THINK_LEAK = 0(not = 0 is not, under reflact.py)"
echo " 5) ReflAct: steps/turns ≈0.5, note only ReAct, run "
echo " 6) variant invalid_rate vs act_unseen_s42(0.405)/react_unseen_s42(0.339) "
    ;;
  full)
    for d in ace_alf_smoke dc_alf_smoke reflact_alf_smoke; do
[ -s "$L/$d/results.jsonl" ] || { echo "ALF3_ABORT $d not run, on "; exit 1; }
    done
    run ace     ace_unseen_s42     "" 134
    run dc      dc_unseen_s42      "" 134
    run reflact reflact_unseen_s42 "" 134
    ;;
  full_ace_dc)
    for d in ace_alf_smoke dc_alf_smoke; do
[ -s "$L/$d/results.jsonl" ] || { echo "ALF3_ABORT $d not run, on "; exit 1; }
    done
    run ace ace_unseen_s42 "" 134
    run dc  dc_unseen_s42  "" 134
    ;;
  full_reflact)
[ -s "$L/reflact_alf_smoke/results.jsonl" ] || { echo "ALF3_ABORT not run, on "; exit 1; }
    run reflact reflact_unseen_s42 "" 134
    ;;
*) echo " usage: bash scripts/run_alf_new_baselines.sh {smoke|full|full_ace_dc|full_reflact}"; exit 1;;
esac

echo "ALF3_${1:-smoke}_DONE  BALANCE_AFTER=$(bal) $(date +%H:%M)"
