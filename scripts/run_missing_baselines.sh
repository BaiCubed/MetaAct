#!/bin/bash
#   1) Reflexion(<=3 trials) x TextCraft   (all_benchmarks_table.py:102)
#   2) ReflAct               x WebShop     (all_benchmarks_table.py:85)
#
#
#
#
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
set -a; [ -f .env ] && source .env; set +a
PY=${PY:-python}
TC_CFG=configs/textcraft.yaml
WS_CFG=configs/alfworld.yaml
TC_DS=data/datasets/textcraft_test60.jsonl
WS_DS=data/datasets/webshop_test100.jsonl
TC_T1=logs/runs/tc_react_test60
L=logs/runs

bal() {
  curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
    https://api.deepseek.com/user/balance | grep -o '"total_balance":"[0-9.]*"' | grep -o '[0-9.]*'
}

b0=$(bal)
echo "BALANCE_BEFORE = $b0 CNY $(date +%H:%M)"
if [ -z "$b0" ] || [ "$(echo "$b0 < 30" | bc)" = "1" ]; then
echo "MB_ABORT insufficient balance ($b0) - variant ¥110-150, not enable run "; exit 1
fi
[ -d "$TC_T1" ] || { echo "MB_ABORT not trial-1 $TC_T1"; exit 1; }

# ---- A. Reflexion x TextCraft ------------------------------------------------
tc_reflexion() {
  local rid="$1" lim="$2" tot="$3"
echo "START $rid (reflexion/textcraft) $(date +%H:%M) balance =$(bal)"
  $PY scripts/run_reflexion_eval.py --config $TC_CFG --dataset $TC_DS \
      --run_id "$rid" --trial1_from $TC_T1 --max_trials 3 --max_turns 50 \
      ${lim:+--limit $lim} >> "$L/$rid.out" 2>&1
  local n; n=$(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)
  echo "DONE $rid = $n/$tot $(date +%H:%M)"
  $PY - "$rid" <<'EOF'
import json, os, sys, collections
rid = sys.argv[1]; d = os.path.join("logs/runs", rid)
p = os.path.join(d, "results.jsonl")
if not os.path.exists(p):
print(" WARNING: no results.jsonl - episodes run "); raise SystemExit
rows = [json.loads(l) for l in open(p) if l.strip()]
print(" trials_used score =", dict(collections.Counter(r.get("trials_used") for r in rows)))
print(" invalid/ episodes = %.1f env_timeouts = %d tok/ episodes = %.1fk" % (
    sum(r.get("invalid_actions", 0) for r in rows) / max(1, len(rows)),
    sum(r.get("env_timeouts", 0) for r in rows),
    sum(r.get("total_tokens", 0) for r in rows) / max(1, len(rows)) / 1000))
if all(r.get("trials_used", 1) == 1 for r in rows):
print(" WARNING: no episodes run trial 2 - ReAct, run ")
import re
ALF = re.compile(r"^(go to |take .+ from |put .+ (in|on) |open |close |toggle |"
                 r"heat .+ with |cool .+ with |clean .+ with |examine )")
td = os.path.join(d, "traj")
bad = 0
for f in (os.listdir(td) if os.path.isdir(td) else []):
    for line in open(os.path.join(td, f), encoding="utf-8"):
        if line.startswith("> ") and ALF.match(line[2:].strip().lower()):
            bad += 1
print(" WARNING: ALFWorld actions =", bad, " (is 0; non- 0 =)")
EOF
}

# ---- B. ReflAct x WebShop ----------------------------------------------------
ws_reflact() {
  local rid="$1" lim="$2" tot="$3"
echo "START $rid (reflact/webshop) $(date +%H:%M) balance =$(bal)"
  $PY scripts/run_episode_baselines.py --config $WS_CFG --baseline reflact \
      --dataset $WS_DS --run_id "$rid" ${lim:+--limit $lim} >> "$L/$rid.out" 2>&1
  local n; n=$(wc -l < "$L/$rid/results.jsonl" 2>/dev/null || echo 0)
  echo "DONE $rid = $n/$tot $(date +%H:%M)"
  local turns refl think inval
  turns=$(grep -rh "^> "        "$L/$rid/traj" 2>/dev/null | wc -l)
  refl=$(grep -rhi "^> reflect:" "$L/$rid/traj" 2>/dev/null | wc -l)
  think=$(grep -rhi "^> think:"  "$L/$rid/traj" 2>/dev/null | wc -l)
  inval=$(grep -rh "^Invalid action\." "$L/$rid/traj" 2>/dev/null | wc -l)
echo " round x =$turns reflect=$refl (SW/TC on is 47-49%, is)"
echo " WARNING: think: round = $think(is 0; non- 0 note WS in ReAct)"
echo " Invalid action. = $inval (WS invalid_actions is,)"
  $PY - "$rid" <<'EOF'
import json, os, sys
rid = sys.argv[1]; p = os.path.join("logs/runs", rid, "results.jsonl")
if not os.path.exists(p):
print(" WARNING: no results.jsonl - episodes run "); raise SystemExit
rows = [json.loads(l) for l in open(p) if l.strip()]
n = len(rows)
print(" SR=%.3f score=%.1f =%.1f round =%.1f tok/ episodes =%.1fk" % (
    sum(bool(r["success"]) for r in rows) / max(1, n),
    sum(r.get("score", 0.0) for r in rows) / max(1, n),
    sum(r["steps"] for r in rows) / max(1, n),
    sum(r["turns"] for r in rows) / max(1, n),
    sum(r["total_tokens"] for r in rows) / max(1, n) / 1000))
if sum(r["steps"] for r in rows) / max(1, n) < 3:
print(" WARNING: <3: probably is round 15, ")
EOF
}

case "${1:-smoke}" in
  smoke) tc_reflexion tc_reflexion_smoke 2 2
         ws_reflact   ws_reflact_smoke   2 2 ;;
  full)  tc_reflexion tc_reflexion_test60 "" 60
         ws_reflact   ws_reflact_test100  "" 100 ;;
  tc)    tc_reflexion tc_reflexion_test60 "" 60 ;;
  ws)    ws_reflact   ws_reflact_test100  "" 100 ;;
  tc_smoke) tc_reflexion tc_reflexion_smoke 2 2 ;;
  ws_smoke) ws_reflact   ws_reflact_smoke   2 2 ;;
esac
echo "MISSING_BASELINES_${1:-smoke}_DONE $(date +%H:%M) BALANCE_AFTER = $(bal) CNY (BEFORE=$b0)"
