#!/bin/bash
#
#
#
#
#
#
set -u
cd "$(dirname "$0")/.." || exit 1
export TMPDIR=${TMPDIR:-/tmp}
set -a; [ -f .env ] && source .env; set +a
PY=${PY:-python}
CFG=configs/alfworld.yaml
L=logs/runs
M=logs/rpms_mem
MEM=$M/alf.jsonl
SEEN=data/datasets/alfworld_seen.jsonl
UNSEEN=data/datasets/alfworld_unseen.jsonl
MODE="${1:-all}"
mkdir -p "$M" "$L"

balance() {
  curl -s -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
    https://api.deepseek.com/user/balance \
    | grep -o '"total_balance":"[-0-9.]*"' | grep -o '[-0-9.]*'
}

bal=$(balance)
echo "BALANCE_BEFORE = ${bal:- read failed } CNY $(date +%H:%M)"
if [ -z "$bal" ]; then echo "ALF_RPMS_ABORT balance "; exit 1; fi
if [ "$(echo "$bal < 35" | bc)" = "1" ]; then
echo "ALF_RPMS_ABORT insufficient balance ($bal < 35, ¥26)"; exit 1
fi

$PY - "$SEEN" "$UNSEEN" <<'EOF' || { echo "ALF_RPMS_ABORT shard "; exit 1; }
import json, sys
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
s, u = load(sys.argv[1]), load(sys.argv[2])
assert len(s) == 140, f"seen = 140 episodes, = {len(s)}"
assert len(u) == 134, f"unseen = 134 episodes, = {len(u)}"
for k in ("id", "game_file"):
    ov = {t[k] for t in s} & {t[k] for t in u}
assert not ov, f"seen/unseen in {k} on {len(ov)}:{sorted(ov)[:3]}"
print(f" [ gate 2] shard OK:learn {len(s)} episodes / eval {len(u)} episodes, id vs game_file ")
EOF

mem_stat() {
  $PY - "$MEM" <<'EOF'
import json, sys, collections
try:
    rows = [json.loads(l) for l in open(sys.argv[1])]
print(" memory =", len(rows), " score:", dict(collections.Counter(r["kind"] for r in rows)))
except Exception as e:
print(" (read memory failed:", e, ")")
EOF
}

run_stat() {  # $1=run_id
  $PY - "$L/$1/summary.json" <<'EOF'
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    print("  SR=%s  invalid_rate=%s  steps=%s  tok/ep=%s"
          % (s.get("success_rate"), s.get("invalid_action_rate"),
             s.get("avg_steps_all"), (s.get("cost") or {}).get("tokens_per_episode")))
    print("  by_type:", {k: v["sr"] for k, v in (s.get("by_type") or {}).items()})
except Exception as e:
print(" (read summary failed:", e, ")")
EOF
}

# ---------------------------------------------------------------- learning
do_learn() {
  echo "START learn rpms_alf_learn (140 seen, Rules-only) $(date +%H:%M)"
  $PY scripts/run_episode_baselines.py --config $CFG --baseline rpms \
      --dataset "$SEEN" --run_id rpms_alf_learn \
      --rpms_memory "$MEM" --rpms_learn >> "$L/rpms_alf_learn.out" 2>&1
  echo "DONE learn = $(wc -l < "$L/rpms_alf_learn/results.jsonl" 2>/dev/null || echo 0)/140 $(date +%H:%M)"
  mem_stat
echo " (round-1 is 233:success 64 / failure 157 / schema 12)"
$PY - "$MEM" <<'EOF' || { echo "ALF_RPMS_ABORT memory, under run "; exit 1; }
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
c = collections.Counter(r["kind"] for r in rows)
assert len(rows) >= 20, f"memory only {len(rows)},, on "
assert c["FAILURE"] > 0, " FAILURE (_ALF_VERB_PAT / _INVALID_PAT)"
assert c["SUCCESS"] > 0, " SUCCESS (run_rpms in ALFWorld score)"
print(" [ gate 3] memory OK")
EOF
}

do_smoke() {
echo "START smoke rpms_alf_smoke8 (unseen before 8 episodes, frozen memory) $(date +%H:%M)"
  $PY scripts/run_episode_baselines.py --config $CFG --baseline rpms \
      --dataset "$UNSEEN" --run_id rpms_alf_smoke8 --limit 8 \
      --rpms_memory "$MEM" >> "$L/rpms_alf_smoke8.out" 2>&1
  echo "DONE smoke = $(wc -l < "$L/rpms_alf_smoke8/results.jsonl" 2>/dev/null || echo 0)/8 $(date +%H:%M)"
  run_stat rpms_alf_smoke8
echo " WARNING: (/ memory / invalid), ** not **. "
}

do_full() {
echo "START eval rpms_alf_unseen (134 unseen, memory frozen) $(date +%H:%M)"
  $PY scripts/run_episode_baselines.py --config $CFG --baseline rpms \
      --dataset "$UNSEEN" --run_id rpms_alf_unseen \
      --rpms_memory "$MEM" >> "$L/rpms_alf_unseen.out" 2>&1
  n=$(wc -l < "$L/rpms_alf_unseen/results.jsonl" 2>/dev/null || echo 0)
  echo "DONE eval = $n/134 $(date +%H:%M)"
  run_stat rpms_alf_unseen
[ "$n" = "134" ] || echo " WARNING: incomplete 134, ** not **; run run_id run. "
}

case "$MODE" in
  learn) do_learn ;;
  smoke) do_smoke ;;
  full)  do_full ;;
  all)   do_learn && do_smoke && do_full ;;
*) echo " usage: bash scripts/run_alf_rpms.sh {learn|smoke|full|all}"; exit 1;;
esac

echo "ALF_RPMS_${MODE}_DONE balance =$(balance) $(date +%H:%M)"
