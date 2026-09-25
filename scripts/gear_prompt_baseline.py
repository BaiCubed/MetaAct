from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import yaml  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env")

from metaact.gear.replay import load_episode  # noqa: E402
from metaact.gear.synth import summarize_failure_traces, summarize_success_traces  # noqa: E402
from metaact.utils.cost_log import TrackedLLM  # noqa: E402
from metaact.utils.llm import build_llm_from_cfg  # noqa: E402

SYS = ("You analyze FAILED episodes of one task type in a text environment. Output "
       "transferable lessons that will be injected into the planner's prompt for future "
       "episodes of this task type. Each lesson must be ONE imperative sentence, general "
       "(no instance-specific object ids), and actionable. Output ONLY lines of the form "
       "'LESSON: <sentence>' — nothing else.")


def collect(run_dirs, dataset):
    by: dict = {}
    for rd in run_dirs:
        res = os.path.join(rd, "results.jsonl")
        if not os.path.exists(res):
            continue
        for line in open(res, encoding="utf-8"):
            r = json.loads(line)
            tp = os.path.join(rd, "traj", r["id"].replace("/", "_") + ".nodes.jsonl")
            if not os.path.exists(tp):
                continue
            ep = load_episode(tp)
            b = by.setdefault(r.get("task_type", ""), {"fails": [], "oks": []})
            b["fails" if not r.get("success") else "oks"].append(ep)
    return by


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help='Run directories providing the evidence trajectories (train/dev slices)')
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out_run", required=True, help='See README (--out_run)')
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "alfworld.yaml"))
    ap.add_argument("--max_lessons", type=int, default=3)
    ap.add_argument("--cost_run", default="", help='See README (--cost_run)')
    args = ap.parse_args()

    by = collect(args.runs, args.dataset)
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    run_dir = os.path.join(ROOT, "logs", "runs", args.out_run)
    os.makedirs(run_dir, exist_ok=True)
    cost_dir = os.path.join(ROOT, "logs", "runs", args.cost_run or args.out_run)
    os.makedirs(cost_dir, exist_ok=True)
    tracked = TrackedLLM(build_llm_from_cfg(cfg), os.path.join(cost_dir, "cost_lessons.jsonl"),
                         run_id=args.out_run)

    rows = []
    for tt, v in sorted(by.items()):
        if not v["fails"]:
            continue
        tracked.set_context(episode=tt, step=None, node="prompt_distill")
        user = (
            "TASK TYPE: %s\n\nGOAL TEMPLATES:\n%s\n\nFAILED EXECUTIONS:\n%s\n\n%s\n"
            "Write up to %d lessons that would have prevented these failures."
            % (tt,
               "\n".join("  - " + (e["goal"] or "")[:220] for e in v["fails"][:3]),
               summarize_failure_traces([e["path"] for e in v["fails"]]),
               ("SUCCESSFUL EXECUTIONS (do not discourage these):\n%s\n"
                % summarize_success_traces([e["path"] for e in v["oks"]])) if v["oks"] else "",
               args.max_lessons))
        try:
            r = tracked.chat([{"role": "system", "content": SYS},
                              {"role": "user", "content": user}],
                             temperature=0.2, max_tokens=3000, tag="prompt_distill",
                             thinking=True, reasoning_effort="low")
            text = (r.get("text") or "")
        except Exception as e:
            print(f"  !! {tt}: {type(e).__name__}: {e}")
            continue
        lessons = [ln.split(":", 1)[1].strip()[:240]
                   for ln in text.splitlines() if ln.strip().upper().startswith("LESSON:")]
        lessons = [x for x in lessons if x][: args.max_lessons]
        for x in lessons:
            rows.append({"task_type": tt, "lesson": x, "uses": 0, "wins": 0})
        print(f"[{tt}] {len(lessons)} lesson" + (f"：{lessons[0][:80]}" if lessons else ""))

    path = os.path.join(run_dir, "lessons.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tot = calls = 0
    cp = os.path.join(cost_dir, "cost_lessons.jsonl")
    if os.path.exists(cp):
        for l in open(cp, encoding="utf-8"):
            d = json.loads(l)
            tot += d.get("total_tokens", 0)
            calls += 1
    print(f"[done] {len(rows)} lesson / {len(by)} type -> {path}"
          f"; distillation {calls} x use / {tot:,} tokens")


if __name__ == "__main__":
    main()
