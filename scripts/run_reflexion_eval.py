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

from metaact.baselines.reflexion import run_reflexion  # noqa: E402
from metaact.envs import make_env  # noqa: E402
from metaact.utils.cost_log import TrackedLLM  # noqa: E402
from metaact.utils.llm import build_llm_from_cfg  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "alfworld.yaml"))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--trial1_from", required=True)
    ap.add_argument("--max_trials", type=int, default=3)
    ap.add_argument("--max_turns", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0,
                    help='Only run the first N episodes (0 = all)')
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    run_dir = os.path.join(ROOT, "logs", "runs", args.run_id)
    os.makedirs(os.path.join(run_dir, "traj"), exist_ok=True)
    results_path = os.path.join(run_dir, "results.jsonl")
    cost_path = os.path.join(run_dir, "cost.jsonl")

    tasks = {json.loads(l)["id"]: json.loads(l)
             for l in open(args.dataset, encoding="utf-8") if l.strip()}
    t1_rows = {r["id"]: r for r in
               (json.loads(l) for l in open(
                   os.path.join(args.trial1_from, "results.jsonl"), encoding="utf-8"))}
    done = set()
    if os.path.exists(results_path):
        done = {json.loads(l)["id"] for l in open(results_path, encoding="utf-8")}

    llm = TrackedLLM(build_llm_from_cfg(cfg), cost_path, run_id=args.run_id)

    n_total = len(t1_rows)
    n_run = 0
    for i, (tid, t1) in enumerate(sorted(t1_rows.items())):
        if tid in done:
            continue
        if t1["success"]:
            if args.limit:
                continue
            row = dict(t1)
            row["reused_trial1"] = True
            row["trials_used"] = 1
            with open(results_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            continue
        if args.limit and n_run >= args.limit:
            break
        n_run += 1
        task = tasks[tid]
        traj_file = os.path.join(args.trial1_from, "traj",
                                 tid.replace("/", "_") + ".txt")
        trial1_traj = ""
        if os.path.exists(traj_file):
            trial1_traj = open(traj_file, encoding="utf-8").read()[-8000:]
        task = dict(task, trial1_traj=trial1_traj)
        env = make_env(task, cfg)
        llm.set_context(episode=tid)
        try:
            out = run_reflexion(task, cfg, llm, env, max_turns=args.max_turns,
                                max_trials=args.max_trials, skip_first_trial=True)
        except Exception as e:
            print(f"  !! {tid} failed: {type(e).__name__}: {e}")
            env.close()
            continue
        env.close()
        usage = llm.episode_usage(tid)
        row = {
            "id": tid,
            "task_type": task.get("task_type", ""),
            "success": out["success"],
            "steps": t1["steps"] + out["steps"],
            "turns": t1["turns"] + out["turns"],
            "invalid_actions": t1["invalid_actions"] + out["invalid_actions"],
            "env_timeouts": (int(t1.get("env_timeouts", 0) or 0)
                             + int(getattr(env, "timeouts", 0) or 0)),
            "latency_s": out["latency_s"],
            "prompt_tokens": t1["prompt_tokens"] + usage["prompt_tokens"],
            "completion_tokens": t1["completion_tokens"] + usage["completion_tokens"],
            "total_tokens": t1["total_tokens"] + usage["total_tokens"],
            "reused_trial1": True,
            "trials_used": out.get("trials_used", args.max_trials),
        }
        if "score" in t1:
            row["score"] = round(max(float(t1.get("score", 0.0)),
                                     float(out.get("best_score", 0.0))), 1)
        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        tf = os.path.join(run_dir, "traj", tid.replace("/", "_") + ".txt")
        with open(tf, "w", encoding="utf-8") as f:
            f.write(f"GOAL: {out['goal']}\nSUCCESS: {out['success']}\n\n")
            for act, obs in out["trajectory"]:
                f.write(f"> {act}\n{obs}\n")
        mark = "+" if out["success"] else "-"
        print(f"  [{i+1}/{n_total}] {mark} {tid} retry_steps={out['steps']} "
              f"tok={usage['total_tokens']}")

    if not os.path.exists(results_path):
        print("[reflexion] no (episodes?) - not summary.json")
        return
    rows = [json.loads(l) for l in open(results_path, encoding="utf-8") if l.strip()]
    n = len(rows)
    if not n:
        print("[reflexion] results.jsonl = - not summary.json")
        return
    summary = {
        "episodes": n,
        "success_rate": round(sum(r["success"] for r in rows) / n, 3),
        "avg_steps_all": round(sum(r["steps"] for r in rows) / n, 1),
        "avg_tokens": round(sum(r["total_tokens"] for r in rows) / n, 1),
        "invalid_action_rate": round(
            sum(r.get("invalid_actions", 0) for r in rows)
            / max(1, sum(r["steps"] for r in rows)), 3),
        "env_timeouts": sum(r.get("env_timeouts", 0) for r in rows),
    }
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
