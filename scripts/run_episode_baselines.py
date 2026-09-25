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

from metaact.baselines.embodied import BASELINES  # noqa: E402
from metaact.envs import make_env  # noqa: E402
from metaact.utils.cost_log import TrackedLLM, summarize_cost  # noqa: E402
from metaact.utils.llm import build_llm_from_cfg  # noqa: E402


def load_tasks(path: str):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_done(results_path: str) -> set:
    done = set()
    if os.path.exists(results_path):
        with open(results_path, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def summarize(results_path: str, cost_path: str) -> dict:
    rows = [json.loads(l) for l in open(results_path, encoding="utf-8") if l.strip()]
    n = len(rows)
    if not n:
        return {}
    succ = [r for r in rows if r["success"]]
    by_type: dict = {}
    for r in rows:
        d = by_type.setdefault(r.get("task_type", "unknown"), {"n": 0, "succ": 0})
        d["n"] += 1
        d["succ"] += int(r["success"])
    for d in by_type.values():
        d["sr"] = round(d["succ"] / d["n"], 3)
    cost = summarize_cost(cost_path) if os.path.exists(cost_path) else {}
    return {
        "episodes": n,
        "success_rate": round(len(succ) / n, 3),
        "avg_steps_success": round(sum(r["steps"] for r in succ) / max(1, len(succ)), 1),
        "avg_steps_all": round(sum(r["steps"] for r in rows) / n, 1),
        "invalid_action_rate": round(
            sum(r["invalid_actions"] for r in rows) / max(1, sum(r["steps"] for r in rows)), 3
        ),
        "by_type": by_type,
        "cost": cost,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "alfworld.yaml"))
    ap.add_argument("--baseline", required=True, choices=sorted(BASELINES.keys()))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_turns", type=int, default=50)
    ap.add_argument("--shard", default="",
                    help="Shard 'i/n' (0-based) for parallel runs; shards sharing a run_id append to the same results/cost files")
    ap.add_argument("--rpms_memory", default="",
                    help='RPMS episodic-memory file; empty = memory off (rules-only)')
    ap.add_argument("--rpms_learn", action="store_true",
                    help='RPMS learning phase: run on the seen split and write entries back to memory')
    ap.add_argument("--rpms_no_rules", action="store_true",
                    help='RPMS rules off (baseline / memory-only)')
    ap.add_argument("--skillrl_bank", default="",
                    help='SkillRL SkillBank jsonl; empty = no injection (base-agent rollout for round-0 collection). Read-only during evaluation')
    ap.add_argument("--agentspec_rules", default="",
                    help='AgentSpec rule json (produced by scripts/agentspec_gen_rules.py)')
    ap.add_argument("--ontoguard_kb", default="",
                    help='OntoGuard ontology json (produced by scripts/ontoguard_build.py)')
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    run_dir = os.path.join(ROOT, "logs", "runs", args.run_id)
    os.makedirs(os.path.join(run_dir, "traj"), exist_ok=True)
    results_path = os.path.join(run_dir, "results.jsonl")
    cost_path = os.path.join(run_dir, "cost.jsonl")

    tasks = load_tasks(args.dataset)
    if args.limit:
        tasks = tasks[: args.limit]
    if args.shard:
        si, sn = (int(x) for x in args.shard.split("/"))
        tasks = tasks[si::sn]
        print(f"[{args.run_id}] shard {si}/{sn}: {len(tasks)} episodes in this shard")
    done = load_done(results_path)
    todo = [t for t in tasks if t["id"] not in done]
    print(f"[{args.run_id}] {len(tasks)} episodes, {len(done)} done, {len(todo)} to run")

    llm = TrackedLLM(build_llm_from_cfg(cfg), cost_path, run_id=args.run_id)
    cfg["_run_dir"] = run_dir
    cfg["_rpms_memory"] = args.rpms_memory
    cfg["_rpms_learn"] = args.rpms_learn
    cfg["_rpms_rules"] = not args.rpms_no_rules
    cfg["_skillrl_bank"] = args.skillrl_bank
    cfg["_agentspec_rules"] = args.agentspec_rules
    cfg["_ontoguard_kb"] = args.ontoguard_kb
    runner = BASELINES[args.baseline]

    for i, task in enumerate(todo):
        env = make_env(task, cfg)
        llm.set_context(episode=task["id"])
        try:
            out = runner(task, cfg, llm, env, max_turns=args.max_turns)
        except Exception as e:
            print(f"  !! {task['id']} failed: {type(e).__name__}: {e}")
            env.close()
            continue
        env.close()
        usage = llm.episode_usage(task["id"])
        row = {
            "id": task["id"],
            "task_type": task.get("task_type", ""),
            "success": out["success"],
            "steps": out["steps"],
            "turns": out["turns"],
            "invalid_actions": out["invalid_actions"],
            "env_timeouts": int(getattr(env, "timeouts", 0) or 0),
            "latency_s": out["latency_s"],
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
        }
        env_score = getattr(env, "score", None)
        if env_score is not None:
            row["score"] = round(float(env_score), 1)
        for k in ("reflect_turns", "no_action_turns", "skillrl_retrieved",
                  "as_fires", "as_reflects", "as_skips", "as_stops", "as_pred_errors",
                  "as_rule_fires", "og_checks", "og_blocks", "og_blocks_beh",
                  "og_blocks_env", "og_replans", "og_fail_stop", "og_parse_calls"):
            if k in out:
                row[k] = out[k]
        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        traj_file = os.path.join(run_dir, "traj", task["id"].replace("/", "_") + ".txt")
        with open(traj_file, "w", encoding="utf-8") as f:
            f.write(f"GOAL: {out['goal']}\nSUCCESS: {out['success']}\n\n")
            for act, obs in out["trajectory"]:
                f.write(f"> {act}\n{obs}\n")
        mark = "+" if out["success"] else "-"
        print(
            f"  [{len(done)+i+1}/{len(tasks)}] {mark} {task['id']} "
            f"steps={out['steps']} invalid={out['invalid_actions']} tok={usage['total_tokens']}"
        )

    summary = summarize(results_path, cost_path)
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
