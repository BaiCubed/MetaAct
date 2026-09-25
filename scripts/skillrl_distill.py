from __future__ import annotations

import argparse
import json
import os
import sys
import types

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import yaml  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env")

from metaact.baselines.skillrl import (  # noqa: E402
    SkillBank, build_teacher, distill_initial, evolve,
)


def load_records(run_dir: str):
    res = os.path.join(run_dir, "results.jsonl")
    if not os.path.exists(res):
        raise SystemExit(f"no results.jsonl in {run_dir}")
    out = []
    for line in open(res, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        tf = os.path.join(run_dir, "traj", r["id"].replace("/", "_") + ".txt")
        goal, body = "", ""
        if os.path.exists(tf):
            txt = open(tf, encoding="utf-8").read()
            head, _, rest = txt.partition("\n\n")
            for l in head.splitlines():
                if l.startswith("GOAL:"):
                    goal = l[5:].strip()
            body = rest
        out.append({
            "id": r["id"],
            "category": r.get("task_type", "") or "?",
            "success": bool(r["success"]),
            "score": r.get("score", 100.0 if r["success"] else 0.0),
            "steps": r.get("steps", 0),
            "invalid": r.get("invalid_actions", 0),
            "goal": goal,
            "transcript": body,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "alfworld_relay.yaml"))
    ap.add_argument("--bank", required=True, help='See README (--bank)')
    ap.add_argument("--from", dest="src", required=True, help='See README (--from)')
    ap.add_argument("--env", required=True, help='See README (--env)')
    ap.add_argument("--init", action="store_true", help='See README (--init)')
    ap.add_argument("--evolve", action="store_true", help='See README (--evolve)')
    ap.add_argument("--round", type=int, default=1, help='See README (--round)')
    ap.add_argument("--teacher", default="", help='See README (--teacher)')
    args = ap.parse_args()
    if args.init == args.evolve:
        raise SystemExit("--init vs --evolve")

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    src = args.src if os.path.isabs(args.src) else os.path.join(ROOT, args.src)
    records = load_records(src)
    n_ok = sum(r["success"] for r in records)
    print(f"[skillrl] {len(records)} trajectories from {src} "
          f"({n_ok} success / {len(records) - n_ok} failure)")

    bank = SkillBank(args.bank if os.path.isabs(args.bank)
                     else os.path.join(ROOT, args.bank))
    print(f"[skillrl] bank before: {bank.counts()}")

    cost_path = os.path.splitext(bank.path)[0] + "_teacher_cost.jsonl"
    shim = types.SimpleNamespace(log_path=cost_path, run_id="skillrl_teacher")
    kw = {"model": args.teacher} if args.teacher else {}
    teacher = build_teacher(cfg, shim, **kw)
    print(f"[skillrl] teacher = {teacher.inner.model} @ {teacher.inner.base_url}")

    if args.init:
        stats = distill_initial(teacher, bank, args.env, records)
    else:
        stats = evolve(teacher, bank, args.env, records, rnd=args.round)
    print(f"[skillrl] {stats}")
    print(f"[skillrl] bank after: {bank.counts()} -> {bank.path}")
    print(f"[skillrl] categories: {bank.categories()}")

    tot = teacher._totals if hasattr(teacher, "_totals") else {}
    print(f"[skillrl] teacher usage: {tot}")


if __name__ == "__main__":
    main()
