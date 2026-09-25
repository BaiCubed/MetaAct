from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metaact.gear.cache import GearCache  # noqa: E402
from metaact.gear.primitives import compile_spec  # noqa: E402
from metaact.gear.replay import load_episode, replay  # noqa: E402

BAR = "█"


def arm_timing(run_ids, guard_for, dataset: str) -> dict:
    out: dict = {}
    for rid in run_ids:
        run_dir = os.path.join(ROOT, "logs", "runs", rid)
        res = os.path.join(run_dir, "results.jsonl")
        if not os.path.exists(res):
            continue
        for line in open(res, encoding="utf-8"):
            r = json.loads(line)
            guard = guard_for(r.get("task_type", ""))
            if guard is None:
                continue
            traj = os.path.join(run_dir, "traj", r["id"].replace("/", "_") + ".nodes.jsonl")
            if not os.path.exists(traj):
                continue
            rows = replay(guard, load_episode(traj), dataset)
            viol = [i for i, x in enumerate(rows) if x["blocked"]]
            out[r["id"]] = {"first": viol[0] if viol else None,
                            "steps": viol, "len": len(rows)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--arms", nargs="+", required=True, help="label=run_id pairs (join half runs with '+')")
    ap.add_argument("--only", nargs="*", default=None,
                    help='See README (--only)')
    ap.add_argument("--bins", type=int, default=5, help='See README (--bins)')
    args = ap.parse_args()

    cache = GearCache(args.cache if os.path.isabs(args.cache)
                      else os.path.join(ROOT, args.cache))
    specs = {r["task_type"]: r["spec"] for r in cache.rows if r.get("status") == "verified"}
    if args.only:
        keep = set(args.only)
        specs = {tt: {**s, "constraints": c}
                 for tt, s in specs.items()
                 if (c := [x for x in s.get("constraints", []) if x.get("primitive") in keep])}
        print(f"primitives:{sorted(keep)}")
    if not specs:
        print("no use spec"); return
    guard_for = {tt: compile_spec(s) for tt, s in specs.items()}.get

    loaded = []
    for a in args.arms:
        label, _, runs = a.partition("=")
        t = arm_timing(runs.split("+"), guard_for, args.dataset)
        if t:
            loaded.append((label, t))
    common = None
    for _, t in loaded:
        common = set(t) if common is None else (common & set(t))
    print(f"paired episode = {len(common)}\n")

    print(f"{' variant ':<16}{' x violations (in)':>16}{' violations ':>16}{' violations score (score)':>28}")
    for label, t in loaded:
        sel = [t[i] for i in sorted(common)]
        firsts = [e["first"] for e in sel if e["first"] is not None]
        if not firsts:
            print(f"{label:<16}{' - violations - ':>18}")
            continue
        med = sorted(firsts)[len(firsts) // 2]
        rel = [e["first"] / max(e["len"] - 1, 1) for e in sel if e["first"] is not None]
        med_rel = sorted(rel)[len(rel) // 2]
        bins = [0] * args.bins
        for e in sel:
            for s in e["steps"]:
                b = min(int(s / max(e["len"], 1) * args.bins), args.bins - 1)
                bins[b] += 1
        tot = sum(bins) or 1
        spark = " ".join(f"{100*b//tot:>2}%" for b in bins)
        print(f"{label:<16}{med:>16}{med_rel:>16.2f}   {spark}")

    print(f"\n score: episodes {args.bins},"
          f"= violations violations score (enable ->)")


if __name__ == "__main__":
    main()
