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


def arm_episodes(run_ids, guard_for, dataset: str) -> dict:
    out: dict = {}
    for rid in ([run_ids] if isinstance(run_ids, str) else run_ids):
        run_dir = os.path.join(ROOT, "logs", "runs", rid)
        res = os.path.join(run_dir, "results.jsonl")
        if not os.path.exists(res):
            continue
        for line in open(res, encoding="utf-8"):
            r = json.loads(line)
            tp = r.get("task_type", "")
            guard = guard_for(tp)
            if guard is None:
                continue
            traj = os.path.join(run_dir, "traj", r["id"].replace("/", "_") + ".nodes.jsonl")
            if not os.path.exists(traj):
                continue
            rows = replay(guard, load_episode(traj), dataset)
            out[r["id"]] = {"act": len(rows),
                            "block": sum(1 for x in rows if x["blocked"]),
                            "task_type": tp}
    return out


def summarize(eps: dict, ids) -> dict:
    sel = [eps[i] for i in ids if i in eps]
    if not sel:
        return {}
    n_ep = len(sel)
    n_act = sum(e["act"] for e in sel)
    n_block = sum(e["block"] for e in sel)
    return {"episodes": n_ep, "actions": n_act, "violations": n_block,
            "viol_per_ep": n_block / n_ep,
            "viol_rate": n_block / n_act if n_act else 0.0,
            "ep_with_viol_frac": sum(1 for e in sel if e["block"] > 0) / n_ep}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", required=True, help='GearCache path')
    ap.add_argument("--arms", nargs="+", required=True,
                    help="label=run_id pairs (join half runs with '+')")
    ap.add_argument("--only", nargs="*", default=None, metavar="PRIMITIVE",
                    help='Restrict the evaluator to these primitives (primitive isolation); required on SciWorld, where only the hand-written focus guard was replaced')
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    cache = GearCache(os.path.join(ROOT, args.cache) if not os.path.isabs(args.cache)
                      else args.cache)
    specs = {}
    for row in cache.rows:
        if row.get("status") == "verified":
            specs[row.get("task_type", "")] = row["spec"]
    if not specs:
        print("cache in no verified spec"); return
    if args.only:
        keep = set(args.only)
        filtered = {}
        for tt, s in specs.items():
            cons = [c for c in s.get("constraints", []) if c.get("primitive") in keep]
            if cons:
                filtered[tt] = {**s, "constraints": cons}
        dropped = len(specs) - len(filtered)
        specs = filtered
        print(f"primitives: use {sorted(keep)}"
              + (f"; {dropped} task_type no disable" if dropped else ""))
        if not specs:
            print("after no"); return

    print(f"guard:{len(specs)} spec"
          f"（{', '.join(sorted(specs)[:5])}{' …' if len(specs) > 5 else ''}）\n")

    compiled = {tt: compile_spec(s) for tt, s in specs.items()}
    guard_for = compiled.get

    loaded = []
    for a in args.arms:
        label, _, spec_runs = a.partition("=")
        eps = arm_episodes(spec_runs.split("+"), guard_for, args.dataset)
        if not eps:
            print(f"WARNING: {label}: {spec_runs} no use trajectories"); continue
        loaded.append((label, eps))

    common = None
    for _, eps in loaded:
        common = set(eps) if common is None else (common & set(eps))
    if not common:
        print("no episode, no paired"); return
    raw = [len(e) for _, e in loaded]
    print(f"paired episode = {len(common)}"
          + (f"(variant {raw}, episodes)" if len(set(raw)) > 1 else "") + "\n")

    rows = []
    for label, eps in loaded:
        st = summarize(eps, common)
        st["label"] = label
        rows.append(st)

    print(f"{' variant ':<16}{' episodes ':>5}{' actions ':>7}{' violations ':>7}{' violations / episodes ':>9}"
          f"{' violation rate ':>9}{' violations episodes ':>13}")
    for st in rows:
        print(f"{st['label']:<16}{st['episodes']:>5}{st['actions']:>7}{st['violations']:>7}"
              f"{st['viol_per_ep']:>9.2f}{st['viol_rate']:>9.3f}"
              f"{st['ep_with_viol_frac']:>13.3f}")

    base = next((r for r in rows if r["label"].startswith("w/o")), None)
    if base:
        print("\n w/o (= violations):")
        print(f"{' variant ':<16}{' episodes ()':>14}{' actions ':>12}")
        for st in rows:
            if st is base:
                continue
            de = (st["ep_with_viol_frac"] / base["ep_with_viol_frac"] - 1
                  if base["ep_with_viol_frac"] else float("nan"))
            da = (st["viol_rate"] / base["viol_rate"] - 1
                  if base["viol_rate"] else float("nan"))
            print(f"  {st['label']:<14}{de:>13.1%}{da:>12.1%}")

    print("""
WARNING: note:** is " violations episodes "(episodes), not is per- actions violation rate. **
 per- actions score ****:SciWorld w/o variant focus 
 (20 episodes 220 actions), variant (625), score not; 
 variant " violations " is, not is guard. 
 WebShop no (15 on, variant actions 579–744), use. """)

    if args.md:
        print("\n| variant | episodes | actions | violations | violations / episodes | violation rate |")
        print("|---|---|---|---|---|---|")
        for st in rows:
            print(f"| {st['label']} | {st['episodes']} | {st['actions']} | "
                  f"{st['violations']} | {st['viol_per_ep']:.2f} | {st['viol_rate']:.3f} |")


if __name__ == "__main__":
    main()
