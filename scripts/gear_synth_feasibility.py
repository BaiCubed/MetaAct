from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metaact.gear.cache import GearCache  # noqa: E402
from metaact.gear.primitives import Gate, compile_spec  # noqa: E402
from metaact.gear.replay import compare, load_episode  # noqa: E402
from metaact.graph_ops import episode as EP  # noqa: E402


def oracle_guard_for(dataset: str):
    if dataset in ("sciworld", "scienceworld"):
        def g(action, goal, memory, admissible=None):
            msg = EP.focus_guard(action, goal, memory)
            if msg:
                return Gate("block", msg)
            hist = memory.get("_gear_history", [])
            if len(hist) >= 2 and action == hist[-1][0] and hist[-1][1] == hist[-2][1]:
                return Gate("block", "repeat of previous no-op action")
            return Gate()
        return g

    if dataset == "webshop":
        import re
        nav = {"back to search", "< prev", "next >", "buy now", "description",
               "features", "reviews"}

        def g(action, goal, memory, admissible=None):
            a = (action or "").strip()
            hist = memory.get("_gear_history", [])
            if len(hist) >= 2 and a == hist[-1][0] and hist[-1][1] == hist[-2][1]:
                return Gate("block", "repeat of previous no-op action")
            m = re.match(r"click\[(.+)\]", a, re.IGNORECASE)
            if m:
                btn = m.group(1).strip().lower()
                is_nav = btn in nav or re.fullmatch(r"[a-z0-9]{10}", btn)
                if not is_nav and btn in memory.get("_gear_done_actions", []):
                    return Gate("block", f"option '{btn}' already selected")
            return Gate()
        return g
    raise SystemExit(f"no {dataset} hand-written oracle guard")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dataset", required=True, choices=["sciworld", "webshop"])
    ap.add_argument("--runs", nargs="+", required=True, help='Run directories providing the evidence trajectories (train/dev slices)')
    ap.add_argument("--require_verified", action="store_true",
                    help='See README (--require_verified)')
    ap.add_argument("--out", default="", help='See README (--out)')
    args = ap.parse_args()

    cache = GearCache(args.cache)
    oracle = oracle_guard_for(args.dataset)
    agg = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0, "eps": 0})
    details = []

    for rd in args.runs:
        res = os.path.join(rd, "results.jsonl")
        if not os.path.exists(res):
            print(f"!! {rd} no results.jsonl, skip")
            continue
        for line in open(res, encoding="utf-8"):
            r = json.loads(line)
            tt = r.get("task_type", "")
            spec = cache.spec_for(args.dataset, tt, require_verified=args.require_verified)
            if spec is None:
                continue
            tp_path = os.path.join(rd, "traj", r["id"].replace("/", "_") + ".nodes.jsonl")
            if not os.path.exists(tp_path):
                continue
            ep = load_episode(tp_path)
            cmp_ = compare(compile_spec(spec), oracle, ep, args.dataset)
            for k in ("tp", "fp", "fn", "tn", "n"):
                agg[tt][k] += cmp_[k]
            agg[tt]["eps"] += 1
            details.append({"run": os.path.basename(rd), "task_type": tt, **{
                k: cmp_[k] for k in ("id", "n", "tp", "fp", "fn", "tn")},
                "synth_only": [b["action"] for b in cmp_["synth_blocks"]
                               if b["action"] not in [o["action"] for o in cmp_["oracle_blocks"]]][:5],
                "oracle_only": [o["action"] for o in cmp_["oracle_blocks"]
                                if o["action"] not in [b["action"] for b in cmp_["synth_blocks"]]][:5]})

    T = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0, "eps": 0}
    print(f"{'task_type':<48} {'eps':>4} {'act':>5} {'TP':>4} {'FP':>4} {'FN':>4} "
          f"{'P':>6} {'R':>6}")
    for tt in sorted(agg):
        a = agg[tt]
        for k in T:
            T[k] += a[k]
        p = a["tp"] / max(a["tp"] + a["fp"], 1)
        rc = a["tp"] / max(a["tp"] + a["fn"], 1)
        print(f"{tt:<48} {a['eps']:>4} {a['n']:>5} {a['tp']:>4} {a['fp']:>4} {a['fn']:>4} "
              f"{p:>6.2f} {rc:>6.2f}")
    P = T["tp"] / max(T["tp"] + T["fp"], 1)
    R = T["tp"] / max(T["tp"] + T["fn"], 1)
    F1 = 2 * P * R / max(P + R, 1e-9)
    print(f"\n[TOTAL] eps={T['eps']} actions={T['n']} TP={T['tp']} FP={T['fp']} "
          f"FN={T['fn']} | precision={P:.3f} recall={R:.3f} F1={F1:.3f}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"per_type": dict(agg), "total": T, "precision": P,
                       "recall": R, "f1": F1, "details": details}, f,
                      ensure_ascii=False, indent=2)
        print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
