from __future__ import annotations

import argparse
import json
import os
import random
import statistics as st
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metaact.gear.cache import GearCache  # noqa: E402
from metaact.gear.primitives import compile_spec  # noqa: E402
from metaact.gear.replay import load_episode, replay  # noqa: E402

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "gsr", os.path.join(ROOT, "scripts", "gear_synth_run.py"))
_gsr = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, ["gear_synth_run.py"]
_spec.loader.exec_module(_gsr)
sys.argv = _argv
collect = _gsr.collect

HELD = "logs/runs/sw_gear_no_focus"


def prims_of(spec):
    return {c.get("primitive") for c in spec.get("constraints", [])}


def union(a, b):
    return {**a, "constraints": (a.get("constraints", []) or [])
            + (b.get("constraints", []) or [])}


def evaluate(spec, eps, dataset):
    n_act = n_blk = 0
    per_ep = []
    for ep in eps:
        try:
            rr = replay(compile_spec(spec), ep, dataset)
        except Exception:
            return None
        if not rr:
            continue
        b = sum(1 for x in rr if x["blocked"])
        n_act += len(rr); n_blk += b
        per_ep.append(b / len(rr))
    if not n_act:
        return dict(block=0.0, dead=0.0, n_ep=len(per_ep))
    return dict(block=n_blk / n_act,
                dead=sum(1 for v in per_ep if v > 0.5) / max(len(per_ep), 1),
                n_ep=len(per_ep))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="logs/gear_cache/sw_synth.jsonl")
    ap.add_argument("--dataset", default="sciworld")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    c = GearCache(os.path.join(ROOT, args.cache))
    specs = {r["task_type"]: r["spec"] for r in c.rows if r.get("status") == "verified"}
    held = collect([os.path.join(ROOT, HELD)], args.dataset, "")
    tgts = [t for t in specs if t in held and (held[t]["fails"] or held[t]["oks"])]
    print(f"[conflict] {len(specs)} verified spec, {len(tgts)} type")

    rng = random.Random(42)
    rows = []
    for k in (0, 1, 2, 4, 8):
        for kind in (("self-only",) if k == 0 else ("compatible", "overlapping")):
            got = []
            fails = 0
            for _ in range(args.samples if k else len(tgts)):
                t = rng.choice(tgts)
                pool = [o for o in specs if o != t]
                if kind == "overlapping":
                    pool = [o for o in pool if prims_of(specs[o]) & prims_of(specs[t])]
                if k and len(pool) < k:
                    continue
                merged = specs[t]
                for o in rng.sample(pool, k) if k else []:
                    merged = union(merged, specs[o])
                eps = held[t]["fails"] + held[t]["oks"]
                r = evaluate(merged, eps, args.dataset)
                if r is None:
                    fails += 1
                    continue
                r["rules"] = len(merged.get("constraints", []))
                got.append(r)
            if not got:
                continue
            rec = dict(k=k, kind=kind, n=len(got),
                       rules=st.mean(g["rules"] for g in got),
                       block=st.mean(g["block"] for g in got),
                       dead=st.mean(g["dead"] for g in got),
                       compile_fail=fails / max(len(got) + fails, 1))
            rows.append(rec)

    print(f"\n{' count ':>8s} {'':12s} {'':>5s} {'':>7s}"
          f"{' failed ':>11s} {' blocks ':>9s} {' not episodes ':>15s}")
    print("-" * 78)
    for r in rows:
        print(f"{r['k']:8d} {r['kind']:12s} {r['n']:5d} {r['rules']:7.1f} "
              f"{r['compile_fail']:11.3f} {r['block']:9.4f} {r['dead']:15.3f}")

    out = os.path.join(ROOT, "logs", "analysis", "exp11_conflict.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print(f"\n {os.path.relpath(out, ROOT)}")
    if args.md:
        print("\n| Unioned specs | composition | rules | compile fail | block rate | near dead-end |")
        print("|---:|---|---:|---:|---:|---:|")
        for r in rows:
            print(f"| {r['k']} | {r['kind']} | {r['rules']:.1f} | {r['compile_fail']:.3f} | "
                  f"{r['block']:.4f} | {r['dead']:.3f} |")


if __name__ == "__main__":
    main()
