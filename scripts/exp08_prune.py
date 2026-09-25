from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import statistics as st
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metaact.gear.cache import GearCache  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "gsr", os.path.join(ROOT, "scripts", "gear_synth_run.py"))
_gsr = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, ["gear_synth_run.py"]
_spec.loader.exec_module(_gsr)
sys.argv = _argv
collect, verify_offline = _gsr.collect, _gsr.verify_offline


def ev(spec, bucket, dataset, safety_max):
    try:
        ok, rep = verify_offline(spec, bucket["fails"], bucket["oks"], dataset, safety_max)
    except Exception:
        return None, None
    return ok, rep


def greedy_prune(spec, bucket, dataset, safety_max):
    cur = copy.deepcopy(spec)
    while len(cur.get("constraints", [])) > 1:
        best = None
        for i in range(len(cur["constraints"])):
            trial = {**cur, "constraints": [c for j, c in enumerate(cur["constraints"])
                                            if j != i]}
            ok, rep = ev(trial, bucket, dataset, safety_max)
            if ok and (best is None or rep["score"] > best[1]["score"]):
                best = (trial, rep)
        if best is None:
            break
        cur = best[0]
    return cur


def topk(spec, bucket, dataset, safety_max, k):
    scored = []
    for c in spec.get("constraints", []):
        one = {**spec, "constraints": [c]}
        ok, rep = ev(one, bucket, dataset, safety_max)
        scored.append((rep["score"] if rep else -9.0, c))
    scored.sort(key=lambda x: -x[0])
    keep = [c for _, c in scored[:k]]
    return {**spec, "constraints": keep} if keep else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--train_runs", nargs="+", required=True)
    ap.add_argument("--heldout_runs", nargs="+", required=True)
    ap.add_argument("--family", default="")
    ap.add_argument("--safety_max", type=float, default=0.10)
    ap.add_argument("--emit", default="", help='See README (--emit)')
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    train = collect([os.path.join(ROOT, r) for r in args.train_runs],
                    args.dataset, args.family)
    held = collect([os.path.join(ROOT, r) for r in args.heldout_runs],
                   args.dataset, args.family)
    cache = GearCache(os.path.join(ROOT, args.cache))
    rows = [r for r in cache.rows if r.get("status") == "verified"]
    print(f"[prune] {args.cache}: {len(rows)} verified spec")

    emit_variant, emit_path = (args.emit.split(":", 1) if args.emit else ("", ""))
    emitted = []
    per_variant: dict = {}
    detail = []

    for row in rows:
        tt = args.family or row["task_type"]
        if tt not in train:
            continue
        base = row["spec"]
        n0 = len(base.get("constraints", []) or [])
        variants = {"Full Union": base,
                    "Minimal Pruned": greedy_prune(base, train[tt], args.dataset,
                                                   args.safety_max)}
        for k in (1, 3, 5):
            if k <= n0:
                variants[f"Top-{k}"] = topk(base, train[tt], args.dataset,
                                            args.safety_max, k)
        for name, sp in variants.items():
            if sp is None:
                continue
            ok, A = ev(sp, train[tt], args.dataset, args.safety_max)
            if A is None:
                continue
            B = ev(sp, held[tt], args.dataset, args.safety_max)[1] if tt in held else None
            rec = dict(task_type=tt, variant=name, rules=len(sp["constraints"]),
                       cov=A["ep_coverage"], rho=A["wasted_recall"],
                       eff=A["eff_block_rate"], ok=A["ok_block_rate"], J=A["score"],
                       passed=bool(ok),
                       held_cov=B["ep_coverage"] if B else float("nan"),
                       held_ok=B["ok_block_rate"] if B else float("nan"))
            detail.append(rec)
            per_variant.setdefault(name, []).append(rec)
        if emit_variant and emit_variant.lower().startswith("minimal"):
            emitted.append((tt, variants["Minimal Pruned"], row))

    order = ["Full Union", "Minimal Pruned", "Top-1", "Top-3", "Top-5"]
    hdr = (f"{'Variant':16s} {'n_type':>7s} {'rules/':>9s} {' passed the gate ':>7s} {'cov':>7s}"
           f"{'rho':>7s} {'eff':>7s} {'ok':>7s} {'J':>8s} {'held_cov':>9s} {'held_ok':>8s}")
    print("\n" + hdr); print("-" * len(hdr))
    for name in order:
        g = per_variant.get(name)
        if not g:
            continue
        print(f"{name:16s} {len(g):7d} {st.mean(r['rules'] for r in g):9.2f} "
              f"{sum(r['passed'] for r in g)/len(g):7.3f} "
              f"{st.mean(r['cov'] for r in g):7.3f} {st.mean(r['rho'] for r in g):7.3f} "
              f"{st.mean(r['eff'] for r in g):7.3f} {st.mean(r['ok'] for r in g):7.3f} "
              f"{st.mean(r['J'] for r in g):8.3f} "
              f"{st.mean(r['held_cov'] for r in g):9.3f} "
              f"{st.mean(r['held_ok'] for r in g):8.3f}")

    full = {r["task_type"]: r for r in per_variant.get("Full Union", [])}
    mini = {r["task_type"]: r for r in per_variant.get("Minimal Pruned", [])}
    shrunk = [t for t in mini if mini[t]["rules"] < full[t]["rules"]]
    print(f"\n:{sum(full[t]['rules'] for t in mini) - sum(mini[t]['rules'] for t in mini)}"
          f"/ {sum(full[t]['rules'] for t in mini)}"
          f"({len(shrunk)}/{len(mini)} task_type)")
    hurt = [t for t in shrunk if mini[t]["held_cov"] < full[t]["held_cov"] - 1e-9]
    print(f"in held-out coverage:{len(hurt)}"
          + (f" -> {hurt[:6]}" if hurt else ""))
    print("case(5):")
    for t in sorted(full, key=lambda x: -full[x]["rules"])[:5]:
        print(f"{t:44s} {full[t]['rules']} -> {mini[t]['rules']}"
              f"J {full[t]['J']:+.3f} -> {mini[t]['J']:+.3f}  "
              f"held_cov {full[t]['held_cov']:.2f} -> {mini[t]['held_cov']:.2f}")

    out = os.path.join(ROOT, "logs", "analysis", f"exp08_prune_{args.dataset}.json")
    json.dump(detail, open(out, "w"), indent=1)
    print(f"\n per- (task_type, variant) {os.path.relpath(out, ROOT)}")

    if emitted and emit_path:
        p = os.path.join(ROOT, emit_path)
        if os.path.exists(p):
            os.remove(p)
        oc = GearCache(p)
        for tt, sp, row in emitted:
            oc.add(args.dataset, tt, sp, diagnosis=row.get("diagnosis", ""),
                   source=row.get("source", "") + "|pruned", status="verified",
                   extra={"verify": row.get("verify", {}), "pruned_from": row["spec"]})
        print(f"emit cache -> {emit_path}({len(emitted)})")


if __name__ == "__main__":
    main()
