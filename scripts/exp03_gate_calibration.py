from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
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


def fingerprint(spec: dict) -> str:
    return hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def spec_size(spec: dict) -> int:
    return len(spec.get("constraints", []) or [])


def gather(caches, family: str):
    """{fp: {"spec":…, "task_type":…, "origin":…, "round":…, "final_status":…}}"""
    out = {}
    for cp in caches:
        cache = GearCache(cp if os.path.isabs(cp) else os.path.join(ROOT, cp))
        for row in cache.rows:
            tt = family or row.get("task_type", "")
            for h in (row.get("repair_history") or []):
                s = h.get("spec")
                if not s:
                    continue
                fp = fingerprint(s)
                out.setdefault(fp, dict(spec=s, task_type=tt, origin=os.path.basename(cp),
                                        round=h.get("round"), kind="candidate",
                                        final_status=""))
            if row.get("spec"):
                fp = fingerprint(row["spec"])
                rec = out.setdefault(fp, dict(spec=row["spec"], task_type=tt,
                                              origin=os.path.basename(cp),
                                              round=row.get("rounds"), kind="final",
                                              final_status=row.get("status", "")))
                rec["kind"] = "final"
                rec["final_status"] = row.get("status", "")
    return out


def perturb(cands: dict) -> dict:
    extra = {}
    for fp, c in list(cands.items()):
        s = c["spec"]
        cons = s.get("constraints") or []
        if not cons:
            continue
        for tag, mut in (
            ("widen-extract", lambda x: [{**k, "extract": None} for k in x]),
            ("drop-params", lambda x: [{**k, "params": {}} for k in x]),
            ("single-drop", lambda x: x[:1] if len(x) > 1 else None),
        ):
            new_cons = mut(copy.deepcopy(cons))
            if not new_cons:
                continue
            s2 = {**copy.deepcopy(s), "constraints": new_cons}
            f2 = fingerprint(s2)
            if f2 in cands or f2 in extra:
                continue
            extra[f2] = dict(spec=s2, task_type=c["task_type"], origin=f"perturb:{tag}",
                             round=None, kind="perturbed", final_status="")
    return extra


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    if len(x) < 3:
        return float("nan")
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def auprc(scores, labels):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    tp = fp = 0
    npos = sum(labels)
    if npos == 0:
        return float("nan")
    prev_recall, area = 0.0, 0.0
    for i in order:
        if labels[i]:
            tp += 1
        else:
            fp += 1
        recall = tp / npos
        precision = tp / (tp + fp)
        area += precision * (recall - prev_recall)
        prev_recall = recall
    return area


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--train_runs", nargs="+", required=True)
    ap.add_argument("--heldout_runs", nargs="+", required=True)
    ap.add_argument("--family", default="", help='Group all episodes under one task_type key (one family for the whole benchmark; WebShop/TextCraft)')
    ap.add_argument("--safety_max", type=float, default=0.10)
    ap.add_argument("--perturb", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    print(f"[gate-calibration] dataset={args.dataset} caches={len(args.caches)}")
    train = collect([os.path.join(ROOT, r) if not os.path.isabs(r) else r
                     for r in args.train_runs], args.dataset, args.family)
    held = collect([os.path.join(ROOT, r) if not os.path.isabs(r) else r
                    for r in args.heldout_runs], args.dataset, args.family)
    print("train:" + ", ".join(f"{k}({len(v['fails'])}F/{len(v['oks'])}S)"
                                       for k, v in sorted(train.items())[:6])
          + (" …" if len(train) > 6 else ""))
    print("  held-out : " + ", ".join(f"{k}({len(v['fails'])}F/{len(v['oks'])}S)"
                                      for k, v in sorted(held.items())[:6])
          + (" …" if len(held) > 6 else ""))

    cands = gather(args.caches, args.family)
    n_real = len(cands)
    if args.perturb:
        cands.update(perturb(cands))
    print(f"spec: {n_real} (after)"
          + (f"+ {len(cands)-n_real}" if args.perturb else ""))

    rows = []
    n_broken, broken_kinds = [0], {}
    for fp, c in cands.items():
        tt = c["task_type"]
        if tt not in train or tt not in held:
            continue
        try:
            okA, A = verify_offline(c["spec"], train[tt]["fails"], train[tt]["oks"],
                                    args.dataset, args.safety_max)
            okB, B = verify_offline(c["spec"], held[tt]["fails"], held[tt]["oks"],
                                    args.dataset, args.safety_max)
        except Exception as e:
            n_broken[0] += 1
            broken_kinds[c["kind"]] = broken_kinds.get(c["kind"], 0) + 1
            continue
        rows.append(dict(
            fp=fp, task_type=tt, origin=c["origin"], kind=c["kind"],
            round=c.get("round"),
            final_status=c["final_status"], size=spec_size(c["spec"]),
            cov=A["ep_coverage"], rho=A["wasted_recall"],
            eff=A["eff_block_rate"], ok=A["ok_block_rate"], J=A["score"],
            passed=bool(okA),
            held_cov=B["ep_coverage"], held_rho=B["wasted_recall"],
            held_eff=B["eff_block_rate"], held_ok=B["ok_block_rate"], held_J=B["score"],
            harmful=bool(B["ok_block_rate"] > args.safety_max
                         or B["eff_block_rate"] > B["eff_max"]),
            catastrophic=bool(B["ok_block_rate"] > 0.30),
            zero_block=bool(A["blocked_in_failures"] == 0),
        ))
    if not rows:
        print("no in train vs held-out on"); return
    print(f"= {len(rows)}"
          + (f"; has {n_broken[0]} / replay (not type contract, not episodes){broken_kinds}" if n_broken[0] else "") + "\n")

    acc = [r for r in rows if r["passed"]]
    rej = [r for r in rows if not r["passed"]]
    print(f"{' score ':14s} {'n':>4s} {'J(train)':>10s} {'held_ok':>9s} {'held_eff':>9s}"
          f"{'held_cov':>9s} {'harmful':>9s} {'catastrophic':>13s}")
    for lbl, grp in (("accepted", acc), ("rejected", rej),
                     ("  └ perturbed", [r for r in rej if r["kind"] == "perturbed"]),
                     ("all", rows)):
        if not grp:
            continue
        print(f"{lbl:14s} {len(grp):4d} {st.mean(r['J'] for r in grp):10.3f} "
              f"{st.mean(r['held_ok'] for r in grp):9.3f} "
              f"{st.mean(r['held_eff'] for r in grp):9.3f} "
              f"{st.mean(r['held_cov'] for r in grp):9.3f} "
              f"{sum(r['harmful'] for r in grp)/len(grp):9.3f} "
              f"{sum(r['catastrophic'] for r in grp)/len(grp):13.3f}")

    Js = [r["J"] for r in rows]
    print("\n disable (train gate vs held-out, Spearman):")
    for name, key in (("held_J()", "held_J"), ("held_ok(false blocks,)", "held_ok"),
                      ("held_eff(effective-action false blocks)", "held_eff"),
                      ("held_cov(coverage)", "held_cov"), ("held_rho(wasted-step recall)", "held_rho")):
        print(f"  ρ(J, {name:26s}) = {spearman(Js, [r[key] for r in rows]):+.3f}")
    for src in ("cov", "rho", "eff", "ok"):
        print(f"  ρ({src}, held_{src if src in ('cov','rho','eff','ok') else src}) = "
              f"{spearman([r[src] for r in rows], [r['held_'+src] for r in rows]):+.3f}")

    labels = [1 if r["harmful"] else 0 for r in rows]
    neg_J = [-r["J"] for r in rows]
    print(f"\n use offline score held-out harmful(= harmful, n+={sum(labels)}):")
    print(f"  AUROC(−J)        = {auroc(neg_J, labels):.3f}")
    print(f"  AUPRC(−J)        = {auprc(neg_J, labels):.3f}")
    print(f"  AUROC(ok_train)  = {auroc([r['ok'] for r in rows], labels):.3f}")
    print(f"  AUROC(eff_train) = {auroc([r['eff'] for r in rows], labels):.3f}")

    if acc:
        harmful_acc = sum(r["harmful"] for r in acc)
        print(f"\n:")
        print(f"  acceptance rate      = {len(acc)}/{len(rows)} = {len(acc)/len(rows):.3f}")
        print(f"  Safety Precision     = {(len(acc)-harmful_acc)}/{len(acc)} = "
              f"{(len(acc)-harmful_acc)/len(acc):.3f} (accepted held-out non- harmful)")
        print(f"  harmful-guard rate   = {harmful_acc}/{len(acc)} = {harmful_acc/len(acc):.3f}")
        if rej:
            print(f"()rejected in harmful"
                  f"{sum(r['harmful'] for r in rej)}/{len(rej)} = "
                  f"{sum(r['harmful'] for r in rej)/len(rej):.3f}")
        print(f"  catastrophic in accepted = {sum(r['catastrophic'] for r in acc)}")

    out = args.out or os.path.join(ROOT, "logs", "analysis",
                                   f"exp03_gate_{args.dataset}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print(f"\n per- {os.path.relpath(out, ROOT)}({len(rows)})")


if __name__ == "__main__":
    main()
