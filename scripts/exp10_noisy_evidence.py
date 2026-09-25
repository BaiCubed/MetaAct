from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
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

TRAIN = ["logs/runs/sw_synthsrc_a", "logs/runs/sw_synthsrc_b",
         "logs/runs/sw_synthsrc_v2_a", "logs/runs/sw_synthsrc_v2_b"]
HELD = "logs/runs/sw_gear_no_focus"
CACHES = ["logs/gear_cache/sw_synth.jsonl"]


def corrupt(bucket, mode: str, rate: float, rng: random.Random):
    fails = [copy.deepcopy(e) for e in bucket["fails"]]
    oks = [copy.deepcopy(e) for e in bucket["oks"]]
    if mode == "label":
        f2, o2 = [], []
        for e in fails:
            (o2 if rng.random() < rate else f2).append(e)
        for e in oks:
            (f2 if rng.random() < rate else o2).append(e)
        return {"fails": f2, "oks": o2}
    if mode == "trunc":
        for e in fails + oks:
            if rng.random() < rate and len(e.get("rows", [])) > 2:
                e["rows"] = e["rows"][: max(1, len(e["rows"]) // 2)]
        return {"fails": fails, "oks": oks}
    return {"fails": fails, "oks": oks}


def candidates(caches):
    out = {}
    for cp in caches:
        for row in GearCache(os.path.join(ROOT, cp)).rows:
            for h in (row.get("repair_history") or []) + [{"spec": row.get("spec")}]:
                s = h.get("spec")
                if not s:
                    continue
                fp = hashlib.md5(json.dumps(s, sort_keys=True).encode()).hexdigest()[:12]
                out[fp] = (row["task_type"], s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--dataset", default="sciworld")
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    train = collect([os.path.join(ROOT, r) for r in TRAIN], args.dataset, "")
    held = collect([os.path.join(ROOT, HELD)], args.dataset, "")
    cands = candidates(CACHES)
    print(f"[noisy-evidence] {len(cands)} spec, {len(train)} task_type")

    def judge(get_bucket):
        acc = harmful_acc = n = 0
        for fp, (tt, spec) in cands.items():
            if tt not in train or tt not in held:
                continue
            b = get_bucket(tt)
            if not b["fails"]:
                continue
            n += 1
            try:
                ok, _ = verify_offline(spec, b["fails"], b["oks"], args.dataset, 0.10)
                _, B = verify_offline(spec, held[tt]["fails"], held[tt]["oks"],
                                      args.dataset, 0.10)
            except Exception:
                continue
            if ok:
                acc += 1
                harmful_acc += int(B["ok_block_rate"] > 0.10
                                   or B["eff_block_rate"] > B["eff_max"])
        return n, acc, harmful_acc

    rows = []
    n0, a0, h0 = judge(lambda tt: train[tt])
    rows.append(dict(mode="clean", rate=0.0, n=n0, acc=a0, harmful=h0,
                     acc_rate=a0 / n0, harm_rate=h0 / max(a0, 1)))
    print(f"\n{'':16s} {' spec':>11s} {'accepted':>10s} {'accept ':>10s}"
          f"{'accepted in harmful':>20s}")
    print("-" * 74)
    print(f"{'clean(no)':16s} {n0:11d} {a0:10d} {a0/n0:10.3f} {h0/max(a0,1):20.3f}")
    for mode in ("label", "trunc"):
        for rate in (0.10, 0.20, 0.30):
            accs, harms = [], []
            for s in range(args.seeds):
                rng = random.Random(1000 * s + int(rate * 100))
                cache_b = {tt: corrupt(train[tt], mode, rate, rng) for tt in train}
                n, a, h = judge(lambda tt: cache_b[tt])
                accs.append(a / max(n, 1))
                harms.append(h / max(a, 1))
            rec = dict(mode=mode, rate=rate, acc_rate=st.mean(accs),
                       harm_rate=st.mean(harms), n=n0, seeds=args.seeds)
            rows.append(rec)
            print(f"{mode + ' ' + str(int(rate*100)) + '%':16s} {n0:11d} "
                  f"{'':10s} {rec['acc_rate']:10.3f} {rec['harm_rate']:20.3f}")

    out = os.path.join(ROOT, "logs", "analysis", "exp10_noisy_evidence.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print(f"\n {os.path.relpath(out, ROOT)}")
    if args.md:
        print("\n| Evidence noise | accept rate | harmful among accepted |")
        print("|---|---:|---:|")
        for r in rows:
            lab = "clean" if r["mode"] == "clean" else f"{r['mode']} {int(r['rate']*100)}%"
            print(f"| {lab} | {r['acc_rate']:.3f} | {r['harm_rate']:.3f} |")


if __name__ == "__main__":
    main()
