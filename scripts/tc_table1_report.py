import argparse
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ARMS = [
    ("act-only",       "tc_act_test60"),
    ("ReAct",          "tc_react_test60"),
    ("SC-ReAct",       "tc_reactsc_test60"),
    ("AdaPlanner",     "tc_adaplanner_test60"),
    ("AutoGen",        "tc_autogen_test60"),
    ("MetaGPT-SOP",    "tc_metagpt_test60"),
    ("ReflAct",        "tc_reflact_test60"),
    ("ACE (ICLR'26)",  "tc_ace_test60"),
    ("DC (EACL'26)",   "tc_dc_test60"),
    ("RPMS (2026)",    "tc_rpms_test60"),
    ("MetaAct-oracle", "tc_oracle_test60"),
    ("MetaAct-synth",  "tc_synth_test60"),
]


def load(rid):
    out = {}
    for r in rid.split("+"):
        p = os.path.join(ROOT, "logs", "runs", r, "results.jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            j = json.loads(line)
            out[j["id"]] = j
    return out


def agg(x):
    n = len(x)
    steps = sum(v.get("steps", 0) for v in x.values())
    inval = sum(v.get("invalid_actions", 0) for v in x.values())
    return dict(
        n=n,
        sr=sum(1 for v in x.values() if v.get("success")) / n,
        score=sum(v.get("score", 0) for v in x.values()) / n,
        steps=steps / n,
        inval_ep=inval / n,
        inval_rate=(inval / steps) if steps else 0.0,
        tok=sum(v.get("total_tokens", 0) for v in x.values()) / n,
        timeouts=sum(v.get("env_timeouts", 0) for v in x.values()),
    )


def paired(a, ref):
    ids = sorted(set(a) & set(ref))
    if len(ids) < 2:
        return None
    d = [a[i].get("score", 0) - ref[i].get("score", 0) for i in ids]
    m = st.mean(d)
    se = st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0.0
    return dict(
        n=len(ids), m=m, lo=m - 1.96 * se, hi=m + 1.96 * se,
        win=sum(1 for x in d if x > 0), loss=sum(1 for x in d if x < 0),
        sw=sum(1 for i in ids if a[i].get("success") and not ref[i].get("success")),
        sl=sum(1 for i in ids if not a[i].get("success") and ref[i].get("success")),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="tc_synth_test60",
                    help='See README (--ref)')
    args = ap.parse_args()

    loaded = [(name, rid, load(rid)) for name, rid in ARMS]
    print(f"{'arm':16s} {'n':>3s} {'SR':>6s} {'score':>7s} {'steps':>6s} "
          f"{'inval/ep':>9s} {'inval%':>7s} {'tok/ep':>8s} {'tmo':>4s}")
    for name, rid, x in loaded:
        if not x:
            print(f"{name:16s} -- (missing {rid})")
            continue
        a = agg(x)
        print(f"{name:16s} {a['n']:3d} {a['sr']:6.3f} {a['score']:7.2f} "
              f"{a['steps']:6.1f} {a['inval_ep']:9.1f} {100*a['inval_rate']:6.1f}% "
              f"{a['tok']/1000:7.1f}k {a['timeouts']:4d}")

    ref = load(args.ref)
    if not ref:
        print(f"\n[ paired ] variant {args.ref} no, skip.")
        return
    print(f"\n per- episodes paired (variant − {args.ref}, = variant; score 95% CI)")
    for name, rid, x in loaded:
        if not x or rid == args.ref:
            continue
        p = paired(x, ref)
        if not p:
            continue
        sig = "****" if (p["lo"] > 0 or p["hi"] < 0) else "not"
        print(f"  {name:16s} n={p['n']:3d}  Δscore={p['m']:+7.2f} "
              f"[{p['lo']:+7.2f},{p['hi']:+7.2f}] {sig:8s} "
              f"{p['win']:3d}/{p['loss']:3d} SR: {p['sw']:2d} {p['sl']:2d}")


if __name__ == "__main__":
    main()
