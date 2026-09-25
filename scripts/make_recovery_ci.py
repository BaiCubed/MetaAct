from __future__ import annotations

import argparse
import json
import os
import random
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

ARMS = {
    "sw": {
        "label": "SciWorld test60",
        "wo":     ["sw_gear_no_focus", "sw_gear_no_focus_s43", "sw_gear_no_focus_s44"],
        "synth":  [["sw_synth_strict_a", "sw_synth_strict_b"],
                   ["sw_synth_strict_s43_a", "sw_synth_strict_s43_b"],
                   ["sw_synth_strict_s44_a", "sw_synth_strict_s44_b"]],
        "oracle": [["sw_fullv2_test_r3"],
                   ["sw_fullv2_test_s43_a", "sw_fullv2_test_s43_b"],
                   ["sw_fullv2_test_s44_a", "sw_fullv2_test_s44_b"]],
    },
    "ws": {
        "label": "WebShop test100",
        "wo":     ["ws_gear_no_repeat", "ws_gear_no_repeat_s43", "ws_gear_no_repeat_s44"],
        "synth":  [["ws_synth_test100_v2"], ["ws_synth_test100_v2_s43"],
                   ["ws_synth_test100_v2_s44"]],
        "oracle": [["ws_fullv2_test100"], ["ws_fullv2_test100_s43"],
                   ["ws_fullv2_test100_s44"]],
    },
}


def load(rids) -> dict:
    if isinstance(rids, str):
        rids = [rids]
    out = {}
    for r in rids:
        p = os.path.join(ROOT, "logs", "runs", r, "results.jsonl")
        if not os.path.exists(p):
            return {}
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            out[d["id"]] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="sw", choices=sorted(ARMS))
    ap.add_argument("--boot", type=int, default=20000)
    args = ap.parse_args()
    cfg = ARMS[args.bench]

    arms = {}
    for k in ("wo", "synth", "oracle"):
        per_seed = [load(r) for r in cfg[k]]
        missing = [cfg[k][i] for i, d in enumerate(per_seed) if not d]
        if missing:
            print(f"WARNING: missing {k}: {missing} - run"); return
        arms[k] = per_seed
    n_seeds = len(arms["wo"])
    ids = sorted(set.intersection(*[set(d) for a in arms.values() for d in a]))
    print(f"=== {cfg['label']} ===")
    print(f"variant x {n_seeds} seed, paired episode = {len(ids)}\n")

    def arm_mean(k, s, sel):
        return st.mean(arms[k][s][i].get("score", 0.0) for i in sel)

    print("=== (B): variant in under seed ===")
    floors = {}
    for k, lab in (("wo", "w/o"), ("synth", "synth"), ("oracle", "oracle")):
        ms = [arm_mean(k, s, ids) for s in range(n_seeds)]
        rng = max(ms) - min(ms)
        floors[k] = rng
        print(f"{lab:<8} per- seed {[f'{m:.1f}' for m in ms]}"
              f"sd={st.stdev(ms):.2f} ={rng:.2f}")
    print(f"\n -> (variant in seed)= {max(floors.values()):.2f} score")
    print("variant not read =.")

    print(f"\n=== (A) R = (synth − w/o)/(oracle − w/o) bootstrap CI ===")
    point = []
    for s in range(n_seeds):
        w, sy, o = (arm_mean(k, s, ids) for k in ("wo", "synth", "oracle"))
        point.append((sy - w) / (o - w) if abs(o - w) > 1e-9 else float("nan"))
    print(f"per- seed R: {[f'{r:.2f}' for r in point]}")

    rng = random.Random(0)
    boots = []
    for _ in range(args.boot):
        sel = [rng.choice(ids) for _ in ids]
        s = rng.randrange(n_seeds)
        w, sy, o = (arm_mean(k, s, sel) for k in ("wo", "synth", "oracle"))
        if abs(o - w) > 1e-9:
            boots.append((sy - w) / (o - w))
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]
    med = boots[len(boots) // 2]
    print(f"bootstrap({len(boots):,} x, episode vs seed)")
    print(f"R in = {med:.2f} 95% CI = [{lo:.2f}, {hi:.2f}]")
    print(f"P(R >= 1, synthesized not hand-written) = {sum(1 for b in boots if b >= 1)/len(boots):.1%}")
    print(f"    P(R ≥ 0.8)                = {sum(1 for b in boots if b >= 0.8)/len(boots):.1%}")
    print("\n WARNING: R is, score (oracle − w/o); on use bootstrap non-,"
          "\n CI, note R not is,.")


if __name__ == "__main__":
    main()
