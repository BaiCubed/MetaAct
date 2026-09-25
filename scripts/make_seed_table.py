from __future__ import annotations

import argparse
import json
import os
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

BENCHES = {
    "ws": {
        "label": "WebShop-100k test100 (GEAR-Repeat)",
        "seeds": [42, 43, 44],
        "arms": {
            "w/o repeat": ["ws_gear_no_repeat", "ws_gear_no_repeat_s43",
                           "ws_gear_no_repeat_s44"],
            "synth": ["ws_synth_test100_v2", "ws_synth_test100_v2_s43",
                      "ws_synth_test100_v2_s44"],
            "oracle(hand-written)": ["ws_fullv2_test100", "ws_fullv2_test100_s43",
                             "ws_fullv2_test100_s44"],
        },
    },
    "sw": {
        "label": "SciWorld test60 (GEAR-Focus)",
        "seeds": [42, 43, 44],
        "arms": {
            "w/o focus": ["sw_gear_no_focus", "sw_gear_no_focus_s43",
                          "sw_gear_no_focus_s44"],
            "synth": [["sw_synth_strict_a", "sw_synth_strict_b"],
                      ["sw_synth_strict_s43_a", "sw_synth_strict_s43_b"],
                      ["sw_synth_strict_s44_a", "sw_synth_strict_s44_b"]],
            "oracle(hand-written)": ["sw_fullv2_test_r3",
                             ["sw_fullv2_test_s43_a", "sw_fullv2_test_s43_b"],
                             ["sw_fullv2_test_s44_a", "sw_fullv2_test_s44_b"]],
        },
    },
}


def load(run_ids) -> dict | None:
    if isinstance(run_ids, str):
        run_ids = [run_ids]
    out: dict = {}
    for rid in run_ids:
        p = os.path.join(ROOT, "logs", "runs", rid, "results.jsonl")
        if not os.path.exists(p):
            return None
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out or None


def agg(rows) -> dict:
    n = len(rows)
    return {
        "n": n,
        "sr": sum(bool(r["success"]) for r in rows) / n,
        "score": sum(r.get("score", 0.0) for r in rows) / n,
        "steps": sum(r["steps"] for r in rows) / n,
        "tok": sum(r["total_tokens"] for r in rows) / n,
    }


def mean_sd(vals):
    return (st.mean(vals), st.stdev(vals) if len(vals) > 1 else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=sorted(BENCHES), default="ws")
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()
    cfg = BENCHES[args.bench]

    loaded: dict[str, list] = {}
    counts: list[tuple[str, int]] = []
    for arm, runs in cfg["arms"].items():
        per_seed = []
        for i, rid in enumerate(runs):
            d = load(rid)
            if d is None:
                print(f"WARNING: missing {arm} seed{cfg['seeds'][i]}: {rid}")
            else:
                counts.append((f"{arm} s{cfg['seeds'][i]}", len(d)))
            per_seed.append(d)
        loaded[arm] = per_seed

    common = None
    for per_seed in loaded.values():
        for d in per_seed:
            if d is None:
                continue
            common = set(d) if common is None else (common & set(d))
    if not common:
        print("no episode, no paired"); return
    print(f"\n=== {cfg['label']} ===")
    print(f"paired episode = {len(common)}")
    full = max(n for _, n in counts)
    short = [f"{lbl} {n}/{full}" for lbl, n in counts if n < full]
    if short:
        print(f"WARNING: has run incomplete (paired episodes, not use):{', '.join(short)}")
    print()

    summary: dict[str, dict] = {}
    hdr = f"{'arm':<14}{'seeds':>6}{'SR':>16}{'score':>16}{'steps':>8}{'tok/ep':>10}"
    print(hdr)
    rows_md = []
    for arm, per_seed in loaded.items():
        stats = [agg([d[i] for i in common]) for d in per_seed if d is not None]
        if not stats:
            continue
        sr_m, sr_s = mean_sd([s["sr"] for s in stats])
        sc_m, sc_s = mean_sd([s["score"] for s in stats])
        summary[arm] = {"score": sc_m, "sr": sr_m}
        print(f"{arm:<14}{len(stats):>6}{sr_m:>10.3f} ±{sr_s:<5.3f}"
              f"{sc_m:>10.1f} ±{sc_s:<5.1f}"
              f"{st.mean([s['steps'] for s in stats]):>8.1f}"
              f"{st.mean([s['tok'] for s in stats]) / 1000:>9.1f}k")
        rows_md.append(f"| {arm} | {len(stats)} | {sr_m:.3f} ±{sr_s:.3f} | "
                       f"{sc_m:.1f} ±{sc_s:.1f} | "
                       f"{st.mean([s['steps'] for s in stats]):.1f} | "
                       f"{st.mean([s['tok'] for s in stats]) / 1000:.1f}k |")
        if len(stats) > 1:
            print(f"{'':14} per- seed score ="
                  + " / ".join(f"{s['score']:.1f}" for s in stats))

    wo = next((v for k, v in summary.items() if k.startswith("w/o")), None)
    syn, orc = summary.get("synth"), summary.get("oracle(hand-written)")
    if wo and syn and orc:
        print()
        for m in ("score", "sr"):
            gap = orc[m] - wo[m]
            r = (syn[m] - wo[m]) / gap if abs(gap) > 1e-9 else float("nan")
            print(f"R({m}) = ({syn[m]:.3f} − {wo[m]:.3f}) /"
                  f"({orc[m]:.3f} − {wo[m]:.3f}) = {r:.2f}")

    if args.md:
        print("\n| arm | seeds | SR | score | steps | tok/ep |")
        print("|---|---|---|---|---|---|")
        print("\n".join(rows_md))


if __name__ == "__main__":
    main()
