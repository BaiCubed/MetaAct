from __future__ import annotations

import argparse
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

ARMS = {
    "SciWorld test60 (GEAR-Focus)": (60, "focus", "sw_gear_no_focus",
                                     "sw_synth_test60", "sw_fullv2_test_r3"),
    "WebShop-100k test100 (GEAR-Repeat)": (100, "repeat", "ws_gear_no_repeat",
                                           "ws_synth_test100_v2", "ws_fullv2_test100"),
}

EXTRA = {
    "WebShop (oracle, seed 43)": "ws_fullv2_test100_s43",
    "WebShop synth variant v1(spec no msg_template)": "ws_synth_test100",
}


def summarize(run_id: str):
    p = os.path.join(ROOT, "logs", "runs", run_id, "results.jsonl")
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    if not rows:
        return None
    n = len(rows)
    has_score = any("score" in r for r in rows)
    return {"n": n, "sr": sum(r["success"] for r in rows) / n,
            "score": (sum(r.get("score", 0.0) for r in rows) / n) if has_score else None,
            "steps": sum(r["steps"] for r in rows) / n,
            "tok": sum(r["total_tokens"] for r in rows) / n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    for name, (total, sub, wo, syn, orc) in ARMS.items():
        print(f"\n=== {name} ===")
        arms = [("w/o " + sub, wo), ("synth", syn), ("oracle(hand-written)", orc)]
        got = {}
        hdr = f"{'arm':<16}{'n':>5}{'SR':>8}{'score':>8}{'steps':>7}{'tok/ep':>10}"
        rows_md = []
        print(hdr)
        for label, rid in arms:
            s = summarize(rid)
            if s is None:
                print(f"{label:<16}{' - not run - ':>20} ({rid})")
                continue
            got[label.split()[0]] = s
            mark = "" if s["n"] >= total else f"WARNING: run {s['n']}/{total}"
            sc = f"{s['score']:.1f}" if s["score"] is not None else "-"
            print(f"{label:<16}{s['n']:>5}{s['sr']:>8.3f}{sc:>8}{s['steps']:>7.1f}"
                  f"{s['tok']/1000:>9.1f}k{mark}")
            rows_md.append(f"| {label} | {s['n']} | {s['sr']:.3f} | {sc} | "
                           f"{s['steps']:.1f} | {s['tok']/1000:.1f}k |")
        wo_s, syn_s, orc_s = got.get("w/o"), got.get("synth"), got.get("oracle(hand-written)")
        if wo_s and syn_s and orc_s:
            for metric in ("score", "sr"):
                a, b, c = (wo_s[metric], syn_s[metric], orc_s[metric])
                if a is None or b is None or c is None:
                    continue
                gap = c - a
                r = (b - a) / gap if abs(gap) > 1e-9 else float("nan")
                print(f"R({metric}) = ({b:.3f} − {a:.3f}) / ({c:.3f} − {a:.3f})"
                      f"= {r:.2f}")
        if args.md and rows_md:  # noqa: SIM102
            print("\n| arm | n | SR | score | steps | tok/ep |")
            print("|---|---|---|---|---|---|")
            print("\n".join(rows_md))

    print("\n=== ===")
    for label, rid in EXTRA.items():
        s = summarize(rid)
        if s is None:
            print(f"{label:<40} - not run - ({rid})")
            continue
        sc = f"{s['score']:.1f}" if s["score"] is not None else "-"
        print(f"{label:<40} n={s['n']:<4} SR={s['sr']:.3f} score={sc} "
              f"tok={s['tok']/1000:.1f}k")


if __name__ == "__main__":
    main()
