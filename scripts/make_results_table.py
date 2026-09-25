from __future__ import annotations

import argparse
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

TABLES = {
    "ALFWorld (134 unseen, seed 42)": [
        ("Act-only", "act_unseen_s42"),
        ("ReAct", "react_unseen_s42"),
        ("SC-ReAct(k=3)", "react_sc_unseen_s42"),
        ("Reflexion(≤3)", "reflexion_unseen_s42"),
        ("AdaPlanner", "adaplanner_unseen_s42"),
        ("AutoGen(ALFChat)", "autogen_unseen_s42"),
        ("MetaGPT-SOP", "metagpt_unseen_s42"),
        ("MetaAct-static", "static_unseen_s42_f7b"),
        ("MetaAct-fullv2", "fullv2_unseen_s42_f7b"),
    ],
    "SciWorld (30 x2 test variant =60)": [
        ("Act-only", "sw_act_test"),
        ("ReAct", "sw_react_test"),
        ("SC-ReAct(k=3)", "sw_react_sc_test"),
        ("Reflexion(≤3)", "sw_reflexion_test"),
        ("AdaPlanner", "sw_adaplanner_test"),
        ("AutoGen", "sw_autogen_test"),
        ("MetaGPT-SOP", "sw_metagpt_test"),
        ("MetaAct-fullv2", "sw_fullv2_test_r3"),
    ],
    "WebShop-100k (test100, 15 on)": [
        ("Act-only", "ws_act_test100"),
        ("ReAct", "ws_react_test100"),
        ("SC-ReAct(k=3)", "ws_react_sc_test100"),
        ("Reflexion(≤3)", "ws_reflexion_test100"),
        ("AdaPlanner", "ws_adaplanner_test100"),
        ("AutoGen", "ws_autogen_test100"),
        ("MetaGPT-SOP", "ws_metagpt_test100"),
        ("MetaAct-fullv2", "ws_fullv2_test100"),
    ],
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
    return {
        "n": n,
        "sr": sum(r["success"] for r in rows) / n,
        "score": (sum(r.get("score", 0.0) for r in rows) / n) if has_score else None,
        "steps": sum(r["steps"] for r in rows) / n,
        "tok": sum(r["total_tokens"] for r in rows) / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true", help='See README (--md)')
    args = ap.parse_args()

    for bench, runs in TABLES.items():
        print(f"\n## {bench}")
        if args.md:
            print("| | n | SR | score | steps | tok/ep |")
            print("|---|---|---|---|---|---|")
        for name, rid in runs:
            s = summarize(rid)
            if s is None:
                line = (f"| {name} | - | (not run / in: {rid}) | | | |" if args.md
                        else f"{name:<22} (not run / in: {rid})")
                print(line)
                continue
            sc = f"{s['score']:.1f}" if s["score"] is not None else "-"
            if args.md:
                print(f"| {name} | {s['n']} | {s['sr']:.3f} | {sc} | "
                      f"{s['steps']:.1f} | {s['tok']/1000:.1f}k |")
            else:
                print(f"  {name:<22} n={s['n']:<4} SR={s['sr']:.3f} score={sc:<6} "
                      f"steps={s['steps']:.1f} tok={s['tok']/1000:.1f}k")


if __name__ == "__main__":
    main()
