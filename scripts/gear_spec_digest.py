from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metaact.gear.cache import GearCache  # noqa: E402


def fmt_constraint(c: dict) -> str:
    ex = c.get("extract") or {}
    bits = [c.get("primitive", "?")]
    if ex.get("extractor"):
        p = ex.get("params") or {}
        slot = p.get("trigger_verb") or (",".join(p.get("verbs", []))[:28]) or ""
        bits.append(f"{ex['extractor']}({slot})" if slot else ex["extractor"])
    prm = c.get("params") or {}
    if prm.get("action_class"):
        bits.append("class=" + prm["action_class"])
    return " · ".join(bits)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--cost_run", default="", help='See README (--cost_run)')
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    cache = GearCache(args.cache)
    rows = sorted(cache.rows, key=lambda r: (r.get("status") != "verified", r["task_type"]))
    if args.md:
        print("| task_type | | synthesized | failed episodes coverage | effective-action false blocks |")
        print("|---|---|---|---|---|")
    for r in rows:
        v = r.get("verify", {}) or {}
        cons = "; ".join(fmt_constraint(c) for c in r["spec"].get("constraints", []))
        cov = v.get("ep_coverage")
        eff = v.get("eff_block_rate")
        if args.md:
            print(f"| {r['task_type']} | {r['status']} | {cons} | "
                  f"{'-' if cov is None else f'{cov:.0%}'} | "
                  f"{'-' if eff is None else f'{eff:.1%}'} |")
        else:
            print(f"[{r['status'][:4]}] {r['task_type']}")
            print(f": {cons}")
            print(f": {str(r.get('diagnosis',''))[:110]}")
            print(f": coverage {'-' if cov is None else f'{cov:.0%}'} |"
                  f"wasted-step recall {v.get('wasted_recall','-')} |"
                  f"effective-action false blocks {'-' if eff is None else f'{eff:.1%}'} |"
                  f"round x {r.get('rounds','-')}")
    st = cache.stats()
    n_types = len(rows)
    print(f"\n[cache] {st}")

    if args.cost_run:
        p = os.path.join(ROOT, "logs", "runs", args.cost_run, "cost.jsonl")
        if os.path.exists(p):
            tot = calls = 0
            for l in open(p, encoding="utf-8"):
                d = json.loads(l)
                tot += d.get("total_tokens", 0)
                calls += 1
            print(f"[ synthesized ] {calls} x use / {tot:,} tokens"
                  f"{f' / {n_types} task_type = {tot//max(n_types,1):,} tok/ type ' if n_types else ''}")
            print("- x enable; guard token, spec episode use")
        else:
            print(f"[ synthesized ] no {p}")


if __name__ == "__main__":
    main()
