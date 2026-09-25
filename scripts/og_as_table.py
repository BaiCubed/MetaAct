from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from all_benchmarks_table import BENCH, agg, load  # noqa: E402

NEW = {
    "ALFWorld": ("agentspec_alf_unseen", "ontoguard_alf_unseen", 134),
    "SciWorld": ("agentspec_sw_test60", "ontoguard_sw_test60", 60),
    "WebShop": ("agentspec_ws_test100", "ontoguard_ws_test100", 100),
    "TextCraft": ("agentspec_tc_test60", "ontoguard_tc_test60", 60),
}
KEEP = {"ReAct", "act-only", "AutoGen", "RPMS (2026)", "SkillRL-SB (2026, no RL)",
        "MetaAct-oracle (hand-written)", "MetaAct-synth", "MetaAct-synth (v6)",
        "MetaAct-synth (no-admissible)"}


def main():
    for title, spec in BENCH.items():
        if "GLM" in title:
            continue
        key = title.split(" ")[0].split("-")[0]
        new = NEW.get(key)
        if not new:
            continue
        print(f"\n### {title}")
        print("| method | n | SR | score | tok/ep |")
        print("|---|---|---|---|---|")
        rows = [(n, r) for n, r in spec["arms"] if n in KEEP]
        rows += [("AgentSpec (ICSE'26)", new[0]), ("OntoGuard (ACL'26 F)", new[1])]
        for name, rid in rows:
            a = agg(load(rid))
            if not a:
                print(f"| {name} | 0 | — | — | — |")
                continue
            full = rid in new and a["n"] < new[2]
            sc = f"{a['score']:.1f}" if spec["score"] else "—"
            print(f"| {name} | {a['n']}{' (partial)' if full else ''} | {a['sr']:.3f} | {sc} | {a['tok']/1000:.1f}k |")


if __name__ == "__main__":
    main()
