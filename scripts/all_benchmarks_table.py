from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

BENCH = {
    "ALFWorld — 134 valid_unseen, seed 42, DeepSeek-V4-flash": {
        "ref": ("MetaAct-synth (no-admissible)", "alf_noadm_synth_s42"),
        "invalid": True,
        "score": False,
        "arms": [
            ("act-only", "act_unseen_s42"),
            ("ReAct", "react_unseen_s42"),
            ("SC-ReAct", "reactsc_unseen_s42"),
            ("Reflexion (<=3 trials)", "reflexion_unseen_s42"),
            ("AdaPlanner", "adaplanner_unseen_s42"),
            ("AutoGen", "autogen_unseen_s42"),
            ("MetaGPT-SOP", "metagpt_unseen_s42"),
            ("ReflAct", "reflact_unseen_s42"),
            ("ACE (ICLR'26)", "ace_unseen_s42"),
            ("DC (EACL'26)", "dc_unseen_s42"),
            ("RPMS (2026)", "rpms_alf_unseen"),
            ("SkillRL-SB (2026, no RL)", "skillrl_alf_unseen"),
            ("MetaAct-synth (no-admissible)", "alf_noadm_synth_s42"),
            ("[abl] w/o constraints (no-adm)", "alf_static_s42_noadm_fs"),
            ("[ref] MetaAct-static (reads admissible)", "static_unseen_s42_f7b"),
            ("[ref] MetaAct-fullv2 (reads admissible)", "fullv2_unseen_s42_f7b"),
        ],
    },
    "SciWorld — test60 (30 tasks x 2 variants), DeepSeek-V4-flash": {
        "ref": ("MetaAct-synth", "sw_synth_strict_a+sw_synth_strict_b"),
        "invalid": False,
        "score": True,
        "arms": [
            ("act-only", "sw_act_test"),
            ("ReAct", "sw_react_test"),
            ("SC-ReAct", "sw_react_sc_test"),
            ("Reflexion (<=3 trials)", "sw_reflexion_test"),
            ("AdaPlanner", "sw_adaplanner_test"),
            ("AutoGen", "sw_autogen_test"),
            ("MetaGPT-SOP", "sw_metagpt_test"),
            ("ReflAct", "sw_reflact_test60_v2"),
            ("ACE (ICLR'26)", "ace_sw_test60"),
            ("DC (EACL'26)", "dc_sw_test60"),
            ("RPMS (2026)", "rpms_sw_test60"),
            ("SkillRL-SB (2026, no RL)", "skillrl_sw_test60"),
            ("MetaAct-oracle (hand-written)", "sw_fullv2_test_r3"),
            ("MetaAct-synth", "sw_synth_strict_a+sw_synth_strict_b"),
        ],
    },
    "WebShop-100k — test100, 15-step cap, DeepSeek-V4-flash": {
        "ref": ("MetaAct-synth", "ws_synth_test100_v2"),
        "invalid": False,
        "score": True,
        "arms": [
            ("act-only", "ws_act_test100"),
            ("ReAct", "ws_react_test100"),
            ("SC-ReAct", "ws_react_sc_test100"),
            ("Reflexion (<=3 trials)", "ws_reflexion_test100"),
            ("AdaPlanner", "ws_adaplanner_test100"),
            ("AutoGen", "ws_autogen_test100"),
            ("MetaGPT-SOP", "ws_metagpt_test100"),
            ("ReflAct", "ws_reflact_test100"),
            ("ACE (ICLR'26)", "ace_ws_test100"),
            ("DC (EACL'26)", "dc_ws_test100"),
            ("RPMS (2026)", "rpms_ws_test100"),
            ("SkillRL-SB (2026, no RL)", "skillrl_ws_test100"),
            ("MetaAct-oracle (hand-written)", "ws_fullv2_test100"),
            ("MetaAct-synth", "ws_synth_test100_v2"),
        ],
    },
    "TextCraft — test60, DeepSeek-V4-flash": {
        "ref": ("MetaAct-synth (v6)",
                "tc_synth_v6_test60+tc_synth_v6_test60_s2+tc_synth_v6_test60_s3"),
        "invalid": True,
        "score": True,
        "arms": [
            ("act-only", "tc_act_test60"),
            ("ReAct", "tc_react_test60"),
            ("SC-ReAct", "tc_reactsc_test60"),
            ("Reflexion (<=3 trials)", "tc_reflexion_test60"),
            ("AdaPlanner", "tc_adaplanner_test60"),
            ("AutoGen", "tc_autogen_test60"),
            ("MetaGPT-SOP", "tc_metagpt_test60"),
            ("ReflAct", "tc_reflact_test60_v2"),
            ("ACE (ICLR'26)", "tc_ace_test60"),
            ("DC (EACL'26)", "tc_dc_test60"),
            ("RPMS (2026)", "tc_rpms_test60"),
            ("SkillRL-SB (2026, no RL)", "skillrl_tc_test60"),
            ("MetaAct-oracle (hand-written)", "tc_oracle_test60"),
            ("MetaAct-synth (v2, superseded)", "tc_synth_v2_test60"),
            ("MetaAct-synth (v6)",
             "tc_synth_v6_test60+tc_synth_v6_test60_s2+tc_synth_v6_test60_s3"),
        ],
    },
    "SciWorld — test60, GLM-5 backbone (backbone-swap replication)": {
        "ref": ("MetaAct-synth", "glm_sw_synth"),
        "invalid": False,
        "score": True,
        "arms": [
            ("act-only", "glm_sw_act"),
            ("ReAct", "glm_sw_react"),
            ("SC-ReAct", "glm_sw_reactsc"),
            ("AdaPlanner", "glm_sw_adaplanner"),
            ("AutoGen", "glm_sw_autogen"),
            ("MetaGPT-SOP", "glm_sw_metagpt"),
            ("ReflAct [, run ]", "glm_sw_reflact"),
            ("MetaAct-oracle (hand-written)", "glm_sw_oracle"),
            ("MetaAct-synth", "glm_sw_synth"),
        ],
    },
    "WebShop-100k — test100, GLM-5 backbone (backbone-swap replication)": {
        "ref": ("MetaAct-synth", "glm_ws_synth"),
        "invalid": False,
        "score": True,
        "arms": [
            ("act-only", "glm_ws_act"),
            ("ReAct", "glm_ws_react"),
            ("SC-ReAct", "glm_ws_reactsc"),
            ("AdaPlanner", "glm_ws_adaplanner"),
            ("AutoGen", "glm_ws_autogen"),
            ("MetaGPT-SOP", "glm_ws_metagpt"),
            ("MetaAct-oracle (hand-written)", "glm_ws_oracle"),
            ("MetaAct-synth", "glm_ws_synth"),
        ],
    },
}

ALIAS = {"glm_ws_act": "glm_ws_probe_act",
         "glm_ws_oracle": "glm_ws_probe_oracle",
         "glm_ws_synth": "glm_ws_probe_synth"}


def load(run_id):
    if not run_id:
        return {}
    out = {}
    for r in run_id.split("+"):
        p = os.path.join(ROOT, "logs", "runs", r, "results.jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            if line.strip():
                j = json.loads(line)
                out[j["id"]] = j
    if not out and run_id in ALIAS:
        return load(ALIAS[run_id])
    return out


def agg(x):
    n = len(x)
    if not n:
        return None
    return dict(
        n=n,
        sr=sum(1 for v in x.values() if v.get("success")) / n,
        score=sum(v.get("score", 0.0) for v in x.values()) / n,
        steps=sum(v.get("steps", 0) for v in x.values()) / n,
        inval=sum(v.get("invalid_actions", 0) for v in x.values()) / n,
        tok=sum(v.get("total_tokens", 0) for v in x.values()) / n,
    )


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2 * tail)


def paired(arm, ref, use_score):
    ids = sorted(set(arm) & set(ref))
    if not ids:
        return None
    b = sum(1 for i in ids if arm[i].get("success") and not ref[i].get("success"))
    c = sum(1 for i in ids if ref[i].get("success") and not arm[i].get("success"))
    out = dict(n=len(ids), win=b, lose=c, tie=len(ids) - b - c,
               p=mcnemar_exact(b, c), dm=None, lo=None, hi=None)
    if use_score and len(ids) > 1:
        d = [arm[i].get("score", 0.0) - ref[i].get("score", 0.0) for i in ids]
        m = st.mean(d)
        se = st.stdev(d) / len(d) ** 0.5
        out.update(dm=m, lo=m - 1.96 * se, hi=m + 1.96 * se)
    return out


def render(md: bool) -> str:
    lines = []
    for bench, cfg in BENCH.items():
        ref_label, ref_run = cfg["ref"]
        ref = load(ref_run)
        use_score, use_inval = cfg["score"], cfg["invalid"]
        rows = []
        for label, rid in cfg["arms"]:
            x = load(rid)
            a = agg(x)
            if a is None:
                rows.append((label, None, None))
                continue
            pr = None if label == ref_label else paired(x, ref, use_score)
            rows.append((label, a, pr))
        def key(r):
            if r[1] is None:
                return (2, 0)
            extra = r[0].startswith("[")
            return (1 if extra else 0, -(r[1]["score"] if use_score else r[1]["sr"]))
        rows.sort(key=key)

        hdr = ["arm", "n", "SR"]
        if use_score:
            hdr.append("score")
        hdr += ["steps"]
        if use_inval:
            hdr.append("invalid/ep")
        hdr += ["tok/ep", "paired vs ours"]

        lines.append(f"\n### {bench}\n")
        if md:
            lines.append("| " + " | ".join(hdr) + " |")
            lines.append("|" + "---|" * len(hdr))
        for label, a, pr in rows:
            if a is None:
                cells = [label, "—"] + ["—"] * (len(hdr) - 2)
                cells[-1] = "not run"
            else:
                cells = [label, str(a["n"]), f"{a['sr']:.3f}"]
                if use_score:
                    cells.append(f"{a['score']:.2f}")
                cells.append(f"{a['steps']:.1f}")
                if use_inval:
                    cells.append(f"{a['inval']:.1f}")
                cells.append(f"{a['tok']/1000:.1f}k")
                if pr is None:
                    cells.append("— (reference arm)")
                else:
                    sig = "sig" if pr["p"] < 0.05 else "n.s."
                    s = f"W{pr['win']}/L{pr['lose']}/T{pr['tie']}, SR p={pr['p']:.1e} {sig}"
                    if pr["dm"] is not None:
                        s = (f"dscore {pr['dm']:+.2f} [{pr['lo']:+.2f},{pr['hi']:+.2f}]; " + s)
                    cells.append(s)
            lines.append("| " + " | ".join(cells) + " |" if md else "  ".join(cells))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true", default=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    txt = render(args.md)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"written -> {args.out}")
    print(txt)


if __name__ == "__main__":
    main()
