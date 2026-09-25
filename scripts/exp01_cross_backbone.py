from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metaact.gear.cache import GearCache  # noqa: E402
from metaact.gear.primitives import compile_spec  # noqa: E402
from metaact.gear.replay import load_episode, replay  # noqa: E402

REG = {
    "ws": {
        "dataset": "webshop",
        "cache": "logs/gear_cache/ws_synth.jsonl",
        "only": None,
        "noise_floor": 3.72,
        "n_expect": 100,
        "backbones": {
            "DeepSeek-V4-flash": {
                "w/o":     "ws_gear_no_repeat",
                "prompt":  "ws_prompt_frozen_test100",
                "metaact": "ws_synth_test100_v2",
                "oracle":  "ws_fullv2_test100",
            },
            "GLM-5": {
                "w/o":     "glm_ws_wo",
                "prompt":  "glm_ws_prompt",
                "metaact": "glm_ws_synth",
                "oracle":  "glm_ws_oracle",
            },
            "GPT-4.1-mini": {
                "w/o":     "g41m_ws_wo",
                "prompt":  "g41m_ws_prompt",
                "metaact": "g41m_ws_synth",
                "oracle":  "g41m_ws_oracle",
            },
            "Qwen3-8B": {
                "w/o":     "q38b_ws_wo",
                "prompt":  "q38b_ws_prompt",
                "metaact": "q38b_ws_synth",
                "oracle":  "q38b_ws_oracle",
            },
        },
    },
    "sw": {
        "dataset": "sciworld",
        "cache": "logs/gear_cache/sw_synth.jsonl",
        "only": ["ordered_once", "generic_deref"],
        "noise_floor": 10.58,
        "n_expect": 60,
        "backbones": {
            "DeepSeek-V4-flash": {
                "w/o":     "sw_gear_no_focus",
                "prompt":  "sw_prompt_test60_a+sw_prompt_test60_b",
                "metaact": "sw_synth_test60_a+sw_synth_test60_b",
                "oracle":  "sw_fullv2_test_r3",
            },
            "GLM-5": {
                "w/o":     "glm_sw_wo",
                "prompt":  "glm_sw_prompt",
                "metaact": "glm_sw_synth",
                "oracle":  "glm_sw_oracle",
            },
            "GPT-4.1-mini": {
                "w/o":     "g41m_sw_wo",
                "prompt":  "g41m_sw_prompt",
                "metaact": "g41m_sw_synth",
                "oracle":  "g41m_sw_oracle",
            },
            "Qwen3-8B": {
                "w/o":     "q38b_sw_wo",
                "prompt":  "q38b_sw_prompt",
                "metaact": "q38b_sw_synth",
                "oracle":  "q38b_sw_oracle",
            },
        },
    },
}
ARMS = ["w/o", "prompt", "metaact", "oracle"]


def load_results(run_ids: str) -> dict:
    out = {}
    for rid in run_ids.split("+"):
        p = os.path.join(ROOT, "logs", "runs", rid, "results.jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            j = json.loads(line)
            out[j["id"]] = j
    return out


def paired(base: dict, arm: dict, ids) -> dict:
    d = [arm[i]["score"] - base[i]["score"] for i in ids]
    if len(d) < 2:
        return {}
    m = st.mean(d)
    se = st.stdev(d) / len(d) ** 0.5
    return {
        "n": len(d), "mean": m, "lo": m - 1.96 * se, "hi": m + 1.96 * se,
        "win": sum(1 for x in d if x > 0), "loss": sum(1 for x in d if x < 0),
        "tie": sum(1 for x in d if x == 0),
        "sig": (m - 1.96 * se) * (m + 1.96 * se) > 0,
    }


def violations(run_ids: str, guard_for, dataset: str) -> dict:
    out = {}
    for rid in run_ids.split("+"):
        run_dir = os.path.join(ROOT, "logs", "runs", rid)
        res = os.path.join(run_dir, "results.jsonl")
        if not os.path.exists(res):
            continue
        for line in open(res, encoding="utf-8"):
            r = json.loads(line)
            guard = guard_for(r.get("task_type", ""))
            if guard is None:
                continue
            traj = os.path.join(run_dir, "traj",
                                r["id"].replace("/", "_") + ".nodes.jsonl")
            if not os.path.exists(traj):
                continue
            rows = replay(guard, load_episode(traj), dataset)
            out[r["id"]] = {"act": len(rows),
                            "block": sum(1 for x in rows if x["blocked"])}
    return out


def build_guards(cache_path: str, only):
    cache = GearCache(os.path.join(ROOT, cache_path))
    specs = {r["task_type"]: r["spec"] for r in cache.rows
             if r.get("status") == "verified"}
    if only:
        keep = set(only)
        specs = {tt: {**s, "constraints": c}
                 for tt, s in specs.items()
                 if (c := [x for x in s.get("constraints", [])
                           if x.get("primitive") in keep])}
    return {tt: compile_spec(s) for tt, s in specs.items()}


def run_bench(key: str, md: bool) -> None:
    cfg = REG[key]
    guards = build_guards(cfg["cache"], cfg["only"])
    guard_for = guards.get
    title = f"cross-backbone {'WebShop test100' if key == 'ws' else 'SciWorld test60'}"
    print(f"\n{'='*100}\n{title} (GEAR spec: {cfg['cache']};"
          f"{cfg['noise_floor']} score)\n{'='*100}")

    summary_rows = []
    for bb, arms in cfg["backbones"].items():
        res = {a: load_results(rid) for a, rid in arms.items()}
        have = [a for a in ARMS if res[a]]
        missing = [a for a in ARMS if not res[a]]
        if len(have) < 2:
            print(f"\n--- {bb}: only {have or ''} variant has, skip ---")
            continue
        ids = sorted(set.intersection(*[set(res[a]) for a in have]))
        print(f"\n--- {bb} --- paired {len(ids)} episodes"
              + (f"(missing variant: {', '.join(missing)})" if missing else "")
              + "".join(f"\n    {a:8s} n={len(res[a]):3d} [{arms[a]}]" for a in have))

        viol = {a: violations(arms[a], guard_for, cfg["dataset"]) for a in have}
        vids = sorted(set(ids) & set.intersection(*[set(viol[a]) for a in have])) \
            if all(viol[a] for a in have) else []

        print(f"\n(violations replay in {len(vids)} episodes on paired; has verified spec task_type)")
        print(f"\n{'arm':10s} {'SR':>7s} {'score':>8s} {'tok/ep':>9s} "
              f"{' episodes violation rate ':>10s} {' actions violation rate ':>11s} {'compliance':>11s}")
        stats = {}
        for a in have:
            sc = [res[a][i]["score"] for i in ids]
            sr = sum(1 for i in ids if res[a][i].get("success")) / len(ids)
            tok = st.mean([res[a][i].get("total_tokens", 0) for i in ids])
            if vids:
                nb = sum(viol[a][i]["block"] for i in vids)
                na = sum(viol[a][i]["act"] for i in vids)
                ev = sum(1 for i in vids if viol[a][i]["block"] > 0) / len(vids)
                av = nb / na if na else 0.0
                vtxt = f"{ev:10.3f} {av:11.3f} {1-av:11.3f}"
            else:
                ev = av = float("nan")
                vtxt = f"{'—':>10s} {'—':>11s} {'—':>11s}"
            stats[a] = dict(sr=sr, score=st.mean(sc), tok=tok, ep_viol=ev, act_viol=av)
            print(f"{a:10s} {sr:7.3f} {st.mean(sc):8.2f} {tok/1000:8.1f}k {vtxt}")

        print("\n per- episodes paired (95% CI, * = not 0):")
        for base, arm in [("w/o", "prompt"), ("w/o", "metaact"), ("w/o", "oracle"),
                          ("prompt", "metaact"), ("oracle", "metaact")]:
            if base not in have or arm not in have:
                continue
            p = paired(res[base], res[arm], ids)
            if not p:
                continue
            star = " *" if p["sig"] else ""
            print(f"  {arm:8s} − {base:8s} = {p['mean']:+7.2f}  "
                  f"[{p['lo']:+7.2f}, {p['hi']:+7.2f}]{star:2s}  "
                  f"W/L/T = {p['win']}/{p['loss']}/{p['tie']}")

        if "prompt" in have and "metaact" in have:
            g = paired(res["prompt"], res["metaact"], ids)
            summary_rows.append(dict(
                backbone=bb,
                compliance_act=1 - stats["prompt"]["act_viol"],
                compliance_ep=1 - stats["prompt"]["ep_viol"],
                gain=g["mean"], lo=g["lo"], hi=g["hi"],
                prompt_score=stats["prompt"]["score"],
                metaact_score=stats["metaact"]["score"],
                wo_score=stats["w/o"]["score"] if "w/o" in stats else float("nan"),
            ))

    if summary_rows:
        print(f"\n{'-'*100}\n disable:x = prompt-rule compliance,"
              f"y = MetaAct − Prompt score \n{'-'*100}")
        print(f"{'backbone':20s} {'compl(actions)':>12s} {'compl(episodes)':>11s}"
              f"{'MetaAct−Prompt':>16s} {'95% CI':>22s}")
        for r in sorted(summary_rows, key=lambda x: x["compliance_act"]):
            print(f"{r['backbone']:20s} {r['compliance_act']:12.3f} "
                  f"{r['compliance_ep']:11.3f} {r['gain']:+16.2f} "
                  f"  [{r['lo']:+6.2f}, {r['hi']:+6.2f}]")
        if len(summary_rows) >= 3:
            xs = [r["compliance_act"] for r in summary_rows]
            ys = [r["gain"] for r in summary_rows]
            print(f"\nSpearman ρ(compliance, gain) = {_spearman(xs, ys):+.3f}  "
                  f"(=:compliance,)")
        else:
            print(f"\n(only {len(summary_rows)} backbone has prompt+metaact,"
                  f"disable 3)")
        out = os.path.join(ROOT, "logs", "analysis", f"exp01_{key}_points.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(summary_rows, open(out, "w"), indent=2)
        print(f"\n {os.path.relpath(out, ROOT)}")


def _spearman(x, y) -> float:
    def rank(v):
        s = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(s):
            r[i] = pos + 1.0
        return r
    rx, ry = rank(x), rank(y)
    n = len(x)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="all", choices=["ws", "sw", "all"])
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()
    for k in (["ws", "sw"] if args.bench == "all" else [args.bench]):
        run_bench(k, args.md)


if __name__ == "__main__":
    main()
