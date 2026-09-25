from __future__ import annotations

import argparse
import copy
import json
import os
import statistics as st
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env")

from metaact.gear.cache import GearCache  # noqa: E402
from metaact.gear.primitives import compile_spec  # noqa: E402
from metaact.gear.replay import load_episode, replay  # noqa: E402

KINDS = ["paraphrase", "reorder", "synonym", "distractor", "control"]

SYS = ("You rewrite task goals for a text-environment agent. Produce MEANING-PRESERVING "
       "variants: the same objects, the same quantities, the same required order. "
       "Never add or remove a requirement. Output ONLY a JSON object with keys "
       '"paraphrase", "reorder", "synonym", "distractor", "control". '
       "paraphrase = reword the whole sentence; "
       "reorder = keep the wording but reorder the clauses; "
       "synonym = swap 2-3 non-entity words for synonyms (keep every object name verbatim); "
       "distractor = append one clause that adds context but no new requirement; "
       "control = a MEANING-CHANGING edit: replace every target object/substance name "
       "with a different, unrelated one (this one is deliberately NOT meaning-preserving; "
       "it is a negative control).")


def build_variants(goals, cfg_path: str, out_path: str) -> dict:
    import yaml
    from metaact.utils.cost_log import TrackedLLM
    from metaact.utils.llm import build_llm_from_cfg
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    log_dir = os.path.join(ROOT, "logs", "runs", "exp06_paraphrase_gen")
    os.makedirs(log_dir, exist_ok=True)
    llm = TrackedLLM(build_llm_from_cfg(cfg), os.path.join(log_dir, "cost.jsonl"),
                     run_id="exp06_paraphrase_gen")
    cache = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    for i, g in enumerate(sorted(set(goals))):
        if g in cache and all(k in cache[g] for k in KINDS):
            continue
        try:
            r = llm.chat([{"role": "system", "content": SYS},
                          {"role": "user", "content": g}],
                         temperature=0.2, max_tokens=1200, tag="paraphrase",
                         thinking=False)
            txt = (r.get("text") or "").strip()
            s, e = txt.find("{"), txt.rfind("}")
            v = json.loads(txt[s:e + 1])
            if all(k in v and isinstance(v[k], str) and v[k].strip() for k in KINDS):
                cache[g] = {k: v[k].strip() for k in KINDS}
                print(f"  [{i+1}] ok  {g[:70]}")
            else:
                print(f"[{i+1}] missing, skip {g[:60]}")
        except Exception as ex:
            print(f"  [{i+1}] {type(ex).__name__}: {ex}")
        json.dump(cache, open(out_path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    return cache


def guards_from(cache_path: str, only=None):
    c = GearCache(os.path.join(ROOT, cache_path))
    specs = {r["task_type"]: r["spec"] for r in c.rows if r.get("status") == "verified"}
    if only:
        keep = set(only)
        specs = {tt: {**s, "constraints": cs} for tt, s in specs.items()
                 if (cs := [x for x in s.get("constraints", []) if x.get("primitive") in keep])}
    return specs


def episodes_for(run_dirs, specs):
    out = []
    for rd in run_dirs:
        res = os.path.join(ROOT, rd, "results.jsonl")
        if not os.path.exists(res):
            continue
        for line in open(res, encoding="utf-8"):
            r = json.loads(line)
            tt = r.get("task_type", "")
            if tt not in specs:
                continue
            tp = os.path.join(ROOT, rd, "traj", r["id"].replace("/", "_") + ".nodes.jsonl")
            if not os.path.exists(tp):
                continue
            ep = load_episode(tp)
            ep["task_type"] = tt
            out.append(ep)
    return out


def consistency(specs, eps, variants, dataset):
    """{kind: {n_actions, agree, jaccard[], d_block}}"""
    compiled = {tt: compile_spec(s) for tt, s in specs.items()}
    acc = {k: {"n": 0, "agree": 0, "jac": [], "add": 0, "drop": 0, "n_eps": 0,
               "n_fire": 0, "agree_fire": 0}
           for k in KINDS}
    n_base_blocks = 0
    for ep in eps:
        g = compiled[ep["task_type"]]
        base = replay(g, ep, dataset)
        b0 = {i for i, r in enumerate(base) if r["blocked"]}
        n_base_blocks += len(b0)
        v = variants.get(ep.get("goal", ""))
        if not v:
            continue
        for k in KINDS:
            ep2 = copy.copy(ep)
            ep2["goal"] = v[k]
            alt = replay(g, ep2, dataset)
            n = min(len(base), len(alt))
            if n == 0:
                continue
            a = acc[k]
            a["n_eps"] += 1
            a["n"] += n
            a["agree"] += sum(1 for i in range(n)
                              if base[i]["blocked"] == alt[i]["blocked"])
            b1 = {i for i, r in enumerate(alt[:n]) if r["blocked"]}
            b0n = {i for i in b0 if i < n}
            uni = b0n | b1
            if uni:
                a["jac"].append(len(b0n & b1) / len(uni))
            a["n_fire"] += len(uni)
            a["agree_fire"] += len(b0n & b1)
            a["add"] += len(b1 - b0n)
            a["drop"] += len(b0n - b1)
    acc["_n_base_blocks"] = n_base_blocks
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--make", action="store_true", help='See README (--make)')
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "glm.yaml"))
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    specs = guards_from(args.cache, args.only)
    eps = episodes_for(args.runs, specs)
    print(f"[paraphrase] {len(specs)} verified spec, {len(eps)} held-out trajectories")
    vpath = os.path.join(ROOT, "data", "g1", f"paraphrase_{args.dataset}.json")
    os.makedirs(os.path.dirname(vpath), exist_ok=True)
    goals = [e.get("goal", "") for e in eps if e.get("goal")]
    if args.make:
        print(f"({len(set(goals))} not goal, {os.path.relpath(vpath, ROOT)})")
        variants = build_variants(goals, args.config, vpath)
    else:
        if not os.path.exists(vpath):
            print(f"missing {os.path.relpath(vpath, ROOT)}, --make run x"); return
        variants = json.load(open(vpath, encoding="utf-8"))
    have = sum(1 for g in set(goals) if g in variants)
    print(f"coverage {have}/{len(set(goals))} goal\n")

    acc = consistency(specs, eps, variants, args.dataset)
    print(f"WARNING: goal under guard in trajectories on block under **{acc['_n_base_blocks']} actions **."
          f"\n block, per- actions Guard Consistency ' not block ' 1.0000,"
          f"\n under `fires-only`, `control`. \n")
    hdr = (f"{'perturbation':14s} {'eps':>5s} {'actions':>8s} {'Consistency':>13s} "
           f"{'fires-only':>18s} {'Jaccard':>16s} {'+block':>7s} {'−block':>7s}")
    print(hdr); print("-" * len(hdr))
    for k in KINDS:
        a = acc[k]
        if not a["n"]:
            print(f"{k:14s} {'(no)':>20s}"); continue
        fo = (f"{a['agree_fire']}/{a['n_fire']}" if a["n_fire"] else "0/0 ()")
        jc = f"{st.mean(a['jac']):.3f} (n={len(a['jac'])})" if a["jac"] else "—"
        print(f"{k:14s} {a['n_eps']:5d} {a['n']:8d} {a['agree']/a['n']:13.4f} "
              f"{fo:>18s} {jc:>16s} {a['add']:7d} {a['drop']:7d}")
    ctl = acc.get("control", {})
    if ctl.get("n") and ctl["add"] == 0 and ctl["drop"] == 0:
        print("\n⛔ ****:, guard not =>"
              "goal guard, or trajectories on guard not."
              "\n in guard trajectories on before, on Consistency not.")

    print("\n per- primitives (primitives Guard Consistency):")
    prims = sorted({c.get("primitive") for s in specs.values()
                    for c in s.get("constraints", [])})
    per = {}
    for p in prims:
        sp = guards_from(args.cache, [p])
        if not sp:
            continue
        ee = [e for e in eps if e["task_type"] in sp]
        if not ee:
            continue
        a2 = consistency(sp, ee, variants, args.dataset)
        vals = {k: (a2[k]["agree"] / a2[k]["n"]) for k in KINDS
                if k in a2 and a2[k]["n"]}
        per[p] = vals
        if vals:
            print(f"  {p:22s} " + "  ".join(f"{k}={v:.4f}" for k, v in vals.items()))
    out = os.path.join(ROOT, "logs", "analysis", f"exp06_paraphrase_{args.dataset}.json")
    json.dump({"n_base_blocks": acc.get("_n_base_blocks"),
               "overall": {k: {kk: vv for kk, vv in v.items() if kk != "jac"}
                           | {"jaccard": st.mean(v["jac"]) if v["jac"] else None}
                           for k, v in acc.items() if k in KINDS},
               "per_primitive": per}, open(out, "w"), indent=1)
    print(f"\n {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
