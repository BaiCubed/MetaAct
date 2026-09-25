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

WINDOW = 20

REG = {
    "ws": {
        "dataset": "webshop", "cache": "logs/gear_cache/ws_synth.jsonl", "only": None,
        "arms": {"Static w/o": "exp02_ws_static",
                 "Prompt-Evolve": "g41m_ws_wo",
                 "Online MetaAct": "exp02_ws_online",
                 "Offline MetaAct": "g41m_ws_synth"},
    },
    "sw": {
        "dataset": "sciworld", "cache": "logs/gear_cache/sw_synth.jsonl",
        "only": ["ordered_once", "generic_deref"],
        "arms": {"Static w/o": "exp02_sw_static",
                 "Prompt-Evolve": "g41m_sw_wo",
                 "Online MetaAct": "exp02_sw_online",
                 "Offline MetaAct": "g41m_sw_synth"},
    },
}


def _guards(cache_path: str, only):
    cache = GearCache(os.path.join(ROOT, cache_path))
    specs = {r["task_type"]: r["spec"] for r in cache.rows if r.get("status") == "verified"}
    if only:
        keep = set(only)
        specs = {tt: {**s, "constraints": c} for tt, s in specs.items()
                 if (c := [x for x in s.get("constraints", []) if x.get("primitive") in keep])}
    return {tt: compile_spec(s) for tt, s in specs.items()}


def _roll(vals, w=WINDOW):
    out = []
    for i in range(len(vals)):
        lo = max(0, i - w + 1)
        seg = [v for v in vals[lo:i + 1] if v is not None]
        out.append(st.mean(seg) if seg else float("nan"))
    return out


def series_for(bench: str = "ws"):
    cfg = REG[bench]
    guards = _guards(cfg["cache"], cfg["only"])
    got = {}
    for arm, rid in cfg["arms"].items():
        run_dir = os.path.join(ROOT, "logs", "runs", rid)
        res = os.path.join(run_dir, "results.jsonl")
        if not os.path.exists(res):
            continue
        rows = [json.loads(l) for l in open(res, encoding="utf-8")]
        scores, viols = [], []
        for r in rows:
            scores.append(r.get("score"))
            g = guards.get(r.get("task_type", ""))
            traj = os.path.join(run_dir, "traj",
                                r["id"].replace("/", "_") + ".nodes.jsonl")
            if g is None or not os.path.exists(traj):
                viols.append(None)
                continue
            rr = replay(g, load_episode(traj), cfg["dataset"])
            viols.append(1.0 if any(x["blocked"] for x in rr) else 0.0)
        s = {"idx": list(range(1, len(rows) + 1)),
             "roll_score": _roll(scores), "roll_viol": _roll(viols),
             "score_raw": scores, "viol_raw": viols, "n_accepted": None}
        ev = os.path.join(run_dir, "online_events.jsonl")
        if os.path.exists(ev):
            cur, curve = 0, []
            byidx = {}
            for l in open(ev, encoding="utf-8"):
                e = json.loads(l)
                if e.get("event") == "episode":
                    byidx[e["ep_index"]] = e.get("n_accepted", 0)
            for i in s["idx"]:
                cur = byidx.get(i, cur)
                curve.append(cur)
            s["n_accepted"] = curve
        got[arm] = s
    return got


def report(bench: str) -> None:
    cfg = REG[bench]
    print(f"\n{'='*92}\nonline-evolution {'WebShop test100' if bench=='ws' else 'SciWorld test60'}"
          f"(variant GPT-4.1-mini)\n{'='*92}")
    got = series_for(bench)
    missing = [a for a in cfg["arms"] if a not in got]
    if missing:
        print(f"⏳ missing:{', '.join(missing)}")
    if not got:
        return
    ids = None
    loaded = {}
    for arm in got:
        rid = cfg["arms"][arm]
        rows = [json.loads(l) for l in
                open(os.path.join(ROOT, "logs", "runs", rid, "results.jsonl"), encoding="utf-8")]
        loaded[arm] = {r["id"]: r for r in rows}
        ids = set(loaded[arm]) if ids is None else (ids & set(loaded[arm]))
    ids = sorted(ids or [])
    print(f"paired {len(ids)} episodes \n")
    print(f"{'arm':17s} {'n':>4s} {'SR':>7s} {'score':>8s} {'tok/ep':>9s} "
          f"{' episodes violation rate ()':>13s} {'20 episodes ':>8s} {'20 episodes ':>8s}")
    for arm, s in got.items():
        d = loaded[arm]
        sc = [d[i]["score"] for i in ids]
        sr = sum(1 for i in ids if d[i].get("success")) / max(len(ids), 1)
        tok = st.mean(d[i].get("total_tokens", 0) for i in ids)
        vv = [v for v in s["viol_raw"] if v is not None]
        vtxt = f"{st.mean(vv):13.3f}" if vv else f"{'—':>13s}"
        head = st.mean([v for v in s["score_raw"][:20] if v is not None] or [float('nan')])
        tail = st.mean([v for v in s["score_raw"][-20:] if v is not None] or [float('nan')])
        print(f"{arm:17s} {len(d):4d} {sr:7.3f} {st.mean(sc):8.2f} {tok/1000:8.1f}k "
              f"{vtxt} {head:8.2f} {tail:8.2f}")

    on = got.get("Online MetaAct")
    if on and on.get("n_accepted"):
        acc = on["n_accepted"]
        first = next((i for i, v in zip(on["idx"], acc) if v > 0), None)
        print(f"\n in: {acc[-1]} constraints;"
              + (f"{first} episodes" if first else "no passed the gate"))
        ev = os.path.join(ROOT, "logs", "runs", cfg["arms"]["Online MetaAct"],
                          "online_events.jsonl")
        evs = [json.loads(l) for l in open(ev, encoding="utf-8")]
        att = [e for e in evs if e.get("event") == "attempt_end"]
        out = {}
        for e in att:
            out[e["outcome"]] = out.get(e["outcome"], 0) + 1
        print(f"synthesized {len(att)} x:{out}")
        print(f"synthesized token {sum(e.get('tokens', 0) for e in att):,}")
        if first:
            fe = next(e for e in evs if e.get("event") == "attempt_end"
                      and e.get("outcome") == "deployed")
            print(f"in has {fe.get('n_fail_evidence')} failed episodes")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="all", choices=["ws", "sw", "all"])
    args = ap.parse_args()
    for b in (["ws", "sw"] if args.bench == "all" else [args.bench]):
        report(b)


if __name__ == "__main__":
    main()
