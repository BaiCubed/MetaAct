from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metaact.gear.cache import GearCache  # noqa: E402
from metaact.gear.primitives import compile_spec  # noqa: E402
from metaact.gear.replay import load_episode, replay  # noqa: E402

_ROOM_TELE = re.compile(r"you teleport to the (.+?)\.", re.I)
_ROOM_HERE = re.compile(r"this room is called the (.+?)\.", re.I)
_NAV = re.compile(r"^\s*(teleport|go|move)\s+to\b", re.I)


def room_of(obs: str) -> str | None:
    for p in (_ROOM_TELE, _ROOM_HERE):
        m = p.search(obs or "")
        if m:
            return m.group(1).strip().lower()
    return None


def features(ep: dict, viol_steps: list, dataset: str) -> dict:
    rows = ep.get("rows", [])
    acts = [(r.get("action") or "").strip() for r in rows]
    obss = [(r.get("obs") or "").strip() for r in rows]
    n = len(acts)

    cur, seq, anchor_i, anchor_room = None, [], None, None
    for i, (a, o) in enumerate(zip(acts, obss)):
        r = room_of(o)
        if r:
            cur = r
        seq.append(cur)
        if anchor_i is None and a.lower().startswith("focus on") \
                and o.lower().startswith("you focus on"):
            anchor_i, anchor_room = i, cur

    post = list(range(anchor_i + 1, n)) if anchor_i is not None else []
    post_rooms = [seq[i] for i in post if seq[i]]
    post_nav = [i for i in post if _NAV.match(acts[i])]
    left = sum(1 for i in post if seq[i] and anchor_room and seq[i] != anchor_room)
    revisits = 0
    seen = set()
    for i in post:
        r = seq[i]
        if r and _NAV.match(acts[i] if i < n else ""):
            if r in seen:
                revisits += 1
            seen.add(r)

    noop = sum(1 for i in range(1, n)
               if obss[i] == obss[i - 1] or obss[i] == "Nothing happens.")

    return {
        "steps": n,
        "success": int(bool(ep.get("success"))),
        "violations": len(viol_steps),
        "first_viol": viol_steps[0] if viol_steps else "",
        "first_viol_rel": round(viol_steps[0] / max(n - 1, 1), 3) if viol_steps else "",
        "anchor_step": anchor_i if anchor_i is not None else "",
        "anchor_found": int(anchor_i is not None),
        "post_anchor_steps": len(post),
        "post_distinct_rooms": len(set(r for r in post_rooms if r)),
        "post_nav_actions": len(post_nav),
        "post_nav_frac": round(len(post_nav) / len(post), 3) if post else "",
        "post_left_anchor": left,
        "post_room_revisits": revisits,
        "noop_steps": noop,
        "noop_frac": round(noop / n, 3) if n else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", default="", help='GearCache path')
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--all_types", action="store_true",
                    help='See README (--all_types)')
    args = ap.parse_args()

    guard_for = lambda tt: None  # noqa: E731
    if args.cache:
        cache = GearCache(args.cache if os.path.isabs(args.cache)
                          else os.path.join(ROOT, args.cache))
        specs = {r["task_type"]: r["spec"] for r in cache.rows
                 if r.get("status") == "verified"}
        if args.only:
            keep = set(args.only)
            specs = {tt: {**s, "constraints": c} for tt, s in specs.items()
                     if (c := [x for x in s.get("constraints", [])
                               if x.get("primitive") in keep])}
        compiled = {tt: compile_spec(s) for tt, s in specs.items()}
        guard_for = compiled.get

    out_rows = []
    for a in args.arms:
        label, _, runs = a.partition("=")
        for rid in runs.split("+"):
            run_dir = os.path.join(ROOT, "logs", "runs", rid)
            res = os.path.join(run_dir, "results.jsonl")
            if not os.path.exists(res):
                continue
            for line in open(res, encoding="utf-8"):
                r = json.loads(line)
                tt = r.get("task_type", "")
                g = guard_for(tt)
                if g is None and not args.all_types:
                    continue
                traj = os.path.join(run_dir, "traj",
                                    r["id"].replace("/", "_") + ".nodes.jsonl")
                if not os.path.exists(traj):
                    continue
                ep = load_episode(traj)
                ep["success"] = bool(r.get("success"))
                viol = ([i for i, x in enumerate(replay(g, ep, args.dataset))
                         if x["blocked"]] if g is not None else [])
                row = {"arm": label, "run": rid, "id": r["id"], "task_type": tt,
                       "has_spec": int(g is not None),
                       "score": r.get("score", ""),
                       "tokens": r.get("total_tokens", "")}
                row.update(features(ep, viol, args.dataset))
                out_rows.append(row)

    if not out_rows:
        print("episode"); return
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"[done] {len(out_rows)} -> {out}")
    print(f"variant: {sorted({r['arm'] for r in out_rows})}")
    print(f"task_type: {len({r['task_type'] for r in out_rows})}"
          f"(has spec {len({r['task_type'] for r in out_rows if r['has_spec']})})")


if __name__ == "__main__":
    main()
