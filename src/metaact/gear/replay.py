from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

_NAV_BTN = {"back to search", "< prev", "next >"}


def load_episode(nodes_path: str) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for line in open(nodes_path, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    goal, success = "", False
    txt = nodes_path.replace(".nodes.jsonl", ".txt")
    if os.path.exists(txt):
        with open(txt, encoding="utf-8") as f:
            for _ in range(2):
                ln = f.readline()
                if ln.startswith("GOAL:"):
                    goal = ln[5:].strip()
                elif ln.startswith("SUCCESS:"):
                    success = ln.split(":", 1)[1].strip() == "True"
    if not goal and rows:
        obs0 = rows[0].get("nodes", {}).get("env_observer", "")
        m = re.search(r"GOAL:\s*(.+)", obs0)
        if m:
            goal = m.group(1).strip()
    ep_id = os.path.basename(nodes_path).replace(".nodes.jsonl", "")
    return {"id": ep_id, "goal": goal, "success": success, "rows": rows,
            "path": nodes_path}


_SW_ROOM_PATS = (
    re.compile(r"you teleport to the (.+?)\.", re.I),
    re.compile(r"this room is called the (.+?)\.", re.I),
)


def _sw_room_bookkeeping(memory: Dict[str, Any], obs: str) -> None:
    for p in _SW_ROOM_PATS:
        m = p.search(obs or "")
        if m:
            room = m.group(1).strip().lower()
            memory["_gear_room"] = room
            if "_gear_rooms_post_anchor" in memory and room != memory.get("_gear_anchor_room"):
                memory["_gear_rooms_post_anchor"].add(room)
            return


def _ws_click_bookkeeping(memory: Dict[str, Any], action: str) -> None:
    a = (action or "").strip().lower()
    m = re.match(r"click\[(.+)\]", a)
    if a.startswith("search["):
        memory["_gear_done_actions"] = []
    elif m:
        btn = m.group(1).strip()
        if btn in _NAV_BTN or re.fullmatch(r"[a-z0-9]{10}", btn):
            memory["_gear_done_actions"] = []
        else:
            done = memory.setdefault("_gear_done_actions", [])
            if btn not in done:
                done.append(btn)


_TC_FAIL_PAT = re.compile(r"^could not ", re.I)


def _tc_action_bookkeeping(memory: Dict[str, Any], action: str, obs: str) -> None:
    done = memory.setdefault("_gear_done_actions", [])
    a = (action or "").strip().lower()
    if not a:
        return
    _tc_resource_bookkeeping(memory, a, obs)
    if _TC_FAIL_PAT.match((obs or "").strip()):
        if a not in done:
            done.append(a)
    else:
        done.clear()


_TC_RES_INV = re.compile(r"^Inventory:\s*(.*)$")
_TC_RES_ITEM = re.compile(r"\[([^\]]+)\]\s*\((\d+)\)")
_TC_RES_GOT = re.compile(r"^Got\s+(\d+)\s+(.+)$")
_TC_RES_CRAFTED = re.compile(r"^Crafted\s+(\d+)\s+(?:minecraft:)?(\S+)")
_TC_RES_USING = re.compile(r"\busing\b(.*)$", re.IGNORECASE)
_TC_RES_REQ = re.compile(r"(\d+)\s+([a-z_][a-z_ ]*?)(?=\s*,|\s*$)", re.IGNORECASE)


def _tc_norm_item(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower().replace("_", " "))


def _depl(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _tc_key(s: str) -> str:
    n = _tc_norm_item(s)
    if not n:
        return ""
    parts = n.split(" ")
    parts[-1] = _depl(parts[-1])
    return " ".join(parts)


def parse_required(action: str, marker: str = "using") -> List[Tuple[int, str]]:
    m = re.search(r"\b" + re.escape(marker) + r"\b(.*)$", action or "", re.IGNORECASE)
    if not m:
        return []
    return [(int(n), _tc_norm_item(nm)) for n, nm in _TC_RES_REQ.findall(m.group(1))]


def matching_keys(res: Dict[str, int], name: str) -> List[str]:
    n = _tc_key(name)
    if not n:
        return []
    exact = [k for k in res if _tc_key(k) == n]
    if exact:
        return exact
    return [k for k in res if _tc_key(k).endswith(" " + n)]


def match_stock(res: Dict[str, int], name: str) -> int:
    return sum(int(res[k]) for k in matching_keys(res, name))


def exact_stock(res: Dict[str, int], name: str) -> int:
    n = _tc_key(name)
    return sum(int(v) for k, v in res.items() if _tc_key(k) == n)


def variant_keys(res: Dict[str, int], name: str) -> List[str]:
    n = _tc_key(name)
    if not n:
        return []
    ks = [k for k in res if _tc_key(k) != n and _tc_key(k).endswith(" " + n)]
    return sorted(ks, key=lambda x: -int(res[x]))


def parse_acquired(obs: str) -> Optional[Tuple[int, str]]:
    o = (obs or "").strip()
    for pat in (_TC_RES_GOT, _TC_RES_CRAFTED):
        m = pat.match(o)
        if m:
            return int(m.group(1)), _tc_key(m.group(2))
    return None


_TC_QTY = re.compile(r"^\s*(\d+)\s+(.+)$")


def parse_quantity(action: str, verb: str = "get") -> Optional[Tuple[int, str]]:
    a = (action or "").strip()
    if verb and not a.lower().startswith(verb.lower()):
        return None
    m = _TC_QTY.match(a[len(verb):])
    if not m:
        return None
    return int(m.group(1)), _tc_norm_item(m.group(2))


_QTY_TOK = re.compile(r"\b\d+\s+")


def canon_command(cmd: str, keep_qty: bool = False) -> str:
    c = (cmd or "").lower().replace("minecraft:", "").replace("_", " ")
    c = re.sub(r"\s+", " ", c).strip()
    if not keep_qty:
        c = _QTY_TOK.sub("", c)
    c = " ".join(_depl(w) for w in c.split(" "))
    if " using " in c:
        head, tail = c.split(" using ", 1)
        parts = sorted(p.strip() for p in tail.split(",") if p.strip())
        c = head.strip() + " using " + ", ".join(parts)
    return c


def is_redundant_observation(memory: Dict[str, Any], action: str,
                             observe_actions: Tuple[str, ...] = ("inventory",)) -> bool:
    if (action or "").strip().lower() not in observe_actions:
        return False
    res = memory.get("_gear_resources") or {}
    if not res or memory.get("_gear_res_dirty"):
        return False
    return any(int(v) > 0 for v in res.values())


def is_redundant_acquisition(memory: Dict[str, Any], action: str,
                             verb: str = "get") -> bool:
    res = memory.get("_gear_resources") or {}
    if not res or memory.get("_gear_res_dirty"):
        return False
    q = parse_quantity(action, verb)
    if not q:
        return False
    want, item = q
    return exact_stock(res, item) >= want


def _tc_resource_bookkeeping(memory: Dict[str, Any], action: str, obs: str) -> None:
    res: Dict[str, int] = memory.setdefault("_gear_resources", {})
    obs_s = (obs or "").strip()
    m = _TC_RES_INV.match(obs_s)
    if m:
        snap = {_tc_norm_item(k): int(v) for k, v in _TC_RES_ITEM.findall(m.group(1))}
        res.clear()
        res.update(snap)
        memory["_gear_res_dirty"] = False
        return
    m = _TC_RES_GOT.match(obs_s)
    if m:
        k = _tc_norm_item(m.group(2))
        res[k] = res.get(k, 0) + int(m.group(1))
        return
    m = _TC_RES_CRAFTED.match(obs_s)
    if m:
        for need, nm in parse_required(action, "using"):
            left = need
            cands = matching_keys(res, nm)
            for k in sorted(cands, key=lambda x: -res[x]):
                if left <= 0:
                    break
                take = min(res[k], left)
                res[k] -= take
                left -= take
            if left > 0:
                memory["_gear_res_dirty"] = True
        k = _tc_norm_item(m.group(2))
        res[k] = res.get(k, 0) + int(m.group(1))


def replay(guard: Callable, episode: Dict[str, Any],
           dataset: str = "sciworld",
           admissible: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    memory: Dict[str, Any] = {}
    hist: List[Tuple[str, str]] = []
    out: List[Dict[str, Any]] = []
    goal = episode.get("goal", "")
    if admissible is None:
        admissible = episode.get("admissible")
    for r in episode.get("rows", []):
        action = (r.get("action") or "").strip()
        obs = (r.get("obs") or "").strip()
        if not action:
            continue
        memory["_gear_history"] = hist
        gate = guard(action, goal, memory, admissible)
        prev_obs = hist[-1][1] if hist else None
        changed = bool(obs) and obs != prev_obs and obs != "Nothing happens."
        if dataset in ("textcraft", "tc") and _TC_FAIL_PAT.match(obs):
            changed = False
        redundant = (dataset in ("textcraft", "tc")
                     and (is_redundant_acquisition(memory, action)
                          or is_redundant_observation(memory, action)))
        if redundant:
            changed = False
        out.append({"step": r.get("step"), "action": action, "obs": obs[:120],
                    "changed": changed, "redundant": redundant,
                    "blocked": bool(getattr(gate, "blocked", False)),
                    "message": getattr(gate, "message", "")})
        if dataset in ("sciworld", "scienceworld"):
            if action.lower().startswith("focus on") and obs.lower().startswith("you focus on"):
                memory.setdefault("focused", []).append(action[8:].strip())
                memory["_gear_anchor_room"] = memory.get("_gear_room")
                memory["_gear_rooms_post_anchor"] = set()
            _sw_room_bookkeeping(memory, obs)
        elif dataset == "webshop":
            _ws_click_bookkeeping(memory, action)
        elif dataset in ("textcraft", "tc"):
            _tc_action_bookkeeping(memory, action, obs)
        hist = hist + [(action, obs)]
    return out


def compare(guard_a: Callable, guard_b: Callable, episode: Dict[str, Any],
            dataset: str = "sciworld") -> Dict[str, Any]:
    ra = replay(guard_a, episode, dataset)
    rb = replay(guard_b, episode, dataset)
    n = min(len(ra), len(rb))
    tp = sum(1 for i in range(n) if ra[i]["blocked"] and rb[i]["blocked"])
    fp = sum(1 for i in range(n) if ra[i]["blocked"] and not rb[i]["blocked"])
    fn = sum(1 for i in range(n) if not ra[i]["blocked"] and rb[i]["blocked"])
    tn = n - tp - fp - fn
    return {"id": episode.get("id"), "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "synth_blocks": [r for r in ra if r["blocked"]],
            "oracle_blocks": [r for r in rb if r["blocked"]]}
