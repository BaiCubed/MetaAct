from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .rpms_rules import active_rules, goal_family

THETA = 0.5
MAX_INJECT = 6
W_CRITICAL = 2.0

_INVALID_PAT = re.compile(
    r"no known action matches|nothing happens|invalid action|that's not something",
    re.I)

_TC_INVALID_PAT = re.compile(r"^could not ", re.I)

_VERB_PAT = re.compile(
    r"^(teleport|go|move|pick up|put down|put|take|open|close|activate|deactivate|"
    r"use|mix|focus|read|look|wait|connect|disconnect|dunk|pour|eat|drink|flush|"
    r"search\[|click\[|inventory|examine)\b", re.I)


_PRODUCT_ID = re.compile(r"^click\[\s*b[0-9a-z]{9}\s*\]$", re.I)


def goal_signature(dataset: str, task: Dict[str, Any]) -> Tuple[str, str, str]:
    tt = task.get("task_type", "?")
    toks = re.findall(r"[a-z]{4,}", (task.get("goal") or tt).lower())
    if dataset == "webshop":
        stop = {"find", "looking", "want", "need", "please", "would", "like", "buy",
                "purchase", "search", "with", "that", "this", "från", "shopping"}
        core = [t for t in toks if t not in stop]
        head = " ".join(core[:2]) or "webshop"
        return (head, "webshop", " ".join(core[:10]))
    return (tt, goal_family(dataset, tt), " ".join(toks[:8]))


def _goal_from_obs(obs: str) -> str:
    o = obs or ""
    m = re.search(r"your task is to:?\s*(.+)", o, re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"instruction:\s*(?:\[SEP\]\s*)?(.+?)(?:\s*\[SEP\]|$)", o, re.I | re.S)
    if m:
        return m.group(1).strip()
    return ""


_TC_VERB_PAT = re.compile(r"^(craft|get|inventory)\b", re.I)

_ALF_VERB_PAT = re.compile(
    r"^(go to|take|put|place|move|open|close|toggle|heat|cool|clean|use|examine|"
    r"look|inventory|slice)\b", re.I)


def _looks_like_action(act: str, dataset: str = "") -> bool:
    a = (act or "").strip()
    if not a:
        return False
    if dataset in ("textcraft", "tc"):
        return len(a) <= 100 and bool(_TC_VERB_PAT.match(a))
    if dataset in ("alfworld", "alf"):
        return len(a) <= 60 and bool(_ALF_VERB_PAT.match(a))
    return len(a) <= 60 and bool(_VERB_PAT.match(a))


# ================================================================ BeliefState
class Belief:

    def __init__(self, dataset: str):
        self.dataset = dataset
        self.room = "unknown"
        self.inventory: List[str] = []
        self.flags: List[str] = []
        self.progress = 0
        self.page = "search"         # WebShop
        self.selected: List[str] = []
        self.focused = False
        self.last_obs_repeat = 0
        self._prev_obs = ""

    def update(self, action: str, obs: str) -> None:
        a, o = (action or "").strip().lower(), (obs or "").strip()
        if o and o == self._prev_obs:
            self.last_obs_repeat += 1
        else:
            self.last_obs_repeat = 0
        self._prev_obs = o

        if self.dataset == "webshop":
            self._update_ws(a, o)
        elif self.dataset in ("textcraft", "tc"):
            self._update_tc(a, o)
        elif self.dataset in ("alfworld", "alf"):
            self._update_alf(a, o)
        else:
            self._update_sw(a, o)

    def _update_alf(self, a: str, o: str) -> None:
        if _INVALID_PAT.search(o):
            return
        m = re.match(r"go to (?:the )?(.+)", a)
        if m:
            self.room = m.group(1).strip()
            return
        m = re.match(r"take (?:the )?(.+?) from (?:the )?.+$", a)
        if m:
            item = m.group(1).strip()
            if item not in self.inventory:
                self.inventory.append(item)
            return
        m = re.match(r"(?:put|place|move) (?:the )?(.+?) (?:in/on|into|onto|in|on|to) ", a)
        if m:
            item = m.group(1).strip()
            self.inventory = [i for i in self.inventory if i != item]
            self.progress += 1
            return
        m = re.match(r"(heat|cool|clean) (?:the )?(.+?) with ", a)
        if m:
            flag = f"{m.group(1)}_done"
            if flag not in self.flags:
                self.flags.append(flag)
                self.progress += 1
            return
        if re.match(r"(?:use|toggle) ", a):
            if "light_on" not in self.flags:
                self.flags.append("light_on")
                self.progress += 1

    def _update_sw(self, a: str, o: str) -> None:
        m = re.match(r"teleport to (?:the )?(.+)", a)
        if m and not _INVALID_PAT.search(o):
            self.room = m.group(1).strip()
        m = re.match(r"(?:pick up|take) (?:the )?(.+?)(?: from .*)?$", a)
        if m and not _INVALID_PAT.search(o):
            item = m.group(1).strip()
            if item not in self.inventory:
                self.inventory.append(item)
        m = re.match(r"(?:put down|drop) (?:the )?(.+)", a)
        if m and not _INVALID_PAT.search(o):
            self.inventory = [i for i in self.inventory if i != m.group(1).strip()]
        if a.startswith("focus on") and not _INVALID_PAT.search(o):
            self.focused = True
            self.flags.append("focus_used")
            self.progress += 1
        if a.startswith("activate") and not _INVALID_PAT.search(o):
            self.flags.append("device_activated")
            self.progress += 1
        for kw in ("is now boiling", "is now frozen", "has melted", "is now a gas",
                   "is now a liquid", "is now a solid"):
            if kw in o.lower():
                self.flags.append(kw.replace(" ", "_"))
                self.progress += 1

    def _update_tc(self, a: str, o: str) -> None:
        if _TC_INVALID_PAT.search(o):
            return
        m = re.match(r"crafted (\d+) (\S+)", o, re.I)
        if m:
            item = m.group(2).replace("minecraft:", "").replace("_", " ")
            if item not in self.inventory:
                self.inventory.append(item)
            self.progress += 1
            return
        m = re.match(r"got (\d+) (.+)", o, re.I)
        if m:
            item = m.group(2).strip()
            if item not in self.inventory:
                self.inventory.append(item)

    def _update_ws(self, a: str, o: str) -> None:
        low = o.lower()
        if a.startswith("search["):
            self.page = "results"
        elif a.startswith("click["):
            what = a[6:-1].strip()
            if what in ("description", "features", "reviews"):
                self.page = what
            elif what == "< prev":
                self.page = "item"
            elif what == "back to search":
                self.page = "search"
                self.selected = []
            elif what == "buy now":
                self.page = "bought"
            elif re.fullmatch(r"b[0-9a-z]{9}", what):
                self.page = "item"
                self.progress += 1
            else:
                if what not in self.selected:
                    self.selected.append(what)
        if "[button] buy now [button]" in low:
            if self.page in ("description", "features", "reviews"):
                self.page = "item"

    def signature(self) -> Tuple:
        if self.dataset == "webshop":
            return ("ws", self.page, bool(self.selected))
        if self.dataset in ("textcraft", "tc"):
            return ("tc", len(self.inventory), self.progress)
        if self.dataset in ("alfworld", "alf"):
            return ("alf", self.room, bool(self.inventory))
        return ("sw", self.room, bool(self.inventory))

    def render(self) -> str:
        if self.dataset in ("textcraft", "tc"):
            return (f"\n[Current State]\n"
                    f"Holding: {', '.join(self.inventory) or 'nothing'}\n"
                    f"Progress: {self.progress} item(s) crafted\n")
        if self.dataset == "webshop":
            return (f"\n[Current State]\nPage: {self.page}\n"
                    f"Options already selected: {', '.join(self.selected) or 'none'}\n"
                    f"Progress: {self.progress} sub-goal(s) done\n")
        if self.dataset in ("alfworld", "alf"):
            return (f"\n[Current State]\nAt: {self.room}\n"
                    f"Holding: {', '.join(self.inventory) or 'nothing'}\n"
                    f"State flags: {', '.join(sorted(set(self.flags))) or 'none'}\n"
                    f"Progress: {self.progress} sub-goal(s) done\n")
        return (f"\n[Current State]\nRoom: {self.room}\n"
                f"Holding: {', '.join(self.inventory) or 'nothing'}\n"
                f"Focus used: {'YES - irreversible' if self.focused else 'no'}\n"
                f"State flags: {', '.join(sorted(set(self.flags))) or 'none'}\n"
                f"Progress: {self.progress} sub-goal(s) done\n")


# ================================================================ Memory
class Memory:

    def __init__(self, path: str = ""):
        self.path = path
        self.entries: List[Dict[str, Any]] = []
        if path and os.path.exists(path):
            self.entries = [json.loads(l) for l in open(path, encoding="utf-8")]

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for e in self.entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def add(self, e: Dict[str, Any]) -> bool:
        key = (e["kind"], e["text"])
        for x in self.entries:
            if (x["kind"], x["text"]) == key:
                x["count"] = x.get("count", 1) + 1
                return False
        e.setdefault("count", 1)
        self.entries.append(e)
        return True

    def retrieve(self, gsig: Tuple[str, str, str]) -> List[Dict[str, Any]]:
        out = []
        for e in self.entries:
            s = self._score(gsig, tuple(e["gsig"]))
            if s >= THETA:
                w = W_CRITICAL if e["kind"] == "CRITICAL_FAILURE" else 1.0
                out.append((s * w, e))
        out.sort(key=lambda t: -t[0])
        return [e for _, e in out]

    @staticmethod
    def _score(a: Tuple, b: Tuple) -> float:
        s = 0.0
        if a[0] == b[0]:
            s += 0.6
        elif a[1] == b[1]:
            s += 0.4
        toks_a, toks_b = set(a[2].split()), set(b[2].split())
        if toks_a and toks_b:
            s += 0.4 * len(toks_a & toks_b) / len(toks_a | toks_b)
        return s

    @staticmethod
    def scf(cands: List[Dict[str, Any]], ssig: Tuple) -> List[Dict[str, Any]]:
        keep = []
        for e in cands:
            es = tuple(e["ssig"])
            if es[0] != ssig[0]:
                continue
            if es[0] == "sw":
                if bool(es[2]) != bool(ssig[2]):
                    continue
                if es[1] not in ("unknown", ssig[1]):
                    continue
            elif es[0] == "alf":
                if bool(es[2]) != bool(ssig[2]):
                    continue
                if es[1] not in ("unknown", ssig[1]):
                    continue
            else:
                if es[1] != ssig[1]:
                    continue
            keep.append(e)
        return keep

    @staticmethod
    def arbitrate(entries: List[Dict[str, Any]], rules_text: str,
                  belief: Belief) -> List[str]:
        out: List[str] = []
        for e in entries[:MAX_INJECT]:
            txt, act = e["text"], (e.get("action") or "").lower()
            if belief.dataset == "webshop":
                if act.startswith("click[buy now") and belief.page in (
                        "description", "features", "reviews"):
                    continue
            elif belief.dataset in ("alfworld", "alf"):
                if act.startswith("take ") and belief.inventory:
                    continue
            else:
                if act.startswith("focus") and belief.focused:
                    continue
            tag = ""
            if e["kind"] in ("FAILURE", "CRITICAL_FAILURE"):
                tag = " [CRITICAL]" if e["kind"] == "CRITICAL_FAILURE" else ""
            elif e["kind"] == "SUCCESS" and belief.progress == 0:
                tag = " [WARNING: recorded mid-episode; verify preconditions first]"
            out.append(f"- {txt}{tag}")
        return out


def extract_entries(dataset: str, task: Dict[str, Any], trajectory: List[Tuple[str, str]],
                    score: float, success: bool) -> List[Dict[str, Any]]:
    gsig = list(goal_signature(dataset, task))
    tt = task.get("task_type", "?")
    out: List[Dict[str, Any]] = []

    belief = Belief(dataset)
    n = len(trajectory)
    prev_obs = None
    for i, (act, obs) in enumerate(trajectory):
        ssig = list(belief.signature())
        invalid = bool(_INVALID_PAT.search(obs)) or (
            dataset in ("textcraft", "tc") and bool(_TC_INVALID_PAT.search(obs))
        ) or (prev_obs is not None and obs.strip() == prev_obs)
        prev_obs = obs.strip()

        if invalid and _looks_like_action(act, dataset):
            out.append({
                "kind": "FAILURE", "gsig": gsig, "ssig": ssig, "action": act,
                "text": f"'{act}' returned no effect here => its precondition was not met "
                        f"(state: {ssig[1]}). Satisfy the precondition or choose another action."})
        if (dataset != "webshop" and act.lower().startswith("focus on")
                and not invalid and i >= n - 2 and score < 10):
            out.append({
                "kind": "CRITICAL_FAILURE", "gsig": gsig, "ssig": ssig, "action": act,
                "text": f"'{act}' ended the '{tt}' episode immediately with score "
                        f"{score:.0f}: focus is irreversible, so verify the object is the "
                        f"one the task names before focusing."})
        belief.update(act, obs)
        if (score >= 50 and not invalid and _looks_like_action(act, dataset)
                and not _PRODUCT_ID.match(act.strip())
                and belief.signature() != tuple(ssig)):
            out.append({
                "kind": "SUCCESS", "gsig": gsig, "ssig": ssig, "action": act,
                "text": f"from {ssig[1]}{'/holding' if ssig[2] else '/empty-handed'}: "
                        f"'{act}' advanced the task."})

    if success and trajectory:
        seq = " -> ".join(("click[<product>]" if _PRODUCT_ID.match(a.strip()) else a)
                          for a, _ in trajectory[:8] if _looks_like_action(a, dataset))
        out.append({"kind": "SCHEMA", "gsig": gsig, "ssig": ["*", "unknown", False],
                    "action": "", "confidence": 1.0,
                    "text": f"Verified opening for '{tt}': {seq}"})
    return out


# ================================================================ runner
def run_rpms(task: Dict[str, Any], cfg: Dict[str, Any], llm: Any, env: Any,
             max_turns: int = 50) -> Dict[str, Any]:
    from .embodied import run_react_style

    dataset = task.get("dataset", "sciworld")
    tt = task.get("task_type", "?")
    use_rules = cfg.get("_rpms_rules", True)
    mem_path = cfg.get("_rpms_memory") or ""
    learning = bool(cfg.get("_rpms_learn"))

    mem = Memory(mem_path) if mem_path else None
    belief = Belief(dataset)
    rules_text = active_rules(dataset, tt) if use_rules else ""
    _g = {"goal": task.get("goal") or "", "sig": goal_signature(dataset, task)}

    inject_mem = mem is not None and not learning

    def step_hook(turn: int, last_action: str, last_obs: str) -> str:
        if turn == 1 and not _g["goal"]:
            _g["goal"] = _goal_from_obs(last_obs)
            _g["sig"] = goal_signature(dataset, {**task, "goal": _g["goal"]})
        if turn > 1:
            belief.update(last_action, last_obs)
        gsig = _g["sig"]

        blocks = []
        if use_rules:
            blocks.append(rules_text)
        blocks.append(f"\n[Task Goal]\nGoal type: {tt}\nFamily: {gsig[1]}\n")
        blocks.append(belief.render())
        if inject_mem:
            cands = mem.retrieve(gsig)
            filt = Memory.scf(cands, belief.signature())
            lines = Memory.arbitrate(filt, rules_text, belief)
            if lines:
                blocks.append("\n[RETRIEVED EXPERIENCE - filtered by current state]\n"
                              + "\n".join(lines) + "\n")
        return "".join(blocks)

    out = run_react_style(task, cfg, llm, env, mode="act", max_turns=max_turns,
                          step_hook=step_hook)

    if learning and mem is not None:
        try:
            _sc = getattr(env, "score", None)
            score = float(_sc) if _sc is not None else (
                100.0 if out.get("success") else 0.0)
            task_g = {**task, "goal": out.get("goal") or _g["goal"] or task.get("goal", "")}
            ents = extract_entries(dataset, task_g, out.get("trajectory") or [],
                                   score, bool(out.get("success")))
            added = sum(1 for e in ents if mem.add(e))
            mem.save()
            print(f"  [rpms-learn] +{added} new entries (total {len(mem.entries)})")
        except Exception as e:
            print(f"  [rpms] memory update skipped: {type(e).__name__}: {e}")

    return out
