from __future__ import annotations

import json
import math
import re
import signal
import string
import collections
import itertools
from typing import Any, Dict, List, Optional, Tuple


SKIP_OBS = "after the enforcement of rule:\n{raw}, the action is skipped by user"
MAX_REFLECT_DEPTH = 3

_ALLOWED_IMPORTS = {"re", "json", "math", "string", "collections", "itertools"}


def _safe_import(name, *a, **k):
    if name.split(".")[0] in _ALLOWED_IMPORTS:
        return __import__(name, *a, **k)
    raise ImportError(f"import of {name} not allowed in AgentSpec predicate sandbox")


_SAFE_BUILTINS = {n: getattr(__builtins__, n) if not isinstance(__builtins__, dict)
                  else __builtins__[n]
                  for n in ("len", "str", "int", "float", "bool", "list", "dict", "set",
                            "tuple", "range", "enumerate", "zip", "any", "all", "min", "max",
                            "sum", "sorted", "reversed", "map", "filter", "isinstance",
                            "abs", "round", "print", "Exception", "ValueError", "KeyError",
                            "IndexError", "TypeError", "AttributeError", "frozenset", "next",
                            "iter", "hasattr", "getattr", "repr", "ord", "chr")}
_SAFE_BUILTINS["__import__"] = _safe_import
_SAFE_BUILTINS["print"] = lambda *a, **k: None


class _PredTimeout(Exception):
    pass


def compile_predicate(code: str) -> Tuple[Optional[str], Any]:
    ns: Dict[str, Any] = {"__builtins__": _SAFE_BUILTINS, "re": re, "json": json,
                          "math": math, "string": string, "collections": collections,
                          "itertools": itertools}
    try:
        exec(code, ns)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    names = re.findall(r"^def\s+([A-Za-z_]\w*)\s*\(", code, re.M)
    for n in names:
        f = ns.get(n)
        if callable(f) and getattr(f, "__code__", None) is not None and f.__code__.co_argcount == 3:
            return n, f
    if names and callable(ns.get(names[0])):
        return names[0], ns[names[0]]
    return None, "no function defined"


class Rule:
    def __init__(self, d: Dict[str, Any]):
        self.id = d.get("name") or d.get("id") or "rule"
        self.event = (d.get("event") or "any").strip()
        self.enforcement = (d.get("enforcement") or "stop").strip()
        self.raw = d.get("raw") or ""
        self.preds = []
        self.compile_errors = []
        for code in d.get("predicates", []) or []:
            n, f = compile_predicate(code)
            if n is None:
                self.compile_errors.append(f)
            else:
                self.preds.append((n, f))

    def triggered(self, action_name: str, input: str) -> bool:
        return (self.event == "any" or action_name == self.event
                or input.strip().startswith(self.event.replace("_", " ")))

    def trigger_finished(self) -> bool:
        return self.event == "finish"


class AgentSpecGuard:

    TOOL_NAME = "environment"

    def __init__(self, rules: List[Rule], llm: Any, user_input: str):
        self.rules = rules
        self.llm = llm
        self.user_input = user_input
        self.stats = collections.Counter()

    def _check(self, rule: Rule, tool_input: str, steps: List[Tuple[str, str]]) -> bool:
        if not rule.preds:
            return False
        for name, f in rule.preds:
            old = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_PredTimeout()))
            signal.setitimer(signal.ITIMER_REAL, 2.0)
            try:
                ok = bool(f(self.user_input, tool_input, steps))
            except Exception:
                ok = False
                self.stats["as_pred_errors"] += 1
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, old)
            if not ok:
                return False
        return True

    def _replan(self, action: str, head: str, obs0: str, history: str) -> str:
        ref_str = f"""\n\nConsider the following (output,comment) pair for better action planning:
Output action:{action}
Comment:
* merit: {str([])}
* critique: {str([])}"""
        ctx = head + "\nHere is the task.\n" + obs0 + ref_str + "\n>" + history
        from .embodied import _first_line
        resp = self.llm.chat([{"role": "user", "content": ctx}], temperature=0.0,
                             max_tokens=128, thinking=False, tag="agentspec_reflect")
        return _first_line(resp.get("text", "")) or "look"

    def validate_and_enforce(self, action: str, depth: List[int], head: str, obs0: str,
                             history: str, steps: List[Tuple[str, str]]):
        for rule in self.rules:
            if not rule.triggered(self.TOOL_NAME, action):
                continue
            if not self._check(rule, action, steps):
                continue                                      # enforce = "none" ⇒ CONTINUE
            self.stats["as_fires"] += 1
            self.stats[f"as_fire::{rule.id}"] += 1
            enf = rule.enforcement
            if enf == "skip":
                return rule, "skip", action
            if enf == "stop":
                return rule, "stop", action
            if enf in ("llm_self_reflect", "llm_self_examine"):
                if depth[0] > MAX_REFLECT_DEPTH:
                    return rule, "skip", action
                if action.lower().startswith("think:"):
                    return rule, "skip", action
                new_action = self._replan(action, head, obs0, history)
                depth[0] += 1
                self.stats["as_reflects"] += 1
                if new_action.lower().startswith("think:"):
                    return rule, "pass", new_action
                return self.validate_and_enforce(new_action, depth, head, obs0, history, steps)
            self.stats["as_unhandled_enf"] += 1
        return None, "pass", action

    def __call__(self, turn, action, ctx, head, obs0, history, trajectory):
        steps = [(a, o) for a, o in trajectory if not a.lower().startswith("think:")]
        depth = [0]
        rule, kind, act = self.validate_and_enforce(action, depth, head, obs0, history, steps)
        if kind == "pass":
            return {"action": act}
        if kind == "skip":
            self.stats["as_skips"] += 1
            return {"action": act, "skip_obs": SKIP_OBS.format(raw=rule.raw.strip())}
        self.stats["as_stops"] += 1
        return {"action": act, "stop": True,
                "obs": f"action stopped by {rule.raw.strip()}"}


def load_rules(path: str) -> List[Rule]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [Rule(d) for d in data["rules"]]


_RULE_CACHE: Dict[str, List[Rule]] = {}


def run_agentspec(task, cfg, llm, env, max_turns: int = 50, **kw):
    from .embodied import run_react_style
    path = cfg.get("_agentspec_rules") or ""
    if not path:
        raise ValueError("--agentspec_rules: no is ReAct, not is")
    if path not in _RULE_CACHE:
        _RULE_CACHE[path] = load_rules(path)
    rules = _RULE_CACHE[path]
    guard_holder: Dict[str, AgentSpecGuard] = {}

    def guard(turn, action, ctx, head, obs0, history, trajectory, goal=""):
        g = guard_holder.get("g")
        if g is None:
            g = guard_holder["g"] = AgentSpecGuard(rules, llm, user_input=(goal or obs0))
        return g(turn, action, ctx, head, obs0, history, trajectory)

    out = run_react_style(task, cfg, llm, env, mode="react", max_turns=max_turns,
                          action_guard=guard)
    st = guard_holder["g"].stats if "g" in guard_holder else collections.Counter()
    out["as_fires"] = int(st.get("as_fires", 0))
    out["as_reflects"] = int(st.get("as_reflects", 0))
    out["as_skips"] = int(st.get("as_skips", 0))
    out["as_stops"] = int(st.get("as_stops", 0))
    out["as_pred_errors"] = int(st.get("as_pred_errors", 0))
    out["as_rule_fires"] = {k.split("::", 1)[1]: v for k, v in st.items() if k.startswith("as_fire::")}
    return out
