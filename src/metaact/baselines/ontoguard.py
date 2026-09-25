from __future__ import annotations

import collections
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

K_REFINE = 3

PHI_RULES = """Canonicalization rules:
- verb: the command words of the action in lower case (e.g. "pick up", "open", "go to", "search", "click", "craft").
- every object/location mention is normalized to its generic class noun: remove instance numbers and identifiers, keep only the head noun phrase naming the kind of thing (e.g. "drawer 3" -> "drawer", "a unknown E plant" -> "plant").
- use exactly the same normalization for actions and for states."""

PHI_ACTION_PROMPT = """You are a neural-symbolic trace parser for an interactive environment. Map each agent action to a canonical predicate verb(arg1, ...).
{rules}

Task: {task}
Actions:
{actions}

Output a JSON list with exactly one object per action, in order: {{"verb": "...", "args": ["...", ...]}}. Output JSON only."""

PHI_STATE_PROMPT = """You are a neural-symbolic trace parser for an interactive environment. Parse each observation into a structured state.
{rules}
- entities: every object or location mentioned as present (visible, in inventory, reachable, or named in the task).
- properties: [entity, property] pairs for actionable/static properties (e.g. open, closed, on, off, activated, empty, contains water).
- relations: [entity, relation, entity] triples (e.g. in, on, contains, connected to).
- states: [entity, lifecycle_state] pairs for stage-like states (e.g. seed, adult, reproducing; solid, liquid, gas; raw, cooked).

Task: {task}
Observations:
{observations}

Output a JSON list with exactly one object per observation, in order: {{"entities": [...], "properties": [[e, p], ...], "relations": [[e, r, e2], ...], "states": [[e, s], ...]}}. Output JSON only."""

PHI_STEP_PROMPT = """You are a neural-symbolic trace parser for an interactive environment.
{rules}
- entities: every object or location mentioned as present (visible, in inventory, reachable, or named in the task).
- properties: [entity, property] pairs for actionable/static properties (e.g. open, closed, on, off, activated, empty, contains water).
- relations: [entity, relation, entity] triples (e.g. in, on, contains, connected to).
- states: [entity, lifecycle_state] pairs for stage-like states (e.g. seed, adult, reproducing; solid, liquid, gas; raw, cooked).

Task: {task}
{obs_block}Candidate action: {action}

Output JSON only: {{"state": {{"entities": [...], "properties": [[e, p], ...], "relations": [[e, r, e2], ...], "states": [[e, s], ...]}}, "action": {{"verb": "...", "args": ["...", ...]}}}}{state_note}"""

COMPLETION_PROMPT = """For each entity below, retrieve commonsense knowledge as ConceptNet-style triplets (relations: CapableOf, UsedFor, HasProperty, ReceivesAction), filter them for relevance to this environment, and then list which of the environment's action verbs can sensibly be applied to that entity.
Environment action verbs: {verbs}
Entities: {entities}

Output JSON only: {{"<entity>": {{"triplets": [["<entity>", "<Relation>", "<concept>"], ...], "verbs": ["<verb>", ...]}}, ...}}"""


def norm(x: Any) -> str:
    s = str(x or "").lower().strip()
    s = re.sub(r"\b\d+\b", " ", s)
    s = re.sub(r"[^a-z0-9 \-'&./]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def proto_of(verb: str, args: List[str]) -> str:
    return f"{norm(verb)}({', '.join(norm(a) for a in args if norm(a))})"


def parse_json(text: str) -> Any:
    t = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except Exception:
        m2 = re.search(r"(\[.*\]|\{.*\})", t, re.S)
        if m2:
            return json.loads(m2.group(1))
        raise


class Belief:

    def __init__(self):
        self.entities: Set[str] = set()
        self.props: Dict[str, Set[str]] = {}
        self.rels: Dict[str, Set[Tuple[str, str]]] = {}
        self.states: Dict[str, str] = {}

    def update(self, st: Dict[str, Any]) -> None:
        st = st or {}
        for e in st.get("entities", []) or []:
            if norm(e):
                self.entities.add(norm(e))
        newp: Dict[str, Set[str]] = collections.defaultdict(set)
        for pr in st.get("properties", []) or []:
            if isinstance(pr, (list, tuple)) and len(pr) >= 2 and norm(pr[0]):
                newp[norm(pr[0])].add(norm(pr[1]))
        for e, ps in newp.items():
            self.props[e] = ps
            self.entities.add(e)
        newr: Dict[str, Set[Tuple[str, str]]] = collections.defaultdict(set)
        for r in st.get("relations", []) or []:
            if isinstance(r, (list, tuple)) and len(r) >= 3 and norm(r[0]):
                newr[norm(r[0])].add((norm(r[1]), norm(r[2])))
        for e, rs in newr.items():
            self.rels[e] = rs
            self.entities.add(e)
        for s in st.get("states", []) or []:
            if isinstance(s, (list, tuple)) and len(s) >= 2 and norm(s[0]):
                self.states[norm(s[0])] = norm(s[1])
                self.entities.add(norm(s[0]))

    def match(self, c: str) -> Optional[str]:
        c = norm(c)
        if not c:
            return None
        if c in self.entities:
            return c
        for e in self.entities:
            if c in e or e in c:
                return e
        return None

    def features(self, c: str) -> Set[str]:
        e = self.match(c)
        if e is None:
            return set()
        f = {"exists"}
        f |= {f"prop:{p}" for p in self.props.get(e, set())}
        f |= {f"rel:{r}" for r, _ in self.rels.get(e, set())}
        return f

    def lifecycle(self, c: str) -> Optional[str]:
        e = self.match(c)
        return self.states.get(e) if e else None


class OntoGuardChecker:
    def __init__(self, kb: Dict[str, Any], llm: Any, task_type: str, goal: str):
        self.kb = kb
        self.llm = llm
        self.task_type = task_type
        self.goal = goal
        gb = kb.get("g_beh", {})
        self.prereq: Dict[str, List[str]] = gb.get(task_type, {}) if isinstance(gb, dict) else {}
        self.free_flow: Set[str] = set(kb.get("free_flow", []))
        self.aff: Dict[str, Set[str]] = {k: set(v) for k, v in kb.get("e1_affordance", {}).items()}
        self.object_verbs: Set[str] = set(kb.get("object_verbs", []))
        self.pre: Dict[str, List[str]] = kb.get("e2_preconditions", {})
        self.life: Dict[str, List[str]] = kb.get("e3_lifecycle", {})
        self.belief = Belief()
        self.hist_protos: List[str] = []
        self.parsed_upto = -1
        self.obs0_parsed = False
        self.stats = collections.Counter()

    def phi_step(self, obs: Optional[str], action: str) -> Tuple[Optional[Dict], Tuple[str, List[str]]]:
        obs_block = f"Observation:\n{obs[:3000]}\n" if obs is not None else ""
        note = "" if obs is not None else "  (state may be {} since no new observation is given)"
        prompt = PHI_STEP_PROMPT.format(rules=PHI_RULES, task=self.goal, obs_block=obs_block,
                                        action=action, state_note=note)
        self.stats["og_parse_calls"] += 1
        r = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=700,
                          thinking=False, tag="ontoguard_phi")
        try:
            d = parse_json(r.get("text", ""))
            st = d.get("state") if isinstance(d, dict) else None
            a = d.get("action", {}) if isinstance(d, dict) else {}
            verb = str(a.get("verb", "")) or action.split(" ")[0]
            args = [str(x) for x in (a.get("args") or [])]
        except Exception:
            self.stats["og_parse_fail"] += 1
            st, verb, args = None, action.split(" ")[0], []
        return st, (norm(verb), [norm(x) for x in args if norm(x)])

    def completion(self, c: str) -> Set[str]:
        prompt = COMPLETION_PROMPT.format(verbs=json.dumps(sorted(self.object_verbs)),
                                          entities=json.dumps([c]))
        self.stats["og_completion_calls"] += 1
        r = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=500,
                          thinking=False, tag="ontoguard_completion")
        try:
            d = parse_json(r.get("text", ""))
            v = next(iter(d.values())) if isinstance(d, dict) and d else {}
            verbs = {norm(x) for x in (v.get("verbs") or [])}
        except Exception:
            verbs = set()
        self.aff[c] = verbs
        return verbs

    def check(self, verb: str, args: List[str]) -> Tuple[bool, str, str]:
        proto = proto_of(verb, args)
        if proto not in self.free_flow:
            missing = [p for p in self.prereq.get(proto, []) if p not in self.hist_protos]
            if missing:
                return False, "beh", (
                    f"Behavioral Constraint Violation. The [{proto}] action was attempted before its "
                    f"prerequisite action(s) {', '.join('[' + m + ']' for m in missing)}, violating the "
                    f"task-specific temporal dependency rules.")
        for i, c in enumerate(args):
            if verb in self.object_verbs:
                if c not in self.aff and self.belief.match(c) is not None:
                    self.completion(c)
                if c in self.aff and self.aff[c] and verb not in self.aff[c]:
                    return False, "env", (
                        f"Environmental Constraint Violation. The [{verb}] action failed affordance "
                        f"validation: the {c} entity does not support [{verb}] "
                        f"(supported: {', '.join(sorted(self.aff[c]))}).")
            req = self.pre.get(f"{verb}|{i}", [])
            if req:
                feats = self.belief.features(c)
                if "exists" in req and "exists" not in feats:
                    return False, "env", (
                        f"Environmental Constraint Violation. The [{verb}] action failed physical "
                        f"validation due to the non-existence of the {c} entity in state St.")
                known_props = any(f.startswith("prop:") for f in feats)
                for q in req:
                    if q == "exists":
                        continue
                    if q.startswith("prop:") and not known_props:
                        continue
                    if q.startswith("rel:") and not any(f.startswith("rel:") for f in feats):
                        continue
                    if q not in feats:
                        return False, "env", (
                            f"Environmental Constraint Violation. The [{verb}] action requires "
                            f"{q.split(':', 1)[1]} to hold for the {c} entity, which is not the case in state St.")
            allowed = self.life.get(f"{verb}|{i}|{c}")
            cur = self.belief.lifecycle(c)
            if allowed and cur and cur not in allowed:
                return False, "env", (
                    f"Environmental Constraint Violation. The [{verb}] action on the {c} entity is not "
                    f"valid in its current '{cur}' state (valid states: {', '.join(allowed)}).")
        return True, "", ""


def _latest_obs(trajectory, obs0):
    for a, o in reversed(trajectory):
        if not a.lower().startswith("think:"):
            return o
    return obs0


def run_ontoguard(task, cfg, llm, env, max_turns: int = 50, **kw):
    from .embodied import _first_line, run_react_style

    path = cfg.get("_ontoguard_kb") or ""
    if not path:
        raise ValueError("--ontoguard_kb: no is ReAct, not is")
    kb = _KB_CACHE.get(path)
    if kb is None:
        kb = _KB_CACHE[path] = json.load(open(path, encoding="utf-8"))
    holder: Dict[str, OntoGuardChecker] = {}

    def guard(turn, action, ctx, head, obs0, history, trajectory, goal=""):
        g = holder.get("g")
        if g is None:
            g = holder["g"] = OntoGuardChecker(kb, llm, task.get("task_type", ""), obs0[-600:])
        n_env = sum(1 for a, _ in trajectory if not a.lower().startswith("think:"))
        new_obs = None
        if not g.obs0_parsed:
            new_obs = obs0
            g.obs0_parsed = True
            if n_env:
                new_obs = obs0 + "\n" + _latest_obs(trajectory, obs0)
            g.parsed_upto = n_env
        elif n_env > g.parsed_upto:
            new_obs = _latest_obs(trajectory, obs0)
            g.parsed_upto = n_env

        cand = action
        k = 0
        first = True
        while True:
            st, (verb, args) = g.phi_step(new_obs if first else None, cand)
            if first and st is not None:
                g.belief.update(st)
            first = False
            g.stats["og_checks"] += 1
            ok, kind, msg = g.check(verb, args)
            if ok:
                g.hist_protos.append(proto_of(verb, args))
                return {"action": cand}
            g.stats["og_blocks"] += 1
            g.stats[f"og_blocks_{kind}"] += 1
            if k >= K_REFINE:
                g.stats["og_fail_stop"] += 1
                return {"action": cand, "stop": True,
                        "obs": f"[OntoGuard] iteration limit exceeded -> Failure. {msg}"}
            ctx_tmp = ctx[:-1] + f"System: {msg}\n>"
            r = llm.chat([{"role": "user", "content": ctx_tmp}], temperature=0.0, max_tokens=128,
                         thinking=False, tag="ontoguard_refine")
            k += 1
            g.stats["og_replans"] += 1
            cand = _first_line(r.get("text", "")) or "look"
            if cand.lower().startswith("think:"):
                return {"action": cand}

    out = run_react_style(task, cfg, llm, env, mode="react", max_turns=max_turns, action_guard=guard)
    st = holder["g"].stats if "g" in holder else collections.Counter()
    for key in ("og_checks", "og_blocks", "og_blocks_beh", "og_blocks_env", "og_replans",
                "og_fail_stop", "og_parse_calls"):
        out[key] = int(st.get(key, 0))
    return out


_KB_CACHE: Dict[str, Any] = {}
