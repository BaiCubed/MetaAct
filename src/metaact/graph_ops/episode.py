from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from metaact.baselines.embodied import is_invalid_step
from metaact.envs.base import EpisodeState, make_step_task
from metaact.roles.schema import Hooks

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

_ARRIVE = re.compile(
    r"You (?:arrive at|move to the|teleport to the) (?:loc \d+\.?\s*)?(.+?)[\.,]")
_SEE_ON = re.compile(r"(?:On|In) the (.+?), you see (.+?)\.")
_ROOM_SURVEY = re.compile(r"[Ll]ooking quickly around you, you see (.+?)\.")


def parse_room_places(obs: str) -> List[str]:
    m = _ROOM_SURVEY.search(obs or "")
    if not m:
        return []
    out = []
    for chunk in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1)):
        p = re.sub(r"^(?:a|an|the)\s+", "", chunk.strip()).strip()
        if p and p not in out:
            out.append(p)
    return out
_PICK = re.compile(r"You pick up the (.+?) from")
_PUT = re.compile(r"You (?:put|move) the (.+?) (?:in|on|to)")
_OPEN = re.compile(r"You open the (.+?)\.")


_GOAL_STOP = {"a", "an", "the", "some", "two", "clean", "hot", "cool", "cooled",
              "heated", "washed", "at", "in", "on", "put", "look", "examine",
              "find", "heat", "take"}


def extract_goal_object(goal: str) -> str:
    for tok in re.findall(r"[a-z]+", goal.lower()):
        if tok not in _GOAL_STOP:
            return tok
    return ""


_WS_ASIN = re.compile(r"^[A-Z0-9]{10}$")
_WS_PRICE = re.compile(r"\$([0-9][0-9,]*\.?[0-9]*)")
_WS_BUDGET = re.compile(r"price (?:lower|less) than (\d+(?:\.\d+)?)")


def _ws_update_memory(
    memory: Dict[str, Any], action: str, obs: str, goal: str,
    steps_left: Optional[int] = None, max_steps: Optional[int] = None,
    gear_budget: bool = True,
) -> None:
    act_l = action.strip().lower()
    m = re.match(r"click\[(.+)\]", action.strip(), re.IGNORECASE)
    if act_l.startswith("search["):
        memory["clicked"] = []
    elif m:
        btn = m.group(1).strip().lower()
        is_nav = btn in {"back to search", "< prev", "next >"} or \
            re.fullmatch(r"[a-z0-9]{10}", btn)
        if is_nav:
            memory["clicked"] = []
        else:
            clicked = memory.setdefault("clicked", [])
            if btn not in clicked:
                clicked.append(btn)
    cands = memory.setdefault("ws_candidates", {})
    if "Total results:" in obs:
        toks = [t.strip() for t in obs.split("[SEP]")]
        i = 0
        while i < len(toks) - 2:
            if _WS_ASIN.match(toks[i]) and toks[i + 2].startswith("$"):
                if toks[i] not in cands and len(cands) < 40:
                    cands[toks[i]] = (toks[i + 1][:80], toks[i + 2][:24])
                i += 3
            else:
                i += 1
    budget = None
    mb = _WS_BUDGET.search(goal.lower())
    if mb:
        budget = float(mb.group(1))

    parts = []
    if gear_budget and steps_left is not None:
        parts.append(
            f"STEPS LEFT: {steps_left} of {max_steps}. Buying NOTHING scores 0; "
            f"buying a near-match earns partial credit — you MUST click[Buy Now] "
            f"on the best candidate before steps run out.")
        if steps_left <= 6:
            parts.append(
                "URGENT: almost out of steps. STOP searching/browsing. Go to the "
                "best candidate product (click its asin, or click[< Prev] if already "
                "seen), click any required option buttons that exist, then "
                "click[Buy Now].")
    if gear_budget and cands:
        def _within(p):
            mp = _WS_PRICE.search(p)
            return budget is None or (mp and float(mp.group(1).replace(",", "")) <= budget)
        lines = [f"{a} | {t} | {p}" + ("" if _within(p) else " (OVER BUDGET)")
                 for a, (t, p) in list(cands.items())[:12]]
        parts.append("candidate products seen so far (asin | title | price): "
                     + " ;; ".join(lines))
    if memory.get("clicked"):
        parts.append("already clicked (do NOT click again — a click takes effect "
                     "even if the page looks unchanged): "
                     + ", ".join(memory["clicked"][-10:]))
    memory["summary"] = " | ".join(parts)


_TC_GOT = re.compile(r"^Got\s+(\d+)\s+(.+)$")
_TC_CRAFTED = re.compile(r"^Crafted\s+(\d+)\s+(?:minecraft:)?(\S+)")
_TC_INV = re.compile(r"^Inventory:\s*(.*)$")


def _tc_update_memory(memory: Dict[str, Any], action: str, obs: str,
                      live_ledger: bool = False) -> None:
    obs_s = (obs or "").strip()
    from ..gear.replay import _tc_action_bookkeeping
    _tc_action_bookkeeping(memory, action, obs_s)
    have: Dict[str, int] = memory.setdefault("tc_have", {})
    fails: List[str] = memory.setdefault("tc_failed", [])
    m = _TC_GOT.match(obs_s)
    if m:
        name = m.group(2).strip()
        have[name] = have.get(name, 0) + int(m.group(1))
    m = _TC_CRAFTED.match(obs_s)
    if m:
        name = m.group(2).strip().replace("_", " ")
        have[name] = have.get(name, 0) + int(m.group(1))
    m = _TC_INV.match(obs_s)
    if m:
        memory["tc_inventory"] = m.group(1).strip()[:400]
    if obs_s.startswith("Could not"):
        entry = f"{(action or '').strip()} -> {obs_s[:90]}"
        if entry not in fails:
            fails.append(entry)
    parts = []
    res = memory.get("_gear_resources") or {}
    if live_ledger and res and not memory.get("_gear_res_dirty"):
        held = ", ".join(f"{k} x{v}" for k, v in res.items() if int(v) > 0)
        parts.append("inventory RIGHT NOW (tracked every step — do NOT spend a step on "
                     "`inventory`): " + (held or "nothing"))
    else:
        if memory.get("tc_inventory"):
            parts.append(f"inventory (last checked): {memory['tc_inventory']}")
        if have:
            parts.append("ever obtained (later crafts may have consumed these): "
                         + ", ".join(f"{k} x{v}" for k, v in list(have.items())[-12:]))
    if fails:
        parts.append("commands that FAILED (do NOT repeat): "
                     + " ;; ".join(fails[-6:]))
    memory["summary"] = " | ".join(parts)


def update_progress_memory(
    memory: Dict[str, Any], action: str, obs: str,
    admissible: Optional[List[str]] = None, goal: str = "",
    dataset: str = "", steps_left: Optional[int] = None,
    max_steps: Optional[int] = None, gear_budget: bool = True,
    tc_live_ledger: bool = False,
) -> None:
    if dataset in {"textcraft", "tc"}:
        _tc_update_memory(memory, action, obs, live_ledger=tc_live_ledger)
        return
    if dataset == "webshop":
        _ws_update_memory(memory, action, obs, goal,
                          steps_left=steps_left, max_steps=max_steps,
                          gear_budget=gear_budget)
        return
    visited = memory.setdefault("visited", [])
    seen = memory.setdefault("seen", {})
    m = _ARRIVE.search(obs)
    loc = None
    if m:
        loc = m.group(1).strip()
    elif action.startswith("go to "):
        loc = action[6:].strip()
    if loc and loc not in visited:
        visited.append(loc)
    for m in _SEE_ON.finditer(obs):
        where, objs = m.group(1).strip(), m.group(2).strip()
        for obj in re.split(r",\s*(?:and\s+)?|\s+and\s+", objs):
            obj = re.sub(r"^(?:a|an|the)\s+", "", obj.strip())
            if obj and obj != "nothing":
                seen[obj] = where
    m = _PICK.search(obs)
    if m:
        memory["holding"] = m.group(1).strip()
    m = _PUT.search(obs)
    if m and memory.get("holding", "").startswith(m.group(1).strip().split()[0]):
        memory["holding"] = ""
    m = _OPEN.search(obs)
    if m:
        opened = memory.setdefault("opened", [])
        if m.group(1).strip() not in opened:
            opened.append(m.group(1).strip())
    parts = []
    if memory.get("holding"):
        parts.append(f"holding: {memory['holding']}")
    if visited:
        parts.append("visited: " + ", ".join(visited[-12:]))
    if seen:
        pairs = [f"{o} @ {w}" for o, w in list(seen.items())[-15:]]
        parts.append("objects seen: " + "; ".join(pairs))
    _place_src = ([c[6:].strip() for c in admissible if c.startswith("go to ")]
                  if admissible else list(memory.get("_places") or []))
    if _place_src:
        unvisited = [p for p in _place_src if p not in visited]
        if unvisited:
            parts.append("NOT yet visited: " + ", ".join(unvisited[:10]))
    tgt = extract_goal_object(goal)
    if tgt:
        matches = [f"{o} @ {w}" for o, w in seen.items()
                   if o.rsplit(" ", 1)[0] == tgt]
        if matches:
            parts.append(f"GOAL OBJECT '{tgt}' seen: " + "; ".join(matches[:4]))
        else:
            parts.append(
                f"GOAL OBJECT '{tgt}': NOT seen yet — similar-looking items do NOT "
                f"count; keep searching unvisited places (likely open surfaces first, "
                f"then unopened receptacles)")
        held = memory.get("holding", "")
        if held and held.rsplit(" ", 1)[0] != tgt:
            parts.append(f"WARNING: holding '{held}' which is NOT the goal object '{tgt}'")
    memory["summary"] = " | ".join(parts)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

_FOCUS_STOP = {"the", "a", "an", "on", "in", "of", "focus"}
_FOCUS_ITEM = re.compile(r"focus on (?:the |a |an )?([a-z0-9][a-z0-9\-' ]*?)(?=[.,;:]|$)")
# "change the state of matter of ice cream" / "melt lead" / "boil water" …
_SUBSTANCE_RE = re.compile(
    r"(?:melt|freeze|boil|(?:change the state of matter of))\s+"
    r"(?:the\s+|a\s+|an\s+)?([a-z][a-z' ]*?)(?=[.,;]|$)")


def concrete_substance(goal: str) -> str:
    m = _SUBSTANCE_RE.search((goal or "").lower())
    return m.group(1).strip() if m else ""


def extract_focus_sequence(goal: str) -> List[Dict[str, Any]]:
    seq: List[Dict[str, Any]] = []
    for sent in re.split(r"(?<=[.;])\s+", (goal or "").lower()):
        if "focus on" in sent:
            m = _FOCUS_ITEM.search(sent)
            if m:
                seq.append({"item": m.group(1).strip(),
                            "cond": sent.strip().startswith("if")})
    return seq


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9\-]+", (text or "").lower())
            if w not in _FOCUS_STOP}


def _focus_state(goal: str, memory: Dict[str, Any]):
    seq = memory.get("_focus_seq")
    if seq is None:
        seq = extract_focus_sequence(goal)
        memory["_focus_seq"] = seq
    done: List[str] = memory.get("focused", [])
    k = len(done)
    allowed: List[str] = []
    if seq and k < len(seq):
        if not seq[k]["cond"]:
            allowed.append(seq[k]["item"])
            end = k + 1
        else:
            end = k
            while end < len(seq) and seq[end]["cond"]:
                allowed.append(seq[end]["item"])
                end += 1
    else:
        end = len(seq)
    return seq, done, allowed, end


def focus_guard(action: str, goal: str, memory: Dict[str, Any]) -> str:
    a = (action or "").strip().lower()
    if not a.startswith("focus on"):
        return ""
    tgt = _words(a[8:])
    if not tgt:
        return ""
    seq, done, allowed, end = _focus_state(goal, memory)
    for d in done:
        if _words(d) and (tgt >= _words(d) or _words(d) >= tgt):
            nxt = f"; next focus per the task text: {' OR '.join(allowed)}" if allowed else ""
            return (f"already focused on '{d}' — focusing again ends/fails "
                    f"the task{nxt}")
    if not seq:
        return ""
    if tgt <= {"substance", "thing"}:
        conc = concrete_substance(goal)
        if conc:
            return (f"do not focus on the literal word — the substance IS "
                    f"'{conc}': use 'focus on {conc}' (or the matching "
                    f"admissible form)")
    allow_words = set().union(*[_words(x) for x in allowed]) if allowed else set()
    a_hit = len(tgt & allow_words)
    for j in range(end, len(seq)):
        it_words = _words(seq[j]["item"])
        if not it_words:
            continue
        inter = len(tgt & it_words)
        if inter * 2 >= len(it_words) and inter > a_hit:
            return (f"focus ORDER violation: '{seq[j]['item']}' comes LATER; "
                    f"the next focus must be: {' OR '.join(allowed) or '(all done)'}")
    if any(mk in it for it in allowed
           for mk in ("longest", "shortest", "most", "least", "with the")):
        return ""
    if any(it in ("thing", "things") for it in allowed):
        return ""
    allow_words = set().union(*[_words(x) for x in allowed]) if allowed else set()
    goal_words = _words(goal)
    hits = sum(1 for w in tgt if w in allow_words or w in goal_words)
    if hits * 2 < len(tgt):
        return (f"focus target not mentioned in the task — a wrong focus ends "
                f"the episode; next focus per the task text: "
                f"{' OR '.join(allowed) or '(none pending)'}")
    return ""


def focus_summary_line(goal: str, memory: Dict[str, Any]) -> str:
    seq, done, allowed, _ = _focus_state(goal, memory)
    if not seq:
        return ""
    parts = []
    k = len(done)
    conc = concrete_substance(goal)
    for i, s in enumerate(seq):
        tagmark = "[done]" if i < k else ("[NEXT]" if s["item"] in allowed else "")
        item = s["item"]
        if item in ("substance", "thing") and conc:
            item = f"{item} (= {conc}, focus on it BY NAME)"
        parts.append(f"{item}{tagmark}")
    return ("FOCUS ORDER (task-critical, focus each EXACTLY once, in order, "
            "only when ready): " + " -> ".join(parts))


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def _should_fire(cond: str, state: EpisodeState, every_k: int, stuck: bool, retry_pass: bool) -> bool:
    if cond in ("", "always"):
        return True
    if cond == "on_start":
        return state.step == 0
    if cond == "every_k":
        return state.step == 0 or (every_k > 0 and state.step % every_k == 0) or stuck
    if cond == "on_invalid":
        return retry_pass or bool(state.last_error)
    if cond == "on_stuck":
        return stuck
    return True


class EpisodeRunner:

    def __init__(
        self,
        program: Any,
        env: Any,
        cfg: Dict[str, Any],
        tracked_llm: Any = None,
        evolve_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
        node_trace_path: Optional[str] = None,
        gear_spec: Optional[Dict[str, Any]] = None,
    ):
        self.program = program
        self.env = env
        self.cfg = cfg or {}
        self.tracked = tracked_llm
        self.gear_spec = gear_spec
        self.evolve_hook = evolve_hook
        self.node_trace_path = node_trace_path
        env_cfg = self.cfg.get("env", {})
        self.retry_per_step = int(env_cfg.get("retry_per_step", 2))
        self.history_window = int(env_cfg.get("history_window", 8))
        self.admissible_topk = int(env_cfg.get("admissible_topk", 40))
        self.hide_admissible_list = bool(env_cfg.get("hide_admissible_list", False))
        self.hide_admissible_full = bool(env_cfg.get("hide_admissible_full", False))
        self.planner_every_k = int(self.cfg.get("embodied", {}).get("planner_every_k", 10))
        self.no_progress_window = int(self.cfg.get("embodied", {}).get("no_progress_window", 8))

    # ------------------------------------------------------------------
    def _make_hooks(self) -> Hooks:
        tracked = self.tracked

        def before_node(node_id: str, ctx: Dict[str, Any]) -> None:
            if tracked is not None:
                tracked.set_context(node=node_id)

        return Hooks(before_node=before_node)

    def _set_activation(self, state: EpisodeState, stuck: bool, retry_pass: bool) -> None:
        G = self.program.G
        gating = bool(self.cfg.get("embodied", {}).get("topology_gating", True))
        for n, data in G.nodes(data=True):
            cond = data.get("fire_condition", "always")
            data["active"] = (not gating) or _should_fire(
                cond, state, self.planner_every_k, stuck, retry_pass)
            if data.get("gated_off"):
                data["active"] = False

    @staticmethod
    def _parse_final(final: str) -> Tuple[str, bool, str]:
        final = (final or "").strip()
        if final.startswith("ACTION:"):
            body = final[len("ACTION:"):].strip()
            m = re.match(r"(.+?)\s*\[REGROUNDED from:\s*(.+)\]$", body)
            if m:
                return m.group(1).strip(), True, f"proposal '{m.group(2).strip()}' was not admissible (auto-corrected)"
            return body, True, ""
        if final.startswith("INVALID_ACTION:"):
            return "", False, f"proposal '{final[len('INVALID_ACTION:'):].strip()}' could not be grounded"
        return final.splitlines()[0].strip() if final else "", bool(final), ""

    def _stuck(self, state: EpisodeState, window: int = 3) -> bool:
        if state.invalid_count >= 2 and state.step > 0:
            return True
        h = state.history
        if len(h) >= window:
            recent_obs = [o for _, o in h[-window:]]
            if all(o == "Nothing happens." for o in recent_obs):
                return True
            recent_act = [a for a, _ in h[-window:]]
            if len(set(recent_act)) == 1:
                return True
        last_prog = int(state.memory.get("_last_progress_step", 0))
        if state.step - last_prog >= self.no_progress_window:
            return True
        return False

    # ------------------------------------------------------------------
    def run_episode(self, task: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.time()
        obs, info = self.env.reset(task)
        state = EpisodeState(
            goal=info.get("goal", "") or task.get("goal", ""),
            observation=obs,
            admissible=self.env.admissible_actions(),
            max_steps=self.env.max_steps,
        )
        _places = parse_room_places(obs)
        if _places:
            state.memory["_places"] = _places
        hooks = self._make_hooks()
        _gear = self.cfg.get("embodied", {}).get("gear", {})
        gear_focus = _gear.get("focus", True)
        gear_repeat = _gear.get("repeat", True)
        gear_budget = _gear.get("budget", True)
        tc_live_ledger = bool(self.cfg.get("embodied", {}).get("tc_live_ledger", False))
        gear_mask = bool(_gear.get("synth_mask", True))
        gear_message = bool(_gear.get("synth_message", True))
        GENERIC_BLOCK_MSG = ("that action is not allowed here — choose a different action")
        synth_guard = None
        synth_replaces = ""
        if self.gear_spec:
            from ..gear.primitives import compile_spec as _compile_spec
            synth_guard = _compile_spec(self.gear_spec)
            synth_replaces = str(_gear.get("synth_replaces", ""))
            if synth_replaces == "focus":
                gear_focus = False
            elif synth_replaces == "repeat":
                gear_repeat = False
        _dataset = str(task.get("dataset", "")).lower()
        _is_sw = _dataset in {"sciworld", "scienceworld"}
        usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        trajectory: List[Tuple[str, str]] = []
        node_outputs_last: Dict[str, str] = {}
        invalid_actions = 0
        grounding_fixes = 0
        retries_used = 0
        success = False
        done = False

        while state.step < state.max_steps and not done:
            stuck = self._stuck(state)
            _cd = int(self.cfg.get("embodied", {}).get("stuck_cooldown", 4))
            if stuck:
                if int(state.memory.get("_stuck_cd", 0)) > 0:
                    state.memory["_stuck_cd"] = int(state.memory["_stuck_cd"]) - 1
                    stuck = False
                else:
                    state.memory["_stuck_cd"] = _cd
            if stuck and not state.last_error:
                state.last_error = (
                    "stuck: recent actions repeat without making progress; "
                    "revise the plan and try a different location or subgoal"
                )
            action = ""
            pending_gear_msg = ""
            state.memory["_step_now"] = state.step
            blocked_log: List[Dict[str, Any]] = []
            for attempt in range(self.retry_per_step + 1):
                retry_pass = attempt > 0
                self._set_activation(state, stuck=stuck or retry_pass, retry_pass=retry_pass)
                step_task = make_step_task(
                    state, task,
                    admissible_topk=self.admissible_topk,
                    history_window=self.history_window,
                    hide_list=self.hide_admissible_list,
                    hide_full=self.hide_admissible_full,
                )
                if self.tracked is not None:
                    self.tracked.set_context(step=state.step)
                out = self.program.run(step_task, rounds=1, hooks=hooks, early_exit=True)
                for k in usage_total:
                    usage_total[k] += out.get("usage", {}).get(k, 0)
                node_outputs_last = out.get("node_outputs", {})
                for nid, text in node_outputs_last.items():
                    if "planner" in nid and text.strip():
                        state.memory["plan"] = text.strip()[:1200]
                action, ok, err = self._parse_final(out.get("final", ""))
                if err:
                    grounding_fixes += 1
                if synth_guard is not None and ok and action:
                    state.memory["_gear_history"] = state.history
                    if _dataset == "webshop":
                        state.memory["_gear_done_actions"] = state.memory.get("clicked", [])
                    _gate = synth_guard(action, state.goal, state.memory, state.admissible)
                    if _gate.blocked:
                        _msg = _gate.message if gear_message else GENERIC_BLOCK_MSG
                        blocked_log.append({
                            "guard": "synth", "attempt": attempt, "action": action,
                            "rule": getattr(_gate, "rule", "") or "",
                            "msg": str(_msg)[:200],
                            "outcome": ("tell_only" if not gear_mask else
                                        "retry" if attempt < self.retry_per_step else
                                        ("fallback" if _is_sw else "passthrough")),
                        })
                        if not gear_mask:
                            pending_gear_msg = _msg
                        elif attempt < self.retry_per_step:
                            state.last_error = _msg
                            retries_used += 1
                            continue
                        elif _is_sw:
                            action = "look around"
                if (gear_repeat and ok and action and attempt < self.retry_per_step
                        and len(state.history) >= 2
                        and action == state.history[-1][0]
                        and state.history[-1][1] == state.history[-2][1]):
                    state.last_error = (
                        f"action '{action}' was ALREADY done from this exact page/"
                        f"state and changed nothing — choose a DIFFERENT action")
                    blocked_log.append({"guard": "repeat", "attempt": attempt,
                                        "action": action, "rule": "handwritten_repeat",
                                        "msg": state.last_error[:200], "outcome": "retry"})
                    retries_used += 1
                    continue
                if (gear_focus and ok and action
                        and str(task.get("dataset", "")).lower() in {"sciworld", "scienceworld"}):
                    ferr = focus_guard(action, state.goal, state.memory)
                    if ferr:
                        blocked_log.append({
                            "guard": "focus", "attempt": attempt, "action": action,
                            "rule": "handwritten_focus", "msg": str(ferr)[:200],
                            "outcome": "retry" if attempt < self.retry_per_step else "fallback"})
                        if attempt < self.retry_per_step:
                            state.last_error = ferr
                            retries_used += 1
                            continue
                        action = "look around"
                if (gear_repeat and ok and action and attempt < self.retry_per_step
                        and str(task.get("dataset", "")).lower() == "webshop"):
                    m_c = re.match(r"click\[(.+)\]", action.strip(), re.IGNORECASE)
                    if m_c:
                        btn = m_c.group(1).strip().lower()
                        nav = btn in {"back to search", "< prev", "next >",
                                      "buy now", "description", "features",
                                      "reviews"} or re.fullmatch(r"[a-z0-9]{10}", btn)
                        if not nav and btn in state.memory.get("clicked", []):
                            state.last_error = (
                                f"option '{btn}' is ALREADY selected (clicking again "
                                f"does nothing) — click a different needed option or "
                                f"click[Buy Now]")
                            blocked_log.append({
                                "guard": "ws_pingpong", "attempt": attempt,
                                "action": action, "rule": "handwritten_pingpong",
                                "msg": state.last_error[:200], "outcome": "retry"})
                            retries_used += 1
                            continue
                if ok and action:
                    state.last_error = ""
                    break
                state.last_error = err or "previous proposal was invalid"
                retries_used += 1
                if self.evolve_hook is not None:
                    self.evolve_hook({
                        "program": self.program,
                        "state": state,
                        "node_outputs": node_outputs_last,
                        "error": state.last_error,
                    })
            if not action:
                action = "inventory" if _dataset in {"textcraft", "tc"} else "look"

            obs_new, reward, done, step_info = self.env.step(action)
            obs_text = obs_new.strip() or "Nothing happens."
            if is_invalid_step(step_info, obs_text):
                invalid_actions += 1
                state.invalid_count += 1
                state.last_error = (
                    f"action '{action}' did nothing"
                    if obs_text == "Nothing happens."
                    else f"action '{action}' was rejected by the environment: "
                         f"{obs_text[:120]}")
            else:
                state.invalid_count = 0
                state.last_error = ""
            if pending_gear_msg and not state.last_error:
                state.last_error = pending_gear_msg
            if self.node_trace_path:
                try:
                    import json as _json
                    with open(self.node_trace_path, "a", encoding="utf-8") as tf:
                        tf.write(_json.dumps({
                            "step": state.step,
                            "stuck": stuck,
                            "retries": attempt,
                            "nodes": {k: (v or "")[:500] for k, v in node_outputs_last.items()},
                            "action": action,
                            "obs": obs_text[:200],
                            "blocked": blocked_log,
                        }, ensure_ascii=False) + "\n")
                except Exception:
                    pass
            state.admissible = self.env.admissible_actions()
            prev_summary = state.memory.get("summary", "")
            _ds = str(task.get("dataset", "")).lower()
            _is_alf = "game_file" in task or _ds == "alfworld"
            update_progress_memory(state.memory, action, obs_text,
                                   admissible=None if self.hide_admissible_full
                                   else state.admissible,
                                   goal=state.goal if _is_alf else
                                   (state.goal if _ds == "webshop" else ""),
                                   dataset=_ds,
                                   steps_left=state.max_steps - state.step - 1,
                                   max_steps=state.max_steps,
                                   gear_budget=gear_budget,
                                   tc_live_ledger=tc_live_ledger)
            if _ds in {"sciworld", "scienceworld"}:
                if (action.lower().startswith("focus on")
                        and obs_text.lower().startswith("you focus on")):
                    state.memory.setdefault("focused", []).append(
                        action.strip()[8:].strip())
                    state.memory["_gear_anchor_room"] = state.memory.get("_gear_room")
                    state.memory["_gear_rooms_post_anchor"] = set()
                from ..gear.replay import _sw_room_bookkeeping
                _sw_room_bookkeeping(state.memory, obs_text)
                if self.gear_spec is not None and synth_replaces == "focus":
                    from ..gear.primitives import spec_summary_line as _spec_line
                    fline = _spec_line(self.gear_spec, state.goal, state.memory)
                else:
                    fline = focus_summary_line(state.goal, state.memory)
                if fline:
                    base = state.memory.get("summary", "")
                    state.memory["summary"] = (base + " | " + fline) if base else fline
            if state.memory.get("summary", "") != prev_summary or stuck:
                state.memory["_last_progress_step"] = state.step
            state.record(action, obs_text)
            trajectory.append((action, obs_text))
            state.observation = obs_text
            state.step += 1
            state.score = max(state.score, float(reward or 0.0))
            success = bool(step_info.get("won", False)) or success

        return {
            "final": trajectory[-1][0] if trajectory else "",
            "node_outputs": node_outputs_last,
            "usage": usage_total,
            "rounds": 1,
            "success": success,
            "score": state.score if state.score else float(success),
            "steps": state.step,
            "invalid_actions": invalid_actions,
            "grounding_fixes": grounding_fixes,
            "retries_used": retries_used,
            "latency_s": round(time.time() - t0, 1),
            "goal": state.goal,
            "trajectory": trajectory,
            "plan_final": state.memory.get("plan", ""),
            "memory_final": state.memory.get("summary", ""),
        }
