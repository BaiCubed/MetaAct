from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

from .embodied import _TYPE_TO_PROMPT, _load_prompts, is_invalid_step

_PLAN_SYS = (
    "You control a household agent in a text environment (ALFWorld). "
    "Write a numbered plan that solves the task. Each line must be:\n"
    "<n>. <one environment command> [expect: <keyword that should appear in the "
    "observation if the step works>]\n"
    "Environment rules (follow exactly, as in the game manual):\n"
    "- Every object and receptacle has an instance number: 'alarmclock 2', "
    "'drawer 3'. Commands without the number fail. If you have not seen the "
    "object yet, plan a search step first, then refer to the numbered instance "
    "you find.\n"
    "- Valid commands ONLY: go to <recep n> / open <recep n> / close <recep n> / "
    "take <obj n> from <recep n> / move <obj n> to <recep n> / "
    "clean|heat|cool <obj n> with <appliance n> / use <lamp n>.\n"
    "- You can only 'go to' furniture/receptacles, never to small objects.\n"
    "- 'look at X under the lamp' tasks = take the object, go to where the lamp "
    "is, then 'use <lamp n>' while holding it.\n"
    "- clean/heat/cool is ONE command done while holding the object at the "
    "sinkbasin/microwave/fridge; never put the object inside.\n"
    "Object locations are unknown until observed, so include search steps. "
    "Keep the plan under 25 steps. Output ONLY the numbered plan."
)

_PLAN_SYS_TC = (
    "You control an agent in a text crafting environment (TextCraft, Minecraft "
    "recipes). Write a numbered plan that solves the task. Each line must be:\n"
    "<n>. <one environment command> [expect: <keyword that should appear in the "
    "observation if the step works>]\n"
    "Environment rules (follow exactly):\n"
    "- Valid commands ONLY: craft [count] [item] using [count] [item], [count] "
    "[item] / get [count] [item] / inventory.\n"
    "- Only the crafting commands listed for this task are valid recipes; use one "
    "exactly as written.\n"
    "- 'craft' requires that you already hold every input in at least the stated "
    "count; it consumes them and adds the output.\n"
    "- 'get' works only for base materials, i.e. items no listed command outputs.\n"
    "- Crafting is irreversible: a consumed item must be obtained again.\n"
    "Plan bottom-up: acquire ingredients before the craft that consumes them. "
    "Keep the plan under 25 steps. Output ONLY the numbered plan."
)


_REFINE_SYS = (
    "You are refining a plan for a household agent (ALFWorld). A step failed: "
    "its observation did not match the expectation. Analyse the feedback and write "
    "a NEW numbered plan for what to do FROM NOW ON (same line format, with "
    "[expect: ...]). React to what was actually observed (e.g. object not here -> "
    "search elsewhere; receptacle closed -> open it first; to clean/heat/cool, hold "
    "the object and use the single 'clean/heat/cool X with Y' command; 'Nothing "
    "happens' usually means a malformed command — every object needs its instance "
    "number like 'alarmclock 2', you can only 'go to' furniture, and lamp tasks "
    "need 'use <lamp n>' while holding the object). "
    "Output ONLY the numbered plan."
)

_MAX_REFINES = 10

_STEP_RE = re.compile(r"^\s*\d+[.)]\s*(.+?)\s*(?:\[expect:\s*(.+?)\s*\])?\s*$")


_PLAN_SYS_SW = (
    "You control an agent in a text science-experiment environment "
    "(ScienceWorld). Write a numbered plan. Each line:\n"
    "<n>. <one command> [expect: <keyword expected in the observation>]\n"
    "Commands: teleport to <room> / open <thing> / activate <device> / "
    "pick up <obj> / pour <x> in <y> / use <tool> on <obj> / mix <container> / "
    "focus on <obj> / wait. Rules: 'focus on' ONLY the exact object the task "
    "asks (wrong focus ends the episode); never eat or discard task objects; "
    "processes (boil/freeze/grow) need a heat/cold source plus 'wait'. "
    "Keep under 25 steps. Output ONLY the numbered plan."
)
_PLAN_SYS_WS = (
    "You control an online-shopping agent (WebShop). Write a numbered plan. "
    "Each line:\n<n>. <one action> [expect: <keyword expected on the page>]\n"
    "The ONLY two executable actions are search[<concise query>] and "
    "click[<button text copied exactly from the page>]. There is NO filter[], "
    "check[], select[], verify[] or any other verb — such lines are invalid "
    "and waste a step. Product ids (e.g. B096MY7SJM) are click targets: "
    "click[B096MY7SJM]. Buying uses click[Buy Now]. Typical flow: search key "
    "attributes → click a matching product id → click the option buttons "
    "matching the instruction (color/size) → click[Buy Now] within budget. "
    "Keep under 12 steps. Output ONLY the numbered plan."
)
_REFINE_SYS_GEN = (
    "You are refining the plan. A step failed: its observation did not match "
    "the expectation. Analyse the feedback and write a NEW numbered plan for "
    "what to do FROM NOW ON (same line format, with [expect: ...]), reacting to "
    "what was actually observed. Output ONLY the numbered plan."
)


def _plan_sys_for(task: Dict[str, Any]) -> str:
    ds = str(task.get("dataset", "")).lower()
    if ds in {"sciworld", "scienceworld"}:
        return _PLAN_SYS_SW
    if ds == "webshop":
        return _PLAN_SYS_WS
    if ds in {"textcraft", "tc"}:
        return _PLAN_SYS_TC
    return _PLAN_SYS


def _refine_sys_for(task: Dict[str, Any]) -> str:
    ds = str(task.get("dataset", "")).lower()
    if ds in {"sciworld", "scienceworld", "webshop", "textcraft", "tc"}:
        return _REFINE_SYS_GEN
    return _REFINE_SYS


def _example_for(task: Dict[str, Any], prompts: Dict[str, str]) -> str:
    ds = str(task.get("dataset", "")).lower()
    if ds in {"sciworld", "scienceworld", "webshop", "textcraft", "tc"}:
        return ""
    key = _TYPE_TO_PROMPT.get(str(task.get("task_type", "")), "put")
    ex = prompts.get(f"react_{key}_1", "") or prompts.get(f"react_{key}_0", "")
    lines = [l for l in ex.splitlines() if not l.strip().lower().startswith("> think:")]
    return "\n".join(lines[-40:])


def _parse_plan(text: str) -> List[Tuple[str, str]]:
    steps = []
    for line in text.splitlines():
        m = _STEP_RE.match(line.strip())
        if m and m.group(1):
            action = m.group(1).strip().rstrip(".")
            expect = (m.group(2) or "").strip()
            steps.append((action, expect))
    return steps


class _SkillMemory:
    def __init__(self) -> None:
        self.plans: Dict[str, str] = {}


_SKILLS = _SkillMemory()


def run_adaplanner(
    task: Dict[str, Any],
    cfg: Dict[str, Any],
    llm: Any,
    env: Any,
    max_turns: int = 50,
    **kw: Any,
) -> Dict[str, Any]:
    prompts = _load_prompts()
    obs, info = env.reset(task)
    goal = info.get("goal", "") or obs.splitlines()[-1]
    tt = str(task.get("task_type", ""))
    t0 = time.time()

    from .embodied import default_max_turns
    max_turns = default_max_turns(task, max_turns)
    skill = _SKILLS.plans.get(tt)
    ex = _example_for(task, prompts)
    example = (
        f"A plan that solved a similar task before:\n{skill}" if skill
        else (f"Example trajectory of a similar task:\n{ex}" if ex else "")
    )
    r = llm.chat(
        [{"role": "system", "content": _plan_sys_for(task)},
         {"role": "user", "content": f"{example}\n\nInitial observation:\n{obs}\n\n"
                                     f"Task: {goal}\nPlan:"}],
        temperature=0.0, max_tokens=768, thinking=False, tag="adaplanner_plan",
    )
    plan_text = r.get("text", "")
    steps = _parse_plan(plan_text)

    env_steps = 0
    invalid = 0
    refines = 0
    success = False
    done = False
    trajectory: List[Tuple[str, str]] = []
    history: List[str] = []

    i = 0
    while env_steps < min(max_turns, env.max_steps) and not done:
        if i >= len(steps):
            if refines >= _MAX_REFINES:
                break
            fb = "Plan exhausted but the task is not done."
            steps, plan_text = _refine(llm, goal, history, fb, obs, task)
            refines += 1
            i = 0
            if not steps:
                break
            continue
        action, expect = steps[i]
        if (str(task.get("dataset", "")).lower() == "webshop"
                and not re.match(r"(?i)\s*(search|click)\[", action)):
            if refines >= _MAX_REFINES:
                i += 1
                continue
            fb = (f"Step '{action}' is INVALID: the only executable actions are "
                  f"search[<query>] and click[<button>] — there is no other verb. "
                  f"Rewrite the remaining plan using only these two forms.")
            steps, plan_text = _refine(llm, goal, history, fb, obs, task)
            refines += 1
            i = 0
            continue
        obs_env, _, done, step_info = env.step(action)
        env_steps += 1
        obs_text = obs_env.strip() or "Nothing happens."
        if is_invalid_step(step_info, obs_text):
            invalid += 1
        trajectory.append((action, obs_text))
        history.append(f"> {action}\n{obs_text}")
        success = bool(step_info.get("won", False))
        obs = obs_text
        if success or done:
            break
        ok = (not expect) or (expect.lower() in obs_text.lower())
        if ok and not is_invalid_step(step_info, obs_text):
            i += 1
            continue
        if refines >= _MAX_REFINES:
            i += 1
            continue
        fb = (f"Step '{action}' expected '{expect or 'progress'}' but observed: "
              f"{obs_text}")
        steps, plan_text = _refine(llm, goal, history, fb, obs, task)
        refines += 1
        i = 0

    if success:
        _SKILLS.plans[tt] = plan_text.strip()[:2000]

    return {
        "success": success,
        "steps": env_steps,
        "turns": env_steps,
        "invalid_actions": invalid,
        "latency_s": round(time.time() - t0, 1),
        "goal": goal,
        "trajectory": trajectory,
        "refines": refines,
    }


def _refine(llm: Any, goal: str, history: List[str], feedback: str,
            obs: str, task: Dict[str, Any] = None) -> Tuple[List[Tuple[str, str]], str]:
    hist = "\n".join(history[-16:])
    r = llm.chat(
        [{"role": "system", "content": _refine_sys_for(task or {})},
         {"role": "user", "content": f"Task: {goal}\nRecent history:\n{hist}\n\n"
                                     f"Failure feedback: {feedback}\n"
                                     f"Current observation: {obs}\n\nNew plan:"}],
        temperature=0.0, max_tokens=768, thinking=False, tag="adaplanner_refine",
    )
    text = r.get("text", "")
    return _parse_plan(text), text
