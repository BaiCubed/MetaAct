from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

_TYPE_TO_PROMPT = {
    "pick_and_place_simple": "put",
    "pick_clean_then_place_in_recep": "clean",
    "pick_heat_then_place_in_recep": "heat",
    "pick_cool_then_place_in_recep": "cool",
    "look_at_obj_in_light": "examine",
    "pick_two_obj_and_place": "puttwo",
}

_PROMPT_FILE = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "data", "prompts", "alfworld_react_3prompts.json"
)

_INSTRUCTION = (
    "Interact with a household to solve a task. "
    "Only output one line per turn: either a single action, or 'think: ...' to reason. "
    "Here are two examples.\n"
)


def _load_prompts() -> Dict[str, str]:
    with open(os.path.abspath(_PROMPT_FILE), encoding="utf-8") as f:
        return json.load(f)


def _fewshot(task_type: str, mode: str, prompts: Dict[str, str]) -> str:
    key = _TYPE_TO_PROMPT.get(task_type, "put")
    ex = [prompts.get(f"{mode}_{key}_{i}", "") for i in (0, 1)]
    return "\n".join(e.strip() for e in ex if e)


def _first_line(text: str) -> str:
    for line in text.strip().splitlines():
        line = line.strip()
        line = re.sub(r"^>\s*", "", line)
        if line:
            return line
    return ""


_WS_INSTRUCTION = (
    "You are shopping online (WebShop). Only output one line per turn: either a "
    "single action, or 'think: ...' to reason. Actions: search[<query>] (when "
    "search bar available) or click[<button>] (button copied exactly from the "
    "clickable list in the observation). Select options matching the instruction "
    "before buying, keep within budget, then click[Buy Now].\n"
    "Example:\n"
    "Instruction: i want a noise cancelling headphone in black, price lower than 70 dollars\n"
    "> search[noise cancelling headphone black]\n"
    "[Results page with B09ABC123 ... $49.99 ...]\n"
    "> think: B09ABC123 is black, $49.99 < $70, matches. I will check it.\n"
    "OK.\n"
    "> click[B09ABC123]\n"
    "[Product page. color: black | white; size: ...]\n"
    "> click[black]\n"
    "[option selected]\n"
    "> click[Buy Now]\n"
)

_SW_INSTRUCTION = (
    "Interact with a science-experiment environment (ScienceWorld) to solve a "
    "task. Only output one line per turn: either a single action, or 'think: ...' "
    "to reason. Mechanics: move with 'teleport to <room>'; 'focus on <obj>' ONLY "
    "when the task explicitly asks for that exact object (a wrong focus ends the "
    "episode); 'wait'/'wait1' passes time; devices need 'activate <device>'; "
    "measure with 'use thermometer on <obj>'; common rooms: kitchen, workshop, "
    "greenhouse, outside, bedroom, living room, bathroom, foundry, art studio, "
    "hallway.\n"
)


_TC_INSTRUCTION = (
    "You are a helpful assistant playing Minecraft. "
    "You can perform the following actions to interact with the environment:\n"
    "- craft [target count] [target item] using [count] [item]\n"
    "- get [count] [item]\n"
    "- inventory\n"
    "Here [count] is a place holder for number of object, and [item] is "
    "placeholder for name of object. "
    "Only output one line per turn: either a single action, or 'think: ...' to reason. "
    "The crafting commands available for this task are listed below; "
    "you can only craft an item once you hold all of its ingredients.\n"
)


def build_instruction(task: Dict[str, Any], mode: str, prompts: Dict[str, str]) -> str:
    ds = str(task.get("dataset", "")).lower()
    if ds in {"sciworld", "scienceworld"}:
        instr = _SW_INSTRUCTION
    elif ds == "webshop":
        instr = _WS_INSTRUCTION
    elif ds in {"textcraft", "tc"}:
        instr = _TC_INSTRUCTION
    else:
        return _INSTRUCTION + _fewshot(task.get("task_type", ""), mode, prompts)
    if mode == "act":
        instr = instr.replace(
            "either a single action, or 'think: ...' to reason", "a single action")
        instr = "\n".join(l for l in instr.splitlines()
                          if not l.strip().lower().startswith(("> think:", "ok.")))
    return instr


def is_invalid_step(step_info: Any, obs_text: str) -> bool:
    if isinstance(step_info, dict) and "invalid" in step_info:
        return bool(step_info["invalid"])
    return obs_text == "Nothing happens."


def default_max_turns(task: Dict[str, Any], max_turns: int) -> int:
    if str(task.get("dataset", "")).lower() == "webshop":
        return min(max_turns, 15)
    return max_turns


def run_react_style(
    task: Dict[str, Any],
    cfg: Dict[str, Any],
    llm: Any,
    env: Any,
    mode: str = "react",
    max_turns: int = 50,
    instr_suffix: str = "",
    step_hook=None,
    action_guard=None,
) -> Dict[str, Any]:
    prompts = _load_prompts()
    obs, info = env.reset(task)
    goal = info.get("goal", "")
    t0 = time.time()

    max_turns = default_max_turns(task, max_turns)
    ctx = (
        build_instruction(task, mode, prompts) + instr_suffix
        + "\nHere is the task.\n"
        + obs
        + "\n>"
    )

    env_steps = 0
    invalid = 0
    done = False
    success = False
    trajectory: List[Tuple[str, str]] = []

    _head = build_instruction(task, mode, prompts) + instr_suffix
    _tail = "\nHere is the task.\n" + obs + "\n>"
    _history = ""
    _last_action, _last_obs = "", obs

    for turn in range(1, max_turns):
        if step_hook is not None:
            _dyn = step_hook(turn, _last_action, _last_obs) or ""
            ctx = _head + _dyn + _tail + _history

        resp = llm.chat(
            [{"role": "user", "content": ctx}],
            temperature=0.0,
            max_tokens=128,
            thinking=False,
            tag=f"{mode}_turn",
        )
        out = _first_line(resp.get("text", ""))
        if not out:
            out = "look"

        _g = None
        if action_guard is not None and not out.lower().startswith("think:"):
            _g = action_guard(turn=turn, action=out, ctx=ctx, head=_head, obs0=obs, goal=goal,
                              history=_history, trajectory=trajectory) or {}
            out = _g.get("action", out) or "look"
        if _g is not None and _g.get("stop"):
            trajectory.append((out, _g.get("obs", "[episode terminated by guard]")))
            break
        if _g is not None and _g.get("skip_obs") is not None:
            obs_text = _g["skip_obs"]
        elif out.lower().startswith("think:"):
            obs_text = "OK."
        else:
            obs_env, _, done, step_info = env.step(out)
            env_steps += 1
            obs_text = obs_env.strip() or "Nothing happens."
            if is_invalid_step(step_info, obs_text):
                invalid += 1
            success = bool(step_info.get("won", False))

        trajectory.append((out, obs_text))
        ctx += f" {out}\n{obs_text}\n>"
        _history += f" {out}\n{obs_text}\n>"
        _last_action, _last_obs = out, obs_text

        if done or success:
            break
        if env_steps >= env.max_steps:
            break

    return {
        "success": success,
        "steps": env_steps,
        "turns": len(trajectory),
        "invalid_actions": invalid,
        "latency_s": round(time.time() - t0, 1),
        "goal": goal,
        "trajectory": trajectory,
    }


def run_react(task, cfg, llm, env, **kw):
    return run_react_style(task, cfg, llm, env, mode="react", **kw)


def run_act_only(task, cfg, llm, env, **kw):
    return run_react_style(task, cfg, llm, env, mode="act", **kw)


def run_react_sc(
    task: Dict[str, Any],
    cfg: Dict[str, Any],
    llm: Any,
    env: Any,
    max_turns: int = 50,
    k: int = 3,
    sc_temperature: float = 0.7,
) -> Dict[str, Any]:
    prompts = _load_prompts()
    obs, info = env.reset(task)
    goal = info.get("goal", "")
    t0 = time.time()
    max_turns = default_max_turns(task, max_turns)
    ctx = (
        build_instruction(task, "react", prompts)
        + "\nHere is the task.\n"
        + obs
        + "\n>"
    )
    env_steps = 0
    invalid = 0
    done = False
    success = False
    trajectory: List[Tuple[str, str]] = []

    for turn in range(1, max_turns):
        votes: Dict[str, int] = {}
        order: List[str] = []
        for _ in range(k):
            resp = llm.chat(
                [{"role": "user", "content": ctx}],
                temperature=sc_temperature,
                max_tokens=128,
                thinking=False,
                tag="react_sc_turn",
            )
            cand = _first_line(resp.get("text", ""))
            if not cand:
                continue
            key = cand.strip().lower()
            if key not in votes:
                votes[key] = 0
                order.append(key)
            votes[key] += 1
        if not votes:
            out = "look"
        else:
            best = max(votes.values())
            out = next(o for o in order if votes[o] == best)

        if out.lower().startswith("think:"):
            obs_text = "OK."
        else:
            obs_env, _, done, step_info = env.step(out)
            env_steps += 1
            obs_text = obs_env.strip() or "Nothing happens."
            if is_invalid_step(step_info, obs_text):
                invalid += 1
            success = bool(step_info.get("won", False))
        trajectory.append((out, obs_text))
        ctx += f" {out}\n{obs_text}\n>"
        if done or success:
            break
        if env_steps >= env.max_steps:
            break

    return {
        "success": success,
        "steps": env_steps,
        "turns": len(trajectory),
        "invalid_actions": invalid,
        "latency_s": round(time.time() - t0, 1),
        "goal": goal,
        "trajectory": trajectory,
    }


BASELINES = {
    "react": run_react,
    "act": run_act_only,
    "react_sc": run_react_sc,
}


def _register_extra() -> None:
    from .adaplanner import run_adaplanner
    from .autogen_chat import run_autogen
    from .metagpt_sop import run_metagpt
    from .reflact import run_reflact
    from .ace import run_ace
    from .dc import run_dc
    from .rpms import run_rpms
    from .skillrl import run_skillrl
    from .agentspec import run_agentspec
    from .ontoguard import run_ontoguard
    BASELINES["agentspec"] = run_agentspec
    BASELINES["ontoguard"] = run_ontoguard
    BASELINES["ace"] = run_ace
    BASELINES["dc"] = run_dc
    BASELINES["rpms"] = run_rpms
    BASELINES["skillrl"] = run_skillrl
    BASELINES["adaplanner"] = run_adaplanner
    BASELINES["reflact"] = run_reflact
    BASELINES["autogen"] = run_autogen
    BASELINES["metagpt"] = run_metagpt


_register_extra()
