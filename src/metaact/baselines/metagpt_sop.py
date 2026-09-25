from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

from .embodied import (_TYPE_TO_PROMPT, _first_line, _load_prompts,
                       build_instruction, default_max_turns, is_invalid_step)


def _example_for(task: Dict[str, Any], prompts: Dict[str, str]) -> str:
    ds = str(task.get("dataset", "")).lower()
    if ds in {"sciworld", "scienceworld", "webshop", "textcraft", "tc"}:
        return build_instruction(task, "react", prompts)
    key = _TYPE_TO_PROMPT.get(str(task.get("task_type", "")), "put")
    return (prompts.get(f"react_{key}_0", "") or "").strip()


def run_metagpt(
    task: Dict[str, Any],
    cfg: Dict[str, Any],
    llm: Any,
    env: Any,
    max_turns: int = 50,
    **kw: Any,
) -> Dict[str, Any]:
    prompts = _load_prompts()
    obs, info = env.reset(task)
    goal = info.get("goal", "")
    tt = str(task.get("task_type", ""))
    t0 = time.time()
    max_turns = default_max_turns(task, max_turns)

    r = llm.chat(
        [{"role": "system", "content":
            "You are the Manager in an assembly line controlling an agent in a "
            "text environment. Produce a task document with EXACTLY these sections:\n"
            "GOAL: <parsed goal>\nSUBTASKS:\n1. ...\nACCEPTANCE: <how to know the "
            "task is done>\nKeep it under 12 lines."},
         {"role": "user", "content":
            f"Example trajectory of a similar task:\n{_example_for(task, prompts)}\n\n"
            f"Initial observation:\n{obs}\n\nTask: {goal}\nTask document:"}],
        temperature=0.0, max_tokens=512, thinking=False, tag="metagpt_manager",
    )
    doc = (r.get("text") or "").strip()[:1500]

    _ds = str(task.get("dataset", "")).lower()
    if _ds in {"sciworld", "scienceworld"}:
        _menu = ("teleport to <room> / open <thing> / activate <device> / "
                 "pick up <obj> / pour <x> in <y> / use <tool> on <obj> / "
                 "focus on <obj> (ONLY when the task asks) / wait")
        _domain = "science-experiment (ScienceWorld)"
    elif _ds in {"textcraft", "tc"}:
        _menu = ("craft [count] [item] using [count] [item], [count] [item] / "
                 "get [count] [item] (base materials only) / inventory")
        _domain = "text crafting (TextCraft, Minecraft recipes)"
    elif _ds == "webshop":
        _menu = "search[<query>] / click[<button copied from the page>]"
        _domain = "online-shopping (WebShop)"
    else:
        _menu = ("go to X / open X / take X from Y / move X to Y / "
                 "clean|heat|cool X with Y / use X")
        _domain = "household (ALFWorld)"
    eng_system = (
        f"You are the Engineer in an assembly line controlling a {_domain} "
        "agent. Follow the Manager's task document. Each turn output exactly "
        f"ONE environment command ({_menu}). No explanations.\n\n"
        f"TASK DOCUMENT:\n{doc}"
    )

    env_steps = 0
    invalid = 0
    success = False
    done = False
    trajectory: List[Tuple[str, str]] = []
    history: List[str] = []

    for turn in range(1, max_turns):
        hist = "\n".join(history[-12:])
        r = llm.chat(
            [{"role": "system", "content": eng_system},
             {"role": "user", "content":
                f"Recent history:\n{hist}\nCurrent observation: {obs}\nCommand:"}],
            temperature=0.0, max_tokens=64, thinking=False, tag="metagpt_engineer",
        )
        out = _first_line(r.get("text", "")) or "look"

        if turn % 5 == 0:
            rq = llm.chat(
                [{"role": "system", "content":
                    "You are QA in the assembly line. Check the Engineer's proposed "
                    "command against the task document and history. If it is a valid "
                    "command format and not an obviously repeated failure, reply "
                    "APPROVE. Otherwise reply with ONE corrected command."},
                 {"role": "user", "content":
                    f"TASK DOCUMENT:\n{doc}\nRecent history:\n{hist}\n"
                    f"Proposed: {out}\nVerdict:"}],
                temperature=0.0, max_tokens=64, thinking=False, tag="metagpt_qa",
            )
            v = _first_line(rq.get("text", ""))
            if v and "APPROVE" not in v.upper():
                out = v

        obs_env, _, done, step_info = env.step(out)
        env_steps += 1
        obs_text = obs_env.strip() or "Nothing happens."
        if is_invalid_step(step_info, obs_text):
            invalid += 1
        success = bool(step_info.get("won", False))
        trajectory.append((out, obs_text))
        history.append(f"> {out}\n{obs_text}")
        obs = obs_text
        if done or success or env_steps >= env.max_steps:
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
