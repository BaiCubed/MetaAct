from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

from .embodied import (_first_line, _load_prompts, build_instruction, is_invalid_step,
                       default_max_turns)


def run_autogen(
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
    t0 = time.time()
    max_turns = default_max_turns(task, max_turns)

    instr = build_instruction(task, "react", prompts)
    system = (
        "You are a helpful assistant controlling an agent in a text "
        "environment. Each turn reply in one of these forms:\n"
        "THOUGHT: <your reasoning> (executor replies OK.)\n"
        "ACTION: <one environment command>\n"
        "Never put an action inside a THOUGHT. When the task is completed, reply "
        "TERMINATE.\n"
        + instr.replace("> think:", "THOUGHT:").replace("think: ", "THOUGHT: ")
        .replace("> ", "ACTION: ")
    )
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Here is the task.\n{obs}"},
    ]

    env_steps = 0
    invalid = 0
    success = False
    done = False
    trajectory: List[Tuple[str, str]] = []

    import re as _re
    for _ in range(1, max_turns):
        resp = llm.chat(messages, temperature=0.0, max_tokens=128,
                        thinking=False, tag="autogen_assistant")
        text = (resp.get("text") or "").strip()
        m = _re.search(r"ACTION:\s*(.+)", text)
        first = _first_line(text)
        if "TERMINATE" in text.upper() and not m:
            break
        is_thought = (not m) and first.lower().startswith(("thought", "think"))
        if m:
            out = m.group(1).strip().splitlines()[0].rstrip(".")
        else:
            out = first or "look"
        if is_thought:
            obs_text = "OK."
        else:
            obs_env, _, done, step_info = env.step(out)
            env_steps += 1
            obs_text = obs_env.strip() or "Nothing happens."
            if is_invalid_step(step_info, obs_text):
                invalid += 1
            success = bool(step_info.get("won", False))
        trajectory.append((out, obs_text))
        messages.append({"role": "assistant", "content": text[:400]})
        messages.append({"role": "user", "content": obs_text})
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
