from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

from .embodied import (_load_prompts, build_instruction,
                       default_max_turns, is_invalid_step)

_REFLACT_PROTOCOL = (
    "\nBefore each action you MUST ground your decision in the current world state. "
    "Every turn you output EXACTLY these two lines, in this order:\n"
    "  reflect: state=<what is actually true right now, from the last observation> | "
    "goal=<what the task requires> | gap=<what still has to happen>\n"
    "  action: <a single environment action>\n"
    "The reflection is the premise of the action, not a turn of its own: never emit a "
    "reflection without the action line that follows from it, and never emit an action "
    "that the stated gap does not require.\n"
)

#
#
#
_ACTION_TAG = "action:"
_REFLECT_TAGS = ("reflect:", "think:", "state=", "goal=", "gap=")

def _split_reflection_action(text: str) -> Tuple[str, str]:
    reflection = tagged = ""
    untagged: List[str] = []
    for raw in (text or "").splitlines():
        line = raw.strip().lstrip("> ").strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith(_ACTION_TAG):
            tagged = line[len(_ACTION_TAG):].strip()
        elif low.startswith(_REFLECT_TAGS):
            if not reflection:
                reflection = line
        else:
            untagged.append(line)
    action = tagged or (untagged[-1] if untagged else "")
    return reflection, action


def run_reflact(task: Dict[str, Any], cfg: Dict[str, Any], llm: Any, env: Any,
                max_turns: int = 50) -> Dict[str, Any]:
    prompts = _load_prompts()
    obs, info = env.reset(task)
    t0 = time.time()
    max_turns = default_max_turns(task, max_turns)

    instr = build_instruction(task, "react", prompts)
    instr = instr.replace(
        "either a single action, or 'think: ...' to reason", "one line as specified below")
    ctx = instr + _REFLACT_PROTOCOL + "\nHere is the task.\n" + obs + "\n>"

    env_steps = invalid = 0
    done = success = False
    n_reflect = 0
    trajectory: List[Tuple[str, str]] = []

    n_no_action = 0
    for _ in range(1, max_turns):
        resp = llm.chat([{"role": "user", "content": ctx}],
                        temperature=0.0, max_tokens=256,
                        thinking=False,
                        tag="reflact_turn")
        reflection, out = _split_reflection_action(resp.get("text", ""))
        if reflection:
            n_reflect += 1
        if not out:
            out = "look"
            n_no_action += 1

        obs_env, _, done, step_info = env.step(out)
        env_steps += 1
        obs_text = obs_env.strip() or "Nothing happens."
        if is_invalid_step(step_info, obs_text):
            invalid += 1
        success = bool(step_info.get("won", False))

        emitted = (reflection + "\n" + out) if reflection else out
        trajectory.append((emitted, obs_text))
        ctx += " " + emitted + "\n" + obs_text + "\n>"
        if done:
            break

    return {"success": bool(success), "steps": env_steps, "turns": len(trajectory),
            "invalid_actions": invalid, "latency_s": round(time.time() - t0, 1),
            "goal": info.get("goal", ""), "reflect_turns": n_reflect,
            "no_action_turns": n_no_action,
            "trajectory": trajectory}
