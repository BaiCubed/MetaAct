from __future__ import annotations

import time
from typing import Any, Dict, List

from .embodied import (_first_line, _load_prompts, build_instruction,
                       default_max_turns, is_invalid_step)

_REFLECT_INSTRUCTION = (
    "You will be given the history of a past experience in which you were placed in an "
    "environment and given a task to complete. You were unsuccessful in completing the "
    "task. Do not summarize your environment, but rather think about the strategy and "
    "path you took to attempt to complete the task. Devise a concise, new plan of action "
    "that accounts for your mistake with reference to specific actions that you should "
    "have taken. You will need this later when you are solving the same task. "
    "Give your plan after \"Plan\"."
)


def _reflect(llm: Any, scenario: str, memory: List[str]) -> str:
    mem_txt = ""
    if memory:
        mem_txt = "\n\nPlans from past attempts:\n" + "\n".join(
            f"- {m}" for m in memory[-3:]
        )
    prompt = f"{_REFLECT_INSTRUCTION}\n\n{scenario}{mem_txt}\n\nPlan:"
    resp = llm.chat(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=256,
        thinking=False,
        tag="reflexion_reflect",
    )
    return resp.get("text", "").strip().replace("\n", " ")[:600]


def run_reflexion(
    task: Dict[str, Any],
    cfg: Dict[str, Any],
    llm: Any,
    env: Any,
    max_turns: int = 50,
    max_trials: int = 3,
    skip_first_trial: bool = False,
    **kw: Any,
) -> Dict[str, Any]:
    prompts = _load_prompts()
    t0 = time.time()
    max_turns = default_max_turns(task, max_turns)
    memory: List[str] = []
    total_steps = 0
    total_turns = 0
    total_invalid = 0
    success = False
    last_traj: List = []
    goal = ""
    best_score = 0.0

    start_trial = 1
    if skip_first_trial and task.get("trial1_traj"):
        memory.append(_reflect(llm, task["trial1_traj"], memory))
        start_trial = 2

    for trial in range(start_trial, max_trials + 1):
        obs, info = env.reset(task)
        goal = info.get("goal", "")
        mem_txt = ""
        if memory:
            mem_txt = "\nYour memory for the task below:\n" + "\n".join(
                f"Trial {i}: {m}" for i, m in enumerate(memory[-3:])
            ) + "\n"
        ctx = (
            build_instruction(task, "react", prompts)
            + "\nHere is the task." + mem_txt + "\n"
            + obs
            + "\n>"
        )
        env_steps = 0
        done = False
        trial_traj: List = []
        for _ in range(1, max_turns):
            resp = llm.chat(
                [{"role": "user", "content": ctx}],
                temperature=0.0,
                max_tokens=128,
                thinking=False,
                tag="reflexion_turn",
            )
            out = _first_line(resp.get("text", "")) or "look"
            if out.lower().startswith("think:"):
                obs_text = "OK."
            else:
                obs_env, _, done, step_info = env.step(out)
                env_steps += 1
                obs_text = obs_env.strip() or "Nothing happens."
                if is_invalid_step(step_info, obs_text):
                    total_invalid += 1
                success = bool(step_info.get("won", False))
            trial_traj.append((out, obs_text))
            ctx += f" {out}\n{obs_text}\n>"
            if done or success or env_steps >= env.max_steps:
                break
        total_steps += env_steps
        total_turns += len(trial_traj)
        last_traj = trial_traj
        try:
            best_score = max(best_score, float(getattr(env, "score", 0.0) or 0.0))
        except (TypeError, ValueError):
            pass
        if success:
            break
        if trial < max_trials:
            scenario = goal + "\n" + "\n".join(
                f"> {a}\n{o}" for a, o in trial_traj
            )
            memory.append(_reflect(llm, scenario[-8000:], memory))

    return {
        "success": success,
        "steps": total_steps,
        "turns": total_turns,
        "invalid_actions": total_invalid,
        "latency_s": round(time.time() - t0, 1),
        "goal": goal,
        "trajectory": last_traj,
        "best_score": round(best_score, 1),
        "trials_used": trial if not skip_first_trial else trial,
    }
