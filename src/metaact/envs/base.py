from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple


class TextEnv(Protocol):

    max_steps: int

    def reset(self, task: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        ...

    def step(self, action: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        ...

    def admissible_actions(self) -> List[str]:
        ...

    def close(self) -> None:
        ...


@dataclass
class EpisodeState:

    goal: str
    observation: str
    admissible: List[str] = field(default_factory=list)
    history: List[Tuple[str, str]] = field(default_factory=list)  # (action, obs)
    memory: Dict[str, Any] = field(default_factory=dict)
    step: int = 0
    max_steps: int = 50
    invalid_count: int = 0
    last_error: str = ""
    score: float = 0.0
    done: bool = False
    success: bool = False

    def record(self, action: str, obs: str) -> None:
        self.history.append((action, obs))


def format_history(state: EpisodeState, window: int = 8) -> str:
    if not state.history:
        return "(no actions taken yet)"
    lines: List[str] = []
    older = state.history[:-window]
    if older:
        acts = ", ".join(a for a, _ in older[-12:])
        lines.append(f"[earlier actions: {acts}]")
    for act, obs in state.history[-window:]:
        obs_short = obs.strip().replace("\n", " ")
        if len(obs_short) > 220:
            obs_short = obs_short[:220] + "…"
        lines.append(f"> {act}\n{obs_short}")
    return "\n".join(lines)


_STEP_TASK_KEYS = (
    "id",
    "dataset",
    "task_type",
    "lessons",
    "fewshot",
)


def make_step_task(
    state: EpisodeState,
    task: Dict[str, Any],
    admissible_topk: int = 40,
    history_window: int = 8,
    hide_list: bool = False,
    hide_full: bool = False,
) -> Dict[str, Any]:
    go_cmds = [a for a in state.admissible if a.startswith("go to ")]
    other_cmds = [a for a in state.admissible if not a.startswith("go to ")]
    other_cap = admissible_topk * 2
    other_truncated = False
    if len(other_cmds) > other_cap:
        by_verb: Dict[str, List[str]] = {}
        verb_order: List[str] = []
        for c in other_cmds:
            v = c.split()[0]
            if v not in by_verb:
                by_verb[v] = []
                verb_order.append(v)
            by_verb[v].append(c)
        picked: List[str] = []
        i = 0
        while len(picked) < other_cap:
            advanced = False
            for v in verb_order:
                if i < len(by_verb[v]):
                    picked.append(by_verb[v][i])
                    advanced = True
                    if len(picked) >= other_cap:
                        break
            if not advanced:
                break
            i += 1
        other_cmds = picked
        other_truncated = True
    keep_go = max(4, admissible_topk - min(len(other_cmds), admissible_topk))
    admissible = other_cmds + go_cmds[:keep_go]
    truncated = len(go_cmds) > keep_go or other_truncated
    step_task: Dict[str, Any] = {k: task[k] for k in _STEP_TASK_KEYS if k in task}
    step_task.update(
        {
            "question": state.goal,
            "goal": state.goal,
            "observation": state.observation,
            "admissible_actions": "\n".join(f"- {a}" for a in admissible)
            + ("\n- (…more navigation targets exist)" if truncated else ""),
            "admissible_actions_full": "\n".join(f"- {a}" for a in state.admissible),
            "history": format_history(state, window=history_window),
            "memory": state.memory.get("summary", ""),
            "plan": state.memory.get("plan", ""),
            "step": state.step,
            "max_steps": state.max_steps,
            "last_error": state.last_error,
        }
    )
    if hide_list or hide_full:
        step_task["admissible_actions"] = ""
    if hide_full:
        step_task["admissible_actions_full"] = ""
    return step_task
