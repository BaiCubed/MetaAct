from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

_WS_RE = re.compile(r"\n\s*\n+")


class SciWorldEnv:
    _shared = None

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        env_cfg = (cfg or {}).get("env", {})
        sw_cfg = (cfg or {}).get("sciworld", {})
        self.max_steps: int = int(sw_cfg.get("max_steps", env_cfg.get("max_steps", 50)))
        self.simplification: str = str(sw_cfg.get("simplification", "easy"))
        self.admissible_cap: int = int(sw_cfg.get("admissible_cap", 2000))
        self._score: float = 0.0
        self._env = None

    def _backend(self):
        if SciWorldEnv._shared is None:
            from scienceworld import ScienceWorldEnv as _SW
            SciWorldEnv._shared = _SW("", envStepLimit=self.max_steps)
        return SciWorldEnv._shared

    def reset(self, task: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        env = self._backend()
        env.load(task["task_name"], int(task.get("variation", 0)),
                 simplificationStr=self.simplification)
        obs, _info = env.reset()
        self._env = env
        self._score = 0.0
        goal = env.get_task_description().strip()
        obs = self._clean(obs)
        return f"{obs}\n\nYour task is to: {goal}", {"won": False, "goal": goal}

    def step(self, action: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        assert self._env is not None, "call reset() first"
        obs, reward, done, info = self._env.step((action or "").strip())
        score = float(info.get("score", 0.0))
        self._score = max(self._score, score)
        won = score >= 100.0
        return (self._clean(obs), float(reward or 0.0), bool(done or won),
                {"won": won, "score": score})

    def admissible_actions(self) -> List[str]:
        if self._env is None:
            return []
        try:
            combos = self._env.get_valid_action_object_combinations()
        except Exception:
            return []
        return combos[: self.admissible_cap]

    @property
    def score(self) -> float:
        return self._score

    def close(self) -> None:
        self._env = None

    @staticmethod
    def _clean(obs: str) -> str:
        return _WS_RE.sub("\n", (obs or "").replace("\t", "  ")).strip()
