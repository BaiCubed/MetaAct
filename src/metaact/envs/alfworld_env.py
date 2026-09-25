from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import textworld
import textworld.gym as tw_gym
from textworld import EnvInfos

TASK_TYPES = (
    "pick_and_place_simple",
    "pick_two_obj_and_place",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
)

_BANNER_RE = re.compile(r"-=\s*Welcome to TextWorld, ALFRED!\s*=-\s*", re.IGNORECASE)


def task_type_from_path(game_file: str) -> str:
    for t in TASK_TYPES:
        if t in game_file:
            return t
    return "unknown"


def _clean_obs(obs: str) -> str:
    obs = _BANNER_RE.sub("", obs)
    return obs.strip()


_PUT_ALIAS = re.compile(
    r"^(?:put|place)\s+(.+?)\s+(?:in/on|in|on|into|onto)\s+(.+)$", re.IGNORECASE
)


def normalize_action(action: str) -> str:
    a = (action or "").strip().rstrip(".")
    m = _PUT_ALIAS.match(a)
    if m:
        a = f"move {m.group(1)} to {m.group(2)}"
    return a


class ALFWorldEnv:

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        env_cfg = (cfg or {}).get("env", {})
        self.max_steps: int = int(env_cfg.get("max_steps", 50))
        self._env = None
        self._admissible: List[str] = []
        self._goal: str = ""

    def reset(self, task: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        game_file = task["game_file"]
        if not os.path.exists(game_file):
            raise FileNotFoundError(f"game file not found: {game_file}")
        self.close()

        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

        request_infos = EnvInfos(admissible_commands=True, won=True)
        env_id = tw_gym.register_game(
            game_file,
            request_infos,
            max_episode_steps=self.max_steps,
            wrappers=[AlfredDemangler()],
        )
        self._env = tw_gym.make(env_id)
        obs, infos = self._env.reset()
        obs = _clean_obs(obs)
        self._admissible = self._filter_commands(list(infos.get("admissible_commands", [])))
        self._goal = self._extract_goal(obs)
        info = {"won": False, "goal": self._goal}
        return obs, info

    def step(self, action: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        assert self._env is not None, "call reset() first"
        obs, score, done, infos = self._env.step(normalize_action(action))
        obs = _clean_obs(obs)
        self._admissible = self._filter_commands(list(infos.get("admissible_commands", [])))
        won = bool(infos.get("won", False))
        info = {"won": won}
        return obs, float(score or 0.0), bool(done), info

    def admissible_actions(self) -> List[str]:
        return list(self._admissible)

    def close(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None

    # ------------------------------------------------------------------
    @staticmethod
    def _extract_goal(obs: str) -> str:
        m = re.search(r"Your task is to:\s*(.+)", obs)
        return m.group(1).strip() if m else ""

    @staticmethod
    def _filter_commands(cmds: List[str]) -> List[str]:
        drop = {"look", "inventory", "help"}
        kept = [c for c in cmds if c not in drop]
        kept.extend(c for c in ("look", "inventory") if c in cmds)
        return kept
