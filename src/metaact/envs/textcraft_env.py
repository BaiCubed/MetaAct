from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
_VENDOR = os.path.join(_ROOT, "third_party")
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)

_RECIPES_DIR = os.path.join(_ROOT, "data", "textcraft")
_GOAL_RE = re.compile(r"Goal:\s*craft\s+(.+?)\.\s*$")
_INVALID_PREFIX = "Could not "


class _StepTimeout(Exception):
    pass


class TextCraftEnv:
    _shared = None

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        env_cfg = (cfg or {}).get("env", {})
        tc_cfg = (cfg or {}).get("textcraft", {})
        self.max_steps: int = int(tc_cfg.get("max_steps", env_cfg.get("max_steps", 50)))
        self.admissible_cap: int = int(tc_cfg.get("admissible_cap", 2000))
        self.minecraft_dir: str = str(tc_cfg.get("minecraft_dir", _RECIPES_DIR))
        self._env = None
        self._goal_id: str = ""
        self._required: Set[str] = set()
        self._obtained: Set[str] = set()
        self._craft_cmds: List[str] = []
        self._base_items: List[str] = []
        self._won: bool = False
        self._timeouts: int = 0
        self.step_timeout_s: int = int(tc_cfg.get("step_timeout_s", 20))

    def _backend(self):
        if TextCraftEnv._shared is None:
            from textcraft.env import TextCraft
            TextCraftEnv._shared = TextCraft(minecraft_dir=self.minecraft_dir)
        return TextCraftEnv._shared

    def reset(self, task: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        env = self._backend()
        seed = int(task.get("seed", task.get("variation", 0)))
        obs, _info = env.reset(seed=seed)
        self._env = env
        self._won = False
        self._obtained = set()
        self._timeouts = 0
        self._goal_id = str(getattr(env, "goal", "") or "")

        self._required = set()
        try:
            recipes, _distractors = env.crafting_tree.create_recipe_set(self._goal_id)
            for r in recipes:
                iid = r.output_item.item_tag.item_id
                if iid:
                    self._required.add(iid)
        except Exception:
            pass
        self._required.discard(None)

        self._craft_cmds, self._base_items = self._parse_action_space(obs, env)

        m = _GOAL_RE.search(obs.strip())
        goal = f"craft {m.group(1)}" if m else f"craft {self._goal_id}"
        return obs.strip(), {"won": False, "goal": goal}

    def step(self, action: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        assert self._env is not None, "call reset() first"
        act = (action or "").strip()
        try:
            obs, reward, terminated, _truncated, _info = self._step_guarded(act)
        except _StepTimeout:
            self._timeouts += 1
            obs, reward, terminated = f"Could not execute {act}", 0, False
        obs = (obs or "").strip()

        m = re.match(r"Crafted \d+ (\S+)", obs)
        if m:
            self._obtained.add(m.group(1))
        if terminated or (self._goal_id and self._goal_id in self._obtained):
            self._won = True

        invalid = obs.startswith(_INVALID_PREFIX)
        return (obs, float(reward or 0.0), bool(terminated),
                {"won": self._won, "score": self.score, "invalid": invalid})

    def _step_guarded(self, act: str):
        if not self.step_timeout_s:
            return self._env.step(act)
        import signal
        if not hasattr(signal, "SIGALRM"):
            return self._env.step(act)

        def _on_alarm(signum, frame):
            raise _StepTimeout()

        prev = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(self.step_timeout_s)
        try:
            return self._env.step(act)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev)

    @property
    def timeouts(self) -> int:
        return self._timeouts

    def admissible_actions(self) -> List[str]:
        if self._env is None:
            return []
        acts = list(self._craft_cmds)
        acts += [f"get 1 {it}" for it in self._base_items]
        acts.append("inventory")
        return acts[: self.admissible_cap]

    @property
    def score(self) -> float:
        if self._won:
            return 100.0
        if not self._required:
            return 0.0
        hit = len(self._obtained & self._required)
        return round(100.0 * hit / len(self._required), 2)

    def close(self) -> None:
        self._env = None

    # ------------------------------------------------------------------
    @staticmethod
    def _parse_action_space(obs: str, env) -> Tuple[List[str], List[str]]:
        craft_cmds: List[str] = []
        for line in obs.split("\n"):
            line = line.strip()
            if line.startswith("craft ") and " using " in line:
                craft_cmds.append(line)

        tree = getattr(env, "crafting_tree", None)
        base: List[str] = []
        if tree is not None:
            seen: Set[str] = set()
            for line in craft_cmds:
                inputs = line.split(" using ", 1)[1]
                for part in inputs.split(","):
                    name = re.sub(r"^\s*\d+\s+", "", part).strip()
                    if not name or name in seen:
                        continue
                    seen.add(name)
                    item_id = "minecraft:" + name.replace(" ", "_")
                    try:
                        if tree.is_tag(item_id):
                            continue
                        if tree.is_craftable(item_id):
                            continue
                        if not tree.is_valid_item(item_id):
                            continue
                    except Exception:
                        continue
                    base.append(name)
        return craft_cmds, sorted(base)
