from __future__ import annotations

from typing import Any, Dict


def make_env(task: Dict[str, Any], cfg: Dict[str, Any]):
    ds = str(task.get("dataset", "")).lower()
    if ds == "alfworld" or "game_file" in task:
        from .alfworld_env import ALFWorldEnv

        return ALFWorldEnv(cfg)
    if ds in {"sciworld", "scienceworld"}:
        from .sciworld_env import SciWorldEnv

        return SciWorldEnv(cfg)
    if ds == "webshop":
        from .webshop_env import WebShopEnv

        return WebShopEnv(cfg)
    if ds in {"textcraft", "tc"}:
        from .textcraft_env import TextCraftEnv

        return TextCraftEnv(cfg)
    raise ValueError(f"no environment registered for dataset={ds!r}")
