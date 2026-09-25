from __future__ import annotations

import json
import os
import subprocess
from typing import Any, Dict, List, Optional, Tuple

_BRIDGE_PY = os.environ.get("WEBSHOP_PYTHON", "python")
_BRIDGE_SCRIPT = os.environ.get("WEBSHOP_BRIDGE_SCRIPT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "third_party", "webshop_bridge", "bridge_server.py")))


class _Bridge:
    _proc: Optional[subprocess.Popen] = None

    @classmethod
    def get(cls) -> subprocess.Popen:
        if cls._proc is None or cls._proc.poll() is not None:
            cls._proc = subprocess.Popen(
                [_BRIDGE_PY, _BRIDGE_SCRIPT],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=open(os.devnull, "w"), text=True, bufsize=1,
            )
            while True:
                line = cls._proc.stdout.readline()
                if not line:
                    raise RuntimeError("webshop bridge died during startup")
                try:
                    if json.loads(line).get("ready"):
                        break
                except json.JSONDecodeError:
                    continue
        return cls._proc

    @classmethod
    def call(cls, req: Dict[str, Any]) -> Dict[str, Any]:
        p = cls.get()
        p.stdin.write(json.dumps(req) + "\n")
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("webshop bridge closed unexpectedly")
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue


class WebShopEnv:
    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        env_cfg = (cfg or {}).get("env", {})
        ws_cfg = (cfg or {}).get("webshop", {})
        self.max_steps: int = int(ws_cfg.get("max_steps", 15))
        self._score: float = 0.0
        self._goal: str = ""

    def reset(self, task: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        r = _Bridge.call({"cmd": "reset", "session": task.get("session", "fixed_0")})
        if not r.get("ok"):
            raise RuntimeError(f"webshop reset failed: {r.get('error')}")
        self._score = 0.0
        self._goal = r.get("goal", "")
        return r["obs"], {"won": False, "goal": self._goal}

    def step(self, action: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        r = _Bridge.call({"cmd": "step", "action": (action or "").strip()})
        if not r.get("ok"):
            return f"Invalid action. ({r.get('error')})", 0.0, False, {"won": False}
        if r["done"]:
            self._score = float(r.get("score", 0.0))
        won = bool(r["done"] and r.get("reward", 0.0) >= 1.0)
        return r["obs"], float(r.get("reward", 0.0)), bool(r["done"]), {"won": won}

    def admissible_actions(self) -> List[str]:
        r = _Bridge.call({"cmd": "actions"})
        if not r.get("ok"):
            return []
        acts = r.get("actions", {})
        out: List[str] = []
        if isinstance(acts, dict):
            if acts.get("has_search_bar"):
                out.append("search[<your query>]")
            out.extend(f"click[{c}]" for c in acts.get("clickables", []))
        elif isinstance(acts, list):
            out = [str(a) for a in acts]
        return out

    @property
    def score(self) -> float:
        return self._score

    def close(self) -> None:
        pass
