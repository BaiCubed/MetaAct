from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional


class TrackedLLM:

    def __init__(self, inner: Any, log_path: str, run_id: str = ""):
        self.inner = inner
        self.log_path = log_path
        self.run_id = run_id
        self._ctx: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}
        self.node_params: Dict[str, Dict[str, Any]] = {}
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    def set_node_params(self, mapping: Dict[str, Dict[str, Any]]) -> None:
        self.node_params = dict(mapping or {})

    # ------------------------------------------------------------------
    def set_context(self, **ctx: Any) -> None:
        for k, v in ctx.items():
            if v is None:
                self._ctx.pop(k, None)
            else:
                self._ctx[k] = v

    def chat(self, messages: List[Dict[str, Any]], temperature: Optional[float] = None,
             max_tokens: Optional[int] = None, **kwargs: Any) -> Dict[str, Any]:
        tag = kwargs.pop("tag", None)
        node = tag or self._ctx.get("node")
        if node and node in self.node_params:
            for k, v in self.node_params[node].items():
                if k == "max_tokens":
                    if max_tokens is None:
                        max_tokens = v
                elif k not in kwargs:
                    kwargs[k] = v
        t0 = time.time()
        out = self.inner.chat(messages, temperature=temperature, max_tokens=max_tokens, **kwargs)
        latency_ms = int((time.time() - t0) * 1000)
        u = out.get("usage", {}) or {}
        row = {
            "ts": round(time.time(), 3),
            "run": self.run_id,
            **self._ctx,
            **({"node": tag} if tag else {}),
            "thinking": bool(kwargs.get("thinking", False)),
            "prompt_tokens": int(u.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(u.get("completion_tokens", 0) or 0),
            "total_tokens": int(u.get("total_tokens", 0) or 0),
            "latency_ms": latency_ms,
        }
        with self._lock:
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                self._totals[k] += row[k]
            self._totals["calls"] += 1
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return out

    # ------------------------------------------------------------------
    @property
    def totals(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._totals)

    def episode_usage(self, episode_id: str) -> Dict[str, int]:
        agg = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}
        if not os.path.exists(self.log_path):
            return agg
        with open(self.log_path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("episode") == episode_id:
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        agg[k] += int(row.get(k, 0) or 0)
                    agg["calls"] += 1
        return agg


def summarize_cost(log_path: str) -> Dict[str, Any]:
    by_episode: Dict[str, int] = {}
    by_node: Dict[str, int] = {}
    total = 0
    calls = 0
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = int(row.get("total_tokens", 0) or 0)
            total += t
            calls += 1
            ep = row.get("episode")
            if ep:
                by_episode[ep] = by_episode.get(ep, 0) + t
            node = row.get("node")
            if node:
                by_node[node] = by_node.get(node, 0) + t
    n_ep = max(1, len(by_episode))
    return {
        "total_tokens": total,
        "calls": calls,
        "episodes": len(by_episode),
        "tokens_per_episode": round(total / n_ep, 1),
        "by_node": dict(sorted(by_node.items(), key=lambda kv: -kv[1])),
    }
