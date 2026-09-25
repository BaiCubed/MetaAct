from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Dict, List


REFLECT_ROUNDS = 2
MAX_BULLETS = 40

DEDUP_TAU = 0.55

_SBERT = None


def _embed(texts: List[str]):
    global _SBERT
    try:
        if _SBERT is None:
            from sentence_transformers import SentenceTransformer
            _SBERT = SentenceTransformer("all-MiniLM-L6-v2")
        return _SBERT.encode(texts, normalize_embeddings=True)
    except Exception:
        return None


def _sim(a: str, b: str, va=None, vb=None) -> float:
    if va is not None and vb is not None:
        return float((va * vb).sum())
    ta, tb = set(a.lower().split()), set(b.lower().split())
    return len(ta & tb) / max(1, len(ta | tb))


# ---------------------------------------------------------------- playbook
class Playbook:

    def __init__(self, path: str):
        self.path = path
        self.bullets: List[Dict[str, Any]] = []
        if path and os.path.exists(path):
            self.bullets = [json.loads(l) for l in open(path, encoding="utf-8")]

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for b in self.bullets:
                f.write(json.dumps(b, ensure_ascii=False) + "\n")

    def render(self, limit: int = MAX_BULLETS) -> str:
        if not self.bullets:
            return ""
        top = sorted(self.bullets, key=lambda b: b["helpful"] - b["harmful"], reverse=True)[:limit]
        lines = [f"- {b['content']}" for b in top]
        return ("\nPLAYBOOK (accumulated from earlier episodes; each line is a reusable "
                "strategy or a known failure mode):\n" + "\n".join(lines) + "\n")

    def merge(self, deltas: List[str], helped: bool) -> None:
        vecs = _embed([b["content"] for b in self.bullets] + deltas)
        nb = len(self.bullets)
        for k, d in enumerate(deltas):
            d = d.strip()
            if not d:
                continue
            vd = vecs[nb + k] if vecs is not None else None
            hit = None
            for i, b in enumerate(self.bullets):
                vb = vecs[i] if vecs is not None else None
                if _sim(b["content"], d, vb, vd) >= DEDUP_TAU:
                    hit = i
                    break
            if hit is None:
                self.bullets.append({
                    "id": hashlib.md5(d.encode("utf-8")).hexdigest()[:8],
                    "content": d, "helpful": int(helped), "harmful": int(not helped)})
            else:
                self.bullets[hit]["helpful"] += int(helped)
                self.bullets[hit]["harmful"] += int(not helped)
        if len(self.bullets) > MAX_BULLETS:
            self.bullets.sort(key=lambda b: b["helpful"] - b["harmful"], reverse=True)
            self.bullets = self.bullets[:MAX_BULLETS]
        self.save()


# ---------------------------------------------------------------- roles
def _reflect(llm, task: Dict[str, Any], transcript: str, score: float,
             success: bool) -> List[str]:
    outcome = f"success={success}, score={score:.1f}"
    msg = (
        "You are the Reflector in an agentic context-engineering loop.\n"
        f"Task type: {task.get('task_type', '?')}\nOutcome: {outcome}\n"
        "Below is the agent's trajectory. Extract at most THREE short, reusable bullets: "
        "concrete strategies that worked, or concrete failure modes to avoid. "
        "Each bullet must be one line, imperative, and specific to what actually happened "
        "(name the actions or objects involved). No preamble, one bullet per line, no numbering.\n\n"
        f"TRAJECTORY:\n{transcript[-4000:]}\n")
    out = ""
    for rd in range(REFLECT_ROUNDS):
        r = llm.chat([{"role": "user", "content": msg if not out else
                       msg + f"\nYour previous draft:\n{out}\nRefine it: drop anything generic "
                              "or already obvious, keep only what would change a future decision."}],
                     temperature=0.0, max_tokens=512, thinking=False, tag="ace_reflect")
        out = (r.get("text") or "").strip()
        if not out:
            print(f"  [ace] reflector returned empty at round {rd + 1}; "
                  f"no lessons extracted from this episode")
            break
    lines = [l.strip(" -•\t") for l in out.splitlines() if l.strip()]
    return [l for l in lines if len(l) > 12][:3]


# ---------------------------------------------------------------- runner
def run_ace(task: Dict[str, Any], cfg: Dict[str, Any], llm: Any, env: Any,
            max_turns: int = 50) -> Dict[str, Any]:
    from .embodied import run_react_style

    run_dir = cfg.get("_run_dir") or ""
    pb = Playbook(os.path.join(run_dir, "ace_playbook.jsonl") if run_dir else "")

    out = run_react_style(task, cfg, llm, env, mode="act", max_turns=max_turns,
                          instr_suffix=pb.render())

    try:
        traj = out.get("trajectory") or []
        transcript = "\n".join(f"{a} -> {o}" for a, o in traj)
        score = float(getattr(env, "score", 0.0) or 0.0)
        success = bool(out.get("success"))
        deltas = _reflect(llm, task, transcript, score, success)
        if deltas:
            pb.merge(deltas, helped=success or score >= 50)
    except Exception as e:
        print(f"  [ace] playbook update skipped: {type(e).__name__}: {e}")

    return out
