from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional


MAX_CHARS = 4000

CURATOR_MAX_TOKENS = 1024


def _cheatsheet_path(run_dir: str) -> str:
    return os.path.join(run_dir, "dc_cheatsheet.txt") if run_dir else ""


def _load(path: str) -> str:
    if path and os.path.exists(path):
        return open(path, encoding="utf-8").read().strip()
    return ""


def _save(path: str, text: str) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _render(cheatsheet: str) -> str:
    if not cheatsheet.strip():
        return ""
    return ("\nCHEATSHEET (curated from earlier episodes; reusable strategies and "
            "known failure modes):\n" + cheatsheet.strip() + "\n")


def _curate(llm, cheatsheet: str, task: Dict[str, Any], transcript: str,
            score: Optional[float], success: bool) -> str:
    outcome = (f"success={success}" if score is None
               else f"success={success}, score={score:.1f}")
    msg = (
        "You are the CURATOR of a persistent cheatsheet for an agent acting in a text "
        "environment. You will be given the current cheatsheet and the transcript of the "
        "episode that just finished.\n\n"
        "Your job is to output the NEW version of the ENTIRE cheatsheet. You may:\n"
        "- add a new insight if this episode revealed one that would change a future decision\n"
        "- refine or REMOVE existing entries that turned out to be wrong or unhelpful\n"
        "- consolidate overlapping entries for clarity and compactness\n\n"
        "Keep it concise, generalizable and action-oriented. Each line must be one "
        "imperative item, specific enough to name the actions or objects involved. "
        "No preamble, no numbering, no commentary — output only the cheatsheet itself.\n\n"
        f"Task type: {task.get('task_type', '?')}\nOutcome of this episode: {outcome}\n\n"
        f"CURRENT CHEATSHEET:\n{cheatsheet or '(empty)'}\n\n"
        f"EPISODE TRANSCRIPT:\n{transcript[-4000:]}\n")

    r = llm.chat([{"role": "user", "content": msg}],
                 temperature=0.0, max_tokens=CURATOR_MAX_TOKENS,
                 thinking=False, tag="dc_curate")
    out = (r.get("text") or "").strip()

    if not out:
        print("  [dc] curator returned empty; cheatsheet unchanged this episode")
        return cheatsheet

    if len(out) > MAX_CHARS:
        print(f"  [dc] cheatsheet {len(out)} chars > MAX_CHARS={MAX_CHARS}; truncating")
        out = out[:MAX_CHARS].rsplit("\n", 1)[0]
    return out


def run_dc(task: Dict[str, Any], cfg: Dict[str, Any], llm: Any, env: Any,
           max_turns: int = 50) -> Dict[str, Any]:
    from .embodied import run_react_style

    run_dir = cfg.get("_run_dir") or ""
    path = _cheatsheet_path(run_dir)
    cheatsheet = _load(path)

    out = run_react_style(task, cfg, llm, env, mode="act", max_turns=max_turns,
                          instr_suffix=_render(cheatsheet))

    try:
        traj = out.get("trajectory") or []
        transcript = "\n".join(f"{a} -> {o}" for a, o in traj)
        _raw_score = getattr(env, "score", None)
        score = None if _raw_score is None else float(_raw_score)
        success = bool(out.get("success"))
        new_cs = _curate(llm, cheatsheet, task, transcript, score, success)
        if new_cs != cheatsheet:
            _save(path, new_cs)
    except Exception as e:
        print(f"  [dc] cheatsheet update skipped: {type(e).__name__}: {e}")

    return out
