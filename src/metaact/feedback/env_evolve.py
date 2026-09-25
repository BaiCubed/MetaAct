from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, Optional

REQUIRED_PLACEHOLDERS: Dict[str, list] = {
    "action_actor": ["{admissible_actions}", "{observation}", "{goal}"],
    "task_planner": ["{goal}", "{observation}"],
    "action_critic": ["{admissible_actions}"],
}

PROTECTED_NODES = {"action_parser", "env_observer", "task_hub"}


def _facts_from_payload(payload: Dict[str, Any]) -> Dict[str, str]:
    state = payload.get("state")
    node_outputs = payload.get("node_outputs", {}) or {}
    recent = ""
    admissible = ""
    goal = ""
    if state is not None:
        goal = getattr(state, "goal", "")
        hist = getattr(state, "history", [])[-4:]
        recent = "; ".join(f"{a} -> {o[:60]}" for a, o in hist)
        admissible = ", ".join(getattr(state, "admissible", [])[:15])
    return {
        "goal": goal,
        "error": str(payload.get("error", ""))[:300],
        "recent_history": recent[:500],
        "admissible_sample": admissible[:600],
        "actor_output": (node_outputs.get("action_actor", "") or "")[:300],
        "planner_output": (node_outputs.get("task_planner", "") or "")[:300],
    }


def _blame(payload: Dict[str, Any]) -> str:
    err = str(payload.get("error", "")).lower()
    state = payload.get("state")
    if "grounded" in err or "admissible" in err or "invalid" in err:
        return "action_actor"
    if state is not None and getattr(state, "invalid_count", 0) >= 2:
        return "action_actor"
    return "task_planner"


def _rewrite_role_env(role: Any, facts: Dict[str, str], llm: Any) -> bool:
    backup = (role.system_template, role.user_template)
    sys = (
        "You are refining an embodied-agent role prompt that is failing in a text household "
        "environment. Fix the SPECIFIC failure shown in the feedback (e.g., copying commands "
        "exactly from the admissible list, avoiding repeated failed actions, searching unvisited "
        "places). Keep every {placeholder} that appears in the current templates. "
        "Return ONLY JSON with keys: system_template, user_template."
    )
    usr = (
        f"Role name: {role.name}\n"
        f"Current system_template:\n{role.system_template}\n\n"
        f"Current user_template:\n{role.user_template}\n\n"
        f"Environment feedback:\n{json.dumps(facts, ensure_ascii=False, indent=1)}\n\n"
        "Refine the templates minimally to fix this failure. Output pure JSON."
    )
    try:
        resp = llm.chat(
            [{"role": "system", "content": sys}, {"role": "user", "content": usr}],
            temperature=0.2, max_tokens=700,
            thinking=True, reasoning_effort="low", tag="env_evolver",
        )
        m = re.search(r"\{.*\}", resp.get("text", ""), re.S)
        data = json.loads(m.group(0) if m else resp.get("text", ""))
        st = str(data.get("system_template", "")).strip() or backup[0]
        ut = str(data.get("user_template", "")).strip() or backup[1]
        role.system_template = st[:1600]
        role.user_template = ut[:1600]
        required = REQUIRED_PLACEHOLDERS.get(role.name, [])
        blob = role.system_template + role.user_template
        if any(ph not in blob for ph in required):
            role.system_template, role.user_template = backup
            return False
        return True
    except Exception:
        role.system_template, role.user_template = backup
        return False


def build_env_evolver_hook(
    program: Any,
    cfg: Dict[str, Any],
    llm: Any,
    max_rewrites_per_episode: int = 2,
) -> Callable[[Dict[str, Any]], None]:
    counter = {"rewrites": 0}
    log = program.G.graph.setdefault("evolve_log", [])

    def hook(payload: Dict[str, Any]) -> None:
        try:
            if counter["rewrites"] >= max_rewrites_per_episode:
                return
            target = _blame(payload)
            if target in PROTECTED_NODES:
                return
            role = program.role_library.get(target)
            if role is None:
                return
            facts = _facts_from_payload(payload)
            ok = _rewrite_role_env(role, facts, llm)
            counter["rewrites"] += 1
            log.append({
                "step": getattr(payload.get("state"), "step", -1),
                "target": target,
                "applied": ok,
                "error": facts["error"],
            })
        except Exception:
            return

    return hook
