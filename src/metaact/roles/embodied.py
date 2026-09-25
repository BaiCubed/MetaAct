from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List

from .schema import RoleProfile

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

_ACTION_LINE = re.compile(r"(?:^|\n)\s*(?:Action|ACTION)\s*[:：]\s*(.+)", re.IGNORECASE)


def _extract_action_text(text: str) -> str:
    m = list(_ACTION_LINE.finditer(text or ""))
    if m:
        return m[-1].group(1).strip()
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    for line in reversed(lines):
        if line.lower().startswith(("think", "reason", "plan", "note")):
            continue
        return line
    return ""


def _parse_admissible(task: Dict[str, Any]) -> List[str]:
    raw = str(task.get("admissible_actions_full", "") or task.get("admissible_actions", ""))
    cmds = []
    for line in raw.splitlines():
        line = line.strip().lstrip("-").strip()
        if line and not line.startswith("("):
            cmds.append(line)
    return cmds


def ground_action(proposal: str, admissible: List[str]) -> Dict[str, Any]:
    p = (proposal or "").strip().rstrip(".").lower()
    if not p:
        return {"action": "look", "grounded": False, "score": 0.0}
    low = [a.lower() for a in admissible]
    if p in low:
        return {"action": admissible[low.index(p)], "grounded": True, "score": 1.0}
    match = difflib.get_close_matches(p, low, n=1, cutoff=0.55)
    if match:
        idx = low.index(match[0])
        score = difflib.SequenceMatcher(None, p, match[0]).ratio()
        return {"action": admissible[idx], "grounded": False, "score": round(score, 3)}
    return {"action": "", "grounded": False, "score": 0.0}


def _action_parser_handler(ctx: Dict[str, Any]) -> str:
    task = ctx.get("task", {}) or {}
    inputs: Dict[str, str] = ctx.get("inputs", {}) or {}
    admissible = _parse_admissible(task)

    proposal = ""
    for nid, text in inputs.items():
        if "critic" in nid:
            cand = _extract_action_text(text)
            if cand and not cand.upper().startswith("APPROVE"):
                proposal = cand
                break
    if not proposal:
        for nid, text in inputs.items():
            if "actor" in nid:
                proposal = _extract_action_text(text)
                break
    if not proposal and inputs:
        proposal = _extract_action_text(list(inputs.values())[-1])

    if not admissible:
        return f"ACTION: {proposal}" if proposal else "INVALID_ACTION: (empty)"

    g = ground_action(proposal, admissible)
    if g["action"] and g["grounded"]:
        return f"ACTION: {g['action']}"
    if str(task.get("dataset", "")).lower() == "webshop":
        pl = proposal.lower()
        if pl.startswith("search["):
            if any(a.lower().startswith("search[") for a in admissible):
                return f"ACTION: {proposal}"
            return (f"INVALID_ACTION: {proposal} (no search bar here — "
                    f"click[Back to Search] first)")
        if g["action"] and g["score"] >= 0.85 and not g["action"].lower().startswith("search["):
            return f"ACTION: {g['action']} [REGROUNDED from: {proposal}]"
        return f"ACTION: {proposal}"
    if str(task.get("dataset", "")).lower() in {"sciworld", "scienceworld"}:
        if g["action"] and g["score"] >= 0.85:
            return f"ACTION: {g['action']} [REGROUNDED from: {proposal}]"
        return f"ACTION: {proposal}"
    if str(task.get("dataset", "")).lower() in {"textcraft", "tc"}:
        if not proposal:
            return "INVALID_ACTION: (empty)"
        return f"ACTION: {proposal}"
    if g["action"]:
        return f"ACTION: {g['action']} [REGROUNDED from: {proposal}]"
    return f"INVALID_ACTION: {proposal}"


def _env_observer_handler(ctx: Dict[str, Any]) -> str:
    task = ctx.get("task", {}) or {}
    parts = [
        f"GOAL: {task.get('goal', '')}",
        f"STEP: {task.get('step', '?')}/{task.get('max_steps', '?')}",
        f"OBSERVATION: {task.get('observation', '')}",
    ]
    mem = str(task.get("memory", "")).strip()
    if mem:
        parts.append(f"PROGRESS: {mem}")
    plan = str(task.get("plan", "")).strip()
    if plan:
        parts.append(f"CURRENT PLAN: {plan}")
    err = str(task.get("last_error", "")).strip()
    if err:
        parts.append(f"LAST PROBLEM: {err}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

EMBODIED_ROLES: Dict[str, RoleProfile] = {
    "env_observer": RoleProfile(
        name="env_observer",
        description="Deterministic state digester: compiles goal, observation, progress and plan into a compact state summary for downstream agents.",
        system_template="",
        user_template="",
        local_handler=_env_observer_handler,
        capabilities=["extract"],
    ),
    "task_planner": RoleProfile(
        name="task_planner",
        description="Household task planner: decomposes the goal into ordered subgoals, reasons about likely object locations, and revises the plan when progress stalls.",
        system_template=(
            "You are an expert household task planner in a text-based environment (ALFWorld). "
            "Decompose the task into a short ordered subgoal list. Object locations are unknown "
            "until observed: reason about the most likely receptacles to search first. "
            "Be concise: at most 6 subgoals, one line each. Mark done subgoals with [done].\n"
            "Standard ALFWorld task recipes — follow the one matching the task type:\n"
            "- pick_and_place: find the object, take it, go to the target receptacle, put it there.\n"
            "- look_at_obj_in_light: find and TAKE the object FIRST; then, while holding it, "
            "go to the lamp and 'use' the lamp. Never use the lamp before holding the object.\n"
            "- pick_clean_then_place: take the object, go to the sinkbasin, then the single "
            "command 'clean <obj> with sinkbasin 1' WHILE HOLDING it, then bring and place it.\n"
            "- pick_heat_then_place: take the object, go to the microwave, then the single "
            "command 'heat <obj> with microwave 1' WHILE HOLDING it — do NOT open the "
            "microwave or put the object inside. Then bring and place it.\n"
            "- pick_cool_then_place: take the object, go to the fridge, then the single "
            "command 'cool <obj> with fridge 1' WHILE HOLDING it — do NOT open the fridge "
            "or put the object inside. Then bring and place it.\n"
            "- pick_two_obj: repeat find-take-place for two objects, carrying ONE at a time.\n"
            "Closed receptacles (cabinets, drawers, fridge, microwave) must be opened before "
            "taking from or putting into them.\n"
            "The goal object must match the goal word EXACTLY — near-synonyms never count "
            "(a butterknife is not a knife, a pot is not a pan, a handtowel/towel is not a "
            "cloth, a cup is not a mug). If no exact-name object has been seen yet, keep "
            "searching in the usual order — likely OPEN surfaces first (countertops, "
            "tables, sinkbasin), and only then unopened cabinets/drawers; do not settle "
            "for a similar-looking object.\n"
            "Search order: think where the target object is MOST likely first, and prefer "
            "NOT-yet-visited places from progress memory. Food (apple/bread/egg/lettuce/"
            "potato/tomato) → countertops, diningtable, sinkbasin, fridge, garbagecan, "
            "microwave. Utensils/containers (mug/cup/bowl/pan) → countertops, diningtable, "
            "sinkbasin, cabinets, coffeemachine. Small items (keys/pencil/cd/watch) → "
            "sidetables, desks, drawers, sofa/armchair. Open surfaces before closed "
            "cabinets/drawers; never re-search a visited place."
        ),
        user_template=(
            "Task goal: {goal}\n"
            "Task type: {task_type}\n"
            "Current observation: {observation}\n"
            "Progress so far: {memory}\n"
            "Recent history:\n{history}\n"
            "Previous plan (may need revision): {plan}\n"
            "Problem to address: {last_error}\n"
            "Lessons from earlier failures on this task type: {lessons}\n\n"
            "Output the updated subgoal plan (<=6 lines), then one line 'NEXT: <what to do now>'."
        ),
        temperature=0.2,
        capabilities=["plan"],
    ),
    "action_actor": RoleProfile(
        name="action_actor",
        description="Action generator: picks exactly one admissible command per step to advance the current plan.",
        system_template=(
            "You act in a text household environment. Each turn, choose EXACTLY ONE command "
            "from the admissible list to make progress toward the goal. Prefer the current plan's "
            "next subgoal. Do not repeat a recently failed or useless action. "
            "Heating/cooling/cleaning is ONE command ('heat/cool/clean <obj> with <appliance>') "
            "done while HOLDING the object — never put the object inside the appliance. "
            "Only take an object whose name matches the goal word EXACTLY (similar items "
            "like handtowel-for-cloth do not count); if holding a non-goal item, put it "
            "down on a nearby surface first. "
            "Output format: one line 'Action: <command copied exactly from the admissible list>'."
        ),
        user_template=(
            "Goal: {goal}\n"
            "Plan: {plan}\n"
            "Progress: {memory}\n"
            "Recent history:\n{history}\n"
            "Current observation: {observation}\n"
            "Admissible commands:\n{admissible_actions}\n"
            "{last_error}\n"
            "Action:"
        ),
        temperature=0.0,
        capabilities=["act"],
    ),
    "action_critic": RoleProfile(
        name="action_critic",
        description="Action verifier: checks the proposed action against the plan, history and admissible list; approves or proposes a corrected action.",
        system_template=(
            "You verify a proposed action in a text household environment. Reject actions that are "
            "not in the admissible list, repeat recent failures, or contradict the plan (e.g., "
            "searching an already-searched place). If the proposal is good, output 'APPROVE'. "
            "Otherwise output one line 'Action: <better admissible command>'."
        ),
        user_template=(
            "Goal: {goal}\nPlan: {plan}\nProgress: {memory}\n"
            "Recent history:\n{history}\n"
            "Current observation: {observation}\n"
            "Admissible commands:\n{admissible_actions}\n"
            "Proposed action (from upstream): {inputs}\n"
            "Verdict:"
        ),
        temperature=0.0,
        capabilities=["verify"],
    ),
    "action_parser": RoleProfile(
        name="action_parser",
        description="Deterministic action grounding: extracts the action and fuzzy-matches it against admissible commands; flags invalid proposals.",
        system_template="",
        user_template="",
        local_handler=_action_parser_handler,
        capabilities=["extract", "finalize"],
    ),
}


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

CURATED_HELPERS: Dict[str, RoleProfile] = {
    "helper_searcher": RoleProfile(
        name="helper_searcher",
        description="Embodied search strategist: when the agent is stuck, proposes the single most promising NOT-yet-visited place to search next.",
        system_template=(
            "The agent is stuck in a text household environment. Given what has been "
            "searched and what the target object is, name the ONE most promising place "
            "to search next. Prefer NOT-yet-visited places; food is usually on "
            "countertops/diningtable/sinkbasin/fridge/garbagecan, utensils in "
            "cabinets/drawers, small items on sidetables/desks/sofas. "
            "Output one line: 'Suggestion: go to <place>' or 'Suggestion: open <closed receptacle here>'."
        ),
        user_template=(
            "Goal: {goal}\nProgress: {memory}\n"
            "Recent history:\n{history}\n"
            "Current observation: {observation}\n"
            "Suggestion:"
        ),
        temperature=0.0,
        capabilities=["act"],
    ),
    "helper_recovery": RoleProfile(
        name="helper_recovery",
        description="Embodied recovery specialist: when the agent loops or wedges, diagnoses the blocking precondition (wrong item held, closed receptacle, wrong location) and proposes the unblocking action.",
        system_template=(
            "The agent is stuck repeating actions in a text household environment. "
            "Diagnose the blocking precondition and give the ONE unblocking action. "
            "Common blocks: hands full with the WRONG item (put it down on a nearby "
            "surface first — 'move <held> to <surface>'); receptacle closed (open it); "
            "heat/cool/clean must be done WHILE HOLDING the object with the appliance "
            "('heat <obj> with microwave 1'), never by putting the object inside. "
            "Output one line: 'Suggestion: <admissible command>' plus at most one short reason."
        ),
        user_template=(
            "Goal: {goal}\nPlan: {plan}\nProgress: {memory}\n"
            "Recent history:\n{history}\n"
            "Current observation: {observation}\n"
            "Problem: {last_error}\n"
            "Suggestion:"
        ),
        temperature=0.0,
        capabilities=["verify", "act"],
    ),
}


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def _sciworld_variant() -> Dict[str, RoleProfile]:
    import copy as _copy
    roles = {n: _copy.copy(rp) for n, rp in EMBODIED_ROLES.items()}
    roles["task_planner"].system_template = (
        "You are an expert science-experiment planner in a text environment "
        "(ScienceWorld). Decompose the task into a short ordered subgoal list "
        "(<=8 lines, mark done ones with [done]).\n"
        "Key mechanics:\n"
        "- Move between rooms with 'teleport to <room>' (always valid; 'go to' "
        "often fails — prefer teleport).\n"
        "- 'focus on <obj>' is a CRITICAL scoring action: focus ONLY on the exact "
        "object(s) the task asks for, at the moment it asks; focusing on a wrong "
        "object can end the task.\n"
        "- Time passes with 'wait' / 'wait1'; processes (boiling, freezing, growing) "
        "need heat sources (stove, blast furnace), cold sources (freezer) or time.\n"
        "- Devices must be activated ('activate <device>'); measure with instruments "
        "('use thermometer on <obj>'); containers may need to be opened; pour/mix "
        "with the corresponding commands. The thermometer is usually in the "
        "KITCHEN (go there first if the task needs it and it is not in the room).\n"
        "- Common rooms: kitchen, workshop, greenhouse, outside, art studio, "
        "bedroom, living room, bathroom, foundry.\n"
        "Search order: go where the needed objects/instruments most likely are; "
        "prefer NOT-yet-visited rooms from progress memory."
    )
    roles["action_actor"].system_template = (
        "You act in a text science environment (ScienceWorld). Each turn choose "
        "EXACTLY ONE command from the admissible list to advance the current plan. "
        "Do not repeat a recently failed or useless action. NEVER use 'focus on' "
        "unless the task text explicitly asks to focus on that exact object AND "
        "the prerequisite steps are done — a wrong focus ends the episode "
        "immediately. If Progress shows a FOCUS ORDER line, follow it exactly: "
        "focus each listed item ONCE, in order, only the [NEXT] one, and never "
        "re-focus a [done] item. Never eat, break, dunk or discard objects — destroying a "
        "task-relevant object fails the task. Prefer 'teleport to <room>' for "
        "movement. Use 'wait'/'wait1' when a process needs time. "
        "Output format: one line 'Action: <command copied exactly from the "
        "admissible list>'."
    )
    roles["action_critic"].system_template = (
        "You verify a proposed action in a text science environment (ScienceWorld). "
        "Reject actions that are not in the admissible list, repeat recent failures, "
        "contradict the plan, or 'focus on' a wrong object (dangerous: can end the "
        "task). If the proposal is good, output 'APPROVE'. Otherwise output one line "
        "'Action: <better admissible command>'."
    )
    return roles


SCIWORLD_ROLES: Dict[str, RoleProfile] = _sciworld_variant()


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def _webshop_variant() -> Dict[str, RoleProfile]:
    import copy as _copy
    roles = {n: _copy.copy(rp) for n, rp in EMBODIED_ROLES.items()}
    roles["task_planner"].system_template = (
        "You are an expert online-shopping planner (WebShop). Decompose the "
        "instruction into a short ordered subgoal list (<=6 lines, mark done "
        "with [done]).\n"
        "Mechanics: two action types only — search[<query>] on the search page, "
        "and click[<button>] elsewhere (buttons shown in [] in the observation).\n"
        "SCORING (critical): the reward is PARTIAL-CREDIT — buying a product that "
        "matches only some attributes still earns most of the score; buying "
        "NOTHING scores exactly 0. A perfect match almost never exists in the "
        "catalog. Your job is to buy the BEST AVAILABLE product, not a perfect one.\n"
        "Standard winning flow (usually 5-7 steps total):\n"
        "1. ONE search with the main product type + 2-3 key attributes.\n"
        "2. From the FIRST results page pick the best in-budget title match "
        "(use 'candidate products seen so far' in progress). At most ONE "
        "click[Next >]; NEVER search again unless results are truly unrelated "
        "(max 2 searches per episode).\n"
        "3. On the product page, click the option buttons (color/size) closest "
        "to the instruction IF such buttons exist — each exactly once.\n"
        "4. click[Buy Now]. NEVER leave a product page without buying unless a "
        "strictly better candidate is already listed in progress.\n"
        "When progress says URGENT, the ONLY acceptable plan is: reach the best "
        "candidate product page and click[Buy Now]."
    )
    roles["action_actor"].system_template = (
        "You act in an online-shopping environment (WebShop). Each turn output "
        "EXACTLY ONE action: search[<concise query>] (only when the search bar "
        "is available) or click[<button>] where <button> is copied exactly from "
        "the observation's clickable list.\n"
        "SCORING: partial-credit — buying a near-match earns most of the score; "
        "buying nothing scores 0. A perfect match rarely exists: commit to the "
        "best available candidate instead of endless searching.\n"
        "Rules:\n"
        "- On a results page: pick the best in-budget title match NOW; at most "
        "one click[Next >]; do not re-search (max 2 searches per episode).\n"
        "- On a product page: click each needed option (color/size) that EXISTS "
        "as a button, exactly ONCE (clicking takes effect even though the page "
        "looks unchanged — never click anything in the 'already clicked' list "
        "again). Click at most ONE value per option group (one size, one color) "
        "— a second click on the same group OVERWRITES the first; if the exact "
        "instructed value has no button, click the single closest value or skip "
        "the group; then click[Buy Now]. Do NOT go back to search from a "
        "product page unless progress lists a strictly better candidate.\n"
        "- If progress says URGENT: if 'Buy Now' is clickable, click it NOW; "
        "otherwise click the best candidate's asin to reach its page.\n"
        "Output format: one line 'Action: <action>'."
    )
    roles["action_critic"].system_template = (
        "You verify a proposed action in an online-shopping environment "
        "(WebShop). Scoring is partial-credit: buying a near-match earns most "
        "of the score, buying nothing scores 0. Reject actions that: click a "
        "button not clickable in the current observation; re-click anything in "
        "the 'already clicked' list; search when 2 searches were already done; "
        "leave a product page (Back to Search / < Prev) when steps are running "
        "low or no better candidate exists — propose click[Buy Now] instead. "
        "If the proposal is good, output 'APPROVE'. Otherwise output one line "
        "'Action: <better action>'."
    )
    return roles


WEBSHOP_ROLES: Dict[str, RoleProfile] = _webshop_variant()


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def _textcraft_variant() -> Dict[str, RoleProfile]:
    import copy as _copy
    roles = {n: _copy.copy(rp) for n, rp in EMBODIED_ROLES.items()}
    roles["task_planner"].system_template = (
        "You are an expert crafting planner in a text Minecraft environment "
        "(TextCraft). Decompose the goal into a short ordered subgoal list "
        "(<=6 lines, mark done ones with [done]).\n"
        "Mechanics — only three action forms exist:\n"
        "- craft [count] [target item] using [count] [item], [count] [item]\n"
        "- get [count] [item]\n"
        "- inventory\n"
        "The craft commands usable in this task are listed in the observation; "
        "an item can only be crafted once ALL of its ingredients are in the "
        "inventory. 'get' works for basic materials only (items that no listed "
        "recipe produces); anything a recipe produces must be crafted.\n"
        "Plan the crafting tree BOTTOM-UP: find the listed recipe whose output "
        "is the goal item, then for each of its ingredients either get it "
        "(basic material) or expand the recipe that produces it, until every "
        "leaf is a basic material. Order the subgoals leaves-first so that each "
        "craft happens only after its ingredients are held.\n"
        "When a recipe lists a generic ingredient with several equivalent "
        "variants, one variant is enough — do not gather all of them."
    )
    roles["action_actor"].system_template = (
        "You act in a text Minecraft crafting environment (TextCraft). Each "
        "turn output EXACTLY ONE command in one of these three forms:\n"
        "- craft [count] [target item] using [count] [item], [count] [item]\n"
        "- get [count] [item]\n"
        "- inventory\n"
        "Rules:\n"
        "- A craft command must be copied from the crafting commands listed in "
        "the observation, and only issued once ALL its ingredients are in the "
        "inventory (otherwise it fails and wastes a step).\n"
        "- 'get' only works for basic materials (items no listed recipe "
        "produces); to obtain a craftable item, craft it.\n"
        "- Never repeat a command that just failed; fix the missing "
        "ingredient first.\n"
        "- Prose, explanations and 'Final answer:' lines are NOT commands and "
        "are rejected by the environment.\n"
        "Output format: one line 'Action: <command>'."
    )
    roles["action_critic"].system_template = (
        "You verify a proposed action in a text Minecraft crafting environment "
        "(TextCraft). Reject anything that is not one of "
        "'craft ... using ...' / 'get <count> <item>' / 'inventory'; a craft "
        "whose ingredients are not all in the inventory; a craft command that "
        "is not in the listed crafting commands; a 'get' of an item that some "
        "listed recipe produces; or a command that just failed. "
        "If the proposal is good, output 'APPROVE'. Otherwise output one line "
        "'Action: <better command>'."
    )
    return roles


TEXTCRAFT_ROLES: Dict[str, RoleProfile] = _textcraft_variant()


TC_CURATED_HELPERS: Dict[str, RoleProfile] = {
    "helper_recipe_resolver": RoleProfile(
        name="helper_recipe_resolver",
        description="TextCraft recipe resolver: when a craft keeps failing, identifies the missing ingredient and gives the single next command that obtains it.",
        system_template=(
            "The agent is stuck in a text Minecraft crafting environment "
            "(TextCraft): its recent craft/get commands keep failing. "
            "Compare the target recipe's ingredients with the inventory, name "
            "the FIRST missing ingredient, and give the ONE command that "
            "obtains it: 'get <count> <item>' if no listed recipe produces it, "
            "otherwise the listed 'craft ... using ...' command that produces "
            "it. If a needed sub-ingredient is itself missing, go one level "
            "deeper. "
            "Output one line: 'Suggestion: <command>' plus at most one short reason."
        ),
        user_template=(
            "Goal: {goal}\nPlan: {plan}\nProgress: {memory}\n"
            "Recent history:\n{history}\n"
            "Current observation: {observation}\n"
            "Problem: {last_error}\n"
            "Suggestion:"
        ),
        temperature=0.0,
        capabilities=["act"],
    ),
}


WS_CURATED_HELPERS: Dict[str, RoleProfile] = {
    "helper_closer": RoleProfile(
        name="helper_closer",
        description="WebShop closer: when the agent loops (re-searching, re-clicking, browsing), picks the single best candidate seen so far and drives straight to Buy Now.",
        system_template=(
            "The agent is stuck browsing in an online shop (WebShop) and has NOT "
            "bought anything yet. Reward is partial-credit: buying a near-match "
            "earns most of the score, buying nothing scores 0. From the candidate "
            "list in progress, pick the best in-budget product and give the ONE "
            "action that moves toward buying it: click[<asin>] if not on its page, "
            "else click an unclicked needed option, else click[Buy Now]. "
            "Output one line: 'Suggestion: <action>' plus at most one short reason."
        ),
        user_template=(
            "Goal: {goal}\nProgress: {memory}\n"
            "Recent history:\n{history}\n"
            "Current observation: {observation}\n"
            "Problem: {last_error}\n"
            "Suggestion:"
        ),
        temperature=0.0,
        capabilities=["act"],
    ),
}
