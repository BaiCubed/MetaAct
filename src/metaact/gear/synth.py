from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional

from .primitives import compile_spec, PRIMITIVES, EXTRACTORS

PRIMITIVE_MENU = """\
PRIMITIVES (pick those that prevent the observed failures):
- ordered_once: actions that must fire in a fixed order, each exactly once. Blocks
  repeating a done step or doing a later step early. Use when the goal lists a sequence.
  Needs `extract` (a sequence extractor). params: {"trigger_verb": "<verb prefix>"}.
- relevance_filter: blocks an action whose argument is NOT mentioned in the goal
  (acting on a wrong target). Needs `extract`. params: {"trigger_verb": "<verb prefix>"}.
- generic_deref: the goal uses a generic word ("the substance", "the thing") but names
  the concrete referent elsewhere; blocks acting on the literal generic word and gives
  the concrete name. Needs `extract` (usually head_template_slot).
  params: {"trigger_verb": "<verb prefix>", "generic_words": ["substance","thing"]}.
- idempotence_block: blocks re-selecting an option that already took effect, even if
  it was selected several steps ago (alternating A-B-A-B repeats).
  params: {"action_class": "click", "nav_set": ["back to search","next >",...],
           "nav_classes": ["asin10"]}.  nav_* = actions that are navigation only and
  may repeat. nav_classes must come from the fixed menu: ["asin10"].
- no_op_repeat: blocks repeating the immediately previous action when the observation
  did not change at all (deterministic no-op / ping-pong loop). No params.
- revisit_block: after the anchor action (a successful `focus on`), blocks GOING BACK
  to a location already visited since that anchor. Use when the agent wanders between
  rooms after focusing, never making progress. Moving to a NEW location is always
  allowed, so tasks that legitimately require travel after focusing are unaffected.
  Do NOT use relevance_filter on a navigation verb for this: goal text usually does
  not name the rooms, so it blocks legitimate travel.
  params: {"nav_verb": "teleport"}. No `extract`.
- resource_precondition: blocks an action that DECLARES the resources it consumes when the
  tracked resource ledger shows they are insufficient, and names exactly what is missing.
  Use when failures are "not enough items / missing ingredient" on a FIRST attempt — the
  history-based primitives (no_op_repeat, idempotence_block) can only fire on a REPEAT and
  therefore cannot see these at all. Fails open when the ledger is empty/unreliable or the
  action declares no requirements. params: {"trigger_verb": "craft",
  "requires_marker": "using"}.  No `extract`.
  msg_template MUST contain {target} — it is the computed list of what is missing and
  how many; a message without it tells the agent nothing it did not already know.
- redundant_acquisition: blocks asking for a quantity of a resource the tracked ledger
  says is ALREADY in hand (piecemeal fetching: `get 1 x` fired again and again when one
  request may carry any amount). Each such step is legal and changes the world, so the
  history/precondition primitives cannot see it — use it when failures are step-budget
  exhaustion and the traces repeat the same acquisition. A strictly LARGER request is
  always allowed, so restocking still takes one step. Fails open without a ledger or
  when the action carries no quantity. params: {"trigger_verb": "get"}.  No `extract`.
  msg_template MUST contain {have} (how many are already in hand) and MUST tell the
  agent to ask for the FULL remaining amount in ONE action. Do NOT write "you already
  have enough" or "move on to the next step": the agent usually needs MANY more, it
  just must not fetch them one at a time — that wording makes the loop worse.
- redundant_observation: blocks a pure OBSERVATION action (e.g. `inventory`) whose answer
  the tracked state already determines, and hands the agent that answer in the message
  instead of spending an environment step on it. Use when failures are step-budget
  exhaustion and the traces keep re-checking state. Fails open when the tracked state is
  empty or flagged unreliable — those checks are the ones worth paying for.
  params: {"observe_actions": ["inventory"]}.  No `extract`.
  msg_template MUST contain {target} — it is the state to hand back.
- undeclared_action: blocks an action that is NOT among the commands the environment
  itself published (the admissible list), and quotes the closest published command; with
  strict_quantity it also blocks a command whose shape is published but whose quantities
  are not. Use when failures are "could not find / could not execute / no valid recipe"
  on commands the agent invented. Fails open when no list is published for that action
  class. params: {"action_classes": ["craft","get"], "strict_quantity": ["craft"]}.
  No `extract`.  msg_template MUST contain {target} — it is the published command to
  copy verbatim.
- required_slot: blocks a command that is missing a MANDATORY prepositional slot. Use when
  the traces show one verb whose SHORT form ("<verb> <object>") always fails while the SAME
  verb carrying an extra "<preposition> <somewhere>" part succeeds — i.e. the environment
  rejects the command on FORM, not on intent. Read the verb and the preposition off the
  traces; do not assume any particular ones. The missing value is filled from the tracked
  object->container map, so the message can hand over the complete valid command.
  params: {"verb": "<verb seen failing without the slot>", "marker": " <preposition> "}.
  No `extract`.
- nav_target_type: blocks a NAVIGATION command whose target is an OBJECT rather than a
  place/container. Use when the traces show the navigation verb applied to things that were
  observed lying ON/IN something else (so they are items, not destinations). Fails open for
  targets never observed. params: {"nav_verb": "<navigation verb seen in the traces>"}.
  No `extract`.
- no_op_memo: no_op_repeat WITH MEMORY — blocks an action that already failed earlier in
  this episode IN THE SAME STATE (same location, same carried item, same opened containers),
  not merely as the immediately previous step. Use when failures are step-budget exhaustion
  and the traces re-issue the same dead action many steps apart (no_op_repeat cannot see
  those: it only compares against the previous step). The state signature is what keeps it
  safe — the same action becomes allowed again once the situation changes. No params.
  No `extract`.
"""

EXTRACTOR_MENU = """\
EXTRACTORS (how to read parameters from the goal):
- verb_object_sequence: ordered list of "<trigger_verb> X" items; cond_marker clauses
  are conditional. params: {"trigger_verb": "focus on", "cond_marker": "if"}
- head_template_slot: concrete name from goal head verb (e.g. "boil lead"->"lead").
  params: {"verbs": ["boil","melt",...]}
- numeric_constraint: first numeric limit. params: {"pattern": "<optional regex>"}
- token_overlap: all goal content words. params: {}
"""

SYNTH_SYSTEM = (
    "You are a constraint synthesizer for an embodied agent. Given how a task TYPE keeps "
    "failing, output a deterministic ConstraintSpec that gates the agent's action "
    "proposals to prevent those failures. You DO NOT write code — only SELECT primitives "
    "and fill extractor slots from the fixed menus. Output STRICT JSON only.")


EXCLUDED_PRIMITIVES: set = set()


def menu_without(excluded: set) -> str:
    if not excluded:
        return PRIMITIVE_MENU
    head, *blocks = PRIMITIVE_MENU.split("\n- ")
    keep = [b for b in blocks if b.split(":", 1)[0].strip() not in excluded]
    return head + ("\n- " + "\n- ".join(keep) if keep else "")


def build_synth_prompt(task_type: str, failure_summary: str,
                       goal_samples: List[str],
                       success_summary: str = "") -> List[Dict[str, str]]:
    goals = "\n".join("  - " + g[:220] for g in goal_samples[:3])
    contrast = ""
    if success_summary:
        contrast = (
            "\nSUCCESSFUL EXECUTIONS of the same task type (these actions are LEGITIMATE "
            "— your constraints MUST NOT block any of them; if a constraint would, it is "
            "too broad: narrow its trigger_verb/action_class or add nav_set/nav_classes):\n"
            "%s\n" % success_summary)
    user = (
        "TASK TYPE: %s\n\nGOAL TEMPLATES (samples):\n%s\n\n"
        "FAILED EXECUTIONS (what went wrong):\n%s\n%s\n%s\n%s\n"
        "Each constraint also carries msg_template: the ONE sentence shown to the agent "
        "when the constraint fires. Make it actionable — say what to do INSTEAD, not just "
        "what is forbidden. Available slots: {action} {target} {done} {next} {concrete} "
        "{have} {want}. A constraint computes evidence (what is missing, how many, which "
        "published command to copy) — if your template drops that evidence and only "
        "restates the action, the message is useless and it will be replaced by the "
        "primitive's default.\n"
        "Output a ConstraintSpec as STRICT JSON:\n"
        '{"task_type":"%s","diagnosis":"<one sentence>",'
        '"constraints":[{"primitive":"<name>","extract":{"extractor":"<name>",'
        '"params":{...}},"params":{...optional...},"msg_template":"<one sentence>"}]}\n'
        "Rules: use only menu primitives/extractors; prefer the MINIMAL set; a constraint "
        "that fires on every action of the episode is always wrong. JSON only, no prose."
        % (task_type, goals, failure_summary, contrast, menu_without(EXCLUDED_PRIMITIVES),
           EXTRACTOR_MENU,
           task_type))
    return [{"role": "system", "content": SYNTH_SYSTEM},
            {"role": "user", "content": user}]


def summarize_success_traces(trace_paths: List[str], max_eps: int = 3,
                             max_steps: int = 10) -> str:
    blocks: List[str] = []
    for tp in trace_paths[:max_eps]:
        try:
            rows = [json.loads(l) for l in open(tp, encoding="utf-8") if l.strip()]
        except Exception:
            continue
        acts = [(r.get("action") or "")[:60] for r in rows[:max_steps] if r.get("action")]
        if acts:
            ep = tp.split("/")[-1].replace(".nodes.jsonl", "")
            blocks.append("  [%s] (succeeded) %s" % (ep, " | ".join(acts)))
    return "\n".join(blocks)


def build_repair_message(vrep: Dict[str, Any]) -> str:
    parts: List[str] = ["Your ConstraintSpec FAILED offline verification."]
    if vrep.get("eff_block_rate", 0) > vrep.get("eff_max", 1):
        exs = vrep.get("eff_fp_examples", [])[:8]
        parts.append(
            "TOO BROAD: it blocked %.0f%% of the EFFECTIVE actions (actions that did "
            "change the world) — exploration and normal progress are being blocked, and "
            "every block costs a retry. Examples:\n%s\n"
            "A constraint must target the specific pathological pattern, not a whole "
            "action class."
            % (100 * vrep.get("eff_block_rate", 0),
               "\n".join("  - %r (reason: %s)" % (f["action"], f["message"][:80]) for f in exs)))
    if not vrep.get("safety", True) and vrep.get("ok_blocked", 0):
        fps = vrep.get("fp_examples", [])[:8]
        parts.append(
            "TOO BROAD: it blocked %.0f%% of the actions taken in SUCCESSFUL episodes. "
            "Examples of legitimate actions your spec wrongly blocked:\n%s\n"
            "Fix by narrowing scope: set a precise trigger_verb/action_class, list "
            "navigation actions in nav_set, add nav_classes, or drop the over-broad "
            "primitive entirely."
            % (100 * vrep.get("ok_block_rate", 0),
               "\n".join("  - %r (reason: %s)" % (f["action"], f["message"][:80]) for f in fps)))
    if not vrep.get("efficacy", True):
        sus = vrep.get("unblocked_suspects", [])[:6]
        sus_txt = ("\nThese ARE the actions that ended the failed episodes, and your spec "
                   "lets every one of them through:\n%s\nPick primitive(s) that would "
                   "block exactly these, given the goal text."
                   % "\n".join("  - %r (goal: %r)" % (x["action"], x["goal"][:90])
                                for x in sus)) if sus else ""
        parts.append(
            "TOO WEAK: it fires in only %.0f%% of the failed episodes, so it cannot "
            "explain/prevent the observed failures.%s"
            % (100 * vrep.get("ep_coverage", 0), sus_txt))
    missed = vrep.get("missed_wasted", [])
    if missed and vrep.get("wasted_recall", 1.0) < 0.8:
        parts.append(
            "INCOMPLETE: %.0f%% of the WASTED actions in the failed episodes (actions "
            "that produced NO observable change — pure loss of steps) are still not "
            "blocked. Examples your spec lets through:\n%s\n"
            "Add or re-parameterise a primitive so these are caught too — note that a "
            "wasted repeat is often NOT adjacent to its first occurrence."
            % (100 * (1 - vrep.get("wasted_recall", 0)),
               "\n".join("  - %r -> %r" % (m["action"], m["obs"]) for m in missed[:6])))
    parts.append("Output a REVISED ConstraintSpec: KEEP the constraints that already work "
                 "(do not drop them) and ADD or RE-PARAMETERISE what is missing — a spec may "
                 "hold several constraints. STRICT JSON only, no prose, no explanation.")
    return "\n".join(parts)


def summarize_failure_traces(trace_paths: List[str], max_eps: int = 4,
                             max_steps: int = 8) -> str:
    blocks: List[str] = []
    half = max(max_steps // 2, 2)
    for tp in trace_paths[:max_eps]:
        try:
            rows = [json.loads(l) for l in open(tp, encoding="utf-8") if l.strip()]
        except Exception:
            continue
        if not rows:
            continue
        head, tail = rows[:half], rows[half:][-half:]
        lines = []
        for r in head:
            lines.append("    step%s: %r -> %r" % (
                r.get("step"), (r.get("action") or "")[:60], (r.get("obs") or "")[:80]))
        if tail and len(rows) > half:
            lines.append("    ...")
            for r in tail:
                lines.append("    step%s: %r -> %r" % (
                    r.get("step"), (r.get("action") or "")[:60], (r.get("obs") or "")[:80]))
        lines.append("    ^^ LAST action before the episode ended without success — "
                     "prime suspect: %r" % ((rows[-1].get("action") or "")[:60]))
        ep = tp.split("/")[-1].replace(".nodes.jsonl", "")
        blocks.append("  [%s] (failed, %d steps)\n%s" % (ep, len(rows), "\n".join(lines)))
    return "\n".join(blocks) if blocks else "  (no traces available)"


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


EXTRACTOR_CONTRACT = {
    "ordered_once": {"verb_object_sequence"},
    "relevance_filter": {"verb_object_sequence", "token_overlap"},
    "generic_deref": {"head_template_slot"},
}


def validate_spec(spec: Dict[str, Any]) -> tuple:
    if not isinstance(spec, dict) or "constraints" not in spec:
        return False, "no constraints field", 0
    if not isinstance(spec["constraints"], list) or not spec["constraints"]:
        return False, "constraints must be a non-empty list", 0
    for c in spec["constraints"]:
        if not isinstance(c, dict):
            return False, "constraint must be an object", 0
        if c.get("primitive") in EXCLUDED_PRIMITIVES:
            return False, "primitive excluded by ablation: %s" % c.get("primitive"), 0
        if c.get("primitive") not in PRIMITIVES:
            return False, "unknown primitive: %s" % c.get("primitive"), 0
        ex = c.get("extract", {}) or {}
        if ex and ex.get("extractor") not in EXTRACTORS:
            return False, "unknown extractor: %s" % ex.get("extractor"), 0
        mt = c.get("msg_template", "")
        if mt and (not isinstance(mt, str) or len(mt) > 400):
            return False, "msg_template must be a short string", 0
        if mt:
            bad = [x for x in re.findall(r"\{([a-z_]+)\}", mt)
                   if x not in ("action", "target", "done", "next", "concrete",
                                "have", "want")]
            if bad:
                return False, "unknown msg_template slot(s): %s" % ",".join(bad), 0
        allowed = EXTRACTOR_CONTRACT.get(c["primitive"])
        if allowed is not None:
            if not ex.get("extractor"):
                return False, "%s requires an extract block" % c["primitive"], 0
            if ex["extractor"] not in allowed:
                return False, ("%s only accepts extractor %s (got %s)"
                               % (c["primitive"], "/".join(sorted(allowed)),
                                  ex["extractor"])), 0
    try:
        g = compile_spec(spec)
        return True, "ok", g.n_constraints
    except Exception as e:
        return False, "compile failed: %s" % e, 0


def synth_once(messages: List[Dict[str, str]], llm: Callable,
               max_retries: int = 2) -> Dict[str, Any]:
    messages = list(messages)
    last = {"spec": None, "ok": False, "msg": "no attempt", "raw": "", "n": 0}
    for _ in range(max_retries + 1):
        try:
            raw = llm(messages)
        except Exception as e:
            last = {"spec": None, "ok": False, "msg": "llm failed: %s" % e, "raw": "", "n": 0}
            continue
        spec = _extract_json(raw)
        if spec is None:
            last = {"spec": None, "ok": False, "msg": "non-JSON output", "raw": raw[:400], "n": 0}
            messages = messages + [{"role": "assistant", "content": raw[:500]},
                                   {"role": "user", "content": "STRICT JSON only, no prose."}]
            continue
        ok, msg, n = validate_spec(spec)
        last = {"spec": spec, "ok": ok, "msg": msg, "raw": raw[:400], "n": n,
                "messages": messages + [{"role": "assistant", "content": json.dumps(spec)}]}
        if ok:
            return last
        messages = messages + [{"role": "assistant", "content": raw[:500]},
                               {"role": "user", "content": "Invalid (%s). Re-output JSON only." % msg}]
    last.setdefault("messages", messages)
    return last


def synthesize(task_type: str, trace_paths: List[str], goal_samples: List[str],
               llm: Callable, max_retries: int = 2,
               success_paths: Optional[List[str]] = None) -> Dict[str, Any]:
    messages = build_synth_prompt(
        task_type, summarize_failure_traces(trace_paths), goal_samples,
        summarize_success_traces(success_paths or []))
    return synth_once(messages, llm, max_retries)
