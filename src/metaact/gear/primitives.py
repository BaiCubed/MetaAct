from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

@dataclass
class Gate:
    decision: str = "pass"          # pass | block | rewrite
    message: str = ""
    rewrite_to: str = ""
    rule: str = ""

    @property
    def blocked(self) -> bool:
        return self.decision in ("block", "rewrite")


PASS = Gate()

_MSG_SLOTS = ("action", "target", "done", "next", "concrete", "have", "want")


def render_msg(template: str, default: str, required: tuple = (), **slots) -> str:
    if not template or not isinstance(template, str):
        return default
    if required:
        have_ev = [k for k in required if str(slots.get(k, "")).strip()]
        used = [k for k in have_ev if "{%s}" % k in template]
        if have_ev and not used:
            return default
    out = template
    for k in _MSG_SLOTS:
        out = out.replace("{%s}" % k, str(slots.get(k, "")))
    return re.sub(r"\{[a-z_]+\}", "", out).strip()[:400] or default

_STOP = {"the", "a", "an", "on", "in", "of", "focus", "to", "and"}


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9\-]+", (text or "").lower())
            if w not in _STOP}


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def extract_verb_object_sequence(text: str, trigger_verb: str = "focus on",
                                 cond_marker: str = "if") -> List[Dict[str, Any]]:
    tv = re.escape(trigger_verb.lower())
    item_re = re.compile(tv + r"\s+(?:the |a |an )?([a-z0-9][a-z0-9\-' ]*?)(?=[.,;:]|$)")
    seq: List[Dict[str, Any]] = []
    for sent in re.split(r"(?<=[.;])\s+", (text or "").lower()):
        if trigger_verb.lower() in sent:
            m = item_re.search(sent)
            if m:
                seq.append({"item": m.group(1).strip(),
                            "cond": sent.strip().startswith(cond_marker.lower())})
    return seq


def extract_head_template_slot(text: str, verbs: Optional[List[str]] = None) -> str:
    vs = verbs or ["melt", "freeze", "boil", "change the state of matter of"]
    pat = (r"(?:" + "|".join(re.escape(v) for v in vs) + r")\s+"
           r"(?:the\s+|a\s+|an\s+)?([a-z][a-z' ]*?)(?=[.,;]|$)")
    m = re.search(pat, (text or "").lower())
    return m.group(1).strip() if m else ""


def extract_numeric_constraint(text: str, pattern: str = r"\$?\s*([0-9][0-9,]*\.?[0-9]*)") -> Optional[float]:
    m = re.search(pattern, text or "")
    if m:
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            return None
    return None


def extract_token_vocab(text: str) -> set:
    return _words(text)


EXTRACTORS: Dict[str, Callable] = {
    "verb_object_sequence": extract_verb_object_sequence,
    "head_template_slot": extract_head_template_slot,
    "numeric_constraint": extract_numeric_constraint,
    "token_overlap": extract_token_vocab,
}


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def clean_params(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {k: v for k, v in (params or {}).items() if v is not None}


def _seq_from_memory(goal: str, memory: Dict[str, Any], extract: Dict[str, Any]) -> List[Dict[str, Any]]:
    ck = "_gear_seq_" + extract.get("extractor", "")
    if ck not in memory:
        fn = EXTRACTORS.get(extract.get("extractor", ""))
        try:
            out = fn(goal, **clean_params(extract.get("params"))) if fn else []
        except Exception:
            out = []
        if not (isinstance(out, list) and all(isinstance(x, dict) and "item" in x for x in out)):
            out = []
        memory[ck] = out
    return memory[ck]


def make_ordered_once(extract: Dict[str, Any], trigger_verb: str = "focus on",
                      msg_template: str = "", **_) -> Callable:
    tv = trigger_verb.lower()

    def guard(action: str, goal: str, memory: Dict[str, Any],
              admissible: Optional[List[str]] = None) -> Gate:
        a = (action or "").strip().lower()
        if not a.startswith(tv):
            return PASS
        tgt = _words(a[len(tv):])
        if not tgt:
            return PASS
        seq = _seq_from_memory(goal, memory, extract)
        done: List[str] = memory.get("focused", [])
        for d in done:
            dw = _words(d)
            if dw and (tgt >= dw or dw >= tgt):
                return Gate("block", render_msg(
                    msg_template,
                    f"already did '{trigger_verb} {d}' — repeating an ordered-once "
                    f"step ends/fails the task",
                    action=a, target=" ".join(sorted(tgt)), done=d))
        if not seq:
            return PASS
        k = len(done)
        allowed_items: List[str] = []
        end = k
        if k < len(seq):
            if not seq[k]["cond"]:
                allowed_items.append(seq[k]["item"]); end = k + 1
            else:
                while end < len(seq) and seq[end]["cond"]:
                    allowed_items.append(seq[end]["item"]); end += 1
        allow_words = set().union(*[_words(x) for x in allowed_items]) if allowed_items else set()
        a_hit = len(tgt & allow_words)
        for j in range(end, len(seq)):
            iw = _words(seq[j]["item"])
            if iw and len(tgt & iw) * 2 >= len(iw) and len(tgt & iw) > a_hit:
                return Gate("block", render_msg(
                    msg_template,
                    f"ordered-once violation: '{seq[j]['item']}' comes LATER; next must "
                    f"be: {' OR '.join(allowed_items) or '(done)'}",
                    action=a, target=seq[j]["item"],
                    next=" OR ".join(allowed_items)))
        return PASS
    return guard


def make_relevance_filter(extract: Dict[str, Any], trigger_verb: str = "focus on",
                          open_markers: Optional[List[str]] = None,
                          msg_template: str = "", **_) -> Callable:
    tv = trigger_verb.lower()
    om = open_markers or ["longest", "shortest", "most", "least", "with the", "thing"]

    def guard(action: str, goal: str, memory: Dict[str, Any],
              admissible: Optional[List[str]] = None) -> Gate:
        a = (action or "").strip().lower()
        if not a.startswith(tv):
            return PASS
        tgt = _words(a[len(tv):])
        if not tgt:
            return PASS
        seq = _seq_from_memory(goal, memory, extract) if extract.get("extractor") == "verb_object_sequence" else None
        if seq is not None:
            done = memory.get("focused", [])
            k = len(done)
            nxt = seq[k]["item"] if k < len(seq) else ""
            if any(mk in nxt for mk in om):
                return PASS
        vocab = extract_token_vocab(goal)
        hits = sum(1 for w in tgt if w in vocab)
        if hits * 2 < len(tgt):
            return Gate("block", render_msg(
                msg_template,
                "target not mentioned in the task — acting on the wrong object "
                "wastes the episode",
                action=a, target=" ".join(sorted(tgt))))
        return PASS
    return guard


def make_generic_deref(extract: Dict[str, Any], trigger_verb: str = "focus on",
                       generic_words: Optional[List[str]] = None,
                       msg_template: str = "", **_) -> Callable:
    tv = trigger_verb.lower()
    gws = set(w.lower() for w in (generic_words or ["substance", "thing", "object", "item"]))

    def guard(action: str, goal: str, memory: Dict[str, Any],
              admissible: Optional[List[str]] = None) -> Gate:
        a = (action or "").strip().lower()
        if tv and not a.startswith(tv):
            return PASS
        tgt = _words(a[len(tv):]) if tv else _words(a)
        if not tgt or not (tgt <= gws):
            return PASS
        fn = EXTRACTORS.get(extract.get("extractor", "head_template_slot"))
        conc = fn(goal, **clean_params(extract.get("params"))) if fn else ""
        if isinstance(conc, str) and conc:
            return Gate("block", render_msg(
                msg_template,
                f"do not act on the literal generic word — it refers to '{conc}': use "
                f"'{trigger_verb} {conc}' (or the matching admissible form)",
                action=a, concrete=conc))
        return PASS
    return guard


NAV_CLASSES: Dict[str, Any] = {
    "asin10": re.compile(r"[a-z0-9]{10}"),
}


def make_idempotence_block(action_class: str = "click", nav_set: Optional[List[str]] = None,
                           nav_classes: Optional[List[str]] = None,
                           msg_template: str = "", **_) -> Callable:
    nav = set(n.lower() for n in (nav_set or []))
    pats = [NAV_CLASSES[c] for c in (nav_classes or []) if c in NAV_CLASSES]

    def guard(action: str, goal: str, memory: Dict[str, Any],
              admissible: Optional[List[str]] = None) -> Gate:
        a = (action or "").strip().lower()
        if action_class and not a.startswith(action_class.lower()):
            return PASS
        m = re.match(re.escape(action_class.lower()) + r"\[(.+)\]", a) if action_class else None
        key = m.group(1).strip() if m else a
        if key in nav or any(p.fullmatch(key) for p in pats):
            return PASS
        done = memory.get("_gear_done_actions", [])
        if key in done:
            return Gate("block", render_msg(
                msg_template,
                f"'{key}' already took effect (repeating does nothing) — choose a "
                f"different action",
                action=a, target=key))
        return PASS
    return guard


def make_no_op_repeat(msg_template: str = "", **_) -> Callable:
    def guard(action: str, goal: str, memory: Dict[str, Any],
              admissible: Optional[List[str]] = None) -> Gate:
        hist = memory.get("_gear_history", [])
        if len(hist) < 2 or not action:
            return PASS
        if memory.get("_gear_resources") is not None:
            from .replay import parse_acquired
            if parse_acquired(hist[-1][1]):
                return PASS
        if action == hist[-1][0] and hist[-1][1] == hist[-2][1]:
            return Gate("block", render_msg(
                msg_template,
                f"action '{action}' was ALREADY done from this exact page/state and "
                f"changed nothing — choose a DIFFERENT action",
                action=action))
        return PASS
    return guard


def make_revisit_block(nav_verb: str = "teleport", msg_template: str = "", **_) -> Callable:
    verb = (nav_verb or "teleport").strip().lower()

    def guard(action: str, goal: str, memory: Dict[str, Any],
              admissible: Optional[List[str]] = None) -> Gate:
        a = (action or "").strip().lower()
        if not a.startswith(verb):
            return PASS
        visited = memory.get("_gear_rooms_post_anchor")
        if not visited:
            return PASS
        # "teleport to the kitchen" -> "kitchen"
        m = re.match(re.escape(verb) + r"\s+(?:to\s+)?(?:the\s+)?(.+)$", a)
        dest = (m.group(1).strip().rstrip(".") if m else "")
        if not dest:
            return PASS
        cur = memory.get("_gear_room")
        if dest == cur:
            return PASS
        if dest in visited:
            return Gate("block", render_msg(
                msg_template,
                f"you have already been to the {dest} since focusing and it did not "
                f"help — do not go back; act where you are",
                action=a, target=dest))
        return PASS
    return guard


def make_resource_precondition(trigger_verb: str = "craft", requires_marker: str = "using",
                               msg_template: str = "", **_) -> Callable:
    from .replay import parse_required, exact_stock, variant_keys

    def guard(action: str, goal: str, memory: Dict[str, Any],
              admissible: Optional[List[str]] = None) -> Gate:
        a = (action or "").strip()
        if trigger_verb and not a.lower().startswith(trigger_verb.lower()):
            return PASS
        res = memory.get("_gear_resources") or {}
        if not res or memory.get("_gear_res_dirty"):
            return PASS
        req = parse_required(a, requires_marker)
        if not req:
            return PASS
        missing, rename = [], []
        for need, nm in req:
            if exact_stock(res, nm) >= need:
                continue
            var = [k for k in variant_keys(res, nm) if int(res[k]) >= need]
            if var:
                rename.append(f"'{nm}' -> '{var[0]}' (you hold {res[var[0]]})")
            else:
                missing.append(f"{nm} (need {need}, have {exact_stock(res, nm)})")
        if not missing and not rename:
            return PASS
        if rename and not missing:
            fix = "; ".join(rename)
            return Gate("block", render_msg(
                msg_template,
                f"'{a}' names ingredients you do not literally hold — you hold the "
                f"CONCRETE variant, so name it exactly: {fix}. Reissue the same craft "
                f"with the concrete item name(s)",
                required=("target", "concrete"),
                action=a, target=fix, concrete=fix))
        lack = "; ".join(missing + rename)
        return Gate("block", render_msg(
            msg_template,
            f"cannot do '{a}' yet — MISSING: {lack}. Obtain the missing item(s) first "
            f"(get them directly, or craft them from what you have), then retry",
            required=("target", "concrete"),
            action=a, target=lack, concrete=lack))
    return guard


def make_redundant_acquisition(trigger_verb: str = "get", msg_template: str = "",
                               **_) -> Callable:
    from .replay import exact_stock, parse_quantity, parse_required, _tc_key

    verb = (trigger_verb or "get").strip().lower()

    def _batch_hint(item: str, admissible: Optional[List[str]]) -> str:
        if not admissible:
            return ""
        best = None
        for cmd in admissible:
            for cnt, nm in parse_required(cmd, "using"):
                if _tc_key(nm) == _tc_key(item) and (best is None or cnt > best[0]):
                    best = (cnt, cmd)
        if not best:
            return ""
        return (f" The published recipe '{best[1]}' consumes {best[0]} {item} per craft — "
                f"ask for a multiple of {best[0]} in that ONE action.")

    def guard(action: str, goal: str, memory: Dict[str, Any],
              admissible: Optional[List[str]] = None) -> Gate:
        a = (action or "").strip()
        if verb and not a.lower().startswith(verb):
            return PASS
        res = memory.get("_gear_resources") or {}
        if not res or memory.get("_gear_res_dirty"):
            return PASS
        q = parse_quantity(a, verb)
        if not q:
            return PASS
        want, item = q
        have = exact_stock(res, item)
        if have < want:
            return PASS
        msg = render_msg(
            msg_template,
            f"redundant: you ALREADY hold {have} {item} and this asks for only {want}. "
            f"One '{verb}' can carry ANY quantity — if you need more, ask for the FULL "
            f"remaining amount in a SINGLE action (e.g. '{verb} <total still needed> "
            f"{item}'), never one at a time",
            required=("have",),
            action=a, target=item, have=have, want=want)
        return Gate("block", (msg + _batch_hint(item, admissible))[:600])
    return guard


def make_undeclared_action(action_classes: Optional[List[str]] = None,
                           strict_quantity: Optional[List[str]] = None,
                           require_declared: Optional[List[str]] = None,
                           msg_template: str = "", **_) -> Callable:
    from .replay import canon_command

    classes = [c.strip().lower() for c in (action_classes or ["craft", "get"]) if c]
    strict = {c.strip().lower() for c in (strict_quantity or ["craft"]) if c}
    require = {c.strip().lower() for c in (require_declared or []) if c}

    def guard(action: str, goal: str, memory: Dict[str, Any],
              admissible: Optional[List[str]] = None) -> Gate:
        a = (action or "").strip()
        if not a or not admissible:
            return PASS
        verb = next((c for c in classes if a.lower().startswith(c)), "")
        if not verb:
            return PASS
        pub = [x for x in admissible if (x or "").strip().lower().startswith(verb)]
        if not pub:
            return PASS
        shape = canon_command(a)
        same_shape = [x for x in pub if canon_command(x) == shape]
        if not same_shape:
            if verb not in require:
                return PASS
            near = ""
            aw = _words(a)
            best = max(pub, key=lambda x: len(aw & _words(x)), default="")
            if best and (aw & _words(best)):
                near = f" Closest published command: '{best}'."
            return Gate("block", render_msg(
                msg_template,
                f"'{a}' is NOT one of the commands this environment published"
                f"{near} Only use commands from the published list (or the "
                f"quantities it states)",
                required=("target",),
                action=a, target=best, concrete=best))
        if verb in strict:
            full = canon_command(a, keep_qty=True)
            if not any(canon_command(x, keep_qty=True) == full for x in same_shape):
                return Gate("block", render_msg(
                    msg_template,
                    f"'{a}' uses quantities the published recipe does not have — copy "
                    f"it exactly as published: '{same_shape[0]}'",
                    required=("target",),
                    action=a, target=same_shape[0], concrete=same_shape[0]))
        return PASS
    return guard


def make_redundant_observation(observe_actions: Optional[List[str]] = None,
                               msg_template: str = "", **_) -> Callable:
    obs_acts = {a.strip().lower() for a in (observe_actions or ["inventory"]) if a}

    def guard(action: str, goal: str, memory: Dict[str, Any],
              admissible: Optional[List[str]] = None) -> Gate:
        a = (action or "").strip().lower()
        if a not in obs_acts:
            return PASS
        res = memory.get("_gear_resources") or {}
        if not res or memory.get("_gear_res_dirty"):
            return PASS
        held = ", ".join(f"{k} x{v}" for k, v in res.items() if int(v) > 0)
        if not held:
            return PASS
        return Gate("block", render_msg(
            msg_template,
            f"no need to spend a step on '{a}' — you are holding: {held}. "
            f"Use that and take a real action instead",
            required=("target",), action=a, target=held, concrete=held))
    return guard


# ---------------------------------------------------------------------------
#
# ---------------------------------------------------------------------------

_ARRIVE_AT = re.compile(r"You arrive at ([^.]+)\.")
_PICK_UP = re.compile(r"You pick up the (.+?) from the ", re.I)
_PUT_DOWN = re.compile(r"You (?:move|put) the (.+?) (?:to|in|on) the ", re.I)
_OPENED = re.compile(r"You open the (.+?)\.", re.I)
_CLOSED = re.compile(r"You close the (.+?)\.", re.I)


def _replay_state(hist: List[Any]) -> tuple:
    failed = set()
    loc, hold = "", ""
    opened: set = set()
    for act, obs in hist:
        act = (act or "").strip().lower()
        obs = obs or ""
        if obs.strip() == "Nothing happens." or not obs.strip():
            failed.add((act, loc, hold, frozenset(opened)))
            continue
        m = _ARRIVE_AT.search(obs)
        if m:
            loc = m.group(1).strip()
        elif act.startswith("go to "):
            loc = act[6:].strip()
        m = _PICK_UP.search(obs)
        if m:
            hold = m.group(1).strip()
        elif _PUT_DOWN.search(obs):
            hold = ""
        m = _OPENED.search(obs)
        if m:
            opened.add(m.group(1).strip())
        m = _CLOSED.search(obs)
        if m:
            opened.discard(m.group(1).strip())
    return failed, (loc, hold, frozenset(opened))


def make_no_op_memo(msg_template: str = "", **_) -> Callable:
    def guard(action: str, goal: str, memory: Dict[str, Any],
              admissible: Optional[List[str]] = None) -> Gate:
        a = (action or "").strip().lower()
        hist = memory.get("_gear_history", [])
        if not a or len(hist) < 1:
            return PASS
        failed, (loc, hold, opened) = _replay_state(hist)
        if (a, loc, hold, opened) in failed:
            where = f" at {loc}" if loc else ""
            return Gate("block", render_msg(
                msg_template,
                f"'{a}' was ALREADY tried{where} in this exact state and did nothing "
                f"— it will fail again; choose a DIFFERENT action",
                action=a, target=loc))
        return PASS
    return guard


def make_required_slot(verb: str = "take", marker: str = " from ",
                       msg_template: str = "", **_) -> Callable:
    v = (verb or "take").strip().lower()
    mk = marker or " from "

    def guard(action: str, goal: str, memory: Dict[str, Any],
              admissible: Optional[List[str]] = None) -> Gate:
        a = (action or "").strip().lower()
        if not a.startswith(v + " ") or mk in a:
            return PASS
        obj = a[len(v) + 1:].strip()
        where = (memory.get("seen") or {}).get(obj, "")
        if where:
            full = f"{v} {obj}{mk}{where}"
            return Gate("block", render_msg(
                msg_template,
                f"'{a}' is not a valid command — it needs the '{mk.strip()}' slot. "
                f"You saw {obj} at {where}, so write: {full}",
                required=("target",), action=a, target=where, concrete=full))
        return Gate("block", render_msg(
            msg_template,
            f"'{a}' is not a valid command — '{v}' needs a '{mk.strip()} <place>' slot "
            f"(e.g. '{v} {obj}{mk}<the receptacle it sits on>'); "
            f"if you don't know where it is, go look first",
            action=a))
    return guard


def make_nav_target_type(nav_verb: str = "go to", msg_template: str = "", **_) -> Callable:
    nv = (nav_verb or "go to").strip().lower()

    def guard(action: str, goal: str, memory: Dict[str, Any],
              admissible: Optional[List[str]] = None) -> Gate:
        a = (action or "").strip().lower()
        if not a.startswith(nv + " "):
            return PASS
        tgt = a[len(nv) + 1:].strip()
        seen = memory.get("seen") or {}
        if not seen or tgt not in seen:
            return PASS
        if tgt in set(seen.values()):
            return PASS
        where = seen[tgt]
        return Gate("block", render_msg(
            msg_template,
            f"'{tgt}' is an object, not a place — you cannot '{nv}' it. "
            f"It is at {where}; go there instead: {nv} {where}",
            required=("target",), action=a, target=where, concrete=f"{nv} {where}"))
    return guard


PRIMITIVES: Dict[str, Callable] = {
    "ordered_once": make_ordered_once,
    "relevance_filter": make_relevance_filter,
    "generic_deref": make_generic_deref,
    "idempotence_block": make_idempotence_block,
    "no_op_repeat": make_no_op_repeat,
    "revisit_block": make_revisit_block,
    "resource_precondition": make_resource_precondition,
    "redundant_acquisition": make_redundant_acquisition,
    "undeclared_action": make_undeclared_action,
    "redundant_observation": make_redundant_observation,
    "no_op_memo": make_no_op_memo,
    "required_slot": make_required_slot,
    "nav_target_type": make_nav_target_type,
}


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

@dataclass
class ConstraintSpec:
    task_type: str = ""
    constraints: List[Dict[str, Any]] = field(default_factory=list)


def compile_spec(spec: Dict[str, Any]) -> Callable:
    guards: List[Callable] = []
    names: List[str] = []
    for c in spec.get("constraints", []):
        pname = c.get("primitive")
        factory = PRIMITIVES.get(pname)
        if factory is None:
            continue
        try:
            _p = clean_params(c.get("params"))
            _c_ex = dict(c.get("extract") or {})
            if _c_ex:
                _c_ex["params"] = clean_params(_c_ex.get("params"))
                c = {**c, "extract": _c_ex}
            if c.get("msg_template"):
                _p["msg_template"] = c["msg_template"]
            g = factory(extract=c.get("extract", {}), **_p)
            guards.append(g)
            names.append(str(pname))
        except Exception:
            continue

    def combined(action: str, goal: str, memory: Dict[str, Any],
                 admissible: Optional[List[str]] = None) -> Gate:
        for g, nm in zip(guards, names):
            gate = g(action, goal, memory, admissible)
            if gate.blocked:
                if not gate.rule:
                    gate.rule = nm
                return gate
        return PASS

    combined.n_constraints = len(guards)  # type: ignore
    return combined


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def spec_summary_line(spec: Dict[str, Any], goal: str, memory: Dict[str, Any]) -> str:
    seq_c = next((c for c in spec.get("constraints", [])
                  if c.get("primitive") == "ordered_once"), None)
    deref_c = next((c for c in spec.get("constraints", [])
                    if c.get("primitive") == "generic_deref"), None)
    conc = ""
    if deref_c:
        dfn = EXTRACTORS.get(deref_c.get("extract", {}).get("extractor", ""))
        if dfn:
            got = dfn(goal, **clean_params(deref_c.get("extract", {}).get("params")))
            conc = got if isinstance(got, str) else ""
    if not seq_c:
        if conc:
            tv0 = (deref_c.get("params", {}) or {}).get("trigger_verb", "focus on")
            gw = (deref_c.get("params", {}) or {}).get("generic_words",
                                                       ["substance", "thing"])
            return (f"{tv0.upper()} TARGET: the task's generic word "
                    f"({'/'.join(gw[:2])}) refers to '{conc}' — {tv0} it BY NAME, "
                    f"never the literal word.")
        return ""
    extract = seq_c.get("extract", {})
    fn = EXTRACTORS.get(extract.get("extractor", ""))
    if fn is None:
        return ""
    seq = fn(goal, **clean_params(extract.get("params")))
    if not isinstance(seq, list) or not seq:
        return ""
    tv = (seq_c.get("params", {}) or {}).get("trigger_verb", "focus on")
    done: List[str] = memory.get("focused", [])
    k = len(done)
    allowed: List[str] = []
    if k < len(seq):
        if not seq[k].get("cond"):
            allowed.append(seq[k]["item"])
        else:
            j = k
            while j < len(seq) and seq[j].get("cond"):
                allowed.append(seq[j]["item"])
                j += 1
    parts = []
    for i, s in enumerate(seq):
        item = s["item"]
        if conc and item in ("substance", "thing", "object", "item"):
            item = f"{item} (= {conc}, act on it BY NAME)"
        tagmark = "[done]" if i < k else ("[NEXT]" if s["item"] in allowed else "")
        parts.append(f"{item}{tagmark}")
    return (f"{tv.upper()} ORDER (task-critical, {tv} each EXACTLY once, in order, "
            f"only when ready): " + " -> ".join(parts))
