from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .ace import _embed

TOPK = 6
N_GENERAL = (8, 12)

SIM_DELTA = 0.20

N_TASK_PER_CAT = (4, 6)
EVOLVE_ACC_DELTA = 0.5
MAX_FAIL_PER_CAT = 3
TRAJ_CHARS = 3000
MAX_TRAJ_PER_CALL = 8
TEACHER_TIMEOUT_S = 600
TEACHER_MAX_RETRIES = 2
TEACHER_MODEL = "deepseek-v4-pro"


def _goal_from_obs(obs: str) -> str:
    o = obs or ""
    m = re.search(r"your task is to:?\s*(.+)", o, re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"instruction:\s*(?:\[SEP\]\s*)?(.+?)(?:\s*\[SEP\]|$)", o, re.I | re.S)
    if m:
        return m.group(1).strip()
    m = re.search(r"goal:\s*(.+)", o, re.I)
    if m:
        return m.group(1).strip()
    return ""


# ---------------------------------------------------------------- SkillBank
class SkillBank:

    def __init__(self, path: str):
        self.path = path
        self.skills: List[Dict[str, Any]] = []
        if path and os.path.exists(path):
            self.skills = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        self._vecs = None
        self._vec_keys: List[str] = []

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for s in self.skills:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

    def counts(self) -> Dict[str, int]:
        g = sum(1 for s in self.skills if s["level"] == "general")
        return {"general": g, "task": len(self.skills) - g, "total": len(self.skills)}

    def categories(self) -> List[str]:
        return sorted({s["category"] for s in self.skills if s["level"] == "task"})

    @staticmethod
    def _sid(level: str, category: str, name: str) -> str:
        return hashlib.md5(f"{level}|{category}|{name}".lower().encode("utf-8")).hexdigest()[:8]

    def add(self, level: str, category: str, name: str, principle: str,
            when_to_apply: str, rnd: int) -> bool:
        sid = self._sid(level, category, name)
        for s in self.skills:
            if s["id"] == sid:
                s["principle"] = principle or s["principle"]
                s["when_to_apply"] = when_to_apply or s["when_to_apply"]
                s["refined_round"] = rnd
                self._vecs = None
                return False
        self.skills.append({
            "id": sid, "level": level, "category": category or "",
            "name": name, "principle": principle,
            "when_to_apply": when_to_apply, "round": rnd,
        })
        self._vecs = None
        return True

    @staticmethod
    def _skill_text(s: Dict[str, Any]) -> str:
        return f"{s['name']}. {s['principle']} Apply when: {s['when_to_apply']}"

    def retrieve(self, task_desc: str, category: str) -> Tuple[List[Dict], List[Dict], str]:
        general = [s for s in self.skills if s["level"] == "general"]
        pool = [s for s in self.skills if s["level"] == "task" and s["category"] == category]
        note = ""
        if not pool:
            pool = [s for s in self.skills if s["level"] == "task"]
            note = f"category '{category}' unseen in bank -> cross-category retrieval"
        if not pool or not (task_desc or "").strip():
            return general, pool[:TOPK], note

        texts = [self._skill_text(s) for s in pool]
        vecs = _embed([task_desc] + texts)
        scored: List[Tuple[float, Dict]] = []
        if vecs is not None:
            vd = vecs[0]
            for i, s in enumerate(pool):
                scored.append((float((vd * vecs[1 + i]).sum()), s))
        else:
            print("  [skillrl] WARNING: sentence-transformers unavailable, "
                  "falling back to lexical Jaccard; SIM_DELTA is no longer the paper's scale")
            ta = set((task_desc or "").lower().split())
            for s, t in zip(pool, texts):
                tb = set(t.lower().split())
                scored.append((len(ta & tb) / max(1, len(ta | tb)), s))
        scored.sort(key=lambda x: x[0], reverse=True)
        hits = [s for sc, s in scored if sc > SIM_DELTA][:TOPK]
        return general, hits, note

    def render(self, general: List[Dict], hits: List[Dict]) -> str:
        if not general and not hits:
            return ""
        out = ["\n[SKILL LIBRARY] Distilled from earlier episodes. "
               "Each skill is a reusable principle, not a script; follow it when its "
               "condition holds.\n"]
        if general:
            out.append("General skills (apply to every task):\n")
            for s in general:
                out.append(f"- {s['name']}: {s['principle']} "
                           f"(when: {s['when_to_apply']})\n")
        if hits:
            out.append("Task-specific skills retrieved for this task:\n")
            for s in hits:
                out.append(f"- {s['name']}: {s['principle']} "
                           f"(when: {s['when_to_apply']})\n")
        return "".join(out)


# ---------------------------------------------------------------- teacher
def build_teacher(cfg: Dict[str, Any], llm: Any, model: str = TEACHER_MODEL) -> Any:
    import copy

    from ..utils.cost_log import TrackedLLM
    from ..utils.llm import build_llm_from_cfg

    tcfg = copy.deepcopy({"llm": cfg.get("llm", {})})
    tcfg["llm"]["model"] = model
    tcfg["llm"]["max_tokens"] = 4096
    inner = build_llm_from_cfg(tcfg)
    try:
        inner._clients = [c.with_options(timeout=TEACHER_TIMEOUT_S) for c in inner._clients]
        inner.client = inner._clients[0]
        inner.max_retries = TEACHER_MAX_RETRIES
    except Exception as e:
        print(f"  [skillrl] WARNING: could not set teacher timeout: {type(e).__name__}: {e}")
    log_path = getattr(llm, "log_path", "") or os.devnull
    return TrackedLLM(inner, log_path, getattr(llm, "run_id", ""))


_JSON_BLOCK = re.compile(r"\{.*\}|\[.*\]", re.S)


def _halve_trajs(prompt: str) -> str:
    head, sep, body = prompt.partition("TRAJECTORIES:\n")
    if not sep:
        head, sep, body = prompt.partition("FAILED TRAJECTORIES:\n")
    if not sep:
        return prompt[: len(prompt) // 2]
    parts = body.split("### episode ")
    n_ep = len(parts) - 1
    if n_ep <= 1:
        return prompt
    keep = parts[: 1 + max(1, n_ep // 2)]
    return head + sep + "### episode ".join(keep)


def _ask_json(teacher: Any, prompt: str, tag: str) -> Any:
    tiers = [
        ("",          prompt,                dict(max_tokens=8192, thinking=True,
                                                  reasoning_effort="low")),
        ("_noThink",  prompt,                dict(max_tokens=4096, thinking=False)),
        ("_halfNoTh", _halve_trajs(prompt),  dict(max_tokens=4096, thinking=False)),
    ]
    txt = ""
    for suffix, p, kw in tiers:
        try:
            r = teacher.chat([{"role": "user", "content": p}],
                             temperature=0.0, tag=tag + suffix, **kw)
            txt = (r.get("text") or "").strip()
        except Exception as e:
            print(f"  [skillrl] teacher call failed for {tag}{suffix}: "
                  f"{type(e).__name__}: {str(e)[:120]}")
            txt = ""
        if txt:
            if suffix:
                print(f"[skillrl] {tag}: {suffix} (on failed)")
            break
    if not txt:
        print(f"  [skillrl] teacher returned nothing for {tag} after all 3 tiers; "
              f"skills lost for this call")
        return None
    txt = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        m = _JSON_BLOCK.search(txt)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    print(f"  [skillrl] teacher output not parseable as JSON for {tag}: {txt[:200]!r}")
    return None


def _fmt_traj(rec: Dict[str, Any]) -> str:
    body = rec.get("transcript", "")
    if len(body) > TRAJ_CHARS:
        body = "...[earlier steps omitted]...\n" + body[-TRAJ_CHARS:]
    return (f"### episode {rec.get('id')} | category={rec.get('category')} | "
            f"outcome={'SUCCESS' if rec.get('success') else 'FAILURE'} | "
            f"score={rec.get('score')} | steps={rec.get('steps')} | "
            f"invalid_actions={rec.get('invalid')}\n"
            f"goal: {rec.get('goal')}\n{body}\n")


_GENERAL_PROMPT = """You are the teacher model in a skill-distillation pipeline for an \
LLM agent acting in the {env} text environment.

Below are trajectories collected by rolling out a base agent. Successful trajectories \
show strategic patterns that led to task completion. Failed trajectories must be \
synthesized into concise failure lessons that identify (1) the failure point, \
(2) the flawed reasoning, (3) the correct action, and (4) a preventive principle.

Generate {lo}-{hi} GENERAL SKILLS that apply across ALL task types. These should be:
1. Concise; 2. Actionable; 3. Transferable; 4. Failure-aware.

Base them on what actually happens in these trajectories (name the concrete actions, \
objects and error messages involved). Do not invent environment mechanics that are not \
visible below.

Return ONLY a JSON array, each element:
{{"name": "<= 6 words", "principle": "one sentence, imperative", \
"when_to_apply": "the condition under which this skill fires"}}

TRAJECTORIES:
{trajs}
"""

_TASK_PROMPT = """You are the teacher model in a skill-distillation pipeline for an \
LLM agent acting in the {env} text environment.

Below are trajectories for ONE task category: "{cat}".

For successful trajectories, extract the critical decision points, the reasoning behind \
correct actions, and generalizable patterns. For failed trajectories, identify \
(1) the failure point, (2) the flawed reasoning, (3) the correct action, and \
(4) a preventive principle.

Generate {lo}-{hi} TASK-SPECIFIC SKILLS for category "{cat}": domain-specific action \
sequences, characteristic failure modes, and optimized procedures. They must be more \
specific than generic advice — name the actual objects, verbs and error strings seen below.

Return ONLY a JSON array, each element:
{{"name": "<= 6 words", "principle": "one sentence, imperative", \
"when_to_apply": "the condition under which this skill fires"}}

TRAJECTORIES:
{trajs}
"""

_EVOLVE_PROMPT = """You are the teacher model maintaining a skill library for an LLM \
agent in the {env} text environment.

The agent ran a validation epoch WITH the current skill library injected. Category \
"{cat}" still underperforms (accuracy {acc:.2f}). Below are its failed trajectories, \
sampled by failure severity.

Current skills for this category:
{current}

Identify: (1) failure patterns the current skills do NOT address, (2) new skills that \
cover those gaps, (3) refinements to skills that are present but ineffective.

Return ONLY a JSON array of at most {hi} elements, each:
{{"name": "<= 6 words", "principle": "one sentence, imperative", \
"when_to_apply": "the condition under which this skill fires", \
"refines": "<name of an existing skill this replaces, or empty string>"}}

A refinement MUST reuse the exact existing name in both "name" and "refines" so it \
updates in place.

FAILED TRAJECTORIES:
{trajs}
"""


def distill_initial(teacher: Any, bank: SkillBank, env_name: str,
                    records: List[Dict[str, Any]]) -> Dict[str, int]:
    stats = {"general": 0, "task": 0, "categories": 0}

    succ = [r for r in records if r["success"]]
    fail = [r for r in records if not r["success"]]
    half = MAX_TRAJ_PER_CALL // 2
    mix = succ[:half] + fail[:MAX_TRAJ_PER_CALL - len(succ[:half])]
    if mix:
        got = _ask_json(teacher, _GENERAL_PROMPT.format(
            env=env_name, lo=N_GENERAL[0], hi=N_GENERAL[1],
            trajs="\n".join(_fmt_traj(r) for r in mix)), "skillrl_distill_general")
        for s in (got or [])[:N_GENERAL[1]]:
            if isinstance(s, dict) and s.get("name") and s.get("principle"):
                stats["general"] += int(bank.add(
                    "general", "", str(s["name"]).strip(), str(s["principle"]).strip(),
                    str(s.get("when_to_apply", "")).strip(), 0))

    by_cat: Dict[str, List[Dict]] = {}
    for r in records:
        by_cat.setdefault(r["category"], []).append(r)
    for cat, rows in sorted(by_cat.items()):
        rows = sorted(rows, key=lambda r: (not r["success"],
                                           -float(r.get("score") or 0)))[:MAX_TRAJ_PER_CALL]
        got = _ask_json(teacher, _TASK_PROMPT.format(
            env=env_name, cat=cat, lo=N_TASK_PER_CAT[0], hi=N_TASK_PER_CAT[1],
            trajs="\n".join(_fmt_traj(r) for r in rows)), f"skillrl_distill_task")
        n = 0
        for s in (got or [])[:N_TASK_PER_CAT[1]]:
            if isinstance(s, dict) and s.get("name") and s.get("principle"):
                n += int(bank.add("task", cat, str(s["name"]).strip(),
                                  str(s["principle"]).strip(),
                                  str(s.get("when_to_apply", "")).strip(), 0))
        stats["task"] += n
        stats["categories"] += 1
        print(f"  [skillrl] category {cat!r}: +{n} task skills (from {len(rows)} traj)")
        bank.save()
    bank.save()
    if not bank.skills:
        raise RuntimeError(
            "SkillBank is EMPTY after distillation — every teacher call failed. "
            "Do NOT continue to validation/eval: they would run with no skills "
            "injected, i.e. plain act-only. Re-run the distill step.")
    if stats["general"] == 0:
        print("[skillrl] WARNING: WARNING: 0 general skills distilled - 𝒮_g is,"
              "variant only task,")
    return stats


def evolve(teacher: Any, bank: SkillBank, env_name: str,
           records: List[Dict[str, Any]], rnd: int = 1) -> Dict[str, Any]:
    by_cat: Dict[str, List[Dict]] = {}
    for r in records:
        by_cat.setdefault(r["category"], []).append(r)

    weak = {c: sum(x["success"] for x in rows) / len(rows)
            for c, rows in by_cat.items()}
    weak = {c: a for c, a in weak.items() if a < EVOLVE_ACC_DELTA}
    out = {"weak_categories": sorted(weak), "added": 0, "refined": 0}
    if not weak:
        print("  [skillrl] no category below the evolution threshold; bank unchanged")
        return out

    for cat in sorted(weak):
        fails = [r for r in by_cat[cat] if not r["success"]]
        fails.sort(key=lambda r: (-int(r.get("invalid") or 0), float(r.get("score") or 0)))
        fails = fails[:MAX_FAIL_PER_CAT]
        if not fails:
            continue
        cur = [s for s in bank.skills if s["level"] == "task" and s["category"] == cat]
        cur_txt = "\n".join(f"- {s['name']}: {s['principle']}" for s in cur) or "(none)"
        got = _ask_json(teacher, _EVOLVE_PROMPT.format(
            env=env_name, cat=cat, acc=weak[cat], current=cur_txt,
            hi=N_TASK_PER_CAT[1],
            trajs="\n".join(_fmt_traj(r) for r in fails)), "skillrl_evolve")
        a = rf = 0
        for s in (got or [])[:N_TASK_PER_CAT[1]]:
            if isinstance(s, dict) and s.get("name") and s.get("principle"):
                new = bank.add("task", cat, str(s["name"]).strip(),
                               str(s["principle"]).strip(),
                               str(s.get("when_to_apply", "")).strip(), rnd)
                a += int(new)
                rf += int(not new)
        out["added"] += a
        out["refined"] += rf
        print(f"  [skillrl] category {cat!r} acc={weak[cat]:.2f}: +{a} new, {rf} refined")
    bank.save()
    return out


# ---------------------------------------------------------------- runner
def run_skillrl(task: Dict[str, Any], cfg: Dict[str, Any], llm: Any, env: Any,
                max_turns: int = 50) -> Dict[str, Any]:
    from .embodied import run_react_style

    bank_path = cfg.get("_skillrl_bank") or ""
    bank = SkillBank(bank_path) if bank_path else None
    cat = task.get("task_type", "?")

    if bank is None or not bank.skills:
        return run_react_style(task, cfg, llm, env, mode="act", max_turns=max_turns)

    _cache: Dict[str, str] = {}

    def step_hook(turn: int, last_action: str, last_obs: str) -> str:
        if "block" not in _cache:
            desc = task.get("goal") or _goal_from_obs(last_obs)
            general, hits, note = bank.retrieve(desc, cat)
            if note:
                print(f"  [skillrl] {note}")
            _cache["block"] = bank.render(general, hits)
            _cache["n_ret"] = str(len(hits))
        return _cache["block"]

    out = run_react_style(task, cfg, llm, env, mode="act", max_turns=max_turns,
                          step_hook=step_hook)
    out["skillrl_retrieved"] = int(_cache.get("n_ret", 0) or 0)
    return out
