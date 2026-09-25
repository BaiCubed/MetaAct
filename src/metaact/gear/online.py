from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))


def _load_gsr():
    spec = importlib.util.spec_from_file_location(
        "gsr_online", os.path.join(_ROOT, "scripts", "gear_synth_run.py"))
    mod = importlib.util.module_from_spec(spec)
    saved, sys.argv = sys.argv, ["gear_synth_run.py"]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved
    return mod


class OnlineGearEvolver:

    def __init__(self, run_dir: str, dataset: str, family: str = "",
                 llm: Any = None, cfg: Optional[dict] = None,
                 trigger_fails: int = 3, max_rounds: int = 2,
                 safety_max: float = 0.10, synth_max_tokens: int = 4000,
                 max_attempts_per_type: int = 8):
        self.gsr = _load_gsr()
        self.run_dir = run_dir
        self.dataset = dataset
        self.family = family
        self.llm = llm
        self.cfg = cfg or {}
        self.trigger_fails = trigger_fails
        self.max_rounds = max_rounds
        self.safety_max = safety_max
        self.synth_max_tokens = synth_max_tokens
        self.max_attempts_per_type = max_attempts_per_type

        from metaact.gear.cache import GearCache
        self.cache_path = os.path.join(run_dir, "online_gear.jsonl")
        self.cache = GearCache(self.cache_path)
        self.events_path = os.path.join(run_dir, "online_events.jsonl")
        self.fails: Dict[str, List[dict]] = {}
        self.oks: Dict[str, List[dict]] = {}
        self.pending: Dict[str, int] = {}
        self.attempts: Dict[str, int] = {}
        self.accepted: Dict[str, dict] = {}
        for row in self.cache.rows:
            if row.get("status") == "verified":
                self.accepted[row.get("task_type", "")] = row["spec"]

    # ------------------------------------------------------------------
    def key_for(self, task_type: str) -> str:
        return self.family or task_type

    def spec_for(self, task_type: str) -> Optional[dict]:
        return self.accepted.get(self.key_for(task_type))

    def n_accepted(self) -> int:
        return len(self.accepted)

    def _log(self, **ev) -> None:
        ev["ts"] = round(time.time(), 3)
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    def observe(self, task_id: str, task_type: str, success: bool,
                score: Optional[float], traj_path: str, ep_index: int) -> None:
        from metaact.gear.replay import load_episode
        if not os.path.exists(traj_path):
            return
        try:
            ep = load_episode(traj_path)
        except Exception:
            return
        ep["score"] = score
        k = self.key_for(task_type)
        (self.oks if success else self.fails).setdefault(k, []).append(ep)
        if not success:
            self.pending[k] = self.pending.get(k, 0) + 1
        self._log(event="episode", ep_index=ep_index, id=task_id, task_type=task_type,
                  key=k, success=bool(success), score=score,
                  n_fail_evidence=len(self.fails.get(k, [])),
                  n_accepted=self.n_accepted(),
                  has_spec=self.spec_for(task_type) is not None)
        if (self.pending.get(k, 0) >= self.trigger_fails
                and self.attempts.get(k, 0) < self.max_attempts_per_type):
            self._attempt(k, ep_index)

    # ------------------------------------------------------------------
    def _attempt(self, k: str, ep_index: int) -> None:
        g = self.gsr
        fails, oks = self.fails.get(k, []), self.oks.get(k, [])
        if not fails:
            return
        self.attempts[k] = self.attempts.get(k, 0) + 1
        self.pending[k] = 0
        tok0 = self._tokens()

        def llm_call(messages):
            r = self.llm.chat(messages, temperature=0.2, max_tokens=self.synth_max_tokens,
                              tag="gear_synth_online", thinking=True,
                              reasoning_effort="low")
            return (r.get("text") or "").strip()

        goals = [e["goal"] for e in fails if e.get("goal")][:3]
        messages = g.build_synth_prompt(
            k, g.summarize_failure_traces([e["path"] for e in fails]), goals,
            g.summarize_success_traces([e["path"] for e in oks]))
        incumbent = self.accepted.get(k)
        best = None
        if incumbent is not None:
            ok0, rep0 = g.verify_offline(incumbent, fails, oks, self.dataset, self.safety_max)
            best = (incumbent, ok0, rep0)
        for rnd in range(self.max_rounds):
            res = g.synth_once(messages, llm_call)
            if not res["ok"] or not res["spec"]:
                self._log(event="synth_failed", ep_index=ep_index, key=k,
                          round=rnd + 1, msg=res.get("msg", ""))
                break
            cand = res["spec"]
            try:
                c_ok, c_rep = g.verify_offline(cand, fails, oks, self.dataset,
                                               self.safety_max)
            except Exception as e:
                self._log(event="compile_error", ep_index=ep_index, key=k,
                          round=rnd + 1, err=f"{type(e).__name__}: {e}")
                break
            cands = [(cand, c_ok, c_rep)]
            if best is not None:
                merged = g.union_specs(best[0], cand)
                if merged is not None:
                    try:
                        m_ok, m_rep = g.verify_offline(merged, fails, oks, self.dataset,
                                                       self.safety_max)
                        cands.append((merged, m_ok, m_rep))
                    except Exception:
                        pass
                cands.append(best)
            prev_best = best
            best = max(cands, key=lambda x: (x[1], x[2]["score"]))
            chose = ("candidate" if best[0] is cand else
                     "incumbent" if (incumbent is not None and best[0] is incumbent) else
                     "prev_best" if (prev_best is not None and best[0] is prev_best[0]) else
                     "union")
            self._log(event="candidate", ep_index=ep_index, key=k, round=rnd + 1,
                      primitives=[c.get("primitive") for c in cand.get("constraints", [])],
                      cov=c_rep["ep_coverage"], rho=c_rep["wasted_recall"],
                      eff=c_rep["eff_block_rate"], ok=c_rep["ok_block_rate"],
                      J=c_rep["score"], passed=bool(c_ok), chose=chose)
            if best[1] and best[2]["wasted_recall"] >= 0.8:
                break
            messages = res["messages"] + [
                {"role": "user", "content": g.build_repair_message(best[2])}]

        tokens = self._tokens() - tok0
        if best is None:
            self._log(event="attempt_end", ep_index=ep_index, key=k, outcome="no_candidate",
                      tokens=tokens, n_accepted=self.n_accepted())
            return
        spec, passed, rep = best
        changed = passed and spec is not incumbent
        if changed:
            self.accepted[k] = spec
            self.cache.add(self.dataset, k, spec,
                           diagnosis=str(spec.get("diagnosis", ""))[:300],
                           source=f"online@ep{ep_index}", status="verified",
                           extra={"verify": rep, "ep_index": ep_index,
                                  "n_fail_evidence": len(fails)})
        self._log(event="attempt_end", ep_index=ep_index, key=k,
                  outcome=("deployed" if changed else
                           ("kept_incumbent" if passed else "rejected")),
                  spec_size=len(spec.get("constraints", []) or []),
                  cov=rep["ep_coverage"], eff=rep["eff_block_rate"],
                  ok=rep["ok_block_rate"], J=rep["score"], passed=bool(passed),
                  tokens=tokens, attempt=self.attempts[k],
                  n_fail_evidence=len(fails), n_accepted=self.n_accepted())

    def _tokens(self) -> int:
        try:
            return int(self.llm.totals.get("total_tokens", 0))
        except Exception:
            return 0
