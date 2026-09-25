from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import yaml  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env")

from metaact.gear.cache import GearCache  # noqa: E402
from metaact.gear.primitives import compile_spec  # noqa: E402
from metaact.gear.replay import load_episode, replay  # noqa: E402
from metaact.gear.synth import (  # noqa: E402
    build_repair_message, build_synth_prompt, summarize_failure_traces,
    summarize_success_traces, synth_once,
)
from metaact.utils.cost_log import TrackedLLM  # noqa: E402
from metaact.utils.llm import build_llm_from_cfg  # noqa: E402


def collect(run_dirs, dataset: str, family: str = "", admissible: dict | None = None):
    by_type: dict = {}
    for rd in run_dirs:
        res = os.path.join(rd, "results.jsonl")
        if not os.path.exists(res):
            print(f"!! {rd} no results.jsonl, skip")
            continue
        for line in open(res, encoding="utf-8"):
            r = json.loads(line)
            tt = family or r.get("task_type", "")
            tp = os.path.join(rd, "traj", r["id"].replace("/", "_") + ".nodes.jsonl")
            if not os.path.exists(tp):
                continue
            ep = load_episode(tp)
            ep["score"] = r.get("score")
            if admissible:
                ep["admissible"] = admissible.get(ep["id"])
            bucket = by_type.setdefault(tt, {"fails": [], "oks": []})
            bucket["fails" if not r.get("success") else "oks"].append(ep)
    return by_type


SCORE_OK_MIN = 50.0


def verify_offline(spec, fails, oks, dataset: str, safety_max: float = 0.10,
                   score_ok_min: float = SCORE_OK_MIN):
    guard = compile_spec(spec)
    n_blocked_fail = 0
    eps_covered = 0
    wasted_total = wasted_blocked = 0
    eff_total = eff_blocked = 0
    missed_wasted = []
    eff_fp_examples = []
    unblocked_suspects = []
    for ep in fails:
        rows = replay(guard, ep, dataset)
        nb = sum(1 for r in rows if r["blocked"])
        n_blocked_fail += nb
        eps_covered += int(nb > 0)
        if rows and not rows[-1]["blocked"] and len(unblocked_suspects) < 8:
            unblocked_suspects.append({"action": rows[-1]["action"],
                                       "goal": ep.get("goal", "")})
        for i_r, r in enumerate(rows):
            if not r.get("changed"):
                wasted_total += 1
                if r["blocked"]:
                    wasted_blocked += 1
                elif len(missed_wasted) < 10:
                    missed_wasted.append({"action": r["action"], "obs": r["obs"][:60]})
            elif i_r == len(rows) - 1:
                pass
            else:
                eff_total += 1
                if r["blocked"]:
                    eff_blocked += 1
                    if len(eff_fp_examples) < 10:
                        eff_fp_examples.append({"action": r["action"],
                                                "message": r["message"]})
    ok_total = ok_blocked = 0
    fp_examples = []
    safety_ref = list(oks) + [ep for ep in fails
                              if (ep.get("score") or 0) >= score_ok_min]
    for ep in safety_ref:
        rows = replay(guard, ep, dataset)
        if ep in fails and rows:
            rows = rows[:-1]
        eff = [r for r in rows if r.get("changed")]
        ok_total += len(eff)
        for r in eff:
            if r["blocked"]:
                ok_blocked += 1
                if len(fp_examples) < 12:
                    fp_examples.append({"action": r["action"], "message": r["message"]})
    rate = (ok_blocked / ok_total) if ok_total else 0.0
    coverage = (eps_covered / len(fails)) if fails else 0.0
    w_recall = (wasted_blocked / wasted_total) if wasted_total else 0.0
    eff_rate = (eff_blocked / eff_total) if eff_total else 0.0
    eff_max = 0.15
    efficacy = n_blocked_fail >= 1 and coverage >= 0.3
    safety = rate <= safety_max and eff_rate <= eff_max
    score = round(0.5 * w_recall + 0.5 * coverage - 2.0 * rate - 2.0 * eff_rate, 4)
    rep = {"blocked_in_failures": n_blocked_fail, "n_fail_eps": len(fails),
           "ep_coverage": round(coverage, 4),
           "wasted_total": wasted_total, "wasted_blocked": wasted_blocked,
           "wasted_recall": round(w_recall, 4),
           "eff_actions": eff_total, "eff_blocked": eff_blocked,
           "eff_block_rate": round(eff_rate, 4), "eff_max": eff_max,
           "ok_actions": ok_total, "ok_blocked": ok_blocked,
           "safety_ref_eps": len(safety_ref),
           "ok_block_rate": round(rate, 4), "safety_max": safety_max,
           "efficacy": efficacy, "safety": safety, "score": score,
           "fp_examples": fp_examples or eff_fp_examples,
           "eff_fp_examples": eff_fp_examples, "missed_wasted": missed_wasted,
           "unblocked_suspects": unblocked_suspects}
    return (efficacy and safety), rep


def repair_msg(vrep: dict, mode: str = "full") -> str:
    if mode == "full":
        return build_repair_message(vrep)
    head = "Your ConstraintSpec FAILED offline verification. Produce a different spec."
    if mode == "none":
        return head
    return (head + "\n\nVerification numbers (no examples given):\n"
            f"  episode coverage on failures : {vrep.get('ep_coverage', 0):.3f}"
            f"  (must be >= 0.30)\n"
            f"  wasted-action recall         : {vrep.get('wasted_recall', 0):.3f}\n"
            f"  effective-action block rate  : {vrep.get('eff_block_rate', 0):.3f}"
            f"  (must be <= {vrep.get('eff_max', 0.15)})\n"
            f"  successful-traj block rate   : {vrep.get('ok_block_rate', 0):.3f}"
            f"  (must be <= {vrep.get('safety_max', 0.10)})\n"
            f"  selection score J            : {vrep.get('score', 0):.3f}")


def union_specs(a, b):
    if not a or not b:
        return None
    seen, cons = set(), []
    for c in list(a.get("constraints", [])) + list(b.get("constraints", [])):
        key = json.dumps({k: c.get(k) for k in ("primitive", "extract", "params")},
                         sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            cons.append(c)
    if len(cons) == len(a.get("constraints", [])) or len(cons) == len(b.get("constraints", [])):
        if cons == list(a.get("constraints", [])) or cons == list(b.get("constraints", [])):
            return None
    return {"task_type": a.get("task_type", b.get("task_type", "")),
            "diagnosis": (a.get("diagnosis", "") + " | " + b.get("diagnosis", ""))[:300],
            "constraints": cons}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help='Run directories providing the evidence trajectories (train/dev slices)')
    ap.add_argument("--verify_runs", nargs="+", default=None,
                    help='Run directories used by the replay gate; empty = same as --runs (in-sample). If given, specs are synthesized from --runs and gated on these held-out trajectories')
    ap.add_argument("--dataset", required=True,
                    choices=["sciworld", "webshop", "alfworld", "textcraft"])
    ap.add_argument("--family", default="",
                    help='Group all episodes under one task_type key (one family for the whole benchmark; WebShop/TextCraft)')
    ap.add_argument("--cache", required=True, help='GearCache path')
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "alfworld.yaml"))
    ap.add_argument("--synth_run_id", default="gear_synth_gen", help='run_id used for cost accounting of the synthesis calls')
    ap.add_argument("--safety_max", type=float, default=0.10,
                    help='Maximum block rate allowed on successful trajectories (gate threshold tau_safe)')
    ap.add_argument("--max_rounds", type=int, default=3,
                    help='Maximum verify-repair rounds (each round = synthesis + offline replay + counterexample feedback)')
    ap.add_argument("--only", default="", help='Restrict to one task_type (debugging)')
    ap.add_argument("--shard", default="", help="Shard 'i/n' (0-based) for parallel runs; shards sharing a run_id append to the same results/cost files")
    ap.add_argument("--skip_done", default="", help='Skip task_types already present in this cache')
    ap.add_argument("--dry_run", action="store_true", help='Do not call the LLM; only print evidence statistics')
    ap.add_argument("--admissible_json", default="",
                    help='Precomputed {episode_id: [admissible actions]} file (TextCraft); without it, admissibility-based primitives fail open in the gate')
    ap.add_argument("--synth_max_tokens", type=int, default=4000,
                    help='Completion budget of a synthesis call (a truncated output cannot be parsed as JSON)')
    ap.add_argument("--no_contrastive", action="store_true",
                    help='Give only failed trajectories (no contrastive evidence)')
    ap.add_argument("--repair_signal", default="full",
                    choices=["full", "scalar", "none"],
                    help='Feedback after a rejected candidate: full = concrete counterexamples (default); scalar = the four gate numbers only; none = rejection only')
    ap.add_argument("--no_union", action="store_true",
                    help='Do not take the union of the incumbent and the new candidate')
    ap.add_argument("--exclude_primitives", nargs="*", default=None, metavar="NAME",
                    help='Remove these primitives from the menu (and reject them in validation)')
    args = ap.parse_args()

    _adm = {}
    if args.admissible_json:
        _adm = json.load(open(args.admissible_json, encoding="utf-8"))
        print(f"[collect] actions episodes {len(_adm)} episodes <- {args.admissible_json}")
    by_type = collect(args.runs, args.dataset, args.family, _adm)
    ver_type = (collect(args.verify_runs, args.dataset, args.family, _adm)
                if args.verify_runs else by_type)
    if args.verify_runs:
        print(f"[holdout] {len(args.verify_runs)} run(synthesized not)")
    print(f"[collect] {len(by_type)} task_type;"
          f"failed episodes = {sum(len(v['fails']) for v in by_type.values())},"
          f"succeeded episodes = {sum(len(v['oks']) for v in by_type.values())}")
    if args.dry_run:
        for tt, v in sorted(by_type.items()):
            print(f"  {tt}: fails={len(v['fails'])} oks={len(v['oks'])}")
        return

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    log_dir = os.path.join(ROOT, "logs", "runs", args.synth_run_id)
    os.makedirs(log_dir, exist_ok=True)
    tracked = TrackedLLM(build_llm_from_cfg(cfg), os.path.join(log_dir, "cost.jsonl"),
                         run_id=args.synth_run_id)

    def llm(messages):
        r = tracked.chat(messages, temperature=0.2, max_tokens=args.synth_max_tokens,
                         tag="gear_synth",
                         thinking=True, reasoning_effort="low")
        return (r.get("text") or "").strip()

    if args.exclude_primitives:
        from metaact.gear import synth as _synth
        _synth.EXCLUDED_PRIMITIVES = set(args.exclude_primitives)
        print(f"[ primitives ablation ]: {sorted(_synth.EXCLUDED_PRIMITIVES)}")
    cache = GearCache(args.cache)
    todo_types = sorted(by_type)
    if args.skip_done and os.path.exists(args.skip_done):
        done_types = {r["task_type"] for r in GearCache(args.skip_done).rows}
        todo_types = [t for t in todo_types if t not in done_types]
        print(f"[shard] skip synthesized {len(done_types)} type")
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        todo_types = [t for k, t in enumerate(todo_types) if k % n == i]
        print(f"[shard] {args.shard} -> {len(todo_types)} type: {todo_types}")
    report = []
    for tt in todo_types:
        v = by_type[tt]
        if args.only and tt != args.only:
            continue
        if not v["fails"]:
            print(f"[skip] {tt}: no failed (type not synthesized)")
            continue
        tracked.set_context(episode=tt, step=None, node="gear_synth")
        goals = [ep["goal"] for ep in v["fails"] if ep.get("goal")][:3]
        fail_paths = [ep["path"] for ep in v["fails"]]
        ok_paths = [ep["path"] for ep in v["oks"]]
        messages = build_synth_prompt(
            tt, summarize_failure_traces(fail_paths), goals,
            "" if args.no_contrastive else summarize_success_traces(ok_paths))
        spec = None
        passed, vrep, rounds = False, {}, 0
        best = None
        history = []
        for rnd in range(args.max_rounds):
            rounds = rnd + 1
            res = synth_once(messages, llm)
            if not res["ok"] or not res["spec"]:
                print(f"[warn] {tt}: {rounds} round synthesized failed ({res['msg']})")
                history.append({"round": rounds, "error": res["msg"]})
                break
            cand = res["spec"]
            vv = ver_type.get(tt, v)
            if not vv.get("fails"):
                vv = v
            c_passed, c_vrep = verify_offline(cand, vv["fails"], vv["oks"], args.dataset,
                                              args.safety_max)
            prims_r = [c.get("primitive") for c in cand.get("constraints", [])]
            history.append({"round": rounds, "primitives": prims_r, "spec": cand,
                            "blocked_in_failures": c_vrep["blocked_in_failures"],
                            "ep_coverage": c_vrep["ep_coverage"],
                            "wasted_recall": c_vrep["wasted_recall"],
                            "ok_block_rate": c_vrep["ok_block_rate"],
                            "score": c_vrep["score"], "passed": c_passed})
            print(f"[r{rounds}] {tt}: {prims_r} | coverage {c_vrep['ep_coverage']:.0%}"
                  f"| wasted-step recall {c_vrep['wasted_recall']:.0%} | false blocks {c_vrep['ok_block_rate']:.1%}"
                  f"| score {c_vrep['score']:.3f} {'ok passed the gate ' if c_passed else 'x'}")
            cands = [(cand, c_passed, c_vrep)]
            if best is not None:
                merged = None if args.no_union else union_specs(best[0], cand)
                if merged is not None:
                    m_passed, m_vrep = verify_offline(merged, vv["fails"], vv["oks"],
                                                      args.dataset, args.safety_max)
                    print(f"[r{rounds}∪] episodes: coverage {m_vrep['ep_coverage']:.0%} | wasted-step recall"
                          f"{m_vrep['wasted_recall']:.0%} | false blocks {m_vrep['ok_block_rate']:.1%}"
                          f"| score {m_vrep['score']:.3f} {'ok passed the gate ' if m_passed else 'x'}")
                    history.append({"round": rounds, "op": "union",
                                    "primitives": [c.get("primitive") for c in merged["constraints"]],
                                    "ep_coverage": m_vrep["ep_coverage"],
                                    "wasted_recall": m_vrep["wasted_recall"],
                                    "ok_block_rate": m_vrep["ok_block_rate"],
                                    "score": m_vrep["score"], "passed": m_passed})
                    cands.append((merged, m_passed, m_vrep))
                cands.append(best)
            best = max(cands, key=lambda x: (x[1], x[2]["score"]))
            c_passed, c_vrep = best[1], best[2]
            if c_passed and c_vrep["wasted_recall"] >= 0.8:
                break
            messages = res["messages"] + [{"role": "user",
                                           "content": repair_msg(c_vrep, args.repair_signal)}]
        if best is None:
            report.append({"task_type": tt, "status": "synth_failed", "rounds": rounds})
            continue
        spec, passed, vrep = best
        prims = [c.get("primitive") for c in spec.get("constraints", [])]
        status = "verified" if passed else "candidate"
        cache.add(args.dataset, tt, spec, diagnosis=str(spec.get("diagnosis", ""))[:300],
                  source=",".join(os.path.basename(r) for r in args.runs),
                  status=status, extra={"verify": vrep, "rounds": rounds,
                                        "repair_history": history})
        print(f"[{status.upper()}] {tt}: {prims} | round x {rounds} | failed trajectories blocks"
              f"{vrep['blocked_in_failures']} | succeeded trajectories false blocks {vrep['ok_block_rate']:.1%}")
        report.append({"task_type": tt, "status": status, "primitives": prims,
                       "rounds": rounds, "verify": {k: v_ for k, v_ in vrep.items()
                                                    if k != "fp_examples"},
                       "repair_history": history,
                       "diagnosis": spec.get("diagnosis", "")})

    with open(os.path.join(log_dir, "synth_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    st = cache.stats()
    print(f"[done] cache={args.cache} {st}; -> {log_dir}/synth_report.json")


if __name__ == "__main__":
    main()
