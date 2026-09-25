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

from metaact.architect.g_designer import build_task_graph  # noqa: E402
from metaact.envs import make_env  # noqa: E402
from metaact.graph_ops.episode import EpisodeRunner  # noqa: E402
from metaact.roles.builtin import BUILTIN_ROLES  # noqa: E402
from metaact.utils.cost_log import TrackedLLM, summarize_cost  # noqa: E402
from metaact.utils.llm import build_llm_from_cfg  # noqa: E402
from metaact.utils.role_cache import RoleCache  # noqa: E402

from run_episode_baselines import load_done, load_tasks, summarize  # noqa: E402


def node_params_from_cfg(cfg: dict) -> dict:
    th = cfg.get("thinking", {}) or {}
    return {
        "action_actor": {"thinking": bool(th.get("actor", False)), "max_tokens": 160},
        "task_planner": {
            "thinking": bool(th.get("planner", True)),
            "reasoning_effort": str(th.get("planner_effort", "low")),
            "max_tokens": 1536,
        },
        "action_critic": {
            "thinking": bool(th.get("critic", True)),
            "reasoning_effort": str(th.get("critic_effort", "low")),
            "max_tokens": 1024,
        },
    }


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

LESSON_MAX_PER_TYPE = 3
LESSON_MIN_USES = 3
LESSON_MIN_WINRATE = 0.5


def load_lessons(path: str) -> dict:
    data: dict = {}
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            row = json.loads(l)
            data.setdefault(row["task_type"], []).append(row)
    return data


def save_lessons(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for tt in data:
            for row in data[tt]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def distill_lesson(tracked, task: dict, out: dict) -> str:
    tail = "\n".join(f"> {a}\n{o[:120]}" for a, o in out.get("trajectory", [])[-12:])
    msg = [
        {"role": "system", "content": (
            "You analyze a FAILED episode in a text household environment (ALFWorld). "
            "Output ONE transferable lesson for future tasks of the same type in ONE "
            "imperative sentence. It must be general (no instance-specific object ids "
            "like 'apple 1' or room layout), and actionable for a planner. "
            "Output exactly one line: 'LESSON: <sentence>'.")},
        {"role": "user", "content": (
            f"Task type: {task.get('task_type','')}\n"
            f"Goal: {out.get('goal','')}\n"
            f"Final plan: {out.get('plan_final','')[:600]}\n"
            f"Progress memory: {out.get('memory_final','')[:400]}\n"
            f"Last actions:\n{tail}\n"
            f"Why did it fail, and what is the one lesson?")},
    ]
    try:
        r = tracked.chat(msg, temperature=0.2, max_tokens=1536, tag="episode_reflector",
                         thinking=True, reasoning_effort="low")
        text = (r.get("text") or "").strip()
        m = [ln for ln in text.splitlines() if ln.strip().upper().startswith("LESSON:")]
        lesson = m[-1].split(":", 1)[1].strip() if m else ""
        if not lesson:
            print(f"    [lesson] WARNING: no LESSON line (len={len(text)}), skipped")
        return lesson[:240]
    except Exception as e:
        print(f"    [lesson] WARNING: {type(e).__name__}: {e}")
        return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "alfworld.yaml"))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--variant", default="static",
                    help='static | full (full enables self-evolution)')
    ap.add_argument("--no_memory", action="store_true",
                    help='Disable cross-instance memory (role cache and lessons)')
    ap.add_argument("--no_rolegen", action="store_true",
                    help='Disable role generation on distress')
    ap.add_argument("--no_evolve", action="store_true",
                    help='Disable intra-task evolution (blame-attributed role rewriting)')
    ap.add_argument("--no_topology", action="store_true",
                    help='Disable per-step topology gating (conditional nodes always active)')
    ap.add_argument("--no_gear_focus", action="store_true",
                    help='Disable the hand-written SciWorld focus-ordering guard')
    ap.add_argument("--no_gear_repeat", action="store_true",
                    help='Disable the hand-written repetition guard (and the WebShop ping-pong guard)')
    ap.add_argument("--no_gear_budget", action="store_true",
                    help='Disable the WebShop candidate-pool and step-budget injection')
    ap.add_argument("--seed", type=int, default=42,
                    help='Runtime seed (role sampling etc.); the main table uses seeds 42/43/44')
    ap.add_argument("--no_admissible_list", action="store_true",
                    help='Fairness control A: hide the admissible-action list from actor/critic (deterministic grounding kept)')
    ap.add_argument("--no_grounding", action="store_true",
                    help="Fairness control B: also disable the parser's deterministic grounding (implies A)")
    ap.add_argument("--react_fewshot", action="store_true",
                    help='Fairness control: give the actor the same few-shot demonstrations as the baselines')
    ap.add_argument("--freeze_lessons", action="store_true",
                    help='Prompt-frozen variant: inject the preset lessons only; no win-rate retirement and no online distillation')
    ap.add_argument("--tc_live_ledger", action="store_true",
                    help="TextCraft: expose the maintained resource ledger in the actor's memory summary (off by default)")
    ap.add_argument("--no_synth_mask", action="store_true",
                    help='Message-only enforcement: keep the violating action available, only return the trigger message')
    ap.add_argument("--no_synth_message", action="store_true",
                    help='Mask-only enforcement: remove the violating action but return an uninformative generic message')
    ap.add_argument("--online_synth", action="store_true",
                    help='Online GEAR acquisition during the episode stream (mutually exclusive with --gear_synth)')
    ap.add_argument("--online_trigger_fails", type=int, default=3,
                    help='Number of new failures on the same key that triggers a synthesis attempt')
    ap.add_argument("--online_family", default="",
                    help='If set, all episodes are grouped under this single task family (WebShop/TextCraft)')
    ap.add_argument("--online_max_attempts", type=int, default=8,
                    help='Maximum synthesis attempts per key (cost guard)')
    ap.add_argument("--gear_synth", default="",
                    help='GearCache path; synthesized specs are looked up by task_type and replace the hand-written guard')
    ap.add_argument("--gear_synth_replaces", default="auto",
                    choices=["auto", "focus", "repeat"],
                    help='Which hand-written sub-guard the synthesized spec replaces (auto: sciworld->focus, webshop->repeat)')
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    cfg.setdefault("runtime", {})["seed"] = args.seed
    if args.no_admissible_list or args.no_grounding:
        cfg.setdefault("env", {})["hide_admissible_list"] = True
        cfg.setdefault("env", {})["hide_admissible_full"] = bool(args.no_grounding)
        from metaact.roles.embodied import EMBODIED_ROLES  # noqa: E402
        for _n in ("action_actor", "action_critic"):
            _rp = EMBODIED_ROLES[_n]
            _rp.system_template = (
                _rp.system_template
                .replace("choose EXACTLY ONE command from the admissible list",
                         "choose EXACTLY ONE command")
                .replace("<command copied exactly from the admissible list>", "<command>")
                .replace("Reject actions that are not in the admissible list, repeat",
                         "Reject actions that repeat")
                .replace("<better admissible command>", "<better command>"))
            _rp.user_template = _rp.user_template.replace(
                "Admissible commands:\n{admissible_actions}\n", "")
        print(f"[fairness-ablation] no_admissible_list=True "
              f"no_grounding={bool(args.no_grounding)} - actor/critic prompt")
    _fewshot_by_type = {}
    if args.react_fewshot:
        if not args.no_grounding:
            sys.exit("[fairness-ablation] --react_fewshot vs --no_grounding use:"
                     "variant, not is")
        from metaact.baselines.embodied import (  # noqa: E402
            _TYPE_TO_PROMPT, _fewshot, _load_prompts)
        _prompts = _load_prompts()
        for _tt in _TYPE_TO_PROMPT:
            _fewshot_by_type[_tt] = _fewshot(_tt, "react", _prompts)
        _FS_BLOCK = (
            "Here are two examples of solving tasks in this environment "
            "(the '> think: ...' lines are the solver's reasoning; '> <command>' "
            "lines are the exact command syntax this environment accepts):\n"
            "{fewshot}\n\n")
        for _n in ("task_planner", "action_actor"):
            EMBODIED_ROLES[_n].user_template = _FS_BLOCK + EMBODIED_ROLES[_n].user_template
        _ra = EMBODIED_ROLES["action_actor"]
        _ra.system_template += (
            " The examples show 'think:' lines for illustration only — reasoning is "
            "another node's job; your own output is still EXACTLY one line "
            "'Action: <command>'.")
        print(f"[fairness-ablation] react_fewshot=True - react_*"
              f"(think, vs ReAct) task_planner + action_actor,"
              f"coverage {len(_fewshot_by_type)} task_type,"
              f"{sum(len(v) for v in _fewshot_by_type.values())//max(len(_fewshot_by_type),1)} / type")
    cfg.setdefault("embodied", {})["tc_live_ledger"] = args.tc_live_ledger
    cfg.setdefault("embodied", {})["gear"] = {
        "focus": not args.no_gear_focus,
        "repeat": not args.no_gear_repeat,
        "budget": not args.no_gear_budget,
        "synth_mask": not args.no_synth_mask,
        "synth_message": not args.no_synth_message,
    }
    gear_cache = None
    if args.gear_synth:
        from metaact.gear.cache import GearCache  # noqa: E402
        gear_cache = GearCache(args.gear_synth)
        _rep = args.gear_synth_replaces
        if _rep == "auto":
            _rep = "repeat" if "webshop" in args.dataset else "focus"
        cfg.setdefault("embodied", {}).setdefault("gear", {})[_rep] = False
        print(f"[gear-synth] cache={args.gear_synth} {gear_cache.stats()} "
              f"| hand-written {_rep} guard disable")
    if args.online_synth:
        if args.gear_synth:
            raise SystemExit("--online_synth vs --gear_synth: is in,"
                             "is synthesized cache")
        _rep = args.gear_synth_replaces
        if _rep == "auto":
            _rep = "repeat" if "webshop" in args.dataset else "focus"
        cfg.setdefault("embodied", {}).setdefault("gear", {})[_rep] = False
        print(f"[online-synth] in enable (trigger={args.online_trigger_fails} failed / x,"
              f"family={args.online_family or ' task_type'})| hand-written {_rep} guard disable")
    run_dir = os.path.join(ROOT, "logs", "runs", args.run_id)
    os.makedirs(os.path.join(run_dir, "traj"), exist_ok=True)
    results_path = os.path.join(run_dir, "results.jsonl")
    cost_path = os.path.join(run_dir, "cost.jsonl")

    tasks = load_tasks(args.dataset)
    if args.limit:
        tasks = tasks[: args.limit]
    done = load_done(results_path)
    todo = [t for t in tasks if t["id"] not in done]
    print(f"[{args.run_id}] variant={args.variant} {len(tasks)} episodes, "
          f"{len(done)} done, {len(todo)} to run")

    tracked = TrackedLLM(build_llm_from_cfg(cfg), cost_path, run_id=args.run_id)
    tracked.set_node_params(node_params_from_cfg(cfg))

    online = None
    if args.online_synth:
        from metaact.gear.online import OnlineGearEvolver  # noqa: E402
        ds_name = ("webshop" if "webshop" in args.dataset else
                   "textcraft" if "textcraft" in args.dataset else
                   "alfworld" if "alfworld" in args.dataset else "sciworld")
        online = OnlineGearEvolver(
            run_dir, ds_name, family=args.online_family, llm=tracked, cfg=cfg,
            trigger_fails=args.online_trigger_fails,
            max_attempts_per_type=args.online_max_attempts)
        print(f"[online-synth]: {online.n_accepted()} constraints"
              f"(run {os.path.relpath(online.cache_path, ROOT)} read)")

    use_memory = args.variant == "full" and not args.no_memory
    cache = RoleCache(os.path.join(run_dir, "role_cache.jsonl")) if use_memory else None
    lessons_path = os.path.join(run_dir, "lessons.jsonl")
    lessons = load_lessons(lessons_path) if use_memory else {}

    type_fails: dict = {}
    for l in (open(results_path, encoding="utf-8") if os.path.exists(results_path) else []):
        r = json.loads(l)
        if not r.get("success"):
            type_fails[r.get("task_type", "")] = type_fails.get(r.get("task_type", ""), 0) + 1

    for i, task in enumerate(todo):
        env = make_env(task, cfg)
        tracked.set_context(episode=task["id"], step=None, node=None)
        tt = str(task.get("task_type", ""))
        if _fewshot_by_type:
            task["fewshot"] = _fewshot_by_type.get(tt, "")
        if args.variant == "full":
            cfg.setdefault("role_gen", {})["enabled_embodied"] = (
                not args.no_rolegen and type_fails.get(tt, 0) >= 1)
            cfg.setdefault("embodied", {})["curated_helpers"] = True
            cfg.setdefault("embodied", {})["topology_gating"] = not args.no_topology
        active_lessons = lessons.get(tt, []) if use_memory else []
        if active_lessons:
            task = dict(task)
            task["lessons"] = " ".join(f"({j+1}) {l['lesson']}" for j, l in enumerate(active_lessons))
        role_lib = None
        if cache is not None:
            ov = {**cache.overrides_for(tt), **cache.helpers_for(tt)}
            if ov:
                role_lib = {**BUILTIN_ROLES, **ov}
        program = build_task_graph(task, cfg, role_library=role_lib, llm=tracked)
        program.llm = tracked
        evolve_hook = None
        if args.variant == "full" and not args.no_evolve:
            from metaact.feedback.env_evolve import build_env_evolver_hook
            evolve_hook = build_env_evolver_hook(program, cfg, tracked)
        node_trace = os.path.join(run_dir, "traj", task["id"].replace("/", "_") + ".nodes.jsonl")
        gear_spec = None
        if gear_cache is not None:
            ds = str(task.get("dataset", "")).lower()
            replaces = args.gear_synth_replaces
            if replaces == "auto":
                replaces = "repeat" if ds in {"webshop", "textcraft", "tc"} else "focus"
            cfg.setdefault("embodied", {}).setdefault("gear", {})["synth_replaces"] = replaces
            gear_spec = gear_cache.spec_for(ds, tt)
            if gear_spec is None and ds in {"textcraft", "tc", "alfworld"}:
                gear_spec = gear_cache.spec_for(ds, ds)
            if gear_spec is None:
                print(f"[gear-synth] {tt}: no verified spec(episodes not)")
        if online is not None:
            gear_spec = online.spec_for(tt)
            cfg.setdefault("embodied", {}).setdefault("gear", {})["synth_replaces"] = (
                "repeat" if str(task.get("dataset", "")).lower() in
                {"webshop", "textcraft", "tc"} else "focus")
            print(f"    [online-synth] {tt}: "
                  + ("in %d constraints" % len(gear_spec.get("constraints", []))
                     if gear_spec else "no (episodes run)"))
        runner = EpisodeRunner(program, env, cfg, tracked_llm=tracked, evolve_hook=evolve_hook,
                               node_trace_path=node_trace, gear_spec=gear_spec)
        try:
            out = runner.run_episode(task)
        except Exception as e:
            print(f"  !! {task['id']} failed: {type(e).__name__}: {e}")
            env.close()
            continue
        env.close()
        if cache is not None and out["success"]:
            n_evolved = cache.solidify_evolved(program, tt)
            n_helpers = cache.solidify_helpers(program, tt)
            if n_evolved or n_helpers:
                print(f"    [memory] solidified evolved={n_evolved} helpers={n_helpers} for {tt}")
        usage = tracked.episode_usage(task["id"])
        row = {
            "id": task["id"],
            "task_type": task.get("task_type", ""),
            "success": out["success"],
            "steps": out["steps"],
            "turns": out["steps"],
            "invalid_actions": out["invalid_actions"],
            "env_timeouts": int(getattr(env, "timeouts", 0) or 0),
            "grounding_fixes": out["grounding_fixes"],
            "retries_used": out["retries_used"],
            "latency_s": out["latency_s"],
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
        }
        env_score = getattr(env, "score", None)
        if env_score is not None:
            row["score"] = round(float(env_score), 1)
        if not out["success"]:
            type_fails[tt] = type_fails.get(tt, 0) + 1
        if gear_cache is not None and gear_spec is not None:
            gear_cache.record_use(str(task.get("dataset", "")).lower(), tt, out["success"])
        if use_memory:
            for l in active_lessons:
                l["uses"] = l.get("uses", 0) + 1
                l["wins"] = l.get("wins", 0) + int(bool(out["success"]))
            if not args.freeze_lessons:
                lessons[tt] = [l for l in lessons.get(tt, [])
                               if l.get("uses", 0) < LESSON_MIN_USES
                               or l.get("wins", 0) / max(l.get("uses", 1), 1) >= LESSON_MIN_WINRATE]
                if not out["success"] and len(lessons.get(tt, [])) < LESSON_MAX_PER_TYPE:
                    tracked.set_context(episode=task["id"], step=None, node=None)
                    new_lesson = distill_lesson(tracked, task, out)
                    if new_lesson and all(new_lesson != l["lesson"] for l in lessons.get(tt, [])):
                        lessons.setdefault(tt, []).append(
                            {"task_type": tt, "lesson": new_lesson, "uses": 0, "wins": 0})
                        print(f"    [lesson] + {tt}: {new_lesson[:100]}")
            save_lessons(lessons_path, lessons)
        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        traj_file = os.path.join(run_dir, "traj", task["id"].replace("/", "_") + ".txt")
        with open(traj_file, "w", encoding="utf-8") as f:
            f.write(f"GOAL: {out['goal']}\nSUCCESS: {out['success']}\n"
                    f"PLAN: {out['plan_final']}\nMEMORY: {out['memory_final']}\n\n")
            for act, obs in out["trajectory"]:
                f.write(f"> {act}\n{obs}\n")
        mark = "+" if out["success"] else "-"
        print(f"  [{len(done)+i+1}/{len(tasks)}] {mark} {task['id']} steps={out['steps']} "
              f"invalid={out['invalid_actions']} fixes={out['grounding_fixes']} "
              f"tok={usage['total_tokens']}")
        if online is not None:
            tracked.set_context(episode=task["id"], step=None, node="gear_synth_online")
            online.observe(task["id"], tt, bool(out["success"]), row.get("score"),
                           node_trace, len(done) + i + 1)
            tracked.set_context(episode=None, step=None, node=None)

    summary = summarize(results_path, cost_path)
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
