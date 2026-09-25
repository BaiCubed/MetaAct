from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import yaml  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env")

from metaact.baselines.ontoguard import (  # noqa: E402
    COMPLETION_PROMPT, PHI_ACTION_PROMPT, PHI_RULES, PHI_STATE_PROMPT, Belief, norm,
    parse_json, proto_of)

ART = os.environ.get("METAACT_ARTIFACTS", os.path.join(ROOT, "artifacts", "baselines"))
K_WIN = 5
DELTA = 0.8 / K_WIN
FF_MIN_TYPES = 3
FF_EARLY_IDX = 3
FF_EARLY_FRAC = 0.5
PRE_MIN_OCC = 2

TRAIN = {
    "sw": "data/datasets/sciworld_train30.jsonl",
    "alf": "data/datasets/alfworld_seen.jsonl",
    "tc": "data/datasets/textcraft_train60.jsonl",
    "ws": "data/datasets/webshop_dev20.jsonl",
}


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def demos_sw(tasks):
    from metaact.envs.sciworld_env import SciWorldEnv
    env = SciWorldEnv({"env": {"max_steps": 1000}})
    out = []
    for t in tasks:
        obs0, info = env.reset(t)
        be = env._env
        be.load(t["task_name"], int(t.get("variation", 0)), simplificationStr=env.simplification,
                generateGoldPath=True)
        o_, _ = be.reset()
        obs0 = f"{env._clean(o_)}\n\nYour task is to: {info['goal']}"
        gold = be.get_gold_action_sequence()
        steps, won = [], False
        for a in gold:
            o, _, done, si = env.step(a)
            steps.append((a, o))
            won = won or si.get("won", False)
            if done:
                break
        out.append({"id": t["id"], "task_type": t["task_type"], "goal": info["goal"], "obs0": obs0,
                    "steps": steps, "won": bool(won), "score": env.score})
        print(f"  sw demo {t['id']} won={won} steps={len(steps)} score={env.score}", flush=True)
    return out


def demos_alf(tasks):
    import textworld
    import textworld.gym as tw_gym
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredExpert, AlfredExpertType
    from metaact.envs.alfworld_env import _clean_obs
    out = []
    for t in tasks:
        print(f"  alf demo {t['id']}", flush=True)
        infos_req = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile", "expert_plan"])
        env_id = tw_gym.register_game(t["game_file"], infos_req, max_episode_steps=60,
                                      wrappers=[AlfredDemangler(), AlfredExpert(AlfredExpertType.HANDCODED)])
        env = tw_gym.make(env_id)
        obs, infos = env.reset()
        obs0 = _clean_obs(obs)
        steps, won = [], False
        for _ in range(60):
            plan = infos.get("extra.expert_plan") or []
            if not plan:
                break
            a = plan[0]
            obs, _, done, infos = env.step(a)
            steps.append((a, _clean_obs(obs)))
            won = bool(infos.get("won", False))
            if done or won:
                break
        env.close()
        import gc, glob, shutil, tempfile
        gc.collect()
        if os.environ.get("OG_PRIVATE_TMP") == "1":
            for dd in glob.glob(os.path.join(tempfile.gettempdir(), "tmp*")):
                if os.path.isdir(dd) and os.path.exists(os.path.join(dd, "libdownward.so")):
                    shutil.rmtree(dd, ignore_errors=True)
        m = re.search(r"Your task is to:\s*(.+)", obs0)
        out.append({"id": t["id"], "task_type": t["task_type"], "goal": m.group(1).strip() if m else "",
                    "obs0": obs0, "steps": steps, "won": won})
    return out


def demos_tc(tasks):
    from metaact.envs.textcraft_env import TextCraftEnv
    from textcraft.utils import item_id_to_str
    env = TextCraftEnv({"env": {"max_steps": 1000}})
    out = []
    for t in tasks:
        obs0, info = env.reset(t)
        be = env._env
        tree = be.crafting_tree
        listed = []
        for line in obs0.split("\n"):
            m = re.match(r"craft (\d+) (.+?) using (.+)$", line.strip())
            if m:
                ings = []
                for part in m.group(3).split(","):
                    mm = re.match(r"\s*(\d+) (.+)", part)
                    ings.append((int(mm.group(1)), mm.group(2).strip()))
                listed.append((int(m.group(1)), m.group(2).strip(), ings))
        steps = []

        def step(a):
            o, _, done, si = env.step(a)
            steps.append((a, o))
            return o

        def iid(name):
            return "minecraft:" + name.replace(" ", "_")

        def concrete(name):
            if not tree.is_tag(iid(name)):
                return name
            cands = [item_id_to_str(x) for x in tree.get_items_with_tags(iid(name))]
            outs = {r[1] for r in listed}
            for c in cands:
                if c in outs:
                    return c
            for c in cands:
                if tree.is_valid_item(iid(c)) and not tree.is_craftable(iid(c)):
                    return c
            return cands[0] if cands else name

        def obtain(name, cnt, depth=0, path=()):
            if depth > 12 or len(steps) > 150:
                return
            have = be.inventory.get(iid(name), 0)
            if have >= cnt:
                return
            need = cnt - have
            rec = [r for r in listed if r[1] == name
                   and not any(concrete(i) in path or concrete(i) == name for _, i in r[2])]
            if rec:
                n_out, _, ings = rec[0]
                times = math.ceil(need / n_out)
                conc = [(k, concrete(i)) for k, i in ings]
                for k, i in conc:
                    obtain(i, k * times, depth + 1, path + (name,))
                cmd = f"craft {n_out} {name} using " + ", ".join(f"{k} {i}" for k, i in conc)
                for _ in range(times):
                    step(cmd)
            else:
                step(f"get {need} {name}")

        goal_name = item_id_to_str(be.goal)
        obtain(goal_name, 1)
        won = bool(env._won)
        out.append({"id": t["id"], "task_type": t["task_type"], "goal": f"craft {goal_name}",
                    "obs0": obs0, "steps": steps, "won": won})
        print(f"  tc demo {t['id']} won={won} steps={len(steps)}", flush=True)
    return out


def tc_extra_tasks(spec):
    from metaact.envs.textcraft_env import TextCraftEnv
    lo, hi = (int(x) for x in spec.split("-"))
    test = load_jsonl(os.path.join(ROOT, "data/datasets/textcraft_test60.jsonl"))
    test_targets = {t["target"] for t in test}
    have = {t["seed"] for t in load_jsonl(os.path.join(ROOT, TRAIN["tc"]))} | {t["seed"] for t in test}
    be = TextCraftEnv({})._backend()
    from textcraft.utils import item_id_to_str
    item_depth_list = sorted(list(be.crafting_tree.item_recipes_min_depth(2)), key=lambda x: -x[1])
    out = []
    for sd in range(lo, hi + 1):
        if sd in have:
            continue
        goal, depth = item_depth_list[sd % len(item_depth_list)]
        target = item_id_to_str(goal)
        if target in test_targets:
            continue
        out.append({"id": f"textcraft/extra/{target.replace(' ', '-')}/{sd}", "dataset": "textcraft",
                    "task_type": target.split(" ")[-1], "target": target, "depth": depth, "seed": sd, "goal": ""})
    print(f"  tc extra seeds {spec}: +{len(out)} tasks (test-target collisions removed)", flush=True)
    return out


def demos_ws(n=20, seed=0):
    import zipfile
    zp = os.path.join(os.environ.get("WEBSHOP_ROOT", ""), "baseline_models", "data", "il_trajs_finalized_images.zip")
    excl = set()
    for run in ("ws_react_test100", "skillrl_ws_collect", "ws_act_test100"):
        d = os.path.join(ROOT, "logs", "runs", run, "traj")
        if os.path.isdir(d):
            for f in os.listdir(d):
                g = open(os.path.join(d, f), encoding="utf-8").readline()
                excl.add(norm(g.replace("GOAL:", "").replace("Instruction:", "")))
    rows = []
    with zipfile.ZipFile(zp) as z:
        with z.open("il_trajs_finalized_images.jsonl") as f:
            for line in f:
                j = json.loads(line)
                st0 = j["states"][0]
                m = re.search(r"Instruction:\s*\n?(.*?)\n", st0)
                ins = m.group(1).strip() if m else ""
                if not ins or norm(ins) in excl:
                    continue
                rows.append((ins, j))
    rng = random.Random(seed)
    rng.shuffle(rows)

    def conv(s):
        s = re.sub(r"\[button\]\s*(.*?)\s*\[button_\]", r"\1", s)
        s = s.replace("Amazon Shopping Game\n", "")
        parts = [p.strip() for p in s.split("\n") if p.strip()]
        return " [SEP] ".join(parts)

    out = []
    for ins, j in rows[:n]:
        acts, states = j["actions"], j["states"]
        steps = [(a, conv(states[i + 1]) if i + 1 < len(states) else "") for i, a in enumerate(acts)]
        out.append({"id": f"ws_human/{len(out)}", "task_type": "webshop",
                    "goal": ins, "obs0": conv(states[0]), "steps": steps, "won": True})
    return out, len(excl)


class MockLLM:

    def chat(self, messages, **kw):
        p = messages[-1]["content"]
        if "Actions:\n" in p:
            acts = re.findall(r"^\d+\. (.*)$", p.split("Actions:\n", 1)[1], re.M)
            return {"text": json.dumps([{"verb": a.split(" ")[0], "args": a.split(" ")[1:3]} for a in acts])}
        if "Observations:\n" in p:
            obs = re.findall(r"^### O\d+\n", p, re.M)
            return {"text": json.dumps([{"entities": ["thing"], "properties": [], "relations": [], "states": []}
                                        for _ in obs])}
        if "Entities:" in p:
            ents = json.loads(p.split("Entities:", 1)[1].split("\n")[0])
            return {"text": json.dumps({e: {"triplets": [], "verbs": ["look"]} for e in ents})}
        return {"text": "{}"}


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield i, xs[i:i + n]


def parse_demo(llm, d, obs_cap=1500, chunk=8):
    task = d["goal"]
    acts = [a for a, _ in d["steps"]]
    obs = [d["obs0"]] + [o for _, o in d["steps"]]
    act_parsed = []
    for _, ch in chunks(acts, 20):
        prompt = PHI_ACTION_PROMPT.format(rules=PHI_RULES, task=task,
                                          actions="\n".join(f"{i+1}. {a}" for i, a in enumerate(ch)))
        res = None
        for _ in range(3):
            r = llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=2500,
                         thinking=False, tag="ontoguard_phi_action")
            try:
                res = parse_json(r["text"])
                if isinstance(res, list) and len(res) == len(ch):
                    break
            except Exception:
                pass
            res = None
        if res is None:
            res = [{"verb": a.split(" ")[0], "args": []} for a in ch]
        act_parsed += res
    st_parsed = []
    for _, ch in chunks(obs, chunk):
        prompt = PHI_STATE_PROMPT.format(rules=PHI_RULES, task=task, observations="\n".join(
            f"### O{i+1}\n{o[:obs_cap]}" for i, o in enumerate(ch)))
        res = None
        for _ in range(3):
            r = llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=6000,
                         thinking=False, tag="ontoguard_phi_state")
            try:
                res = parse_json(r["text"])
                if isinstance(res, list) and len(res) == len(ch):
                    break
            except Exception:
                pass
            res = None
        if res is None:
            res = [{} for _ in ch]
        st_parsed += res
    return {"id": d["id"], "task_type": d["task_type"], "won": d.get("won"),
            "actions": [{"verb": norm(x.get("verb", "")),
                         "args": [norm(a) for a in (x.get("args") or []) if norm(a)]} for x in act_parsed],
            "states": st_parsed}


def mine_behavioral(parsed):
    by_type = collections.defaultdict(list)
    for p in parsed:
        by_type[p["task_type"]].append([proto_of(a["verb"], a["args"]) for a in p["actions"]])
    g_beh, strengths = {}, {}
    for tt, seqs in by_type.items():
        num = collections.defaultdict(lambda: collections.Counter())
        den = collections.Counter()
        for s in seqs:
            for t, alpha in enumerate(s):
                w = s[max(0, t - K_WIN):t]
                den[alpha] += len(w)
                for b in w:
                    num[alpha][b] += 1
        cand = []
        n_occ = collections.Counter(a for s in seqs for a in s)
        for alpha, cnt in num.items():
            if den[alpha] == 0 or n_occ[alpha] < PRE_MIN_OCC:
                continue
            for beta, c in cnt.items():
                if beta == alpha:
                    continue
                pr = c / den[alpha]
                if pr > DELTA:
                    cand.append((pr, beta, alpha))
        cand.sort(key=lambda x: -x[0])
        edges = collections.defaultdict(list)

        def reach(src, dst):
            stack, seen = [src], set()
            while stack:
                u = stack.pop()
                if u == dst:
                    return True
                if u in seen:
                    continue
                seen.add(u)
                stack.extend(v for v, pres in edges.items() if u in pres)
            return False

        for pr, beta, alpha in cand:
            if reach(alpha, beta):
                continue
            edges[alpha].append(beta)
            strengths[f"{tt}::{beta}->{alpha}"] = round(pr, 3)
        g_beh[tt] = dict(edges)
    # Free-Flow Actions
    occ_types = collections.defaultdict(set)
    occ_pos = collections.defaultdict(list)
    n_types = len(by_type)
    for p in parsed:
        for t, a in enumerate(p["actions"]):
            pr = proto_of(a["verb"], a["args"])
            occ_types[pr].add(p["task_type"] if n_types > 1 else p["id"])
            occ_pos[pr].append(t)
    free = sorted(pr for pr, ts in occ_types.items()
                  if len(ts) >= FF_MIN_TYPES
                  and sum(1 for x in occ_pos[pr] if x < FF_EARLY_IDX) / len(occ_pos[pr]) >= FF_EARLY_FRAC)
    return g_beh, strengths, free


def induce_env(parsed):
    aff = collections.defaultdict(set)
    pre_occ = collections.defaultdict(list)
    life = collections.defaultdict(set)
    life_n = collections.Counter()
    effects = collections.defaultdict(collections.Counter)
    entities_seen = set()
    for p in parsed:
        b = Belief()
        states = p["states"]
        if states:
            b.update(states[0])
        for t, a in enumerate(p["actions"]):
            v, args = a["verb"], a["args"]
            for i, c in enumerate(args):
                aff[c].add(v)                                           # E1
                pre_occ[f"{v}|{i}"].append(b.features(c))
                s = b.lifecycle(c)
                if s:
                    life[f"{v}|{i}|{c}"].add(s)                         # E3
                    life_n[f"{v}|{i}|{c}"] += 1
            before = set(b.entities)
            before_st = dict(b.states)
            if t + 1 < len(states):
                b.update(states[t + 1])
            for e in b.entities - before:
                effects[v][f"appears:{e}"] += 1
            for e, s in b.states.items():
                if before_st.get(e) != s:
                    effects[v][f"state:{e}->{s}"] += 1
        entities_seen |= b.entities
    pre = {}
    for k, occs in pre_occ.items():
        if len(occs) >= PRE_MIN_OCC:
            inter = set.intersection(*occs) if occs else set()
            if inter:
                pre[k] = sorted(inter)
    life_out = {k: sorted(v) for k, v in life.items() if life_n[k] >= PRE_MIN_OCC}
    object_verbs = sorted({v for vs in aff.values() for v in vs})
    return ({k: sorted(v) for k, v in aff.items()}, pre, life_out, object_verbs,
            sorted(entities_seen), {v: dict(c.most_common(10)) for v, c in effects.items()})


def complete(llm, entities, object_verbs, batch=40):
    out = {}
    for _, ch in chunks(entities, batch):
        prompt = COMPLETION_PROMPT.format(verbs=json.dumps(object_verbs), entities=json.dumps(ch))
        r = llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=6000,
                     thinking=False, tag="ontoguard_completion")
        try:
            d = parse_json(r["text"])
            for e, v in (d or {}).items():
                out[norm(e)] = {"triplets": v.get("triplets", []),
                                "verbs": sorted({norm(x) for x in (v.get("verbs") or [])})}
        except Exception:
            pass
    return out


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=sorted(TRAIN))
    ap.add_argument("--stage", required=True, choices=["demos", "parse", "kb"])
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "alfworld_relay.yaml"))
    ap.add_argument("--mock_llm", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--train_file", default="", help='See README (--train_file)')
    ap.add_argument("--ws_n", type=int, default=100, help='See README (--ws_n)')
    ap.add_argument("--tc_extra_seeds", default="", help='See README (--tc_extra_seeds)')
    ap.add_argument("--allow_partial", action="store_true", help='See README (--allow_partial)')
    ap.add_argument("--shard", default="", help="Shard 'i/n' (0-based) for parallel runs; shards sharing a run_id append to the same results/cost files")
    args = ap.parse_args()
    os.makedirs(ART, exist_ok=True)
    suf = "_MOCK" if args.mock_llm else ""
    f_demo = f"{ART}/ontoguard_{args.bench}_demos.jsonl"
    f_parse = f"{ART}/ontoguard_{args.bench}_parsed{suf}.jsonl"
    f_kb = f"{ART}/ontoguard_{args.bench}_kb{suf}.json"

    if args.stage == "demos":
        if args.bench == "ws":
            demos, n_excl = demos_ws(n=args.ws_n)
            print(f"[ws] excluded instructions = {n_excl}")
        else:
            tasks = load_jsonl(args.train_file or os.path.join(ROOT, TRAIN[args.bench]))
            if args.bench == "tc" and args.tc_extra_seeds:
                tasks = tasks + tc_extra_tasks(args.tc_extra_seeds)
            if args.limit:
                tasks = tasks[: args.limit]
            if args.shard:
                si, sn = (int(x) for x in args.shard.split("/"))
                tasks = tasks[si::sn]
                f_demo = f_demo.replace(".jsonl", f"_shard{si}.jsonl")
            demos = {"sw": demos_sw, "alf": demos_alf, "tc": demos_tc}[args.bench](tasks)
        n_won = sum(1 for d in demos if d.get("won"))
        demos_ok = [d for d in demos if d.get("won")]
        with open(f_demo, "w", encoding="utf-8") as f:
            for d in demos_ok:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        lens = [len(d["steps"]) for d in demos_ok]
        print(f"[{args.bench}] demos={len(demos)} won={n_won} kept={len(demos_ok)} "
              f"steps mean={sum(lens)/max(1,len(lens)):.1f} max={max(lens) if lens else 0} -> {f_demo}")
        return

    if args.mock_llm:
        llm = MockLLM()
    else:
        from metaact.utils.cost_log import TrackedLLM
        from metaact.utils.llm import build_llm_from_cfg
        cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
        cdir = os.path.join(ROOT, "logs", "runs", f"ontoguard_{args.bench}_build")
        os.makedirs(cdir, exist_ok=True)
        llm = TrackedLLM(build_llm_from_cfg(cfg), os.path.join(cdir, "cost.jsonl"),
                         run_id=f"ontoguard_{args.bench}_build")

    if args.stage == "parse":
        demos = load_jsonl(f_demo)
        if args.limit:
            demos = demos[: args.limit]
        if args.shard:
            si, sn = (int(x) for x in args.shard.split("/"))
            demos = demos[si::sn]
            f_parse = f_parse.replace(".jsonl", f"_shard{si}.jsonl")
        done = {json.loads(l)["id"] for l in open(f_parse)} if os.path.exists(f_parse) else set()
        for d in demos:
            if d["id"] in done:
                continue
            if hasattr(llm, "set_context"):
                llm.set_context(episode=d["id"])
            p = parse_demo(llm, d)
            with open(f_parse, "a", encoding="utf-8") as f:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
            print(f"  parsed {d['id']} steps={len(d['steps'])}")
        return

    import glob
    shard_files = sorted(glob.glob(f_parse.replace(".jsonl", "_shard*.jsonl")))
    if shard_files:
        merged, seen = [], set()
        for fp in ([f_parse] if os.path.exists(f_parse) else []) + shard_files:
            for row in load_jsonl(fp):
                if row["id"] not in seen:
                    seen.add(row["id"]); merged.append(row)
        with open(f_parse, "w", encoding="utf-8") as f:
            for row in merged:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{args.bench}] merged {len(shard_files)} parse shards -> {len(merged)} rows -> {f_parse}")
    parsed = load_jsonl(f_parse)
    n_demo = sum(1 for _ in open(f_demo, encoding="utf-8"))
    if len(parsed) < n_demo and not args.allow_partial:
        raise SystemExit(f"ABORT kb: parsed {len(parsed)} < demos {n_demo}(score shard run? --allow_partial)")
    g_beh, strengths, free = mine_behavioral(parsed)
    aff, pre, life, object_verbs, ents, effects = induce_env(parsed)
    lacking = [e for e in ents if e not in aff]
    if hasattr(llm, "set_context"):
        llm.set_context(episode="completion")
    comp = complete(llm, lacking, object_verbs)
    for e, v in comp.items():
        if e not in aff and v["verbs"]:
            aff[e] = v["verbs"]
    kb = {"bench": args.bench, "K": K_WIN, "delta": DELTA, "n_demos": len(parsed),
          "g_beh": g_beh, "edge_strength": strengths, "free_flow": free,
          "e1_affordance": aff, "object_verbs": object_verbs, "e2_preconditions": pre,
          "e3_lifecycle": life, "effects": effects, "completion": comp,
          "n_entities_completed": len(comp)}
    json.dump(kb, open(f_kb, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n_edges = sum(len(v) for g in g_beh.values() for v in g.values())
    print(f"[{args.bench}] kb: types={len(g_beh)} edges={n_edges} free_flow={len(free)} "
          f"aff_classes={len(aff)} pre={len(pre)} life={len(life)} completed={len(comp)} -> {f_kb}")


if __name__ == "__main__":
    main()
