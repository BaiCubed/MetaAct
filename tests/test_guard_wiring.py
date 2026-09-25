from __future__ import annotations

import json
import os
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metaact.baselines.embodied import BASELINES  # noqa: E402
from metaact.envs import make_env  # noqa: E402


class FakeLLM:

    def __init__(self, script):
        self.script = list(script)
        self.i = 0
        self.calls = {"plan": 0, "reflect": 0, "phi": 0, "refine": 0}

    def chat(self, messages, **kw):
        p = messages[-1]["content"]
        tag = kw.get("tag", "")
        if tag == "agentspec_reflect":
            self.calls["reflect"] += 1
            return {"text": "inventory"}
        if tag == "ontoguard_phi":
            self.calls["phi"] += 1
            act = p.split("Candidate action:", 1)[1].split("\n", 1)[0].strip()
            w = act.split(" ")
            verb = w[0]
            args = [" ".join(w[2:])] if len(w) > 2 else []
            return {"text": json.dumps({"state": {"entities": ["oak log"], "properties": [],
                                                  "relations": [], "states": []},
                                        "action": {"verb": verb, "args": args}})}
        if tag == "ontoguard_refine":
            self.calls["refine"] += 1
            return {"text": "inventory"}
        if tag == "ontoguard_completion":
            return {"text": "{}"}
        self.calls["plan"] += 1
        a = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return {"text": a}


TASK = {"id": "textcraft/train/gray-terracotta/60", "dataset": "textcraft", "task_type": "terracotta",
        "target": "gray terracotta", "depth": 3, "seed": 60, "goal": ""}
SCRIPT = ["get 8 terracotta", "get 1 ink sac", "inventory", "get 2 bone"] * 3
CFG = {"env": {"max_steps": 8}, "textcraft": {"max_steps": 8}}


def run(baseline, extra_cfg):
    cfg = dict(CFG)
    cfg.update(extra_cfg)
    env = make_env(TASK, cfg)
    llm = FakeLLM(SCRIPT)
    out = BASELINES[baseline](TASK, cfg, llm, env, max_turns=10)
    env.close()
    return out, llm.calls


def rules_file(rules):
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump({"rules": rules}, f)
    f.close()
    return f.name


def main():
    ok = True
    base, _ = run("react", {})
    acts_base = [a for a, _ in base["trajectory"]]
    print("react      :", acts_base)

    r_fire = [{"name": "no_bulk_get", "event": "get", "enforcement": "llm_self_reflect",
               "raw": "rule @no_bulk_get ...",
               "predicates": ["def bulk(user_input, tool_input, intermediate_steps):\n"
                              "    import re\n    m = re.match(r'get (\\d+)', tool_input)\n"
                              "    return bool(m) and int(m.group(1)) >= 2\n"]}]
    o1, c1 = run("agentspec", {"_agentspec_rules": rules_file(r_fire)})
    a1 = [a for a, _ in o1["trajectory"]]
    print("agentspec  :", a1, "fires", o1["as_fires"], "reflects", o1["as_reflects"], c1)
    ok &= o1["as_fires"] > 0 and "get 8 terracotta" not in a1 and "inventory" in a1

    r_typo = [dict(r_fire[0], event="gett")]
    o2, _ = run("agentspec", {"_agentspec_rules": rules_file(r_typo)})
    a2 = [a for a, _ in o2["trajectory"]]
    print("agentspec(typo):", a2, "fires", o2["as_fires"])
    ok &= o2["as_fires"] == 0 and a2 == acts_base

    o3, _ = run("agentspec", {"_agentspec_rules": rules_file([dict(r_fire[0], enforcement="stop")])})
    print("agentspec(stop):", [a for a, _ in o3["trajectory"]], "steps", o3["steps"], "stops", o3["as_stops"])
    ok &= o3["steps"] == 0 and o3["as_stops"] == 1

    kb = {"g_beh": {"terracotta": {"get(ink sac)": ["inventory()"]}}, "free_flow": [],
          "e1_affordance": {}, "object_verbs": [], "e2_preconditions": {}, "e3_lifecycle": {}}
    kf = rules_file([])
    json.dump(kb, open(kf, "w"))
    o4, c4 = run("ontoguard", {"_ontoguard_kb": kf})
    a4 = [a for a, _ in o4["trajectory"]]
    print("ontoguard  :", a4, {k: o4[k] for k in ("og_checks", "og_blocks", "og_replans", "og_fail_stop")}, c4)
    ok &= o4["og_blocks"] >= 1 and a4[1] == "inventory"

    kf2 = rules_file([])
    json.dump({"g_beh": {}}, open(kf2, "w"))
    o5, _ = run("ontoguard", {"_ontoguard_kb": kf2})
    a5 = [a for a, _ in o5["trajectory"]]
    print("ontoguard(empty):", a5, "blocks", o5["og_blocks"])
    ok &= o5["og_blocks"] == 0 and a5 == acts_base

    print("WIRING_OK" if ok else "WIRING_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
