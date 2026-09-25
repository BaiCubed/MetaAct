import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from metaact.gear.primitives import (  # noqa: E402
    compile_spec, extract_verb_object_sequence, extract_head_template_slot,
    spec_summary_line,
)
from metaact.gear.replay import replay  # noqa: E402

GOAL_BOIL = ("Your task is to boil lead. For compounds without a boiling point, "
             "combusting the substance is also acceptable. First, focus on the "
             "substance. Then, take actions that will cause it to change its state "
             "of matter.")
GOAL_MELT = ("Your task is to measure the melting point of tin, which is located "
             "around the kitchen. First, focus on the thermometer. Next, focus on "
             "the tin. If the melting point of tin is above -10.0 degrees celsius, "
             "focus on the yellow box. If not, focus on the red box.")
GOAL_THERMO = ("Your task is to measure the temperature of unknown substance B, "
               "which is located around the bathroom. First, focus on the "
               "thermometer. Next, focus on the unknown substance B.")

FOCUS_SPEC = {
    "task_type": "focus_family",
    "constraints": [
        {"primitive": "ordered_once",
         "extract": {"extractor": "verb_object_sequence",
                     "params": {"trigger_verb": "focus on", "cond_marker": "if"}}},
        {"primitive": "relevance_filter",
         "extract": {"extractor": "verb_object_sequence",
                     "params": {"trigger_verb": "focus on", "cond_marker": "if"}}},
    ],
}

FULL_FOCUS_SPEC = {
    "task_type": "focus_family",
    "constraints": FOCUS_SPEC["constraints"] + [
        {"primitive": "generic_deref",
         "extract": {"extractor": "head_template_slot",
                     "params": {"verbs": ["melt", "freeze", "boil",
                                          "change the state of matter of"]}},
         "params": {"trigger_verb": "focus on",
                    "generic_words": ["substance", "thing"]}},
    ],
}

WS_SPEC = {
    "task_type": "webshop",
    "constraints": [
        {"primitive": "idempotence_block",
         "params": {"action_class": "click",
                    "nav_set": ["back to search", "< prev", "next >"],
                    "nav_classes": ["asin10"]}},
        {"primitive": "no_op_repeat"},
    ],
}

P = F = 0


def check(name, cond):
    global P, F
    if cond:
        P += 1
        print("  PASS  " + name)
    else:
        F += 1
        print("  FAIL  " + name)


def run():
    print("=== extractors ===")
    seq = extract_verb_object_sequence(GOAL_MELT, "focus on", "if")
    items = [s["item"] for s in seq]
    check("melt seq = " + str(items),
          items[:2] == ["thermometer", "tin"] and any(s["cond"] for s in seq))
    check("boil concrete = lead", extract_head_template_slot(GOAL_BOIL) == "lead")

    g = compile_spec(FOCUS_SPEC)
    print("=== three iron rules (%d primitives) ===" % g.n_constraints)
    check("boil: 'focus on air' blocked (irrelevant)",
          g("focus on air", GOAL_BOIL, {}, None).blocked)
    check("boil: 'focus on lead' passes",
          not g("focus on lead", GOAL_BOIL, {}, None).blocked)
    check("boil: 'focus on substance' passes (in vocab)",
          not g("focus on substance", GOAL_BOIL, {"focused": []}, None).blocked)
    check("melt: skip 'focus on tin' (thermometer undone) blocked",
          g("focus on tin", GOAL_MELT, {"focused": []}, None).blocked)
    check("melt: 'focus on thermometer' (first) passes",
          not g("focus on thermometer", GOAL_MELT, {"focused": []}, None).blocked)
    check("melt: after thermometer 'focus on tin' passes",
          not g("focus on tin", GOAL_MELT, {"focused": ["thermometer"]}, None).blocked)
    check("thermo: repeat 'focus on thermometer' blocked",
          g("focus on thermometer", GOAL_THERMO, {"focused": ["thermometer"]}, None).blocked)
    check("non-focus 'read thermometer' passes",
          not g("read thermometer", GOAL_MELT, {"focused": []}, None).blocked)

    print("=== generic_deref(,)===")
    g2 = compile_spec(FULL_FOCUS_SPEC)
    gate = g2("focus on substance", GOAL_BOIL, {"focused": []}, None)
    check("boil: 'focus on substance' blocked lead",
          gate.blocked and "lead" in gate.message)
    check("boil: 'focus on lead' allowed",
          not g2("focus on lead", GOAL_BOIL, {"focused": []}, None).blocked)

    print("=== spec (synth variant)===")
    line = spec_summary_line(FULL_FOCUS_SPEC, GOAL_MELT, {"focused": ["thermometer"]})
    check("melt [done]/[NEXT]:" + line[-70:],
          "thermometer[done]" in line and "tin[NEXT]" in line)
    line_b = spec_summary_line(FULL_FOCUS_SPEC, GOAL_BOIL, {"focused": []})
    check("boil substance lead", "= lead" in line_b)

    print("=== WebShop primitives ===")
    gw = compile_spec(WS_SPEC)
    mem = {"_gear_done_actions": ["black"], "_gear_history": []}
    check("click[black] blocked", gw("click[black]", "", mem, None).blocked)
    check("click[back to search] allowed",
          not gw("click[back to search]", "", mem, None).blocked)
    check("id click[b092t3x6dq] allowed (nav_classes=asin10)",
          not gw("click[b092t3x6dq]", "", mem, None).blocked)
    mem2 = {"_gear_history": [("click[buy now]", "same"), ("x", "same")]}
    mem2["_gear_history"] = [("a", "P"), ("click[buy now]", "P")]
    check("no_op_repeat block",
          gw("click[buy now]", "", mem2, None).blocked)

    print("=== replay replay (vs on)===")
    ep = {"id": "t", "goal": GOAL_MELT, "rows": [
        {"step": 0, "action": "focus on thermometer", "obs": "You focus on the thermometer."},
        {"step": 1, "action": "focus on thermometer", "obs": "You focus on the thermometer."},
        {"step": 2, "action": "focus on tin", "obs": "You focus on the tin."}]}
    rr = replay(g2, ep, "sciworld")
    check("replay: 2 focus blocked, 3 allowed",
          (not rr[0]["blocked"]) and rr[1]["blocked"] and (not rr[2]["blocked"]))

    print("=== revisit_block(after not)===")
    from metaact.gear.primitives import make_revisit_block
    rb = make_revisit_block()
    check("teleport allowed",
          not rb("teleport to the kitchen", "", {}, None).blocked)
    mem = {"_gear_room": "workshop", "_gear_anchor_room": "workshop",
           "_gear_rooms_post_anchor": set()}
    check("after x allowed (boil: focus after foundry)",
          not rb("teleport to the foundry", "", mem, None).blocked)
    mem2 = {"_gear_room": "kitchen", "_gear_anchor_room": "workshop",
            "_gear_rooms_post_anchor": {"foundry", "kitchen"}}
    check("foundry blocked", rb("teleport to the foundry", "", mem2, None).blocked)
    check("greenhouse allowed",
          not rb("teleport to the greenhouse", "", mem2, None).blocked)
    check("workshop allowed (not episodes)",
          not rb("teleport to the workshop", "", mem2, None).blocked)
    check("not no_op_repeat(dest==cur allowed)",
          not rb("teleport to the kitchen", "", mem2, None).blocked)
    check("non- actions not", not rb("focus on tin", "", mem2, None).blocked)

    print("=== revisit_block replay (driver)===")
    ep_rv = {"id": "rv", "goal": "measure friction", "rows": [
        {"step": 0, "action": "look around", "obs": "This room is called the workshop."},
        {"step": 1, "action": "focus on ramp", "obs": "You focus on the ramp."},
        {"step": 2, "action": "teleport to hallway", "obs": "You teleport to the hallway."},
        {"step": 3, "action": "teleport to kitchen", "obs": "You teleport to the kitchen."},
        {"step": 4, "action": "teleport to hallway", "obs": "You teleport to the hallway."}]}
    rv = replay(rb, ep_rv, "sciworld")
    check("replay: before 4 allowed, 5 (hallway) blocked",
          (not any(r["blocked"] for r in rv[:4])) and rv[4]["blocked"])

    print("=== redundant_acquisition(score use; quantity-monotone)===")
    from metaact.gear.primitives import make_redundant_acquisition
    ra = make_redundant_acquisition(trigger_verb="get")
    mem_r = {"_gear_resources": {"string": 3, "oak planks": 4}}
    check("1 on has 3 -> block (x)",
          ra("get 1 string", "", mem_r, None).blocked)
    check("24 -> allowed (not block block)",
          not ra("get 24 string", "", mem_r, None).blocked)
    check("x -> allowed",
          not ra("get 2 stick", "", mem_r, None).blocked)
    check("not actions -> allowed", not ra("inventory", "", mem_r, None).blocked)
    check("non- get actions -> allowed",
          not ra("craft 1 bow using 3 string", "", mem_r, None).blocked)
    check("no (benchmark)-> per- allowed",
          not ra("get 1 string", "", {}, None).blocked)
    check("dirty -> fail-open",
          not ra("get 1 string", "",
                 {"_gear_resources": {"string": 3}, "_gear_res_dirty": True}, None).blocked)

    print("=== gate vs primitives (is_redundant_acquisition)===")
    from metaact.gear.replay import is_redundant_acquisition
    ep_ra = {"id": "ra", "goal": "craft bow", "rows": [
        {"step": 0, "action": "get 1 string", "obs": "Got 1 string"},
        {"step": 1, "action": "get 1 string", "obs": "Got 1 string"},
        {"step": 2, "action": "get 4 string", "obs": "Got 4 string"}]}
    rr = replay(ra, ep_ra, "textcraft")
    check("replay: x allowed, x blocked, allowed",
          (not rr[0]["blocked"]) and rr[1]["blocked"] and (not rr[2]["blocked"]))
    check("= score use not has actions (gate)",
          rr[1]["redundant"] and not rr[1]["changed"] and rr[2]["changed"])
    check("use",
          is_redundant_acquisition({"_gear_resources": {"string": 3}}, "get 2 string")
          and not is_redundant_acquisition({"_gear_resources": {"string": 3}},
                                           "get 9 string"))

    print("=== undeclared_action(actions not in actions episodes in)===")
    from metaact.gear.primitives import make_undeclared_action
    ua = make_undeclared_action(action_classes=["craft", "get"], strict_quantity=["craft"])
    pub = ["craft 4 oak planks using 1 oak logs",
           "craft 1 chest using 8 oak planks",
           "get 1 oak logs", "get 1 string", "inventory"]
    check("craft allowed", not ua(pub[0], "", {}, pub).blocked)
    check("not allowed",
          not ua("craft 1 chest using 8 oak planks", "", {}, pub).blocked)
    check("vs not -> block ()",
          ua("craft 8 oak planks using 2 oak logs", "", {}, pub).blocked)
    check("blocks in",
          "craft 4 oak planks using 1 oak logs"
          in ua("craft 8 oak planks using 2 oak logs", "", {}, pub).message)
    check("get allowed (get no on)",
          not ua("get 24 string", "", {}, pub).blocked)
    check("get -> allowed (episodes not, train60 false blocks)",
          not ua("get 1 white wool", "", {}, pub).blocked)
    ua_strict = make_undeclared_action(action_classes=["craft", "get"],
                                       strict_quantity=["craft"],
                                       require_declared=["craft", "get"])
    check("enable require_declared after block get",
          ua_strict("get 1 white wool", "", {}, pub).blocked)

    print("=== msg_template ()===")
    from metaact.gear.primitives import make_resource_precondition
    mem_e = {"_gear_resources": {"oak planks": 1}}
    bad = make_resource_precondition(msg_template="You do not have enough for {action}.")
    good = make_resource_precondition(msg_template="Missing {target} — go get them first.")
    m_bad = bad("craft 1 chest using 8 oak planks", "", mem_e, None).message
    m_good = good("craft 1 chest using 8 oak planks", "", mem_e, None).message
    check("only {action} -> (MISSING)", "MISSING" in m_bad)
    check("use {target} -> use", m_good.startswith("Missing oak planks"))
    ra_bad = make_redundant_acquisition(
        trigger_verb="get", msg_template="You already have enough; move on.")
    check("score use: {have} -> (x)",
          "SINGLE action" in ra_bad("get 1 string", "", mem_r, None).message)
    check("no admissible(/ benchmark)-> per- allowed",
          not ua("get 1 white wool", "", {}, None).blocked)
    check("episodes in no actions -> allowed (episodes not)",
          not ua("craft 1 x using 1 y", "", {}, ["get 1 stone"]).blocked)
    check("not in actions in allowed", not ua("inventory", "", {}, pub).blocked)

    print("\nRESULT: %d PASS / %d FAIL" % (P, F))
    return F == 0


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
