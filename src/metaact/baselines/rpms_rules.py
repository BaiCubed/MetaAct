
# ---------------------------------------------------------------- ALFWorld
ALF_FAMILY = {
    "look_at_obj_in_light": "retrieval",
    "pick_and_place_simple": "retrieval",
    "pick_clean_then_place_in_recep": "state_change",
    "pick_heat_then_place_in_recep": "state_change",
    "pick_cool_then_place_in_recep": "state_change",
    "pick_two_obj_and_place": "multi_object",
}

ALF_UNIVERSAL = [
    "[U-SEARCH-001] When the target object is not visible, systematically search starting "
    "from the locations where it is most likely to be.",
    "[U-SEARCH-002] After arriving at a receptacle, look once to enumerate what is present "
    "before attempting to act on anything.",
    "[U-SEARCH-004] Check open surfaces before opening closed receptacles.",
    "[U-STATE-001] Before any action, verify its preconditions against the current "
    "BeliefState shown below: where you are, what you are holding, and which sub-goals "
    "are done.",
    "[U-STATE-002] An action that requires an object needs that object either in your "
    "inventory or at the receptacle you are currently at. Go there or take it first.",
    "[U-FAIL-002] If the observation says 'Nothing happens' or nothing in the state "
    "changed, the action's precondition was not met. Do NOT repeat it - change the action "
    "or first satisfy the precondition.",
    "[U-FAIL-003] Repeating an action that already produced no effect never starts working. "
    "Two identical no-effect actions in a row means the strategy is wrong, not the syntax.",
    "[U-PLAN-001] Prefer the shortest action that makes measurable progress on the current "
    "sub-goal over exploratory actions that only gather information you already have.",
]

ALF_DOMAIN = {
    "pick_and_place_simple": [
        "[D-ALF-PP-001] Canonical sequence: find the object -> take it -> go to the "
        "destination receptacle -> put it there.",
        "[D-ALF-PP-002] The goal names both an object and a destination receptacle. "
        "Read both out of the goal before you start moving.",
    ],
    "pick_two_obj_and_place": [
        "[D-ALF-P2-001] Canonical sequence: find and place the FIRST object, then find "
        "and place the SECOND one - two separate take/put rounds.",
        "[D-ALF-P2-002] Both objects are of the same type and both must end up at the "
        "same destination. The task is not complete until the second one is placed.",
    ],
    "look_at_obj_in_light": [
        "[D-ALF-LK-001] Canonical sequence: find the object -> take it -> go to the light "
        "source -> switch the light source on while holding the object.",
        "[D-ALF-LK-002] The object must be in your inventory at the moment the light is "
        "switched on; putting it down first does not satisfy the goal.",
    ],
    "pick_clean_then_place_in_recep": [
        "[D-ALF-CL-001] Canonical sequence: find the object -> take it -> go to the sink "
        "-> clean the object with the sink -> go to the destination -> put it there.",
        "[D-ALF-CL-002] Cleaning is performed at the sink, in one action, while you are "
        "holding the object.",
    ],
    "pick_heat_then_place_in_recep": [
        "[D-ALF-HT-001] Canonical sequence: find -> take -> go to tool -> transform -> "
        "go to dest -> place. The tool for heating is the microwave.",
        "[D-ALF-HT-002] Heating is performed at the microwave, in one action, while you "
        "are holding the object.",
    ],
    "pick_cool_then_place_in_recep": [
        "[D-ALF-CO-001] Canonical sequence: find the object -> take it -> go to the fridge "
        "-> cool the object with the fridge -> go to the destination -> put it there.",
        "[D-ALF-CO-002] Cooling is performed at the fridge, in one action, while you are "
        "holding the object.",
    ],
}

ALF_ENV = [
    "GO TO:\n  Syntax: go to <receptacle>\n  Moves you to a receptacle or location in the "
    "household (a table, a countertop, a cabinet, a drawer, an appliance, a bed, ...). "
    "You must be at a receptacle before you can interact with what is on or in it.",
    "TAKE:\n  Syntax: take <object> from <receptacle>\n  Moves the object into your "
    "inventory. Precondition: you are at that receptacle and the object is there. "
    "The source receptacle is part of the command.",
    "PUT:\n  Syntax: put <object> in/on <receptacle>\n  Places an object from your "
    "inventory at the receptacle you are currently at.",
    "CARRYING:\n  You can hold at most one object at a time. Put the object you are "
    "holding down before taking a different one.",
    "OPEN / CLOSE:\n  Syntax: open <receptacle> / close <receptacle>\n  Only openable "
    "receptacles (cabinets, drawers, fridge, microwave, safe) respond. A closed receptacle "
    "does not reveal its contents until it is opened.",
    "HEAT:\n  Syntax: heat <object> with <microwave>\n  CRITICAL: single-step atomic "
    "action. The object stays in hand. Do NOT put the object in the microwave first.",
    "COOL:\n  Syntax: cool <object> with <fridge>\n  Single-step atomic action performed "
    "while holding the object. The object stays in hand.",
    "CLEAN:\n  Syntax: clean <object> with <sinkbasin>\n  Single-step atomic action "
    "performed while holding the object. The object stays in hand.",
    "USE / TOGGLE:\n  Syntax: use <object> / toggle <object>\n  Operates a switchable "
    "object such as a desk lamp or a faucet. This is how a light source is switched on.",
    "EXAMINE / LOOK / INVENTORY:\n  Syntax: examine <object> / look / inventory\n  Report "
    "what is at your current location, inside a receptacle, or in your hand. "
    "Each of them costs a step.",
]


# ---------------------------------------------------------------- SciWorld
SW_FAMILY = {
    # F1 Search & Focus
    "find-animal": "F1", "find-living-thing": "F1",
    "find-non-living-thing": "F1", "find-plant": "F1",
    # F2 Measure & Observe
    "use-thermometer": "F2",
    "measure-melting-point-known-substance": "F2",
    "measure-melting-point-unknown-substance": "F2",
    # F3 Transform & Verify
    "boil": "F3", "freeze": "F3", "melt": "F3",
    "change-the-state-of-matter-of": "F3", "chemistry-mix": "F3",
    "chemistry-mix-paint-secondary-color": "F3",
    "chemistry-mix-paint-tertiary-color": "F3",
    "grow-fruit": "F4", "grow-plant": "F4",
    "identify-life-stages-1": "F4", "identify-life-stages-2": "F4",
    "lifespan-longest-lived": "F4", "lifespan-shortest-lived": "F4",
    "lifespan-longest-lived-then-shortest-lived": "F4",
    "inclined-plane-determine-angle": "F4",
    "inclined-plane-friction-named-surfaces": "F4",
    "inclined-plane-friction-unnamed-surfaces": "F4",
    "mendelian-genetics-known-plant": "F4",
    "mendelian-genetics-unknown-plant": "F4",
    "power-component": "F4",
    "power-component-renewable-vs-nonrenewable-energy": "F4",
    "test-conductivity": "F4", "test-conductivity-of-unknown-substances": "F4",
}

SW_UNIVERSAL = [
    "[U-SEARCH-001] When the target object is not visible, teleport to the room where it "
    "is most likely located before searching further.",
    "[U-SEARCH-002] After entering a room, 'look around' once to enumerate what is present "
    "before attempting to act on anything.",
    "[U-SEARCH-004] Check open areas (tables, counters) before opening closed containers.",
    "[U-STATE-001] Before any action, verify its preconditions against the current BeliefState "
    "shown below: your room, what you are holding, and which sub-goals are done.",
    "[U-STATE-002] An action that requires an object needs that object either in your "
    "inventory or in the room you are currently in. Teleport or pick it up first.",
    "[U-FAIL-002] If the observation says 'No known action matches that input' or nothing "
    "in the state changed, the action's precondition was not met. Do NOT repeat it - "
    "change the action or first satisfy the precondition.",
    "[U-FAIL-003] Repeating an action that already produced no effect never starts working. "
    "Two identical no-effect actions in a row means the strategy is wrong, not the syntax.",
    "[U-PLAN-001] Prefer the shortest action that makes measurable progress on the current "
    "sub-goal over exploratory actions that only gather information you already have.",
]

SW_DOMAIN = {
    "F1": [
        "[D-F1-001] Sequence: identify the target category -> teleport to the room holding "
        "candidates -> look around -> focus on the ONE correct object.",
        "[D-F1-002] Living things and plants are outside or in the greenhouse; animals are "
        "outside; non-living things are in the workshop, kitchen or art studio.",
    ],
    "F2": [
        "[D-F2-001] Sequence: pick up the instrument -> go to the object -> "
        "'use thermometer on <object>' -> read the reported value.",
        "[D-F2-002] You must be HOLDING the instrument before 'use' will succeed; "
        "being in the same room is not enough.",
    ],
    "F3": [
        "[D-F3-001] Sequence: obtain the substance -> move it into the appropriate device "
        "-> activate the device -> wait repeatedly -> verify the state actually changed.",
        "[D-F3-002] Boiling/melting need a heat source (stove, blast furnace); freezing "
        "needs the freezer. Mixing needs all components in one container first.",
        "[D-F3-003] State changes are not instantaneous: after activating, use 'wait' until "
        "the observation reports the new state.",
    ],
    "F4": [
        "[D-F4-001] Decompose into named sub-goals and complete them in order; do not skip "
        "setup steps (obtaining seeds, water, or instruments).",
        "[D-F4-002] For growth tasks: plant the seed in soil, water it, then 'wait' "
        "repeatedly, re-checking the stage after each wait.",
    ],
}

SW_ENV = [
    "FOCUS:\n  Syntax: focus on <object>\n  CRITICAL: single-use and irreversible. Focusing "
    "on the wrong object ends the episode with no credit, and no later action can undo it.",
    "TELEPORT:\n  Syntax: teleport to <room>\n  Moves you directly to any room; no path "
    "finding and no doors are needed. Rooms include: kitchen, bathroom, workshop, art studio, "
    "greenhouse, outside, foundry, bedroom, living room, hallway.",
    "ACTIVATE / DEACTIVATE:\n  Syntax: activate <device>\n  Requires being in the same room "
    "as the device. Most devices must be opened and loaded BEFORE activation, then closed. "
    "Activating an empty or closed device does nothing.",
    "MOVE:\n  Syntax: move <object> to <container>\n  Requires holding the object OR being in "
    "the same room as it; the destination container must be open. This is how you put things "
    "into the stove, freezer, blast furnace or a jar.",
    "PICK UP / PUT DOWN:\n  Syntax: pick up <object> / put down <object>\n  Adds to or removes "
    "from your inventory. Instruments (thermometer, shovel) must be IN INVENTORY before 'use'.",
    "USE:\n  Syntax: use <instrument> on <object>\n  You must be holding the instrument and be "
    "in the same room as the object. This is how measurements are taken and read.",
    "OPEN / CLOSE:\n  Syntax: open <container> / close <container>\n  Only openable receptacles "
    "respond. Heating and freezing devices generally need to be closed while running.",
    "MIX:\n  Syntax: mix <container>\n  All components must already be inside the same "
    "container. Mixing an incomplete set produces nothing and wastes the step.",
    "WAIT:\n  Syntax: wait\n  Advances time. Required for any process that takes time "
    "(heating, cooling, melting, growth). Repeat until the observation reports the change - "
    "checking once and giving up is the most common cause of failure on transformation tasks.",
    "READ:\n  Syntax: read <object>\n  Signs, labels and instruments report their value only "
    "when read explicitly; the value does not appear in the room description.",
]

# ---------------------------------------------------------------- WebShop
WS_UNIVERSAL = [
    "[U-STATE-001] Before any action, verify its preconditions against the current page state "
    "shown below: which page you are on and which options you have already selected.",
    "[U-STATE-002] Only the clickables printed in the CURRENT observation are available. "
    "An option you saw on an earlier page is not clickable from here.",
    "[U-FAIL-002] If an action produced no change in the observation, its precondition was "
    "not met. Do NOT repeat it - the same click will never start working.",
    "[U-PLAN-001] The step budget is small (15). Spend steps on making progress toward the "
    "purchase.",
]

WS_DOMAIN = {
    "webshop": [
        "[D-WS-001] Parse the instruction for ALL required attributes (color, size, material, "
        "quantity, price ceiling) BEFORE searching.",
        "[D-WS-002] Sequence: search[query containing the required attributes] -> "
        "click[<product id>] -> click[each required option] -> click[Buy Now].",
        "[D-WS-003] Select the exact attribute value named in the instruction, not a "
        "visually similar one.",
        "[D-WS-004] If the required attribute is not among the listed options, go back and "
        "choose a different product rather than buying a mismatched one.",
    ],
}

WS_ENV = [
    "CLICK:\n  Syntax: click[<exact text of a clickable>]\n  Only the clickables listed in "
    "the current observation are available. The text must match exactly, including case "
    "and spacing.",
    "PAGE MODEL:\n  search page -> results page (product ids like B01ABCDEFG) -> product page "
    "(options + Buy Now) -> optional sub-pages (Description / Features / Reviews).\n"
    "  Each arrow is one click.",
    "ATTRIBUTE SELECTION:\n  On the product page, click each required option (size, color, "
    "quantity) BEFORE clicking Buy Now. Selecting an option does not leave the product page.",
    "SEARCH:\n  Syntax: search[<query>]\n  Available from the search page; 'Back to Search' "
    "returns there.",
]


# ---------------------------------------------------------------- TextCraft
TC_UNIVERSAL = [
    "[U-STATE-001] Before any action, verify its preconditions against what you currently "
    "hold in your inventory.",
    "[U-STATE-002] Only the crafting commands listed for THIS task are valid recipes. "
    "A recipe you know from elsewhere does not exist here.",
    "[U-FAIL-002] If an action failed, its precondition was not met. Do NOT repeat it "
    "unchanged - the same command will never start working until the precondition holds.",
    "[U-PLAN-001] The step budget is limited (50). Spend steps on acquiring ingredients "
    "and crafting, not on re-checking state.",
]

TC_DOMAIN = {
    "textcraft": [
        "[D-TC-001] Identify the goal item, then find the listed crafting command whose "
        "OUTPUT is that item. Its inputs are what you must obtain first.",
        "[D-TC-002] For each input you do not hold: if some listed command outputs it, "
        "that is a sub-goal; otherwise it is a base material and can be fetched directly.",
        "[D-TC-003] Work bottom-up: obtain every ingredient in the required quantity BEFORE "
        "issuing the craft command that consumes them.",
        "[D-TC-004] Respect quantities. A command that outputs N of an item must be repeated "
        "if a later step consumes more than N.",
    ],
}

TC_ENV = [
    "CRAFT:\n  Syntax: craft [count] [item] using [count] [item], [count] [item]\n"
    "  Precondition: you hold every input item in at least the stated count.\n"
    "  Effect: the inputs are consumed and the output is added to your inventory.\n"
    "  Use a command exactly as it is written in the list for this task.",
    "GET:\n  Syntax: get [count] [item]\n"
    "  Precondition: the item is a base material, i.e. no listed command outputs it.\n"
    "  Effect: the item is added to your inventory. Items that can be crafted cannot be "
    "fetched this way.",
    "INVENTORY:\n  Syntax: inventory\n  Effect: lists what you currently hold. Costs a step.",
    "IRREVERSIBILITY:\n  Crafting consumes its inputs. There is no undo and no way to "
    "recover a consumed item except by obtaining it again.",
]


def active_rules(dataset: str, task_type: str) -> str:
    if dataset in {"alfworld", "alf"}:
        uni = ALF_UNIVERSAL
        dom = ALF_DOMAIN.get(task_type) or ALF_DOMAIN["pick_and_place_simple"]
        env = ALF_ENV
    elif dataset == "webshop":
        uni, dom, env = WS_UNIVERSAL, WS_DOMAIN.get("webshop", []), WS_ENV
    elif dataset in {"textcraft", "tc"}:
        uni, dom, env = TC_UNIVERSAL, TC_DOMAIN.get("textcraft", []), TC_ENV
    else:
        fam = SW_FAMILY.get(task_type, "F4")
        uni, dom, env = SW_UNIVERSAL, SW_DOMAIN.get(fam, []), SW_ENV
    return ("\n[RULES - CRITICAL, Always Follow]\n"
            "=== Universal Principles ===\n" + "\n".join(uni) +
            "\n=== Domain Knowledge ===\n" + "\n".join(dom) +
            "\n=== Environment-Specific ===\n" + "\n".join(env) + "\n")


def goal_family(dataset: str, task_type: str) -> str:
    if dataset in {"alfworld", "alf"}:
        return ALF_FAMILY.get(task_type, "retrieval")
    if dataset == "webshop":
        return "webshop"
    if dataset in {"textcraft", "tc"}:
        return "textcraft"
    return SW_FAMILY.get(task_type, "F4")
