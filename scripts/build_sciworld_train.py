from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=os.path.join(ROOT, "data/datasets/sciworld_test.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data/datasets/sciworld_train30.jsonl"))
    ap.add_argument("--per_type", type=int, default=1)
    args = ap.parse_args()

    types: list = []
    seen_test: set = set()
    for line in open(args.test, encoding="utf-8"):
        r = json.loads(line)
        seen_test.add((r["task_name"], int(r["variation"])))
        if r["task_name"] not in types:
            types.append(r["task_name"])

    from scienceworld import ScienceWorldEnv
    env = ScienceWorldEnv("", envStepLimit=50)

    rows = []
    for tn in types:
        env.load(tn, 0, simplificationStr="easy")
        train_vars = sorted(int(v) for v in env.get_variations_train())
        picked = [v for v in train_vars if (tn, v) not in seen_test][: args.per_type]
        if not picked:
            print(f"!! {tn}: no use train variant", file=sys.stderr)
            continue
        for v in picked:
            rows.append({"id": f"sciworld/train/{tn}/{v}", "dataset": "sciworld",
                         "task_type": tn, "task_name": tn, "variation": v, "goal": ""})
        print(f"  {tn}: train={len(train_vars)} picked={picked}")

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    overlap = [r["id"] for r in rows if (r["task_name"], r["variation"]) in seen_test]
    assert not overlap, f"!train/test variant: {overlap}"
    print(f"[build] {len(rows)} -> {args.out}({len(types)} type, vs test)")


if __name__ == "__main__":
    main()
