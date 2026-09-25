from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from metaact.envs.alfworld_env import ALFWorldEnv  # noqa: E402


def backfill(path: str) -> None:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    changed = 0
    env = ALFWorldEnv({"env": {"max_steps": 3}})
    for r in rows:
        if r.get("goal"):
            continue
        try:
            _, info = env.reset(r)
            r["goal"] = info.get("goal", "")
            r["question"] = f"{r['goal']} (household task: {r.get('task_type', '')})"
            changed += 1
        except Exception as e:
            print(f"  skip {r['id']}: {e}")
    env.close()
    if changed:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{os.path.basename(path)}: {changed}/{len(rows)} backfilled")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        backfill(p)
