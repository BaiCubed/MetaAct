from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from metaact.envs.alfworld_env import task_type_from_path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.environ.get("ALFWORLD_DATA", ""))
    ap.add_argument("--split", default="valid_unseen",
                    choices=["valid_unseen", "valid_seen", "valid_train", "train"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0, help='Only run the first N episodes (0 = all)')
    args = ap.parse_args()

    if not args.data_root:
        raise SystemExit("set --data_root or ALFWORLD_DATA")
    pattern = os.path.join(args.data_root, "json_2.1.1", args.split, "**", "*.tw-pddl")
    games = sorted(glob.glob(pattern, recursive=True))
    if not games:
        raise SystemExit(f"no games found under {pattern}")
    if args.limit:
        games = games[: args.limit]

    out = args.out or os.path.join(
        os.path.dirname(__file__), "..", "data", "datasets",
        f"alfworld_{args.split.replace('valid_', '')}.jsonl",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    by_type: dict = {}
    with open(out, "w", encoding="utf-8") as f:
        for i, g in enumerate(games):
            tt = task_type_from_path(g)
            by_type[tt] = by_type.get(tt, 0) + 1
            row = {
                "id": f"alfworld/{args.split}/{i:04d}",
                "dataset": "alfworld",
                "task_type": tt,
                "game_file": g,
                "goal": "",
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(games)} episodes -> {out}")
    for tt, n in sorted(by_type.items()):
        print(f"  {tt:36s} {n}")


if __name__ == "__main__":
    main()
