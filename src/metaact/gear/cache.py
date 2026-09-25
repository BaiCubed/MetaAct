from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

MIN_USES = 4
MIN_WINRATE = 0.0


class GearCache:
    def __init__(self, path: str):
        self.path = path
        self.rows: List[Dict[str, Any]] = []
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

    def add(self, dataset: str, task_type: str, spec: Dict[str, Any],
            diagnosis: str = "", source: str = "", status: str = "candidate",
            extra: Optional[Dict[str, Any]] = None) -> None:
        row = {"dataset": dataset, "task_type": task_type, "spec": spec,
               "diagnosis": diagnosis, "source": source, "status": status,
               "uses": 0, "wins": 0}
        if extra:
            row.update(extra)
        self.rows = [r for r in self.rows
                     if not (r["dataset"] == dataset and r["task_type"] == task_type)]
        self.rows.append(row)
        self.save()

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for r in self.rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def row_for(self, dataset: str, task_type: str,
                require_verified: bool = True) -> Optional[Dict[str, Any]]:
        for r in reversed(self.rows):
            if r["dataset"] != dataset or r["task_type"] != task_type:
                continue
            if require_verified and r.get("status") != "verified":
                continue
            if (r.get("uses", 0) >= MIN_USES
                    and r.get("wins", 0) / max(r.get("uses", 1), 1) < MIN_WINRATE):
                continue
            return r
        return None

    def spec_for(self, dataset: str, task_type: str,
                 require_verified: bool = True) -> Optional[Dict[str, Any]]:
        r = self.row_for(dataset, task_type, require_verified)
        return r["spec"] if r else None

    def record_use(self, dataset: str, task_type: str, success: bool) -> None:
        r = self.row_for(dataset, task_type, require_verified=False)
        if r is None:
            return
        r["uses"] = r.get("uses", 0) + 1
        r["wins"] = r.get("wins", 0) + int(bool(success))
        self.save()

    def stats(self) -> Dict[str, int]:
        return {"total": len(self.rows),
                "verified": sum(1 for r in self.rows if r.get("status") == "verified"),
                "candidate": sum(1 for r in self.rows if r.get("status") != "verified")}
