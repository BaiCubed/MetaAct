                                   
from __future__ import annotations
import os, json
from typing import Dict, Iterable, List, Any

                                        
DATA_DIR = os.path.join("data", "datasets")


def _iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _builtin_arith_grid() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for a in [1, 2, 3, 4, 5]:
        for b in [6, 7, 8]:
            out.append({"question": f"Compute {a} + {b}.", "answer": str(a + b)})
    for a in [2, 3, 4]:
        for b in [3, 4, 5]:
            out.append({"question": f"Compute {a} * {b}.", "answer": str(a * b)})
    return out

def _iter_aqua(path: str) -> Iterable[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)

            q = (ex.get("question") or "").strip()
            options = ex.get("options") or []
            correct = (ex.get("correct") or "").strip()

                        
            if options:
                                                      
                opt_lines = [str(opt) for opt in options]
                q_full = q + "\n\nOptions:\n" + "\n".join(opt_lines)
            else:
                q_full = q

            item = {
                "id": ex.get("id", f"aqua-{idx}"),
                "dataset": "aqua",
                "question": q_full,
                "choices": options,                      
                "answer": correct,                                          
                "rationale": ex.get("rationale", ""),
            }
            out.append(item)
    return out

def load_dataset(name: str) -> Iterable[Dict[str, Any]]:
    name = str(name).strip()

    if name in ("aqua_test", "aqua_dev", "aqua_train"):
        aqua_path = os.path.join(DATA_DIR, f"{name}.jsonl")
        if os.path.isfile(aqua_path):
            return _iter_aqua(aqua_path)

                                            
    jsonl_path = os.path.join(DATA_DIR, f"{name}.jsonl")
    if os.path.isfile(jsonl_path):
        return _iter_jsonl(jsonl_path)

                       
