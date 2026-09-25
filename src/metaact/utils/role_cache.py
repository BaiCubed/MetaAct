from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

from metaact.roles.schema import RoleProfile


class RoleCache:

    def __init__(self, path: str, jaccard_th: float = 0.85):
        self.path = path
        self._roles: Dict[str, RoleProfile] = {}
        self._loaded = False
        self._jaccard_th = float(jaccard_th)

    def load(self) -> Dict[str, RoleProfile]:
        if self._loaded:
            return self._roles
        self._roles = {}
        if os.path.isfile(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        rp = RoleProfile(
                            name=str(obj["name"]),
                            description=str(obj.get("description", "")),
                            system_template=str(obj.get("system_template", "")),
                            user_template=str(obj.get("user_template", "")),
                            local_handler=None,
                            temperature=None,
                        )
                        if rp.name and rp.system_template and rp.user_template:
                            self._roles[rp.name] = rp
                    except Exception:
                        continue
        self._loaded = True
        return self._roles

    @staticmethod
    def _tokset(*texts: str) -> set:
        s = " ".join([t or "" for t in texts]).lower()
        s = re.sub(r"[^a-z0-9\s]+", " ", s)
        return set(t for t in s.split() if t)

    @classmethod
    def _jaccard(cls, a: set, b: set) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / max(1, len(a | b))

    def _is_semantic_dup(self, r: RoleProfile, existing: RoleProfile) -> bool:
        s1 = self._tokset(r.description, r.system_template, r.user_template)
        s2 = self._tokset(existing.description, existing.system_template, existing.user_template)
        return self._jaccard(s1, s2) >= self._jaccard_th

    def save_append(self, roles: List[RoleProfile], allow_update: bool = True) -> int:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self.load()
        wrote = 0
        rewrite_all = False
        for r in roles:
            if not r.name or not r.system_template or not r.user_template:
                continue
            if r.name in self._roles:
                if allow_update:
                    self._roles[r.name] = RoleProfile(
                        name=r.name, description=r.description,
                        system_template=r.system_template, user_template=r.user_template,
                        local_handler=None, temperature=None)
                    rewrite_all = True
                continue
            if any(self._is_semantic_dup(r, ex) for ex in self._roles.values()):
                continue
            self._roles[r.name] = r
            wrote += 1
        mode = "w" if rewrite_all else "a"
        rows = self._roles.values() if rewrite_all else [
            r for r in roles if r.name in self._roles and self._roles[r.name] is r
        ]
        with open(self.path, mode, encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({
                    "name": r.name, "description": r.description or "",
                    "system_template": r.system_template or "",
                    "user_template": r.user_template or "",
                }, ensure_ascii=False) + "\n")
        return wrote

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------

    def solidify_evolved(self, program, task_type: str) -> int:
        applied = [e["target"] for e in program.G.graph.get("evolve_log", []) if e.get("applied")]
        if not applied:
            return 0
        out = []
        for name in set(applied):
            rp = program.role_library.get(name)
            if rp is None:
                continue
            out.append(RoleProfile(
                name=f"{name}::{task_type}",
                description=f"[solidified for {task_type}] {rp.description}",
                system_template=rp.system_template,
                user_template=rp.user_template,
            ))
        return self.save_append(out)

    def overrides_for(self, task_type: str) -> Dict[str, RoleProfile]:
        res: Dict[str, RoleProfile] = {}
        for name, rp in self.load().items():
            if name.endswith(f"::{task_type}") and not name.startswith("helper::"):
                base = name.split("::", 1)[0]
                res[base] = RoleProfile(
                    name=base, description=rp.description,
                    system_template=rp.system_template, user_template=rp.user_template,
                )
        return res

    def solidify_helpers(self, program, task_type: str) -> int:
        out = []
        for nid, data in program.G.nodes(data=True):
            if not str(nid).startswith("helper_"):
                continue
            rname = data.get("role")
            rp = program.role_library.get(rname)
            if rp is None or not rp.system_template or not rp.user_template:
                continue
            out.append(RoleProfile(
                name=f"helper::{task_type}::{rname}",
                description=f"[verified helper for {task_type}] {rp.description}",
                system_template=rp.system_template,
                user_template=rp.user_template,
            ))
        return self.save_append(out)

    def helpers_for(self, task_type: str) -> Dict[str, RoleProfile]:
        prefix = f"helper::{task_type}::"
        res: Dict[str, RoleProfile] = {}
        for name, rp in self.load().items():
            if name.startswith(prefix):
                base = name[len(prefix):]
                if not base:
                    continue
                res[base] = RoleProfile(
                    name=base, description=rp.description,
                    system_template=rp.system_template, user_template=rp.user_template,
                )
        return res
