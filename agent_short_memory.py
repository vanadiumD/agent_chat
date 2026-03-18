# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


class AgentShortMemoryStore:
    """Workflow agent 的短期对话记忆（按 executor cycle 隔离）。

    存储格式：
    {
      "cycles": {
        "<cycle_id>": {
          "plan": [{"role":"user|assistant","content":"..."}],
          "review": [...],
          "coding": [...]
        }
      }
    }
    """

    def __init__(self, folder: str = "workflow_memory", filename: str = "agent_short_memory.json") -> None:
        base = Path(__file__).resolve().parent / folder
        base.mkdir(parents=True, exist_ok=True)
        self.path = base / filename

    def _load(self) -> Dict[str, Any]:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if not isinstance(data.get("project_state"), dict):
                        data["project_state"] = {}
                    return data
            except Exception:
                pass
        return {"cycles": {}, "orchestra_short": [], "project_state": {}}

    def _save(self, data: Dict[str, Any]) -> None:
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def start_cycle(self, cycle_id: str) -> None:
        cid = str(cycle_id or "").strip()
        if not cid:
            return
        data = self._load()
        cycles = data.get("cycles", {}) if isinstance(data.get("cycles", {}), dict) else {}
        existing = cycles.get(cid, {}) if isinstance(cycles.get(cid, {}), dict) else {}
        # 避免重复 start_cycle 时覆盖已有历史
        cycles[cid] = {
            "plan": existing.get("plan", []) if isinstance(existing.get("plan", []), list) else [],
            "review": existing.get("review", []) if isinstance(existing.get("review", []), list) else [],
            "coding": existing.get("coding", []) if isinstance(existing.get("coding", []), list) else [],
        }
        data["cycles"] = cycles
        self._save(data)

    def get_orchestra_short(self, limit: int = 10) -> List[Dict[str, Any]]:
        data = self._load()
        raw = data.get("orchestra_short", []) if isinstance(data.get("orchestra_short", []), list) else []
        out: List[Dict[str, Any]] = []
        for item in raw:
            if isinstance(item, dict):
                out.append(item)
        keep = max(1, int(limit))
        return out[-keep:]

    def append_orchestra_item(self, item: Dict[str, Any], max_items: int = 10) -> List[Dict[str, Any]]:
        """Append one orchestra short-memory item and return overflow items."""
        data = self._load()
        raw = data.get("orchestra_short", []) if isinstance(data.get("orchestra_short", []), list) else []
        lst: List[Dict[str, Any]] = [x for x in raw if isinstance(x, dict)]
        lst.append(item if isinstance(item, dict) else {"summary": str(item)})
        keep = max(1, int(max_items))
        overflow = lst[:-keep] if len(lst) > keep else []
        data["orchestra_short"] = lst[-keep:]
        self._save(data)
        return overflow

    def get_history(self, cycle_id: str, agent: str, keep_turns: int = 6) -> List[Dict[str, str]]:
        cid = str(cycle_id or "").strip()
        if not cid:
            return []
        data = self._load()
        cycles = data.get("cycles", {}) if isinstance(data.get("cycles", {}), dict) else {}
        cycle = cycles.get(cid, {}) if isinstance(cycles.get(cid, {}), dict) else {}
        raw = cycle.get(agent, []) if isinstance(cycle.get(agent, []), list) else []
        msgs: List[Dict[str, str]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).strip()
            content = str(item.get("content", ""))
            if role in {"user", "assistant"} and content.strip():
                msgs.append({"role": role, "content": content})
        keep = max(1, int(keep_turns)) * 2
        return msgs[-keep:]

    def append_turn(self, cycle_id: str, agent: str, user_text: str, assistant_text: str, keep_turns: int = 6) -> List[Dict[str, str]]:
        cid = str(cycle_id or "").strip()
        ag = str(agent or "").strip()
        if not cid or not ag:
            return []
        data = self._load()
        cycles = data.get("cycles", {}) if isinstance(data.get("cycles", {}), dict) else {}
        cycle = cycles.get(cid, {}) if isinstance(cycles.get(cid, {}), dict) else {}
        bucket = cycle.get(ag, []) if isinstance(cycle.get(ag, []), list) else []
        if str(user_text).strip():
            bucket.append({"role": "user", "content": str(user_text)})
        if str(assistant_text).strip():
            bucket.append({"role": "assistant", "content": str(assistant_text)})
        keep = max(1, int(keep_turns)) * 2
        overflow_raw = bucket[:-keep] if len(bucket) > keep else []
        overflow: List[Dict[str, str]] = []
        for item in overflow_raw:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).strip()
            content = str(item.get("content", "")).strip()
            if role in {"user", "assistant"} and content:
                overflow.append({"role": role, "content": content})
        cycle[ag] = bucket[-keep:]
        cycles[cid] = cycle
        data["cycles"] = cycles
        self._save(data)
        return overflow

    # ---- project state memory ----
    def get_project_state(self, project_key: str) -> Dict[str, Any]:
        key = str(project_key or "").strip()
        if not key:
            return {}
        data = self._load()
        raw = data.get("project_state", {}) if isinstance(data.get("project_state", {}), dict) else {}
        one = raw.get(key, {}) if isinstance(raw.get(key, {}), dict) else {}
        return dict(one)

    def set_project_state(self, project_key: str, state: Dict[str, Any]) -> None:
        key = str(project_key or "").strip()
        if not key:
            return
        data = self._load()
        bucket = data.get("project_state", {}) if isinstance(data.get("project_state", {}), dict) else {}
        bucket[key] = state if isinstance(state, dict) else {"summary": str(state)}
        data["project_state"] = bucket
        self._save(data)

    def merge_project_state(self, project_key: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        key = str(project_key or "").strip()
        if not key:
            return {}
        current = self.get_project_state(key)
        for k, v in (patch or {}).items():
            current[str(k)] = v
        self.set_project_state(key, current)
        return current

    def get_cycle_snapshot(self, cycle_id: str) -> Dict[str, List[Dict[str, str]]]:
        cid = str(cycle_id or "").strip()
        if not cid:
            return {}
        data = self._load()
        cycles = data.get("cycles", {}) if isinstance(data.get("cycles", {}), dict) else {}
        cycle = cycles.get(cid, {}) if isinstance(cycles.get(cid, {}), dict) else {}
        out: Dict[str, List[Dict[str, str]]] = {}
        for agent, raw in cycle.items():
            if not isinstance(raw, list):
                continue
            items: List[Dict[str, str]] = []
            for one in raw:
                if not isinstance(one, dict):
                    continue
                role = str(one.get("role", "")).strip()
                content = str(one.get("content", "")).strip()
                if role in {"user", "assistant"} and content:
                    items.append({"role": role, "content": content})
            if items:
                out[str(agent)] = items
        return out
