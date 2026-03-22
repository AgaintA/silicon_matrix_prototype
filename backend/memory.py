from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class JsonMemoryStore:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, agent_id: str) -> Path:
        return self.base_dir / f"{agent_id}.json"

    def save_agent(self, payload: dict[str, Any]) -> None:
        path = self._path_for(payload["id"])
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_agent(self, agent_id: str) -> dict[str, Any] | None:
        path = self._path_for(agent_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def save_world_summary(self, payload: dict[str, Any]) -> None:
        path = self.base_dir / "_world_summary.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
