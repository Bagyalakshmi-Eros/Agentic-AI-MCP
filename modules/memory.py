from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from modules.paths import MEMORY_DIR


SESSION_FILE = MEMORY_DIR / "sessions.json"
MEMORY_FILE = MEMORY_DIR / "long_term_memory.json"


def _load(path: Path) -> dict:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


class SessionManager:
    def create_session(self) -> str:
        sessions = _load(SESSION_FILE)
        sid = str(uuid.uuid4())
        sessions[sid] = {
            "session_id": sid,
            "created_at": datetime.utcnow().isoformat(),
            "messages": [],
        }
        _save(SESSION_FILE, sessions)
        return sid

    def get_session(self, session_id: str) -> Optional[dict]:
        return _load(SESSION_FILE).get(session_id)

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        image_path: Optional[str] = None,
        tool_name: Optional[str] = None,
        tool_input: Optional[dict] = None,
        tool_result: Optional[str] = None,
    ) -> None:
        sessions = _load(SESSION_FILE)
        if session_id not in sessions:
            raise ValueError(f"Session not found: {session_id}")
        sessions[session_id]["messages"].append(
            {
                "role": role,
                "content": content,
                "image_path": image_path,
                "tool_name": tool_name,
                "tool_input": tool_input,
                "tool_result": tool_result,
                "timestamp": datetime.utcnow().isoformat(),
            }
        )
        _save(SESSION_FILE, sessions)

    def get_history(self, session_id: str) -> list:
        s = self.get_session(session_id)
        return s["messages"] if s else []

    def delete_session(self, session_id: str) -> None:
        sessions = _load(SESSION_FILE)
        sessions.pop(session_id, None)
        _save(SESSION_FILE, sessions)

    def get_pending(self, session_id: str) -> Optional[dict]:
        s = self.get_session(session_id)
        return s.get("pending") if s else None

    def set_pending(self, session_id: str, data: dict) -> None:
        sessions = _load(SESSION_FILE)
        if session_id in sessions:
            sessions[session_id]["pending"] = data
            _save(SESSION_FILE, sessions)

    def clear_pending(self, session_id: str) -> None:
        sessions = _load(SESSION_FILE)
        if session_id in sessions:
            sessions[session_id].pop("pending", None)
            _save(SESSION_FILE, sessions)


class LongTermMemory:
    def record(self, user_id: str, category: str, value: str) -> None:
        memory = _load(MEMORY_FILE)
        if user_id not in memory:
            memory[user_id] = {}
        if category not in memory[user_id]:
            memory[user_id][category] = []
        memory[user_id][category].append(
            {
                "value": value,
                "timestamp": datetime.utcnow().isoformat(),
            }
        )
        _save(MEMORY_FILE, memory)

    def get_summary(self, user_id: str) -> str:
        memory = _load(MEMORY_FILE)
        data = memory.get(user_id, {})
        if not data:
            return ""
        parts = []
        for category, entries in data.items():
            recent = [e["value"] for e in entries[-3:]]
            parts.append(f"{category}: {', '.join(recent)}")
        return " | ".join(parts)


session_manager = SessionManager()
long_term_memory = LongTermMemory()

