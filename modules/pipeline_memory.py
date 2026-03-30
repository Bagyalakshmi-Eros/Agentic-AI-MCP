"""
Pipeline memory — file-based storage (no external DB required).

Short-term (live state) : data/pipeline/sessions/{pipeline_id}.json
Long-term (history)     : data/pipeline/history.json

Same structure and function signatures as the DB version —
swap in PostgreSQL later by replacing this file only.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from modules.paths import DATA_DIR

# ── Storage paths ──────────────────────────────────────────────────────────────
PIPELINE_DIR     = DATA_DIR / "pipeline"
SESSIONS_DIR     = PIPELINE_DIR / "sessions"
HISTORY_FILE     = PIPELINE_DIR / "history.json"
PIPELINE_TTL_HOURS = 6

SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
PIPELINE_DIR.mkdir(parents=True, exist_ok=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _session_path(pipeline_id: str) -> Path:
    return SESSIONS_DIR / f"{pipeline_id}.json"


def _read_history() -> list:
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def _write_history(records: list) -> None:
    HISTORY_FILE.write_text(json.dumps(records, indent=2, default=str), encoding="utf-8")


# ── Short-term: pipeline sessions ─────────────────────────────────────────────

async def save_state(pipeline_id: str, state: dict) -> None:
    state["updated_at"] = datetime.utcnow().isoformat()
    state["expires_at"] = (datetime.utcnow() + timedelta(hours=PIPELINE_TTL_HOURS)).isoformat()
    _session_path(pipeline_id).write_text(
        json.dumps(state, indent=2, default=str), encoding="utf-8"
    )


async def load_state(pipeline_id: str) -> dict | None:
    path = _session_path(pipeline_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


async def update_scene(pipeline_id: str, scene_id: int, updates: dict) -> None:
    state = await load_state(pipeline_id)
    if not state:
        raise ValueError(f"Pipeline {pipeline_id} not found")
    for scene in state["scenes"]:
        if scene["id"] == scene_id:
            scene.update(updates)
            break
    await save_state(pipeline_id, state)


async def update_pipeline_status(pipeline_id: str, status: str) -> None:
    state = await load_state(pipeline_id)
    if state:
        state["status"] = status
        await save_state(pipeline_id, state)


# ── Long-term: pipeline history ───────────────────────────────────────────────

async def persist_completed_pipeline(
    pipeline_id: str, final_video_url: str | None = None
) -> None:
    state = await load_state(pipeline_id)
    if not state:
        return

    approved = [s for s in state["scenes"] if s["status"] == "clip_ready"]

    record = {
        "pipeline_id":     pipeline_id,
        "user_id":         state.get("user_id"),
        "original_prompt": state["original_prompt"],
        "scene_count":     len(state["scenes"]),
        "approved_count":  len(approved),
        "final_video_url": final_video_url,
        "status":          state["status"],
        "scene_data":      state["scenes"],
        "created_at":      state.get("created_at"),
        "completed_at":    datetime.utcnow().isoformat(),
    }

    history = _read_history()
    # Update existing entry if pipeline_id already present
    existing = next((i for i, r in enumerate(history) if r["pipeline_id"] == pipeline_id), None)
    if existing is not None:
        history[existing] = record
    else:
        history.append(record)

    _write_history(history)


async def get_user_history(user_id: str, limit: int = 10) -> list:
    history = _read_history()
    user_records = [r for r in history if r.get("user_id") == user_id]
    # Most recent first
    user_records.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    return user_records[:limit]


# ── Cleanup (optional — removes expired session files) ────────────────────────

async def cleanup_expired_sessions() -> int:
    """Remove session files past their TTL. Returns count removed."""
    removed = 0
    now = datetime.utcnow()
    for path in SESSIONS_DIR.glob("*.json"):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            expires = datetime.fromisoformat(state.get("expires_at", now.isoformat()))
            if now > expires:
                path.unlink()
                removed += 1
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    return removed
