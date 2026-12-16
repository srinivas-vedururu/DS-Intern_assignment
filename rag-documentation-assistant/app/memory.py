"""Session-scoped conversation memory and feedback persistence utilities."""

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from typing import Any


class ConversationMemory:
    """Thread-safe in-memory conversation history keyed by session_id."""

    def __init__(self, max_turns: int = 6) -> None:
        self._sessions: dict[str, list[dict[str, str]]] = defaultdict(list)
        self._max_turns = max_turns
        self._lock = Lock()

    def get_history(self, session_id: str | None) -> list[dict[str, str]]:
        """Return recent conversation turns for a session."""
        if not session_id:
            return []
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def add_turn(self, session_id: str | None, question: str, answer: str) -> None:
        """Append a user/assistant turn and trim history to max_turns."""
        if not session_id:
            return
        with self._lock:
            history = self._sessions[session_id]
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer})
            max_messages = self._max_turns * 2
            if len(history) > max_messages:
                self._sessions[session_id] = history[-max_messages:]

    def clear_session(self, session_id: str) -> bool:
        """Clear stored history for a session."""
        with self._lock:
            return self._sessions.pop(session_id, None) is not None


class FeedbackStore:
    """Append-only JSONL persistence for user answer feedback."""

    def __init__(self, feedback_path: str | Path) -> None:
        self._path = Path(feedback_path)
        self._lock = Lock()

    def save_feedback(self, record: dict[str, Any]) -> dict[str, Any]:
        """Persist a feedback record with UTC timestamp and return it."""
        payload = {
            **record,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return payload

    def list_feedback(self) -> list[dict[str, Any]]:
        """Read all stored feedback records."""
        if not self._path.exists():
            return []
        with self._lock:
            lines = self._path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
