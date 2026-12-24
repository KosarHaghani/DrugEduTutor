"""Conversation history in SQLite, so chats survive app restarts."""

import json
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    reasoning TEXT NOT NULL DEFAULT '',
    sources TEXT NOT NULL DEFAULT '{}',
    model TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
"""


@dataclass
class StoredMessage:
    role: str
    content: str
    reasoning: str = ""
    sources: dict = field(default_factory=dict)
    model: str = ""


@dataclass(frozen=True)
class SessionInfo:
    id: str
    title: str
    created_at: str


class ChatStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)

    def create_session(self, title: str) -> str:
        session_id = uuid.uuid4().hex
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO sessions VALUES (?, ?, ?)", (session_id, title[:80], _now()))
        return session_id

    def sessions(self) -> list[SessionInfo]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT id, title, created_at FROM sessions ORDER BY created_at DESC").fetchall()
        return [SessionInfo(*row) for row in rows]

    def add_message(self, session_id: str, message: StoredMessage) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO messages (session_id, role, content, reasoning, sources, model, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, message.role, message.content, message.reasoning,
                 json.dumps(message.sources), message.model, _now()),
            )

    def messages(self, session_id: str) -> list[StoredMessage]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT role, content, reasoning, sources, model FROM messages WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [StoredMessage(r[0], r[1], r[2], json.loads(r[3]), r[4]) for r in rows]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
