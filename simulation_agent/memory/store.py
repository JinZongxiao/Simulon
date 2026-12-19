"""Persistent memory store — JSON for session memos, JSONL for run/lesson records."""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from .schemas import LessonRecord, RunRecord, SessionMemo


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _redact(text: str) -> str:
    """Remove API key patterns from strings before saving."""
    return re.sub(r"(sk-[A-Za-z0-9]{10,})", "[REDACTED]", text)


class MemoryStore:
    def __init__(self, memory_dir: str | Path):
        self.root = Path(memory_dir)
        self._sessions_dir = self.root / "sessions"
        self._runs_file = self.root / "runs.jsonl"
        self._lessons_file = self.root / "lessons.jsonl"
        self.root.mkdir(parents=True, exist_ok=True)
        self._sessions_dir.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ #
    # Session Memo                                                         #
    # ------------------------------------------------------------------ #
    def new_session(self, goal: str = "") -> SessionMemo:
        sid = str(uuid.uuid4())[:8]
        now = _now()
        memo = SessionMemo(session_id=sid, goal=goal, created_at=now, updated_at=now)
        self._save_session(memo)
        return memo

    def update_session(self, memo: SessionMemo) -> None:
        memo.updated_at = _now()
        self._save_session(memo)

    def _save_session(self, memo: SessionMemo) -> None:
        path = self._sessions_dir / f"{memo.session_id}.json"
        path.write_text(json.dumps(memo.to_dict(), indent=2))

    def load_session(self, session_id: str) -> Optional[SessionMemo]:
        path = self._sessions_dir / f"{session_id}.json"
        if not path.exists():
            return None
        return SessionMemo.from_dict(json.loads(path.read_text()))

    def list_sessions(self, limit: int = 20) -> List[SessionMemo]:
        files = sorted(self._sessions_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        result = []
        for f in files[:limit]:
            try:
                result.append(SessionMemo.from_dict(json.loads(f.read_text())))
            except Exception:
                pass
        return result

    # ------------------------------------------------------------------ #
    # Run Memory                                                           #
    # ------------------------------------------------------------------ #
    def save_run(self, record: RunRecord) -> RunRecord:
        if not record.run_id:
            record.run_id = str(uuid.uuid4())[:8]
        if not record.timestamp:
            record.timestamp = _now()
        line = json.dumps(record.to_dict())
        with self._runs_file.open("a") as f:
            f.write(line + "\n")
        return record

    def list_runs(self, limit: int = 50, workflow: Optional[str] = None) -> List[RunRecord]:
        if not self._runs_file.exists():
            return []
        records = []
        for line in self._runs_file.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if workflow and d.get("workflow") != workflow:
                    continue
                records.append(RunRecord.from_dict(d))
            except Exception:
                pass
        return list(reversed(records[-limit:]))

    def get_run(self, run_id: str) -> Optional[RunRecord]:
        for r in self.list_runs(limit=1000):
            if r.run_id == run_id:
                return r
        return None

    # ------------------------------------------------------------------ #
    # Lesson Memory                                                        #
    # ------------------------------------------------------------------ #
    def save_lesson(self, record: LessonRecord) -> LessonRecord:
        if not record.lesson_id:
            record.lesson_id = str(uuid.uuid4())[:8]
        if not record.timestamp:
            record.timestamp = _now()
        line = _redact(json.dumps(record.to_dict()))
        with self._lessons_file.open("a") as f:
            f.write(line + "\n")
        return record

    def list_lessons(self, limit: int = 20) -> List[LessonRecord]:
        if not self._lessons_file.exists():
            return []
        records = []
        for line in self._lessons_file.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(LessonRecord.from_dict(json.loads(line)))
            except Exception:
                pass
        return list(reversed(records[-limit:]))
