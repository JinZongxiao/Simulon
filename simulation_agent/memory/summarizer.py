"""Generate human-readable memory summaries for LLM prompt injection."""
from __future__ import annotations

from .schemas import LessonRecord, RunRecord, SessionMemo
from .store import MemoryStore


def summarize_session(memo: SessionMemo) -> str:
    lines = [f"[Session {memo.session_id}]"]
    if memo.goal:
        lines.append(f"Goal: {memo.goal}")
    if memo.plan:
        steps = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(memo.plan))
        lines.append(f"Plan:\n{steps}")
        lines.append(f"Current step: {memo.current_step + 1}/{len(memo.plan)}")
    if memo.errors:
        lines.append("Recent errors: " + "; ".join(memo.errors[-3:]))
    if memo.user_decisions:
        lines.append("User decisions: " + "; ".join(memo.user_decisions[-3:]))
    return "\n".join(lines)


def summarize_recent_runs(store: MemoryStore, limit: int = 5) -> str:
    runs = store.list_runs(limit=limit)
    if not runs:
        return "No previous runs."
    lines = ["Recent runs:"]
    for r in runs:
        status = "PASS" if r.passed else "FAIL"
        metrics_str = ", ".join(f"{k}={v}" for k, v in list(r.metrics.items())[:3])
        lines.append(f"  [{r.run_id}] {r.workflow} @ {r.run_dir} — {status} — {metrics_str}")
    return "\n".join(lines)


def summarize_lessons(store: MemoryStore, limit: int = 5) -> str:
    lessons = store.list_lessons(limit=limit)
    if not lessons:
        return "No lessons recorded."
    lines = ["Lessons learned:"]
    for l in lessons:
        lines.append(f"  [{l.lesson_id}] {l.error_type}: {l.avoid_strategy}")
    return "\n".join(lines)


def build_context_block(store: MemoryStore, memo: SessionMemo | None) -> str:
    """Assemble the memory context block to inject into the agent system prompt."""
    parts = []
    if memo:
        parts.append(summarize_session(memo))
    runs_summary = summarize_recent_runs(store)
    if runs_summary != "No previous runs.":
        parts.append(runs_summary)
    lessons_summary = summarize_lessons(store)
    if lessons_summary != "No lessons recorded.":
        parts.append(lessons_summary)
    if not parts:
        return ""
    return "\n\n".join(parts)
