"""Memory data-model schemas."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SessionMemo:
    session_id: str
    goal: str = ""
    plan: list[str] = field(default_factory=list)
    current_step: int = 0
    known_files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    user_decisions: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SessionMemo":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class RunRecord:
    run_id: str
    workflow: str           # tensile / crack / indent
    run_dir: str
    params: dict = field(default_factory=dict)
    backend: str = "python_api"   # "python_api" or "shell"
    metrics: dict = field(default_factory=dict)
    verifier_result: dict = field(default_factory=dict)
    report_path: str = ""
    passed: bool = False
    timestamp: str = ""

    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunRecord":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class LessonRecord:
    lesson_id: str
    error_type: str = ""
    trigger_condition: str = ""
    root_cause: str = ""
    avoid_strategy: str = ""
    recommended_fix: str = ""
    related_run_id: str = ""
    timestamp: str = ""

    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LessonRecord":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
