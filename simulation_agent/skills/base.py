"""Skill base protocol — MCP-like plugin interface."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable


@dataclass
class SkillContext:
    simulon_root: str = ""
    memory_dir: str = ""
    session_id: str = ""


@runtime_checkable
class Skill(Protocol):
    """Protocol all Skills must implement."""
    name: str
    description: str

    def schema(self) -> dict:
        """Return JSON Schema for the skill's arguments."""
        ...

    def execute(self, args: dict, ctx: SkillContext) -> str:
        """Execute the skill and return a text result."""
        ...
