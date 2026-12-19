"""AgentEvent — the streaming event protocol between agent and TUI."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


EventType = Literal[
    "thinking",     # LLM reasoning tokens
    "text",         # LLM text output
    "tool_call",    # About to call a tool
    "tool_result",  # Tool returned
    "plan",         # Plan was built
    "step",         # Executing a plan step
    "verify",       # Verifier result
    "memory",       # Memory was updated
    "error",        # Error occurred
    "done",         # Agent finished
    "info",         # Generic info message
    "iteration",    # Goal loop: starting a new iteration
    "goal_status",  # Goal loop: evaluation result after iteration
]


@dataclass
class AgentEvent:
    type: EventType
    text: str = ""
    data: dict = field(default_factory=dict)

    # Convenience constructors
    @classmethod
    def thinking(cls, text: str) -> "AgentEvent":
        return cls(type="thinking", text=text)

    @classmethod
    def text_chunk(cls, text: str) -> "AgentEvent":
        return cls(type="text", text=text)

    @classmethod
    def tool_call(cls, name: str, tool_id: str, arguments: dict) -> "AgentEvent":
        return cls(type="tool_call", text=name, data={"id": tool_id, "arguments": arguments})

    @classmethod
    def tool_result(cls, name: str, success: bool, output: Any) -> "AgentEvent":
        return cls(type="tool_result", text=name, data={"success": success, "output": output})

    @classmethod
    def plan(cls, steps: list[str]) -> "AgentEvent":
        return cls(type="plan", text="\n".join(f"{i+1}. {s}" for i, s in enumerate(steps)), data={"steps": steps})

    @classmethod
    def step(cls, index: int, description: str) -> "AgentEvent":
        return cls(type="step", text=description, data={"index": index})

    @classmethod
    def verify(cls, workflow: str, passed: bool, summary: str, checks: list) -> "AgentEvent":
        return cls(type="verify", text=summary, data={"workflow": workflow, "passed": passed, "checks": checks})

    @classmethod
    def error(cls, message: str) -> "AgentEvent":
        return cls(type="error", text=message)

    @classmethod
    def done(cls, summary: str = "") -> "AgentEvent":
        return cls(type="done", text=summary)

    @classmethod
    def info(cls, message: str) -> "AgentEvent":
        return cls(type="info", text=message)

    @classmethod
    def memory_update(cls, kind: str, record_id: str) -> "AgentEvent":
        return cls(type="memory", text=f"Saved {kind} [{record_id}]", data={"kind": kind, "id": record_id})

    @classmethod
    def iteration(cls, idx: int, total: int, reason: str) -> "AgentEvent":
        return cls(
            type="iteration",
            text=f"Iteration {idx}/{total}: {reason}",
            data={"idx": idx, "total": total, "reason": reason},
        )

    @classmethod
    def goal_status(cls, achieved: bool, assessment: str, hypothesis: str = "") -> "AgentEvent":
        return cls(
            type="goal_status",
            text=assessment,
            data={"achieved": achieved, "assessment": assessment, "hypothesis": hypothesis},
        )
