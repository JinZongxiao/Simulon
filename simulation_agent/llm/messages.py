"""LLM message type definitions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class LLMMessage:
    role: str   # "system" | "user" | "assistant" | "tool"
    content: str = ""
    tool_call_id: Optional[str] = None
    tool_calls: list = field(default_factory=list)  # list of LLMToolCall dicts (raw openai format)
    reasoning_content: Optional[str] = None         # DeepSeek thinking — must round-trip in history


@dataclass
class LLMToolCall:
    id: str
    name: str
    arguments: dict  # parsed JSON


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    thinking: str = ""      # reasoning / thinking tokens if present
    finish_reason: str = "stop"
    usage: dict = field(default_factory=dict)
