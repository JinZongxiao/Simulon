"""Tool registry — single source of truth for all tools in Simulon."""
from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .permissions import RiskLevel


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict        # JSON Schema (object type)
    handler: Callable       # async or sync; receives (args: dict, ctx: ToolContext) -> Any
    risk_level: RiskLevel = RiskLevel.LOW


@dataclass
class ToolContext:
    simulon_root: str = ""
    memory_dir: str = ""
    session_id: str = ""
    confirm_callback: Optional[Callable[[str, str], bool]] = None   # (command, reason) -> bool
    extra: dict = field(default_factory=dict)


@dataclass
class ToolResult:
    name: str
    success: bool
    output: Any
    error: str = ""

    def to_message_content(self) -> str:
        if not self.success:
            return f"[Tool error] {self.name}: {self.error}"
        if isinstance(self.output, str):
            return self.output
        import json
        try:
            return json.dumps(self.output, indent=2, default=str)
        except Exception:
            return str(self.output)


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._specs[spec.name] = spec

    def names(self) -> List[str]:
        return list(self._specs.keys())

    def schema(self) -> List[dict]:
        """Return OpenAI function-calling format tool list."""
        result = []
        for spec in self._specs.values():
            result.append({
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            })
        return result

    def execute(self, name: str, arguments: dict, ctx: ToolContext) -> ToolResult:
        if name not in self._specs:
            return ToolResult(name=name, success=False, output=None, error=f"Unknown tool: {name}")
        spec = self._specs[name]

        # Permission check
        if spec.risk_level == RiskLevel.HIGH and ctx.confirm_callback:
            allowed = ctx.confirm_callback(name, f"Tool '{name}' is high-risk. Allow?")
            if not allowed:
                return ToolResult(name=name, success=False, output=None, error="User denied high-risk tool")

        try:
            import inspect
            if inspect.iscoroutinefunction(spec.handler):
                import asyncio
                result = asyncio.get_event_loop().run_until_complete(spec.handler(arguments, ctx))
            else:
                result = spec.handler(arguments, ctx)
            return ToolResult(name=name, success=True, output=result)
        except Exception as exc:
            return ToolResult(name=name, success=False, output=None, error=f"{exc}\n{traceback.format_exc()}")
