"""Tools package — build the default registry."""
from .registry import ToolRegistry, ToolSpec, ToolContext, ToolResult
from .permissions import RiskLevel
from .simulation import build_simulation_tools
from .science import build_science_tools
from .shell import build_shell_tools
from .filesystem import build_filesystem_tools
from .config_tool import build_config_tools


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    build_filesystem_tools(registry)
    build_shell_tools(registry)
    build_science_tools(registry)
    build_simulation_tools(registry)
    build_config_tools(registry)
    return registry


__all__ = [
    "ToolRegistry", "ToolSpec", "ToolContext", "ToolResult",
    "RiskLevel", "build_default_registry",
]
