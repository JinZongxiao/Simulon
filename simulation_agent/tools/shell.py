"""Shell command execution tool."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .permissions import RiskLevel, classify_shell_command, decide_permission
from .registry import ToolContext, ToolSpec, ToolRegistry


def _run_shell(args: dict, ctx: ToolContext) -> dict:
    command = args.get("command", "")
    working_dir = args.get("working_dir") or ctx.simulon_root or "."

    risk = classify_shell_command(command)
    auto_allowed, reason = decide_permission(risk, confirm_high_risk=True)

    if not auto_allowed:
        if ctx.confirm_callback:
            allowed = ctx.confirm_callback(command, reason)
            if not allowed:
                return {"success": False, "error": "User denied high-risk shell command", "stdout": "", "stderr": ""}
        else:
            return {"success": False, "error": reason, "stdout": "", "stderr": ""}

    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=working_dir,
            capture_output=True,
            text=True,
            timeout=int(args.get("timeout", 300)),
        )
        return {
            "success": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-8000:] if len(proc.stdout) > 8000 else proc.stdout,
            "stderr": proc.stderr[-2000:] if len(proc.stderr) > 2000 else proc.stderr,
        }
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "Command timed out", "stdout": "", "stderr": ""}
    except Exception as exc:
        return {"success": False, "error": str(exc), "stdout": "", "stderr": ""}


def build_shell_tools(registry: ToolRegistry) -> None:
    registry.register(ToolSpec(
        name="run_shell",
        description=(
            "Execute a shell command on the local machine. "
            "High-risk commands (rm -rf, sudo, etc.) require user confirmation. "
            "Use for running external tools like lammps, ovito, or data post-processing scripts."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute"},
                "working_dir": {"type": "string", "description": "Working directory (default: simulon root)"},
                "timeout": {"type": "integer", "description": "Timeout in seconds", "default": 300},
            },
            "required": ["command"],
        },
        handler=_run_shell,
        risk_level=RiskLevel.MEDIUM,
    ))
