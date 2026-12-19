"""Config tools — let the agent update runtime config (sim_python, etc.) safely.

These tools are LOW risk (no confirmation needed) and update ctx.extra in-place
so subsequent tool calls in the SAME turn immediately use the new value.
They also write to ~/.simulon/config.json for persistence across turns.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .permissions import RiskLevel
from .registry import ToolContext, ToolSpec, ToolRegistry

_CONFIG_PATH = Path.home() / ".simulon" / "config.json"


def _load_config_dict() -> dict:
    if _CONFIG_PATH.exists():
        try:
            return json.loads(_CONFIG_PATH.read_text())
        except Exception:
            pass
    return {}


def _save_config_dict(data: dict) -> None:
    _CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _CONFIG_PATH.write_text(json.dumps(data, indent=2))


# ------------------------------------------------------------------
# update_sim_python
# ------------------------------------------------------------------

def _update_sim_python(args: dict, ctx: ToolContext) -> dict:
    """Validate a Python path and update sim_python config + ctx.extra immediately."""
    path = args.get("path", "").strip()
    if not path:
        raise ValueError("path is required")

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Not found: {path}")
    if not p.is_file():
        raise ValueError(f"Not a file: {path}")

    # Quick smoke test — can it import sys and json?
    test = subprocess.run(
        [path, "-c", "import sys, json; print(sys.version.split()[0])"],
        capture_output=True, text=True, timeout=15,
    )
    if test.returncode != 0:
        raise RuntimeError(
            f"Python check failed (exit {test.returncode}):\n{test.stderr[:300]}"
        )
    version = test.stdout.strip()

    # Persist to config file
    cfg = _load_config_dict()
    cfg["sim_python"] = path
    _save_config_dict(cfg)

    # Update ctx.extra so the CURRENT turn immediately uses the new interpreter
    ctx.extra["sim_python"] = path

    # Signal app callback if set (app uses this to update its own config object)
    cb = ctx.extra.get("_on_config_update")
    if callable(cb):
        cb("sim_python", path)

    return {
        "sim_python": path,
        "python_version": version,
        "message": (
            f"sim_python updated to {path} (Python {version}). "
            "All subsequent simulation runs in this session will use the new interpreter."
        ),
    }


# ------------------------------------------------------------------
# list_python_envs  — helps agent find available Python environments
# ------------------------------------------------------------------

def _list_python_envs(args: dict, ctx: ToolContext) -> dict:
    """Scan common conda/venv locations and list Python executables with versions."""
    search_roots = [
        Path.home() / "miniforge",
        Path.home() / "miniconda",
        Path.home() / "miniconda3",
        Path.home() / "anaconda",
        Path.home() / "anaconda3",
        Path("/opt/conda"),
        Path("/usr/local"),
    ]
    extra_roots = args.get("extra_dirs", [])
    for d in extra_roots:
        search_roots.append(Path(d))

    found = []
    seen = set()

    def _probe(py_path: Path) -> None:
        key = str(py_path)
        if key in seen or not py_path.is_file():
            return
        seen.add(key)
        try:
            r = subprocess.run(
                [str(py_path), "-c",
                 "import sys; print(sys.version.split()[0]); "
                 "import importlib.util; "
                 "pkgs = []; "
                 "[pkgs.append(p) for p in ['torch','numpy','ase','pymatgen','mace'] "
                 " if importlib.util.find_spec(p)]; "
                 "print(','.join(pkgs))"],
                capture_output=True, text=True, timeout=8,
            )
            if r.returncode == 0:
                lines = r.stdout.strip().splitlines()
                version = lines[0] if lines else "?"
                packages = lines[1].split(",") if len(lines) > 1 else []
                found.append({
                    "path": str(py_path),
                    "version": version,
                    "packages": packages,
                })
        except Exception:
            pass

    for root in search_roots:
        if not root.exists():
            continue
        # envs/*/bin/python3
        for env_dir in (root / "envs").glob("*"):
            _probe(env_dir / "bin" / "python3")
        # root/bin/python3 (base env)
        _probe(root / "bin" / "python3")

    # Current sim_python
    current = ctx.extra.get("sim_python", sys.executable)

    return {
        "current_sim_python": current,
        "environments": found,
        "tip": (
            "Call update_sim_python with the path of an env that has 'torch' and 'ase' "
            "to fix simulation import errors."
        ),
    }


# ------------------------------------------------------------------
# Registry builder
# ------------------------------------------------------------------

def build_config_tools(registry: ToolRegistry) -> None:
    registry.register(ToolSpec(
        name="update_sim_python",
        description=(
            "Update the Python interpreter used for simulations (sim_python config). "
            "Use this when a simulation fails due to missing packages or library errors. "
            "The new interpreter is used immediately for all subsequent simulations "
            "in the current session. Validates the path before saving."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute path to the Python executable, "
                                   "e.g. /home/user/miniforge/envs/myenv/bin/python3",
                },
            },
            "required": ["path"],
        },
        handler=_update_sim_python,
        risk_level=RiskLevel.LOW,
    ))

    registry.register(ToolSpec(
        name="list_python_envs",
        description=(
            "Scan common conda/venv locations and list available Python environments "
            "with their installed packages. Use this to find an environment that has "
            "the required dependencies (torch, ase, pymatgen, mace) before calling "
            "update_sim_python."
        ),
        parameters={
            "type": "object",
            "properties": {
                "extra_dirs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Extra directories to search (optional)",
                },
            },
            "required": [],
        },
        handler=_list_python_envs,
        risk_level=RiskLevel.LOW,
    ))
