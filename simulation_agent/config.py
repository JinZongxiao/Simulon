"""Simulon configuration — stored at ~/.simulon/config.json."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

_CONFIG_PATH = Path.home() / ".simulon" / "config.json"
_SIMULON_ROOT = Path.home() / ".simulon"


@dataclass
class SimulonConfig:
    api_key: str = ""
    api_base: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"
    # directory where Simulon is installed (for resolving run_data paths)
    simulon_root: str = str(Path(__file__).resolve().parents[1])
    # where memory files are written
    memory_dir: str = str(_SIMULON_ROOT / "memory")
    max_tool_rounds: int = 24
    confirm_high_risk: bool = True
    # Python executable that has torch + Simulon deps installed.
    # Simulations are run in a subprocess using this interpreter.
    # Defaults to the current interpreter; override via /sim-python or config file.
    sim_python: str = field(default_factory=lambda: sys.executable)

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #
    @classmethod
    def load(cls) -> "SimulonConfig":
        if _CONFIG_PATH.exists():
            try:
                data = json.loads(_CONFIG_PATH.read_text())
                return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
            except Exception:
                pass
        # fall back to env vars
        return cls(
            api_key=os.environ.get(
                "SIMULON_API_KEY",
                os.environ.get("DEEPSEEK_API_KEY", os.environ.get("OPENAI_API_KEY", "")),
            ),
            api_base=os.environ.get(
                "SIMULON_API_BASE",
                os.environ.get("DEEPSEEK_API_BASE", os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1")),
            ),
            model=os.environ.get("SIMULON_MODEL", "deepseek-chat"),
        )

    def save(self) -> None:
        _CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        _CONFIG_PATH.write_text(json.dumps(asdict(self), indent=2))

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def data_path(self, *parts: str) -> Path:
        return Path(self.simulon_root).joinpath(*parts)

    def memory_path(self, *parts: str) -> Path:
        return Path(self.memory_dir).joinpath(*parts)
