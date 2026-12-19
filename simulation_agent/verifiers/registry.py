from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from simulation_agent.verifiers.crack import verify_crack
from simulation_agent.verifiers.dbtt import verify_dbtt
from simulation_agent.verifiers.indentation import verify_indentation
from simulation_agent.verifiers.schemas import VerifierResult
from simulation_agent.verifiers.tensile import verify_tensile

Verifier = Callable[..., VerifierResult]

_VERIFIERS: dict[str, Verifier] = {
    "tensile": verify_tensile,
    "crack": verify_crack,
    "dbtt": verify_dbtt,
    "w_dbtt": verify_dbtt,
    "nanoindentation": verify_indentation,
    "indentation": verify_indentation,
    "indent": verify_indentation,
}


def available_verifiers() -> list[str]:
    return sorted(_VERIFIERS)


def normalize_workflow(workflow: str) -> str:
    normalized = workflow.strip().lower().replace("-", "_")
    aliases = {
        "nano_indentation": "nanoindentation",
        "nanoindent": "nanoindentation",
        "w_tensile": "tensile",
        "w_crack": "crack",
        "w_dbtt_scan": "dbtt",
        "w_indent": "nanoindentation",
    }
    return aliases.get(normalized, normalized)


def verify_run(workflow: str, run_dir: str | Path, **kwargs: Any) -> VerifierResult:
    normalized = normalize_workflow(workflow)
    verifier = _VERIFIERS.get(normalized)
    if verifier is None:
        supported = ", ".join(available_verifiers())
        raise ValueError(f"unsupported workflow '{workflow}'. Supported workflows: {supported}")
    return verifier(run_dir, **kwargs)
