from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    value: Any = None
    threshold: Any = None


@dataclass(frozen=True)
class ArtifactRef:
    name: str
    path: str
    kind: str
    exists: bool


@dataclass(frozen=True)
class VerifierResult:
    workflow: str
    passed: bool
    severity: str
    summary: str
    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[ArtifactRef] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, path: str | Path) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return str(path)


def severity_from_checks(checks: list[CheckResult]) -> str:
    if any(not check.passed and check.severity == "fail" for check in checks):
        return "fail"
    if any((not check.passed) or check.severity == "warning" for check in checks):
        return "warning"
    return "pass"


def passed_from_checks(checks: list[CheckResult]) -> bool:
    return not any(not check.passed and check.severity == "fail" for check in checks)


def check(name: str, condition: bool, message: str, value: Any = None, threshold: Any = None, severity: str = "fail") -> CheckResult:
    return CheckResult(name=name, passed=bool(condition), severity="pass" if condition else severity, message=message, value=value, threshold=threshold)


def artifact(name: str, path: str | Path, kind: str) -> ArtifactRef:
    p = Path(path)
    return ArtifactRef(name=name, path=str(p), kind=kind, exists=p.exists())
