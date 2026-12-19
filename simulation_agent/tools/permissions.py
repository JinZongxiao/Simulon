"""Shell command risk classification and permission decision."""
from __future__ import annotations

import re
from enum import Enum


class RiskLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


_HIGH_RISK_PATTERNS = [
    r"\brm\s+-rf?\b",
    r"\bdd\b",
    r"\bmkfs\b",
    r"\bfdisk\b",
    r"\bformat\b",
    r"\bchmod\s+777\b",
    r"\bchown\b.*-R\b",
    r"\bkill\s+-9\b",
    r"\bpkill\b",
    r"\bsudo\b",
    r">\s*/etc/",
    r">\s*/boot/",
    r"\bcurl\b.*\|\s*(ba)?sh\b",
    r"\bwget\b.*-O\s*-\s*\|",
    r"\beval\b",
    r"\bexec\b",
    r";\s*rm\b",
    r"&&\s*rm\b",
]

_MEDIUM_RISK_PATTERNS = [
    r"\bpip\s+install\b",
    r"\bapt\b",
    r"\byum\b",
    r"\bconda\s+install\b",
    r"\bgit\s+push\b",
    r"\bgit\s+reset\b",
    r"\bgit\s+checkout\s+-f\b",
    r"\bcp\s+.*-rf?\b",
    r"\bmv\b",
    r"\bchmod\b",
]


def classify_shell_command(command: str) -> RiskLevel:
    for pat in _HIGH_RISK_PATTERNS:
        if re.search(pat, command, re.IGNORECASE):
            return RiskLevel.HIGH
    for pat in _MEDIUM_RISK_PATTERNS:
        if re.search(pat, command, re.IGNORECASE):
            return RiskLevel.MEDIUM
    return RiskLevel.LOW


def decide_permission(risk: RiskLevel, confirm_high_risk: bool) -> tuple[bool, str]:
    """
    Returns (auto_allowed, reason).
    HIGH risk with confirm_high_risk=True → not auto-allowed, must confirm.
    """
    if risk == RiskLevel.HIGH and confirm_high_risk:
        return False, "High-risk command requires user confirmation"
    return True, ""
