"""Scientific reasoning rules for the generic Simulon Agent."""

from .qa_rules import (
    SCIENCE_RULES,
    detect_scientific_domain,
    get_science_rules,
    summarize_science_contract,
)

__all__ = [
    "SCIENCE_RULES",
    "detect_scientific_domain",
    "get_science_rules",
    "summarize_science_contract",
]
