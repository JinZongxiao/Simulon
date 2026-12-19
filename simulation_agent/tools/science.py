"""Science QA tools for MD/DFT/MLP reasoning."""
from __future__ import annotations

from simulation_agent.science import detect_scientific_domain, get_science_rules, summarize_science_contract

from .permissions import RiskLevel
from .registry import ToolContext, ToolSpec, ToolRegistry


def _science_rules(args: dict, ctx: ToolContext) -> dict:
    domain = args.get("domain") or detect_scientific_domain(args.get("text", ""))
    rules = get_science_rules(str(domain))
    return {
        "contract": summarize_science_contract(),
        "domain": rules.domain,
        "purpose": rules.purpose,
        "must_check": list(rules.must_check),
        "invalid_claims": list(rules.invalid_claims),
        "recommended_artifacts": list(rules.recommended_artifacts),
    }


def build_science_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="science_rules",
            description=(
                "Return hard scientific QA rules for a workflow/domain. "
                "Use before judging DBTT, tensile, indentation, QE labels, MACE training, or ODS-W builder results."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "domain": {
                        "type": "string",
                        "enum": [
                            "md_general",
                            "w_tensile",
                            "w_dbtt",
                            "nanoindentation",
                            "qe_dataset",
                            "mace_training",
                            "odsw_builder",
                        ],
                    },
                    "text": {"type": "string", "description": "Optional user text for automatic domain detection."},
                },
                "required": [],
            },
            handler=_science_rules,
            risk_level=RiskLevel.LOW,
        )
    )
