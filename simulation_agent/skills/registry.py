"""Built-in skills and SkillRegistry."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from .base import Skill, SkillContext
from simulation_agent.science import detect_scientific_domain, get_science_rules, summarize_science_contract


# ------------------------------------------------------------------ #
# Built-in Skills                                                      #
# ------------------------------------------------------------------ #

class AnalyzeRunSkill:
    """Analyze a simulation run directory and generate a natural language summary."""
    name = "analyze_run"
    description = "Analyze a completed simulation run directory and summarize results in plain language."

    def schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "run_dir": {"type": "string", "description": "Path to simulation output directory"},
                "workflow": {"type": "string", "enum": ["tensile", "crack", "indent"]},
            },
            "required": ["run_dir", "workflow"],
        }

    def execute(self, args: dict, ctx: SkillContext) -> str:
        run_dir = Path(args["run_dir"])
        workflow = args.get("workflow", "")
        lines = [f"Run analysis: {run_dir.name} ({workflow})"]

        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            try:
                data = json.loads(summary_path.read_text())
                for k, v in list(data.items())[:15]:
                    if isinstance(v, (int, float, str, bool)):
                        lines.append(f"  {k}: {v}")
            except Exception:
                lines.append("  [Could not read summary.json]")
        else:
            lines.append("  [No summary.json found]")

        return "\n".join(lines)


class CompareRunsSkill:
    """Compare metrics from multiple simulation runs."""
    name = "compare_runs"
    description = "Compare key metrics across multiple simulation run directories."

    def schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "run_dirs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of run directory paths to compare",
                },
                "metric_keys": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Keys to compare from summary.json",
                },
            },
            "required": ["run_dirs"],
        }

    def execute(self, args: dict, ctx: SkillContext) -> str:
        run_dirs = args.get("run_dirs", [])
        metric_keys = args.get("metric_keys", [])
        rows = []
        for d in run_dirs:
            path = Path(d) / "summary.json"
            if not path.exists():
                rows.append(f"{d}: no summary.json")
                continue
            try:
                data = json.loads(path.read_text())
                if metric_keys:
                    row = {k: data.get(k, "N/A") for k in metric_keys}
                else:
                    row = {k: v for k, v in data.items() if isinstance(v, (int, float, str, bool))}
                rows.append(f"{Path(d).name}: " + ", ".join(f"{k}={v}" for k, v in list(row.items())[:8]))
            except Exception as exc:
                rows.append(f"{d}: error ({exc})")
        return "\n".join(rows) if rows else "No valid runs to compare."


class ScientificQASkill:
    """Return scientific QA rules for a research workflow."""
    name = "scientific_qa"
    description = "Explain the hard MD/DFT/MLP checks needed before making a scientific claim."

    def schema(self) -> dict:
        return {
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
                "text": {"type": "string", "description": "Optional natural-language task description for auto-detection."},
            },
            "required": [],
        }

    def execute(self, args: dict, ctx: SkillContext) -> str:
        domain = args.get("domain") or detect_scientific_domain(args.get("text", ""))
        rules = get_science_rules(str(domain))
        return summarize_science_contract() + "\n\n" + rules.render()


# ------------------------------------------------------------------ #
# Registry                                                             #
# ------------------------------------------------------------------ #

class SkillRegistry:
    def __init__(self) -> None:
        self._skills: Dict[str, Skill] = {}

    def register(self, skill: Skill) -> None:
        self._skills[skill.name] = skill

    def names(self) -> List[str]:
        return list(self._skills.keys())

    def get(self, name: str) -> Optional[Skill]:
        return self._skills.get(name)

    def execute(self, name: str, args: dict, ctx: SkillContext) -> str:
        skill = self._skills.get(name)
        if not skill:
            return f"[Skill not found: {name}]"
        try:
            return skill.execute(args, ctx)
        except Exception as exc:
            return f"[Skill error: {exc}]"

    def schema(self) -> List[dict]:
        """Return tool-calling schema for all skills (so they can be called via LLM)."""
        result = []
        for skill in self._skills.values():
            result.append({
                "type": "function",
                "function": {
                    "name": f"skill_{skill.name}",
                    "description": skill.description,
                    "parameters": skill.schema(),
                },
            })
        return result


def build_default_skill_registry() -> SkillRegistry:
    registry = SkillRegistry()
    registry.register(ScientificQASkill())
    registry.register(AnalyzeRunSkill())
    registry.register(CompareRunsSkill())
    return registry
