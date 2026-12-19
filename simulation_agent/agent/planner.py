"""Planner — converts SimulationIntent into a list of executable plan steps."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .intent import SimulationIntent


@dataclass
class PlanStep:
    description: str
    tool: str           # tool name to call
    args: dict = field(default_factory=dict)
    optional: bool = False


@dataclass
class SimulationPlan:
    goal: str
    steps: List[PlanStep] = field(default_factory=list)


def build_plan(intent: SimulationIntent) -> SimulationPlan:
    """Convert a SimulationIntent into a concrete SimulationPlan."""
    steps: List[PlanStep] = []
    wf = intent.workflow

    # --- Shared run args from intent ---
    run_args: dict = {}
    if intent.orientation:
        run_args["orientation"] = intent.orientation
    if intent.temperature is not None:
        run_args["temperature"] = intent.temperature
    if intent.steps is not None:
        run_args["steps"] = intent.steps
    if intent.smoke:
        run_args["smoke"] = True
    run_args.update(intent.other_params)

    if wf == "tensile":
        steps.append(PlanStep(
            description=f"Run tensile simulation (W{intent.orientation or '100'}, {intent.temperature or 300}K)",
            tool="run_tensile",
            args=run_args,
        ))
        steps.append(PlanStep(
            description="Verify tensile results",
            tool="verify_simulation",
            args={"workflow": "tensile"},  # run_dir filled in by executor after run
        ))
        steps.append(PlanStep(
            description="Inspect stress-strain curve and summary",
            tool="inspect_json",
            args={},  # path filled in by executor
            optional=True,
        ))

    elif wf == "crack":
        steps.append(PlanStep(
            description=f"Run crack propagation simulation (W{intent.orientation or '100'}, {intent.temperature or 300}K)",
            tool="run_crack",
            args=run_args,
        ))
        steps.append(PlanStep(
            description="Verify crack simulation results",
            tool="verify_simulation",
            args={"workflow": "crack"},
        ))
        steps.append(PlanStep(
            description="Inspect crack summary and classification",
            tool="inspect_json",
            args={},
            optional=True,
        ))

    elif wf == "indent":
        steps.append(PlanStep(
            description=f"Run nanoindentation simulation (W{intent.orientation or '100'}, {intent.temperature or 300}K)",
            tool="run_indent",
            args=run_args,
        ))
        steps.append(PlanStep(
            description="Verify nanoindentation results",
            tool="verify_simulation",
            args={"workflow": "indent"},
        ))
        steps.append(PlanStep(
            description="Inspect load-depth summary and hardness",
            tool="inspect_json",
            args={},
            optional=True,
        ))

    elif wf == "dbtt":
        steps.append(PlanStep(
            description="Load hard DBTT scientific QA rules before judging or running the scan",
            tool="science_rules",
            args={"domain": "w_dbtt"},
        ))
        steps.append(PlanStep(
            description="Inspect existing DBTT summary/probability artifacts or prepare a multi-temperature multi-seed DBTT scan",
            tool="glob_files",
            args={"base": "run_output", "pattern": "**/dbtt_*"},
            optional=True,
        ))

    elif wf == "qe_dataset":
        steps.append(PlanStep(
            description="Load QE dataset label-readiness rules",
            tool="science_rules",
            args={"domain": "qe_dataset"},
        ))
        steps.append(PlanStep(
            description="Find QE dataset audit artifacts",
            tool="glob_files",
            args={"base": "run_output", "pattern": "**/*label*.json"},
            optional=True,
        ))

    elif wf == "mace_training":
        steps.append(PlanStep(
            description="Load MACE/MLP training QA rules",
            tool="science_rules",
            args={"domain": "mace_training"},
        ))
        steps.append(PlanStep(
            description="Find MACE training logs and evaluation artifacts",
            tool="glob_files",
            args={"base": "run_output", "pattern": "**/mace*"},
            optional=True,
        ))

    elif wf == "odsw_builder":
        steps.append(PlanStep(
            description="Load ODS-W builder/modeling QA rules",
            tool="science_rules",
            args={"domain": "odsw_builder"},
        ))
        steps.append(PlanStep(
            description="Inspect available ODS-W builder outputs",
            tool="glob_files",
            args={"base": "run_output", "pattern": "**/summary.json"},
            optional=True,
        ))

    else:
        # Unknown intent — let the agent reason freely with tools
        steps.append(PlanStep(
            description="Clarify user intent and determine appropriate simulation",
            tool="read_file",   # placeholder; agent will decide
            args={},
            optional=True,
        ))

    return SimulationPlan(goal=intent.goal or intent.raw_text, steps=steps)
