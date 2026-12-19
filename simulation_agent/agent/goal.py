"""Goal-directed autonomous simulation loop.

A GoalRunner wraps SimulationAgent and drives it in a self-improving loop:

  while not achieved and iteration < max_iter:
    1. LLM decides next simulation params based on all previous results
    2. Run simulation  (delegates to SimulationAgent.run())
    3. Verify results
    4. LLM evaluates: goal achieved? what did we learn?
    5. Update hypothesis + lessons → feed into next iteration

The agent "self-evolves" because:
  - Every run result is visible to the LLM when planning the next one
  - Failed / suboptimal runs produce LessonRecords
  - Hypothesis is updated each iteration — captures growing physical insight
  - Parameters are chosen to maximally advance the goal, not just repeat defaults
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Generator, List, Optional

from ..config import SimulonConfig
from ..llm import LLMClient, LLMMessage
from ..memory import MemoryStore, RunRecord, LessonRecord
from ..memory.schemas import SessionMemo
from ..tools import ToolRegistry, ToolContext, build_default_registry
from .events import AgentEvent
from .prompts import GOAL_NEXT_RUN_PROMPT, GOAL_EVALUATE_PROMPT


# ------------------------------------------------------------------
# GoalSpec — persists the state of a goal campaign
# ------------------------------------------------------------------

@dataclass
class GoalSpec:
    goal_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    description: str = ""
    workflow: str = "tensile"       # tensile / crack / indent
    material: str = "W"
    max_iterations: int = 8
    current_iteration: int = 0
    status: str = "pending"         # pending / running / achieved / failed / aborted
    hypothesis: str = ""            # evolving physical model
    run_ids: List[str] = field(default_factory=list)
    run_summaries: List[dict] = field(default_factory=list)  # compact per-run record
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return {
            "goal_id": self.goal_id,
            "description": self.description,
            "workflow": self.workflow,
            "material": self.material,
            "max_iterations": self.max_iterations,
            "current_iteration": self.current_iteration,
            "status": self.status,
            "hypothesis": self.hypothesis,
            "run_ids": self.run_ids,
            "run_summaries": self.run_summaries,
            "created_at": self.created_at,
        }


# ------------------------------------------------------------------
# GoalRunner
# ------------------------------------------------------------------

class GoalRunner:
    """Autonomous goal-directed simulation loop."""

    def __init__(self, config: SimulonConfig):
        self.config = config
        self.llm = LLMClient(
            api_key=config.api_key,
            api_base=config.api_base,
            model=config.model,
        )
        self.memory = MemoryStore(config.memory_dir)
        self.registry = build_default_registry()

    # ----------------------------------------------------------------
    # Main entry point
    # ----------------------------------------------------------------

    def run(
        self,
        goal: GoalSpec,
        session: Optional[SessionMemo] = None,
        stopped_flag: Optional[list] = None,   # [False]; set [True] to abort
    ) -> Generator[AgentEvent, None, None]:
        """
        Drive the goal loop, yielding AgentEvents.
        stopped_flag is a mutable list; set stopped_flag[0] = True to abort.
        """
        if stopped_flag is None:
            stopped_flag = [False]

        goal.status = "running"
        ctx = ToolContext(
            simulon_root=self.config.simulon_root,
            memory_dir=self.config.memory_dir,
            session_id=session.session_id if session else goal.goal_id,
            extra={"sim_python": self.config.sim_python},
        )

        lessons_text = self._format_lessons()

        for iter_idx in range(1, goal.max_iterations + 1):
            if stopped_flag[0]:
                goal.status = "aborted"
                yield AgentEvent.info("Goal loop aborted by user.")
                break

            goal.current_iteration = iter_idx

            # ---- Step 1: decide next simulation ----
            yield AgentEvent.iteration(iter_idx, goal.max_iterations, "Planning next simulation…")

            try:
                run_params, updated_hyp = self._plan_next_run(goal, iter_idx, lessons_text)
            except Exception as exc:
                yield AgentEvent.error(f"Planning failed: {exc}")
                goal.status = "failed"
                break

            goal.hypothesis = updated_hyp
            yield AgentEvent.goal_status(
                achieved=False,
                assessment=f"Running: {run_params.get('reason', '')}",
                hypothesis=goal.hypothesis,
            )

            # ---- Step 2: run simulation ----
            tool_name = f"run_{goal.workflow}"
            run_args = {k: v for k, v in run_params.items()
                        if k not in ("reason", "updated_hypothesis") and v is not None}
            run_args["material"] = goal.material
            run_args.setdefault("smoke", False)

            yield AgentEvent.tool_call(tool_name, f"iter{iter_idx}", run_args)

            run_result = self.registry.execute(tool_name, run_args, ctx)
            yield AgentEvent.tool_result(tool_name, run_result.success, run_result.output)

            if not run_result.success:
                yield AgentEvent.error(f"Iteration {iter_idx} simulation failed: {run_result.output}")
                # Save lesson for the failure
                self._save_failure_lesson(goal, iter_idx, str(run_result.output))
                lessons_text = self._format_lessons()  # refresh
                continue  # try again next iteration

            run_data = run_result.output if isinstance(run_result.output, dict) else {}
            run_dir = run_data.get("output_dir", run_args.get("output_dir", ""))

            # ---- Step 3: verify ----
            verify_result = self.registry.execute(
                "verify_simulation",
                {"workflow": goal.workflow, "run_dir": run_dir},
                ctx,
            )
            vr_dict = verify_result.output if isinstance(verify_result.output, dict) else {}
            passed = vr_dict.get("passed", False)
            yield AgentEvent.verify(
                goal.workflow, passed,
                vr_dict.get("summary", ""),
                vr_dict.get("checks", []),
            )

            # ---- Step 4: save run record ----
            run_rec = RunRecord(
                run_id=str(uuid.uuid4())[:8],
                workflow=goal.workflow,
                run_dir=run_dir,
                params=run_args,
                backend="python_api",
                metrics=vr_dict.get("metrics", {}),
                verifier_result=vr_dict,
                passed=passed,
            )
            saved_run = self.memory.save_run(run_rec)
            goal.run_ids.append(saved_run.run_id)
            yield AgentEvent.memory_update("run", saved_run.run_id)

            # Compact summary for next iteration's context
            goal.run_summaries.append(self._compact_run_summary(
                iter_idx, run_args, run_data, vr_dict
            ))

            if not passed:
                self._save_failure_lesson(goal, iter_idx, vr_dict.get("summary", ""))
                lessons_text = self._format_lessons()

            # ---- Step 5: evaluate goal ----
            try:
                achieved, assessment, new_hyp = self._evaluate_goal(goal, iter_idx, vr_dict)
            except Exception as exc:
                achieved, assessment, new_hyp = False, f"Evaluation error: {exc}", goal.hypothesis

            goal.hypothesis = new_hyp
            yield AgentEvent.goal_status(
                achieved=achieved,
                assessment=assessment,
                hypothesis=new_hyp,
            )

            if achieved:
                goal.status = "achieved"
                yield AgentEvent.info(
                    f"Goal achieved after {iter_idx} iteration(s). {assessment}"
                )
                break
        else:
            # Max iterations reached
            goal.status = "failed"
            yield AgentEvent.info(
                f"Max iterations ({goal.max_iterations}) reached. "
                f"Current hypothesis: {goal.hypothesis}"
            )

        yield AgentEvent.done(goal.status)

    # ----------------------------------------------------------------
    # LLM: plan next run
    # ----------------------------------------------------------------

    def _plan_next_run(
        self, goal: GoalSpec, iter_idx: int, lessons_text: str
    ) -> tuple[dict, str]:
        """Ask LLM which parameters to use next. Returns (params_dict, updated_hypothesis)."""
        run_history = self._format_run_history(goal.run_summaries)

        prompt = GOAL_NEXT_RUN_PROMPT.format(
            goal_description=goal.description,
            material=goal.material,
            workflow=goal.workflow,
            iteration_idx=iter_idx,
            max_iterations=goal.max_iterations,
            run_history=run_history or "No completed runs yet.",
            hypothesis=goal.hypothesis or "No hypothesis yet — this is the first run.",
            lessons=lessons_text or "No lessons yet.",
        )

        resp = self.llm.chat([LLMMessage(role="user", content=prompt)])
        raw = resp.content.strip()

        # Extract JSON
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            raw = m.group(0)
        data = json.loads(raw)

        updated_hyp = data.pop("updated_hypothesis", goal.hypothesis)
        data.pop("reason", None)   # keep reason in run_args? no — remove for tool call
        reason = data.get("reason", "")
        # Re-attach reason for display (won't be passed to tool)
        return {**data, "reason": reason}, updated_hyp

    # ----------------------------------------------------------------
    # LLM: evaluate goal
    # ----------------------------------------------------------------

    def _evaluate_goal(
        self, goal: GoalSpec, iter_idx: int, latest_vr: dict
    ) -> tuple[bool, str, str]:
        """Returns (achieved, assessment, updated_hypothesis)."""
        run_history = self._format_run_history(goal.run_summaries)

        # Compact latest result
        latest_str = json.dumps({
            "passed": latest_vr.get("passed"),
            "summary": latest_vr.get("summary", ""),
            "metrics": latest_vr.get("metrics", {}),
        }, ensure_ascii=False, indent=2)

        prompt = GOAL_EVALUATE_PROMPT.format(
            goal_description=goal.description,
            iteration_idx=iter_idx,
            max_iterations=goal.max_iterations,
            run_history=run_history,
            latest_result=latest_str,
            hypothesis=goal.hypothesis or "No hypothesis yet.",
        )

        resp = self.llm.chat([LLMMessage(role="user", content=prompt)])
        raw = resp.content.strip()
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            raw = m.group(0)
        data = json.loads(raw)

        achieved = bool(data.get("achieved", False))
        assessment = data.get("assessment", "")
        new_hyp = data.get("updated_hypothesis", goal.hypothesis)
        return achieved, assessment, new_hyp

    # ----------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------

    def _compact_run_summary(
        self, iter_idx: int, params: dict, run_data: dict, vr: dict
    ) -> dict:
        """Build a compact dict for run history context."""
        return {
            "iter": iter_idx,
            "material": params.get("material", "W"),
            "orientation": params.get("orientation", "100"),
            "temperature_K": params.get("temperature", 300),
            "smoke": params.get("smoke", False),
            "passed": vr.get("passed", False),
            "summary": vr.get("summary", ""),
            "metrics": vr.get("metrics", {}),
            "output_dir": run_data.get("output_dir", ""),
        }

    def _format_run_history(self, summaries: list[dict]) -> str:
        if not summaries:
            return ""
        lines = []
        for s in summaries:
            status = "PASS" if s.get("passed") else "FAIL"
            metrics_str = ", ".join(
                f"{k}={v:.3g}" for k, v in (s.get("metrics") or {}).items()
            )
            lines.append(
                f"  iter {s['iter']}: {s['material']} [{s.get('orientation','100')}] "
                f"{s.get('temperature_K', '?')}K  {status}  {metrics_str}  "
                f"— {s.get('summary', '')[:80]}"
            )
        return "\n".join(lines)

    def _format_lessons(self) -> str:
        lessons = self.memory.list_lessons(limit=8)
        if not lessons:
            return ""
        return "\n".join(
            f"  [{l.error_type}] {l.avoid_strategy[:120]}" for l in lessons
        )

    def _save_failure_lesson(self, goal: GoalSpec, iter_idx: int, reason: str) -> None:
        try:
            lesson = LessonRecord(
                error_type=f"goal_{goal.workflow}_iter{iter_idx}",
                trigger_condition=f"goal={goal.goal_id}",
                root_cause=reason[:300],
                avoid_strategy=reason[:300],
                recommended_fix="Adjust parameters and retry.",
            )
            self.memory.save_lesson(lesson)
        except Exception:
            pass
