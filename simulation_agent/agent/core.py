"""SimulationAgent — main agent class orchestrating intent → plan → execute → verify → learn."""
from __future__ import annotations

import json
import traceback
import uuid
from datetime import datetime, timezone
from typing import Generator, List, Optional

from ..config import SimulonConfig
from ..llm import LLMClient, LLMMessage, LLMResponse, LLMToolCall
from ..memory import MemoryStore, RunRecord, LessonRecord, build_context_block
from ..memory.schemas import SessionMemo
from ..tools import ToolRegistry, ToolContext, build_default_registry
from .events import AgentEvent
from .intent import parse_intent, SimulationIntent
from .planner import build_plan
from .prompts import build_system_prompt


class SimulationAgent:
    """
    Core simulation agent.
    Usage:
        agent = SimulationAgent(config)
        for event in agent.run(user_message, session_memo):
            handle(event)
    """

    # When history exceeds this many turns, compact the older portion via LLM.
    COMPACT_TRIGGER_TURNS = 10
    # How many recent turns to keep verbatim after compaction.
    COMPACT_KEEP_RECENT = 4
    # Hard limit: rough character count above which we force compaction.
    COMPACT_CHAR_THRESHOLD = 24_000

    def __init__(self, config: SimulonConfig):
        self.config = config
        self.llm = LLMClient(
            api_key=config.api_key,
            api_base=config.api_base,
            model=config.model,
        )
        self.memory = MemoryStore(config.memory_dir)
        self.registry = build_default_registry()
        self.max_rounds = config.max_tool_rounds
        # Persistent conversation history (system prompt excluded).
        # May start with a compaction-summary injected as a system-style user message.
        self._history: List[LLMMessage] = []
        self._compact_summary: str = ""  # running LLM-generated summary of compacted turns

    def clear_history(self) -> None:
        """Wipe conversation history and compact summary (called on /clear)."""
        self._history.clear()
        self._compact_summary = ""

    def _history_char_count(self) -> int:
        return sum(len(m.content or "") for m in self._history)

    def _turn_count(self) -> int:
        return sum(1 for m in self._history if m.role == "user")

    def _maybe_compact(self) -> None:
        """If history is large, ask the LLM to summarise the oldest portion."""
        if (self._turn_count() < self.COMPACT_TRIGGER_TURNS
                and self._history_char_count() < self.COMPACT_CHAR_THRESHOLD):
            return

        # Find the split point: keep only the last COMPACT_KEEP_RECENT user turns verbatim.
        user_indices = [i for i, m in enumerate(self._history) if m.role == "user"]
        if len(user_indices) <= self.COMPACT_KEEP_RECENT:
            return  # not enough to compact

        keep_from = user_indices[-self.COMPACT_KEEP_RECENT]
        to_compact = self._history[:keep_from]
        to_keep    = self._history[keep_from:]

        # Build a text representation of what we are about to compact.
        lines = []
        if self._compact_summary:
            lines.append(f"[Previous summary]\n{self._compact_summary}\n")
        for m in to_compact:
            role = m.role.upper()
            content = (m.content or "")[:600]  # cap each message in the summary request
            lines.append(f"{role}: {content}")
        history_text = "\n".join(lines)

        prompt = (
            "You are summarising an ongoing conversation between a user and Simulon, "
            "an MD simulation agent, so that older context can be compressed.\n\n"
            "Summarise the following conversation segment in 200 words or fewer. "
            "Preserve: simulation parameters used, key results (yield stress, crack behaviour, etc.), "
            "errors encountered and how they were fixed, and any decisions the user made.\n\n"
            f"{history_text}"
        )
        try:
            resp = self.llm.chat([LLMMessage(role="user", content=prompt)])
            self._compact_summary = resp.content.strip()
        except Exception:
            # If compaction fails, just drop the oldest half to stay within limits.
            self._compact_summary = "(summary unavailable)"

        self._history = to_keep

    # ------------------------------------------------------------------ #
    # Public entry point                                                   #
    # ------------------------------------------------------------------ #
    def run(
        self,
        user_message: str,
        session: Optional[SessionMemo] = None,
        confirm_callback=None,
    ) -> Generator[AgentEvent, None, None]:
        """
        Async generator yielding AgentEvents.
        Drives the full intent → plan → tool-calling loop.
        """
        if session is None:
            session = self.memory.new_session(goal=user_message)

        # Update session goal
        session.goal = user_message
        self.memory.update_session(session)

        # Build context-aware system prompt
        memory_context = build_context_block(self.memory, session)
        system_prompt = build_system_prompt(memory_context)

        # Tool context
        ctx = ToolContext(
            simulon_root=self.config.simulon_root,
            memory_dir=self.config.memory_dir,
            session_id=session.session_id,
            confirm_callback=confirm_callback,
            extra={
                "sim_python": self.config.sim_python,
                # Callback so update_sim_python tool can update the live config object
                "_on_config_update": self._handle_config_update,
            },
        )

        # Parse intent (best-effort; main intelligence is in the LLM loop)
        try:
            intent = parse_intent(user_message, self.llm)
        except Exception:
            intent = SimulationIntent(raw_text=user_message)

        # Build plan for session memo display
        if intent.is_simulation_request:
            plan = build_plan(intent)
            session.plan = [s.description for s in plan.steps]
            session.current_step = 0
            self.memory.update_session(session)
            yield AgentEvent.plan(session.plan)

        # Clarification needed?
        if intent.needs_clarification and intent.clarification_question:
            yield AgentEvent.info(intent.clarification_question)
            return

        # ---- Main LLM tool-calling loop ---- #
        # Append new user message, compact if needed, then build full messages list.
        self._history.append(LLMMessage(role="user", content=user_message))
        self._maybe_compact()

        # If we have a compact summary, inject it right after system as a pseudo-context block.
        history_prefix: List[LLMMessage] = []
        if self._compact_summary:
            history_prefix = [
                LLMMessage(role="user",      content=f"[Conversation summary so far]\n{self._compact_summary}"),
                LLMMessage(role="assistant", content="Understood. I have context of our previous work."),
            ]

        messages: List[LLMMessage] = [
            LLMMessage(role="system", content=system_prompt),
            *history_prefix,
            *self._history,
        ]
        # Start index of messages appended this turn (after system + prefix + existing history).
        _turn_start = len(messages)
        tools_schema = self.registry.schema()

        last_run_dir: Optional[str] = None
        last_workflow: Optional[str] = None
        run_result_data: dict = {}

        for round_idx in range(self.max_rounds):
            # Stream LLM response
            thinking_buf = ""
            text_buf = ""
            llm_response: Optional[LLMResponse] = None

            try:
                stream_gen = self.llm.stream_chat(messages, tools=tools_schema)
                try:
                    while True:
                        chunk = next(stream_gen)
                        if chunk["type"] == "thinking":
                            thinking_buf += chunk["text"]
                            yield AgentEvent.thinking(chunk["text"])
                        elif chunk["type"] == "text":
                            text_buf += chunk["text"]
                            yield AgentEvent.text_chunk(chunk["text"])
                        elif chunk["type"] == "tool_call":
                            yield AgentEvent.tool_call(
                                chunk["name"], chunk["id"], chunk["arguments"]
                            )
                except StopIteration as si:
                    llm_response = si.value
            except Exception as exc:
                yield AgentEvent.error(f"LLM error: {exc}")
                break

            if llm_response is None:
                yield AgentEvent.error("LLM stream ended without a response")
                break

            # Add assistant message (preserve reasoning_content for DeepSeek thinking mode)
            assistant_msg = LLMMessage(
                role="assistant",
                content=llm_response.content,
                reasoning_content=llm_response.thinking or None,
            )
            if llm_response.tool_calls:
                assistant_msg.tool_calls = [
                    {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                    for tc in llm_response.tool_calls
                ]
            messages.append(assistant_msg)

            # No tool calls → done
            if not llm_response.tool_calls:
                break

            # Execute tool calls
            for tc in llm_response.tool_calls:
                result = self.registry.execute(tc.name, tc.arguments, ctx)
                yield AgentEvent.tool_result(tc.name, result.success, result.output)

                # When sim_python is updated, record it in session so next turn remembers
                if tc.name == "update_sim_python" and result.success:
                    new_path = (result.output or {}).get("sim_python", "")
                    if new_path and session:
                        note = f"sim_python updated to {new_path}"
                        session.user_decisions.append(note)
                        self.memory.update_session(session)
                    yield AgentEvent.info(
                        f"sim_python updated to {new_path}. Retrying simulation now."
                    )

                # Track run dir and workflow for auto-verify and memory
                if tc.name in ("run_tensile", "run_crack", "run_indent") and result.success:
                    workflow_map = {"run_tensile": "tensile", "run_crack": "crack", "run_indent": "indent"}
                    last_workflow = workflow_map[tc.name]
                    run_result_data = result.output if isinstance(result.output, dict) else {}
                    # output_dir from result or args
                    last_run_dir = run_result_data.get("output_dir") or tc.arguments.get("output_dir", "")

                # If verify_simulation ran, parse and emit verify event + save to memory
                if tc.name == "verify_simulation" and result.success and isinstance(result.output, dict):
                    vr = result.output
                    passed = vr.get("passed", False)
                    summary = vr.get("summary", "")
                    checks = vr.get("checks", [])
                    workflow = vr.get("workflow", last_workflow or "unknown")
                    yield AgentEvent.verify(workflow, passed, summary, checks)

                    # Save RunRecord
                    run_rec = RunRecord(
                        run_id=str(uuid.uuid4())[:8],
                        workflow=workflow,
                        run_dir=last_run_dir or tc.arguments.get("run_dir", ""),
                        params=intent.other_params if intent else {},
                        backend="python_api",
                        metrics=vr.get("metrics", {}),
                        verifier_result=vr,
                        report_path=run_result_data.get("report", ""),
                        passed=passed,
                    )
                    saved_run = self.memory.save_run(run_rec)
                    yield AgentEvent.memory_update("run", saved_run.run_id)

                    # If failed, save lesson via LLM
                    if not passed:
                        yield from self._extract_and_save_lesson(
                            workflow, vr, run_rec.run_id, messages
                        )

                # Add tool result to message history
                messages.append(LLMMessage(
                    role="tool",
                    content=result.to_message_content(),
                    tool_call_id=tc.id,
                ))

            # Update session step
            session.current_step = min(session.current_step + 1, len(session.plan))
            self.memory.update_session(session)

        # Persist this turn's assistant + tool messages back into rolling history.
        self._history.extend(messages[_turn_start:])

        # If we hit the round limit while the agent was still making tool calls,
        # it got cut off mid-task.  Signal the TUI to auto-continue.
        last_assistant = next(
            (m for m in reversed(messages) if m.role == "assistant"), None
        )
        if last_assistant and getattr(last_assistant, "tool_calls", None):
            yield AgentEvent.info("__auto_continue__")

        yield AgentEvent.done()

    # ------------------------------------------------------------------ #
    # Config update callback                                               #
    # ------------------------------------------------------------------ #
    def _handle_config_update(self, key: str, value: str) -> None:
        """Called by update_sim_python tool to update the live config object."""
        if key == "sim_python":
            self.config.sim_python = value

    # ------------------------------------------------------------------ #
    # Lesson extraction                                                    #
    # ------------------------------------------------------------------ #
    def _extract_and_save_lesson(
        self,
        workflow: str,
        verifier_result: dict,
        run_id: str,
        messages: List[LLMMessage],
    ) -> Generator[AgentEvent, None, None]:
        """Ask the LLM to summarize what went wrong and save a lesson."""
        failed_checks = [c for c in verifier_result.get("checks", []) if not c.get("passed", True)]
        if not failed_checks:
            return

        checks_text = "\n".join(
            f"- {c['name']}: {c['message']} (value={c.get('value')}, threshold={c.get('threshold')})"
            for c in failed_checks[:10]
        )
        lesson_prompt = (
            f"The {workflow} simulation failed verification. Failed checks:\n{checks_text}\n\n"
            "In 3-4 sentences, explain: (1) what likely went wrong, "
            "(2) the root cause, (3) how to avoid it next time. "
            "Be specific about physical parameters."
        )
        try:
            resp = self.llm.chat([LLMMessage(role="user", content=lesson_prompt)])
            analysis = resp.content.strip()
            lesson = LessonRecord(
                error_type=f"{workflow}_verify_fail",
                trigger_condition=", ".join(c["name"] for c in failed_checks[:3]),
                root_cause=analysis,
                avoid_strategy=analysis,
                recommended_fix=verifier_result.get("recommendations", [""])[0] if verifier_result.get("recommendations") else "",
                related_run_id=run_id,
            )
            saved = self.memory.save_lesson(lesson)
            yield AgentEvent.memory_update("lesson", saved.lesson_id)
        except Exception:
            pass
