"""Simulon Textual TUI application."""
from __future__ import annotations

import threading
import time
from typing import Optional

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.suggester import SuggestFromList
from textual.widgets import Button, Footer, Header, Input, Label, LoadingIndicator, Static

from ..agent.core import SimulationAgent
from ..agent.events import AgentEvent
from ..agent.goal import GoalRunner, GoalSpec
from ..config import SimulonConfig
from ..memory.schemas import SessionMemo
from .goal_wizard import GoalWizardScreen
from .setup import SetupScreen
from .plan_wizard import PlanWizardScreen, should_trigger_plan_wizard
from .theme import SIMULON_THEME
from .widgets import ChatLog, MemoryWidget, ThinkingPanel

_BANNER = """\
 ███████╗██╗███╗   ███╗██╗   ██╗██╗      ██████╗ ███╗   ██╗
 ██╔════╝██║████╗ ████║██║   ██║██║     ██╔═══██╗████╗  ██║
 ███████╗██║██╔████╔██║██║   ██║██║     ██║   ██║██╔██╗ ██║
 ╚════██║██║██║╚██╔╝██║██║   ██║██║     ██║   ██║██║╚██╗██║
 ███████║██║██║ ╚═╝ ██║╚██████╔╝███████╗╚██████╔╝██║ ╚████║
 ╚══════╝╚═╝╚═╝     ╚═╝ ╚═════╝ ╚══════╝ ╚═════╝ ╚═╝  ╚═══╝
 Molecular Dynamics Simulation Agent\
"""

# All slash commands with descriptions (for Tab completion + /help)
SLASH_COMMANDS: list[tuple[str, str]] = [
    ("/help",     "Show all available commands"),
    ("/clear",    "Clear the conversation log"),
    ("/config",   "Show current API / model configuration"),
    ("/sim-python","Switch simulation Python env: /sim-python <path>"),
    ("/setup",    "Re-run the API key setup wizard"),
    ("/plan",     "Open plan wizard: /plan [description]"),
    ("/goal",     "Autonomous goal loop: /goal [description]"),
    ("/runs",     "List recent simulation runs from memory"),
    ("/lessons",  "List lessons learned from failed runs"),
    ("/sessions", "List recent sessions"),
    ("/verify",   "Verify a simulation run directory: /verify <run_dir>"),
    ("/compact",  "Compact conversation history (summarize and trim)"),
    ("/status",   "Show current agent status and session info"),
    ("/cost",     "Show token usage for this session"),
    ("/smoke",    "Quick smoke test: /smoke tensile|crack|indent [orientation]"),
    ("/run",      "Run a simulation: /run tensile|crack|indent [options]"),
    ("/analyze",  "Analyze a run directory: /analyze <run_dir>"),
    ("/compare",  "Compare two run dirs: /compare <dir1> <dir2>"),
    ("/model",    "Switch model: /model <model_name>"),
    ("/switch",   "Interactive model/API switch wizard"),
    ("/tools",    "List all available agent tools"),
    ("/skills",   "List available skills"),
    ("/memory",   "Show full memory context injected into LLM"),
    ("/abort",    "Abort the current running task"),
]

_CMD_NAMES = [c[0] for c in SLASH_COMMANDS]


class _ConfirmScreen(ModalScreen):
    """Blocking confirmation dialog for high-risk shell commands."""

    CSS = """
    _ConfirmScreen {
        align: center middle;
    }
    #confirm-box {
        width: 70;
        height: auto;
        border: solid $warning;
        background: $surface;
        padding: 1 2;
    }
    #confirm-title { color: $warning; text-style: bold; }
    #confirm-cmd  { color: $text; margin: 1 0; }
    #confirm-reason { color: $secondary; margin-bottom: 1; }
    #confirm-buttons { height: 3; align: center middle; }
    #confirm-buttons Button { margin: 0 1; }
    """

    def __init__(self, command: str, reason: str):
        super().__init__()
        self._command = command
        self._reason = reason

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-box"):
            yield Label("High-risk command confirmation", id="confirm-title")
            yield Label(f"Command: {self._command[:120]}", id="confirm-cmd")
            yield Label(f"Reason: {self._reason[:120]}", id="confirm-reason")
            with Horizontal(id="confirm-buttons"):
                yield Button("Allow", variant="error", id="btn-allow")
                yield Button("Deny", variant="default", id="btn-deny")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "btn-allow")


class _AgentTask:
    """Wraps agent.run() in a background thread and posts events to the app."""

    def __init__(self, app: "SimulonApp", user_message: str, session: SessionMemo):
        self._app = app
        self._user_message = user_message
        self._session = session
        self._stopped = False

    def start(self) -> None:
        t = threading.Thread(target=self._run, daemon=True)
        t.start()

    def stop(self) -> None:
        self._stopped = True

    def _run(self) -> None:
        try:
            for event in self._app.agent.run(
                self._user_message,
                session=self._session,
                confirm_callback=self._confirm,
            ):
                if self._stopped:
                    break
                self._app.call_from_thread(self._app.handle_agent_event, event)
        except Exception as exc:
            self._app.call_from_thread(
                self._app.handle_agent_event,
                AgentEvent.error(str(exc))
            )
        self._app.call_from_thread(self._app._set_idle)

    def _confirm(self, command: str, reason: str) -> bool:
        """Show a modal confirm dialog and block until the user responds."""
        result_holder: list[bool] = []
        done_event = threading.Event()

        def _show():
            def _on_dismiss(allowed: bool) -> None:
                result_holder.append(bool(allowed))
                done_event.set()
            self._app.push_screen(_ConfirmScreen(command, reason), _on_dismiss)

        self._app.call_from_thread(_show)
        done_event.wait(timeout=120)  # 2-minute timeout → deny by default
        return result_holder[0] if result_holder else False


class _GoalTask:
    """Runs GoalRunner in a background thread."""

    def __init__(self, app: "SimulonApp", goal: GoalSpec, session: SessionMemo):
        self._app = app
        self._goal = goal
        self._session = session
        self._stopped = [False]   # mutable flag checked each iteration

    def start(self) -> None:
        t = threading.Thread(target=self._run, daemon=True)
        t.start()

    def stop(self) -> None:
        self._stopped[0] = True

    def _run(self) -> None:
        runner = GoalRunner(self._app.config)
        try:
            for event in runner.run(self._goal, self._session, self._stopped):
                self._app.call_from_thread(self._app.handle_agent_event, event)
        except Exception as exc:
            self._app.call_from_thread(
                self._app.handle_agent_event,
                AgentEvent.error(str(exc)),
            )
        self._app.call_from_thread(self._app._set_idle)


class SimulonApp(App):
    """Main Simulon TUI application."""

    TITLE = "Simulon — MD Simulation Agent"
    BINDINGS = [
        Binding("ctrl+c", "quit", "Quit"),
        Binding("ctrl+l", "clear_chat", "Clear"),
        Binding("ctrl+k", "abort_task", "Abort"),
        Binding("escape", "focus_input", "Focus"),
    ]
    CSS = """
    Screen { background: $background; }
    #banner { color: $primary; height: auto; padding: 0 1; }
    #main-layout { height: 1fr; }
    #left-panel { width: 1fr; }
    #thinking { height: 12; }
    #chat { height: 1fr; }
    #input-row { height: 3; padding: 0 1; }
    #user-input { width: 1fr; border: solid $primary; }
    #working-spinner {
        width: 4;
        height: 3;
        display: none;
    }
    #working-spinner.visible { display: block; }
    #cmd-hint {
        height: 1;
        color: $secondary;
        padding: 0 2;
        display: none;
    }
    #cmd-hint.visible { display: block; }
    """

    def __init__(self, config: SimulonConfig):
        super().__init__()
        self.config = config
        self.agent = SimulationAgent(config)
        self.session: Optional[SessionMemo] = None
        self._is_busy = False
        self._current_task: Optional[_AgentTask] = None
        self._current_goal_task: Optional[_GoalTask] = None
        self._active_goal: Optional[GoalSpec] = None
        self._token_usage: dict = {"prompt": 0, "completion": 0}
        self._response_buffer: str = ""   # buffers streaming text, written on done
        self._thinking_buffer: str = ""   # buffers thinking chunks, flushed as one block
        self._pending_messages: list[str] = []  # queued user messages while agent is busy

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(_BANNER, id="banner")
        with Horizontal(id="main-layout"):
            with Vertical(id="left-panel"):
                yield ThinkingPanel(id="thinking")
                yield ChatLog(id="chat")
                yield Static("", id="cmd-hint")
                with Horizontal(id="input-row"):
                    yield Input(
                        placeholder="Ask Simulon… or type / for commands (Tab to complete)",
                        id="user-input",
                        suggester=SuggestFromList(_CMD_NAMES, case_sensitive=False),
                    )
                    yield LoadingIndicator(id="working-spinner")
            yield MemoryWidget(id="memory")
        yield Footer()

    def on_mount(self) -> None:
        self.register_theme(SIMULON_THEME)
        self.theme = SIMULON_THEME.name
        self.session = self.agent.memory.new_session()
        chat = self.query_one("#chat", ChatLog)
        chat.write("Welcome to [bold]Simulon[/bold] — MD Simulation Agent")
        chat.write("Type your simulation goal, or [bold]/help[/bold] to see all commands.")
        # Show session ID in memory panel immediately
        self.query_one("#memory", MemoryWidget).set_session(
            self.session.session_id, self.session.goal
        )
        self.query_one("#user-input", Input).focus()

        # If not configured, push the setup screen immediately
        if not self.config.is_configured():
            self.push_screen(SetupScreen(self.config), self._on_setup_done)

    # ------------------------------------------------------------------ #
    # Setup screen callbacks                                               #
    # ------------------------------------------------------------------ #
    def _on_setup_done(self, cfg) -> None:
        """Called when SetupScreen dismisses."""
        if cfg is None:
            return  # user cancelled
        self.config = cfg
        self._rebuild_agent()
        chat = self.query_one("#chat", ChatLog)
        chat.write(f"[green]Config saved.[/green] Model: [bold]{cfg.model}[/bold]  API: {cfg.api_base}")
        self.query_one("#user-input", Input).focus()

    def _rebuild_agent(self) -> None:
        """Re-create the SimulationAgent after config changes."""
        self.agent = SimulationAgent(self.config)

    def _on_config_update(self, key: str, value: str) -> None:
        """Called from agent background thread when sim_python (or other config) is updated."""
        if key == "sim_python":
            self.config.sim_python = value
            # Also update the live agent so future sessions use it without full rebuild
            self.agent.config.sim_python = value

    # ------------------------------------------------------------------ #
    # Input events                                                         #
    # ------------------------------------------------------------------ #
    def on_input_changed(self, event: Input.Changed) -> None:
        """Show inline command hint when user types /."""
        hint = self.query_one("#cmd-hint", Static)
        val = event.value
        if val.startswith("/") and len(val) >= 2:
            matches = [c for c in SLASH_COMMANDS if c[0].startswith(val.split()[0])]
            if matches:
                cmd, desc = matches[0]
                hint.update(f"[dim]{cmd}[/dim]  {desc}")
                hint.add_class("visible")
                return
        hint.update("")
        hint.remove_class("visible")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if not text:
            return
        event.input.value = ""
        self.query_one("#cmd-hint", Static).remove_class("visible")

        if text.startswith("/"):
            self._handle_slash_command(text)
            return

        if self._is_busy:
            self._pending_messages.append(text)
            self.query_one("#thinking", ThinkingPanel).push_info(
                f"Queued ({len(self._pending_messages)}): {text[:60]}"
            )
            return

        # Auto-trigger plan wizard if the request is simulation-related but vague
        if should_trigger_plan_wizard(text):
            self.push_screen(PlanWizardScreen(text), self._on_plan_done)
            return

        self.query_one("#chat", ChatLog).add_user(text)
        self._start_agent_task(text)

    # ------------------------------------------------------------------ #
    # Plan wizard callback                                                 #
    # ------------------------------------------------------------------ #
    def _on_plan_done(self, result) -> None:
        """Called when PlanWizardScreen dismisses."""
        if result is None:
            return  # user cancelled
        goal, _params = result
        self.query_one("#chat", ChatLog).add_user(goal)
        if not self._is_busy:
            self._is_busy = True
            task = _AgentTask(self, goal, self.session)
            self._current_task = task
            task.start()

    def _start_agent_task(self, text: str) -> None:
        self._is_busy = True
        self.query_one("#working-spinner").add_class("visible")
        self.query_one("#user-input", Input).placeholder = "Working… (messages will be queued)"
        task = _AgentTask(self, text, self.session)
        self._current_task = task
        task.start()

    # ------------------------------------------------------------------ #
    # Goal loop                                                            #
    # ------------------------------------------------------------------ #
    def _on_goal_done(self, goal: GoalSpec | None) -> None:
        """Called when GoalWizardScreen dismisses."""
        if goal is None:
            return
        if self._is_busy:
            self.query_one("#thinking", ThinkingPanel).push_info(
                "Agent is busy. Abort current task first."
            )
            return
        chat = self.query_one("#chat", ChatLog)
        chat.add_user(
            f"[Goal] {goal.description} "
            f"({goal.material} {goal.workflow}, max {goal.max_iterations} iterations)"
        )
        self._is_busy = True
        self.query_one("#working-spinner").add_class("visible")
        self.query_one("#user-input", Input).placeholder = "Working… (messages will be queued)"
        self._active_goal = goal
        gt = _GoalTask(self, goal, self.session)
        self._current_goal_task = gt
        gt.start()

    # ------------------------------------------------------------------ #
    # Agent event handler                                                  #
    # ------------------------------------------------------------------ #
    def handle_agent_event(self, event: AgentEvent) -> None:
        thinking = self.query_one("#thinking", ThinkingPanel)
        chat = self.query_one("#chat", ChatLog)
        memory_w = self.query_one("#memory", MemoryWidget)

        # Flush accumulated thinking buffer whenever a non-thinking event arrives
        if event.type != "thinking" and self._thinking_buffer:
            thinking.push_thinking(self._thinking_buffer)
            self._thinking_buffer = ""

        if event.type == "thinking":
            # Accumulate chunks; flush on line breaks so we get paragraph-level writes
            self._thinking_buffer += event.text
            if "\n" in self._thinking_buffer:
                lines = self._thinking_buffer.split("\n")
                # Keep last (possibly incomplete) line in buffer
                for line in lines[:-1]:
                    if line.strip():
                        thinking.push_thinking(line)
                self._thinking_buffer = lines[-1]
        elif event.type == "text":
            # Buffer streaming tokens; write the full reply on done
            self._response_buffer += event.text
        elif event.type == "tool_call":
            thinking.push_tool_call(event.text, event.data.get("arguments", {}))
        elif event.type == "tool_result":
            thinking.push_tool_result(event.text, event.data.get("success", True))
        elif event.type == "verify":
            thinking.push_verify(
                event.data.get("workflow", ""),
                event.data.get("passed", False),
                event.text,
            )
        elif event.type == "plan":
            thinking.push_plan(event.data.get("steps", []))
            if self.session:
                memory_w.update_session(
                    self.session.session_id,
                    self.session.goal,
                    event.data.get("steps", []),
                    0,
                )
        elif event.type == "memory":
            thinking.push_memory(event.text)
            if event.data.get("kind") == "lesson":
                memory_w.increment_lessons()
        elif event.type == "error":
            thinking.push_error(event.text)
            if self.session:
                self.session.errors.append(event.text[-200:])
                self.agent.memory.update_session(self.session)
        elif event.type == "info":
            if event.text == "__auto_continue__":
                # Agent hit max_tool_rounds mid-task — auto-queue a continue turn
                self._pending_messages.insert(0, "Continue the task from where you left off.")
                thinking.push_info("Round limit reached mid-task. Auto-continuing…")
            else:
                chat.add_assistant_chunk(event.text)
        elif event.type == "iteration":
            # Goal loop: new iteration starting
            idx   = event.data.get("idx", 0)
            total = event.data.get("total", 0)
            thinking.push_info(f"[Goal {idx}/{total}] {event.data.get('reason', '')}")
            if self._active_goal:
                memory_w.update_goal_progress(
                    self._active_goal.goal_id,
                    self._active_goal.description,
                    idx, total,
                    self._active_goal.status,
                    self._active_goal.hypothesis,
                )
        elif event.type == "goal_status":
            achieved = event.data.get("achieved", False)
            hyp = event.data.get("hypothesis", "")
            if achieved:
                chat.add_assistant_chunk(f"Goal achieved. {event.text}")
                thinking.push_info(f"GOAL ACHIEVED: {event.text}")
            else:
                thinking.push_info(f"Progress: {event.text}")
            if self._active_goal and hyp:
                self._active_goal.hypothesis = hyp
                memory_w.update_goal_progress(
                    self._active_goal.goal_id,
                    self._active_goal.description,
                    self._active_goal.current_iteration,
                    self._active_goal.max_iterations,
                    self._active_goal.status,
                    hyp,
                )
        elif event.type == "done":
            # Flush buffered response as a single chat entry
            if self._response_buffer.strip():
                chat.add_assistant_chunk(self._response_buffer)
            self._response_buffer = ""
            # For goal loop, show final status in chat
            if event.text and event.text in ("achieved", "failed", "aborted"):
                status_color = {
                    "achieved": "green", "failed": "red", "aborted": "yellow"
                }.get(event.text, "white")
                chat.add_assistant_chunk(
                    f"Goal loop finished. Status: [{status_color}]{event.text}[/{status_color}]"
                )
                self._active_goal = None
            chat.add_separator()
            if event.data.get("usage"):
                u = event.data["usage"]
                self._token_usage["prompt"] += u.get("prompt", 0)
                self._token_usage["completion"] += u.get("completion", 0)

    def _set_idle(self) -> None:
        # Flush any leftover buffers if agent stopped without done event
        try:
            thinking = self.query_one("#thinking", ThinkingPanel)
            if self._thinking_buffer.strip():
                thinking.push_thinking(self._thinking_buffer)
        except Exception:
            pass
        self._thinking_buffer = ""
        if self._response_buffer.strip():
            try:
                self.query_one("#chat", ChatLog).add_assistant_chunk(self._response_buffer)
            except Exception:
                pass
        self._response_buffer = ""
        self._is_busy = False
        self._current_task = None
        # Hide spinner and restore placeholder
        try:
            self.query_one("#working-spinner").remove_class("visible")
            self.query_one("#user-input", Input).placeholder = (
                "Ask Simulon… or type / for commands (Tab to complete)"
            )
        except Exception:
            pass
        # Drain message queue — start next queued message if any
        if self._pending_messages:
            next_msg = self._pending_messages.pop(0)
            self.query_one("#chat", ChatLog).add_user(next_msg)
            if self._pending_messages:
                self.query_one("#thinking", ThinkingPanel).push_info(
                    f"{len(self._pending_messages)} message(s) still queued."
                )
            self._start_agent_task(next_msg)

    # ------------------------------------------------------------------ #
    # Actions                                                              #
    # ------------------------------------------------------------------ #
    def action_clear_chat(self) -> None:
        self.query_one("#chat", ChatLog).clear()
        self.agent.clear_history()

    def action_focus_input(self) -> None:
        self.query_one("#user-input", Input).focus()

    def action_abort_task(self) -> None:
        aborted = False
        if self._current_task:
            self._current_task.stop()
            self._current_task = None
            aborted = True
        if self._current_goal_task:
            self._current_goal_task.stop()
            self._current_goal_task = None
            self._active_goal = None
            aborted = True
        if aborted:
            self._is_busy = False
            self._pending_messages.clear()
            try:
                self.query_one("#working-spinner").remove_class("visible")
                self.query_one("#user-input", Input).placeholder = (
                    "Ask Simulon… or type / for commands (Tab to complete)"
                )
            except Exception:
                pass
            self.query_one("#thinking", ThinkingPanel).push_info("Task aborted. Message queue cleared.")

    # ------------------------------------------------------------------ #
    # Slash command dispatcher                                             #
    # ------------------------------------------------------------------ #
    def _handle_slash_command(self, text: str) -> None:
        thinking = self.query_one("#thinking", ThinkingPanel)
        chat = self.query_one("#chat", ChatLog)
        parts = text.split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        # ---- Meta / config ----
        if cmd == "/help":
            chat.write("[bold cyan]Simulon Commands:[/bold cyan]")
            for c, d in SLASH_COMMANDS:
                chat.write(f"  [bold]{c:<14}[/bold] {d}")

        elif cmd == "/config":
            cfg = self.config
            chat.write(f"[dim]model:[/dim]      {cfg.model}")
            chat.write(f"[dim]api_base:[/dim]   {cfg.api_base}")
            chat.write(f"[dim]key:[/dim]        {'[green]set[/green]' if cfg.api_key else '[red]NOT SET[/red]'}")
            chat.write(f"[dim]root:[/dim]       {cfg.simulon_root}")
            chat.write(f"[dim]memory:[/dim]     {cfg.memory_dir}")
            chat.write(f"[dim]sim_python:[/dim] {cfg.sim_python}")
            chat.write("[dim]Use /sim-python <path> to change the simulation Python env[/dim]")

        elif cmd == "/setup":
            self.push_screen(SetupScreen(self.config, allow_cancel=True), self._on_setup_done)

        elif cmd == "/plan":
            self.push_screen(PlanWizardScreen(arg), self._on_plan_done)

        elif cmd == "/goal":
            self.push_screen(GoalWizardScreen(arg), self._on_goal_done)

        elif cmd == "/sim-python":
            if not arg:
                chat.write(f"Current sim_python: [bold]{self.config.sim_python}[/bold]")
                chat.write("Usage: [bold]/sim-python <path>[/bold]  e.g. /sim-python /home/user/miniconda/envs/myenv/bin/python3")
            else:
                import os
                if not os.path.isfile(arg):
                    chat.write(f"[red]File not found: {arg}[/red]")
                else:
                    self.config.sim_python = arg
                    self.config.save()
                    self.agent.registry._specs  # keep registry, ctx is rebuilt per-call
                    chat.write(f"[green]sim_python updated to:[/green] {arg}")

        elif cmd == "/model":
            if not arg:
                chat.write(f"Current model: [bold]{self.config.model}[/bold]")
            else:
                self.config.model = arg
                self.config.save()
                self.agent.llm.model = arg
                chat.write(f"Model switched to [bold]{arg}[/bold]")

        elif cmd == "/switch":
            self.push_screen(SetupScreen(self.config, allow_cancel=True), self._on_setup_done)

        elif cmd == "/clear":
            self.action_clear_chat()

        elif cmd == "/abort":
            self.action_abort_task()

        elif cmd == "/cost":
            p = self._token_usage["prompt"]
            c = self._token_usage["completion"]
            chat.write(f"Token usage this session: prompt=[bold]{p}[/bold]  completion=[bold]{c}[/bold]  total=[bold]{p+c}[/bold]")

        elif cmd == "/status":
            busy = "[yellow]BUSY[/yellow]" if self._is_busy else "[green]IDLE[/green]"
            chat.write(f"Agent status: {busy}")
            if self.session:
                chat.write(f"Session: [bold]{self.session.session_id}[/bold]  goal: {self.session.goal[:60]}")
                if self.session.plan:
                    chat.write(f"Step {self.session.current_step + 1}/{len(self.session.plan)}: {self.session.plan[self.session.current_step] if self.session.current_step < len(self.session.plan) else 'done'}")

        elif cmd == "/compact":
            if self.session:
                # Trim errors to last 3, decisions to last 5
                self.session.errors = self.session.errors[-3:]
                self.session.user_decisions = self.session.user_decisions[-5:]
                self.agent.memory.update_session(self.session)
            chat.write("[green]Context compacted.[/green] Memory trimmed to most recent entries.")

        elif cmd == "/tools":
            chat.write("[bold cyan]Available tools:[/bold cyan]")
            for name in self.agent.registry.names():
                spec = self.agent.registry._specs[name]
                chat.write(f"  [bold]{name}[/bold] [{spec.risk_level.value}]  {spec.description[:60]}")

        elif cmd == "/skills":
            from ..skills import build_default_skill_registry
            sr = build_default_skill_registry()
            chat.write("[bold cyan]Available skills:[/bold cyan]")
            for name in sr.names():
                skill = sr.get(name)
                chat.write(f"  [bold]{name}[/bold]  {skill.description[:70]}")

        elif cmd == "/memory":
            if not self.session:
                chat.write("No active session.")
                return
            from ..memory.summarizer import build_context_block
            block = build_context_block(self.agent.memory, self.session)
            chat.write("[bold cyan]Memory context:[/bold cyan]")
            chat.write(block or "[dim](empty)[/dim]")

        # ---- Memory queries ----
        elif cmd == "/runs":
            runs = self.agent.memory.list_runs(limit=15)
            if not runs:
                chat.write("[dim]No runs recorded yet.[/dim]")
            else:
                chat.write("[bold cyan]Recent runs:[/bold cyan]")
                for r in runs:
                    status = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
                    chat.write(f"  [{r.run_id}] [bold]{r.workflow}[/bold]  {r.timestamp[:10]}  {status}  {r.run_dir[-40:]}")

        elif cmd == "/lessons":
            lessons = self.agent.memory.list_lessons(limit=10)
            if not lessons:
                chat.write("[dim]No lessons recorded yet.[/dim]")
            else:
                chat.write("[bold cyan]Lessons learned:[/bold cyan]")
                for l in lessons:
                    chat.write(f"  [{l.lesson_id}] [bold]{l.error_type}[/bold]  {l.timestamp[:10]}")
                    chat.write(f"    {l.avoid_strategy[:100]}")

        elif cmd == "/sessions":
            sessions = self.agent.memory.list_sessions(limit=10)
            if not sessions:
                chat.write("[dim]No sessions recorded.[/dim]")
            else:
                chat.write("[bold cyan]Recent sessions:[/bold cyan]")
                for s in sessions:
                    chat.write(f"  [{s.session_id}] {s.created_at[:10]}  {s.goal[:60]}")

        # ---- Simulation shortcuts ----
        elif cmd in ("/smoke", "/run"):
            # e.g. /smoke tensile 100  or  /run crack 110 800K
            smoke = (cmd == "/smoke")
            parts2 = arg.split()
            if not parts2:
                chat.write(f"Usage: {cmd} tensile|crack|indent [orientation] [temperature]")
                return
            wf = parts2[0].lower()
            orientation = parts2[1] if len(parts2) > 1 else "100"
            temperature = 300.0
            for p in parts2[2:]:
                import re
                m = re.match(r"(\d+(?:\.\d+)?)", p)
                if m:
                    temperature = float(m.group(1))
            goal = f"{'Smoke test' if smoke else 'Run'} {wf} on W[{orientation}] at {temperature}K"
            if smoke:
                goal += " (smoke mode)"
            if self._is_busy:
                thinking.push_info("Agent is busy.")
                return
            chat.add_user(goal)
            self._start_agent_task(goal)

        elif cmd == "/verify":
            if not arg:
                chat.write("[red]Usage: /verify <run_dir>[/red]")
                return
            d = arg.lower()
            if "tensile" in d:
                wf = "tensile"
            elif "crack" in d:
                wf = "crack"
            elif "indent" in d:
                wf = "indent"
            else:
                chat.write("[yellow]Cannot determine workflow — ensure dir name contains tensile/crack/indent[/yellow]")
                return
            from ..tools import ToolContext
            ctx = ToolContext(
                simulon_root=self.config.simulon_root,
                extra={"sim_python": self.config.sim_python},
            )
            result = self.agent.registry.execute("verify_simulation", {"workflow": wf, "run_dir": arg}, ctx)
            thinking.push_verify(wf, result.success, result.to_message_content()[:300])

        elif cmd == "/analyze":
            if not arg:
                chat.write("[red]Usage: /analyze <run_dir>[/red]")
                return
            from ..skills import build_default_skill_registry, SkillContext
            sr = build_default_skill_registry()
            d = arg.lower()
            wf = "tensile" if "tensile" in d else "crack" if "crack" in d else "indent"
            sc = SkillContext(simulon_root=self.config.simulon_root)
            out = sr.execute("analyze_run", {"run_dir": arg, "workflow": wf}, sc)
            chat.write(out)

        elif cmd == "/compare":
            dirs = arg.split()
            if len(dirs) < 2:
                chat.write("[red]Usage: /compare <dir1> <dir2>[/red]")
                return
            from ..skills import build_default_skill_registry, SkillContext
            sr = build_default_skill_registry()
            sc = SkillContext(simulon_root=self.config.simulon_root)
            out = sr.execute("compare_runs", {"run_dirs": dirs}, sc)
            chat.write(out)

        else:
            chat.write(f"[red]Unknown command: {cmd}[/red]  Type [bold]/help[/bold] for all commands.")
