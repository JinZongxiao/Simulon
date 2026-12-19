"""Custom Textual widgets for Simulon TUI."""
from __future__ import annotations

import re

from textual.widgets import Static, RichLog
from rich.text import Text

from ..agent.events import AgentEvent


def _strip_md(text: str) -> str:
    """Strip common Markdown markers so plain text renders cleanly in RichLog."""
    # Remove ATX headers (## Heading → Heading)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Remove bold/italic markers (**word**, *word*, __word__, _word_)
    text = re.sub(r"\*{1,3}(.+?)\*{1,3}", r"\1", text)
    text = re.sub(r"_{1,3}(.+?)_{1,3}", r"\1", text)
    # Remove inline code `code`
    text = re.sub(r"`([^`\n]+)`", r"\1", text)
    # Remove fenced code blocks (``` ... ```)
    text = re.sub(r"```[^\n]*\n(.*?)```", r"\1", text, flags=re.DOTALL)
    # Remove leading bullet dash/asterisk/plus (- item → item)
    text = re.sub(r"^[\-\*\+]\s+", "", text, flags=re.MULTILINE)
    # Remove numbered list markers (1. item → item)
    text = re.sub(r"^\d+\.\s+", "", text, flags=re.MULTILINE)
    # Collapse 3+ blank lines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class ThinkingPanel(RichLog):
    """Scrollable log showing LLM thinking tokens and tool-call activity."""

    DEFAULT_CSS = """
    ThinkingPanel {
        height: 1fr;
        border: solid $primary;
        border-title-color: $primary;
        overflow-x: hidden;
    }
    """

    def on_mount(self) -> None:
        self.border_title = "Thinking"
        self.highlight = True
        self.markup = True
        self.wrap = True

    def push_thinking(self, text: str) -> None:
        self.write(Text(text, style="dim cyan"), scroll_end=True)

    def push_tool_call(self, name: str, args: dict) -> None:
        import json
        args_str = json.dumps(args, ensure_ascii=False)[:200]
        self.write(Text(f"⚙ {name}({args_str})", style="bold blue"), scroll_end=True)

    def push_tool_result(self, name: str, success: bool) -> None:
        icon = "✓" if success else "✗"
        style = "green" if success else "red"
        self.write(Text(f"{icon} {name} returned", style=style), scroll_end=True)

    def push_verify(self, workflow: str, passed: bool, summary: str) -> None:
        icon = "✓ PASS" if passed else "✗ FAIL"
        style = "bold green" if passed else "bold red"
        self.write(Text(f"[VERIFY {workflow.upper()}] {icon}: {summary}", style=style), scroll_end=True)

    def push_plan(self, steps: list[str]) -> None:
        for i, s in enumerate(steps):
            self.write(Text(f"  {i+1}. {s}", style="dim white"), scroll_end=True)

    def push_info(self, msg: str) -> None:
        self.write(Text(f"ℹ {msg}", style="yellow"), scroll_end=True)

    def push_error(self, msg: str) -> None:
        self.write(Text(f"✗ ERROR: {msg}", style="bold red"), scroll_end=True)

    def push_memory(self, msg: str) -> None:
        self.write(Text(f"◈ {msg}", style="magenta"), scroll_end=True)


class ChatLog(RichLog):
    """Main conversation log — user messages and LLM responses."""

    DEFAULT_CSS = """
    ChatLog {
        height: 1fr;
        border: solid $surface;
        border-title-color: $secondary;
        overflow-x: hidden;
    }
    """

    def on_mount(self) -> None:
        self.border_title = "Conversation"
        self.markup = True
        self.highlight = False
        self.wrap = True

    def add_user(self, text: str) -> None:
        from rich.text import Text as RText
        self.write(RText(f"You: {text}", style="bold white"), scroll_end=True)

    def add_assistant_chunk(self, text: str) -> None:
        """Write a complete assistant message (full buffered response, not streaming chunk)."""
        from rich.text import Text as RText
        text = _strip_md(text)
        self.write(RText("Simulon:", style="bold cyan"), scroll_end=True)
        for line in text.splitlines():
            self.write(RText(line or " ", style="white"), scroll_end=True)

    def add_separator(self) -> None:
        from rich.text import Text as RText
        self.write(RText("─" * 60, style="dim"), scroll_end=True)


class MemoryWidget(Static):
    """Right panel showing current session/run/lesson summary."""

    DEFAULT_CSS = """
    MemoryWidget {
        width: 30;
        border: solid $accent;
        border-title-color: $accent;
        padding: 0 1;
    }
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._session_id = ""
        self._goal = ""
        self._steps: list[str] = []
        self._current_step = 0
        self._last_run = ""
        self._lesson_count = 0

    def on_mount(self) -> None:
        self.border_title = "Memory"
        self._refresh_content()  # show idle state immediately

    def set_session(self, session_id: str, goal: str = "") -> None:
        """Called on app mount to show session ID even before any plan."""
        self._session_id = session_id
        self._goal = goal
        self._refresh_content()

    def update_session(self, session_id: str, goal: str, steps: list[str], current_step: int) -> None:
        self._session_id = session_id
        self._goal = goal
        self._steps = steps
        self._current_step = current_step
        self._refresh_content()

    def update_last_run(self, run_id: str, workflow: str, passed: bool) -> None:
        status = "PASS" if passed else "FAIL"
        self._last_run = f"[{run_id}] {workflow} {status}"
        self._refresh_content()

    def increment_lessons(self) -> None:
        self._lesson_count += 1
        self._refresh_content()

    def update_goal_progress(
        self,
        goal_id: str,
        description: str,
        iteration: int,
        max_iter: int,
        status: str,
        hypothesis: str,
    ) -> None:
        """Show goal loop progress instead of plan steps."""
        self._session_id = goal_id
        self._goal = description
        self._steps = []  # clear plan steps
        self._last_run = f"iter {iteration}/{max_iter}  [{status}]"
        # Store hypothesis as a note (reuse _lesson_count field cleverly)
        # Actually store it directly
        self._hypothesis = hypothesis
        self._refresh_content()

    def _refresh_content(self) -> None:
        lines = []
        if self._session_id:
            lines.append(f"[dim]Session[/]\n{self._session_id[:16]}")
        if self._goal:
            goal = self._goal[:36] + ("…" if len(self._goal) > 36 else "")
            lines.append(f"\n[dim]Goal[/]\n{goal}")
        if self._steps:
            lines.append("\n[dim]Plan[/]")
            for i, s in enumerate(self._steps):
                prefix = "▶" if i == self._current_step else ("✓" if i < self._current_step else "○")
                style = "bold green" if i < self._current_step else ("bold cyan" if i == self._current_step else "dim")
                lines.append(f"[{style}]{prefix}[/] {s[:26]}")
        if self._last_run:
            lines.append(f"\n[dim]Last run[/]\n{self._last_run}")
        # Show evolving hypothesis if present
        hyp = getattr(self, "_hypothesis", "")
        if hyp:
            short = hyp[:80] + ("…" if len(hyp) > 80 else "")
            lines.append(f"\n[dim]Hypothesis[/]\n[italic]{short}[/italic]")
        if self._lesson_count:
            lines.append(f"\n[dim]Lessons[/] {self._lesson_count} saved")
        if not lines:
            lines.append("[dim]No active session.[/]\nType a message to start.")
        self.update("\n".join(lines))
