"""Goal Wizard — UI for configuring an autonomous goal-directed simulation campaign."""
from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, Input, Label, Select, Static

from ..agent.goal import GoalSpec


class GoalWizardScreen(Screen):
    """Setup screen for a /goal campaign.

    Dismisses with a GoalSpec (or None if cancelled).
    """

    CSS = """
    GoalWizardScreen { align: center middle; }

    #goal-box {
        width: 80;
        height: auto;
        border: solid $accent;
        background: $surface;
        padding: 1 2;
    }
    #goal-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    .field-label { color: $secondary; margin-top: 1; }
    #goal-desc   { width: 1fr; margin-bottom: 1; }
    #workflow-row { height: 3; margin-bottom: 1; }
    #material-row { height: 3; margin-bottom: 1; }
    #max-iter-row { height: 3; margin-bottom: 1; }
    .wf-btn, .mat-btn { margin-right: 1; }
    .wf-btn.selected  { background: $accent; color: $background; }
    .mat-btn.selected { background: $primary; color: $background; }
    #iter-input { width: 8; }
    #iter-hint  { color: $secondary; margin-left: 1; }
    #goal-hint  {
        color: $secondary;
        margin-bottom: 1;
        text-style: italic;
    }
    #btn-row { height: 3; align: right middle; margin-top: 1; }
    #btn-row Button { margin-left: 1; }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+s", "start", "Start"),
    ]

    def __init__(self, initial_text: str = ""):
        super().__init__()
        self._initial_text = initial_text
        self._workflow = "tensile"
        self._material = "W"
        # Pre-detect from text
        t = initial_text.lower()
        if "crack" in t or "裂纹" in t or "断裂" in t:
            self._workflow = "crack"
        elif "indent" in t or "压痕" in t or "硬度" in t:
            self._workflow = "indent"
        if "ods" in t:
            self._material = "ODS-W"
        elif "re" in t or "钨铼" in t:
            self._material = "W-Re"

    def compose(self) -> ComposeResult:
        with Vertical(id="goal-box"):
            yield Static("Goal Mode — Autonomous Simulation Campaign", id="goal-title")
            yield Static(
                "The agent will run repeated simulations, learn from each result, "
                "and self-adjust parameters until the goal is met.",
                id="goal-hint",
            )

            yield Label("Research Goal", classes="field-label")
            yield Input(
                value=self._initial_text,
                placeholder="e.g. Find how W[100] peak stress varies from 300K to 2000K",
                id="goal-desc",
            )

            yield Label("Simulation Type", classes="field-label")
            with Horizontal(id="workflow-row"):
                yield Button("tensile", id="wf-tensile", classes="wf-btn")
                yield Button("crack",   id="wf-crack",   classes="wf-btn")
                yield Button("indent",  id="wf-indent",  classes="wf-btn")

            yield Label("Material", classes="field-label")
            with Horizontal(id="material-row"):
                yield Button("W",     id="mat-W",     classes="mat-btn")
                yield Button("ODS-W", id="mat-ODS-W", classes="mat-btn")
                yield Button("W-Re",  id="mat-W-Re",  classes="mat-btn")

            yield Label("Max Iterations", classes="field-label")
            with Horizontal(id="max-iter-row"):
                yield Input(value="8", id="iter-input")
                yield Static(
                    " iterations  (agent stops early if goal is achieved)",
                    id="iter-hint",
                )

            with Horizontal(id="btn-row"):
                yield Button("Cancel", id="btn-cancel", variant="default")
                yield Button("Start Goal Loop →", id="btn-start", variant="success")

    def on_mount(self) -> None:
        self._highlight_selections()
        self.query_one("#goal-desc", Input).focus()

    def _highlight_selections(self) -> None:
        # Workflow buttons
        for wf in ("tensile", "crack", "indent"):
            btn = self.query_one(f"#wf-{wf}", Button)
            if wf == self._workflow:
                btn.add_class("selected")
            else:
                btn.remove_class("selected")
        # Material buttons
        for mat in ("W", "ODS-W", "W-Re"):
            safe = mat.replace("-", "-")
            btn = self.query_one(f"#mat-{safe}", Button)
            if mat == self._material:
                btn.add_class("selected")
            else:
                btn.remove_class("selected")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-cancel":
            self.dismiss(None)
        elif bid == "btn-start":
            self._do_start()
        elif bid.startswith("wf-"):
            self._workflow = bid[3:]
            self._highlight_selections()
        elif bid.startswith("mat-"):
            self._material = bid[4:]
            self._highlight_selections()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "goal-desc":
            self.query_one("#iter-input", Input).focus()
        else:
            self._do_start()

    def _do_start(self) -> None:
        desc = self.query_one("#goal-desc", Input).value.strip()
        if not desc:
            self.query_one("#goal-desc", Input).focus()
            return
        try:
            max_iter = int(self.query_one("#iter-input", Input).value.strip() or "8")
            max_iter = max(1, min(max_iter, 30))
        except ValueError:
            max_iter = 8

        goal = GoalSpec(
            description=desc,
            workflow=self._workflow,
            material=self._material,
            max_iterations=max_iter,
        )
        self.dismiss(goal)

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_start(self) -> None:
        self._do_start()
