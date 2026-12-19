"""Plan Wizard — interactive parameter elicitation for vague simulation requests.

Flow:
  User gives a vague request (or types /plan)
  → PlanWizardScreen shows a 2-panel layout:
      Left:  parameter checklist with status icons (✓ confirmed / ? pending / ○ optional)
      Right: current question + quick-choice buttons + free-text input
  → User confirms each parameter; pre-filled from heuristic parse when possible
  → "Run Simulation" button appears once all required params are set
  → Dismisses with (goal_string, params_dict) → handed back to SimulonApp
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, Input, Label, Static


# ------------------------------------------------------------------
# Parameter slot definition
# ------------------------------------------------------------------

@dataclass
class _Param:
    key: str
    label: str
    question: str
    hint: str = ""
    required: bool = True
    choices: list[str] | None = None
    default: Any = None
    value: Any = None
    confirmed: bool = False

    @property
    def display_value(self) -> str:
        v = self.value if self.value is not None else self.default
        return str(v) if v is not None else "—"

    @property
    def status_icon(self) -> str:
        if self.confirmed:
            return "[green]✓[/green]"
        if self.value is not None:
            return "[cyan]·[/cyan]"
        if not self.required:
            return "[dim]○[/dim]"
        return "[yellow]?[/yellow]"


def _make_params() -> list[_Param]:
    return [
        _Param(
            key="workflow", label="Simulation Type", required=True,
            choices=["tensile", "crack", "indent"],
            question="What type of simulation do you want to run?",
            hint="tensile = 拉伸测试    crack = 裂纹扩展    indent = 纳米压痕/硬度",
        ),
        _Param(
            key="material", label="Material", required=True,
            choices=["W", "ODS-W", "W-Re"],
            default="W",
            question="Which material system?",
            hint="W = pure tungsten (EAM)    ODS-W = oxide dispersion strengthened (MACE MLP)    W-Re = W-Re alloy (EAM)",
        ),
        _Param(
            key="orientation", label="Crystal Orientation", required=False,
            choices=["100", "110", "111", "custom"],
            default="100",
            question="Crystal orientation for loading / crack direction?",
            hint="[100] is the standard BCC tensile axis.  custom = supply your own .xyz structure file",
        ),
        _Param(
            key="temperature", label="Temperature (K)", required=False,
            default="300",
            question="Simulation temperature in Kelvin?",
            hint="300K = room temp    1000K = moderate    2000K+ = near-melting    Default: 300",
        ),
        _Param(
            key="steps", label="MD Steps", required=False,
            question="Number of MD time steps?  (leave blank for defaults)",
            hint="Defaults: tensile=200  crack=1000  indent=1000. Use smoke mode for a quick first test.",
        ),
        _Param(
            key="smoke", label="Quick Test (Smoke)", required=False,
            choices=["yes — quick sanity check", "no — full production run"],
            default="no",
            question="Run in smoke mode first? (~10% of steps, for fast validation before a long run)",
            hint="Recommended: yes for first run on a new config, no when you want production data",
        ),
    ]


# ------------------------------------------------------------------
# Trigger heuristic — call this to decide whether to auto-open wizard
# ------------------------------------------------------------------

_SIM_TRIGGER_WORDS = {
    # English
    "simulate", "simulation", "run", "tensile", "crack", "indent",
    "nanoindent", "md", "molecular", "dynamics", "fracture", "hardness",
    "mechanical", "material", "stress", "strain", "deformation", "behavior",
    "behaviour", "property", "test", "study", "investigate", "analyze",
    "high temperature", "temperature",
    # Chinese
    "模拟", "仿真", "拉伸", "裂纹", "压痕", "硬度", "断裂", "变形",
    "力学", "材料", "高温", "性能", "研究", "分析", "测试", "行为",
    "应力", "应变", "晶体", "钨", "金属",
}


def should_trigger_plan_wizard(text: str) -> bool:
    """Return True if text looks like a vague simulation request."""
    from ..agent.intent import _heuristic_parse
    t = text.lower()
    has_sim_word = any(w in t for w in _SIM_TRIGGER_WORDS)
    if not has_sim_word:
        return False
    # If heuristic can already determine workflow → no need for wizard
    intent = _heuristic_parse(text)
    return intent.workflow == "unknown"


# ------------------------------------------------------------------
# PlanWizardScreen
# ------------------------------------------------------------------

class PlanWizardScreen(Screen):
    """Interactive plan wizard for specifying simulation parameters."""

    CSS = """
    PlanWizardScreen { background: $background; }

    #plan-header {
        height: 1;
        background: $primary;
        color: $background;
        text-style: bold;
        content-align: center middle;
    }
    #plan-body { height: 1fr; }

    /* ---- left panel ---- */
    #plan-left {
        width: 32;
        border-right: solid $primary-darken-2;
        padding: 1 1;
    }
    #left-title {
        text-style: bold dim;
        margin-bottom: 1;
    }
    #param-list { height: 1fr; }

    /* ---- right panel ---- */
    #plan-right { width: 1fr; padding: 1 2; }
    #q-title { text-style: bold; color: $accent; margin-bottom: 1; }
    #q-hint  { color: $secondary; margin-bottom: 1; }
    #choices-row { height: auto; margin-bottom: 1; }
    .choice-btn { margin-right: 1; }
    #free-input { width: 1fr; margin-top: 1; }
    #action-row {
        height: 3;
        align: right middle;
        margin-top: 1;
    }

    /* ---- footer ---- */
    #plan-footer {
        height: 1;
        background: $surface;
        color: $secondary;
        content-align: center middle;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+r", "run_now", "Run"),
    ]

    def __init__(self, initial_text: str = ""):
        super().__init__()
        self._initial_text = initial_text
        self._params = _make_params()
        self._current_idx = 0
        self._prefill(initial_text)

    # ------------------------------------------------------------------
    # Pre-fill from heuristic parse
    # ------------------------------------------------------------------

    def _prefill(self, text: str) -> None:
        if not text.strip():
            return
        from ..agent.intent import _heuristic_parse
        intent = _heuristic_parse(text)

        _map = {
            "workflow":    intent.workflow if intent.workflow != "unknown" else None,
            "material":    intent.material if intent.material != "W" else None,
            "orientation": intent.orientation,
            "temperature": str(int(intent.temperature)) if intent.temperature else None,
            "smoke":       "yes — quick sanity check" if intent.smoke else None,
        }
        for p in self._params:
            v = _map.get(p.key)
            if v:
                p.value = v
                p.confirmed = True

        # Advance to first unresolved required param
        for i, p in enumerate(self._params):
            if not p.confirmed and p.required:
                self._current_idx = i
                return
        for i, p in enumerate(self._params):
            if not p.confirmed:
                self._current_idx = i
                return
        self._current_idx = len(self._params)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Static(" Plan Mode — Simulation Design", id="plan-header")
        with Horizontal(id="plan-body"):
            with Vertical(id="plan-left"):
                yield Static("PARAMETERS", id="left-title")
                yield Static("", id="param-list")
            with Vertical(id="plan-right"):
                yield Static("", id="q-title")
                yield Static("", id="q-hint")
                yield Horizontal(id="choices-row")
                yield Input(placeholder="Type your answer…", id="free-input")
                with Horizontal(id="action-row"):
                    yield Button("Skip", id="btn-skip", variant="default")
                    yield Button("Confirm →", id="btn-confirm", variant="primary")
                    yield Button("✓  Run Simulation", id="btn-run", variant="success")
        yield Static(
            " [dim]Tab[/dim] focus  [dim]Enter[/dim] confirm  [dim]Ctrl+R[/dim] run now  [dim]Esc[/dim] cancel",
            id="plan-footer",
        )

    def on_mount(self) -> None:
        self._refresh_left()
        self._show_question()

    # ------------------------------------------------------------------
    # Left panel update
    # ------------------------------------------------------------------

    def _refresh_left(self) -> None:
        lines = []
        for i, p in enumerate(self._params):
            icon = p.status_icon
            label = p.label
            val = p.display_value

            if i == self._current_idx:
                lines.append(f"[reverse] {icon}  {label:<22}[/reverse]")
                if val != "—":
                    lines.append(f"   [dim]→ {val}[/dim]")
            else:
                lines.append(f" {icon}  {label}")
                if (p.confirmed or p.value is not None) and val != "—":
                    lines.append(f"   [dim]{val}[/dim]")

        self.query_one("#param-list", Static).update("\n".join(lines))

    # ------------------------------------------------------------------
    # Right panel — show question for current param
    # ------------------------------------------------------------------

    def _show_question(self) -> None:
        if self._current_idx >= len(self._params):
            self._show_summary()
            return

        p = self._params[self._current_idx]

        self.query_one("#q-title", Static).update(p.question)
        self.query_one("#q-hint", Static).update(f"[dim]{p.hint}[/dim]" if p.hint else "")

        # Rebuild choice buttons
        row = self.query_one("#choices-row", Horizontal)
        row.remove_children()
        if p.choices:
            for c in p.choices:
                safe_id = "choice-" + c.replace(" ", "-").replace("—", "-").replace("/", "-")[:40]
                row.mount(Button(c, id=safe_id, classes="choice-btn"))

        # Pre-fill input
        inp = self.query_one("#free-input", Input)
        inp.display = True
        if p.value is not None:
            inp.value = str(p.value)
        elif p.default is not None:
            inp.value = str(p.default)
        else:
            inp.value = ""
        inp.placeholder = f"Type answer (default: {p.default})" if p.default else "Type your answer…"

        # Action buttons
        self.query_one("#btn-skip", Button).display = not p.required
        self.query_one("#btn-confirm", Button).display = True
        self.query_one("#btn-run", Button).display = self._all_required_done()

        inp.focus()

    def _show_summary(self) -> None:
        """All params done — show final summary."""
        self.query_one("#q-title", Static).update(
            "[bold green]Plan ready — review and run[/bold green]"
        )
        lines = []
        for p in self._params:
            val = p.display_value
            if val != "—":
                lines.append(f"[dim]{p.label}:[/dim] [bold]{val}[/bold]")
        self.query_one("#q-hint", Static).update("\n".join(lines))

        row = self.query_one("#choices-row", Horizontal)
        row.remove_children()

        self.query_one("#free-input", Input).display = False
        self.query_one("#btn-skip", Button).display = False
        self.query_one("#btn-confirm", Button).display = False
        self.query_one("#btn-run", Button).display = True
        self.query_one("#btn-run", Button).focus()

    # ------------------------------------------------------------------
    # Confirm / skip / advance
    # ------------------------------------------------------------------

    def _confirm_current(self, value: str | None = None) -> None:
        if self._current_idx >= len(self._params):
            return
        p = self._params[self._current_idx]

        # Resolve value: explicit → input field → default
        if value is None:
            value = self.query_one("#free-input", Input).value.strip()
        if not value and p.default is not None:
            value = str(p.default)
        if not value and p.required:
            return  # can't confirm a required param without a value

        if value:
            # For smoke: normalise to "yes"/"no"
            if p.key == "smoke":
                p.value = "yes" if value.startswith("yes") else "no"
            else:
                p.value = value
            p.confirmed = True

        self._advance()

    def _skip_current(self) -> None:
        if self._current_idx >= len(self._params):
            return
        p = self._params[self._current_idx]
        if not p.required:
            p.confirmed = True
            self._advance()

    def _advance(self) -> None:
        self._current_idx += 1
        # Skip already-confirmed params
        while (
            self._current_idx < len(self._params)
            and self._params[self._current_idx].confirmed
        ):
            self._current_idx += 1
        self._refresh_left()
        self._show_question()

    def _all_required_done(self) -> bool:
        return all(
            p.confirmed or p.value is not None or p.default is not None
            for p in self._params
            if p.required
        )

    # ------------------------------------------------------------------
    # Build result
    # ------------------------------------------------------------------

    def _build_result(self) -> dict | None:
        result = {}
        for p in self._params:
            v = p.value if p.value is not None else p.default
            if v is None:
                continue
            if p.key == "smoke":
                result["smoke"] = str(v).startswith("yes")
            elif p.key == "temperature":
                try:
                    result["temperature"] = float(str(v).replace("K", "").strip())
                except ValueError:
                    pass
            elif p.key == "steps":
                try:
                    result["steps"] = int(v)
                except (ValueError, TypeError):
                    pass
            else:
                result[p.key] = v
        return result if "workflow" in result else None

    def _build_goal(self, params: dict) -> str:
        wf   = params.get("workflow", "tensile")
        mat  = params.get("material", "W")
        ori  = params.get("orientation", "100")
        temp = params.get("temperature", 300)
        steps = params.get("steps")
        smoke = params.get("smoke", False)

        s = f"Run {mat} {wf} simulation on [{ori}] at {temp}K"
        if steps:
            s += f" for {steps} steps"
        if smoke:
            s += " (smoke mode)"
        return s

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id or ""
        if btn_id == "btn-confirm":
            self._confirm_current()
        elif btn_id == "btn-skip":
            self._skip_current()
        elif btn_id == "btn-run":
            self._do_run()
        elif btn_id.startswith("choice-"):
            # Use the button's label text as the chosen value
            self._confirm_current(str(event.button.label))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self._confirm_current(event.value.strip() or None)

    def _do_run(self) -> None:
        params = self._build_result()
        if not params:
            return
        goal = self._build_goal(params)
        self.dismiss((goal, params))

    def action_run_now(self) -> None:
        if self._all_required_done():
            self._do_run()

    def action_cancel(self) -> None:
        self.dismiss(None)
