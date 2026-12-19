"""SetupScreen — first-run / reconfigure screen for Simulon TUI."""
from __future__ import annotations

import threading
from typing import Optional

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Center, Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, Input, Label, Select, Static

# Preset API providers: (display_name, api_base, default_model, [preset_models])
_PRESETS: list[tuple[str, str, str, list[str]]] = [
    (
        "DeepSeek",
        "https://api.deepseek.com/v1",
        "deepseek-chat",
        [
            "deepseek-chat",
            "deepseek-reasoner",
            "deepseek-v4-flash",
            "deepseek-v4-pro",
            "deepseek-v3-0324",
        ],
    ),
    (
        "OpenAI",
        "https://api.openai.com/v1",
        "gpt-4o",
        ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "o1", "o1-mini", "o3-mini"],
    ),
    (
        "Moonshot",
        "https://api.moonshot.cn/v1",
        "moonshot-v1-8k",
        ["moonshot-v1-8k", "moonshot-v1-32k", "moonshot-v1-128k"],
    ),
    (
        "Qwen",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "qwen-max",
        ["qwen-max", "qwen-plus", "qwen-turbo", "qwen-long", "qwen-max-latest"],
    ),
    (
        "Custom",
        "",
        "",
        [],
    ),
]

_PRESET_NAMES = [p[0] for p in _PRESETS]

# Map preset name → preset tuple for fast lookup
_PRESET_MAP = {p[0]: p for p in _PRESETS}

_BANNER = """\
 ███████╗██╗███╗   ███╗██╗   ██╗██╗      ██████╗ ███╗   ██╗
 ██╔════╝██║████╗ ████║██║   ██║██║     ██╔═══██╗████╗  ██║
 ███████╗██║██╔████╔██║██║   ██║██║     ██║   ██║██╔██╗ ██║
 ╚════██║██║██║╚██╔╝██║██║   ██║██║     ██║   ██║██║╚██╗██║
 ███████║██║██║ ╚═╝ ██║╚██████╔╝███████╗╚██████╔╝██║ ╚████║
 ╚══════╝╚═╝╚═╝     ╚═╝ ╚═════╝ ╚══════╝ ╚═════╝ ╚═╝  ╚═══╝"""

_SELECT_BLANK = Select.BLANK


def _make_model_options(models: list[str]) -> list[tuple[str, str]]:
    return [(m, m) for m in models] if models else [("(none — fetch or type below)", "")]


class SetupScreen(Screen):
    """Full-screen setup/login form shown on first launch or /setup."""

    BINDINGS = [
        Binding("ctrl+c", "app.quit", "Quit", show=True),
        Binding("escape", "cancel",   "Cancel", show=True),
    ]

    CSS = """
    SetupScreen {
        align: center middle;
        background: $background;
    }
    #setup-box {
        width: 72;
        background: $surface;
        border: double $primary;
        padding: 1 3;
    }
    #banner-label {
        color: $primary;
        height: auto;
        text-align: center;
        padding-bottom: 1;
    }
    #subtitle {
        color: $secondary;
        text-align: center;
        height: auto;
        padding-bottom: 1;
    }
    .field-label {
        color: $text-muted;
        height: 1;
        margin-top: 1;
    }
    .field-input {
        width: 1fr;
        border: solid $primary;
        margin-bottom: 0;
    }
    #preset-select {
        width: 1fr;
        border: solid $secondary;
        margin-bottom: 0;
    }
    #model-row {
        height: auto;
        margin-bottom: 0;
    }
    #model-select {
        width: 1fr;
        border: solid $accent;
    }
    #btn-fetch {
        min-width: 10;
        margin-left: 1;
        background: $panel;
        border: solid $secondary;
    }
    #btn-fetch:hover { background: $secondary; color: $background; }
    #btn-fetch.fetching { background: $warning; color: $background; }
    #fetch-status {
        color: $text-muted;
        height: 1;
        margin-top: 0;
        text-align: left;
    }
    #model-custom-input {
        width: 1fr;
        border: solid $accent;
        margin-top: 0;
        display: none;
    }
    #model-custom-input.visible { display: block; }
    #error-msg {
        color: $error;
        height: 1;
        margin-top: 1;
        text-align: center;
        display: none;
    }
    #error-msg.visible { display: block; }
    #btn-row {
        height: auto;
        margin-top: 2;
        align: center middle;
    }
    #btn-save {
        background: $primary;
        color: $background;
        margin-right: 2;
        min-width: 14;
    }
    #btn-save:hover { background: $success; }
    #btn-cancel {
        background: $surface;
        border: solid $secondary;
        min-width: 10;
    }
    #btn-cancel:hover { background: $panel; }
    #hint {
        color: $text-muted;
        text-align: center;
        height: 1;
        margin-top: 1;
    }
    """

    def __init__(self, config, *, allow_cancel: bool = False):
        super().__init__()
        self._config = config
        self._allow_cancel = allow_cancel
        self._fetched_models: list[str] = []

    # ------------------------------------------------------------------ #
    # Compose                                                              #
    # ------------------------------------------------------------------ #
    def compose(self) -> ComposeResult:
        # Determine initial preset to show
        initial_preset = self._detect_preset(self._config.api_base)
        preset_models = _PRESET_MAP.get(initial_preset, _PRESETS[0])[3]
        current_model = self._config.model or (preset_models[0] if preset_models else "")

        with Center():
            with Vertical(id="setup-box"):
                yield Static(_BANNER, id="banner-label")
                yield Static("Molecular Dynamics Simulation Agent", id="subtitle")

                yield Label("Provider preset", classes="field-label")
                yield Select(
                    [(name, name) for name in _PRESET_NAMES],
                    value=initial_preset,
                    id="preset-select",
                )

                yield Label("API Base URL", classes="field-label")
                yield Input(
                    value=self._config.api_base or "https://api.deepseek.com/v1",
                    placeholder="https://api.deepseek.com/v1",
                    id="api-base-input",
                    classes="field-input",
                )

                yield Label("API Key", classes="field-label")
                yield Input(
                    value=self._config.api_key or "",
                    placeholder="sk-xxxxxxxxxxxxxxxx",
                    password=True,
                    id="api-key-input",
                    classes="field-input",
                )

                yield Label("Model", classes="field-label")
                with Horizontal(id="model-row"):
                    opts = _make_model_options(
                        preset_models if preset_models else ([current_model] if current_model else [])
                    )
                    yield Select(
                        opts,
                        value=current_model if current_model else _SELECT_BLANK,
                        id="model-select",
                        allow_blank=True,
                    )
                    yield Button("⟳ Fetch", id="btn-fetch")

                yield Static("[dim]Select from list or type a custom name below[/dim]", id="fetch-status")

                # Custom model name input (shown when Select value is blank/empty)
                yield Input(
                    value=current_model if current_model not in (
                        [m for m in preset_models] if preset_models else []
                    ) else "",
                    placeholder="Type custom model name…",
                    id="model-custom-input",
                    classes="field-input",
                )

                yield Static("", id="error-msg")

                with Horizontal(id="btn-row"):
                    yield Button("Save & Launch", id="btn-save", variant="primary")
                    if self._allow_cancel:
                        yield Button("Cancel", id="btn-cancel")

                yield Static("Tab · Enter to navigate · Esc to cancel", id="hint")

    def on_mount(self) -> None:
        self.query_one("#api-key-input", Input).focus()
        self._sync_custom_input_visibility()

    # ------------------------------------------------------------------ #
    # Preset selector                                                      #
    # ------------------------------------------------------------------ #
    def _detect_preset(self, api_base: str) -> str:
        for name, base, _, _ in _PRESETS:
            if base and api_base and api_base.startswith(base.rstrip("/v1").rstrip("/")):
                return name
        return "Custom" if api_base else "DeepSeek"

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "preset-select":
            self._apply_preset(str(event.value))
        elif event.select.id == "model-select":
            self._sync_custom_input_visibility()

    def _apply_preset(self, name: str) -> None:
        preset = _PRESET_MAP.get(name)
        if not preset:
            return
        _, base, default_model, models = preset
        if base:
            self.query_one("#api-base-input", Input).value = base
        # Rebuild model select options from preset list
        opts = _make_model_options(models)
        sel = self.query_one("#model-select", Select)
        sel.set_options(opts)
        if models:
            sel.value = models[0]
        else:
            sel.value = _SELECT_BLANK
        self.query_one("#fetch-status", Static).update(
            f"[dim]{len(models)} preset models loaded — click ⟳ Fetch to load from API[/dim]"
            if models else "[dim]No presets — click ⟳ Fetch to load models from API[/dim]"
        )
        self._sync_custom_input_visibility()

    # ------------------------------------------------------------------ #
    # Model fetch                                                          #
    # ------------------------------------------------------------------ #
    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-fetch":
            self._start_fetch()
        elif bid == "btn-save":
            self._save()
        elif bid == "btn-cancel":
            self.action_cancel()

    def _start_fetch(self) -> None:
        api_base = self.query_one("#api-base-input", Input).value.strip()
        api_key  = self.query_one("#api-key-input",  Input).value.strip()
        status   = self.query_one("#fetch-status", Static)
        btn      = self.query_one("#btn-fetch", Button)

        if not api_key:
            status.update("[red]Set API Key first before fetching models[/red]")
            self.query_one("#api-key-input", Input).focus()
            return
        if not api_base:
            status.update("[red]Set API Base URL first[/red]")
            return

        btn.label = "…"
        btn.add_class("fetching")
        btn.disabled = True
        status.update("[yellow]Fetching models from API…[/yellow]")

        t = threading.Thread(
            target=self._fetch_thread,
            args=(api_base, api_key),
            daemon=True,
        )
        t.start()

    def _fetch_thread(self, api_base: str, api_key: str) -> None:
        """Runs in a background thread — calls /v1/models and posts result."""
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key, base_url=api_base, timeout=10)
            page = client.models.list()
            model_ids = sorted(m.id for m in page.data)
            self.call_from_thread(self._on_fetch_done, model_ids, None)
        except Exception as exc:
            self.call_from_thread(self._on_fetch_done, None, str(exc))

    def _on_fetch_done(self, model_ids: Optional[list[str]], error: Optional[str]) -> None:
        btn    = self.query_one("#btn-fetch", Button)
        status = self.query_one("#fetch-status", Static)
        btn.label    = "⟳ Fetch"
        btn.disabled = False
        btn.remove_class("fetching")

        if error:
            status.update(f"[red]Fetch failed: {error[:100]}[/red]")
            return

        if not model_ids:
            status.update("[yellow]API returned no models[/yellow]")
            return

        self._fetched_models = model_ids
        opts = _make_model_options(model_ids)
        sel  = self.query_one("#model-select", Select)

        # Keep current selection if it's in the new list
        try:
            current = str(sel.value) if sel.value is not _SELECT_BLANK else ""
        except Exception:
            current = ""

        sel.set_options(opts)
        if current and current in model_ids:
            sel.value = current
        elif model_ids:
            sel.value = model_ids[0]

        status.update(f"[green]✓ Fetched {len(model_ids)} models[/green]")
        self._sync_custom_input_visibility()

    # ------------------------------------------------------------------ #
    # Custom input visibility                                              #
    # ------------------------------------------------------------------ #
    def _sync_custom_input_visibility(self) -> None:
        """Show the free-text custom input only when Select value is blank/empty."""
        try:
            sel = self.query_one("#model-select", Select)
            val = sel.value
            show = (val is _SELECT_BLANK) or (str(val) == "")
        except Exception:
            show = True
        custom = self.query_one("#model-custom-input", Input)
        if show:
            custom.add_class("visible")
            custom.focus()
        else:
            custom.remove_class("visible")

    # ------------------------------------------------------------------ #
    # Enter key navigation                                                 #
    # ------------------------------------------------------------------ #
    def on_input_submitted(self, event) -> None:
        field_order = ["api-base-input", "api-key-input", "model-custom-input"]
        cid = event.input.id
        if cid not in field_order:
            return
        idx = field_order.index(cid)
        if idx < len(field_order) - 1:
            self.query_one(f"#{field_order[idx + 1]}", Input).focus()
        else:
            self._save()

    # ------------------------------------------------------------------ #
    # Save                                                                 #
    # ------------------------------------------------------------------ #
    def _resolve_model(self) -> str:
        """Return the selected or custom-typed model name."""
        sel = self.query_one("#model-select", Select)
        val = sel.value
        if val is not _SELECT_BLANK and str(val):
            return str(val)
        # Fall back to the custom text input
        return self.query_one("#model-custom-input", Input).value.strip()

    def _save(self) -> None:
        api_base = self.query_one("#api-base-input", Input).value.strip()
        api_key  = self.query_one("#api-key-input",  Input).value.strip()
        model    = self._resolve_model()

        err = self.query_one("#error-msg", Static)
        if not api_key:
            err.update("API Key is required.")
            err.add_class("visible")
            self.query_one("#api-key-input", Input).focus()
            return
        if not api_base:
            err.update("API Base URL is required.")
            err.add_class("visible")
            self.query_one("#api-base-input", Input).focus()
            return
        if not model:
            err.update("Select or type a model name.")
            err.add_class("visible")
            return

        err.remove_class("visible")
        self._config.api_base = api_base
        self._config.api_key  = api_key
        self._config.model    = model
        self._config.save()
        self.dismiss(self._config)

    def action_cancel(self) -> None:
        if self._allow_cancel:
            self.dismiss(None)
