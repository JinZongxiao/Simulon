"""Simulon TUI theme."""
from textual.theme import Theme

SIMULON_THEME = Theme(
    name="simulon",
    dark=True,
    primary="#00d4aa",        # teal — thinking/active
    secondary="#4a9eff",      # blue — tool calls
    success="#00e676",        # green — pass
    warning="#ffb300",        # amber — warning
    error="#ff5252",          # red — fail
    accent="#ce93d8",         # purple — memory
    background="#0d1117",
    surface="#161b22",
    panel="#1c2128",
)
