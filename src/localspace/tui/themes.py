"""Custom accessible and modern Textual themes for LocalSpace."""

from __future__ import annotations

from textual.theme import Theme

TOKYO_NIGHT = Theme(
    name="tokyo-night",
    primary="#7aa2f7",
    secondary="#bb9af7",
    accent="#7dcfff",
    foreground="#c0caf5",
    background="#1a1b26",
    surface="#24283b",
    panel="#292e42",
    success="#9ece6a",
    warning="#e0af68",
    error="#f7768e",
    dark=True,
)

CATPPUCCIN_MOCHA = Theme(
    name="catppuccin-mocha",
    primary="#89b4fa",
    secondary="#cba6f7",
    accent="#94e2d5",
    foreground="#cdd6f4",
    background="#1e1e2e",
    surface="#262638",
    panel="#313244",
    success="#a6e3a1",
    warning="#f9e2af",
    error="#f38ba8",
    dark=True,
)

HIGH_CONTRAST = Theme(
    name="high-contrast",
    primary="#5ce1e6",
    secondary="#ffd166",
    accent="#ffffff",
    foreground="#ffffff",
    background="#000000",
    surface="#0d0d0d",
    panel="#1a1a1a",
    success="#4ade80",
    warning="#facc15",
    error="#ff6b6b",
    dark=True,
)

THEMES: list[Theme] = [TOKYO_NIGHT, CATPPUCCIN_MOCHA, HIGH_CONTRAST]
THEME_ORDER: list[str] = [t.name for t in THEMES]
THEME_LABELS: dict[str, str] = {
    "tokyo-night": "Tokyo Night",
    "catppuccin-mocha": "Catppuccin Mocha",
    "high-contrast": "High Contrast",
}
