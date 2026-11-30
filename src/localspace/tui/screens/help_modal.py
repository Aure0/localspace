"""Keyboard shortcuts, accessibility, and CLI quick-reference overlay."""

from __future__ import annotations

from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static


class HelpModal(ModalScreen[None]):
    """Accessible keyboard navigation and CLI cheat sheet."""

    BINDINGS = [("escape", "dismiss", "Close"), ("?", "dismiss", "Close")]

    def compose(self) -> ComposeResult:
        tbl = Table.grid(padding=(0, 3))
        tbl.add_column(style="bold cyan", width=18, no_wrap=True)
        tbl.add_column()
        rows = [
            ("1 / 2 / 3 / 4 / 5", "Tabs: Spaces · Running · Hardware · Models · Settings"),
            ("↑ ↓  or  j / k", "Browse Spaces list"),
            ("/", "Focus instant search bar"),
            ("f", "Toggle ★ Favorite on selected Space"),
            ("s", "Open ⚙ Per-Space Settings & Launch Profiles"),
            ("i", "Toggle jump to ✓ Installed Spaces"),
            ("t", "Cycle Theme (Tokyo Night · Catppuccin · High Contrast)"),
            ("r", "Refresh catalog, hardware & settings"),
            ("?", "Show / hide this help panel"),
            ("Esc", "Close active modal"),
            ("q", "Quit LocalSpace (stops managed servers cleanly)"),
        ]
        for k, desc in rows:
            tbl.add_row(k, desc)

        cli_tbl = Table.grid(padding=(0, 3))
        cli_tbl.add_column(style="cyan", width=29, no_wrap=True)
        cli_tbl.add_column(style="dim")
        for cmd, desc in (
            ("localspace list --grouped", "Browse all 55 Spaces organized by category"),
            ("localspace config show", "Inspect & edit global or per-Space settings"),
            ("localspace install <id>", "Zero-error isolated hardware-aware install"),
            ("localspace run <id>", "Launch Studio or WebUI (--profile <name>)"),
            ("localspace recipes fork <id>", "Fork any Space YAML to ~/.localspace/recipes"),
        ):
            cli_tbl.add_row(cmd, desc)

        dialog = Vertical(
            Static(tbl),
            Static(Text("\nDirect CLI Commands", style="bold")),
            Static(cli_tbl),
            Horizontal(Button("Got it", id="btn-help-close", variant="primary"), classes="modal-footer"),
            classes="modal-dialog-compact",
        )
        dialog.border_title = "✦ LocalSpace — Shortcuts & Accessibility"
        dialog.border_subtitle = "Esc or ? to close"
        yield dialog

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-help-close":
            self.dismiss(None)
