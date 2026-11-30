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
        with Vertical(classes="modal-dialog-compact"):
            yield Static(Text("✦ LocalSpace — Shortcuts & Accessibility", style="bold"), classes="modal-header")

            tbl = Table.grid(padding=(0, 3))
            tbl.add_column(style="bold cyan", width=16)
            tbl.add_column()
            rows = [
                ("1 / 2 / 3 / 4", "Switch tabs: Spaces · Running · Hardware · Models"),
                ("↑ ↓  or  j / k", "Browse AI Spaces catalog"),
                ("/", "Focus instant search bar"),
                ("i", "Toggle Installed Spaces filter"),
                ("t", "Cycle Theme (Tokyo Night · Catppuccin · High Contrast)"),
                ("r", "Refresh hardware & catalog status"),
                ("?", "Show / hide this help panel"),
                ("Esc", "Close active modal or clear search"),
                ("q", "Quit LocalSpace (stops managed servers cleanly)"),
            ]
            for k, desc in rows:
                tbl.add_row(k, desc)
            yield Static(tbl)

            cli_tip = Text()
            cli_tip.append("\nDirect CLI Commands:\n", style="bold")
            cli_tip.append("  localspace doctor", style="cyan")
            cli_tip.append("            Inspect hardware, CUDA & toolchain\n", style="dim")
            cli_tip.append("  localspace install <id>", style="cyan")
            cli_tip.append("      Zero-error isolated install\n", style="dim")
            cli_tip.append("  localspace run <id>", style="cyan")
            cli_tip.append("          Launch terminal studio or WebUI\n", style="dim")
            cli_tip.append("  localspace recipes add <url>", style="cyan")
            cli_tip.append(" Import community YAML recipes\n", style="dim")
            yield Static(cli_tip)

            with Horizontal(classes="modal-footer"):
                yield Button("Got it", id="btn-help-close", variant="primary")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-help-close":
            self.dismiss(None)
