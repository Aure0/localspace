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
            tbl.add_column(style="bold cyan", width=18)
            tbl.add_column()
            rows = [
                ("1 / 2 / 3 / 4 / 5", "Tabs: Spaces · Running · Hardware · Models · Settings"),
                ("↑ ↓  or  j / k", "Browse Spaces list"),
                ("/", "Focus instant search bar"),
                ("f", "Toggle ★ Favorite on selected Space"),
                ("s", "Open ⚙ Per-Space Settings & Launch Profiles"),
                ("i", "Jump to ✓ Installed Spaces filter"),
                ("t", "Cycle Theme (Tokyo Night · Catppuccin · High Contrast)"),
                ("r", "Refresh catalog, hardware & settings"),
                ("?", "Show / hide this help panel"),
                ("Esc", "Close active modal"),
                ("q", "Quit LocalSpace (stops managed servers cleanly)"),
            ]
            for k, desc in rows:
                tbl.add_row(k, desc)
            yield Static(tbl)

            cli_tip = Text()
            cli_tip.append("\nDirect CLI Commands:\n", style="bold")
            cli_tip.append("  localspace list --grouped", style="cyan")
            cli_tip.append("    Browse all 55 Spaces by category\n", style="dim")
            cli_tip.append("  localspace config show", style="cyan")
            cli_tip.append("       Inspect & edit global/per-Space settings\n", style="dim")
            cli_tip.append("  localspace install <id>", style="cyan")
            cli_tip.append("      Zero-error isolated install\n", style="dim")
            cli_tip.append("  localspace run <id>", style="cyan")
            cli_tip.append("          Launch Studio or WebUI (--profile <name>)\n", style="dim")
            cli_tip.append("  localspace recipes fork <id>", style="cyan")
            cli_tip.append(" Fork any Space YAML into ~/.localspace/recipes\n", style="dim")
            yield Static(cli_tip)

            with Horizontal(classes="modal-footer"):
                yield Button("Got it", id="btn-help-close", variant="primary")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-help-close":
            self.dismiss(None)
