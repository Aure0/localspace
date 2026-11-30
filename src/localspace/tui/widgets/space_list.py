"""Catalog list item card for Local Spaces."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.widgets import ListItem, Static

from localspace.recipes.schema import Recipe
from localspace.state import SpaceInstallState
from localspace.system.compat import CompatibilityReport

COMPAT_STYLES: dict[str, str] = {
    "runs_great": "bold green",
    "tight_fit": "bold yellow",
    "cpu_slow": "bold #e0af68",
    "unsupported": "bold red",
}


class SpaceListItem(ListItem):
    """Crisp two-line Space card with icon, install/running badge, and compatibility indicator."""

    def __init__(
        self,
        recipe: Recipe,
        state: SpaceInstallState,
        compat: CompatibilityReport,
        is_running: bool = False,
    ) -> None:
        super().__init__()
        self.recipe = recipe
        self.space_state = state
        self.compat = compat
        self.space_running = is_running

    def compose(self) -> ComposeResult:
        yield Static(self._render_card())

    def _render_card(self) -> Text:
        t = Text()
        # Line 1: Icon + Name + Install/Run status
        t.append(f"{self.recipe.icon} ", style="bold")
        t.append(self.recipe.name, style="bold")
        t.append("  ")
        if self.space_running:
            t.append("▶ RUNNING", style="bold green")
        elif self.space_state.status == "installed":
            t.append("✓ READY", style="green")
        elif self.space_state.status == "broken":
            t.append("! REPAIR", style="bold red")
        else:
            t.append("○", style="dim")

        # Line 2: Category + Compatibility pill
        t.append("\n")
        t.append(f"  {self.recipe.category.upper():<7}", style="dim")
        cstyle = COMPAT_STYLES.get(self.compat.level, "dim")
        t.append(f" {self.compat.badge_icon} {self.compat.badge_label}", style=cstyle)
        return t
