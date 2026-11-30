"""Catalog list item card for Local Spaces with favorite, custom-config, and compatibility badges."""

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
    """Crisp two-line Space card with star, icon, custom-settings marker, status, and fit pill."""

    def __init__(
        self,
        recipe: Recipe,
        state: SpaceInstallState,
        compat: CompatibilityReport,
        is_running: bool = False,
        is_favorite: bool = False,
        has_custom_settings: bool = False,
    ) -> None:
        super().__init__()
        self.recipe = recipe
        self.space_state = state
        self.compat = compat
        self.space_running = is_running
        self.is_favorite = is_favorite
        self.has_custom_settings = has_custom_settings

    def compose(self) -> ComposeResult:
        yield Static(self._render_card())

    def _render_card(self) -> Text:
        t = Text(no_wrap=True, overflow="ellipsis")
        # Line 1: Optional Star + Name + Optional Custom Gear + Compact Status
        if self.is_favorite:
            t.append("★ ", style="bold yellow")
        name = self.recipe.name
        max_len = 22 if self.is_favorite else 24
        if len(name) > max_len:
            name = name[: max_len - 1] + "…"
        t.append(name, style="bold")
        if self.has_custom_settings:
            t.append(" ⚙", style="cyan")
        t.append(" ")
        if self.space_running:
            t.append("▶", style="bold green")
        elif self.space_state.status == "installed":
            t.append("✓", style="bold green")
        elif self.space_state.status == "broken":
            t.append("!", style="bold red")
        else:
            t.append("○", style="dim")

        # Line 2: Category + Compatibility pill
        t.append("\n")
        t.append(f" {self.recipe.category.upper():<7}", style="dim")
        cstyle = COMPAT_STYLES.get(self.compat.level, "dim")
        t.append(f" {self.compat.badge_icon} {self.compat.badge_label}", style=cstyle)
        return t
