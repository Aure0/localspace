"""Catalog list item card for Local Spaces with crisp glyphs, favorites, settings, and fit badges."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.widgets import ListItem, Static

from localspace.recipes.schema import Recipe
from localspace.state import SpaceInstallState
from localspace.system.compat import CompatibilityReport
from localspace.tui.themes import CATEGORY_GLYPHS

COMPAT_STYLES: dict[str, str] = {
    "runs_great": "bold green",
    "tight_fit": "bold yellow",
    "cpu_slow": "bold #e0af68",
    "unsupported": "bold red",
}


class SpaceListItem(ListItem):
    """Crisp two-line Space card with star, category glyph, custom gear, status, and fit pill."""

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

    def set_favorite(self, is_favorite: bool) -> None:
        if self.is_favorite == is_favorite:
            return
        self.is_favorite = is_favorite
        if self.is_mounted:
            self.query_one(Static).update(self._render_card())

    def _render_card(self) -> Text:
        t = Text(no_wrap=True, overflow="ellipsis")
        # Line 1: Optional Star + Category Glyph + Name + Optional Gear + Compact Status
        if self.is_favorite:
            t.append("★ ", style="bold yellow")
        else:
            glyph = CATEGORY_GLYPHS.get(self.recipe.category, "•")
            t.append(f"{glyph} ", style="dim cyan")

        name = self.recipe.name
        max_len = 20 if self.has_custom_settings else 22
        if len(name) > max_len:
            name = name[: max_len - 1] + "…"
        t.append(name, style="bold")
        if self.has_custom_settings:
            t.append(" ⚙", style="cyan")
        if self.space_running:
            t.append(" ▶", style="bold green")
        elif self.space_state.status == "installed":
            t.append(" ✓", style="bold green")
        elif self.space_state.status == "broken":
            t.append(" !", style="bold red")

        # Line 2: Indented Category + Compatibility badge
        t.append("\n")
        t.append(f"  {self.recipe.category.upper():<6} ", style="dim")
        cstyle = COMPAT_STYLES.get(self.compat.level, "dim")
        t.append(f"{self.compat.badge_icon} {self.compat.badge_label}", style=cstyle)
        return t
