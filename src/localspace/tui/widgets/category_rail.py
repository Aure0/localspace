"""Left-hand Category Rail widget for browsing 55+ Local Spaces by category."""

from __future__ import annotations

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.widgets import ListItem, ListView, Static

from localspace.recipes.loader import CATEGORY_META, CATEGORY_ORDER
from localspace.tui.themes import CATEGORY_GLYPHS

SPECIAL_FILTERS: tuple[tuple[str, str, str], ...] = (
    ("all", "All Spaces", "✦"),
    ("favorites", "Favorites", "★"),
    ("installed", "Installed", "✓"),
)

_RAIL_LABELS: dict[str, str] = {
    "all": "All Spaces",
    "favorites": "Favorites",
    "installed": "Installed",
    "llm": "LLMs & Chat",
    "image": "Image Gen",
    "vision": "Vision & Edit",
    "video": "Video & Motion",
    "speech": "Speech & Voice",
    "audio": "Audio & Music",
    "3d": "3D Generation",
    "ocr": "Docs & OCR",
    "agents": "Agents & RAG",
}


class CategoryRailItem(ListItem):
    """Compact category row with aligned universal glyph, full name, and right-aligned count."""

    def __init__(self, filter_key: str, icon: str, label: str, count: int) -> None:
        super().__init__()
        self.filter_key = filter_key
        self.icon = icon
        self.label_text = label
        self.count = count

    def compose(self) -> ComposeResult:
        yield Static(self._render_row(), classes="rail-row-label")

    def _render_row(self) -> Text:
        t = Text(no_wrap=True)
        glyph = CATEGORY_GLYPHS.get(self.filter_key, "•")
        name = _RAIL_LABELS.get(self.filter_key, self.label_text)
        icon_style = (
            "bold yellow"
            if self.filter_key == "favorites"
            else ("bold green" if self.filter_key == "installed" else "bold cyan")
        )
        t.append(f"{glyph} ", style=icon_style)
        t.append(
            f"{name:<14}",
            style="bold" if self.filter_key in ("all", "favorites", "installed") else "",
        )
        t.append(f" {self.count:>3}", style="dim")
        return t

    def update_count(self, count: int) -> None:
        if self.count == count:
            return
        self.count = count
        if self.is_mounted:
            self.query_one(Static).update(self._render_row())


class CategoryRail(ListView):
    """Interactive vertical category browser with live Space counts."""

    def __init__(self) -> None:
        super().__init__(id="category-rail")
        self._keys: list[str] = []

    def refresh_counts(self, counts: dict[str, int], active_key: str = "all") -> None:
        entries: list[tuple[str, str, str]] = list(SPECIAL_FILTERS)
        for cat in CATEGORY_ORDER:
            lbl, icon = CATEGORY_META[cat]
            entries.append((cat, lbl, icon))
        keys = [k for k, _, _ in entries]

        # Fast zero-flicker in-place count update when the 12 rows are already mounted
        if self._keys == keys and len(self.children) == len(entries):
            target_idx = 0
            for idx, (child, key) in enumerate(zip(self.children, keys, strict=False)):
                if isinstance(child, CategoryRailItem):
                    child.update_count(counts.get(key, 0))
                if key == active_key:
                    target_idx = idx
            if self.index != target_idx:
                self.index = target_idx
            return

        self._rebuild_rail(entries, dict(counts), active_key)

    @work(exclusive=True)
    async def _rebuild_rail(
        self,
        entries: list[tuple[str, str, str]],
        counts: dict[str, int],
        active_key: str,
    ) -> None:
        items: list[CategoryRailItem] = []
        keys: list[str] = []
        target_idx = 0
        for idx, (key, label, icon) in enumerate(entries):
            keys.append(key)
            items.append(CategoryRailItem(key, icon, label, counts.get(key, 0)))
            if key == active_key:
                target_idx = idx

        await self.clear()
        self._keys = keys
        if items:
            await self.extend(items)
            self.index = target_idx
