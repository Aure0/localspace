"""Left-hand Category Rail widget for browsing 55+ Local Spaces by category."""

from __future__ import annotations

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.widgets import ListItem, ListView, Static

from localspace.recipes.loader import CATEGORY_META, CATEGORY_ORDER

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

_RAIL_GLYPHS: dict[str, str] = {
    "all": "✦",
    "favorites": "★",
    "installed": "✓",
    "llm": "▸",
    "image": "◈",
    "vision": "◎",
    "video": "▶",
    "speech": "♪",
    "audio": "♫",
    "3d": "◇",
    "ocr": "▤",
    "agents": "❖",
}


class CategoryRailItem(ListItem):
    """Compact category row with aligned glyph, full name, and right-aligned count badge."""

    def __init__(self, filter_key: str, icon: str, label: str, count: int) -> None:
        super().__init__()
        self.filter_key = filter_key
        self.icon = icon
        self.label_text = label
        self.count = count

    def compose(self) -> ComposeResult:
        t = Text()
        glyph = _RAIL_GLYPHS.get(self.filter_key, "•")
        name = _RAIL_LABELS.get(self.filter_key, self.label_text)
        icon_style = (
            "bold yellow"
            if self.filter_key == "favorites"
            else ("bold green" if self.filter_key == "installed" else "bold cyan")
        )
        t.append(f"{glyph} ", style=icon_style)
        t.append(
            f"{name:<15}",
            style="bold" if self.filter_key in ("all", "favorites", "installed") else "",
        )
        t.append(f" {self.count:>2}", style="dim")
        yield Static(t)


class CategoryRail(ListView):
    """Interactive vertical category browser with live Space counts."""

    def __init__(self) -> None:
        super().__init__(id="category-rail")
        self._keys: list[str] = []

    def refresh_counts(self, counts: dict[str, int], active_key: str = "all") -> None:
        self._rebuild_rail(dict(counts), active_key)

    @work(exclusive=True)
    async def _rebuild_rail(self, counts: dict[str, int], active_key: str) -> None:
        entries: list[tuple[str, str, str]] = list(SPECIAL_FILTERS)
        for cat in CATEGORY_ORDER:
            lbl, icon = CATEGORY_META[cat]
            entries.append((cat, lbl, icon))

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
