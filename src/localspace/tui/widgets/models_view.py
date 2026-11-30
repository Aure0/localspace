"""Local Model Vault tab for browsing, downloading, and deleting model checkpoints."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Button, DataTable, Static

from localspace.engine.models import get_vault_disk_usage_bytes, is_model_downloaded
from localspace.paths import get_models_dir
from localspace.recipes.schema import ModelSpec, Recipe
from localspace.system.compat import CompatibilityReport
from localspace.tui.themes import CATEGORY_GLYPHS


class ModelsView(Vertical):
    """Interactive Local Model Vault listing models across all curated Spaces."""

    class DownloadRequested(Message):
        def __init__(self, space_id: str, model_id: str) -> None:
            super().__init__()
            self.space_id = space_id
            self.model_id = model_id

    class DeleteRequested(Message):
        def __init__(self, space_id: str, model_id: str) -> None:
            super().__init__()
            self.space_id = space_id
            self.model_id = model_id

    def __init__(self) -> None:
        super().__init__()
        self._row_keys: list[tuple[str, str]] = []

    def compose(self) -> ComposeResult:
        with Horizontal(id="models-toolbar"):
            yield Static("Local Model Vault", id="models-summary")
            yield Button("⬇ Download", id="btn-vault-download", variant="primary")
            yield Button("✕ Delete", id="btn-vault-delete", variant="error")
            yield Button("↻ Refresh", id="btn-vault-refresh", variant="default")
        dt = DataTable(id="models-table", cursor_type="row", zebra_stripes=True)
        dt.border_title = "Managed Checkpoints"
        yield dt

    def on_mount(self) -> None:
        table = self.query_one("#models-table", DataTable)
        table.add_columns("Space", "Model", "Size", "Min VRAM", "Status", "Fit")

    def refresh_models(
        self,
        recipes: dict[str, Recipe],
        compats: dict[str, CompatibilityReport],
    ) -> None:
        if not self.is_mounted:
            return
        usage_gb = get_vault_disk_usage_bytes() / (1024**3)
        summary = Text(no_wrap=True, overflow="ellipsis")
        summary.append("Local Model Vault", style="bold")
        summary.append("  ·  ", style="dim")
        summary.append(str(get_models_dir()), style="cyan")
        summary.append("  ·  Used: ", style="dim")
        summary.append(f"{usage_gb:.2f} GB", style="bold")
        self.query_one("#models-summary", Static).update(summary)
        table = self.query_one("#models-table", DataTable)
        table.clear()
        self._row_keys.clear()
        for recipe in recipes.values():
            compat = compats.get(recipe.id)
            for m in recipe.models:
                self._add_model_row(table, recipe, m, compat)
        table.border_subtitle = f"{len(self._row_keys)} checkpoints"

    def _add_model_row(
        self,
        table: DataTable,
        recipe: Recipe,
        model: ModelSpec,
        compat: CompatibilityReport | None,
    ) -> None:
        downloaded = is_model_downloaded(recipe.id, model)
        status = Text("✓ Downloaded", style="bold green") if downloaded else Text("○ Available", style="dim")
        is_rec = compat is not None and compat.recommended_model_id == model.id
        fit = Text("★ Recommended", style="bold yellow") if is_rec else Text("Optional", style="dim")
        key = f"{recipe.id}:{model.id}"
        self._row_keys.append((recipe.id, model.id))
        glyph = CATEGORY_GLYPHS.get(recipe.category, "•")
        table.add_row(
            f"{glyph} {recipe.name}",
            model.name,
            f"{model.size_gb:.2f} GB",
            f"{model.min_vram_gb:.0f} GB" if model.min_vram_gb > 0 else "CPU OK",
            status,
            fit,
            key=key,
        )

    def _selected_pair(self) -> tuple[str, str] | None:
        table = self.query_one("#models-table", DataTable)
        if table.row_count == 0 or table.cursor_row is None:
            return None
        idx = table.cursor_row
        if 0 <= idx < len(self._row_keys):
            return self._row_keys[idx]
        return None

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        pair = self._selected_pair()
        if bid == "btn-vault-download" and pair:
            self.post_message(self.DownloadRequested(pair[0], pair[1]))
        elif bid == "btn-vault-delete" and pair:
            self.post_message(self.DeleteRequested(pair[0], pair[1]))
        elif bid == "btn-vault-refresh" and hasattr(self.app, "refresh_all_views"):
            self.app.refresh_all_views()  # type: ignore[attr-defined]
