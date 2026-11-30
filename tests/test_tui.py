"""Interactive Textual Pilot tests for the LocalSpace TUI."""

from __future__ import annotations

from pathlib import Path

import pytest
from textual.widgets import ListView, TabbedContent

from localspace.tui.app import LocalSpaceApp
from localspace.tui.screens import HelpModal


@pytest.mark.asyncio
async def test_tui_mounts_catalog_filters_tabs_themes_and_help(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    app = LocalSpaceApp()
    async with app.run_test(size=(132, 38)) as pilot:
        await pilot.pause(0.2)

        # All 10 starter Spaces appear in the catalog ListView
        lv = app.query_one("#space-list", ListView)
        assert len(lv.children) == 10

        # Filter by category button
        await pilot.click("#cat-llm")
        await pilot.pause(0.1)
        assert len(lv.children) == 1

        # Back to All
        await pilot.click("#cat-all")
        await pilot.pause(0.1)
        assert len(lv.children) == 10

        # Toggle Installed Only filter on and back off
        await pilot.press("i")
        await pilot.pause(0.1)
        assert len(lv.children) == 0
        await pilot.press("i")
        await pilot.pause(0.1)
        assert len(lv.children) == 10

        # Switch across all 4 tabs via number keys
        tabs = app.query_one("#main-tabs", TabbedContent)
        await pilot.press("2")
        assert tabs.active == "tab-running"
        await pilot.press("3")
        assert tabs.active == "tab-hardware"
        await pilot.press("4")
        assert tabs.active == "tab-models"
        await pilot.press("1")
        assert tabs.active == "tab-spaces"

        # Cycle themes (tokyo-night -> catppuccin-mocha -> high-contrast)
        assert app.theme == "tokyo-night"
        await pilot.press("t")
        assert app.theme == "catppuccin-mocha"
        await pilot.press("t")
        assert app.theme == "high-contrast"
        await pilot.press("t")
        assert app.theme == "tokyo-night"

        # Open & close Help modal
        await pilot.press("?")
        await pilot.pause(0.1)
        assert isinstance(app.screen, HelpModal)
        await pilot.press("escape")
        await pilot.pause(0.1)
        assert not isinstance(app.screen, HelpModal)
