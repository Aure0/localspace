"""Interactive Textual Pilot tests for the LocalSpace v0.2 3-Pane TUI & Settings."""

from __future__ import annotations

from pathlib import Path

import pytest
from textual.widgets import Input, ListView, Select, TabbedContent

from localspace.state import load_config
from localspace.tui.app import LocalSpaceApp
from localspace.tui.screens import HelpModal, SpaceSettingsModal
from localspace.tui.widgets import CategoryRail


async def _settle(pilot, app: LocalSpaceApp) -> None:
    await pilot.pause(0.1)
    for _ in range(40):
        if not app._space_list_busy and not app._space_list_pending:
            break
        await pilot.pause(0.05)


@pytest.mark.asyncio
async def test_tui_3pane_catalog_categories_favorites_settings_and_tabs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    app = LocalSpaceApp()
    async with app.run_test(size=(140, 40)) as pilot:
        await _settle(pilot, app)

        # All 105 curated Spaces appear in the catalog ListView
        lv = app.query_one("#space-list", ListView)
        assert len(lv.children) == 105

        # Category Rail lists 3 special filters + 9 categories = 12 rows
        rail = app.query_one("#category-rail", CategoryRail)
        assert len(rail.children) == 12

        # Switch category via CategoryRail -> LLMs & Chat (index 3)
        rail.index = 3
        await _settle(pilot, app)
        assert len(lv.children) == 6

        # Switch category -> Docs & OCR (index 10)
        rail.index = 10
        await _settle(pilot, app)
        assert len(lv.children) == 10

        # Back to All Spaces (index 0)
        rail.index = 0
        await _settle(pilot, app)
        assert len(lv.children) == 105

        # Toggle Favorite via 'f' shortcut and verify Favorites rail filter shows 1 Space
        await pilot.press("f")
        await _settle(pilot, app)
        rail.index = 1  # ★ Favorites
        await _settle(pilot, app)
        assert len(lv.children) == 1

        # Back to All Spaces and test Fit Filter
        rail.index = 0
        await _settle(pilot, app)
        fit_sel = app.query_one("#fit-filter", Select)
        fit_sel.value = "cpu_friendly"
        await _settle(pilot, app)
        assert 25 <= len(lv.children) < 105
        fit_sel.value = "all"
        await _settle(pilot, app)
        assert len(lv.children) == 105

        # Open Per-Space Settings Modal via 's', set custom port + extra args + save profile
        await pilot.press("s")
        await pilot.pause(0.15)
        assert isinstance(app.screen, SpaceSettingsModal)
        app.screen.query_one("#ss-port", Input).value = "9123"
        app.screen.query_one("#ss-extra-args", Input).value = "--ctx-size 8192"
        app.screen.query_one("#ss-profile-name", Input).value = "Custom Turbo"
        await pilot.click("#btn-ss-save-profile")
        await pilot.pause(0.1)
        await pilot.click("#btn-ss-save")
        await pilot.pause(0.2)
        assert not isinstance(app.screen, SpaceSettingsModal)

        selected_id = app._selected_space_id
        assert selected_id is not None
        saved_ss = load_config().get_space_settings(selected_id)
        assert saved_ss.port == 9123
        assert saved_ss.extra_args == ["--ctx-size", "8192"]
        assert "Custom Turbo" in saved_ss.profiles
        assert saved_ss.active_profile == "Custom Turbo"

        # Switch across all 5 tabs via number keys
        tabs = app.query_one("#main-tabs", TabbedContent)
        await pilot.press("2")
        assert tabs.active == "tab-running"
        await pilot.press("3")
        assert tabs.active == "tab-hardware"
        await pilot.press("4")
        assert tabs.active == "tab-models"
        await pilot.press("5")
        assert tabs.active == "tab-settings"

        # Modify & save a Global Setting in Tab 5
        app.query_one("#gs-host", Input).value = "0.0.0.0"
        await pilot.click("#btn-gs-save")
        await pilot.pause(0.15)
        assert load_config().default_host == "0.0.0.0"

        await pilot.press("1")
        assert tabs.active == "tab-spaces"

        # Cycle themes (tokyo-night -> catppuccin-mocha -> high-contrast -> tokyo-night)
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
