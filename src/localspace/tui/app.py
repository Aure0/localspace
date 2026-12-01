"""Main LocalSpace interactive Textual TUI application (v0.2 — 3-Pane Catalog + Full Settings)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.timer import Timer
from textual.widgets import (
    Footer,
    Input,
    ListView,
    Select,
    TabbedContent,
    TabPane,
)

from localspace.engine.installer import uninstall_space
from localspace.engine.models import (
    delete_model,
    download_model,
    get_expected_model_path,
    is_model_downloaded,
    select_model_for_space,
)
from localspace.engine.process import ProcessSupervisor
from localspace.recipes.loader import CATEGORY_META, CATEGORY_ORDER, fork_recipe, load_all_recipes
from localspace.recipes.schema import Recipe
from localspace.state import SpaceInstallState, load_config, load_space_state, save_config
from localspace.system.compat import (
    CompatibilityReport,
    ComputePlan,
    evaluate_compatibility,
    resolve_compute_plan,
    resolve_space_compute_plan,
)
from localspace.system.probe import SystemProfile, probe_system
from localspace.system.telemetry import TelemetryHistory, reset_telemetry_cache, sample_telemetry
from localspace.system.toolchain import ensure_ffmpeg, ensure_uv
from localspace.tui.screens import (
    ActionProgressModal,
    ChatModal,
    HelpModal,
    InstallModal,
    RunnerModal,
    SpaceSettingsModal,
)
from localspace.tui.themes import THEME_LABELS, THEME_ORDER, THEMES
from localspace.tui.widgets import (
    CategoryRail,
    CategoryRailItem,
    HardwareView,
    ModelsView,
    RunningView,
    SettingsView,
    SpaceDetailPanel,
    SpaceListItem,
    TopBar,
)

_FIT_RANK: dict[str, int] = {
    "runs_great": 0,
    "tight_fit": 1,
    "cpu_slow": 2,
    "unsupported": 3,
}
_CAT_RANK: dict[str, int] = {cat: idx for idx, cat in enumerate(CATEGORY_ORDER)}


class LocalSpaceApp(App[None]):
    """LocalSpace — Open-Source Local AI Spaces Terminal Hub."""

    TITLE = "LocalSpace"
    SUB_TITLE = "Local AI Spaces Hub"
    ENABLE_COMMAND_PALETTE = False
    CSS_PATH = Path(__file__).parent / "styles" / "app.tcss"

    BINDINGS = [
        Binding("1", "switch_tab('tab-spaces')", "Spaces", show=True),
        Binding("2", "switch_tab('tab-running')", "Running", show=True),
        Binding("3", "switch_tab('tab-hardware')", "Hardware", show=True),
        Binding("4", "switch_tab('tab-models')", "Models", show=True),
        Binding("5", "switch_tab('tab-settings')", "Settings", show=True),
        Binding("/", "focus_search", "Search", show=True),
        Binding("f", "toggle_favorite_selected", "Favorite", show=True),
        Binding("s", "configure_selected_space", "Config", show=True),
        Binding("t", "cycle_theme", "Theme", show=True),
        Binding("?", "show_help", "Help", show=True),
        Binding("q", "quit_app", "Quit", show=True),
        Binding("i", "jump_installed", "Installed", show=False),
        Binding("r", "refresh_catalog", "Refresh", show=False),
        Binding("j", "cursor_down", "Down", show=False),
        Binding("k", "cursor_up", "Up", show=False),
    ]

    def __init__(
        self,
        initial_theme: str | None = None,
        force_cpu: bool = False,
        profile: SystemProfile | None = None,
    ) -> None:
        super().__init__()
        self._config = load_config()
        self._cli_force_cpu = force_cpu
        self._force_cpu = force_cpu or self._config.prefer_cpu
        self._initial_theme = initial_theme or self._config.theme
        self._profile: SystemProfile = profile or probe_system()
        self._plan: ComputePlan = resolve_compute_plan(
            self._profile,
            force_cpu=self._force_cpu,
            torch_index_override=self._config.torch_index_override,
        )
        self._recipes: dict[str, Recipe] = load_all_recipes()
        self._states: dict[str, SpaceInstallState] = {}
        self._space_plans: dict[str, ComputePlan] = {}
        self._compats: dict[str, CompatibilityReport] = {}
        self._search_index: dict[str, str] = {}
        self._rebuild_caches()

        self._supervisor = ProcessSupervisor()
        self._telemetry = TelemetryHistory()
        self._telemetry_timer: Timer | None = None

        self._active_category: str = "all"
        self._search_query: str = ""
        self._fit_filter: str = self._config.default_fit_filter
        self._sort_by: str = self._config.default_sort
        self._selected_space_id: str | None = next(iter(self._recipes.keys()), None)
        self._rail_syncing: bool = False
        self._space_list_busy: bool = False
        self._space_list_pending: bool = False
        self._space_list_preserve: bool = False

    def _rebuild_caches(self) -> None:
        """Refresh in-memory state, per-Space compute plans, compatibility, and search index."""
        self._force_cpu = self._cli_force_cpu or self._config.prefer_cpu
        self._plan = resolve_compute_plan(
            self._profile,
            force_cpu=self._force_cpu,
            torch_index_override=self._config.torch_index_override,
        )
        self._states = {sid: load_space_state(sid) for sid in self._recipes}
        self._space_plans = {
            sid: resolve_space_compute_plan(
                self._profile, self._config, sid, force_cpu=self._cli_force_cpu
            )
            for sid in self._recipes
        }
        self._compats = {
            sid: evaluate_compatibility(rec, self._profile, self._space_plans[sid])
            for sid, rec in self._recipes.items()
        }
        self._search_index = {
            sid: " ".join(
                (rec.id, rec.name, rec.category, rec.tagline, rec.description, *rec.tags)
            ).lower()
            for sid, rec in self._recipes.items()
        }

    def compose(self) -> ComposeResult:
        yield TopBar(self._profile, theme_name=self._initial_theme)
        with TabbedContent(initial="tab-spaces", id="main-tabs"):
            with TabPane("✦ Spaces", id="tab-spaces"):
                with Horizontal(id="filter-bar"):
                    yield Input(
                        placeholder=f"Search {len(self._recipes)} Spaces, categories, tags... (/)",
                        id="search-input",
                    )
                    yield Select(
                        [
                            ("Fit: All Spaces", "all"),
                            ("Fit: ● Runs Great", "runs_great"),
                            ("Fit: ⚡ CPU-Friendly", "cpu_friendly"),
                            ("Fit: ✓ Compatible", "compatible"),
                        ],
                        value=self._fit_filter,
                        allow_blank=False,
                        id="fit-filter",
                    )
                    yield Select(
                        [
                            ("Sort: Category", "category"),
                            ("Sort: Best Fit", "fit"),
                            ("Sort: Name A–Z", "name"),
                            ("Sort: Installed", "installed"),
                        ],
                        value=self._sort_by,
                        allow_blank=False,
                        id="sort-select",
                    )

                with Horizontal(id="spaces-split"):
                    rail_pane = Vertical(CategoryRail(), id="category-rail-pane")
                    rail_pane.border_title = "Categories"
                    yield rail_pane

                    list_pane = Vertical(ListView(id="space-list"), id="space-list-pane")
                    list_pane.border_title = "All Spaces"
                    list_pane.border_subtitle = f"{len(self._recipes)} shown"
                    yield list_pane

                    yield SpaceDetailPanel()

            with TabPane("▶ Running", id="tab-running"):
                yield RunningView(self._supervisor)

            with TabPane("⚡ Hardware", id="tab-hardware"):
                yield HardwareView(self._profile, self._plan)

            with TabPane("◈ Models", id="tab-models"):
                yield ModelsView()

            with TabPane("⚙ Settings", id="tab-settings"):
                yield SettingsView(self._config)

        yield Footer()

    def on_mount(self) -> None:
        for theme in THEMES:
            self.register_theme(theme)
        chosen = self._initial_theme if self._initial_theme in THEME_ORDER else THEME_ORDER[0]
        self.theme = chosen

        self._supervisor.add_listener(self._on_process_log)
        self.refresh_all_views()
        self._poll_telemetry()
        self._telemetry_timer = self.set_interval(
            max(0.5, self._config.telemetry_interval_sec), self._poll_telemetry
        )

    def watch_theme(self, _theme_name: str) -> None:
        if self.is_mounted:
            self._apply_telemetry()

    def _on_process_log(self, space_id: str, line: str) -> None:
        if not self.is_mounted:
            return
        try:
            running_view = self.query_one(RunningView)
        except NoMatches:
            return
        running_view.append_log(space_id, line)
        if line.startswith(
            (
                "[LocalSpace] Ready",
                "[LocalSpace] Stopped",
                "[LocalSpace] Process exited",
                "[LocalSpace] ✖",
                "[LocalSpace] Launch canceled",
            )
        ):
            running_view.refresh_processes()
            self._populate_space_list(preserve_selection=True)

    @work(thread=True, exclusive=True, group="telemetry")
    def _poll_telemetry(self) -> None:
        sample = sample_telemetry()
        self._telemetry.record(sample)
        self.call_from_thread(self._apply_telemetry)

    def _apply_telemetry(self) -> None:
        if not self.is_mounted:
            return
        try:
            self.query_one(TopBar).update_telemetry(
                self._telemetry.latest,
                self._supervisor.active_count(),
                self.theme,
            )
            self.query_one(HardwareView).update_telemetry(self._telemetry)
        except NoMatches:
            pass

    def _category_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {
            "all": len(self._recipes),
            "favorites": 0,
            "installed": 0,
        }
        for cat in CATEGORY_ORDER:
            counts[cat] = 0
        favs = self._config.favorite_ids()
        for sid, rec in self._recipes.items():
            counts[rec.category] = counts.get(rec.category, 0) + 1
            if sid in favs:
                counts["favorites"] += 1
            st = self._states.get(sid)
            if st and st.status == "installed":
                counts["installed"] += 1
        return counts

    def _refresh_category_rail(self) -> None:
        if not self.is_mounted:
            return
        self._rail_syncing = True
        self.query_one(CategoryRail).refresh_counts(
            self._category_counts(), active_key=self._active_category
        )
        self.call_after_refresh(self._end_rail_sync)

    def _end_rail_sync(self) -> None:
        self._rail_syncing = False

    def _filtered_recipes(self) -> list[Recipe]:
        q = self._search_query.lower().strip()
        favs = self._config.favorite_ids()
        out: list[Recipe] = []
        for sid, rec in self._recipes.items():
            if self._active_category == "favorites":
                if sid not in favs:
                    continue
            elif self._active_category == "installed":
                st = self._states.get(sid)
                if not st or st.status != "installed":
                    continue
            elif self._active_category != "all" and rec.category != self._active_category:
                continue

            compat = self._compats[sid]
            if self._fit_filter == "runs_great" and compat.level != "runs_great":
                continue
            if self._fit_filter == "cpu_friendly" and not (
                rec.requirements.cpu_supported
                and (rec.requirements.cpu_fast or rec.requirements.min_vram_gb <= 0.1)
            ):
                continue
            if self._fit_filter == "compatible" and compat.level == "unsupported":
                continue

            if q and q not in self._search_index.get(sid, ""):
                continue
            out.append(rec)

        if self._sort_by == "name":
            out.sort(key=lambda r: r.name.lower())
        elif self._sort_by == "fit":
            out.sort(key=lambda r: (_FIT_RANK.get(self._compats[r.id].level, 9), r.name.lower()))
        elif self._sort_by == "installed":
            out.sort(
                key=lambda r: (
                    0 if self._supervisor.is_running(r.id) else (1 if self._states[r.id].status == "installed" else 2),
                    0 if r.id in favs else 1,
                    r.name.lower(),
                )
            )
        else:
            out.sort(key=lambda r: (_CAT_RANK.get(r.category, 99), r.name.lower()))
        return out

    def _active_category_label(self) -> str:
        from localspace.tui.themes import CATEGORY_GLYPHS

        if self._active_category == "all":
            return "✦ All Spaces"
        if self._active_category == "favorites":
            return "★ Favorites"
        if self._active_category == "installed":
            return "✓ Installed"
        lbl, _ = CATEGORY_META.get(self._active_category, (self._active_category.title(), "✦"))
        glyph = CATEGORY_GLYPHS.get(self._active_category, "✦")
        return f"{glyph} {lbl}"

    def _populate_space_list(self, preserve_selection: bool = False) -> None:
        if not self.is_mounted:
            return
        self._space_list_pending = True
        self._space_list_preserve = self._space_list_preserve or preserve_selection
        if not self._space_list_busy:
            self._space_list_busy = True
            self._rebuild_space_list()

    @work(exclusive=False, group="space-list")
    async def _rebuild_space_list(self) -> None:
        try:
            while self._space_list_pending and self.is_mounted:
                self._space_list_pending = False
                preserve_selection = self._space_list_preserve
                self._space_list_preserve = False

                lv = self.query_one("#space-list", ListView)
                items = self._filtered_recipes()
                pane = self.query_one("#space-list-pane", Vertical)
                pane.border_title = self._active_category_label()
                pane.border_subtitle = f"{len(items)} shown"

                favs = self._config.favorite_ids()
                selected_idx = 0
                widgets: list[SpaceListItem] = []
                for idx, rec in enumerate(items):
                    st = self._states.get(rec.id) or load_space_state(rec.id)
                    compat = self._compats[rec.id]
                    ss = self._config.get_space_settings(rec.id)
                    widgets.append(
                        SpaceListItem(
                            recipe=rec,
                            state=st,
                            compat=compat,
                            is_running=self._supervisor.is_running(rec.id),
                            is_favorite=(rec.id in favs),
                            has_custom_settings=ss.has_overrides(),
                        )
                    )
                    if preserve_selection and rec.id == self._selected_space_id:
                        selected_idx = idx

                await lv.clear()
                if widgets:
                    await lv.extend(widgets)
                    lv.index = selected_idx
                    self._selected_space_id = items[selected_idx].id
                    self._show_selected_detail()
                else:
                    self._selected_space_id = None
                    self.query_one(SpaceDetailPanel).show_empty(
                        "No Spaces match your current filter. Clear search, change Fit filter, or pick another category."
                    )
        except NoMatches:
            pass
        finally:
            self._space_list_busy = False

    def _show_selected_detail(self) -> None:
        if not self._selected_space_id or self._selected_space_id not in self._recipes:
            return
        rec = self._recipes[self._selected_space_id]
        st = self._states.get(rec.id) or load_space_state(rec.id)
        compat = self._compats[rec.id]
        plan = self._space_plans.get(rec.id, self._plan)
        self.query_one(SpaceDetailPanel).show_space(
            recipe=rec,
            state=st,
            compat=compat,
            profile=self._profile,
            plan=plan,
            is_running=self._supervisor.is_running(rec.id),
            config=self._config,
        )

    def refresh_all_views(self) -> None:
        if not self.is_mounted:
            return
        self._config = load_config()
        self._recipes = load_all_recipes()
        self._rebuild_caches()
        self._refresh_category_rail()
        self._populate_space_list(preserve_selection=True)
        self.query_one(RunningView).refresh_processes()
        self.query_one(HardwareView).refresh_hardware(self._profile, self._plan)
        self.query_one(ModelsView).refresh_models(self._recipes, self._compats)
        self.query_one(SettingsView).sync_from_config(self._config)

    # ── Keyboard Actions ──────────────────────────────────────────────────────

    def _typing_in_input(self) -> bool:
        return isinstance(self.focused, Input)

    def action_switch_tab(self, tab_id: str) -> None:
        tabs = self.query_one("#main-tabs", TabbedContent)
        if tabs.active != tab_id:
            self.set_focus(None)
            tabs.active = tab_id
        if tab_id == "tab-running":
            self.query_one(RunningView).refresh_processes()
        elif tab_id == "tab-models":
            self.query_one(ModelsView).refresh_models(self._recipes, self._compats)
        elif tab_id == "tab-settings":
            self.query_one(SettingsView).sync_from_config(self._config)

    def action_focus_search(self) -> None:
        self.action_switch_tab("tab-spaces")
        self.query_one("#search-input", Input).focus()

    def action_jump_installed(self) -> None:
        if self._typing_in_input():
            return
        self.action_switch_tab("tab-spaces")
        self._active_category = "all" if self._active_category == "installed" else "installed"
        self._refresh_category_rail()
        self._populate_space_list(preserve_selection=True)

    def action_toggle_favorite_selected(self) -> None:
        if self._typing_in_input() or not self._selected_space_id:
            return
        self._toggle_favorite(self._selected_space_id)

    def action_configure_selected_space(self) -> None:
        if self._typing_in_input() or not self._selected_space_id:
            return
        self._open_space_settings(self._selected_space_id)

    def action_refresh_catalog(self) -> None:
        if self._typing_in_input():
            return
        self.refresh_all_views()
        self.notify("Refreshed catalog, hardware compatibility & settings.", timeout=2.0)

    def action_cycle_theme(self) -> None:
        if self._typing_in_input():
            return
        idx = THEME_ORDER.index(self.theme) if self.theme in THEME_ORDER else 0
        next_name = THEME_ORDER[(idx + 1) % len(THEME_ORDER)]
        self.theme = next_name
        self._config.theme = next_name
        save_config(self._config)
        self.query_one(SettingsView).sync_from_config(self._config)
        self._apply_telemetry()
        self.notify(f"Theme switched to {THEME_LABELS.get(next_name, next_name)}", timeout=2.0)

    def action_show_help(self) -> None:
        if self._typing_in_input():
            return
        self.push_screen(HelpModal())

    def action_cursor_down(self) -> None:
        if self._typing_in_input():
            return
        self.query_one("#space-list", ListView).action_cursor_down()

    def action_cursor_up(self) -> None:
        if self._typing_in_input():
            return
        self.query_one("#space-list", ListView).action_cursor_up()

    async def action_quit_app(self) -> None:
        await self._supervisor.stop_all()
        self.exit()

    # ── Filter, Category Rail & Selection Handlers ────────────────────────────

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "search-input":
            self._search_query = event.value
            self._populate_space_list(preserve_selection=True)

    def on_select_changed(self, event: Select.Changed) -> None:
        sid = event.select.id
        if sid == "fit-filter":
            self._fit_filter = str(event.value)
            self._populate_space_list(preserve_selection=True)
        elif sid == "sort-select":
            self._sort_by = str(event.value)
            self._populate_space_list(preserve_selection=True)

    def _select_item_if_changed(self, item: object) -> None:
        if isinstance(item, SpaceListItem) and item.recipe.id != self._selected_space_id:
            self._selected_space_id = item.recipe.id
            self._show_selected_detail()

    def _activate_category_item(self, item: object) -> None:
        if self._rail_syncing or not isinstance(item, CategoryRailItem):
            return
        if item.filter_key != self._active_category:
            self._active_category = item.filter_key
            self._populate_space_list(preserve_selection=True)

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.list_view.id == "space-list":
            self._select_item_if_changed(event.item)
        elif event.list_view.id == "category-rail":
            self._activate_category_item(event.item)

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "space-list":
            self._select_item_if_changed(event.item)
        elif event.list_view.id == "category-rail":
            self._activate_category_item(event.item)

    # ── Favorites, Space Settings, Profiles & Fork YAML Handlers ──────────────

    def _toggle_favorite(self, space_id: str) -> None:
        now_fav = self._config.toggle_favorite(space_id)
        save_config(self._config)
        self._refresh_category_rail()
        if self._active_category == "favorites" or self._sort_by == "installed":
            self._populate_space_list(preserve_selection=True)
        else:
            for item in self.query_one("#space-list", ListView).children:
                if isinstance(item, SpaceListItem) and item.recipe.id == space_id:
                    item.set_favorite(now_fav)
                    break
            if self._selected_space_id == space_id:
                self._show_selected_detail()
        rec = self._recipes.get(space_id)
        name = rec.name if rec else space_id
        self.notify(f"{'★ Added to' if now_fav else '☆ Removed from'} Favorites: {name}", timeout=2.0)

    def _open_space_settings(self, space_id: str) -> None:
        rec = self._recipes.get(space_id)
        if not rec:
            return

        def after_settings(changed: bool | None) -> None:
            if changed:
                self.refresh_all_views()
                self.notify(f"Saved settings for {rec.name}", title="Space Settings")

        self.push_screen(SpaceSettingsModal(rec, self._config), callback=after_settings)

    def on_space_detail_panel_favorite_toggled(
        self, msg: SpaceDetailPanel.FavoriteToggled
    ) -> None:
        self._toggle_favorite(msg.space_id)

    def on_space_detail_panel_configure_requested(
        self, msg: SpaceDetailPanel.ConfigureRequested
    ) -> None:
        self._open_space_settings(msg.space_id)

    def on_space_detail_panel_fork_recipe_requested(
        self, msg: SpaceDetailPanel.ForkRecipeRequested
    ) -> None:
        try:
            dest = fork_recipe(msg.space_id)
            self.refresh_all_views()
            self.notify(f"Forked custom recipe YAML -> {dest}", title="Recipe Forked")
        except Exception as exc:
            self.notify(f"Fork failed: {exc}", severity="error")

    def on_space_detail_panel_profile_selected(
        self, msg: SpaceDetailPanel.ProfileSelected
    ) -> None:
        ss = self._config.get_space_settings(msg.space_id).model_copy(deep=True)
        ss.active_profile = msg.profile_name
        self._config.set_space_settings(msg.space_id, ss)
        save_config(self._config)
        self.refresh_all_views()
        label = msg.profile_name or "Base Defaults"
        self.notify(f"Active profile for {msg.space_id}: {label}", timeout=2.0)

    def on_settings_view_config_updated(self, msg: SettingsView.ConfigUpdated) -> None:
        self._config = msg.config
        if msg.config.theme in THEME_ORDER and self.theme != msg.config.theme:
            self.theme = msg.config.theme
        self._fit_filter = msg.config.default_fit_filter
        self._sort_by = msg.config.default_sort
        self.query_one("#fit-filter", Select).value = self._fit_filter
        self.query_one("#sort-select", Select).value = self._sort_by
        if self._telemetry_timer is not None:
            self._telemetry_timer.stop()
        self._telemetry_timer = self.set_interval(
            max(0.5, self._config.telemetry_interval_sec), self._poll_telemetry
        )
        self.refresh_all_views()
        self._apply_telemetry()
        self.notify(msg.message, title="Settings")

    # ── Space Lifecycle Handlers ──────────────────────────────────────────────

    def on_space_detail_panel_install_requested(
        self, msg: SpaceDetailPanel.InstallRequested
    ) -> None:
        rec = self._recipes[msg.space_id]
        plan = resolve_space_compute_plan(
            self._profile,
            self._config,
            rec.id,
            force_cpu=msg.force_cpu or self._cli_force_cpu,
        )

        def after_install(result: str | None) -> None:
            self._selected_space_id = rec.id
            self.refresh_all_views()
            if result == "installed":
                default_mode = rec.launch.modes.get(rec.launch.default_mode)
                btn_hint = default_mode.label if default_mode else "Launch"
                self.notify(
                    f"✓ {rec.name} installed & verified! Click '{btn_hint}' to open it.",
                    title="Installation Complete",
                    timeout=5.0,
                )
            elif result == "launch":
                self._launch_space(rec.id, rec.launch.default_mode)

        self.push_screen(
            InstallModal(
                rec,
                self._profile,
                plan,
                force_cpu=msg.force_cpu,
                reinstall=msg.reinstall,
            ),
            callback=after_install,
        )

    def on_space_detail_panel_launch_requested(
        self, msg: SpaceDetailPanel.LaunchRequested
    ) -> None:
        self._launch_space(msg.space_id, msg.mode_key)

    def _launch_space(self, space_id: str, mode_key: str) -> None:
        rec = self._recipes[space_id]
        compat = self._compats[space_id]
        eff = self._config.get_space_settings(space_id).resolve()
        if mode_key not in rec.launch.modes:
            mode_key = eff.mode if (eff.mode and eff.mode in rec.launch.modes) else rec.launch.default_mode
        mode = rec.launch.modes[mode_key]

        if mode.kind == "native_runner":
            self.push_screen(RunnerModal(rec, mode_key, mode, compat))
            return

        if mode.kind == "native_chat":
            self.push_screen(
                ChatModal(
                    rec,
                    compat,
                    self._supervisor,
                    host=eff.host or self._config.default_host,
                    hf_token=self._config.huggingface_token,
                )
            )
            return

        asyncio.create_task(self._start_webui_space(rec, mode_key, compat))

    async def _start_webui_space(
        self, rec: Recipe, mode_key: str, compat: CompatibilityReport
    ) -> None:
        mode = rec.launch.modes[mode_key]
        eff = self._config.get_space_settings(rec.id).resolve()
        host = eff.host or self._config.default_host

        # Immediately register placeholder & open Running console so the user sees live feedback at t=0
        self._supervisor.prepare_placeholder(rec, mode_key, host=host, port=eff.port or mode.default_port)
        self.notify(
            f"Starting {rec.name} — streaming startup & download logs in Running tab...",
            title="Launching Space",
            timeout=3.5,
        )
        self.action_switch_tab("tab-running")
        self.query_one(RunningView).refresh_processes(select_space_id=rec.id)

        model_path: Path | None = None
        if any("{model_path}" in tok for tok in mode.command) and rec.models:
            chosen = select_model_for_space(rec, compat, preferred_model_id=eff.default_model_id)
            if chosen is not None:
                model_path = get_expected_model_path(rec.id, chosen)
                if not is_model_downloaded(rec.id, chosen):
                    if not self._config.auto_download_default_model:
                        msg = f"Model '{chosen.name}' is not downloaded (auto-download disabled in Settings)."
                        self._supervisor.log(rec.id, f"[LocalSpace] ! {msg}")
                        if rec.id in self._supervisor.processes:
                            self._supervisor.processes[rec.id].status = "stopped"
                        self.notify(msg, severity="warning")
                        self.refresh_all_views()
                        return
                    self._supervisor.log(
                        rec.id,
                        f"[LocalSpace] Downloading required model {chosen.name} ({chosen.size_gb:.2f} GB)...",
                    )
                    self.notify(
                        f"Downloading {chosen.name} ({chosen.size_gb:.2f} GB) — live progress in Running log...",
                        title=rec.name,
                    )
                    try:
                        def _dl_log(line: str) -> None:
                            self.call_from_thread(self._supervisor.log, rec.id, f"  {line}")

                        model_path = await asyncio.to_thread(
                            download_model,
                            rec,
                            chosen,
                            None,
                            self._config.huggingface_token,
                            _dl_log,
                        )
                    except Exception as exc:
                        self._supervisor.log(rec.id, f"[LocalSpace] ✖ Model download failed: {exc}")
                        if rec.id in self._supervisor.processes:
                            self._supervisor.processes[rec.id].status = "error"
                        self.notify(f"Model download failed: {exc}", severity="error")
                        self.refresh_all_views()
                        return

        try:
            mp = await self._supervisor.start(
                recipe=rec,
                mode_key=mode_key,
                compat=compat,
                host=host,
                preferred_port=eff.port,
                model_path=model_path,
            )
            self.query_one(RunningView).refresh_processes(select_space_id=rec.id)
            self._populate_space_list(preserve_selection=True)
            if mp.status != "stopped":
                self.notify(
                    f"{rec.name} server starting on {mp.url or 'local process'} — Studio window will open when ready.",
                    title="Space Starting",
                    timeout=3.5,
                )
        except Exception as exc:
            self._supervisor.log(rec.id, f"[LocalSpace] ✖ Failed to launch {rec.name}: {exc}")
            if rec.id in self._supervisor.processes:
                self._supervisor.processes[rec.id].status = "error"
            self.notify(f"Failed to launch {rec.name}: {exc}", severity="error")
            self.refresh_all_views()

    async def _stop_space_safe(self, space_id: str) -> None:
        rec = self._recipes.get(space_id)
        name = rec.name if rec else space_id
        self.notify(f"Stopping {name} (LocalSpace remains running)...", title="Stopping Space", timeout=2.5)
        try:
            await self._supervisor.stop(space_id)
            self.notify(f"✓ Stopped {name}", title="Space Stopped", timeout=3.0)
        except Exception as exc:
            self.notify(f"Error while stopping {name}: {exc}", severity="error")
        finally:
            self.refresh_all_views()

    async def on_space_detail_panel_stop_requested(
        self, msg: SpaceDetailPanel.StopRequested
    ) -> None:
        await self._stop_space_safe(msg.space_id)

    async def on_space_detail_panel_uninstall_requested(
        self, msg: SpaceDetailPanel.UninstallRequested
    ) -> None:
        space_id = msg.space_id
        rec = self._recipes.get(space_id)
        name = rec.name if rec else space_id

        if self._supervisor.is_running(space_id):
            self.notify(f"Stopping running {name} before removal...", title="Remove Space", timeout=2.0)
            await self._supervisor.stop(space_id)

        def _do_uninstall(on_log, on_prog) -> int:
            return uninstall_space(space_id, log_cb=on_log, progress_cb=on_prog)

        def _after_uninstall(result: tuple[bool, object] | None) -> None:
            self.refresh_all_views()
            if result and result[0]:
                freed = int(result[1]) if isinstance(result[1], int) else 0
                mb = freed / (1024**2)
                size_note = f" ({mb / 1024:.2f} GB freed)" if mb >= 1024 else f" ({mb:.1f} MB freed)"
                self.notify(f"✓ Removed {name}{size_note}", title="Space Removed", timeout=4.0)

        self.push_screen(
            ActionProgressModal(
                title=f"✕ Removing {name}",
                initial_status=f"Preparing to remove {name} isolated environment...",
                worker_fn=_do_uninstall,
                subtitle_prefix="Removing",
                success_prefix=f"Removed {name}",
                auto_close_sec=2,
            ),
            callback=_after_uninstall,
        )

    # ── Running View Handlers ─────────────────────────────────────────────────

    async def on_running_view_stop_process_requested(
        self, msg: RunningView.StopProcessRequested
    ) -> None:
        await self._stop_space_safe(msg.space_id)

    async def on_running_view_stop_all_requested(
        self, _msg: RunningView.StopAllRequested
    ) -> None:
        count = self._supervisor.active_count()
        if count == 0:
            self.notify("No Spaces are currently running.", timeout=2.0)
            self.refresh_all_views()
            return
        self.notify(f"Stopping {count} running Space(s)...", title="Stop All", timeout=2.5)
        try:
            await self._supervisor.stop_all()
            self.notify(f"✓ Stopped {count} Space(s)", title="All Spaces Stopped", timeout=3.0)
        except Exception as exc:
            self.notify(f"Error while stopping Spaces: {exc}", severity="error")
        finally:
            self.refresh_all_views()

    # ── Hardware View Handlers ────────────────────────────────────────────────

    @work(thread=True)
    def on_hardware_view_rescan_requested(self, _msg: HardwareView.RescanRequested) -> None:
        self.call_from_thread(
            self.notify,
            "Scanning CPU, RAM, Disk, NVIDIA GPU/CUDA & toolchain...",
            title="Hardware Doctor",
            timeout=2.5,
        )
        reset_telemetry_cache()
        self._profile = probe_system()
        self.call_from_thread(self._after_hardware_refresh, "✓ Hardware re-scan complete.")

    def on_hardware_view_bootstrap_requested(self, _msg: HardwareView.BootstrapRequested) -> None:
        def _do_bootstrap(on_log, on_prog) -> bool:
            on_prog(15, "Checking / bootstrapping uv package manager...")
            on_log("▸ Checking uv package manager...")
            ensure_uv(on_log)
            on_prog(55, "Checking / downloading portable static ffmpeg...")
            on_log("▸ Checking portable static ffmpeg & ffprobe...")
            ensure_ffmpeg(on_log)
            on_prog(88, "Re-scanning system hardware & toolchain...")
            on_log("▸ Refreshing Hardware Doctor profile...")
            reset_telemetry_cache()
            self._profile = probe_system()
            on_prog(100, "All managed helper tools (uv, ffmpeg) are ready!")
            on_log("✓ All managed helper tools are ready!")
            return True

        def _after_bootstrap(result: tuple[bool, object] | None) -> None:
            if result and result[0]:
                self._after_hardware_refresh("✓ All managed helper tools (uv, ffmpeg) are ready!")

        self.push_screen(
            ActionProgressModal(
                title="⚡ Bootstrapping Managed Tools",
                initial_status="Checking uv and portable ffmpeg...",
                worker_fn=_do_bootstrap,
                subtitle_prefix="Toolchain",
                success_prefix="Tools ready",
                auto_close_sec=2,
            ),
            callback=_after_bootstrap,
        )

    def _after_hardware_refresh(self, message: str) -> None:
        try:
            self.query_one(TopBar).update_profile(self._profile)
        except NoMatches:
            pass
        self.refresh_all_views()
        self.notify(message, title="Hardware Doctor")

    # ── Model Vault Handlers ──────────────────────────────────────────────────

    def on_space_detail_panel_model_download_requested(
        self, msg: SpaceDetailPanel.ModelDownloadRequested
    ) -> None:
        self._open_model_download_modal(msg.space_id, msg.model_id)

    def on_models_view_download_requested(self, msg: ModelsView.DownloadRequested) -> None:
        self._open_model_download_modal(msg.space_id, msg.model_id)

    def _open_model_download_modal(self, space_id: str, model_id: str) -> None:
        rec = self._recipes.get(space_id)
        if not rec:
            return
        model = next((m for m in rec.models if m.id == model_id), None)
        if not model:
            return

        def _do_download(on_log, on_prog) -> Path:
            on_log(f"Starting download: {model.name} (~{model.size_gb:.2f} GB) for {rec.name}")

            def _on_model_prog(done: int, total: int, detail: str) -> None:
                pct = int((done / total) * 100) if total > 0 else 10
                on_prog(pct, detail)

            return download_model(
                rec,
                model,
                progress_cb=_on_model_prog,
                hf_token=self._config.huggingface_token,
                log_cb=on_log,
            )

        def _after_download(result: tuple[bool, object] | None) -> None:
            self.refresh_all_views()
            if result and result[0]:
                path_name = result[1].name if isinstance(result[1], Path) else model.name
                self.notify(f"✓ Model ready: {path_name}", title="Model Vault", timeout=4.0)

        self.push_screen(
            ActionProgressModal(
                title=f"⬇ Downloading {model.name}",
                initial_status=f"Connecting for {model.name} (~{model.size_gb:.2f} GB)...",
                worker_fn=_do_download,
                subtitle_prefix=f"{model.size_gb:.2f} GB",
                success_prefix=f"Downloaded {model.name}",
                auto_close_sec=2,
            ),
            callback=_after_download,
        )

    def on_models_view_delete_requested(self, msg: ModelsView.DeleteRequested) -> None:
        rec = self._recipes.get(msg.space_id)
        if not rec:
            return
        model = next((m for m in rec.models if m.id == msg.model_id), None)
        if not model:
            return
        try:
            self.notify(f"Deleting {model.name}...", title="Model Vault", timeout=2.0)
            if delete_model(rec, model):
                self.notify(f"✓ Deleted {model.name} (~{model.size_gb:.2f} GB freed)", title="Model Vault")
                self.refresh_all_views()
            else:
                self.notify("Model is not downloaded on disk.", severity="warning")
        except Exception as exc:
            self.notify(f"Failed to delete {model.name}: {exc}", severity="error")
