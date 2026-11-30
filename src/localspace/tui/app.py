"""Main LocalSpace interactive Textual TUI application."""

from __future__ import annotations

import asyncio
from pathlib import Path

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import (
    Button,
    Footer,
    Input,
    ListView,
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
from localspace.recipes.loader import load_all_recipes
from localspace.recipes.schema import Recipe
from localspace.state import SpaceInstallState, load_config, load_space_state, save_config
from localspace.system.compat import (
    CompatibilityReport,
    ComputePlan,
    evaluate_compatibility,
    resolve_compute_plan,
)
from localspace.system.probe import SystemProfile, probe_system
from localspace.system.telemetry import TelemetryHistory, reset_telemetry_cache, sample_telemetry
from localspace.system.toolchain import ensure_ffmpeg, ensure_uv
from localspace.tui.screens import ChatModal, HelpModal, InstallModal, RunnerModal
from localspace.tui.themes import THEME_LABELS, THEME_ORDER, THEMES
from localspace.tui.widgets import (
    HardwareView,
    ModelsView,
    RunningView,
    SpaceDetailPanel,
    SpaceListItem,
    TopBar,
)

CATEGORY_FILTERS: tuple[tuple[str, str], ...] = (
    ("all", "All"),
    ("llm", "LLM"),
    ("image", "Image"),
    ("video", "Video"),
    ("speech", "Speech"),
    ("audio", "Audio"),
    ("vision", "Vision"),
    ("3d", "3D"),
)


class LocalSpaceApp(App[None]):
    """LocalSpace — Open-Source Local AI Spaces Terminal Hub."""

    TITLE = "LocalSpace"
    SUB_TITLE = "Local AI Spaces Hub"
    CSS_PATH = Path(__file__).parent / "styles" / "app.tcss"

    BINDINGS = [
        Binding("1", "switch_tab('tab-spaces')", "Spaces", show=True),
        Binding("2", "switch_tab('tab-running')", "Running", show=True),
        Binding("3", "switch_tab('tab-hardware')", "Hardware", show=True),
        Binding("4", "switch_tab('tab-models')", "Models", show=True),
        Binding("/", "focus_search", "Search", show=True),
        Binding("i", "toggle_installed_filter", "Installed", show=True),
        Binding("t", "cycle_theme", "Theme", show=True),
        Binding("?", "show_help", "Help", show=True),
        Binding("q", "quit_app", "Quit", show=True),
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
        self._force_cpu = force_cpu or self._config.prefer_cpu
        self._initial_theme = initial_theme or self._config.theme
        self._profile: SystemProfile = profile or probe_system()
        self._plan: ComputePlan = resolve_compute_plan(self._profile, force_cpu=self._force_cpu)
        self._recipes: dict[str, Recipe] = load_all_recipes()
        self._states: dict[str, SpaceInstallState] = {}
        self._compats: dict[str, CompatibilityReport] = {}
        self._search_index: dict[str, str] = {}
        self._rebuild_caches()

        self._supervisor = ProcessSupervisor()
        self._telemetry = TelemetryHistory()

        self._active_category: str = "all"
        self._search_query: str = ""
        self._installed_only: bool = False
        self._selected_space_id: str | None = next(iter(self._recipes.keys()), None)

    def _rebuild_caches(self) -> None:
        """Refresh in-memory state, compatibility, and lowercase search index (zero I/O per keystroke)."""
        self._states = {sid: load_space_state(sid) for sid in self._recipes}
        self._compats = {
            sid: evaluate_compatibility(rec, self._profile, self._plan)
            for sid, rec in self._recipes.items()
        }
        self._search_index = {
            sid: " ".join((rec.id, rec.name, rec.tagline, rec.description, *rec.tags)).lower()
            for sid, rec in self._recipes.items()
        }

    def compose(self) -> ComposeResult:
        yield TopBar(self._profile, theme_name=self._initial_theme)
        with TabbedContent(initial="tab-spaces", id="main-tabs"):
            with TabPane("✦ Spaces", id="tab-spaces"):
                with Horizontal(id="filter-bar"):
                    yield Input(placeholder="Search Spaces, tags... (/)", id="search-input")
                    for key, label in CATEGORY_FILTERS:
                        classes = "cat-btn -active" if key == "all" else "cat-btn"
                        yield Button(label, id=f"cat-{key}", classes=classes)
                    yield Button("✓ Installed", id="btn-installed-filter")
                with Horizontal(id="spaces-split"):
                    with Vertical(id="space-list-pane"):
                        yield ListView(id="space-list")
                    yield SpaceDetailPanel()

            with TabPane("▶ Running", id="tab-running"):
                yield RunningView(self._supervisor)

            with TabPane("⚡ Hardware", id="tab-hardware"):
                yield HardwareView(self._profile, self._plan)

            with TabPane("📦 Models", id="tab-models"):
                yield ModelsView()

        yield Footer()

    def on_mount(self) -> None:
        for theme in THEMES:
            self.register_theme(theme)
        chosen = self._initial_theme if self._initial_theme in THEME_ORDER else THEME_ORDER[0]
        self.theme = chosen

        self._supervisor.add_listener(self._on_process_log)
        self.refresh_all_views()
        self._poll_telemetry()
        self.set_interval(2.0, self._poll_telemetry)

    def _on_process_log(self, space_id: str, line: str) -> None:
        if not self.is_mounted:
            return
        running_view = self.query_one(RunningView)
        running_view.append_log(space_id, line)
        if line.startswith("[LocalSpace]"):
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
        self.query_one(TopBar).update_telemetry(
            self._telemetry.latest,
            self._supervisor.active_count(),
            self.theme,
        )
        self.query_one(HardwareView).update_telemetry(self._telemetry)

    def _filtered_recipes(self) -> list[Recipe]:
        q = self._search_query.lower().strip()
        out: list[Recipe] = []
        for sid, rec in self._recipes.items():
            if self._active_category != "all" and rec.category != self._active_category:
                continue
            if self._installed_only:
                st = self._states.get(sid)
                if not st or st.status != "installed":
                    continue
            if q and q not in self._search_index.get(sid, ""):
                continue
            out.append(rec)
        return out

    def _populate_space_list(self, preserve_selection: bool = False) -> None:
        if not self.is_mounted:
            return
        lv = self.query_one("#space-list", ListView)
        lv.clear()
        items = self._filtered_recipes()
        selected_idx = 0
        for idx, rec in enumerate(items):
            st = self._states.get(rec.id) or load_space_state(rec.id)
            compat = self._compats[rec.id]
            lv.append(
                SpaceListItem(
                    recipe=rec,
                    state=st,
                    compat=compat,
                    is_running=self._supervisor.is_running(rec.id),
                )
            )
            if preserve_selection and rec.id == self._selected_space_id:
                selected_idx = idx

        if items:
            lv.index = selected_idx
            self._selected_space_id = items[selected_idx].id
            self._show_selected_detail()
        else:
            self._selected_space_id = None
            self.query_one(SpaceDetailPanel).show_empty(
                "No Spaces match your current filter. Clear search or switch category."
            )

    def _show_selected_detail(self) -> None:
        if not self._selected_space_id or self._selected_space_id not in self._recipes:
            return
        rec = self._recipes[self._selected_space_id]
        st = self._states.get(rec.id) or load_space_state(rec.id)
        compat = self._compats[rec.id]
        self.query_one(SpaceDetailPanel).show_space(
            recipe=rec,
            state=st,
            compat=compat,
            profile=self._profile,
            plan=self._plan,
            is_running=self._supervisor.is_running(rec.id),
        )

    def refresh_all_views(self) -> None:
        if not self.is_mounted:
            return
        self._recipes = load_all_recipes()
        self._rebuild_caches()
        self._populate_space_list(preserve_selection=True)
        self.query_one(RunningView).refresh_processes()
        self.query_one(HardwareView).refresh_hardware(self._profile, self._plan)
        self.query_one(ModelsView).refresh_models(self._recipes, self._compats)

    # ── Keyboard Actions ──────────────────────────────────────────────────────

    def action_switch_tab(self, tab_id: str) -> None:
        tabs = self.query_one("#main-tabs", TabbedContent)
        if tabs.active != tab_id:
            self.set_focus(None)
            tabs.active = tab_id
        if tab_id == "tab-running":
            self.query_one(RunningView).refresh_processes()
        elif tab_id == "tab-models":
            self.query_one(ModelsView).refresh_models(self._recipes, self._compats)

    def action_focus_search(self) -> None:
        self.action_switch_tab("tab-spaces")
        self.query_one("#search-input", Input).focus()

    def action_toggle_installed_filter(self) -> None:
        self._installed_only = not self._installed_only
        btn = self.query_one("#btn-installed-filter", Button)
        btn.set_class(self._installed_only, "-active")
        self._populate_space_list(preserve_selection=True)

    def action_cycle_theme(self) -> None:
        idx = THEME_ORDER.index(self.theme) if self.theme in THEME_ORDER else 0
        next_name = THEME_ORDER[(idx + 1) % len(THEME_ORDER)]
        self.theme = next_name
        self._config.theme = next_name
        save_config(self._config)
        self._apply_telemetry()
        self.notify(f"Theme switched to {THEME_LABELS.get(next_name, next_name)}", timeout=2.0)

    def action_show_help(self) -> None:
        self.push_screen(HelpModal())

    def action_cursor_down(self) -> None:
        if isinstance(self.focused, Input):
            return
        self.query_one("#space-list", ListView).action_cursor_down()

    def action_cursor_up(self) -> None:
        if isinstance(self.focused, Input):
            return
        self.query_one("#space-list", ListView).action_cursor_up()

    async def action_quit_app(self) -> None:
        await self._supervisor.stop_all()
        self.exit()

    # ── Filter & Selection Handlers ───────────────────────────────────────────

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "search-input":
            self._search_query = event.value
            self._populate_space_list(preserve_selection=True)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-installed-filter":
            self.action_toggle_installed_filter()
            return
        if bid.startswith("cat-"):
            cat = bid.removeprefix("cat-")
            self._active_category = cat
            for btn in self.query(".cat-btn"):
                btn.set_class(btn.id == bid, "-active")
            self._populate_space_list(preserve_selection=True)

    def _select_item_if_changed(self, item: object) -> None:
        if isinstance(item, SpaceListItem) and item.recipe.id != self._selected_space_id:
            self._selected_space_id = item.recipe.id
            self._show_selected_detail()

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.list_view.id == "space-list":
            self._select_item_if_changed(event.item)

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "space-list":
            self._select_item_if_changed(event.item)

    # ── Space Lifecycle Handlers ──────────────────────────────────────────────

    def on_space_detail_panel_install_requested(
        self, msg: SpaceDetailPanel.InstallRequested
    ) -> None:
        rec = self._recipes[msg.space_id]
        plan = resolve_compute_plan(self._profile, force_cpu=msg.force_cpu or self._force_cpu)

        def after_install(result: str | None) -> None:
            self.refresh_all_views()
            if result == "launch":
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
        if mode_key not in rec.launch.modes:
            mode_key = rec.launch.default_mode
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
                    host=self._config.default_host,
                    hf_token=self._config.huggingface_token,
                )
            )
            return

        asyncio.create_task(self._start_webui_space(rec, mode_key, compat))

    async def _start_webui_space(
        self, rec: Recipe, mode_key: str, compat: CompatibilityReport
    ) -> None:
        mode = rec.launch.modes[mode_key]
        model_path: Path | None = None
        if any("{model_path}" in tok for tok in mode.command) and rec.models:
            chosen = select_model_for_space(rec, compat)
            if chosen is not None:
                model_path = get_expected_model_path(rec.id, chosen)
                if not is_model_downloaded(rec.id, chosen):
                    self.notify(
                        f"Downloading recommended model {chosen.name} ({chosen.size_gb:.1f} GB)...",
                        title=rec.name,
                    )
                    try:
                        model_path = await asyncio.to_thread(
                            download_model,
                            rec,
                            chosen,
                            None,
                            self._config.huggingface_token,
                        )
                    except Exception as exc:
                        self.notify(f"Model download failed: {exc}", severity="error")
                        return

        try:
            mp = await self._supervisor.start(
                recipe=rec,
                mode_key=mode_key,
                compat=compat,
                host=self._config.default_host,
                model_path=model_path,
            )
            self.notify(
                f"Launching {rec.name} on {mp.url or 'local process'}...",
                title="Space Started",
            )
            self.action_switch_tab("tab-running")
            self.query_one(RunningView).refresh_processes(select_space_id=rec.id)
            self._populate_space_list(preserve_selection=True)
        except Exception as exc:
            self.notify(f"Failed to launch {rec.name}: {exc}", severity="error")

    async def on_space_detail_panel_stop_requested(
        self, msg: SpaceDetailPanel.StopRequested
    ) -> None:
        await self._supervisor.stop(msg.space_id)
        self.notify(f"Stopped {msg.space_id}")
        self.refresh_all_views()

    async def on_space_detail_panel_uninstall_requested(
        self, msg: SpaceDetailPanel.UninstallRequested
    ) -> None:
        if self._supervisor.is_running(msg.space_id):
            await self._supervisor.stop(msg.space_id)
        await asyncio.to_thread(uninstall_space, msg.space_id)
        self.notify(f"Uninstalled {msg.space_id}", title="LocalSpace")
        self.refresh_all_views()

    # ── Running View Handlers ─────────────────────────────────────────────────

    async def on_running_view_stop_process_requested(
        self, msg: RunningView.StopProcessRequested
    ) -> None:
        await self._supervisor.stop(msg.space_id)
        self.notify(f"Stopped {msg.space_id}")
        self.refresh_all_views()

    async def on_running_view_stop_all_requested(
        self, _msg: RunningView.StopAllRequested
    ) -> None:
        await self._supervisor.stop_all()
        self.notify("Stopped all running Spaces")
        self.refresh_all_views()

    # ── Hardware View Handlers ────────────────────────────────────────────────

    @work(thread=True)
    def on_hardware_view_rescan_requested(self, _msg: HardwareView.RescanRequested) -> None:
        reset_telemetry_cache()
        self._profile = probe_system()
        self._plan = resolve_compute_plan(self._profile, force_cpu=self._force_cpu)
        self.call_from_thread(self._after_hardware_refresh, "Hardware re-scan complete.")

    @work(thread=True)
    def on_hardware_view_bootstrap_requested(self, _msg: HardwareView.BootstrapRequested) -> None:
        try:
            self.call_from_thread(
                self.notify, "Checking & bootstrapping uv and portable ffmpeg...", title="Toolchain"
            )
            ensure_uv()
            ensure_ffmpeg()
            reset_telemetry_cache()
            self._profile = probe_system()
            self._plan = resolve_compute_plan(self._profile, force_cpu=self._force_cpu)
            self.call_from_thread(
                self._after_hardware_refresh, "All managed helper tools (uv, ffmpeg) are ready!"
            )
        except Exception as exc:
            self.call_from_thread(self.notify, f"Bootstrap failed: {exc}", severity="error")

    def _after_hardware_refresh(self, message: str) -> None:
        self.query_one(TopBar).update_profile(self._profile)
        self.refresh_all_views()
        self.notify(message, title="Hardware Doctor")

    # ── Model Vault Handlers ──────────────────────────────────────────────────

    def on_space_detail_panel_model_download_requested(
        self, msg: SpaceDetailPanel.ModelDownloadRequested
    ) -> None:
        self._download_model_worker(msg.space_id, msg.model_id)

    def on_models_view_download_requested(self, msg: ModelsView.DownloadRequested) -> None:
        self._download_model_worker(msg.space_id, msg.model_id)

    @work(thread=True)
    def _download_model_worker(self, space_id: str, model_id: str) -> None:
        rec = self._recipes[space_id]
        model = next((m for m in rec.models if m.id == model_id), None)
        if not model:
            return
        self.call_from_thread(
            self.notify, f"Downloading {model.name} ({model.size_gb:.2f} GB)...", title="Model Vault"
        )
        try:
            path = download_model(rec, model, hf_token=self._config.huggingface_token)
            self.call_from_thread(self.refresh_all_views)
            self.call_from_thread(self.notify, f"✓ Ready: {path.name}", title="Model Downloaded")
        except Exception as exc:
            self.call_from_thread(self.notify, f"Download failed: {exc}", severity="error")

    def on_models_view_delete_requested(self, msg: ModelsView.DeleteRequested) -> None:
        rec = self._recipes[msg.space_id]
        model = next((m for m in rec.models if m.id == model_id), None) if (model_id := msg.model_id) else None
        if model and delete_model(rec, model):
            self.notify(f"Deleted {model.name}", title="Model Vault")
            self.refresh_all_views()
        else:
            self.notify("Model is not downloaded on disk.", severity="warning")
