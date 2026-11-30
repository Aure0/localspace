"""Rich inspector pane for a selected Local Space with hardware fit, per-Space controls, profiles & models."""

from __future__ import annotations

from rich.table import Table
from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Select, Static

from localspace.engine.models import is_model_downloaded
from localspace.recipes.loader import CATEGORY_META
from localspace.recipes.schema import Recipe
from localspace.state import AppConfig, SpaceInstallState, SpaceSettings
from localspace.system.compat import CompatibilityReport, ComputePlan
from localspace.system.probe import SystemProfile
from localspace.tui.widgets.space_list import COMPAT_STYLES


class SpaceDetailPanel(VerticalScroll):
    """Scrollable inspector displaying everything needed to configure, install, and launch a Space."""

    class InstallRequested(Message):
        def __init__(self, space_id: str, force_cpu: bool = False, reinstall: bool = False) -> None:
            super().__init__()
            self.space_id = space_id
            self.force_cpu = force_cpu
            self.reinstall = reinstall

    class LaunchRequested(Message):
        def __init__(self, space_id: str, mode_key: str) -> None:
            super().__init__()
            self.space_id = space_id
            self.mode_key = mode_key

    class StopRequested(Message):
        def __init__(self, space_id: str) -> None:
            super().__init__()
            self.space_id = space_id

    class UninstallRequested(Message):
        def __init__(self, space_id: str) -> None:
            super().__init__()
            self.space_id = space_id

    class ModelDownloadRequested(Message):
        def __init__(self, space_id: str, model_id: str) -> None:
            super().__init__()
            self.space_id = space_id
            self.model_id = model_id

    class FavoriteToggled(Message):
        def __init__(self, space_id: str) -> None:
            super().__init__()
            self.space_id = space_id

    class ConfigureRequested(Message):
        def __init__(self, space_id: str) -> None:
            super().__init__()
            self.space_id = space_id

    class ForkRecipeRequested(Message):
        def __init__(self, space_id: str) -> None:
            super().__init__()
            self.space_id = space_id

    class ProfileSelected(Message):
        def __init__(self, space_id: str, profile_name: str | None) -> None:
            super().__init__()
            self.space_id = space_id
            self.profile_name = profile_name

    def __init__(self) -> None:
        super().__init__(id="space-detail-pane")
        self._recipe: Recipe | None = None
        self._state: SpaceInstallState | None = None
        self._compat: CompatibilityReport | None = None
        self._profile: SystemProfile | None = None
        self._plan: ComputePlan | None = None
        self._config: AppConfig | None = None
        self._space_settings: SpaceSettings = SpaceSettings()
        self._running: bool = False
        self._rebuilding: bool = False

    def compose(self) -> ComposeResult:
        yield Static("Select a Space from the catalog to inspect hardware fit, settings, and launch.", id="detail-empty")

    def show_empty(self, message: str) -> None:
        self._recipe = None
        self._rebuild_empty(message)

    @work(exclusive=True, group="detail")
    async def _rebuild_empty(self, message: str) -> None:
        await self.remove_children()
        await self.mount(Static(message, id="detail-empty"))

    def show_space(
        self,
        recipe: Recipe,
        state: SpaceInstallState,
        compat: CompatibilityReport,
        profile: SystemProfile,
        plan: ComputePlan,
        is_running: bool = False,
        config: AppConfig | None = None,
    ) -> None:
        self._recipe = recipe
        self._state = state
        self._compat = compat
        self._profile = profile
        self._plan = plan
        self._config = config or AppConfig()
        self._space_settings = self._config.get_space_settings(recipe.id)
        self._running = is_running
        self._rebuild()

    @work(exclusive=True, group="detail")
    async def _rebuild(self) -> None:
        if not self._recipe or not self._state or not self._compat or not self._profile or not self._plan:
            return
        self._rebuilding = True
        try:
            recipe = self._recipe
            state = self._state
            compat = self._compat
            profile = self._profile
            plan = self._plan
            cfg = self._config or AppConfig()
            ss = self._space_settings
            eff = ss.resolve()

            await self.remove_children()

            cat_label, cat_icon = CATEGORY_META.get(recipe.category, (recipe.category.title(), "✦"))
            hero = Text()
            if ss.favorite:
                hero.append("★ ", style="bold yellow")
            hero.append(f"{recipe.icon}  {recipe.name}", style="bold")
            hero.append(f"   [{cat_icon} {cat_label}]", style="cyan")
            hero.append(f"   {recipe.license}", style="dim")
            if recipe.is_custom:
                hero.append("   [Custom YAML]", style="bold magenta")
            if eff.profile_name:
                hero.append(f"   [Profile: {eff.profile_name}]", style="bold yellow")
            hero.append("\n")
            hero.append(recipe.tagline, style="italic")
            hero.append("\n\n")
            hero.append(recipe.description.strip())

            await self.mount(Static(hero, classes="detail-hero"))

            # Primary Lifecycle Action Bar
            buttons: list[Button] = []
            if state.status != "installed":
                label = "↻ Repair" if state.status == "broken" else "⬇ Install Space"
                buttons.append(
                    Button(
                        label,
                        id="btn-install",
                        variant="primary",
                        disabled=(compat.level == "unsupported"),
                    )
                )
                if plan.backend == "cuda" and recipe.requirements.cpu_supported:
                    buttons.append(Button("Install (CPU)", id="btn-install-cpu", variant="default"))
            else:
                if self._running:
                    buttons.append(Button("■ Stop", id="btn-stop", variant="error"))
                for idx, (mkey, mspec) in enumerate(recipe.launch.modes.items()):
                    icon = "▶" if mspec.kind != "webui" else "🌐"
                    variant = "success" if idx == 0 else "primary"
                    buttons.append(Button(f"{icon} {mspec.label}", name=f"launch:{mkey}", variant=variant))
                buttons.append(Button("↻ Reinstall", id="btn-reinstall", variant="default"))
                buttons.append(Button("✕ Uninstall", id="btn-uninstall", variant="error"))

            await self.mount(Horizontal(*buttons, classes="detail-actions"))

            # Per-Space Customization & Quick Profile Utility Row
            fav_label = "★ Starred" if ss.favorite else "☆ Favorite"
            cfg_label = "⚙ Settings *" if ss.has_overrides() else "⚙ Settings"
            util_widgets: list = [
                Button(fav_label, id="btn-favorite", variant="warning" if ss.favorite else "default"),
                Button(cfg_label, id="btn-space-settings", variant="primary" if ss.has_overrides() else "default"),
                Button("✎ Fork YAML", id="btn-fork-recipe", variant="default"),
            ]
            if ss.profiles:
                opts = [("Profile: Base", "__none__")] + [
                    (f"Profile: {pname}", pname) for pname in sorted(ss.profiles.keys())
                ]
                cur_prof = ss.active_profile if ss.active_profile in ss.profiles else "__none__"
                util_widgets.append(
                    Select(opts, value=cur_prof, allow_blank=False, id="select-space-profile")
                )
            await self.mount(Horizontal(*util_widgets, classes="detail-utility-bar"))

            if state.status == "broken" and state.last_error:
                err_txt = Text()
                err_txt.append("Last install issue: ", style="bold red")
                err_txt.append(state.last_error)
                if state.install_log:
                    err_txt.append(f"\nLog: {state.install_log}", style="dim")
                await self.mount(Vertical(Static(err_txt), classes="section-card"))

            # Hardware Fit & Effective Configuration Card
            fit_table = Table.grid(padding=(0, 2))
            fit_table.add_column(style="bold dim", width=20)
            fit_table.add_column()
            cstyle = COMPAT_STYLES.get(compat.level, "white")
            fit_table.add_row("Compatibility", Text(f"{compat.badge_icon} {compat.badge_label}", style=cstyle))
            backend_suffix = " (Space override)" if eff.backend_override != "auto" else ""
            fit_table.add_row(
                "Compute Backend",
                f"{plan.backend.upper()} ({plan.torch_index_tag}) · Tier: {plan.vram_tier}{backend_suffix}"
                + (f" · {plan.gpu_name}" if plan.gpu_name else ""),
            )
            fit_table.add_row(
                "VRAM Requirement",
                f"Min {recipe.requirements.min_vram_gb:.0f} GB · Rec {recipe.requirements.recommended_vram_gb:.0f} GB "
                f"(You: {profile.best_vram_gb:.1f} GB)",
            )
            fit_table.add_row(
                "RAM / Free Disk",
                f"Needs {recipe.requirements.min_ram_gb:.0f} GB RAM / ~{recipe.requirements.disk_gb:.0f} GB Disk "
                f"(You: {profile.ram_total_gb:.1f} GB RAM / {profile.disk_free_gb:.1f} GB free)",
            )
            combined_flags = [*compat.resolved_args, *eff.extra_args]
            flags_str = " ".join(combined_flags) if combined_flags else "(default optimal settings)"
            fit_table.add_row("Effective Flags", Text(flags_str, style="cyan"))

            default_mode = recipe.launch.modes.get(recipe.launch.default_mode)
            eff_host = eff.host or cfg.default_host
            eff_port = eff.port or (default_mode.default_port if default_mode else None)
            if eff_port:
                fit_table.add_row("Server Endpoint", f"http://{eff_host}:{eff_port}")

            if recipe.install.strategy == "github_release":
                strat_str = f"Prebuilt GitHub Release ({recipe.install.github_release.repo if recipe.install.github_release else ''})"
            else:
                py_ver = eff.python_version_override or recipe.install.python_version
                strat_str = f"Isolated uv Python {py_ver} ({recipe.install.strategy})"
            fit_table.add_row("Install Strategy", strat_str)

            # Summarize any active per-Space customizations clearly
            custom_bits: list[str] = []
            if eff.profile_name:
                custom_bits.append(f"profile={eff.profile_name}")
            if eff.extra_args:
                custom_bits.append(f"+{len(eff.extra_args)} extra arg(s)")
            if eff.env:
                custom_bits.append(f"{len(eff.env)} custom env var(s)")
            if eff.default_model_id:
                custom_bits.append(f"model={eff.default_model_id}")
            if eff.extra_pip_packages:
                custom_bits.append(f"+{len(eff.extra_pip_packages)} pip pkg(s)")
            if eff.output_dir_override:
                custom_bits.append(f"out={eff.output_dir_override}")
            if custom_bits:
                fit_table.add_row("Space Overrides", Text(" · ".join(custom_bits), style="bold magenta"))

            if recipe.install.patches:
                fit_table.add_row(
                    "Zero-Error Patches",
                    Text(f"{len(recipe.install.patches)} automatic compatibility fix(es)", style="green"),
                )

            notes = Text()
            for r in compat.reasons:
                notes.append(f"• {r}\n", style="dim")
            for w in compat.warnings:
                notes.append(f"⚠ {w}\n", style="yellow")
            if recipe.install.post_install_notes:
                notes.append(f"ℹ {recipe.install.post_install_notes}\n", style="cyan")

            fit_card = Vertical(
                Static("Hardware Fit & Effective Configuration", classes="section-title"),
                Static(fit_table),
                Static(notes) if str(notes).strip() else Static(""),
                classes="section-card",
            )
            await self.mount(fit_card)

            # Models Card
            if recipe.models:
                model_widgets: list = [Static("Recommended Local Models", classes="section-title")]
                for m in recipe.models:
                    downloaded = is_model_downloaded(recipe.id, m)
                    is_pinned = eff.default_model_id == m.id
                    is_rec = m.id == compat.recommended_model_id
                    row_txt = Text()
                    row_txt.append("✓ " if downloaded else "○ ", style="bold green" if downloaded else "dim")
                    row_txt.append(m.name, style="bold")
                    row_txt.append(f"  ({m.size_gb:.2f} GB)", style="dim")
                    if is_pinned:
                        row_txt.append("  ⚙ Pinned Default", style="bold magenta")
                    elif is_rec:
                        row_txt.append("  ★ Recommended", style="bold yellow")
                    if m.description:
                        row_txt.append(f"\n  {m.description}", style="dim")
                    model_widgets.append(Static(row_txt))
                    if not downloaded:
                        model_widgets.append(
                            Button(f"⬇ Download {m.id}", name=f"dlmodel:{m.id}", variant="default")
                        )
                await self.mount(Vertical(*model_widgets, classes="section-card"))

            # Links & Tags Footer Card
            meta = Text()
            if recipe.repo_url:
                meta.append("Repository: ", style="bold dim")
                meta.append(recipe.repo_url + "\n", style="underline cyan")
            if recipe.source_path:
                meta.append("Recipe YAML: ", style="bold dim")
                meta.append(recipe.source_path + "\n", style="dim")
            if recipe.tags:
                meta.append("Tags: ", style="bold dim")
                meta.append("  ".join(f"#{tag}" for tag in recipe.tags), style="magenta")
            await self.mount(Vertical(Static(meta), classes="section-card"))
        finally:
            self._rebuilding = False

    def on_select_changed(self, event: Select.Changed) -> None:
        if self._rebuilding or not self._recipe:
            return
        if event.select.id == "select-space-profile":
            val = str(event.value)
            chosen = None if val in ("__none__", "") else val
            self.post_message(self.ProfileSelected(self._recipe.id, chosen))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if not self._recipe:
            return
        bid = event.button.id or ""
        bname = event.button.name or ""
        sid = self._recipe.id
        if bid == "btn-install":
            self.post_message(self.InstallRequested(sid, force_cpu=False, reinstall=False))
        elif bid == "btn-install-cpu":
            self.post_message(self.InstallRequested(sid, force_cpu=True, reinstall=False))
        elif bid == "btn-reinstall":
            self.post_message(self.InstallRequested(sid, force_cpu=False, reinstall=True))
        elif bid == "btn-uninstall":
            self.post_message(self.UninstallRequested(sid))
        elif bid == "btn-stop":
            self.post_message(self.StopRequested(sid))
        elif bid == "btn-favorite":
            self.post_message(self.FavoriteToggled(sid))
        elif bid == "btn-space-settings":
            self.post_message(self.ConfigureRequested(sid))
        elif bid == "btn-fork-recipe":
            self.post_message(self.ForkRecipeRequested(sid))
        elif bname.startswith("launch:"):
            mode_key = bname.split(":", 1)[1]
            self.post_message(self.LaunchRequested(sid, mode_key))
        elif bname.startswith("dlmodel:"):
            model_id = bname.split(":", 1)[1]
            self.post_message(self.ModelDownloadRequested(sid, model_id))
