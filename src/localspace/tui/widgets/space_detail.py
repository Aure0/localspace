"""Studio-grade Space Inspector with clean typography, reflowed prose, pill actions, profiles & models."""

from __future__ import annotations

import re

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
from localspace.tui.themes import CATEGORY_GLYPHS
from localspace.tui.widgets.space_list import COMPAT_STYLES

_SINGLE_NL_RE = re.compile(r"(?<!\n)\n(?!\n)")


def _reflow_prose(text: str) -> str:
    """Unwrap hard-wrapped YAML paragraph lines so descriptions flow naturally at any terminal width."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    return _SINGLE_NL_RE.sub(" ", cleaned)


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
        self.border_title = "Inspector"
        self._recipe: Recipe | None = None
        self._state: SpaceInstallState | None = None
        self._compat: CompatibilityReport | None = None
        self._profile: SystemProfile | None = None
        self._plan: ComputePlan | None = None
        self._config: AppConfig | None = None
        self._space_settings: SpaceSettings = SpaceSettings()
        self._space_running: bool = False
        self._rebuilding: bool = False

    def compose(self) -> ComposeResult:
        yield Static(
            "Select a Space from the catalog to inspect hardware fit, settings, and launch.",
            id="detail-empty",
        )

    def show_empty(self, message: str) -> None:
        self._recipe = None
        self.border_title = "Inspector"
        self.border_subtitle = ""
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
        self._space_running = is_running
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

            glyph = CATEGORY_GLYPHS.get(recipe.category, "✦")
            cat_label, _ = CATEGORY_META.get(recipe.category, (recipe.category.title(), "✦"))

            status_tag = (
                "RUNNING"
                if self._space_running
                else ("INSTALLED" if state.status == "installed" else state.status.replace("_", " ").upper())
            )
            self.border_title = f"{glyph} {recipe.name}"
            self.border_subtitle = f"{recipe.id} · {status_tag}"

            await self.remove_children()

            # 1. Accent-bordered Hero Card with smooth reflowed description
            hero = Text()
            if ss.favorite:
                hero.append("★ ", style="bold yellow")
            hero.append(recipe.name, style="bold")
            hero.append(f"  {glyph} {cat_label}", style="cyan")
            hero.append(f"  ·  {recipe.license}", style="dim")
            if recipe.is_custom:
                hero.append("  ·  CUSTOM YAML", style="bold magenta")
            if eff.profile_name:
                hero.append(f"  ·  PROFILE: {eff.profile_name}", style="bold yellow")
            hero.append("\n")
            hero.append(recipe.tagline, style="italic cyan")
            desc = _reflow_prose(recipe.description)
            if desc:
                hero.append("\n\n")
                hero.append(desc)

            await self.mount(Vertical(Static(hero, classes="detail-hero"), classes="detail-hero-box"))

            # 2. Sleek 1-row Primary Action Pill Bar (Launch / Install only — never clips!)
            buttons: list[Button] = []
            if state.status != "installed":
                label = "↻ Repair Space" if state.status == "broken" else "⬇ Install Space"
                buttons.append(
                    Button(
                        label,
                        id="btn-install",
                        variant="primary",
                        disabled=(compat.level == "unsupported"),
                    )
                )
                if plan.backend == "cuda" and recipe.requirements.cpu_supported:
                    buttons.append(Button("⬇ Install (CPU)", id="btn-install-cpu", variant="default"))
            else:
                if self._space_running:
                    buttons.append(Button("■ Stop", id="btn-stop", variant="error"))
                for idx, (mkey, mspec) in enumerate(recipe.launch.modes.items()):
                    icon = "↗" if mspec.kind == "webui" else "▶"
                    variant = "success" if idx == 0 else "primary"
                    buttons.append(Button(f"{icon} {mspec.label}", name=f"launch:{mkey}", variant=variant))

            await self.mount(Horizontal(*buttons, classes="detail-actions"))

            # 3. Crisp 1-row Space Management Bar (Favorite, Settings, Fork, Reinstall, Remove)
            fav_label = "★ Starred" if ss.favorite else "☆ Star"
            cfg_label = "⚙ Settings *" if ss.has_overrides() else "⚙ Settings"
            util_buttons: list[Button] = [
                Button(fav_label, id="btn-favorite", variant="warning" if ss.favorite else "default"),
                Button(cfg_label, id="btn-space-settings", variant="primary" if ss.has_overrides() else "default"),
                Button("✎ Fork", id="btn-fork-recipe", variant="default"),
            ]
            if state.status == "installed":
                util_buttons.append(Button("↻ Reinstall", id="btn-reinstall", variant="default"))
                util_buttons.append(Button("✕ Remove", id="btn-uninstall", variant="error"))
            await self.mount(Horizontal(*util_buttons, classes="detail-utility-bar"))

            # Dedicated clean Profile Switcher row when Launch Profiles exist
            if ss.profiles:
                opts = [("Base Defaults", "__none__")] + [
                    (pname, pname) for pname in sorted(ss.profiles.keys())
                ]
                cur_prof = ss.active_profile if ss.active_profile in ss.profiles else "__none__"
                await self.mount(
                    Horizontal(
                        Static("Launch Profile:", classes="detail-profile-label"),
                        Select(opts, value=cur_prof, allow_blank=False, id="select-space-profile"),
                        classes="detail-profile-bar",
                    )
                )

            if state.status == "broken" and state.last_error:
                err_txt = Text()
                err_txt.append("Last install issue: ", style="bold red")
                err_txt.append(state.last_error)
                if state.install_log:
                    err_txt.append(f"\nLog: {state.install_log}", style="dim")
                err_card = Vertical(Static(err_txt), classes="section-card")
                err_card.border_title = "! Diagnostics"
                await self.mount(err_card)

            # 4. Hardware Fit & Effective Configuration Card (native border-title!)
            fit_table = Table.grid(padding=(0, 2))
            fit_table.add_column(style="bold dim", width=18)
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
                "RAM / Disk",
                f"Min {recipe.requirements.min_ram_gb:.0f} GB RAM · ~{recipe.requirements.disk_gb:.0f} GB Disk "
                f"({profile.disk_free_gb:.1f} GB free)",
            )
            combined_flags = [*compat.resolved_args, *eff.extra_args]
            flags_str = " ".join(combined_flags) if combined_flags else "(default optimal settings)"
            fit_table.add_row("Effective Flags", Text(flags_str, style="cyan"))

            default_mode = recipe.launch.modes.get(recipe.launch.default_mode)
            eff_host = eff.host or cfg.default_host
            eff_port = eff.port or (default_mode.default_port if default_mode else None)
            if eff_port:
                fit_table.add_row("Server Endpoint", Text(f"http://{eff_host}:{eff_port}", style="underline cyan"))

            if recipe.install.strategy == "github_release":
                strat_str = f"Prebuilt GitHub Release ({recipe.install.github_release.repo if recipe.install.github_release else ''})"
            else:
                py_ver = eff.python_version_override or recipe.install.python_version
                strat_str = f"Isolated uv Python {py_ver} ({recipe.install.strategy})"
            fit_table.add_row("Install Strategy", strat_str)

            custom_bits: list[str] = []
            if eff.profile_name:
                custom_bits.append(f"profile={eff.profile_name}")
            if eff.extra_args:
                custom_bits.append(f"+{len(eff.extra_args)} arg(s)")
            if eff.env:
                custom_bits.append(f"{len(eff.env)} env var(s)")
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
                notes.append(f"  · {r}\n", style="dim")
            for w in compat.warnings:
                notes.append(f"  ▲ {w}\n", style="yellow")
            if recipe.install.post_install_notes:
                notes.append(f"  ℹ {recipe.install.post_install_notes}\n", style="cyan")

            fit_children: list = [Static(fit_table)]
            if str(notes).strip():
                fit_children.append(Static(notes))
            fit_card = Vertical(*fit_children, classes="section-card")
            fit_card.border_title = "Hardware Fit & Effective Configuration"
            await self.mount(fit_card)

            # 5. Inline Models Card (horizontal rows with right-aligned Download buttons!)
            if recipe.models:
                model_rows: list = []
                for m in recipe.models:
                    downloaded = is_model_downloaded(recipe.id, m)
                    is_pinned = eff.default_model_id == m.id
                    is_rec = m.id == compat.recommended_model_id
                    row_txt = Text()
                    row_txt.append("✓ " if downloaded else "○ ", style="bold green" if downloaded else "dim")
                    row_txt.append(m.name, style="bold")
                    row_txt.append(f"  ({m.size_gb:.2f} GB)", style="dim")
                    if is_pinned:
                        row_txt.append("  ⚙ Pinned", style="bold magenta")
                    elif is_rec:
                        row_txt.append("  ★ Recommended", style="bold yellow")
                    if m.description:
                        row_txt.append(f"\n  {m.description}", style="dim")

                    right_widget = (
                        Static(Text("✓ Ready", style="bold green"), classes="model-row-action")
                        if downloaded
                        else Button("⬇ Download", name=f"dlmodel:{m.id}", variant="primary")
                    )
                    model_rows.append(
                        Horizontal(
                            Static(row_txt, classes="model-row-info"),
                            right_widget,
                            classes="model-row",
                        )
                    )
                models_card = Vertical(*model_rows, classes="section-card")
                models_card.border_title = f"Local Models ({len(recipe.models)})"
                await self.mount(models_card)

            # 6. Metadata & Tags Card
            meta = Text()
            if recipe.repo_url:
                meta.append("Repository   ", style="bold dim")
                meta.append(recipe.repo_url + "\n", style="underline cyan")
            if recipe.source_path:
                meta.append("Recipe YAML  ", style="bold dim")
                meta.append(recipe.source_path + "\n", style="dim")
            if recipe.tags:
                meta.append("Tags         ", style="bold dim")
                for idx, tag in enumerate(recipe.tags):
                    if idx:
                        meta.append("  ")
                    meta.append(f"#{tag}", style="magenta")
            meta_card = Vertical(Static(meta), classes="section-card")
            meta_card.border_title = "Links & Metadata"
            await self.mount(meta_card)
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
            event.button.label = "⏳ Removing…"
            event.button.disabled = True
            self.post_message(self.UninstallRequested(sid))
        elif bid == "btn-stop":
            event.button.label = "⏳ Stopping…"
            event.button.disabled = True
            self.post_message(self.StopRequested(sid))
        elif bid == "btn-favorite":
            self.post_message(self.FavoriteToggled(sid))
        elif bid == "btn-space-settings":
            self.post_message(self.ConfigureRequested(sid))
        elif bid == "btn-fork-recipe":
            self.post_message(self.ForkRecipeRequested(sid))
        elif bname.startswith("launch:"):
            mode_key = bname.split(":", 1)[1]
            mode = self._recipe.launch.modes.get(mode_key)
            if mode and mode.kind == "webui":
                event.button.label = "⏳ Launching…"
                event.button.disabled = True
            self.post_message(self.LaunchRequested(sid, mode_key))
        elif bname.startswith("dlmodel:"):
            model_id = bname.split(":", 1)[1]
            self.post_message(self.ModelDownloadRequested(sid, model_id))
