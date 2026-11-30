"""Rich inspector pane for a selected Local Space with hardware fit, actions, and models."""

from __future__ import annotations

from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Static

from localspace.engine.models import is_model_downloaded
from localspace.recipes.loader import CATEGORY_META
from localspace.recipes.schema import Recipe
from localspace.state import SpaceInstallState
from localspace.system.compat import CompatibilityReport, ComputePlan
from localspace.system.probe import SystemProfile
from localspace.tui.widgets.space_list import COMPAT_STYLES


class SpaceDetailPanel(VerticalScroll):
    """Scrollable inspector displaying everything needed to understand, install, and launch a Space."""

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

    def __init__(self) -> None:
        super().__init__(id="space-detail-pane")
        self._recipe: Recipe | None = None
        self._state: SpaceInstallState | None = None
        self._compat: CompatibilityReport | None = None
        self._profile: SystemProfile | None = None
        self._plan: ComputePlan | None = None
        self._running: bool = False

    def compose(self) -> ComposeResult:
        yield Static("Select a Space from the catalog to inspect hardware fit and launch.", id="detail-empty")

    def show_empty(self, message: str) -> None:
        self._recipe = None
        self.run_worker(self._rebuild_empty(message), exclusive=True)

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
    ) -> None:
        self._recipe = recipe
        self._state = state
        self._compat = compat
        self._profile = profile
        self._plan = plan
        self._running = is_running
        self.run_worker(self._rebuild(), exclusive=True)

    async def _rebuild(self) -> None:
        if not self._recipe or not self._state or not self._compat or not self._profile or not self._plan:
            return
        recipe = self._recipe
        state = self._state
        compat = self._compat
        profile = self._profile
        plan = self._plan

        await self.remove_children()

        cat_label, cat_icon = CATEGORY_META.get(recipe.category, (recipe.category.title(), "✦"))
        hero = Text()
        hero.append(f"{recipe.icon}  {recipe.name}", style="bold")
        hero.append(f"   [{cat_icon} {cat_label}]", style="cyan")
        hero.append(f"   {recipe.license}", style="dim")
        hero.append("\n")
        hero.append(recipe.tagline, style="italic")
        hero.append("\n\n")
        hero.append(recipe.description.strip())

        self.mount(Static(hero, classes="detail-hero"))

        # Action Bar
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
                buttons.append(Button("Install (CPU Mode)", id="btn-install-cpu", variant="default"))
        else:
            if self._running:
                buttons.append(Button("■ Stop Running", id="btn-stop", variant="error"))
            # Show launch buttons for every declared mode (Hybrid: Terminal + WebUI!)
            for idx, (mkey, mspec) in enumerate(recipe.launch.modes.items()):
                icon = "💬" if mspec.kind == "native_chat" else ("⌨" if mspec.kind == "native_runner" else "🌐")
                variant = "success" if idx == 0 else "primary"
                buttons.append(Button(f"{icon} {mspec.label}", name=f"launch:{mkey}", variant=variant))
            buttons.append(Button("↻ Reinstall", id="btn-reinstall", variant="default"))
            buttons.append(Button("🗑 Uninstall", id="btn-uninstall", variant="error"))

        self.mount(Horizontal(*buttons, classes="detail-actions"))

        if state.status == "broken" and state.last_error:
            err_txt = Text()
            err_txt.append("Last install issue: ", style="bold red")
            err_txt.append(state.last_error)
            if state.install_log:
                err_txt.append(f"\nLog: {state.install_log}", style="dim")
            self.mount(Vertical(Static(err_txt), classes="section-card"))

        # Hardware Fit Card
        fit_table = Table.grid(padding=(0, 2))
        fit_table.add_column(style="bold dim", width=18)
        fit_table.add_column()
        cstyle = COMPAT_STYLES.get(compat.level, "white")
        fit_table.add_row("Compatibility", Text(f"{compat.badge_icon} {compat.badge_label}", style=cstyle))
        fit_table.add_row(
            "Compute Backend",
            f"{plan.backend.upper()} ({plan.torch_index_tag})"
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
        flags_str = " ".join(compat.resolved_args) if compat.resolved_args else "(default optimal settings)"
        fit_table.add_row("Auto-Tuned Flags", Text(flags_str, style="cyan"))
        if recipe.install.strategy == "github_release":
            strat_str = f"Prebuilt GitHub Release ({recipe.install.github_release.repo if recipe.install.github_release else ''})"
        else:
            strat_str = f"Isolated uv Python {recipe.install.python_version} ({recipe.install.strategy})"
        fit_table.add_row("Install Strategy", strat_str)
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
            Static("Hardware Fit & Auto-Configuration", classes="section-title"),
            Static(fit_table),
            Static(notes) if str(notes).strip() else Static(""),
            classes="section-card",
        )
        self.mount(fit_card)

        # Models Card
        if recipe.models:
            model_widgets: list = [Static("Recommended Local Models", classes="section-title")]
            for m in recipe.models:
                downloaded = is_model_downloaded(recipe.id, m)
                is_rec = m.id == compat.recommended_model_id
                row_txt = Text()
                row_txt.append("✓ " if downloaded else "○ ", style="bold green" if downloaded else "dim")
                row_txt.append(m.name, style="bold")
                row_txt.append(f"  ({m.size_gb:.2f} GB)", style="dim")
                if is_rec:
                    row_txt.append("  ★ Recommended", style="bold yellow")
                if m.description:
                    row_txt.append(f"\n  {m.description}", style="dim")
                model_widgets.append(Static(row_txt))
                if not downloaded:
                    model_widgets.append(
                        Button(f"⬇ Download {m.id}", name=f"dlmodel:{m.id}", variant="default")
                    )
            self.mount(Vertical(*model_widgets, classes="section-card"))

        # Links & Tags Footer Card
        meta = Text()
        if recipe.repo_url:
            meta.append("Repository: ", style="bold dim")
            meta.append(recipe.repo_url + "\n", style="underline cyan")
        if recipe.tags:
            meta.append("Tags: ", style="bold dim")
            meta.append("  ".join(f"#{tag}" for tag in recipe.tags), style="magenta")
        self.mount(Vertical(Static(meta), classes="section-card"))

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
        elif bname.startswith("launch:"):
            mode_key = bname.split(":", 1)[1]
            self.post_message(self.LaunchRequested(sid, mode_key))
        elif bname.startswith("dlmodel:"):
            model_id = bname.split(":", 1)[1]
            self.post_message(self.ModelDownloadRequested(sid, model_id))
