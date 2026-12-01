"""Live multi-step installation modal with streaming logs and instant launch option."""

from __future__ import annotations

import time

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, ProgressBar, RichLog, Static

from localspace.engine.installer import install_space
from localspace.paths import get_logs_dir
from localspace.recipes.schema import Recipe
from localspace.system.compat import ComputePlan
from localspace.system.probe import SystemProfile


class InstallModal(ModalScreen[str | None]):
    """Modal that runs verbose Space installation with live download progress and auto-returns to Space page."""

    BINDINGS = [("escape", "close_if_done", "Close")]

    def __init__(
        self,
        recipe: Recipe,
        profile: SystemProfile,
        plan: ComputePlan,
        force_cpu: bool = False,
        reinstall: bool = False,
    ) -> None:
        super().__init__()
        self._recipe = recipe
        self._profile = profile
        self._plan = plan
        self._force_cpu = force_cpu
        self._reinstall = reinstall
        self._done = False
        self._succeeded = False
        self._t0 = time.perf_counter()
        self._elapsed_timer: Timer | None = None
        self._auto_close_timer: Timer | None = None
        self._countdown: int = 3
        self._log_file = get_logs_dir() / f"install-{recipe.id}.log"

    def compose(self) -> ComposeResult:
        from localspace.tui.themes import CATEGORY_GLYPHS

        glyph = CATEGORY_GLYPHS.get(self._recipe.category, "✦")
        dialog = Vertical(
            Static("Preparing zero-error isolated environment...", id="install-step-label"),
            Static(Text("Waiting for package resolver / download stream...", style="dim"), id="install-dl-label"),
            ProgressBar(total=100, show_eta=False, id="install-progress-bar"),
            RichLog(id="install-log", highlight=True, markup=False, wrap=True, min_width=1),
            Horizontal(
                Button("⏸ Inspect Logs", id="btn-install-stay", variant="default", disabled=True),
                Button("✓ Back to Space", id="btn-install-close", variant="success", disabled=True),
                classes="modal-footer",
            ),
            id="install-dialog",
            classes="modal-dialog",
        )
        dialog.border_title = f"⬇ Installing {glyph} {self._recipe.name}"
        dialog.border_subtitle = f"{self._plan.backend.upper()} · {self._plan.torch_index_tag} · 00:00"
        yield dialog

    def on_mount(self) -> None:
        self._elapsed_timer = self.set_interval(1.0, self._tick_elapsed)
        self._append_log(f"Verbose install log file: {self._log_file}")
        self._run_install()

    def _tick_elapsed(self) -> None:
        if self._done or not self.is_mounted:
            return
        secs = int(time.perf_counter() - self._t0)
        mm, ss = divmod(secs, 60)
        try:
            self.query_one("#install-dialog", Vertical).border_subtitle = (
                f"{self._plan.backend.upper()} · {self._plan.torch_index_tag} · {mm:02d}:{ss:02d}"
            )
        except NoMatches:
            pass

    @work(thread=True)
    def _run_install(self) -> None:
        def on_log(line: str) -> None:
            if self.is_mounted:
                self.app.call_from_thread(self._append_log, line)

        def on_progress(step: int, total: int, label: str) -> None:
            pct = int((step / max(1, total)) * 100)
            if self.is_mounted:
                self.app.call_from_thread(self._update_step, f"Step {step}/{total}: {label}", pct)

        def on_status(status_line: str) -> None:
            if self.is_mounted:
                self.app.call_from_thread(self._update_dl_status, status_line)

        try:
            install_space(
                recipe=self._recipe,
                profile=self._profile,
                plan=self._plan,
                force_cpu=self._force_cpu,
                reinstall=self._reinstall,
                log_cb=on_log,
                progress_cb=on_progress,
                status_cb=on_status,
            )
            elapsed = time.perf_counter() - self._t0
            if self.is_mounted:
                self.app.call_from_thread(self._finish_success, elapsed)
        except Exception as exc:
            if self.is_mounted:
                self.app.call_from_thread(self._finish_error, str(exc))

    def _append_log(self, line: str) -> None:
        if self.is_mounted:
            try:
                self.query_one("#install-log", RichLog).write(line)
            except NoMatches:
                pass

    def _update_step(self, label: str, pct: int) -> None:
        if self.is_mounted:
            try:
                self.query_one("#install-step-label", Static).update(Text(label, style="bold"))
                self.query_one("#install-progress-bar", ProgressBar).update(progress=pct)
            except NoMatches:
                pass

    def _update_dl_status(self, status_line: str) -> None:
        if self.is_mounted and not self._done:
            try:
                self.query_one("#install-dl-label", Static).update(Text(status_line, style="cyan"))
            except NoMatches:
                pass

    def _finish_success(self, elapsed: float) -> None:
        self._done = True
        self._succeeded = True
        if self._elapsed_timer:
            self._elapsed_timer.stop()
        if self.is_mounted:
            try:
                self._countdown = 3
                self.query_one("#install-dialog", Vertical).border_subtitle = (
                    f"✓ Ready in {elapsed:.1f}s · Log saved"
                )
                self.query_one("#install-step-label", Static).update(
                    Text(
                        f"✓ {self._recipe.name} installed & verified in {elapsed:.1f}s! "
                        f"Returning to Space page in {self._countdown}s...",
                        style="bold green",
                    )
                )
                self.query_one("#install-dl-label", Static).update(
                    Text(f"Full install log saved: {self._log_file}", style="dim")
                )
                self.query_one("#install-progress-bar", ProgressBar).update(progress=100)
                self.query_one("#btn-install-stay", Button).disabled = False
                self.query_one("#btn-install-close", Button).disabled = False
                self._auto_close_timer = self.set_interval(1.0, self._tick_auto_close)
            except NoMatches:
                pass

    def _tick_auto_close(self) -> None:
        if not self.is_mounted:
            return
        self._countdown -= 1
        if self._countdown <= 0:
            if self._auto_close_timer:
                self._auto_close_timer.stop()
            self.dismiss("installed")
            return
        try:
            self.query_one("#install-step-label", Static).update(
                Text(
                    f"✓ {self._recipe.name} installed & verified! "
                    f"Returning to Space page in {self._countdown}s...",
                    style="bold green",
                )
            )
        except NoMatches:
            pass

    def _finish_error(self, message: str) -> None:
        self._done = True
        self._succeeded = False
        if self._elapsed_timer:
            self._elapsed_timer.stop()
        if self.is_mounted:
            try:
                self.query_one("#install-dialog", Vertical).border_subtitle = f"✖ Failed · Log: {self._log_file.name}"
                self.query_one("#install-step-label", Static).update(
                    Text(f"✖ Installation failed: {message}", style="bold red")
                )
                self.query_one("#install-dl-label", Static).update(
                    Text(f"See full log: {self._log_file}", style="dim")
                )
                btn = self.query_one("#btn-install-close", Button)
                btn.label = "Close"
                btn.variant = "error"
                btn.disabled = False
            except NoMatches:
                pass

    def action_close_if_done(self) -> None:
        if self._done:
            if self._auto_close_timer:
                self._auto_close_timer.stop()
            self.dismiss("installed" if self._succeeded else None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-install-stay" and self._succeeded:
            if self._auto_close_timer:
                self._auto_close_timer.stop()
            event.button.disabled = True
            try:
                self.query_one("#install-step-label", Static).update(
                    Text(
                        f"✓ {self._recipe.name} installed! Inspect full logs below or click Back to Space.",
                        style="bold green",
                    )
                )
            except NoMatches:
                pass
        elif event.button.id == "btn-install-close" and self._done:
            if self._auto_close_timer:
                self._auto_close_timer.stop()
            self.dismiss("installed" if self._succeeded else None)
