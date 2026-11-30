"""Live multi-step installation modal with streaming logs and instant launch option."""

from __future__ import annotations

import time

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, ProgressBar, RichLog, Static

from localspace.engine.installer import install_space
from localspace.recipes.schema import Recipe
from localspace.system.compat import ComputePlan
from localspace.system.probe import SystemProfile


class InstallModal(ModalScreen[str | None]):
    """Modal that runs Space installation in a background thread with live streaming output.

    Dismisses with:
      - ``"launch"`` if user clicks Launch Now after success
      - ``"installed"`` if closed after success
      - ``None`` if failed or dismissed
    """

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

    def compose(self) -> ComposeResult:
        from localspace.tui.themes import CATEGORY_GLYPHS

        glyph = CATEGORY_GLYPHS.get(self._recipe.category, "✦")
        dialog = Vertical(
            Static("Preparing zero-error isolated environment...", id="install-step-label"),
            ProgressBar(total=100, show_eta=False, id="install-progress-bar"),
            RichLog(id="install-log", highlight=True, markup=False, wrap=True, min_width=1),
            Horizontal(
                Button("▶ Launch Now", id="btn-install-launch", variant="success", disabled=True),
                Button("Close", id="btn-install-close", variant="primary", disabled=True),
                classes="modal-footer",
            ),
            classes="modal-dialog",
        )
        dialog.border_title = f"⬇ Installing {glyph} {self._recipe.name}"
        dialog.border_subtitle = f"{self._plan.backend.upper()} · {self._plan.torch_index_tag}"
        yield dialog

    def on_mount(self) -> None:
        self._run_install()

    @work(thread=True)
    def _run_install(self) -> None:
        def on_log(line: str) -> None:
            self.app.call_from_thread(self._append_log, line)

        def on_progress(step: int, total: int, label: str) -> None:
            pct = int((step / max(1, total)) * 100)
            self.app.call_from_thread(self._update_step, f"Step {step}/{total}: {label}", pct)

        try:
            install_space(
                recipe=self._recipe,
                profile=self._profile,
                plan=self._plan,
                force_cpu=self._force_cpu,
                reinstall=self._reinstall,
                log_cb=on_log,
                progress_cb=on_progress,
            )
            elapsed = time.perf_counter() - self._t0
            self.app.call_from_thread(self._finish_success, elapsed)
        except Exception as exc:
            self.app.call_from_thread(self._finish_error, str(exc))

    def _append_log(self, line: str) -> None:
        if self.is_mounted:
            self.query_one("#install-log", RichLog).write(line)

    def _update_step(self, label: str, pct: int) -> None:
        if self.is_mounted:
            self.query_one("#install-step-label", Static).update(label)
            self.query_one("#install-progress-bar", ProgressBar).update(progress=pct)

    def _finish_success(self, elapsed: float) -> None:
        self._done = True
        self._succeeded = True
        if self.is_mounted:
            self.query_one("#install-step-label", Static).update(
                Text(f"✓ Installed & verified in {elapsed:.1f}s!", style="bold green")
            )
            self.query_one("#install-progress-bar", ProgressBar).update(progress=100)
            self.query_one("#btn-install-launch", Button).disabled = False
            self.query_one("#btn-install-close", Button).disabled = False

    def _finish_error(self, message: str) -> None:
        self._done = True
        self._succeeded = False
        if self.is_mounted:
            self.query_one("#install-step-label", Static).update(
                Text(f"✖ Installation failed: {message}", style="bold red")
            )
            self.query_one("#btn-install-close", Button).disabled = False

    def action_close_if_done(self) -> None:
        if self._done:
            self.dismiss("installed" if self._succeeded else None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-install-launch" and self._succeeded:
            self.dismiss("launch")
        elif event.button.id == "btn-install-close" and self._done:
            self.dismiss("installed" if self._succeeded else None)
