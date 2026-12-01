"""Reusable verbose live-progress modal for Remove, Model Downloads, and Toolchain Bootstrap."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, ProgressBar, RichLog, Static

ActionLogFn = Callable[[str], None]
ActionProgressFn = Callable[[int, str], None]
ActionWorkerFn = Callable[[ActionLogFn, ActionProgressFn], Any]


class ActionProgressModal(ModalScreen[tuple[bool, Any]]):
    """Modal streaming real-time progress bar, elapsed timer, and verbose logs for long tasks."""

    BINDINGS = [("escape", "close_if_done", "Close")]

    def __init__(
        self,
        title: str,
        initial_status: str,
        worker_fn: ActionWorkerFn,
        *,
        subtitle_prefix: str = "Working",
        success_prefix: str = "Completed",
        auto_close_sec: int = 2,
    ) -> None:
        super().__init__()
        self._title = title
        self._initial_status = initial_status
        self._worker_fn = worker_fn
        self._subtitle_prefix = subtitle_prefix
        self._success_prefix = success_prefix
        self._auto_close_sec = auto_close_sec
        self._done = False
        self._succeeded = False
        self._result: Any = None
        self._t0 = time.perf_counter()
        self._elapsed_timer: Timer | None = None
        self._auto_close_timer: Timer | None = None
        self._countdown = auto_close_sec

    def compose(self) -> ComposeResult:
        dialog = Vertical(
            Static(Text(self._initial_status, style="bold cyan"), id="action-status-label"),
            ProgressBar(total=100, show_eta=False, id="action-progress-bar"),
            RichLog(id="action-log", highlight=True, markup=False, wrap=True, min_width=1),
            Horizontal(
                Button("⏸ Inspect Logs", id="btn-action-stay", variant="default", disabled=True),
                Button("✓ Done", id="btn-action-close", variant="success", disabled=True),
                classes="modal-footer",
            ),
            id="action-dialog",
            classes="modal-dialog",
        )
        dialog.border_title = self._title
        dialog.border_subtitle = f"{self._subtitle_prefix} · 00:00"
        yield dialog

    def on_mount(self) -> None:
        self._elapsed_timer = self.set_interval(1.0, self._tick_elapsed)
        self._append_log(self._initial_status)
        self._run_worker()

    def _tick_elapsed(self) -> None:
        if self._done or not self.is_mounted:
            return
        secs = int(time.perf_counter() - self._t0)
        mm, ss = divmod(secs, 60)
        try:
            self.query_one("#action-dialog", Vertical).border_subtitle = (
                f"{self._subtitle_prefix} · {mm:02d}:{ss:02d}"
            )
        except NoMatches:
            pass

    @work(thread=True)
    def _run_worker(self) -> None:
        def on_log(line: str) -> None:
            if self.is_mounted:
                self.app.call_from_thread(self._append_log, line)

        def on_progress(pct: int, status_text: str) -> None:
            if self.is_mounted:
                self.app.call_from_thread(self._update_progress, pct, status_text)

        try:
            res = self._worker_fn(on_log, on_progress)
            elapsed = time.perf_counter() - self._t0
            if self.is_mounted:
                self.app.call_from_thread(self._finish_success, res, elapsed)
        except Exception as exc:
            if self.is_mounted:
                self.app.call_from_thread(self._finish_error, str(exc))

    def _append_log(self, line: str) -> None:
        if not self.is_mounted:
            return
        try:
            self.query_one("#action-log", RichLog).write(line)
        except NoMatches:
            pass

    def _update_progress(self, pct: int, status_text: str) -> None:
        if not self.is_mounted:
            return
        try:
            self.query_one("#action-status-label", Static).update(Text(status_text, style="bold cyan"))
            self.query_one("#action-progress-bar", ProgressBar).update(progress=max(0, min(100, pct)))
        except NoMatches:
            pass

    def _finish_success(self, result: Any, elapsed: float) -> None:
        self._done = True
        self._succeeded = True
        self._result = result
        if self._elapsed_timer:
            self._elapsed_timer.stop()
        if not self.is_mounted:
            return
        try:
            self.query_one("#action-dialog", Vertical).border_subtitle = f"✓ Done in {elapsed:.1f}s"
            self.query_one("#action-progress-bar", ProgressBar).update(progress=100)
            self.query_one("#btn-action-stay", Button).disabled = False
            self.query_one("#btn-action-close", Button).disabled = False
            if self._auto_close_sec > 0:
                self._countdown = self._auto_close_sec
                self.query_one("#action-status-label", Static).update(
                    Text(
                        f"✓ {self._success_prefix} in {elapsed:.1f}s! Closing in {self._countdown}s...",
                        style="bold green",
                    )
                )
                self._auto_close_timer = self.set_interval(1.0, self._tick_auto_close)
            else:
                self.query_one("#action-status-label", Static).update(
                    Text(f"✓ {self._success_prefix} in {elapsed:.1f}s!", style="bold green")
                )
        except NoMatches:
            pass

    def _tick_auto_close(self) -> None:
        if not self.is_mounted:
            return
        self._countdown -= 1
        if self._countdown <= 0:
            if self._auto_close_timer:
                self._auto_close_timer.stop()
            self.dismiss((True, self._result))
            return
        try:
            self.query_one("#action-status-label", Static).update(
                Text(
                    f"✓ {self._success_prefix}! Closing in {self._countdown}s...",
                    style="bold green",
                )
            )
        except NoMatches:
            pass

    def _finish_error(self, message: str) -> None:
        self._done = True
        self._succeeded = False
        self._result = message
        if self._elapsed_timer:
            self._elapsed_timer.stop()
        if not self.is_mounted:
            return
        try:
            self.query_one("#action-dialog", Vertical).border_subtitle = "✖ Failed"
            self.query_one("#action-status-label", Static).update(
                Text(f"✖ Error: {message}", style="bold red")
            )
            self.query_one("#action-log", RichLog).write(f"✖ Error: {message}")
            btn = self.query_one("#btn-action-close", Button)
            btn.label = "Close"
            btn.variant = "error"
            btn.disabled = False
        except NoMatches:
            pass

    def action_close_if_done(self) -> None:
        if self._done:
            if self._auto_close_timer:
                self._auto_close_timer.stop()
            self.dismiss((self._succeeded, self._result))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-action-stay" and self._succeeded:
            if self._auto_close_timer:
                self._auto_close_timer.stop()
            event.button.disabled = True
            try:
                self.query_one("#action-status-label", Static).update(
                    Text(f"✓ {self._success_prefix}! Inspect logs below or click Done.", style="bold green")
                )
            except NoMatches:
                pass
        elif event.button.id == "btn-action-close" and self._done:
            if self._auto_close_timer:
                self._auto_close_timer.stop()
            self.dismiss((self._succeeded, self._result))
