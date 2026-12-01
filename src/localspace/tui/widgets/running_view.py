"""Running Spaces manager & live colorized log streaming console."""

from __future__ import annotations

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Button, ListItem, ListView, RichLog, Static

from localspace.engine.browser import open_space_window
from localspace.engine.process import ManagedProcess, ProcessSupervisor
from localspace.state import load_config


class _ProcessRow(ListItem):
    def __init__(self, mp: ManagedProcess) -> None:
        super().__init__()
        self.space_id = mp.space_id
        self.mp = mp

    def compose(self) -> ComposeResult:
        t = Text()
        dot_style = {
            "running": "bold green",
            "starting": "bold yellow",
            "stopped": "dim",
            "error": "bold red",
        }.get(self.mp.status, "dim")
        t.append("● ", style=dot_style)
        t.append(self.mp.space_name, style="bold")
        t.append(f"\n  {self.mp.status.upper()}", style=dot_style)
        if self.mp.port:
            t.append(f" · :{self.mp.port}", style="cyan")
        if self.mp.pid:
            t.append(f" · PID {self.mp.pid}", style="dim")
        yield Static(t)


class RunningView(Horizontal):
    """Split pane showing managed background servers and live log output."""

    class StopProcessRequested(Message):
        def __init__(self, space_id: str) -> None:
            super().__init__()
            self.space_id = space_id

    class StopAllRequested(Message):
        pass

    def __init__(self, supervisor: ProcessSupervisor) -> None:
        super().__init__(id="running-split")
        self._supervisor = supervisor
        self._selected_id: str | None = None
        self._list_busy: bool = False
        self._list_pending: bool = False

    def compose(self) -> ComposeResult:
        list_pane = Vertical(ListView(id="running-list"), id="running-list-pane")
        list_pane.border_title = "Active & Recent Spaces"
        yield list_pane

        console_pane = Vertical(
            Horizontal(
                Static(
                    "No active Spaces — press 1 to launch a Space Studio",
                    id="running-url",
                ),
                Button("↗ Open Window", id="btn-open-url", variant="primary", disabled=True),
                Button("■ Stop", id="btn-stop-proc", variant="error", disabled=True),
                Button("Stop All", id="btn-stop-all", variant="default"),
                id="running-toolbar",
            ),
            RichLog(id="running-log", highlight=True, markup=False, wrap=True, min_width=1),
            id="running-console-pane",
        )
        console_pane.border_title = "Live Process Console"
        yield console_pane

    def on_mount(self) -> None:
        self._render_selected_console()

    def _status_line(self, mp: ManagedProcess) -> Text:
        t = Text()
        t.append(mp.space_name, style="bold")
        badge_style = {
            "running": "bold green",
            "starting": "bold yellow",
            "stopped": "dim",
            "error": "bold red",
        }.get(mp.status, "dim")
        t.append(f" [{mp.status.upper()}]", style=badge_style)
        if mp.url:
            t.append("  →  ", style="dim")
            t.append(mp.url, style="underline cyan")
        return t

    def refresh_processes(self, select_space_id: str | None = None) -> None:
        if not self.is_mounted:
            return
        if select_space_id:
            self._selected_id = select_space_id
        self._list_pending = True
        if not self._list_busy:
            self._list_busy = True
            self._rebuild_process_list()

    @work(exclusive=False, group="running-list")
    async def _rebuild_process_list(self) -> None:
        try:
            while self._list_pending and self.is_mounted:
                self._list_pending = False
                try:
                    lv = self.query_one("#running-list", ListView)
                except NoMatches:
                    return
                procs = list(self._supervisor.processes.values())
                rows = [_ProcessRow(mp) for mp in procs]
                await lv.clear()
                if rows:
                    await lv.extend(rows)
                if procs and (self._selected_id is None or self._selected_id not in self._supervisor.processes):
                    self._selected_id = procs[0].space_id
                self._render_selected_console()
        except NoMatches:
            pass
        finally:
            self._list_busy = False

    def _render_selected_console(self) -> None:
        if not self.is_mounted:
            return
        try:
            url_lbl = self.query_one("#running-url", Static)
            open_btn = self.query_one("#btn-open-url", Button)
            stop_btn = self.query_one("#btn-stop-proc", Button)
            stop_all_btn = self.query_one("#btn-stop-all", Button)
            log_widget = self.query_one("#running-log", RichLog)
            console_pane = self.query_one("#running-console-pane", Vertical)
        except NoMatches:
            return

        stop_all_btn.label = "Stop All"
        stop_all_btn.disabled = self._supervisor.active_count() == 0

        mp = self._supervisor.processes.get(self._selected_id) if self._selected_id else None
        if not mp:
            url_lbl.update(Text("No active Spaces — press 1 to launch a Space Studio", style="dim"))
            console_pane.border_subtitle = ""
            open_btn.disabled = True
            stop_btn.label = "■ Stop"
            stop_btn.disabled = True
            log_widget.clear()
            log_widget.write(
                Text(
                    "Active Space Studios (Face Restore, Bark, ComfyUI, Whisper, etc.) stream all live logs and clickable URLs here.",
                    style="dim",
                )
            )
            return

        url_lbl.update(self._status_line(mp))
        open_btn.disabled = not bool(mp.url)
        console_pane.border_subtitle = f"Log: {mp.log_path}" if mp.log_path else ""
        stop_btn.label = "■ Stop"
        stop_btn.disabled = mp.status not in ("starting", "running")

        log_widget.clear()
        for line in list(mp.logs):
            log_widget.write(line)

    def append_log(self, space_id: str, line: str) -> None:
        if not self.is_mounted:
            return
        if space_id == self._selected_id:
            try:
                self.query_one("#running-log", RichLog).write(line)
                if line.startswith("[LocalSpace]"):
                    mp = self._supervisor.processes.get(space_id)
                    if mp:
                        self.query_one("#running-url", Static).update(self._status_line(mp))
            except NoMatches:
                pass

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if isinstance(event.item, _ProcessRow):
            self._selected_id = event.item.space_id
            self._render_selected_console()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-open-url" and self._selected_id:
            mp = self._supervisor.processes.get(self._selected_id)
            if mp and mp.url:
                cfg = load_config()
                how = open_space_window(mp.url, app_window=cfg.open_in_app_window)
                self.app.notify(f"Opened {mp.url} in {how}", title=mp.space_name)
        elif bid == "btn-stop-proc" and self._selected_id:
            event.button.label = "⏳ Stopping…"
            event.button.disabled = True
            self.post_message(self.StopProcessRequested(self._selected_id))
        elif bid == "btn-stop-all":
            event.button.label = "⏳ Stopping…"
            event.button.disabled = True
            self.post_message(self.StopAllRequested())
