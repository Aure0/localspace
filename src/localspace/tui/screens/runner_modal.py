"""Dynamic Native Terminal Space Runner modal with TrueColor image & waveform previews."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, RichLog, Select, Static, Switch, TextArea

from localspace.engine.media import render_image_halfblock, render_wav_waveform
from localspace.engine.process import (
    iter_stream_lines,
    resolve_launch_command,
    terminate_process_tree,
)
from localspace.paths import is_windows
from localspace.recipes.schema import LaunchModeSpec, Recipe
from localspace.system.compat import CompatibilityReport
from localspace.tui.themes import CATEGORY_GLYPHS


def _clean_path_input(raw: str) -> str:
    """Strip surrounding quotes added when dragging files into Windows/Linux terminals."""
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        return s[1:-1].strip()
    return s


class RunnerModal(ModalScreen[None]):
    """Auto-generated terminal form runner for CLI & hybrid AI Spaces."""

    BINDINGS = [("escape", "close_modal", "Close")]

    def __init__(
        self,
        recipe: Recipe,
        mode_key: str,
        mode: LaunchModeSpec,
        compat: CompatibilityReport,
    ) -> None:
        super().__init__()
        self._recipe = recipe
        self._mode_key = mode_key
        self._mode = mode
        self._compat = compat
        self._proc: asyncio.subprocess.Process | None = None
        self._run_task: asyncio.Task[None] | None = None
        self._space_running = False

    def compose(self) -> ComposeResult:
        glyph = CATEGORY_GLYPHS.get(self._recipe.category, "✦")

        form_widgets: list[Any] = []
        for inp in self._mode.inputs:
            req_mark = " *" if inp.required else ""
            form_widgets.append(Static(Text(f"{inp.label}{req_mark}"), classes="form-field-label"))
            if inp.help:
                form_widgets.append(Static(Text(inp.help), classes="form-field-help"))
            wid = f"field-{inp.name}"
            if inp.type == "select":
                opts = [(opt, opt) for opt in inp.options]
                val = (
                    str(inp.default)
                    if inp.default in inp.options
                    else (inp.options[0] if inp.options else Select.BLANK)
                )
                form_widgets.append(Select(opts, value=val, id=wid, allow_blank=False))
            elif inp.type == "bool":
                form_widgets.append(Switch(value=bool(inp.default), id=wid))
            elif inp.type == "textarea":
                ta = TextArea(str(inp.default or ""), id=wid)
                ta.styles.height = 5
                form_widgets.append(ta)
            else:
                form_widgets.append(
                    Input(
                        value=str(inp.default or ""),
                        placeholder=inp.placeholder,
                        id=wid,
                    )
                )

        form_scroll = VerticalScroll(*form_widgets, id="runner-form-scroll")
        form_scroll.border_title = "Parameters"

        output_pane = Vertical(
            Static("", id="runner-preview"),
            RichLog(id="runner-log", highlight=True, markup=False, wrap=True, min_width=1),
            id="runner-output-pane",
        )
        output_pane.border_title = "Live Output & Preview"

        children: list[Any] = []
        if self._mode.description:
            children.append(Static(Text(self._mode.description, style="dim"), classes="modal-header"))
        children.append(Horizontal(form_scroll, output_pane, id="runner-body"))
        children.append(
            Horizontal(
                Button("▶ Run Space", id="btn-runner-go", variant="success"),
                Button("■ Stop", id="btn-runner-stop", variant="error", disabled=True),
                Button("Close", id="btn-runner-close", variant="default"),
                classes="modal-footer",
            )
        )

        dialog = Vertical(*children, classes="modal-dialog")
        dialog.border_title = f"{glyph} {self._recipe.name} — {self._mode.label}"
        dialog.border_subtitle = "Esc to close"
        yield dialog

    def on_mount(self) -> None:
        self.call_after_refresh(self._write_idle_hint)

    def _write_idle_hint(self) -> None:
        if self.is_mounted:
            self.query_one("#runner-log", RichLog).write(
                "Configure parameters on the left and click ▶ Run Space to execute locally."
            )

    def _collect_inputs(self) -> tuple[dict[str, Any], list[str]]:
        values: dict[str, Any] = {}
        errors: list[str] = []
        for inp in self._mode.inputs:
            wid = f"#field-{inp.name}"
            if inp.type == "select":
                val = self.query_one(wid, Select).value
                values[inp.name] = "" if val is Select.BLANK else str(val)
            elif inp.type == "bool":
                values[inp.name] = self.query_one(wid, Switch).value
            elif inp.type == "textarea":
                values[inp.name] = self.query_one(wid, TextArea).text.strip()
            else:
                raw_val = self.query_one(wid, Input).value
                values[inp.name] = _clean_path_input(raw_val) if inp.type == "file" else raw_val.strip()

            if inp.required and not values[inp.name]:
                errors.append(f"'{inp.label}' is required.")
            if inp.type == "number" and values[inp.name]:
                try:
                    float(values[inp.name])
                except ValueError:
                    errors.append(f"'{inp.label}' must be a valid number.")
            if inp.type == "file" and values[inp.name]:
                p = Path(str(values[inp.name])).expanduser()
                if not p.exists():
                    errors.append(f"File not found: {p}")
        return values, errors

    async def _execute_runner(self) -> None:
        log = self.query_one("#runner-log", RichLog)
        preview = self.query_one("#runner-preview", Static)
        self._space_running = True
        self.query_one("#btn-runner-go", Button).disabled = True
        self.query_one("#btn-runner-stop", Button).disabled = False
        preview.update("")
        log.clear()

        outputs: list[Path] = []
        try:
            values, errors = self._collect_inputs()
            if errors:
                for e in errors:
                    log.write(f"! {e}")
                return

            cmd, cwd, env = resolve_launch_command(
                recipe=self._recipe,
                mode=self._mode,
                compat=self._compat,
                input_values=values,
            )
            env["PYTHONUNBUFFERED"] = "1"
            env["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
            log.write(f"$ {' '.join(cmd)}")
            log.write(f"Working directory: {cwd}")

            kwargs: dict[str, Any] = {}
            if is_windows():
                kwargs["creationflags"] = getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                ) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            else:
                kwargs["start_new_session"] = True

            self._proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(cwd),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                **kwargs,
            )
            assert self._proc.stdout is not None
            async for line in iter_stream_lines(self._proc.stdout, cr_throttle_sec=0.45):
                if line.startswith("LOCALSPACE_OUTPUT:"):
                    outputs.append(Path(line.split(":", 1)[1].strip()))
                elif self.is_mounted:
                    log.write(line)
            rc = await self._proc.wait()
            if self.is_mounted:
                if rc == 0:
                    log.write("✓ Completed successfully!")
                    await self._render_outputs(outputs)
                else:
                    log.write(f"✖ Process exited with code {rc}")
        except asyncio.CancelledError:
            await terminate_process_tree(self._proc)
        except Exception as exc:
            if self.is_mounted:
                log.write(f"✖ Error: {exc}")
        finally:
            self._space_running = False
            self._proc = None
            if self.is_mounted:
                self.query_one("#btn-runner-go", Button).disabled = False
                self.query_one("#btn-runner-stop", Button).disabled = True

    async def _render_outputs(self, outputs: list[Path]) -> None:
        if not outputs or not self.is_mounted:
            return
        preview = self.query_one("#runner-preview", Static)
        first = outputs[-1]
        if not first.exists():
            return
        ext = first.suffix.lower()
        if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            try:
                art = await asyncio.to_thread(render_image_halfblock, first, 52, 14)
                if self.is_mounted:
                    combined = Text()
                    combined.append(f"Image Output: {first}\n", style="bold green")
                    combined.append_text(art)
                    preview.update(combined)
                return
            except Exception:
                pass
        if ext == ".wav":
            wf = await asyncio.to_thread(render_wav_waveform, first, 48)
            if self.is_mounted:
                preview.update(Text(f"♪ {first}\n{wf}", style="bold cyan"))
            return
        listing = "\n".join(f"• {p}" for p in outputs)
        preview.update(Text(f"Saved Output(s):\n{listing}", style="bold green"))

    async def _stop_proc(self) -> None:
        await terminate_process_tree(self._proc)
        if self._run_task and not self._run_task.done():
            self._run_task.cancel()

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-runner-go" and not self._space_running:
            self._run_task = asyncio.create_task(self._execute_runner())
        elif event.button.id == "btn-runner-stop":
            await self._stop_proc()
        elif event.button.id == "btn-runner-close":
            await self._stop_proc()
            self.dismiss(None)

    async def action_close_modal(self) -> None:
        await self._stop_proc()
        self.dismiss(None)
