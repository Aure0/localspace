"""Native Terminal LLM Chat screen powered by local llama-server (OpenAI streaming API)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import webbrowser
from pathlib import Path

import httpx
from rich.markdown import Markdown
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, RichLog, Static

from localspace.engine.models import (
    download_model,
    get_expected_model_path,
    is_model_downloaded,
    select_model_for_space,
)
from localspace.engine.process import ManagedProcess, ProcessSupervisor
from localspace.recipes.schema import ModelSpec, Recipe
from localspace.system.compat import CompatibilityReport


class ChatModal(ModalScreen[None]):
    """Streaming terminal chat interface backed by llama.cpp's local HTTP server."""

    BINDINGS = [("escape", "close_chat", "Close")]

    def __init__(
        self,
        recipe: Recipe,
        compat: CompatibilityReport,
        supervisor: ProcessSupervisor,
        host: str = "127.0.0.1",
        hf_token: str | None = None,
    ) -> None:
        super().__init__()
        self._recipe = recipe
        self._compat = compat
        self._supervisor = supervisor
        self._host = host
        self._hf_token = hf_token
        self._messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": "You are a helpful, concise local AI assistant running via LocalSpace.",
            }
        ]
        self._mp: ManagedProcess | None = None
        self._busy = False
        from localspace.state import load_config

        eff = load_config().get_space_settings(recipe.id).resolve()
        self._model_spec: ModelSpec | None = select_model_for_space(
            recipe, compat, preferred_model_id=eff.default_model_id
        )
        self._startup_task: asyncio.Task[None] | None = None

    def compose(self) -> ComposeResult:
        from localspace.tui.themes import CATEGORY_GLYPHS

        glyph = CATEGORY_GLYPHS.get(self._recipe.category, "▸")
        model_label = self._model_spec.name if self._model_spec else "Local LLM"
        dialog = Vertical(
            Static("Starting local inference engine...", id="chat-status"),
            RichLog(id="chat-history", highlight=True, markup=False, wrap=True, min_width=1),
            Horizontal(
                Input(
                    placeholder="Ask anything locally... (Enter to send)",
                    id="chat-prompt",
                    disabled=True,
                ),
                Button("▶ Send", id="btn-chat-send", variant="primary", disabled=True),
                id="chat-input-row",
            ),
            Horizontal(
                Button("↗ Open WebUI", id="btn-chat-webui", variant="default", disabled=True),
                Button("Clear Chat", id="btn-chat-clear", variant="default"),
                Button("Close", id="btn-chat-close", variant="primary"),
                classes="modal-footer",
            ),
            classes="modal-dialog",
        )
        dialog.border_title = f"{glyph} {self._recipe.name} — Terminal Chat"
        dialog.border_subtitle = f"{model_label} · Esc to close"
        yield dialog

    def on_mount(self) -> None:
        self._startup_task = asyncio.create_task(self._ensure_server_ready())

    def on_unmount(self) -> None:
        if self._startup_task and not self._startup_task.done():
            self._startup_task.cancel()

    def _set_status(self, msg: str) -> None:
        if self.is_mounted:
            self.query_one("#chat-status", Static).update(msg)

    async def _ensure_server_ready(self) -> None:
        if not self._model_spec:
            self._set_status("✖ No GGUF model configured in recipe.")
            return

        model_path: Path = get_expected_model_path(self._recipe.id, self._model_spec)
        if not is_model_downloaded(self._recipe.id, self._model_spec):
            self._set_status(
                f"⬇ Downloading recommended model: {self._model_spec.name} ({self._model_spec.size_gb:.1f} GB)..."
            )
            try:
                model_path = await asyncio.to_thread(
                    download_model,
                    self._recipe,
                    self._model_spec,
                    None,
                    self._hf_token,
                )
            except asyncio.CancelledError:
                return
            except Exception as exc:
                self._set_status(f"✖ Model download failed: {exc}")
                return

        self._set_status(f"⚡ Loading {self._model_spec.name} on {self._compat.backend.upper()}...")
        try:
            self._mp = await self._supervisor.start(
                recipe=self._recipe,
                mode_key="terminal_chat",
                compat=self._compat,
                host=self._host,
                model_path=model_path,
            )
        except Exception as exc:
            self._set_status(f"✖ Failed to launch llama-server: {exc}")
            return

        if not self._mp.url:
            self._set_status("✖ llama-server did not expose a local HTTP URL.")
            return

        health_url = f"{self._mp.url}/health"
        server_ready = False
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                for _ in range(120):
                    if not self.is_mounted:
                        return
                    if self._mp.status in ("error", "stopped"):
                        self._set_status(
                            f"✖ llama-server exited unexpectedly (code {self._mp.exit_code}). Check Running tab."
                        )
                        return
                    try:
                        r = await client.get(health_url)
                        if r.status_code == 200:
                            self._mp.status = "running"
                            server_ready = True
                            break
                    except Exception:
                        pass
                    await asyncio.sleep(0.75)
        except asyncio.CancelledError:
            return

        if not self.is_mounted:
            return
        if not server_ready:
            self._set_status(
                "✖ Timed out waiting for llama-server /health. Check the Running tab for server logs."
            )
            return

        self._set_status(f"● Ready · {self._model_spec.name} · {self._mp.url}")
        prompt_in = self.query_one("#chat-prompt", Input)
        prompt_in.disabled = False
        prompt_in.focus()
        self.query_one("#btn-chat-send", Button).disabled = False
        self.query_one("#btn-chat-webui", Button).disabled = False
        self.query_one("#chat-history", RichLog).write(
            Text(
                "✦ Connected to local llama-server. Your prompts never leave this machine.\n",
                style="dim cyan",
            )
        )

    async def _send_prompt(self) -> None:
        if self._busy or not self._mp or not self._mp.url:
            return
        inp = self.query_one("#chat-prompt", Input)
        user_text = inp.value.strip()
        if not user_text:
            return
        inp.value = ""
        self._busy = True
        inp.disabled = True
        self.query_one("#btn-chat-send", Button).disabled = True

        hist = self.query_one("#chat-history", RichLog)
        hist.write(Text(f"\nYou: {user_text}", style="bold cyan"))
        self._messages.append({"role": "user", "content": user_text})

        t0 = time.perf_counter()
        chunks: list[str] = []
        token_count = 0
        self._set_status("Thinking locally...")
        try:
            async with (
                httpx.AsyncClient(timeout=180.0) as client,
                client.stream(
                    "POST",
                    f"{self._mp.url}/v1/chat/completions",
                    json={
                        "messages": self._messages,
                        "stream": True,
                        "temperature": 0.7,
                    },
                ) as resp,
            ):
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        break
                    with contextlib.suppress(Exception):
                        data = json.loads(payload)
                        delta = data["choices"][0]["delta"].get("content", "")
                        if delta:
                            chunks.append(delta)
                            token_count += 1
                            if token_count % 12 == 0:
                                el = max(0.01, time.perf_counter() - t0)
                                self._set_status(
                                    f"Streaming locally... {token_count} chunks ({token_count / el:.1f}/s)"
                                )
            reply = "".join(chunks).strip()
            self._messages.append({"role": "assistant", "content": reply})
            elapsed = max(0.01, time.perf_counter() - t0)
            approx_toks = max(token_count, int(len(reply.split()) * 1.3))
            hist.write(Text("Assistant:", style="bold green"))
            hist.write(Markdown(reply))
            self._set_status(
                f"● Ready · ~{approx_toks / elapsed:.1f} tok/s ({elapsed:.1f}s) · {self._mp.url}"
            )
        except Exception as exc:
            hist.write(Text(f"✖ Error: {exc}", style="bold red"))
            self._set_status(f"✖ Request failed: {exc}")
        finally:
            self._busy = False
            if self.is_mounted:
                inp.disabled = False
                self.query_one("#btn-chat-send", Button).disabled = False
                inp.focus()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "chat-prompt":
            await self._send_prompt()

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-chat-send":
            await self._send_prompt()
        elif bid == "btn-chat-clear":
            self._messages = self._messages[:1]
            self.query_one("#chat-history", RichLog).clear()
        elif bid == "btn-chat-webui" and self._mp and self._mp.url:
            with contextlib.suppress(Exception):
                webbrowser.open(self._mp.url)
            self.app.notify(f"WebUI URL: {self._mp.url}", title="llama.cpp")
        elif bid == "btn-chat-close":
            self.action_close_chat()

    def action_close_chat(self) -> None:
        if self._startup_task and not self._startup_task.done():
            self._startup_task.cancel()
        self.dismiss(None)
