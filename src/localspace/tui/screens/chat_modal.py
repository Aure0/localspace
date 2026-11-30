"""Native Terminal LLM Chat screen powered by local llama-server (OpenAI streaming API)."""

from __future__ import annotations

import asyncio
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

from localspace.engine.models import download_model, get_expected_model_path, is_model_downloaded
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
    ) -> None:
        super().__init__()
        self._recipe = recipe
        self._compat = compat
        self._supervisor = supervisor
        self._host = host
        self._messages: list[dict[str, str]] = [
            {"role": "system", "content": "You are a helpful, concise local AI assistant running via LocalSpace."}
        ]
        self._mp: ManagedProcess | None = None
        self._busy = False
        self._model_spec: ModelSpec | None = self._pick_model()

    def _pick_model(self) -> ModelSpec | None:
        # Prefer already-downloaded model, else hardware-recommended model
        for m in self._recipe.models:
            if is_model_downloaded(self._recipe.id, m):
                return m
        for m in self._recipe.models:
            if m.id == self._compat.recommended_model_id:
                return m
        return self._recipe.models[0] if self._recipe.models else None

    def compose(self) -> ComposeResult:
        model_label = self._model_spec.name if self._model_spec else "Local LLM"
        with Vertical(classes="modal-dialog"):
            hdr = Text()
            hdr.append(f"{self._recipe.icon}  {self._recipe.name} — Terminal Chat", style="bold")
            hdr.append(f"   [{model_label}]", style="cyan")
            yield Static(hdr, classes="modal-header")
            yield Static("Starting local inference engine...", id="chat-status")
            yield RichLog(id="chat-history", highlight=True, markup=False, wrap=True)
            with Horizontal(id="chat-input-row"):
                yield Input(placeholder="Ask anything locally... (Enter to send)", id="chat-prompt", disabled=True)
                yield Button("Send", id="btn-chat-send", variant="primary", disabled=True)
            with Horizontal(classes="modal-footer"):
                yield Button("🌐 Open WebUI", id="btn-chat-webui", variant="default", disabled=True)
                yield Button("Clear Chat", id="btn-chat-clear", variant="default")
                yield Button("Close", id="btn-chat-close", variant="primary")

    def on_mount(self) -> None:
        asyncio.create_task(self._ensure_server_ready())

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
                model_path = await asyncio.to_thread(download_model, self._recipe, self._model_spec)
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

        # Poll /health until ready
        assert self._mp.url
        health_url = f"{self._mp.url}/health"
        async with httpx.AsyncClient(timeout=2.0) as client:
            for _ in range(120):
                if not self.is_mounted:
                    return
                if self._mp.status == "error":
                    self._set_status(f"✖ llama-server exited unexpectedly (code {self._mp.exit_code}). Check Running tab.")
                    return
                try:
                    r = await client.get(health_url)
                    if r.status_code == 200:
                        self._mp.status = "running"
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.75)

        if self.is_mounted:
            self._set_status(f"● Ready · {self._model_spec.name} · {self._mp.url}")
            prompt_in = self.query_one("#chat-prompt", Input)
            prompt_in.disabled = False
            prompt_in.focus()
            self.query_one("#btn-chat-send", Button).disabled = False
            self.query_one("#btn-chat-webui", Button).disabled = False
            self.query_one("#chat-history", RichLog).write(
                Text("✦ Connected to local llama-server. Your prompts never leave this machine.\n", style="dim cyan")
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
        self._set_status("Thinking locally...")
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                async with client.stream(
                    "POST",
                    f"{self._mp.url}/v1/chat/completions",
                    json={
                        "messages": self._messages,
                        "stream": True,
                        "temperature": 0.7,
                    },
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        payload = line[6:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            data = json.loads(payload)
                            delta = data["choices"][0]["delta"].get("content", "")
                            if delta:
                                chunks.append(delta)
                        except Exception:
                            continue
            reply = "".join(chunks).strip()
            self._messages.append({"role": "assistant", "content": reply})
            elapsed = max(0.01, time.perf_counter() - t0)
            approx_toks = max(1, len(reply.split()) * 1.3)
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
            try:
                webbrowser.open(self._mp.url)
            except Exception:
                pass
            self.app.notify(f"WebUI URL: {self._mp.url}", title="llama.cpp")
        elif bid == "btn-chat-close":
            self.dismiss(None)

    def action_close_chat(self) -> None:
        self.dismiss(None)
