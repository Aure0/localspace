"""Shared LocalSpace Studio WebUI toolkit: Tokyo Night theme, live log console, and Gradio 4/5/6 helpers."""

from __future__ import annotations

import contextlib
import inspect
import io
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

STUDIO_CSS = """
.ls-header {
    background: linear-gradient(135deg, #1a1d2c 0%, #242942 100%);
    border: 1px solid #3b4261;
    border-left: 4px solid #7aa2f7;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 12px;
}
.ls-header h1 {
    margin: 0 0 4px 0 !important;
    font-size: 1.35rem !important;
    color: #c8d3f5 !important;
}
.ls-header p {
    margin: 0 !important;
    color: #9aa5ce !important;
    font-size: 0.92rem !important;
}
.ls-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 8px;
}
.ls-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    background: #13151f;
    border: 1px solid #3b4261;
    color: #7dcfff;
}
.ls-badge-gpu {
    border-color: #9ece6a;
    color: #9ece6a;
}
.ls-log-box textarea {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
    font-size: 0.80rem !important;
    line-height: 1.38 !important;
    background: #0f111a !important;
    color: #c8d3f5 !important;
}
"""


_ANSI_STRIP_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def fmt_bytes(n: float) -> str:
    if n >= 1024**3:
        return f"{n / (1024**3):.2f} GB"
    if n >= 1024**2:
        return f"{n / (1024**2):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n:.0f} B"


def fmt_eta(seconds: float) -> str:
    if seconds <= 0 or seconds > 86400:
        return "--:--"
    mm, ss = divmod(int(seconds), 60)
    if mm >= 60:
        hh, mm = divmod(mm, 60)
        return f"{hh}:{mm:02d}:{ss:02d}"
    return f"{mm:02d}:{ss:02d}"


class _TeeStream(io.TextIOBase):
    """Transparently tee writes to the real stream AND to a StudioLogger with clean CR progress throttling."""

    def __init__(self, orig: Any, logger: StudioLogger, prefix: str = "") -> None:
        self._orig = orig
        self._logger = logger
        self._prefix = prefix
        self._buf = ""
        self._last_cr_t = 0.0
        self._last_cr_text = ""

    def write(self, data: str) -> int:
        if not data:
            return 0
        with contextlib.suppress(Exception):
            self._orig.write(data)
            self._orig.flush()

        text = data.replace("\r\n", "\n")
        if "\r" in text and "\n" not in text:
            # Pure carriage-return progress bar redraw (tqdm / HF Hub / torch.hub)
            parts = [p for p in text.split("\r") if p.strip()]
            if parts:
                clean = _ANSI_STRIP_RE.sub("", parts[-1]).strip()
                now = time.monotonic()
                if clean and clean != self._last_cr_text and ("100%" in clean or (now - self._last_cr_t) >= 0.5):
                    self._last_cr_t = now
                    self._last_cr_text = clean
                    self._logger.append_progress(f"{self._prefix}{clean}")
            return len(data)

        text = text.replace("\r", "\n")
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            clean = _ANSI_STRIP_RE.sub("", line).strip()
            if clean:
                self._last_cr_text = ""
                self._logger.append_raw(f"{self._prefix}{clean}")
        return len(data)

    def flush(self) -> None:
        with contextlib.suppress(Exception):
            self._orig.flush()

    def isatty(self) -> bool:
        return False

    @property
    def encoding(self) -> str:
        return getattr(self._orig, "encoding", "utf-8") or "utf-8"


def _enable_live_tqdm_progress() -> None:
    """Ensure tqdm / HuggingFace Hub progress bars emit live updates even when stdout/stderr is piped."""
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
    os.environ.setdefault("TQDM_MININTERVAL", "0.5")
    try:
        import tqdm as _tqdm_mod  # type: ignore[import-not-found]

        orig_init = _tqdm_mod.tqdm.__init__
        if getattr(orig_init, "_ls_patched", False):
            return

        def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
            if kwargs.get("disable") is None:
                kwargs["disable"] = False
            if kwargs.get("mininterval", 0.1) < 0.5:
                kwargs["mininterval"] = 0.5
            orig_init(self, *args, **kwargs)

        _patched_init._ls_patched = True  # type: ignore[attr-defined]
        _tqdm_mod.tqdm.__init__ = _patched_init  # type: ignore[method-assign]
    except Exception:
        pass


class StudioLogger:
    """Thread-safe timestamped ring buffer capturing all Space Studio activity & stdout/stderr."""

    def __init__(self, space_name: str, max_lines: int = 800) -> None:
        self.space_name = space_name
        self._lock = threading.Lock()
        self._lines: deque[str] = deque(maxlen=max_lines)
        self._installed = False
        self._last_was_progress = False
        self._orig_stdout: Any = sys.stdout
        self._orig_stderr: Any = sys.stderr

    def install_stdio_tee(self) -> None:
        if self._installed:
            return
        _enable_live_tqdm_progress()
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        sys.stdout = _TeeStream(self._orig_stdout, self)  # type: ignore[assignment]
        sys.stderr = _TeeStream(self._orig_stderr, self)  # type: ignore[assignment]
        self._installed = True

    def append_raw(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self._last_was_progress = False
            if line.startswith("[") and len(line) >= 10 and line[3] == ":" and line[6] == ":":
                self._lines.append(line)
            else:
                self._lines.append(f"[{ts}] {line}")

    def append_progress(self, line: str) -> None:
        """Update the latest progress bar line in-place inside the Studio console."""
        ts = time.strftime("%H:%M:%S")
        stamped = f"[{ts}] {line}"
        with self._lock:
            if self._last_was_progress and self._lines:
                self._lines[-1] = stamped
            else:
                self._lines.append(stamped)
                self._last_was_progress = True

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with self._lock:
            self._last_was_progress = False
            self._lines.append(line)
        with contextlib.suppress(Exception):
            self._orig_stdout.write(line + "\n")
            self._orig_stdout.flush()

    def progress(self, msg: str) -> None:
        """Emit a progress line in-place in Studio logs AND to stdout for LocalSpace Tab 2."""
        self.append_progress(msg)
        ts = time.strftime("%H:%M:%S")
        with contextlib.suppress(Exception):
            self._orig_stdout.write(f"[{ts}] {msg}\n")
            self._orig_stdout.flush()

    def step(self, msg: str) -> None:
        self.log(f"▸ {msg}")

    def ok(self, msg: str) -> None:
        self.log(f"✓ {msg}")

    def warn(self, msg: str) -> None:
        self.log(f"! {msg}")

    def error(self, msg: str, exc: BaseException | None = None) -> None:
        self.log(f"✖ {msg}")
        if exc is not None:
            tb = traceback.format_exc().strip()
            if tb and tb != "NoneType: None":
                for ln in tb.splitlines()[-12:]:
                    self.log(f"  {ln}")

    def clear(self) -> str:
        with self._lock:
            self._lines.clear()
            self._last_was_progress = False
        self.log(f"Log cleared ({self.space_name}).")
        return self.text()

    def text(self) -> str:
        with self._lock:
            return "\n".join(self._lines)


def download_with_progress(
    url: str,
    dest: Path,
    *,
    logger: StudioLogger | None = None,
    gr_progress: Any | None = None,
    label: str | None = None,
    min_valid_bytes: int = 10_000,
) -> Path:
    """Download a model weight file atomically with live MB/s, % and ETA in Studio & Gradio."""
    if dest.exists() and dest.stat().st_size >= min_valid_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    name = label or dest.name
    if logger:
        logger.step(f"Downloading {name} from {url} ...")
    else:
        print(f"Downloading {name}...", flush=True)

    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "LocalSpace/0.3"})
    t0 = time.monotonic()
    last_emit = 0.0
    last_pct = -5
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            with tmp.open("wb") as fh:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    now = time.monotonic()
                    speed = done / max(0.05, now - t0)
                    if total > 0:
                        pct = min(100, int((done / total) * 100))
                        eta = fmt_eta((total - done) / max(1.0, speed))
                        if pct >= last_pct + 5 or (now - last_emit) >= 0.8 or pct == 100:
                            last_pct = pct
                            last_emit = now
                            msg = (
                                f"⬇ {name}: {pct}% · {fmt_bytes(done)} / {fmt_bytes(total)} "
                                f"· {fmt_bytes(speed)}/s · ETA {eta}"
                            )
                            if logger:
                                logger.progress(msg)
                            else:
                                print(msg, flush=True)
                            if gr_progress is not None:
                                with contextlib.suppress(Exception):
                                    gr_progress(done / total, desc=msg)
                    elif (now - last_emit) >= 1.2:
                        last_emit = now
                        msg = f"⬇ {name}: {fmt_bytes(done)} · {fmt_bytes(speed)}/s"
                        if logger:
                            logger.progress(msg)
                        else:
                            print(msg, flush=True)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    sz = dest.stat().st_size
    if logger:
        logger.ok(f"Cached {name} ({fmt_bytes(sz)}) -> {dest}")
    else:
        print(f"Cached {name} ({fmt_bytes(sz)})", flush=True)
    return dest


def detect_runtime_info(device_arg: str = "auto") -> tuple[str, str, bool]:
    """Return ``(device, badge_text, is_cuda)`` without crashing if torch is absent."""
    try:
        import torch

        if device_arg != "cpu" and torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
            return "cuda", f"CUDA GPU · {name} ({vram_gb:.1f} GB VRAM)", True
        return "cpu", f"CPU Mode · PyTorch {torch.__version__.split('+')[0]}", False
    except Exception:
        return "cpu", f"Python {sys.version.split()[0]} (CPU)", False


def open_folder_native(path: Path) -> str:
    """Open ``path`` in the user's native OS file explorer."""
    path.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return f"Opened folder: {path}"
    except Exception as exc:
        return f"Output folder: {path} ({exc})"


def create_studio_theme():
    """Create a sleek Tokyo-Night inspired Gradio theme cleanly across Gradio 4/5/6."""
    import gradio as gr

    try:
        return gr.themes.Soft(
            primary_hue=gr.themes.colors.indigo,
            secondary_hue=gr.themes.colors.blue,
            neutral_hue=gr.themes.colors.slate,
        ).set(
            body_background_fill="#13151f",
            body_background_fill_dark="#13151f",
            block_background_fill="#1a1d2c",
            block_background_fill_dark="#1a1d2c",
            block_border_color="#292e45",
            block_border_color_dark="#292e45",
            input_background_fill="#0f111a",
            input_background_fill_dark="#0f111a",
            button_primary_background_fill="#7aa2f7",
            button_primary_background_fill_dark="#7aa2f7",
            button_primary_text_color="#13151f",
            button_primary_text_color_dark="#13151f",
        )
    except Exception:
        return None


def make_blocks(title: str):
    """Instantiate ``gr.Blocks`` compatibly across Gradio 4.x, 5.x, and 6.x."""
    import gradio as gr

    theme = create_studio_theme()
    sig = inspect.signature(gr.Blocks.__init__)
    kwargs: dict[str, Any] = {"title": title}
    if "theme" in sig.parameters and theme is not None:
        kwargs["theme"] = theme
    if "css" in sig.parameters:
        kwargs["css"] = STUDIO_CSS
    return gr.Blocks(**kwargs)


def render_studio_header(
    title: str,
    subtitle: str,
    device_badge: str,
    is_cuda: bool,
    output_dir: Path,
    extra_badges: list[str] | None = None,
) -> None:
    """Render the consistent LocalSpace Studio header inside a Gradio Blocks context."""
    import gradio as gr

    gpu_cls = "ls-badge ls-badge-gpu" if is_cuda else "ls-badge"
    badges_html = [
        f'<span class="{gpu_cls}">◆ {device_badge}</span>',
        f'<span class="ls-badge">Outputs: {output_dir}</span>',
    ]
    badges_html.extend(f'<span class="ls-badge">{b}</span>' for b in (extra_badges or []))

    gr.HTML(
        f"""
        <div class="ls-header">
            <h1>✦ {title}</h1>
            <p>{subtitle}</p>
            <div class="ls-badges">{''.join(badges_html)}</div>
        </div>
        """
    )


def render_live_log_panel(logger: StudioLogger, output_dir: Path):
    """Render a live-updating Space execution log console & output folder toolbar."""
    import gradio as gr

    with gr.Accordion("Live Space Logs & Runtime Console", open=True):
        log_box = gr.Textbox(
            value=logger.text,
            label="Real-Time Activity, Model Downloads & Execution Trace",
            lines=10,
            max_lines=18,
            interactive=False,
            elem_classes=["ls-log-box"],
        )
        with gr.Row():
            btn_refresh = gr.Button("↻ Refresh Logs", size="sm")
            btn_clear = gr.Button("✕ Clear Logs", size="sm")
            btn_open = gr.Button("↗ Open Outputs Folder", size="sm")
            folder_msg = gr.Markdown("")

        btn_refresh.click(lambda: logger.text(), outputs=[log_box])
        btn_clear.click(lambda: logger.clear(), outputs=[log_box])
        btn_open.click(lambda: f"`{open_folder_native(output_dir)}`", outputs=[folder_msg])

        # Live auto-refresh every 1.2s when gr.Timer is supported (Gradio 4.40+ / 5.x / 6.x)
        if hasattr(gr, "Timer"):
            try:
                timer = gr.Timer(1.2)
                timer.tick(lambda: logger.text(), outputs=[log_box])
            except Exception:
                pass
    return log_box


def launch_studio(
    demo: Any,
    host: str,
    port: int,
    logger: StudioLogger,
    allowed_paths: list[str | Path] | None = None,
) -> int:
    """Launch a Gradio Studio cleanly across Gradio 4/5/6 with LocalSpace ready banner."""
    sig = inspect.signature(demo.launch)
    kwargs: dict[str, Any] = {
        "server_name": host,
        "server_port": int(port),
        "inbrowser": False,
        "show_error": True,
    }
    if "theme" in sig.parameters:
        theme = create_studio_theme()
        if theme is not None:
            kwargs["theme"] = theme
    if "css" in sig.parameters:
        kwargs["css"] = STUDIO_CSS
    if "allowed_paths" in sig.parameters and allowed_paths:
        kwargs["allowed_paths"] = [str(Path(p).resolve()) for p in allowed_paths]
    if "quiet" in sig.parameters:
        kwargs["quiet"] = False

    logger.step(f"Starting Gradio Studio server on http://{host}:{port}...")
    demo.launch(**kwargs)
    return 0
