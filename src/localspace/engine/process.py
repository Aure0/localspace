"""Cross-platform async process supervisor, port allocator, and launch command resolver."""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import os
import re
import signal
import socket
import subprocess
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import psutil

from localspace.paths import (
    build_managed_env,
    ensure_base_dirs,
    get_logs_dir,
    get_models_dir,
    get_outputs_dir,
    get_space_dir,
    get_space_repo_dir,
    get_space_runners_dir,
    get_space_venv_dir,
    get_venv_python,
    is_linux,
    is_windows,
)
from localspace.recipes.schema import LaunchModeSpec, Recipe
from localspace.state import load_space_state
from localspace.system.compat import CompatibilityReport

LogListener = Callable[[str, str], None]

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


async def iter_stream_lines(
    stream: asyncio.StreamReader,
    *,
    cr_throttle_sec: float = 0.45,
) -> AsyncIterator[str]:
    """Read an async pipe in 4 KB chunks, splitting on both ``\\n`` and ``\\r``.

    Never triggers asyncio's 64 KB ``LimitOverrunError`` on long ``tqdm`` progress bars,
    and streams carriage-return download progress live while throttling noisy redraws.
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf = ""
    last_cr_emit = 0.0
    last_cr_text = ""

    while True:
        try:
            chunk = await stream.read(4096)
        except (OSError, ValueError, RuntimeError):
            break
        if not chunk:
            break
        buf += decoder.decode(chunk, final=False)
        # Normalize CRLF to LF first so Windows newlines emit immediately
        buf = buf.replace("\r\n", "\n")

        while True:
            nl_idx = buf.find("\n")
            cr_idx = buf.find("\r")
            if nl_idx == -1 and cr_idx == -1:
                # Guard unbounded non-delimited output
                if len(buf) > 4096:
                    yield _strip_ansi(buf)
                    buf = ""
                break

            if nl_idx != -1 and (cr_idx == -1 or nl_idx < cr_idx):
                segment = _strip_ansi(buf[:nl_idx]).strip()
                buf = buf[nl_idx + 1 :]
                if segment:
                    last_cr_text = ""
                    yield segment
            else:
                segment = _strip_ansi(buf[:cr_idx]).strip()
                buf = buf[cr_idx + 1 :]
                if segment:
                    now = time.monotonic()
                    is_final_pct = "100%" in segment
                    if segment != last_cr_text and (
                        is_final_pct or (now - last_cr_emit) >= cr_throttle_sec
                    ):
                        last_cr_emit = now
                        last_cr_text = segment
                        yield segment

    tail = _strip_ansi(buf + decoder.decode(b"", final=True)).strip()
    if tail:
        yield tail


def find_free_port(preferred: int = 7860, host: str = "127.0.0.1", max_tries: int = 40) -> int:
    """Return ``preferred`` if free, otherwise the next available TCP port.

    Deliberately avoids SO_REUSEADDR so Windows does not falsely report an in-use port as free.
    """
    for offset in range(max_tries):
        port = preferred + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _psutil_kill_tree(pid: int, grace_seconds: float) -> bool:
    """Terminate ONLY ``pid`` and its descendants, strictly protecting LocalSpace itself."""
    protected = {os.getpid(), os.getppid()}
    if pid in protected or pid <= 0:
        return True
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return True
    except Exception:
        return False

    targets: list[psutil.Process] = []
    with contextlib.suppress(Exception):
        targets.extend(
            child for child in reversed(parent.children(recursive=True)) if child.pid not in protected
        )
    targets.append(parent)

    for p in targets:
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            p.terminate()

    _, alive = psutil.wait_procs(targets, timeout=min(grace_seconds, 2.5))
    for p in alive:
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            p.kill()
    if alive:
        psutil.wait_procs(alive, timeout=1.5)
    return True


async def terminate_process_tree(
    proc: asyncio.subprocess.Process | None,
    grace_seconds: float = 4.0,
) -> None:
    """Cleanly and non-blockingly terminate ONLY the Space subprocess tree (never LocalSpace)."""
    if proc is None or proc.returncode is not None:
        return
    pid = proc.pid
    protected = {os.getpid(), os.getppid()}
    if not pid or pid in protected:
        return

    killed = await asyncio.to_thread(_psutil_kill_tree, pid, grace_seconds)
    if not killed and proc.returncode is None:
        try:
            if is_windows():
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                killer = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/F",
                    "/T",
                    "/PID",
                    str(pid),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    creationflags=creationflags,
                )
                await asyncio.wait_for(killer.wait(), timeout=grace_seconds)
            else:
                pgid = os.getpgid(pid)
                if pgid != os.getpgid(os.getpid()):
                    os.killpg(pgid, signal.SIGTERM)
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=grace_seconds)
                    except asyncio.TimeoutError:
                        os.killpg(pgid, signal.SIGKILL)
                else:
                    proc.terminate()
        except Exception:
            with contextlib.suppress(Exception):
                proc.kill()

    with contextlib.suppress(Exception):
        await asyncio.wait_for(proc.wait(), timeout=2.0)


def resolve_launch_command(
    recipe: Recipe,
    mode: LaunchModeSpec,
    compat: CompatibilityReport,
    host: str = "127.0.0.1",
    port: int | None = None,
    model_path: Path | None = None,
    input_values: dict[str, Any] | None = None,
    profile_name: str | None = None,
    extra_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[list[str], Path, dict[str, str]]:
    """Expand recipe launch template variables, user settings, profiles, and dynamic input flags."""
    ensure_base_dirs()
    from localspace.state import load_config

    cfg = load_config()
    eff = cfg.get_space_settings(recipe.id).resolve(profile_name=profile_name)

    state = load_space_state(recipe.id)
    space_dir = get_space_dir(recipe.id)
    repo_dir = get_space_repo_dir(recipe.id)
    venv_dir = get_space_venv_dir(recipe.id)
    output_dir = get_outputs_dir(recipe.id, override_dir=eff.output_dir_override)
    output_dir.mkdir(parents=True, exist_ok=True)

    python_exe = str(get_venv_python(venv_dir))
    binary_exe = state.binary_path or ""
    runner_path = ""
    if recipe.install.bundled_runner:
        runner_path = str(get_space_runners_dir(recipe.id) / recipe.install.bundled_runner)

    effective_host = eff.host or host or cfg.default_host
    effective_port = port if port is not None else (eff.port or mode.default_port or 7860)

    repl = {
        "{python}": python_exe,
        "{binary}": binary_exe,
        "{repo}": str(repo_dir),
        "{runner}": runner_path,
        "{host}": effective_host,
        "{port}": str(effective_port),
        "{model_path}": str(model_path) if model_path else "",
        "{models_dir}": str(get_models_dir()),
        "{output_dir}": str(output_dir),
    }

    cmd: list[str] = []
    for token in mode.command:
        if token == "{tier_args}":
            cmd.extend(compat.resolved_args)
            continue
        expanded = token
        for k, v in repl.items():
            expanded = expanded.replace(k, v)
        if expanded != "":
            cmd.append(expanded)

    if input_values:
        for field_spec in mode.inputs:
            val = input_values.get(field_spec.name)
            if val is None:
                continue
            if field_spec.type == "bool":
                if bool(val) and field_spec.flag:
                    cmd.append(field_spec.flag)
            else:
                sval = str(val).strip()
                if not sval:
                    continue
                if field_spec.flag:
                    cmd.extend([field_spec.flag, sval])
                else:
                    cmd.append(sval)

    # Layer user Per-Space & LaunchProfile extra CLI arguments
    if eff.extra_args:
        cmd.extend(eff.extra_args)
    if extra_args:
        cmd.extend(extra_args)

    if mode.working_dir == "repo" and repo_dir.exists():
        cwd = repo_dir
    elif mode.working_dir == "outputs":
        cwd = output_dir
    else:
        cwd = space_dir
    cwd.mkdir(parents=True, exist_ok=True)

    # Merge env: Global Settings -> Recipe Env -> Per-Space & Profile Env -> explicit extra_env
    merged_env = cfg.global_env_overrides()
    for ek, ev in recipe.launch.env.items():
        expanded_val = ev
        for k, v in repl.items():
            expanded_val = expanded_val.replace(k, v)
        merged_env[ek] = expanded_val
    merged_env.update(eff.env)
    if extra_env:
        merged_env.update(extra_env)

    extra_bins = [Path(binary_exe).parent] if binary_exe else []
    env = build_managed_env(
        extra=merged_env,
        venv_dir=venv_dir if venv_dir.exists() else None,
        extra_bin_dirs=extra_bins,
    )
    if is_linux() and binary_exe:
        bparent = str(Path(binary_exe).parent)
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{bparent}:{prev_ld}" if prev_ld else bparent

    return cmd, cwd, env


@dataclass(slots=True)
class ManagedProcess:
    space_id: str
    space_name: str
    mode_key: str
    command: list[str]
    cwd: Path
    host: str
    port: int | None
    url: str | None
    started_at: float = field(default_factory=time.time)
    status: Literal["starting", "running", "stopped", "error"] = "starting"
    exit_code: int | None = None
    log_path: Path | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=1500))
    process: asyncio.subprocess.Process | None = None
    _reader_task: asyncio.Task[None] | None = None
    _health_task: asyncio.Task[None] | None = None

    @property
    def pid(self) -> int | None:
        return self.process.pid if self.process else None

    @property
    def uptime_seconds(self) -> float:
        return max(0.0, time.time() - self.started_at)


class ProcessSupervisor:
    """Supervises background AI server processes (WebUIs, llama-server) across Linux & Windows."""

    def __init__(self) -> None:
        self.processes: dict[str, ManagedProcess] = {}
        self._listeners: list[LogListener] = []
        self._locks: dict[str, asyncio.Lock] = {}

    def _lock_for(self, space_id: str) -> asyncio.Lock:
        lock = self._locks.get(space_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[space_id] = lock
        return lock

    def add_listener(self, cb: LogListener) -> None:
        if cb not in self._listeners:
            self._listeners.append(cb)

    def remove_listener(self, cb: LogListener) -> None:
        if cb in self._listeners:
            self._listeners.remove(cb)

    def _emit(self, space_id: str, line: str) -> None:
        for cb in list(self._listeners):
            with contextlib.suppress(Exception):
                cb(space_id, line)

    def log(self, space_id: str, line: str) -> None:
        """Append a LocalSpace lifecycle/status line to a managed process and notify listeners."""
        mp = self.processes.get(space_id)
        if mp is not None:
            mp.logs.append(line)
        self._emit(space_id, line)

    def prepare_placeholder(
        self,
        recipe: Recipe,
        mode_key: str,
        host: str = "127.0.0.1",
        port: int | None = None,
    ) -> ManagedProcess:
        """Register a ``starting`` entry immediately so the UI shows live launch activity at t=0."""
        existing = self.processes.get(recipe.id)
        if existing and existing.status in ("starting", "running"):
            return existing
        ensure_base_dirs()
        log_path = get_logs_dir() / f"run-{recipe.id}.log"
        url = f"http://{host}:{port}" if port is not None else None
        mp = ManagedProcess(
            space_id=recipe.id,
            space_name=recipe.name,
            mode_key=mode_key,
            command=[],
            cwd=get_space_dir(recipe.id),
            host=host,
            port=port,
            url=url,
            log_path=log_path,
            process=None,
            status="starting",
        )
        self.processes[recipe.id] = mp
        self.log(recipe.id, f"[LocalSpace] Preparing {recipe.name} ({mode_key})...")
        return mp

    def is_running(self, space_id: str) -> bool:
        mp = self.processes.get(space_id)
        return bool(mp and mp.status in ("starting", "running"))

    def active_count(self) -> int:
        return sum(1 for mp in self.processes.values() if mp.status in ("starting", "running"))

    async def start(
        self,
        recipe: Recipe,
        mode_key: str,
        compat: CompatibilityReport,
        host: str | None = None,
        preferred_port: int | None = None,
        model_path: Path | None = None,
        profile_name: str | None = None,
    ) -> ManagedProcess:
        async with self._lock_for(recipe.id):
            existing = self.processes.get(recipe.id)
            if existing and existing.process is not None and existing.status in ("starting", "running"):
                return existing

            from localspace.engine.installer import sync_bundled_runner
            from localspace.state import load_config
            from localspace.system.toolchain import ensure_uv

            cfg = load_config()
            eff = cfg.get_space_settings(recipe.id).resolve(profile_name=profile_name)
            effective_host = host or eff.host or cfg.default_host
            effective_pref_port = preferred_port if preferred_port is not None else eff.port
            should_open_browser = (
                eff.auto_open_browser
                if eff.auto_open_browser is not None
                else cfg.auto_open_browser
            )

            mode = recipe.launch.modes[mode_key]
            port: int | None = None
            url: str | None = None
            if mode.default_port is not None or effective_pref_port is not None:
                port = find_free_port(effective_pref_port or mode.default_port or 7860, host=effective_host)
                url = f"http://{effective_host}:{port}"

            ensure_base_dirs()
            log_path = get_logs_dir() / f"run-{recipe.id}.log"

            if existing and existing.status == "starting" and existing.process is None:
                mp = existing
                mp.host = effective_host
                mp.port = port
                mp.url = url
                mp.log_path = log_path
            else:
                mp = ManagedProcess(
                    space_id=recipe.id,
                    space_name=recipe.name,
                    mode_key=mode_key,
                    command=[],
                    cwd=get_space_dir(recipe.id),
                    host=effective_host,
                    port=port,
                    url=url,
                    log_path=log_path,
                    process=None,
                    status="starting",
                )
                self.processes[recipe.id] = mp

            # Keep bundled runner & shared _studio_kit.py always synced with the latest LocalSpace version
            if recipe.install.bundled_runner:
                self.log(recipe.id, f"[LocalSpace] Syncing Studio runner ({recipe.install.bundled_runner})...")
                with contextlib.suppress(Exception):
                    sync_bundled_runner(recipe)

            cmd, cwd, env = resolve_launch_command(
                recipe=recipe,
                mode=mode,
                compat=compat,
                host=effective_host,
                port=port,
                model_path=model_path,
                profile_name=profile_name,
            )
            env.setdefault("PYTHONUNBUFFERED", "1")
            env.setdefault("PYTHONIOENCODING", "utf-8")
            env.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
            env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
            env.setdefault("TQDM_MININTERVAL", "0.5")

            mp.command = cmd
            mp.cwd = cwd

            # Auto-heal: if upgrading an already-installed Space from v0.2 -> v0.3 Studio WebUI and gradio is missing
            venv_dir = get_space_venv_dir(recipe.id)
            venv_python = get_venv_python(venv_dir)
            win_flags = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                if is_windows()
                else 0
            )
            if (
                mode.kind == "webui"
                and recipe.install.bundled_runner
                and venv_python.exists()
            ):
                if mp.status == "stopped":
                    return mp
                self.log(recipe.id, "[LocalSpace] Verifying Gradio Studio runtime...")
                chk_kwargs: dict[str, Any] = {"creationflags": win_flags} if is_windows() else {}
                chk = await asyncio.create_subprocess_exec(
                    str(venv_python),
                    "-c",
                    "import gradio",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    env=env,
                    **chk_kwargs,
                )
                if await chk.wait() != 0:
                    self.log(
                        recipe.id,
                        "[LocalSpace] Upgrading existing Space environment with Gradio Studio UI (one-time)...",
                    )
                    uv_exe = await asyncio.to_thread(ensure_uv)
                    inst_cmd = [
                        str(uv_exe),
                        "pip",
                        "install",
                        "--python",
                        str(venv_python),
                        "gradio>=4.44.0",
                    ]
                    constraints = get_space_dir(recipe.id) / ".localspace-torch-constraints.txt"
                    if constraints.exists():
                        inst_cmd.extend(["--constraint", str(constraints)])
                    inst_proc = await asyncio.create_subprocess_exec(
                        *inst_cmd,
                        cwd=str(cwd),
                        env=env,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.STDOUT,
                        **chk_kwargs,
                    )
                    assert inst_proc.stdout is not None
                    async for txt_l in iter_stream_lines(inst_proc.stdout):
                        self.log(recipe.id, f"  {txt_l}")
                    await inst_proc.wait()

            if mp.status == "stopped":
                self.log(recipe.id, f"[LocalSpace] Launch canceled before start for {recipe.name}.")
                return mp

            kwargs: dict[str, Any] = {}
            if is_windows():
                kwargs["creationflags"] = win_flags
            else:
                kwargs["start_new_session"] = True

            prof_note = f" [profile: {eff.profile_name}]" if eff.profile_name else ""
            self.log(recipe.id, f"[LocalSpace] Launching{prof_note}: {' '.join(cmd)}")
            self.log(recipe.id, f"[LocalSpace] Persistent runtime log: {log_path}")
            if url:
                self.log(recipe.id, f"[LocalSpace] Waiting for Studio server at {url}...")

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(cwd),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                **kwargs,
            )
            mp.process = proc

            ready_re = re.compile(mode.ready_pattern, re.IGNORECASE) if mode.ready_pattern else None
            mp._reader_task = asyncio.create_task(
                self._read_stream(
                    mp,
                    ready_re,
                    auto_open_browser=should_open_browser,
                    open_in_app_window=cfg.open_in_app_window,
                )
            )
            if url:
                mp._health_task = asyncio.create_task(
                    self._probe_health(
                        mp,
                        mode.health_path,
                        auto_open_browser=should_open_browser,
                        open_in_app_window=cfg.open_in_app_window,
                    )
                )
            return mp

    def _mark_ready(
        self,
        mp: ManagedProcess,
        auto_open_browser: bool,
        open_in_app_window: bool = True,
    ) -> None:
        if mp.status != "starting":
            return
        mp.status = "running"
        self.log(mp.space_id, f"[LocalSpace] Ready{f' at {mp.url}' if mp.url else ''}")
        if auto_open_browser and mp.url:
            from localspace.engine.browser import open_space_window

            how = open_space_window(mp.url, app_window=open_in_app_window)
            self.log(mp.space_id, f"[LocalSpace] Opened Space Studio in {how} -> {mp.url}")

    async def _read_stream(
        self,
        mp: ManagedProcess,
        ready_re: re.Pattern[str] | None,
        auto_open_browser: bool = False,
        open_in_app_window: bool = True,
    ) -> None:
        if not mp.process or not mp.process.stdout:
            return
        log_fh = None
        with contextlib.suppress(OSError):
            log_fh = mp.log_path.open("w", encoding="utf-8") if mp.log_path else None
        try:
            if log_fh:
                for initial in list(mp.logs):
                    log_fh.write(initial + "\n")
                log_fh.flush()
            async for line in iter_stream_lines(mp.process.stdout, cr_throttle_sec=0.45):
                mp.logs.append(line)
                if log_fh:
                    with contextlib.suppress(OSError):
                        log_fh.write(line + "\n")
                        log_fh.flush()
                if mp.status == "starting" and ready_re and ready_re.search(line):
                    self._mark_ready(mp, auto_open_browser, open_in_app_window)
                self._emit(mp.space_id, line)
        except (asyncio.CancelledError, OSError, ValueError, RuntimeError):
            pass
        except Exception as exc:
            self.log(mp.space_id, f"[LocalSpace] Stream reader ended: {exc}")
        finally:
            if log_fh:
                with contextlib.suppress(OSError):
                    log_fh.close()
            rc: int | None = None
            with contextlib.suppress(Exception):
                if mp.process.returncode is None:
                    rc = await asyncio.wait_for(mp.process.wait(), timeout=2.0)
                else:
                    rc = mp.process.returncode
            mp.exit_code = rc
            if mp.status != "stopped":
                mp.status = "stopped" if rc == 0 else "error"
            self.log(mp.space_id, f"[LocalSpace] Process exited with code {rc}")

    async def _probe_health(
        self,
        mp: ManagedProcess,
        health_path: str,
        auto_open_browser: bool = False,
        open_in_app_window: bool = True,
    ) -> None:
        if not mp.url:
            return
        probe_url = mp.url.rstrip("/") + "/" + health_path.lstrip("/")
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                for _ in range(180):
                    if mp.status in ("running", "stopped", "error"):
                        return
                    try:
                        resp = await client.get(probe_url)
                        if resp.status_code < 500:
                            self._mark_ready(mp, auto_open_browser, open_in_app_window)
                            return
                    except Exception:
                        pass
                    await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            return

    async def stop(self, space_id: str) -> bool:
        mp = self.processes.get(space_id)
        if not mp:
            return False
        pid_txt = f" (PID {mp.pid})" if mp.pid else ""
        mp.status = "stopped"
        self.log(space_id, f"[LocalSpace] Stopping {mp.space_name}{pid_txt}...")
        if mp._health_task and not mp._health_task.done():
            mp._health_task.cancel()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(mp._health_task, timeout=1.5)
        if mp.process is not None:
            await terminate_process_tree(mp.process)
        if mp._reader_task and not mp._reader_task.done():
            try:
                await asyncio.wait_for(mp._reader_task, timeout=2.0)
            except Exception:
                mp._reader_task.cancel()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(mp._reader_task, timeout=1.0)
        self.log(space_id, f"[LocalSpace] Stopped {mp.space_name} cleanly.")
        return True

    async def stop_all(self) -> None:
        ids = [sid for sid, mp in self.processes.items() if mp.status in ("starting", "running")]
        if ids:
            await asyncio.gather(*(self.stop(sid) for sid in ids), return_exceptions=True)
