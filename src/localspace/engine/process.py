"""Cross-platform async process supervisor, port allocator, and launch command resolver."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
import socket
import subprocess
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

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


async def terminate_process_tree(
    proc: asyncio.subprocess.Process | None,
    grace_seconds: float = 5.0,
) -> None:
    """Cleanly and non-blockingly terminate a subprocess tree on both Linux and Windows."""
    if proc is None or proc.returncode is not None:
        return
    try:
        if is_windows():
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/F",
                "/T",
                "/PID",
                str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(killer.wait(), timeout=grace_seconds)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                await asyncio.wait_for(proc.wait(), timeout=grace_seconds)
            except asyncio.TimeoutError:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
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
            if self.is_running(recipe.id):
                return self.processes[recipe.id]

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

            # Keep bundled runner & shared _studio_kit.py always synced with the latest LocalSpace version
            if recipe.install.bundled_runner:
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

            ensure_base_dirs()
            log_path = get_logs_dir() / f"run-{recipe.id}.log"

            # Auto-heal: if upgrading an already-installed Space from v0.2 -> v0.3 Studio WebUI and gradio is missing
            venv_dir = get_space_venv_dir(recipe.id)
            venv_python = get_venv_python(venv_dir)
            pre_logs: list[str] = []
            if (
                mode.kind == "webui"
                and recipe.install.bundled_runner
                and venv_python.exists()
            ):
                chk = await asyncio.create_subprocess_exec(
                    str(venv_python),
                    "-c",
                    "import gradio",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    env=env,
                )
                if await chk.wait() != 0:
                    pre_logs.append(
                        "[LocalSpace] Upgrading existing Space environment with Gradio Studio UI (one-time)..."
                    )
                    self._emit(recipe.id, pre_logs[-1])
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
                    )
                    assert inst_proc.stdout is not None
                    while True:
                        raw_l = await inst_proc.stdout.readline()
                        if not raw_l:
                            break
                        txt_l = raw_l.decode("utf-8", errors="replace").rstrip("\r\n")
                        if txt_l:
                            pre_logs.append(f"  {txt_l}")
                            self._emit(recipe.id, pre_logs[-1])
                    await inst_proc.wait()

            kwargs: dict[str, Any] = {}
            if is_windows():
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                kwargs["start_new_session"] = True

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(cwd),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                **kwargs,
            )

            mp = ManagedProcess(
                space_id=recipe.id,
                space_name=recipe.name,
                mode_key=mode_key,
                command=cmd,
                cwd=cwd,
                host=effective_host,
                port=port,
                url=url,
                log_path=log_path,
                process=proc,
            )
            for pl in pre_logs:
                mp.logs.append(pl)
            prof_note = f" [profile: {eff.profile_name}]" if eff.profile_name else ""
            mp.logs.append(f"[LocalSpace] Launching{prof_note}: {' '.join(cmd)}")
            mp.logs.append(f"[LocalSpace] Persistent runtime log: {log_path}")
            self.processes[recipe.id] = mp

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
        self._emit(mp.space_id, f"[LocalSpace] Ready{f' at {mp.url}' if mp.url else ''}")
        if auto_open_browser and mp.url:
            from localspace.engine.browser import open_space_window

            how = open_space_window(mp.url, app_window=open_in_app_window)
            self._emit(mp.space_id, f"[LocalSpace] Opened Space Studio in {how} -> {mp.url}")

    async def _read_stream(
        self,
        mp: ManagedProcess,
        ready_re: re.Pattern[str] | None,
        auto_open_browser: bool = False,
        open_in_app_window: bool = True,
    ) -> None:
        assert mp.process and mp.process.stdout
        log_fh = mp.log_path.open("w", encoding="utf-8") if mp.log_path else None
        try:
            if log_fh:
                for initial in list(mp.logs):
                    log_fh.write(initial + "\n")
                log_fh.flush()
            while True:
                raw = await mp.process.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                mp.logs.append(line)
                if log_fh:
                    log_fh.write(line + "\n")
                    log_fh.flush()
                if mp.status == "starting" and ready_re and ready_re.search(line):
                    self._mark_ready(mp, auto_open_browser, open_in_app_window)
                self._emit(mp.space_id, line)
        except asyncio.CancelledError:
            pass
        finally:
            if log_fh:
                log_fh.close()
            if mp.process.returncode is None:
                rc = await mp.process.wait()
            else:
                rc = mp.process.returncode
            mp.exit_code = rc
            if mp.status != "stopped":
                mp.status = "stopped" if rc == 0 else "error"
            self._emit(mp.space_id, f"[LocalSpace] Process exited with code {rc}")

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
        if not mp or not mp.process:
            return False
        mp.status = "stopped"
        if mp._health_task and not mp._health_task.done():
            mp._health_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await mp._health_task
        await terminate_process_tree(mp.process)
        if mp._reader_task and not mp._reader_task.done():
            with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError):
                await asyncio.wait_for(mp._reader_task, timeout=2.0)
        return True

    async def stop_all(self) -> None:
        ids = list(self.processes.keys())
        if ids:
            await asyncio.gather(*(self.stop(sid) for sid in ids), return_exceptions=True)
