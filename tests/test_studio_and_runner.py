"""Regression & integration tests for v0.3 Studio Windows, RunnerModal execution, verbose installs, and all 55 Studio recipes."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from textual.widgets import RichLog, Static

from localspace.engine.browser import open_space_window
from localspace.engine.installer import sync_bundled_runner
from localspace.recipes.loader import load_all_recipes
from localspace.recipes.schema import (
    InputFieldSpec,
    InstallSpec,
    LaunchModeSpec,
    LaunchSpec,
    Recipe,
    RequirementsSpec,
)
from localspace.state import AppConfig, load_config, save_config, set_global_config_value
from localspace.system.compat import evaluate_compatibility
from localspace.tui.app import LocalSpaceApp
from localspace.tui.screens.runner_modal import RunnerModal


def test_all_105_spaces_have_studio_defaults_unique_ports_and_valid_bundled_runners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import py_compile

    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    recipes = load_all_recipes()
    assert len(recipes) == 105

    webui_defaults = 0
    seen_ports: dict[int, str] = {}
    runners_dir = Path(__file__).resolve().parent.parent / "src" / "localspace" / "runners"
    assert (runners_dir / "_studio_kit.py").is_file()

    # Verify every bundled runner compiles cleanly with zero syntax errors
    for py_file in sorted(runners_dir.glob("*.py")):
        py_compile.compile(str(py_file), doraise=True)

    for rid, rec in recipes.items():
        default_mode = rec.launch.modes[rec.launch.default_mode]
        if default_mode.kind == "webui":
            webui_defaults += 1
            assert default_mode.default_port is not None, f"{rid} webui mode missing default_port"
            port = default_mode.default_port
            assert port not in seen_ports, f"Port collision on {port}: {seen_ports[port]} vs {rid}"
            seen_ports[port] = rid
        if rec.install.bundled_runner:
            src = runners_dir / rec.install.bundled_runner
            assert src.is_file(), f"{rid} missing bundled runner: {src}"
            if default_mode.kind == "webui":
                assert any(
                    pkg.lower().startswith("gradio") for pkg in rec.install.extra_packages
                ), f"{rid} Studio WebUI must declare gradio in extra_packages"

    # 104 Spaces launch full Studios by default (+ llama-cpp with native_chat & webui)
    assert webui_defaults == 104

    # Verify Wave 1, Wave 2 & Wave 3 git-patched, submodule, and bundled Studio recipes resolve cleanly
    ic_light = recipes["ic-light-relight"]
    assert len(ic_light.install.patches) == 2
    assert "webui" in ic_light.launch.modes and "webui_bg" in ic_light.launch.modes

    ddcolor = recipes["ddcolor-colorize"]
    assert ddcolor.install.bundled_runner == "vision_science_runner.py"
    assert "{repo}" in ddcolor.launch.modes["webui"].command

    cosy = recipes["cosyvoice-studio"]
    assert cosy.install.git_submodules is True
    assert recipes["fish-speech-studio"].install.git_ref == "v1.5.1"

    triposg = recipes["triposg-3d"]
    assert len(triposg.install.patches) == 1
    assert triposg.install.bundled_runner == "studio_3d_runner.py"
    assert recipes["video-depth-anything"].install.patches

    # Verify sync_bundled_runner copies BOTH _studio_kit.py AND the recipe runner
    for check_id in (
        "codeformer-restore",
        "svg-vector-studio",
        "marigold-vision",
        "smoldocling-ocr",
        "orpheus-tts-studio",
        "basic-pitch-midi",
        "animatediff-studio",
        "mesh-optimizer-3d",
    ):
        synced = sync_bundled_runner(recipes[check_id])
        assert synced is not None and synced.is_file()
        assert (synced.parent / "_studio_kit.py").is_file()


def test_standalone_app_window_defaults_and_config_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    cfg = AppConfig()
    assert cfg.auto_open_browser is True
    assert cfg.open_in_app_window is True

    updated = set_global_config_value(cfg, "open_in_app_window", "false")
    assert updated.open_in_app_window is False
    assert open_space_window("http://127.0.0.1:7870", app_window=True) == "suppressed (headless/test)"

    # Simulate legacy v0.2.x config.json (had auto_open_browser=false, no open_in_app_window)
    legacy_cfg = tmp_path / "home" / "config.json"
    legacy_cfg.parent.mkdir(parents=True, exist_ok=True)
    legacy_cfg.write_text('{"theme": "tokyo-night", "auto_open_browser": false}', encoding="utf-8")
    migrated = load_config()
    assert migrated.auto_open_browser is True
    assert migrated.open_in_app_window is True

    # Explicitly disabling in v0.3 must stay disabled on reload
    migrated.auto_open_browser = False
    save_config(migrated)
    reloaded = load_config()
    assert reloaded.auto_open_browser is False


@pytest.mark.asyncio
async def test_runner_modal_actually_executes_and_preserves_bracket_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression guard against Textual MessagePump._running collision & Rich markup eating [laughter]."""
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    dummy = Recipe(
        id="dummy-runner-test",
        name="Dummy Bark Test",
        tagline="Verify RunnerModal executes and streams output",
        description="Test recipe for RunnerModal execution regression guard.",
        category="audio",
        requirements=RequirementsSpec(),
        install=InstallSpec(strategy="python_pkg"),
        launch=LaunchSpec(
            default_mode="terminal",
            modes={
                "terminal": LaunchModeSpec(
                    kind="native_runner",
                    label="Run Test",
                    command=[
                        sys.executable,
                        "-c",
                        "import sys; print('RUNNER_' + 'EXECUTED_' + 'OK', sys.argv[1:])",
                    ],
                    inputs=[
                        InputFieldSpec(
                            name="prompt",
                            label="Audio Prompt (supports [laughter], [music])",
                            type="textarea",
                            required=True,
                            default="Hello [laughs] world",
                            flag="--prompt",
                        )
                    ],
                )
            },
        ),
    )

    app = LocalSpaceApp()
    compat = evaluate_compatibility(dummy, app._profile, app._plan)
    async with app.run_test(size=(130, 38)) as pilot:
        await pilot.pause(0.2)
        modal = RunnerModal(dummy, "terminal", dummy.launch.modes["terminal"], compat)
        app.push_screen(modal)
        await pilot.pause(0.25)

        # Ensure [laughter] and [music] are preserved literally in the field label (not eaten as Rich markup!)
        labels = [str(w.render()) for w in modal.query(".form-field-label") if isinstance(w, Static)]
        assert any("[laughter]" in lbl and "[music]" in lbl for lbl in labels), f"Markup ate brackets: {labels}"

        # Click Run Space and verify the subprocess actually runs and streams stdout into #runner-log!
        await pilot.click("#btn-runner-go")
        for _ in range(80):
            lines = [line.text for line in modal.query_one("#runner-log", RichLog).lines]
            if any("Completed successfully" in ln for ln in lines):
                break
            await pilot.pause(0.15)

        log_text = "\n".join(line.text for line in modal.query_one("#runner-log", RichLog).lines)
        assert "RUNNER_EXECUTED_OK" in log_text, f"RunnerModal failed to execute! Log was:\n{log_text}"
        assert "Completed successfully" in log_text


@pytest.mark.asyncio
async def test_chunked_stream_reader_handles_large_cr_progress_without_overflow() -> None:
    """Verify >120 KB of CR-only tqdm progress never triggers asyncio's 64 KB LimitOverrunError."""
    import asyncio

    from localspace.engine.process import iter_stream_lines

    reader = asyncio.StreamReader(limit=65536)
    # Feed 150 KB of pure \r progress frames (no \n at all!)
    payload = "".join(f"Downloading model.safetensors: {i % 100:3d}% |{'#' * 40}| {i}/2000 MB\r" for i in range(1800))
    payload += "Downloading model.safetensors: 100% |########################################| 2000/2000 MB\r"
    reader.feed_data(payload.encode("utf-8"))
    reader.feed_eof()

    emitted = [line async for line in iter_stream_lines(reader, cr_throttle_sec=0.05)]
    assert emitted, "Expected live progress lines from CR stream"
    assert any("100%" in ln for ln in emitted), f"Expected 100% final frame, got: {emitted[-3:]}"


@pytest.mark.asyncio
async def test_stop_running_space_stops_only_space_never_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clicking Stop on a running Space (even while streaming CR progress) must NEVER exit LocalSpace."""
    import asyncio

    from localspace.engine.process import ManagedProcess
    from localspace.tui.widgets import RunningView

    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    app = LocalSpaceApp()
    async with app.run_test(size=(130, 38)) as pilot:
        await pilot.pause(0.3)
        rec = app._recipes["markitdown"]
        # Spawn a child that continuously emits CR progress frames until stopped
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys, time\n"
            "for i in range(500):\n"
            "    sys.stdout.write(f'Downloading weights: {i}%\\r')\n"
            "    sys.stdout.flush()\n"
            "    time.sleep(0.05)\n",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=(sys.platform != "win32"),
        )
        mp = ManagedProcess(
            space_id=rec.id,
            space_name=rec.name,
            mode_key="webui",
            command=[sys.executable],
            cwd=tmp_path,
            host="127.0.0.1",
            port=7887,
            url="http://127.0.0.1:7887",
            log_path=tmp_path / "run.log",
            process=proc,
            status="running",
        )
        app._supervisor.processes[rec.id] = mp
        mp._reader_task = asyncio.create_task(app._supervisor._read_stream(mp, None))

        app.action_switch_tab("tab-running")
        app.query_one(RunningView).refresh_processes(select_space_id=rec.id)
        await pilot.pause(0.35)

        await pilot.click("#btn-stop-proc")
        for _ in range(40):
            if mp.status == "stopped" and proc.returncode is not None:
                break
            await pilot.pause(0.1)

        assert app.is_running is True, "Stopping a Space must NEVER terminate LocalSpace!"
        assert mp.status == "stopped"
        assert proc.returncode is not None


def test_verbose_uninstall_space_reports_progress_and_handles_readonly_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """uninstall_space streams file counts/bytes and removes read-only files cleanly."""
    import stat

    from localspace.engine.installer import uninstall_space
    from localspace.paths import get_space_dir

    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    sdir = get_space_dir("demo-remove")
    (sdir / "venv" / "lib").mkdir(parents=True)
    ro_file = sdir / "repo" / ".git" / "pack.idx"
    ro_file.parent.mkdir(parents=True)
    ro_file.write_bytes(b"x" * 8192)
    ro_file.chmod(stat.S_IREAD)
    (sdir / "venv" / "lib" / "mod.py").write_bytes(b"y" * 4096)

    logs: list[str] = []
    progs: list[tuple[int, str]] = []
    freed = uninstall_space(
        "demo-remove",
        log_cb=logs.append,
        progress_cb=lambda pct, lbl: progs.append((pct, lbl)),
    )
    assert not sdir.exists()
    assert freed >= 12288
    assert progs and progs[-1][0] == 100
    assert any("reclaimed" in ln.lower() for ln in logs)


@pytest.mark.asyncio
async def test_action_progress_modal_runs_verbose_task_and_returns_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ActionProgressModal executes worker in background, updates progress/logs, and dismisses cleanly."""
    from localspace.tui.screens import ActionProgressModal

    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    app = LocalSpaceApp()
    got: list[tuple[bool, object] | None] = []

    def _worker(on_log, on_prog) -> int:
        on_prog(30, "Step 1: working...")
        on_log("Detailed log line 1")
        on_prog(100, "Step 2: finished!")
        on_log("Detailed log line 2")
        return 42

    async with app.run_test(size=(130, 38)) as pilot:
        await pilot.pause(0.2)
        app.push_screen(
            ActionProgressModal(
                title="Testing Verbose Action",
                initial_status="Starting...",
                worker_fn=_worker,
                auto_close_sec=0,
            ),
            callback=got.append,
        )
        for _ in range(30):
            if any(isinstance(s, ActionProgressModal) and s._done for s in app.screen_stack):
                break
            await pilot.pause(0.1)
        await pilot.click("#btn-action-close")
        await pilot.pause(0.2)
        assert got == [(True, 42)]
