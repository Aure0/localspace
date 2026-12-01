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


def test_all_55_spaces_have_studio_defaults_and_valid_bundled_runners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    recipes = load_all_recipes()
    assert len(recipes) == 55

    webui_defaults = 0
    runners_dir = Path(__file__).resolve().parent.parent / "src" / "localspace" / "runners"
    assert (runners_dir / "_studio_kit.py").is_file()

    for rid, rec in recipes.items():
        default_mode = rec.launch.modes[rec.launch.default_mode]
        if default_mode.kind == "webui":
            webui_defaults += 1
            assert default_mode.default_port is not None, f"{rid} webui mode missing default_port"
        if rec.install.bundled_runner:
            src = runners_dir / rec.install.bundled_runner
            assert src.is_file(), f"{rid} missing bundled runner: {src}"
            if default_mode.kind == "webui":
                assert any(
                    pkg.lower().startswith("gradio") for pkg in rec.install.extra_packages
                ), f"{rid} Studio WebUI must declare gradio in extra_packages"

    # 54 Spaces launch full Studios by default (+ llama-cpp with native_chat & webui)
    assert webui_defaults == 54

    # Verify sync_bundled_runner copies BOTH _studio_kit.py AND the recipe runner
    synced = sync_bundled_runner(recipes["codeformer-restore"])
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
