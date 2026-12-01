"""Tests for LocalSpace CLI subcommands via Typer CliRunner."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from localspace import __version__
from localspace.cli.app import app

runner = CliRunner()


def test_cli_version() -> None:
    res = runner.invoke(app, ["--version"])
    assert res.exit_code == 0
    assert __version__ in res.stdout


def test_cli_doctor_json() -> None:
    res = runner.invoke(app, ["doctor", "--json"])
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    assert "system" in payload
    assert "compute_plan" in payload
    assert payload["compute_plan"]["backend"] in ("cuda", "cpu")


def test_cli_list_grouped_and_filters(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    res = runner.invoke(app, ["list", "--json"])
    assert res.exit_code == 0
    items = json.loads(res.stdout)
    assert len(items) == 105
    ids = {item["id"] for item in items}
    assert {
        "llama-cpp",
        "koboldcpp",
        "comfyui",
        "kokoro-tts",
        "triposr",
        "docling",
        "smolagents-studio",
        "ic-light-relight",
        "marigold-vision",
        "depth-pro-studio",
        "svg-vector-studio",
        "smoldocling-ocr",
        "applio-rvc",
        "orpheus-tts-studio",
        "tangoflux-sfx",
        "basic-pitch-midi",
        "clap-audio-search",
        "sadtalker-studio",
        "cotracker3-motion",
        "animatediff-studio",
        "triposg-3d",
        "shap-e-3d",
        "nerfstudio-splat",
        "mesh-optimizer-3d",
    }.issubset(ids)

    res_ocr = runner.invoke(app, ["list", "--category", "ocr", "--json"])
    assert res_ocr.exit_code == 0
    ocr_items = json.loads(res_ocr.stdout)
    assert len(ocr_items) == 10
    assert all(i["category"] == "ocr" for i in ocr_items)

    res_grouped = runner.invoke(app, ["list", "--grouped"])
    assert res_grouped.exit_code == 0
    assert "LLMs & Chat" in res_grouped.stdout
    assert "Docs & OCR" in res_grouped.stdout
    assert "Agents & RAG" in res_grouped.stdout


def test_cli_info_and_models_list() -> None:
    res = runner.invoke(app, ["info", "kokoro-tts"])
    assert res.exit_code == 0
    assert "Kokoro-82M" in res.stdout

    res_bad = runner.invoke(app, ["info", "nonexistent-space"])
    assert res_bad.exit_code == 1

    res_models = runner.invoke(app, ["models", "list"])
    assert res_models.exit_code == 0
    assert "Local Model Vault" in res_models.stdout


def test_cli_recipes_new_fork_and_validate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    res_new = runner.invoke(app, ["recipes", "new", "demo-ai-space"])
    assert res_new.exit_code == 0
    yaml_file = tmp_path / "home" / "recipes" / "demo-ai-space.yaml"
    assert yaml_file.exists()

    res_val = runner.invoke(app, ["recipes", "validate", str(yaml_file)])
    assert res_val.exit_code == 0
    assert "Valid recipe" in res_val.stdout

    res_fork = runner.invoke(app, ["recipes", "fork", "koboldcpp"])
    assert res_fork.exit_code == 0
    forked = tmp_path / "home" / "recipes" / "koboldcpp.yaml"
    assert forked.exists()


def test_cli_config_favorites_space_settings_and_profiles(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))

    # Global config set / show / unset
    assert runner.invoke(app, ["config", "set", "default_host", "0.0.0.0"]).exit_code == 0
    assert runner.invoke(app, ["config", "set", "torch_index_override", "cu126"]).exit_code == 0
    res_show = runner.invoke(app, ["config", "show", "--json"])
    assert res_show.exit_code == 0
    cfg_data = json.loads(res_show.stdout)
    assert cfg_data["default_host"] == "0.0.0.0"
    assert cfg_data["torch_index_override"] == "cu126"

    # Favorite command + list --favorites
    assert runner.invoke(app, ["favorite", "llama-cpp", "--on"]).exit_code == 0
    fav_res = runner.invoke(app, ["list", "--favorites", "--json"])
    assert fav_res.exit_code == 0
    assert [x["id"] for x in json.loads(fav_res.stdout)] == ["llama-cpp"]

    # Per-Space settings & custom env vars
    assert runner.invoke(app, ["config", "space", "set", "comfyui", "port", "8899"]).exit_code == 0
    assert runner.invoke(app, ["config", "space", "set", "comfyui", "extra_args", "--lowvram --fast"]).exit_code == 0
    assert runner.invoke(app, ["config", "space", "set", "comfyui", "env.MY_FLAG", "1"]).exit_code == 0
    ss_json = json.loads(runner.invoke(app, ["config", "space", "show", "comfyui", "--json"]).stdout)
    assert ss_json["port"] == 8899
    assert ss_json["extra_args"] == ["--lowvram", "--fast"]
    assert ss_json["env"]["MY_FLAG"] == "1"

    # Launch Profiles save / use / rm
    res_prof = runner.invoke(
        app,
        [
            "config",
            "profile",
            "save",
            "comfyui",
            "High Quality",
            "--port",
            "8901",
            "--vram-tier",
            "high",
            "--args",
            "--highvram",
            "--env",
            "CUDA_LAUNCH_BLOCKING=0",
        ],
    )
    assert res_prof.exit_code == 0
    assert runner.invoke(app, ["config", "profile", "use", "comfyui", "High Quality"]).exit_code == 0
    assert runner.invoke(app, ["config", "profile", "rm", "comfyui", "High Quality"]).exit_code == 0

    # Export / Import backup
    backup = tmp_path / "backup.json"
    assert runner.invoke(app, ["config", "export", str(backup)]).exit_code == 0
    assert backup.exists()
    assert runner.invoke(app, ["config", "reset", "--all"]).exit_code == 0
    assert runner.invoke(app, ["config", "import", str(backup)]).exit_code == 0
    restored = json.loads(runner.invoke(app, ["config", "show", "--json"]).stdout)
    assert restored["default_host"] == "0.0.0.0"
