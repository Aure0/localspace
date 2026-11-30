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


def test_cli_list_and_filter_json() -> None:
    res = runner.invoke(app, ["list", "--json"])
    assert res.exit_code == 0
    items = json.loads(res.stdout)
    assert len(items) >= 10
    ids = {item["id"] for item in items}
    assert {"llama-cpp", "comfyui", "kokoro-tts", "triposr"}.issubset(ids)

    res_llm = runner.invoke(app, ["list", "--category", "llm", "--json"])
    assert res_llm.exit_code == 0
    llm_items = json.loads(res_llm.stdout)
    assert len(llm_items) >= 1
    assert all(i["category"] == "llm" for i in llm_items)


def test_cli_info_and_models_list() -> None:
    res = runner.invoke(app, ["info", "kokoro-tts"])
    assert res.exit_code == 0
    assert "Kokoro-82M" in res.stdout

    res_bad = runner.invoke(app, ["info", "nonexistent-space"])
    assert res_bad.exit_code == 1

    res_models = runner.invoke(app, ["models", "list"])
    assert res_models.exit_code == 0
    assert "Local Model Vault" in res_models.stdout


def test_cli_recipes_new_and_validate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    res_new = runner.invoke(app, ["recipes", "new", "demo-ai-space"])
    assert res_new.exit_code == 0
    yaml_file = tmp_path / "home" / "recipes" / "demo-ai-space.yaml"
    assert yaml_file.exists()

    res_val = runner.invoke(app, ["recipes", "validate", str(yaml_file)])
    assert res_val.exit_code == 0
    assert "Valid recipe" in res_val.stdout
