"""Persistent application configuration and crash-safe per-space installation state."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from localspace.paths import (
    atomic_write_text,
    ensure_base_dirs,
    get_config_file,
    get_space_state_file,
    get_spaces_dir,
    get_venv_python,
)


class AppConfig(BaseModel):
    """User preferences persisted in ~/.localspace/config.json."""

    theme: str = "tokyo-night"
    auto_open_browser: bool = False
    prefer_cpu: bool = False
    default_host: str = "127.0.0.1"
    huggingface_token: str | None = None
    extra_recipe_sources: list[str] = Field(default_factory=list)


class InstalledModelRecord(BaseModel):
    """Tracks a model downloaded for a space."""

    model_id: str
    local_path: str
    size_bytes: int = 0
    downloaded_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class SpaceInstallState(BaseModel):
    """Tracks installation state for a single Local Space."""

    space_id: str
    status: Literal["installed", "installing", "broken", "not_installed"] = "not_installed"
    backend: str = "cpu"
    torch_index: str | None = None
    python_version: str | None = None
    venv_path: str | None = None
    repo_path: str | None = None
    binary_path: str | None = None
    installed_at: str | None = None
    verified: bool = False
    last_error: str | None = None
    install_log: str | None = None
    installed_models: dict[str, InstalledModelRecord] = Field(default_factory=dict)


def load_config() -> AppConfig:
    cfg_path = get_config_file()
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            return AppConfig.model_validate(data)
        except Exception:
            return AppConfig()
    return AppConfig()


def save_config(config: AppConfig) -> None:
    ensure_base_dirs()
    atomic_write_text(get_config_file(), config.model_dump_json(indent=2))


def load_space_state(space_id: str) -> SpaceInstallState:
    state_file = get_space_state_file(space_id)
    if state_file.exists():
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
            state = SpaceInstallState.model_validate(data)
            # Sanity-check that expected executables still exist on disk
            if state.status == "installed":
                if state.venv_path and not get_venv_python(Path(state.venv_path)).exists():
                    state.status = "broken"
                    state.last_error = "Virtual environment Python executable is missing."
                elif state.binary_path and not Path(state.binary_path).exists():
                    state.status = "broken"
                    state.last_error = "Installed binary is missing."
            return state
        except Exception:
            return SpaceInstallState(
                space_id=space_id,
                status="broken",
                last_error="Corrupt state.json",
            )
    return SpaceInstallState(space_id=space_id, status="not_installed")


def save_space_state(state: SpaceInstallState) -> None:
    state_file = get_space_state_file(state.space_id)
    atomic_write_text(state_file, state.model_dump_json(indent=2))


def list_installed_states() -> dict[str, SpaceInstallState]:
    spaces_dir = get_spaces_dir()
    results: dict[str, SpaceInstallState] = {}
    if not spaces_dir.exists():
        return results
    for child in sorted(spaces_dir.iterdir()):
        if child.is_dir() and (child / "state.json").exists():
            try:
                results[child.name] = load_space_state(child.name)
            except ValueError:
                continue
    return results
