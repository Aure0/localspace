"""Persistent global settings, per-Space overrides, launch profiles, and crash-safe install state."""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from localspace.paths import (
    atomic_write_text,
    ensure_base_dirs,
    get_config_file,
    get_space_state_file,
    get_spaces_dir,
    get_venv_python,
)

BackendOverride = Literal["auto", "cuda", "cpu"]
VramTierOverride = Literal["auto", "cpu", "low", "medium", "high", "ultra"]
TorchIndexOverride = Literal["auto", "cu128", "cu126", "cu124", "cu121", "cu118", "cpu"]
SortOption = Literal["category", "fit", "name", "installed"]
FitFilterOption = Literal["all", "runs_great", "cpu_friendly", "compatible"]


class LaunchProfile(BaseModel):
    """Named preset for launching a Space with custom flags, model, backend, or env."""

    name: str
    description: str = ""
    mode: str | None = None
    model_id: str | None = None
    port: int | None = None
    host: str | None = None
    backend_override: BackendOverride = "auto"
    vram_tier_override: VramTierOverride = "auto"
    extra_args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)


@dataclass(slots=True)
class EffectiveSpaceSettings:
    """Resolved per-Space settings after layering an active or requested LaunchProfile."""

    profile_name: str | None = None
    mode: str | None = None
    port: int | None = None
    host: str | None = None
    backend_override: BackendOverride = "auto"
    vram_tier_override: VramTierOverride = "auto"
    default_model_id: str | None = None
    extra_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    python_version_override: str | None = None
    git_ref_override: str | None = None
    extra_pip_packages: list[str] = field(default_factory=list)
    output_dir_override: str | None = None
    auto_open_browser: bool | None = None


class SpaceSettings(BaseModel):
    """Per-Space user configuration overrides & named launch profiles (zero code edits required)."""

    favorite: bool = False
    port: int | None = None
    host: str | None = None
    backend_override: BackendOverride = "auto"
    vram_tier_override: VramTierOverride = "auto"
    default_model_id: str | None = None
    extra_args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    python_version_override: str | None = None
    git_ref_override: str | None = None
    extra_pip_packages: list[str] = Field(default_factory=list)
    output_dir_override: str | None = None
    auto_open_browser: bool | None = None
    active_profile: str | None = None
    profiles: dict[str, LaunchProfile] = Field(default_factory=dict)

    def has_overrides(self) -> bool:
        """Return True if any non-default execution/install override or profile is configured."""
        return any(
            (
                self.port is not None,
                bool(self.host),
                self.backend_override != "auto",
                self.vram_tier_override != "auto",
                bool(self.default_model_id),
                bool(self.extra_args),
                bool(self.env),
                bool(self.python_version_override),
                bool(self.git_ref_override),
                bool(self.extra_pip_packages),
                bool(self.output_dir_override),
                self.auto_open_browser is not None,
                bool(self.active_profile),
                bool(self.profiles),
            )
        )

    def resolve(self, profile_name: str | None = None) -> EffectiveSpaceSettings:
        """Layer base SpaceSettings with the specified or active LaunchProfile."""
        chosen_name = profile_name if profile_name is not None else self.active_profile
        prof = self.profiles.get(chosen_name) if chosen_name else None

        merged_env = dict(self.env)
        merged_args = list(self.extra_args)
        if prof:
            merged_env.update(prof.env)
            merged_args.extend(prof.extra_args)

        return EffectiveSpaceSettings(
            profile_name=prof.name if prof else None,
            mode=prof.mode if prof else None,
            port=(prof.port if (prof and prof.port is not None) else self.port),
            host=(prof.host if (prof and prof.host) else self.host),
            backend_override=(
                prof.backend_override
                if (prof and prof.backend_override != "auto")
                else self.backend_override
            ),
            vram_tier_override=(
                prof.vram_tier_override
                if (prof and prof.vram_tier_override != "auto")
                else self.vram_tier_override
            ),
            default_model_id=(
                prof.model_id if (prof and prof.model_id) else self.default_model_id
            ),
            extra_args=merged_args,
            env=merged_env,
            python_version_override=self.python_version_override,
            git_ref_override=self.git_ref_override,
            extra_pip_packages=list(self.extra_pip_packages),
            output_dir_override=self.output_dir_override,
            auto_open_browser=self.auto_open_browser,
        )


class AppConfig(BaseModel):
    """Global & per-Space user preferences persisted atomically in ~/.localspace/config.json."""

    # Appearance & Catalog defaults
    theme: str = "tokyo-night"
    default_sort: SortOption = "category"
    default_fit_filter: FitFilterOption = "all"
    telemetry_interval_sec: float = 2.0

    # Launch & Behavior
    default_host: str = "127.0.0.1"
    auto_open_browser: bool = True
    open_in_app_window: bool = True
    auto_download_default_model: bool = True

    # Compute & GPU Overrides
    prefer_cpu: bool = False
    cuda_visible_devices: str | None = None
    torch_index_override: TorchIndexOverride = "auto"

    # Tokens & Network
    huggingface_token: str | None = None
    github_token: str | None = None
    hf_endpoint: str | None = None
    http_proxy: str | None = None

    # Storage Overrides
    models_dir_override: str | None = None
    outputs_dir_override: str | None = None

    # Custom Recipes & Per-Space Control
    extra_recipe_sources: list[str] = Field(default_factory=list)
    space_settings: dict[str, SpaceSettings] = Field(default_factory=dict)

    def get_space_settings(self, space_id: str) -> SpaceSettings:
        return self.space_settings.get(space_id, SpaceSettings())

    def set_space_settings(self, space_id: str, settings: SpaceSettings) -> None:
        if not settings.favorite and not settings.has_overrides():
            self.space_settings.pop(space_id, None)
        else:
            self.space_settings[space_id] = settings

    def reset_space_settings(self, space_id: str, keep_favorite: bool = True) -> None:
        cur = self.space_settings.get(space_id)
        if not cur:
            return
        if keep_favorite and cur.favorite:
            self.space_settings[space_id] = SpaceSettings(favorite=True)
        else:
            self.space_settings.pop(space_id, None)

    def is_favorite(self, space_id: str) -> bool:
        s = self.space_settings.get(space_id)
        return bool(s and s.favorite)

    def toggle_favorite(self, space_id: str) -> bool:
        cur = self.get_space_settings(space_id).model_copy(deep=True)
        cur.favorite = not cur.favorite
        self.set_space_settings(space_id, cur)
        return cur.favorite

    def favorite_ids(self) -> set[str]:
        return {sid for sid, st in self.space_settings.items() if st.favorite}

    def global_env_overrides(self) -> dict[str, str]:
        """Environment variables derived from Global Settings for child processes."""
        env: dict[str, str] = {}
        if self.cuda_visible_devices is not None and self.cuda_visible_devices.strip() != "":
            env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices.strip()
        if self.huggingface_token:
            env["HF_TOKEN"] = self.huggingface_token
            env["HUGGING_FACE_HUB_TOKEN"] = self.huggingface_token
        if self.hf_endpoint:
            env["HF_ENDPOINT"] = self.hf_endpoint.rstrip("/")
        if self.http_proxy:
            env["HTTP_PROXY"] = self.http_proxy
            env["HTTPS_PROXY"] = self.http_proxy
        return env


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
            migrated = False
            if isinstance(data, dict) and "open_in_app_window" not in data:
                # One-time v0.2 -> v0.3 migration: enable standalone Studio window auto-open.
                data["open_in_app_window"] = True
                data["auto_open_browser"] = True
                migrated = True
            cfg = AppConfig.model_validate(data)
            if migrated:
                save_config(cfg)
            return cfg
        except Exception:
            return AppConfig()
    return AppConfig()


def save_config(config: AppConfig) -> None:
    ensure_base_dirs()
    atomic_write_text(get_config_file(), config.model_dump_json(indent=2))


def export_config_file(dest: Path, include_secrets: bool = False) -> Path:
    """Export current configuration to a portable JSON file (redacting secrets by default)."""
    cfg = load_config().model_copy(deep=True)
    if not include_secrets:
        cfg.huggingface_token = None
        cfg.github_token = None
    out = dest.expanduser().resolve()
    atomic_write_text(out, cfg.model_dump_json(indent=2))
    return out


def import_config_file(src: Path, merge_spaces: bool = False) -> AppConfig:
    """Validate and import a LocalSpace settings JSON file."""
    path = src.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Settings file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    imported = AppConfig.model_validate(data)
    if merge_spaces:
        cur = load_config()
        merged_spaces = dict(cur.space_settings)
        merged_spaces.update(imported.space_settings)
        imported.space_settings = merged_spaces
    save_config(imported)
    return imported


def _parse_bool(raw: str) -> bool:
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Expected boolean (true/false), got {raw!r}.")


def parse_env_text(text: str) -> dict[str, str]:
    """Parse multiline KEY=VALUE text into a clean dictionary."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        if k:
            out[k] = v.strip()
    return out


def format_env_text(env: dict[str, str]) -> str:
    return "\n".join(f"{k}={v}" for k, v in env.items())


def parse_args_text(text: str) -> list[str]:
    """Parse shell-like extra CLI arguments safely."""
    s = text.strip()
    if not s:
        return []
    try:
        return shlex.split(s)
    except ValueError:
        return s.split()


def format_args_text(args: list[str]) -> str:
    return shlex.join(args) if args else ""


GLOBAL_CONFIG_KEYS: tuple[str, ...] = (
    "theme",
    "default_sort",
    "default_fit_filter",
    "telemetry_interval_sec",
    "default_host",
    "auto_open_browser",
    "open_in_app_window",
    "auto_download_default_model",
    "prefer_cpu",
    "cuda_visible_devices",
    "torch_index_override",
    "huggingface_token",
    "github_token",
    "hf_endpoint",
    "http_proxy",
    "models_dir_override",
    "outputs_dir_override",
)


def set_global_config_value(config: AppConfig, key: str, raw_value: str) -> AppConfig:
    """Validate and apply a CLI/string value to a Global AppConfig field."""
    if key not in GLOBAL_CONFIG_KEYS:
        raise KeyError(
            f"Unknown global setting {key!r}. Valid keys: {', '.join(GLOBAL_CONFIG_KEYS)}"
        )
    data = config.model_dump()
    clean = raw_value.strip()
    if key in ("auto_open_browser", "open_in_app_window", "auto_download_default_model", "prefer_cpu"):
        data[key] = _parse_bool(clean)
    elif key == "telemetry_interval_sec":
        val = float(clean)
        if not (0.5 <= val <= 30.0):
            raise ValueError("telemetry_interval_sec must be between 0.5 and 30.0 seconds.")
        data[key] = val
    elif key in (
        "cuda_visible_devices",
        "huggingface_token",
        "github_token",
        "hf_endpoint",
        "http_proxy",
        "models_dir_override",
        "outputs_dir_override",
    ):
        data[key] = None if clean.lower() in ("", "none", "null") else clean
    else:
        data[key] = clean
    return AppConfig.model_validate(data)


def unset_global_config_value(config: AppConfig, key: str) -> AppConfig:
    if key not in GLOBAL_CONFIG_KEYS:
        raise KeyError(
            f"Unknown global setting {key!r}. Valid keys: {', '.join(GLOBAL_CONFIG_KEYS)}"
        )
    defaults = AppConfig().model_dump()
    data = config.model_dump()
    data[key] = defaults[key]
    return AppConfig.model_validate(data)


SPACE_SETTING_KEYS: tuple[str, ...] = (
    "favorite",
    "port",
    "host",
    "backend_override",
    "vram_tier_override",
    "default_model_id",
    "extra_args",
    "python_version_override",
    "git_ref_override",
    "extra_pip_packages",
    "output_dir_override",
    "auto_open_browser",
    "active_profile",
)

_SPACE_KEY_ALIASES: dict[str, str] = {
    "backend": "backend_override",
    "vram_tier": "vram_tier_override",
    "model": "default_model_id",
    "args": "extra_args",
    "python": "python_version_override",
    "python_version": "python_version_override",
    "git_ref": "git_ref_override",
    "pip": "extra_pip_packages",
    "output_dir": "output_dir_override",
    "profile": "active_profile",
}


def set_space_setting_value(
    config: AppConfig, space_id: str, key: str, raw_value: str
) -> SpaceSettings:
    """Validate and set a per-Space setting (supports `env.KEY` as well as aliases)."""
    cur = config.get_space_settings(space_id).model_copy(deep=True)
    if key.startswith("env."):
        env_key = key.split(".", 1)[1].strip()
        if not env_key:
            raise ValueError("Environment variable key cannot be empty (use env.MY_VAR).")
        cur.env[env_key] = raw_value
        config.set_space_settings(space_id, cur)
        return cur

    canon = _SPACE_KEY_ALIASES.get(key, key)
    if canon not in SPACE_SETTING_KEYS:
        raise KeyError(
            f"Unknown Space setting {key!r}. Valid keys: {', '.join(SPACE_SETTING_KEYS)}, env.<VAR>"
        )
    data: dict[str, Any] = cur.model_dump()
    clean = raw_value.strip()
    if canon == "favorite":
        data[canon] = _parse_bool(clean)
    elif canon == "port":
        if clean.lower() in ("", "none", "null", "auto"):
            data[canon] = None
        else:
            p = int(clean)
            if not (1024 <= p <= 65535):
                raise ValueError("Port must be between 1024 and 65535.")
            data[canon] = p
    elif canon == "auto_open_browser":
        if clean.lower() in ("", "none", "null", "inherit", "auto"):
            data[canon] = None
        else:
            data[canon] = _parse_bool(clean)
    elif canon == "extra_args":
        data[canon] = parse_args_text(clean)
    elif canon == "extra_pip_packages":
        data[canon] = [p for p in clean.replace(",", " ").split() if p]
    elif canon in (
        "host",
        "default_model_id",
        "python_version_override",
        "git_ref_override",
        "output_dir_override",
        "active_profile",
    ):
        data[canon] = None if clean.lower() in ("", "none", "null", "auto") else clean
    else:
        data[canon] = clean

    updated = SpaceSettings.model_validate(data)
    config.set_space_settings(space_id, updated)
    return updated


def unset_space_setting_value(config: AppConfig, space_id: str, key: str) -> SpaceSettings:
    cur = config.get_space_settings(space_id).model_copy(deep=True)
    if key.startswith("env."):
        env_key = key.split(".", 1)[1].strip()
        cur.env.pop(env_key, None)
        config.set_space_settings(space_id, cur)
        return cur
    canon = _SPACE_KEY_ALIASES.get(key, key)
    if canon not in SPACE_SETTING_KEYS:
        raise KeyError(
            f"Unknown Space setting {key!r}. Valid keys: {', '.join(SPACE_SETTING_KEYS)}, env.<VAR>"
        )
    defaults = SpaceSettings().model_dump()
    data = cur.model_dump()
    data[canon] = defaults[canon]
    updated = SpaceSettings.model_validate(data)
    config.set_space_settings(space_id, updated)
    return updated


def load_space_state(space_id: str) -> SpaceInstallState:
    state_file = get_space_state_file(space_id)
    if state_file.exists():
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
            state = SpaceInstallState.model_validate(data)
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
