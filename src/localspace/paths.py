"""Cross-platform path management for LocalSpace (Linux & Windows)."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_windows() -> bool:
    return sys.platform.startswith("win")


def is_linux() -> bool:
    return sys.platform.startswith("linux")


def get_home() -> Path:
    """Return the root LocalSpace data directory.

    Uses ``LOCALSPACE_HOME`` if set, otherwise ``~/.localspace``.
    Avoids spaces in default paths on Windows to prevent upstream ML script issues.
    """
    env_home = os.environ.get("LOCALSPACE_HOME")
    if env_home:
        root = Path(env_home).expanduser().resolve()
    else:
        root = Path.home() / ".localspace"
    return root


def get_bin_dir() -> Path:
    return get_home() / "bin"


def get_spaces_dir() -> Path:
    return get_home() / "spaces"


def get_space_dir(space_id: str) -> Path:
    return get_spaces_dir() / space_id


def get_space_venv_dir(space_id: str) -> Path:
    return get_space_dir(space_id) / "venv"


def get_space_repo_dir(space_id: str) -> Path:
    return get_space_dir(space_id) / "repo"


def get_space_bin_dir(space_id: str) -> Path:
    return get_space_dir(space_id) / "bin"


def get_space_runners_dir(space_id: str) -> Path:
    return get_space_dir(space_id) / "runners"


def get_space_state_file(space_id: str) -> Path:
    return get_space_dir(space_id) / "state.json"


def get_venv_python(venv_dir: Path) -> Path:
    if is_windows():
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def get_venv_bin_dir(venv_dir: Path) -> Path:
    if is_windows():
        return venv_dir / "Scripts"
    return venv_dir / "bin"


def get_models_dir() -> Path:
    return get_home() / "models"


def get_hf_cache_dir() -> Path:
    return get_models_dir() / "huggingface"


def get_torch_cache_dir() -> Path:
    return get_models_dir() / "torch"


def get_outputs_dir(space_id: str | None = None) -> Path:
    base = get_home() / "outputs"
    return base / space_id if space_id else base


def get_user_recipes_dir() -> Path:
    return get_home() / "recipes"


def get_logs_dir() -> Path:
    return get_home() / "logs"


def get_config_file() -> Path:
    return get_home() / "config.json"


def ensure_base_dirs() -> None:
    """Create all standard LocalSpace directories if they do not exist."""
    for d in (
        get_home(),
        get_bin_dir(),
        get_spaces_dir(),
        get_models_dir(),
        get_hf_cache_dir(),
        get_torch_cache_dir(),
        get_outputs_dir(),
        get_user_recipes_dir(),
        get_logs_dir(),
    ):
        d.mkdir(parents=True, exist_ok=True)


def build_managed_env(
    extra: dict[str, str] | None = None,
    venv_dir: Path | None = None,
    extra_bin_dirs: list[Path] | None = None,
) -> dict[str, str]:
    """Construct a clean environment dictionary for child processes on Linux & Windows."""
    env = os.environ.copy()
    path_entries: list[str] = []

    if venv_dir is not None:
        vbin = get_venv_bin_dir(venv_dir)
        if vbin.exists():
            path_entries.append(str(vbin))
        env["VIRTUAL_ENV"] = str(venv_dir)

    if extra_bin_dirs:
        for bdir in extra_bin_dirs:
            if bdir.exists():
                path_entries.append(str(bdir))

    local_bin = get_bin_dir()
    if local_bin.exists():
        path_entries.append(str(local_bin))

    existing_path = env.get("PATH", "")
    if path_entries:
        env["PATH"] = os.pathsep.join(path_entries + ([existing_path] if existing_path else []))

    # Shared model caches & reliable UTF-8/unbuffered streaming
    env.setdefault("HF_HOME", str(get_hf_cache_dir()))
    env.setdefault("TORCH_HOME", str(get_torch_cache_dir()))
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    # Avoid stale PYTHONHOME breaking isolated uv venvs
    env.pop("PYTHONHOME", None)

    if extra:
        for k, v in extra.items():
            env[k] = v
    return env
