"""Cross-platform path management and atomic file helpers for LocalSpace (Linux & Windows)."""

from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

_SPACE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def is_windows() -> bool:
    return sys.platform.startswith("win")


def is_linux() -> bool:
    return sys.platform.startswith("linux")


def validate_space_id(space_id: str) -> str:
    """Ensure ``space_id`` is a safe filesystem slug with zero path-traversal risk."""
    if not _SPACE_ID_RE.fullmatch(space_id):
        raise ValueError(
            f"Invalid Space ID {space_id!r}: must start with a lowercase letter/digit "
            "and contain only lowercase letters, digits, hyphens, or underscores (max 64 chars)."
        )
    return space_id


def safe_subpath(root: Path, rel: str) -> Path:
    """Resolve ``rel`` under ``root`` while blocking ``..`` path traversal escapes."""
    root_resolved = root.resolve()
    candidate = (root_resolved / rel.lstrip("/\\")).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Unsafe relative path {rel!r}: escapes {root_resolved}") from exc
    return candidate


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write UTF-8 text via sibling temp file + os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(content)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def get_home() -> Path:
    """Return the root LocalSpace data directory.

    Uses ``LOCALSPACE_HOME`` if set, otherwise ``~/.localspace``.
    Avoids spaces in default paths on Windows to prevent upstream ML script issues.
    """
    env_home = os.environ.get("LOCALSPACE_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()
    return Path.home() / ".localspace"


def get_bin_dir() -> Path:
    return get_home() / "bin"


def get_spaces_dir() -> Path:
    return get_home() / "spaces"


def get_space_dir(space_id: str) -> Path:
    return get_spaces_dir() / validate_space_id(space_id)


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
    return base / validate_space_id(space_id) if space_id else base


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
    """Construct a clean, deduplicated environment dictionary for child processes."""
    env = os.environ.copy()
    prepended: list[str] = []

    if venv_dir is not None:
        vbin = get_venv_bin_dir(venv_dir)
        if vbin.exists():
            prepended.append(str(vbin))
        env["VIRTUAL_ENV"] = str(venv_dir)

    if extra_bin_dirs:
        prepended.extend(str(bdir) for bdir in extra_bin_dirs if bdir.exists())

    local_bin = get_bin_dir()
    if local_bin.exists():
        prepended.append(str(local_bin))

    # Deduplicate PATH entries preserving priority order
    existing_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    seen: set[str] = set()
    merged: list[str] = []
    for entry in (*prepended, *existing_parts):
        norm = entry.lower() if is_windows() else entry
        if norm not in seen:
            seen.add(norm)
            merged.append(entry)
    if merged:
        env["PATH"] = os.pathsep.join(merged)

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
        env.update(extra)
    return env
