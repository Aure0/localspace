"""Resumable model downloader, smart model selector, and fast Local Model Vault manager."""

from __future__ import annotations

import contextlib
import inspect
import io
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.utils import tqdm as hf_tqdm

from localspace.http import download_resumable
from localspace.paths import (
    ensure_base_dirs,
    get_models_dir,
    get_space_repo_dir,
    safe_subpath,
)
from localspace.recipes.schema import ModelSpec, Recipe
from localspace.state import InstalledModelRecord, load_space_state, save_space_state
from localspace.system.compat import CompatibilityReport

ModelProgressCallback = Callable[[int, int, str], None]
ModelLogCallback = Callable[[str], None]


def _fmt_size(n: float) -> str:
    if n >= 1024**3:
        return f"{n / (1024**3):.2f} GB"
    if n >= 1024**2:
        return f"{n / (1024**2):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n:.0f} B"


def _fmt_eta(seconds: float) -> str:
    if seconds <= 0 or seconds > 86400:
        return "--:--"
    mm, ss = divmod(int(seconds), 60)
    if mm >= 60:
        hh, mm = divmod(mm, 60)
        return f"{hh}:{mm:02d}:{ss:02d}"
    return f"{mm:02d}:{ss:02d}"


def _make_hf_tqdm_class(
    label: str,
    progress_cb: ModelProgressCallback | None,
    log_cb: ModelLogCallback | None,
) -> type:
    """Create a silent-stdio HuggingFace tqdm subclass forwarding live MB/s & ETA to callbacks."""

    class _LocalSpaceHFTqdm(hf_tqdm):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["disable"] = False
            kwargs["file"] = io.StringIO()
            kwargs["mininterval"] = 0.2
            super().__init__(*args, **kwargs)
            self._ls_t0 = time.monotonic()
            self._ls_last_prog = 0.0
            self._ls_last_log = 0.0
            self._ls_last_pct = -10
            self._ls_is_bytes = bool(kwargs.get("unit_scale") or kwargs.get("unit") in ("B", "iB"))
            if not self._ls_is_bytes and (self.total or 0) > 100_000:
                self._ls_is_bytes = True

        def update(self, n: float = 1) -> bool | None:
            res = super().update(n)
            total = int(self.total or 0)
            done = int(self.n or 0)
            now = time.monotonic()
            desc = (self.desc or label).strip()
            if not self._ls_is_bytes and total <= 200:
                # File-count bar (e.g. "Fetching 12 files")
                if log_cb and (now - self._ls_last_log >= 2.0 or done == total):
                    self._ls_last_log = now
                    log_cb(f"{desc}: {done}/{total}")
                return res

            elapsed = max(0.05, now - self._ls_t0)
            speed = done / elapsed
            if total > 0:
                pct = min(100, int((done / total) * 100))
                eta = _fmt_eta((total - done) / max(1.0, speed))
                msg = (
                    f"⬇ {desc}: {pct}% · {_fmt_size(done)} / {_fmt_size(total)} "
                    f"· {_fmt_size(speed)}/s · ETA {eta}"
                )
            else:
                pct = 0
                msg = f"⬇ {desc}: {_fmt_size(done)} · {_fmt_size(speed)}/s"

            if progress_cb and (pct == 100 or (now - self._ls_last_prog) >= 0.2):
                self._ls_last_prog = now
                with contextlib.suppress(Exception):
                    progress_cb(done, total, msg)
            if log_cb and (
                pct >= self._ls_last_pct + 5
                or (now - self._ls_last_log) >= 2.5
                or (total > 0 and done >= total)
            ):
                self._ls_last_pct = pct
                self._ls_last_log = now
                with contextlib.suppress(Exception):
                    log_cb(msg)
            return res

    return _LocalSpaceHFTqdm


def resolve_model_dest_dir(space_id: str, model: ModelSpec) -> Path:
    """Resolve where a model should live on disk safely without path-traversal escapes."""
    if model.dest_subdir and model.dest_subdir.startswith("repo:"):
        rel = model.dest_subdir.split(":", 1)[1]
        return safe_subpath(get_space_repo_dir(space_id), rel)
    if model.dest_subdir:
        return safe_subpath(get_models_dir(), model.dest_subdir)
    return safe_subpath(get_models_dir(), space_id)


def get_expected_model_path(space_id: str, model: ModelSpec) -> Path:
    dest_dir = resolve_model_dest_dir(space_id, model)
    if model.filename:
        return safe_subpath(dest_dir, model.filename)
    return dest_dir


def _has_nonempty_file(directory: Path) -> bool:
    try:
        with os.scandir(directory) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                if entry.is_file(follow_symlinks=False):
                    if entry.stat(follow_symlinks=False).st_size > 0:
                        return True
                elif entry.is_dir(follow_symlinks=False) and _has_nonempty_file(Path(entry.path)):
                    return True
    except OSError:
        return False
    return False


def is_model_downloaded(space_id: str, model: ModelSpec) -> bool:
    p = get_expected_model_path(space_id, model)
    if model.filename:
        return p.is_file() and p.stat().st_size > 0
    return p.is_dir() and _has_nonempty_file(p)


def select_model_for_space(
    recipe: Recipe,
    compat: CompatibilityReport,
    preferred_model_id: str | None = None,
) -> ModelSpec | None:
    """Choose the best model for launching a Space (user override > downloaded > recommended > first)."""
    if not recipe.models:
        return None
    if preferred_model_id:
        for m in recipe.models:
            if m.id == preferred_model_id:
                return m
    for m in recipe.models:
        if is_model_downloaded(recipe.id, m):
            return m
    if compat.recommended_model_id:
        for m in recipe.models:
            if m.id == compat.recommended_model_id:
                return m
    return recipe.models[0]


def _dir_or_file_size(path: Path) -> int:
    """Fast recursive size calculation using os.scandir()."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    stack = [path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                        elif entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def download_model(
    recipe: Recipe,
    model: ModelSpec,
    progress_cb: ModelProgressCallback | None = None,
    hf_token: str | None = None,
    log_cb: ModelLogCallback | None = None,
) -> Path:
    """Download a model from HuggingFace Hub or direct resumable HTTP URL with live speed/ETA."""
    ensure_base_dirs()
    dest_dir = resolve_model_dest_dir(recipe.id, model)
    dest_dir.mkdir(parents=True, exist_ok=True)
    from localspace.state import load_config

    cfg = load_config()
    token = hf_token or cfg.huggingface_token or os.environ.get("HF_TOKEN")
    hf_endpoint = cfg.hf_endpoint or os.environ.get("HF_ENDPOINT")

    if log_cb:
        log_cb(f"Destination: {dest_dir}")

    if model.source == "url":
        if not model.url or not model.filename:
            raise ValueError(f"URL model '{model.id}' requires both url and filename.")
        target = safe_subpath(dest_dir, model.filename)
        if log_cb:
            log_cb(f"Downloading {model.filename} from {model.url} ...")
        t0 = time.monotonic()
        last_prog_t = [0.0]
        last_log_t = [0.0]
        last_log_pct = [-10]

        def on_http_prog(done: int, total: int) -> None:
            now = time.monotonic()
            speed = done / max(0.05, now - t0)
            if total > 0:
                pct = min(100, int((done / total) * 100))
                eta = _fmt_eta((total - done) / max(1.0, speed))
                msg = (
                    f"⬇ {model.filename}: {pct}% · {_fmt_size(done)} / {_fmt_size(total)} "
                    f"· {_fmt_size(speed)}/s · ETA {eta}"
                )
            else:
                pct = 0
                msg = f"⬇ {model.filename}: {_fmt_size(done)} · {_fmt_size(speed)}/s"
            if progress_cb and (pct == 100 or (now - last_prog_t[0]) >= 0.2):
                last_prog_t[0] = now
                progress_cb(done, total, msg)
            if log_cb and (pct >= last_log_pct[0] + 5 or (now - last_log_t[0]) >= 2.5 or pct == 100):
                last_log_pct[0] = pct
                last_log_t[0] = now
                log_cb(msg)

        final_path = download_resumable(
            model.url,
            target,
            progress_cb=on_http_prog if (progress_cb or log_cb) else None,
            timeout=300.0,
        )
    else:
        if not model.repo_id:
            raise ValueError(f"HuggingFace model '{model.id}' is missing repo_id.")
        if log_cb:
            log_cb(f"Fetching {model.repo_id}{f' / {model.filename}' if model.filename else ''} from HuggingFace Hub...")
        if progress_cb:
            progress_cb(0, int(model.size_gb * 1e9), f"Connecting to HuggingFace Hub ({model.repo_id})...")
        hub_kwargs: dict[str, Any] = {"local_dir": str(dest_dir), "token": token}
        if hf_endpoint:
            hub_kwargs["endpoint"] = hf_endpoint.rstrip("/")
        tqdm_cls = _make_hf_tqdm_class(model.filename or model.name, progress_cb, log_cb)
        if model.filename:
            if "tqdm_class" in inspect.signature(hf_hub_download).parameters:
                hub_kwargs["tqdm_class"] = tqdm_cls
            downloaded = hf_hub_download(
                repo_id=model.repo_id,
                filename=model.filename,
                **hub_kwargs,
            )
            final_path = Path(downloaded)
        else:
            if "tqdm_class" in inspect.signature(snapshot_download).parameters:
                hub_kwargs["tqdm_class"] = tqdm_cls
            downloaded = snapshot_download(
                repo_id=model.repo_id,
                allow_patterns=model.allow_patterns or None,
                **hub_kwargs,
            )
            final_path = Path(downloaded)
        sz = _dir_or_file_size(final_path)
        if progress_cb:
            progress_cb(sz, sz, f"✓ Downloaded {model.name} ({_fmt_size(sz)})")
        if log_cb:
            log_cb(f"✓ Cached {model.name} -> {final_path} ({_fmt_size(sz)})")

    state = load_space_state(recipe.id)
    state.installed_models[model.id] = InstalledModelRecord(
        model_id=model.id,
        local_path=str(final_path),
        size_bytes=_dir_or_file_size(final_path),
    )
    save_space_state(state)
    return final_path


def delete_model(recipe: Recipe, model: ModelSpec) -> bool:
    """Delete a downloaded model from disk to reclaim storage."""
    path = get_expected_model_path(recipe.id, model)
    removed = False
    if path.is_file():
        path.unlink(missing_ok=True)
        removed = True
    elif path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
        removed = True
    state = load_space_state(recipe.id)
    if model.id in state.installed_models:
        del state.installed_models[model.id]
        save_space_state(state)
    return removed


def get_vault_disk_usage_bytes() -> int:
    return _dir_or_file_size(get_models_dir())
