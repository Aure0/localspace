"""Resumable model downloader, smart model selector, and fast Local Model Vault manager."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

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
) -> Path:
    """Download a model from HuggingFace Hub or direct resumable HTTP URL."""
    ensure_base_dirs()
    dest_dir = resolve_model_dest_dir(recipe.id, model)
    dest_dir.mkdir(parents=True, exist_ok=True)
    from localspace.state import load_config

    cfg = load_config()
    token = hf_token or cfg.huggingface_token or os.environ.get("HF_TOKEN")
    hf_endpoint = cfg.hf_endpoint or os.environ.get("HF_ENDPOINT")

    if model.source == "url":
        if not model.url or not model.filename:
            raise ValueError(f"URL model '{model.id}' requires both url and filename.")
        target = safe_subpath(dest_dir, model.filename)
        final_path = download_resumable(
            model.url,
            target,
            progress_cb=(
                (lambda done, total: progress_cb(done, total, f"Downloading {model.filename}"))
                if progress_cb
                else None
            ),
            timeout=300.0,
        )
    else:
        if not model.repo_id:
            raise ValueError(f"HuggingFace model '{model.id}' is missing repo_id.")
        if progress_cb:
            progress_cb(0, int(model.size_gb * 1e9), f"Fetching {model.repo_id} from HuggingFace Hub")
        hub_kwargs: dict[str, object] = {"local_dir": str(dest_dir), "token": token}
        if hf_endpoint:
            hub_kwargs["endpoint"] = hf_endpoint.rstrip("/")
        if model.filename:
            downloaded = hf_hub_download(
                repo_id=model.repo_id,
                filename=model.filename,
                **hub_kwargs,  # type: ignore[arg-type]
            )
            final_path = Path(downloaded)
        else:
            downloaded = snapshot_download(
                repo_id=model.repo_id,
                allow_patterns=model.allow_patterns or None,
                **hub_kwargs,  # type: ignore[arg-type]
            )
            final_path = Path(downloaded)
        if progress_cb:
            sz = _dir_or_file_size(final_path)
            progress_cb(sz, sz, f"Downloaded {model.name}")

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
