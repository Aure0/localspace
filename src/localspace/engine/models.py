"""Resumable model downloader and Local Model Vault manager."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_download, snapshot_download

from localspace.paths import ensure_base_dirs, get_models_dir, get_space_repo_dir
from localspace.recipes.schema import ModelSpec, Recipe
from localspace.state import InstalledModelRecord, load_space_state, save_space_state

ModelProgressCallback = Callable[[int, int, str], None]


def resolve_model_dest_dir(space_id: str, model: ModelSpec) -> Path:
    """Resolve where a model should live on disk (shared vault or space repo subdir)."""
    if model.dest_subdir and model.dest_subdir.startswith("repo:"):
        rel = model.dest_subdir.split(":", 1)[1].lstrip("/\\")
        return get_space_repo_dir(space_id) / rel
    if model.dest_subdir:
        return get_models_dir() / model.dest_subdir
    return get_models_dir() / space_id


def get_expected_model_path(space_id: str, model: ModelSpec) -> Path:
    dest_dir = resolve_model_dest_dir(space_id, model)
    if model.filename:
        return dest_dir / model.filename
    return dest_dir


def is_model_downloaded(space_id: str, model: ModelSpec) -> bool:
    p = get_expected_model_path(space_id, model)
    if model.filename:
        return p.is_file() and p.stat().st_size > 0
    return p.is_dir() and any(p.iterdir())


def _dir_or_file_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return 0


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

    if model.source == "url":
        if not model.url or not model.filename:
            raise ValueError(f"URL model '{model.id}' requires both url and filename.")
        target = dest_dir / model.filename
        part = target.with_suffix(target.suffix + ".part")
        existing = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}

        with httpx.stream("GET", model.url, headers=headers, follow_redirects=True, timeout=300.0) as resp:
            if resp.status_code == 416:
                # Already fully downloaded
                part.replace(target)
            else:
                resp.raise_for_status()
                resuming = resp.status_code == 206
                content_len = int(resp.headers.get("content-length", "0"))
                total = (existing + content_len) if resuming else content_len
                done = existing if resuming else 0
                mode = "ab" if resuming else "wb"
                with part.open(mode) as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)
                        done += len(chunk)
                        if progress_cb:
                            progress_cb(done, total, f"Downloading {model.filename}")
                part.replace(target)
        final_path = target
    else:
        if not model.repo_id:
            raise ValueError(f"HuggingFace model '{model.id}' is missing repo_id.")
        if progress_cb:
            progress_cb(0, int(model.size_gb * 1e9), f"Fetching {model.repo_id} from HuggingFace Hub")
        if model.filename:
            downloaded = hf_hub_download(
                repo_id=model.repo_id,
                filename=model.filename,
                local_dir=str(dest_dir),
                token=hf_token,
            )
            final_path = Path(downloaded)
        else:
            downloaded = snapshot_download(
                repo_id=model.repo_id,
                allow_patterns=model.allow_patterns or None,
                local_dir=str(dest_dir),
                token=hf_token,
            )
            final_path = Path(downloaded)
        if progress_cb:
            sz = _dir_or_file_size(final_path)
            progress_cb(sz, sz, f"Downloaded {model.name}")

    # Record in SpaceInstallState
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
