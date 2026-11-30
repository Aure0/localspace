"""Recipe discovery, cached built-in YAML loading, validation, URL import, and scaffolding."""

from __future__ import annotations

from functools import lru_cache
from importlib import resources
from pathlib import Path

import yaml

from localspace.http import get_text_with_retry
from localspace.paths import (
    atomic_write_text,
    ensure_base_dirs,
    get_user_recipes_dir,
    validate_space_id,
)
from localspace.recipes.schema import Recipe

CATEGORY_ORDER: tuple[str, ...] = (
    "llm",
    "image",
    "vision",
    "video",
    "speech",
    "audio",
    "3d",
    "ocr",
    "agents",
)

CATEGORY_META: dict[str, tuple[str, str]] = {
    "llm": ("LLMs & Chat", "💬"),
    "image": ("Image Gen", "🎨"),
    "vision": ("Vision & Edit", "👁"),
    "video": ("Video & Motion", "🎬"),
    "speech": ("Speech & Voice", "🎙"),
    "audio": ("Audio & Music", "🎵"),
    "3d": ("3D Generation", "🧊"),
    "ocr": ("Docs & OCR", "📄"),
    "agents": ("Agents & RAG", "🤖"),
}


def load_recipe_from_text(text: str, source_path: str | None = None, is_custom: bool = False) -> Recipe:
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Recipe YAML must be a mapping (got {type(data).__name__}).")
    recipe = Recipe.model_validate(data)
    recipe.source_path = source_path
    recipe.is_custom = is_custom
    return recipe


def load_recipe_file(path: Path, is_custom: bool = False) -> Recipe:
    text = path.read_text(encoding="utf-8")
    return load_recipe_from_text(text, source_path=str(path), is_custom=is_custom)


@lru_cache(maxsize=1)
def _load_builtin_recipes_cached() -> tuple[tuple[str, Recipe], ...]:
    """Parse built-in recipes once per process; immutable files never change at runtime."""
    loaded: list[tuple[str, Recipe]] = []
    builtin_dir = Path(__file__).parent / "builtin"
    if builtin_dir.exists():
        for fp in sorted(builtin_dir.glob("*.yaml")):
            rec = load_recipe_file(fp, is_custom=False)
            loaded.append((rec.id, rec))
    else:
        pkg = resources.files("localspace.recipes.builtin")
        for item in sorted(pkg.iterdir(), key=lambda p: p.name):
            if item.name.endswith(".yaml"):
                rec = load_recipe_from_text(
                    item.read_text(encoding="utf-8"),
                    source_path=str(item),
                    is_custom=False,
                )
                loaded.append((rec.id, rec))
    return tuple(loaded)


def load_all_recipes() -> dict[str, Recipe]:
    """Load cached built-in recipes overlaid with fresh user recipes from ~/.localspace/recipes/."""
    recipes: dict[str, Recipe] = dict(_load_builtin_recipes_cached())

    user_dir = get_user_recipes_dir()
    if user_dir.exists():
        for pattern in ("*.yaml", "*.yml"):
            for fp in sorted(user_dir.glob(pattern)):
                try:
                    rec = load_recipe_file(fp, is_custom=True)
                    recipes[rec.id] = rec
                except Exception:
                    # Skip malformed custom recipe without breaking the catalog
                    continue

    return recipes


def get_recipe(space_id: str) -> Recipe:
    recipes = load_all_recipes()
    if space_id not in recipes:
        available = ", ".join(sorted(recipes.keys()))
        raise KeyError(f"Unknown Space '{space_id}'. Available: {available}")
    return recipes[space_id]


def import_recipe(source: str) -> tuple[Recipe, Path]:
    """Import and validate a recipe YAML from a local path or HTTP(S) URL."""
    ensure_base_dirs()
    if source.startswith(("http://", "https://")):
        text = get_text_with_retry(source, timeout=30.0, max_bytes=2 * 1024 * 1024)
    else:
        src_path = Path(source).expanduser().resolve()
        if not src_path.exists():
            raise FileNotFoundError(f"Recipe file not found: {src_path}")
        text = src_path.read_text(encoding="utf-8")

    recipe = load_recipe_from_text(text, is_custom=True)
    dest = get_user_recipes_dir() / f"{recipe.id}.yaml"
    atomic_write_text(dest, text)
    recipe.source_path = str(dest)
    return recipe, dest


def fork_recipe(space_id: str, overwrite: bool = False) -> Path:
    """Copy a built-in Space's YAML recipe into ~/.localspace/recipes/<id>.yaml for full customization."""
    ensure_base_dirs()
    rec = get_recipe(space_id)
    dest = get_user_recipes_dir() / f"{rec.id}.yaml"
    if dest.exists() and not overwrite:
        return dest
    if rec.source_path and Path(rec.source_path).exists():
        text = Path(rec.source_path).read_text(encoding="utf-8")
    else:
        payload = rec.model_dump(exclude={"source_path", "is_custom"})
        text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    atomic_write_text(dest, text)
    return dest


def scaffold_recipe(space_id: str, dest_dir: Path | None = None) -> Path:
    """Create a starter YAML recipe template ready for customization."""
    safe_id = validate_space_id(space_id)
    ensure_base_dirs()
    target_dir = dest_dir or get_user_recipes_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    out_file = target_dir / f"{safe_id}.yaml"
    template = f"""id: {safe_id}
name: "{safe_id.replace('-', ' ').title()}"
tagline: "Custom local AI Space"
description: |
  Describe what this open-source AI/ML project does and why it is great to run locally.
category: image
icon: "✦"
tags: ["custom", "local-ai"]
homepage: "https://github.com/owner/{safe_id}"
repo_url: "https://github.com/owner/{safe_id}"
license: "MIT"

requirements:
  min_vram_gb: 4
  recommended_vram_gb: 8
  min_ram_gb: 8
  disk_gb: 4
  cpu_supported: true
  cpu_fast: false
  platforms: ["linux", "windows"]
  system_tools: ["uv", "git"]

install:
  strategy: python_git
  python_version: "3.11"
  git_repo: "https://github.com/owner/{safe_id}.git"
  torch_required: true
  torch_packages: ["torch", "torchvision"]
  requirements_files: ["requirements.txt"]
  skip_packages: ["torch", "torchvision", "torchaudio"]
  verify_command: ["{{python}}", "-c", "import torch; print('torch', torch.__version__)"]

models: []

launch:
  default_mode: webui
  tier_args:
    cpu: ["--cpu"]
    low: ["--lowvram"]
    medium: []
    high: []
    ultra: []
  modes:
    webui:
      kind: webui
      label: "Launch WebUI"
      command: ["{{python}}", "app.py", "--server-port", "{{port}}", "{{tier_args}}"]
      working_dir: repo
      default_port: 7860
      ready_pattern: 'Running on local URL|127\\.0\\.0\\.1'
"""
    atomic_write_text(out_file, template)
    return out_file
