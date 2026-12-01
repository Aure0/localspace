"""Comprehensive tests for 55-Space catalog, 9 categories, Global/Per-Space settings, Launch Profiles & single-binary releases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from localspace.engine.installer import select_github_release_assets
from localspace.engine.models import select_model_for_space
from localspace.engine.process import resolve_launch_command
from localspace.paths import get_models_dir, get_outputs_dir
from localspace.recipes.loader import (
    CATEGORY_META,
    CATEGORY_ORDER,
    fork_recipe,
    get_recipe,
    load_all_recipes,
)
from localspace.state import (
    AppConfig,
    LaunchProfile,
    SpaceSettings,
    export_config_file,
    import_config_file,
    save_config,
)
from localspace.system.compat import (
    ComputePlan,
    evaluate_compatibility,
    resolve_compute_plan,
    resolve_space_compute_plan,
)
from localspace.system.probe import GPUInfo, SystemProfile


def _fake_rtx_profile() -> SystemProfile:
    return SystemProfile(
        os_family="linux",
        os_pretty="Ubuntu 24.04",
        arch="x86_64",
        ram_total_gb=32.0,
        ram_available_gb=24.0,
        disk_free_gb=120.0,
        cuda_driver_version="12.8",
        gpus=[
            GPUInfo(
                index=0,
                name="NVIDIA GeForce RTX 4080",
                vram_total_mb=16384,
                compute_capability="8.9",
                cuda_max_version="12.8",
            )
        ],
    )


def test_105_builtin_recipes_across_all_9_categories() -> None:
    recipes = load_all_recipes()
    assert len(recipes) >= 105
    cats_present = {r.category for r in recipes.values()}
    assert cats_present == set(CATEGORY_ORDER)
    assert set(CATEGORY_META.keys()) == set(CATEGORY_ORDER)

    runners_dir = Path(__file__).resolve().parent.parent / "src" / "localspace" / "runners"
    for rec in recipes.values():
        assert rec.launch.default_mode in rec.launch.modes
        assert rec.name and rec.tagline and rec.description
        if rec.install.bundled_runner:
            assert (runners_dir / rec.install.bundled_runner).exists()


def test_koboldcpp_single_binary_asset_selection() -> None:
    kobold = get_recipe("koboldcpp")
    spec = kobold.install.github_release
    assert spec is not None and spec.single_binary is True

    assets = [
        {"name": n, "browser_download_url": f"https://example.com/{n}"}
        for n in (
            "koboldcpp-linux-x64",
            "koboldcpp-linux-x64-nocuda",
            "koboldcpp-linux-x64-oldpc",
            "koboldcpp.exe",
            "koboldcpp-nocuda.exe",
        )
    ]

    cu_plan = ComputePlan(backend="cuda", cuda_major_minor=(12, 8))
    cpu_plan = ComputePlan(backend="cpu")

    m, c = select_github_release_assets(assets, "linux", "x86_64", cu_plan, spec=spec)
    assert m["name"] == "koboldcpp-linux-x64" and c is None

    m, c = select_github_release_assets(assets, "linux", "x86_64", cpu_plan, spec=spec)
    assert m["name"] == "koboldcpp-linux-x64-nocuda" and c is None

    m, c = select_github_release_assets(assets, "windows", "x86_64", cu_plan, spec=spec)
    assert m["name"] == "koboldcpp.exe" and c is None

    m, c = select_github_release_assets(assets, "windows", "x86_64", cpu_plan, spec=spec)
    assert m["name"] == "koboldcpp-nocuda.exe" and c is None


def test_global_and_space_settings_layering_and_launch_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    custom_models = tmp_path / "custom_models"
    custom_outputs = tmp_path / "custom_outputs"
    space_out = tmp_path / "comfy_out"

    cfg = AppConfig(
        default_host="0.0.0.0",
        torch_index_override="cu124",
        cuda_visible_devices="1",
        hf_endpoint="https://hf-mirror.example.com",
        huggingface_token="hf_secret_12345678",
        models_dir_override=str(custom_models),
        outputs_dir_override=str(custom_outputs),
    )
    ss = SpaceSettings(
        favorite=True,
        port=8888,
        backend_override="cpu",
        vram_tier_override="low",
        default_model_id="qwen25-3b-q4",
        extra_args=["--threads", "6"],
        env={"BASE_VAR": "base", "OVERRIDE_ME": "from_space"},
        output_dir_override=str(space_out),
        active_profile="Fast Draft",
        profiles={
            "Fast Draft": LaunchProfile(
                name="Fast Draft",
                port=9099,
                backend_override="cuda",
                vram_tier_override="medium",
                model_id="qwen25-7b-q4",
                extra_args=["--flash-attn"],
                env={"OVERRIDE_ME": "from_profile", "PROF_ONLY": "yes"},
            )
        },
    )
    cfg.set_space_settings("llama-cpp", ss)
    save_config(cfg)

    # Path overrides take effect immediately
    assert get_models_dir() == custom_models.resolve()
    assert get_outputs_dir() == custom_outputs.resolve()

    # Compute plan honors Global torch_index_override AND active LaunchProfile backend/tier override
    prof = _fake_rtx_profile()
    global_plan = resolve_compute_plan(prof, torch_index_override=cfg.torch_index_override)
    assert global_plan.torch_index_tag == "cu124"

    space_plan = resolve_space_compute_plan(prof, cfg, "llama-cpp")
    assert space_plan.backend == "cuda"
    assert space_plan.vram_tier == "medium"
    assert space_plan.torch_index_tag == "cu124"

    # Without profile (explicit base): space's backend_override="cpu" wins
    eff_base = ss.resolve(profile_name="")
    assert eff_base.backend_override == "cpu"
    assert eff_base.port == 8888

    # Launch command resolves active LaunchProfile port, host, extra_args, and layered env!
    llama = get_recipe("llama-cpp")
    compat = evaluate_compatibility(llama, prof, space_plan)
    cmd, _cwd, env = resolve_launch_command(
        recipe=llama,
        mode=llama.launch.modes["webui"],
        compat=compat,
        host=cfg.default_host,
    )
    assert "9099" in cmd
    assert "--threads" in cmd and "--flash-attn" in cmd
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["HF_ENDPOINT"] == "https://hf-mirror.example.com"
    assert env["HF_TOKEN"] == "hf_secret_12345678"
    assert env["BASE_VAR"] == "base"
    assert env["OVERRIDE_ME"] == "from_profile"
    assert env["PROF_ONLY"] == "yes"

    # Preferred model selector respects active LaunchProfile model_id
    eff = ss.resolve()
    chosen = select_model_for_space(llama, compat, preferred_model_id=eff.default_model_id)
    assert chosen is not None and chosen.id == "qwen25-7b-q4"

    # Export redacts secrets by default and round-trips cleanly
    exported = export_config_file(tmp_path / "export.json", include_secrets=False)
    raw = json.loads(exported.read_text(encoding="utf-8"))
    assert raw["huggingface_token"] is None
    assert "llama-cpp" in raw["space_settings"]

    imported = import_config_file(exported)
    assert imported.space_settings["llama-cpp"].active_profile == "Fast Draft"


def test_fork_recipe_creates_custom_user_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    dest = fork_recipe("docling")
    assert dest.exists()
    all_recs = load_all_recipes()
    assert all_recs["docling"].is_custom is True
    assert all_recs["docling"].source_path == str(dest)
