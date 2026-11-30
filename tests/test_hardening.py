"""Hardening, security, edge-case, and performance regression tests for LocalSpace."""

from __future__ import annotations

import asyncio
import io
import os
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from localspace.engine.installer import (
    _extract_archive_flat,
    apply_patches,
    filter_requirements_file,
)
from localspace.engine.media import render_image_halfblock
from localspace.engine.models import resolve_model_dest_dir, select_model_for_space
from localspace.engine.process import ProcessSupervisor
from localspace.paths import (
    atomic_write_text,
    build_managed_env,
    safe_subpath,
    validate_space_id,
)
from localspace.recipes.loader import load_all_recipes
from localspace.recipes.schema import LaunchModeSpec, LaunchSpec, ModelSpec, PatchRule, Recipe
from localspace.state import SpaceInstallState, load_space_state, save_space_state
from localspace.system.compat import evaluate_compatibility, resolve_compute_plan
from localspace.system.probe import GPUInfo, SystemProfile, probe_system
from localspace.tui.screens.runner_modal import _clean_path_input


def test_space_id_and_safe_subpath_block_traversal(tmp_path: Path) -> None:
    assert validate_space_id("llama-cpp") == "llama-cpp"
    assert validate_space_id("kokoro_tts_2") == "kokoro_tts_2"

    for bad in ("../etc", "foo/bar", "UPPER", ".hidden", "", "a" * 80, "bad space"):
        with pytest.raises(ValueError):
            validate_space_id(bad)

    with pytest.raises(ValueError):
        Recipe(id="../escape", name="Bad", tagline="x", description="x", category="llm")

    assert safe_subpath(tmp_path, "models/checkpoints") == (tmp_path / "models" / "checkpoints").resolve()
    with pytest.raises(ValueError):
        safe_subpath(tmp_path, "../../outside")

    bad_model = ModelSpec(id="m", name="m", dest_subdir="../../escape")
    with pytest.raises(ValueError):
        resolve_model_dest_dir("llama-cpp", bad_model)

    with pytest.raises(ValueError):
        apply_patches(
            tmp_path,
            [PatchRule(kind="write_file", target="../outside.py", content="evil")],
            backend="cpu",
            log=lambda _m: None,
        )


def test_atomic_write_and_missing_venv_python_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    target = tmp_path / "data.json"
    atomic_write_text(target, '{"ok": true}')
    assert target.read_text(encoding="utf-8") == '{"ok": true}'

    # Empty venv directory without python binary must be flagged broken
    empty_venv = tmp_path / "empty_venv"
    empty_venv.mkdir()
    st = SpaceInstallState(
        space_id="kokoro-tts",
        status="installed",
        venv_path=str(empty_venv),
    )
    save_space_state(st)
    reloaded = load_space_state("kokoro-tts")
    assert reloaded.status == "broken"


def test_filter_requirements_handles_pep503_comments_and_markers(tmp_path: Path) -> None:
    src = tmp_path / "requirements.txt"
    src.write_text(
        "Torch_Audio>=2.1.0 ; sys_platform == 'linux' # inline comment\n"
        "onnxruntime_gpu==1.19.0\n"
        "soundfile>=0.12.1 # keep me\n",
        encoding="utf-8",
    )
    dest = tmp_path / "out.txt"
    filter_requirements_file(src, dest, skip_packages=["torch-audio", "onnxruntime-gpu"])
    out = dest.read_text(encoding="utf-8")
    assert "# [localspace managed] Torch_Audio" in out
    assert "# [localspace managed] onnxruntime_gpu" in out
    assert "soundfile>=0.12.1 # keep me" in out


def test_extract_archive_flat_blocks_zip_slip_and_symlink_escape(tmp_path: Path) -> None:
    # Zip with traversal member name
    zpath = tmp_path / "evil.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../../escaped.txt", b"safe-flat-content")
    out_zip = tmp_path / "zip_out"
    _extract_archive_flat(zpath, out_zip)
    assert (out_zip / "escaped.txt").read_bytes() == b"safe-flat-content"
    assert not (tmp_path / "escaped.txt").exists()

    # Tar with malicious symlink target
    tpath = tmp_path / "evil.tar.gz"
    with tarfile.open(tpath, "w:gz") as tf:
        data = b"bin-data"
        ti = tarfile.TarInfo(name="sub/tool")
        ti.size = len(data)
        ti.mode = 0o755
        tf.addfile(ti, io.BytesIO(data))

        sym = tarfile.TarInfo(name="sub/lib.so")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "../../../../etc/passwd"
        tf.addfile(sym)

    out_tar = tmp_path / "tar_out"
    _extract_archive_flat(tpath, out_tar)
    assert (out_tar / "tool").read_bytes() == b"bin-data"
    if not sys.platform.startswith("win"):
        # Symlink sanitized strictly to basename (never traversing out)
        assert os.readlink(out_tar / "lib.so") == "passwd"


def test_blackwell_old_driver_warning_and_low_vram_offload() -> None:
    recipes = load_all_recipes()
    # Blackwell GPU with driver < 12.8 triggers clear warning
    gpu_bw = GPUInfo(
        name="NVIDIA GeForce RTX 5090",
        vram_total_mb=32768,
        compute_capability="12.0",
        cuda_max_version="12.6",
    )
    prof_bw = SystemProfile(
        os_family="linux",
        ram_total_gb=64.0,
        disk_free_gb=200.0,
        gpus=[gpu_bw],
        cuda_driver_version="12.6",
    )
    plan_bw = resolve_compute_plan(prof_bw)
    assert plan_bw.warning is not None
    assert "12.8+" in plan_bw.warning

    # Tiny 2GB GPU on 6GB-minimum TripoSR auto-switches to CPU/offload args
    gpu_2gb = GPUInfo(
        name="NVIDIA GeForce MX450",
        vram_total_mb=2048,
        compute_capability="7.5",
        cuda_max_version="12.4",
    )
    prof_2gb = SystemProfile(
        os_family="linux",
        ram_total_gb=16.0,
        disk_free_gb=100.0,
        gpus=[gpu_2gb],
        cuda_driver_version="12.4",
    )
    plan_2gb = resolve_compute_plan(prof_2gb)
    rep = evaluate_compatibility(recipes["triposr"], prof_2gb, plan_2gb)
    assert rep.level == "cpu_slow"
    assert "--device" in rep.resolved_args and "cpu" in rep.resolved_args


def test_large_rgba_image_preview_is_fast(tmp_path: Path) -> None:
    img_path = tmp_path / "big_rgba.png"
    img = Image.new("RGBA", (2048, 2048), (100, 180, 250, 128))
    img.save(img_path)
    t0 = time.perf_counter()
    art = render_image_halfblock(img_path, max_width=48, max_height=16)
    elapsed = time.perf_counter() - t0
    assert "▀" in art.plain
    assert elapsed < 0.75, f"Expected fast resize-first RGBA render, took {elapsed:.2f}s"


def test_path_deduplication_and_model_selection_and_quote_strip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    bin_dir = tmp_path / "home" / "bin"
    bin_dir.mkdir(parents=True)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{bin_dir}{os.pathsep}/usr/bin")
    env = build_managed_env()
    entries = env["PATH"].split(os.pathsep)
    assert entries.count(str(bin_dir)) == 1

    assert _clean_path_input('  "C:\\Users\\Demo\\song.mp3"  ') == r"C:\Users\Demo\song.mp3"
    assert _clean_path_input("'/tmp/my photo.png'") == "/tmp/my photo.png"

    recipes = load_all_recipes()
    prof = probe_system()
    plan = resolve_compute_plan(prof, force_cpu=True)
    compat = evaluate_compatibility(recipes["llama-cpp"], prof, plan)
    chosen = select_model_for_space(recipes["llama-cpp"], compat)
    assert chosen is not None and chosen.id == "qwen25-1.5b-q4"


@pytest.mark.asyncio
async def test_process_supervisor_concurrent_start_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    dummy = Recipe(
        id="lock-test",
        name="Lock Test",
        tagline="Test",
        description="Test",
        category="llm",
        launch=LaunchSpec(
            default_mode="webui",
            modes={
                "webui": LaunchModeSpec(
                    kind="webui",
                    label="Run",
                    command=[sys.executable, "-c", "import time; time.sleep(10)"],
                )
            },
        ),
    )
    prof = probe_system()
    plan = resolve_compute_plan(prof, force_cpu=True)
    compat = evaluate_compatibility(dummy, prof, plan)

    sup = ProcessSupervisor()
    mp1, mp2 = await asyncio.gather(
        sup.start(dummy, "webui", compat),
        sup.start(dummy, "webui", compat),
    )
    assert mp1 is mp2
    assert mp1.pid == mp2.pid
    await sup.stop_all()
    assert sup.active_count() == 0
