"""Tests for YAML recipes, patches, requirements filtering, GitHub release selection, process & media."""

from __future__ import annotations

import asyncio
import math
import struct
import sys
import wave
from pathlib import Path

import pytest
from PIL import Image

from localspace.engine.installer import (
    apply_patches,
    filter_requirements_file,
    select_github_release_assets,
)
from localspace.engine.media import render_image_halfblock, render_wav_waveform
from localspace.engine.process import ProcessSupervisor, find_free_port, resolve_launch_command
from localspace.recipes.loader import (
    import_recipe,
    load_all_recipes,
    load_recipe_file,
    scaffold_recipe,
)
from localspace.recipes.schema import LaunchModeSpec, LaunchSpec, PatchRule, Recipe
from localspace.system.compat import ComputePlan, evaluate_compatibility, resolve_compute_plan
from localspace.system.probe import probe_system


def test_all_10_builtin_recipes_load_cleanly() -> None:
    recipes = load_all_recipes()
    expected_ids = {
        "llama-cpp",
        "comfyui",
        "fooocus",
        "faster-whisper",
        "kokoro-tts",
        "ace-step",
        "demucs",
        "liveportrait",
        "upscale-cutout",
        "triposr",
    }
    assert expected_ids.issubset(set(recipes.keys()))
    for sid in expected_ids:
        rec = recipes[sid]
        assert rec.launch.default_mode in rec.launch.modes
        assert rec.name and rec.tagline and rec.description


def test_scaffold_validate_and_import_custom_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    out = scaffold_recipe("my-cool-ai", dest_dir=tmp_path)
    assert out.exists()
    rec = load_recipe_file(out)
    assert rec.id == "my-cool-ai"

    imported, dest = import_recipe(str(out))
    assert imported.id == "my-cool-ai"
    assert dest.exists()
    all_recs = load_all_recipes()
    assert "my-cool-ai" in all_recs
    assert all_recs["my-cool-ai"].is_custom is True


def test_filter_requirements_strips_torch_and_git_packages(tmp_path: Path) -> None:
    base = tmp_path / "requirements_base.txt"
    base.write_text("numpy==1.26.4\ntorch==2.1.0\ntorchvision>=0.16\n", encoding="utf-8")
    main_req = tmp_path / "requirements.txt"
    main_req.write_text(
        "-r requirements_base.txt\n"
        "--extra-index-url https://download.pytorch.org/whl/cu118\n"
        "git+https://github.com/tatsy/torchmcubes.git\n"
        "onnxruntime-gpu==1.18.0\n"
        "trimesh==4.0.5\n",
        encoding="utf-8",
    )
    filtered = tmp_path / "filtered.txt"
    filter_requirements_file(
        main_req,
        filtered,
        skip_packages=["torch", "torchvision", "torchmcubes", "onnxruntime-gpu"],
    )
    text = filtered.read_text(encoding="utf-8")
    assert "numpy==1.26.4" in text
    assert "trimesh==4.0.5" in text
    assert "\ntorch==2.1.0" not in text
    assert "\ngit+https://github.com/tatsy/torchmcubes.git" not in text
    assert "\nonnxruntime-gpu==1.18.0" not in text


def test_apply_patches_triposr_shim(tmp_path: Path) -> None:
    recipes = load_all_recipes()
    triposr = recipes["triposr"]
    logs: list[str] = []
    apply_patches(tmp_path, triposr.install.patches, backend="cpu", log=logs.append)
    shim = tmp_path / "torchmcubes.py"
    assert shim.exists()
    assert "def marching_cubes" in shim.read_text(encoding="utf-8")

    # Also test text/regex replacement patches
    sample = tmp_path / "mod.py"
    sample.write_text("from torchvision.transforms.functional_tensor import rgb_to_grayscale\n", encoding="utf-8")
    apply_patches(
        tmp_path,
        [
            PatchRule(
                kind="replace_text",
                target="mod.py",
                pattern="functional_tensor",
                replacement="functional",
            )
        ],
        backend="cpu",
        log=logs.append,
    )
    assert "transforms.functional import" in sample.read_text(encoding="utf-8")


def test_github_release_asset_selection_linux_and_windows() -> None:
    sample_names = [
        "cudart-llama-b12868-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "cudart-llama-b12868-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-bin-win-cuda-13.5-x64.zip",
        "llama-b12868-bin-ubuntu-x64.tar.gz",
        "llama-b12868-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "llama-b12868-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "llama-b12868-bin-win-cpu-x64.zip",
        "llama-b12868-bin-win-cuda-12.4-x64.zip",
        "llama-b12868-bin-win-cuda-13.5-x64.zip",
    ]
    assets = [{"name": n, "browser_download_url": f"https://example.com/{n}"} for n in sample_names]

    # Linux CPU
    cpu_plan = ComputePlan(backend="cpu")
    main, comp = select_github_release_assets(assets, "linux", "x86_64", cpu_plan)
    assert main["name"] == "llama-b12868-bin-ubuntu-x64.tar.gz"
    assert comp is None

    # Linux CUDA 12.8 -> matches cuda-12.8 + cudart-12.8 (not 13.5!)
    cu128 = ComputePlan(backend="cuda", cuda_major_minor=(12, 8))
    main, comp = select_github_release_assets(assets, "linux", "x86_64", cu128)
    assert main["name"] == "llama-b12868-bin-ubuntu-cuda-12.8-x64.tar.gz"
    assert comp is not None and comp["name"] == "cudart-llama-b12868-bin-ubuntu-cuda-12.8-x64.tar.gz"

    # Windows CUDA 12.6 -> clamps cleanly to cuda-12.4 + cudart-12.4
    cu126 = ComputePlan(backend="cuda", cuda_major_minor=(12, 6))
    main, comp = select_github_release_assets(assets, "windows", "x86_64", cu126)
    assert main["name"] == "llama-b12868-bin-win-cuda-12.4-x64.zip"
    assert comp is not None and comp["name"] == "cudart-llama-bin-win-cuda-12.4-x64.zip"

    # Windows CPU
    main, comp = select_github_release_assets(assets, "windows", "x86_64", cpu_plan)
    assert main["name"] == "llama-b12868-bin-win-cpu-x64.zip"
    assert comp is None


def test_resolve_launch_command_and_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    recipes = load_all_recipes()
    whisper = recipes["faster-whisper"]
    prof = probe_system()
    plan = resolve_compute_plan(prof, force_cpu=True)
    compat = evaluate_compatibility(whisper, prof, plan)
    mode = whisper.launch.modes["terminal"]

    cmd, _cwd, env = resolve_launch_command(
        recipe=whisper,
        mode=mode,
        compat=compat,
        input_values={
            "input_file": "/tmp/sample.wav",
            "model": "small",
            "language": "en",
            "format": "srt",
            "vad_filter": True,
        },
    )
    assert "--device" in cmd and "cpu" in cmd
    assert "--input" in cmd and "/tmp/sample.wav" in cmd
    assert "--vad" in cmd
    assert env["PYTHONUNBUFFERED"] == "1"


def test_media_image_and_waveform_preview(tmp_path: Path) -> None:
    # Create a tiny RGBA gradient image
    img_path = tmp_path / "sample.png"
    img = Image.new("RGBA", (32, 32), (122, 162, 247, 200))
    img.save(img_path)
    art = render_image_halfblock(img_path, max_width=16, max_height=8)
    assert "▀" in art.plain

    # Create a short 16-bit mono WAV sine wave
    wav_path = tmp_path / "tone.wav"
    sr = 16000
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = [int(16000 * math.sin(2 * math.pi * 440 * i / sr)) for i in range(sr // 2)]
        wf.writeframes(struct.pack(f"<{len(frames)}h", *frames))
    wf_str = render_wav_waveform(wav_path, width=32)
    assert "Duration: 0.50s" in wf_str
    assert "16 kHz" in wf_str


@pytest.mark.asyncio
async def test_process_supervisor_start_stream_and_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALSPACE_HOME", str(tmp_path / "home"))
    port = find_free_port(18900)
    assert port >= 18900

    dummy = Recipe(
        id="dummy-echo",
        name="Dummy Echo",
        tagline="Test process",
        description="Test",
        category="llm",
        launch=LaunchSpec(
            default_mode="webui",
            modes={
                "webui": LaunchModeSpec(
                    kind="webui",
                    label="Run",
                    command=[
                        sys.executable,
                        "-c",
                        "import time; print('READY_NOW', flush=True); time.sleep(10)",
                    ],
                    ready_pattern="READY_NOW",
                )
            },
        ),
    )
    prof = probe_system()
    plan = resolve_compute_plan(prof, force_cpu=True)
    compat = evaluate_compatibility(dummy, prof, plan)

    sup = ProcessSupervisor()
    seen: list[str] = []
    sup.add_listener(lambda _sid, line: seen.append(line))
    mp = await sup.start(dummy, "webui", compat)
    # Wait briefly for READY_NOW
    for _ in range(30):
        if mp.status == "running":
            break
        await asyncio.sleep(0.1)
    assert mp.status == "running"
    assert any("READY_NOW" in ln for ln in seen)
    assert sup.active_count() == 1

    await sup.stop("dummy-echo")
    assert sup.active_count() == 0
