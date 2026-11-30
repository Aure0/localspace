"""Tests for system probing, CUDA/PyTorch compute plan resolution, and compatibility evaluation."""

from __future__ import annotations

from localspace.recipes.loader import load_all_recipes
from localspace.system.compat import evaluate_compatibility, resolve_compute_plan
from localspace.system.probe import GPUInfo, SystemProfile, probe_system


def _make_profile(
    os_family: str = "linux",
    ram_gb: float = 32.0,
    disk_gb: float = 100.0,
    gpu: GPUInfo | None = None,
    cuda_ver: str | None = None,
) -> SystemProfile:
    return SystemProfile(
        os_family=os_family,  # type: ignore[arg-type]
        os_pretty=f"Mock {os_family}",
        arch="x86_64",
        python_version="3.12.0",
        cpu_model="Mock CPU",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        cpu_avx2=True,
        ram_total_gb=ram_gb,
        ram_available_gb=ram_gb * 0.8,
        disk_total_gb=500.0,
        disk_free_gb=disk_gb,
        gpus=[gpu] if gpu else [],
        cuda_driver_version=cuda_ver,
    )


def test_real_probe_system_returns_valid_profile() -> None:
    profile = probe_system()
    assert profile.os_family in ("linux", "windows", "macos", "other")
    assert profile.cpu_cores_logical >= 1
    assert profile.ram_total_gb > 0
    assert "python" in profile.tools
    assert profile.tools["python"].available


def test_compute_plan_cpu_fallback() -> None:
    prof = _make_profile(ram_gb=16.0, gpu=None)
    plan = resolve_compute_plan(prof)
    assert plan.backend == "cpu"
    assert plan.vram_tier == "cpu"
    assert plan.torch_index_tag == "cpu"
    assert plan.onnxruntime_package == "onnxruntime"


def test_compute_plan_blackwell_rtx5090_selects_cu128_and_ultra() -> None:
    gpu = GPUInfo(
        name="NVIDIA GeForce RTX 5090",
        vram_total_mb=32768,
        vram_free_mb=31000,
        driver_version="570.86",
        compute_capability="12.0",
        cuda_max_version="12.8",
    )
    prof = _make_profile(os_family="windows", ram_gb=64.0, gpu=gpu, cuda_ver="12.8")
    plan = resolve_compute_plan(prof)
    assert plan.backend == "cuda"
    assert plan.vram_tier == "ultra"
    assert plan.torch_index_tag == "cu128"
    assert plan.torch_index_url == "https://download.pytorch.org/whl/cu128"
    assert plan.onnxruntime_package == "onnxruntime-gpu"


def test_compute_plan_legacy_pascal_clamps_to_cu126() -> None:
    gpu = GPUInfo(
        name="NVIDIA GeForce GTX 1080 Ti",
        vram_total_mb=11264,
        vram_free_mb=10500,
        driver_version="565.90",
        compute_capability="6.1",
        cuda_max_version="12.8",
    )
    prof = _make_profile(os_family="linux", ram_gb=32.0, gpu=gpu, cuda_ver="12.8")
    plan = resolve_compute_plan(prof)
    assert plan.backend == "cuda"
    assert plan.torch_index_tag == "cu126"
    assert plan.vram_tier == "high"


def test_compute_plan_midrange_8gb_cuda124() -> None:
    gpu = GPUInfo(
        name="NVIDIA GeForce RTX 4060",
        vram_total_mb=8192,
        vram_free_mb=7800,
        driver_version="550.54",
        compute_capability="8.9",
        cuda_max_version="12.4",
    )
    prof = _make_profile(os_family="windows", ram_gb=16.0, gpu=gpu, cuda_ver="12.4")
    plan = resolve_compute_plan(prof)
    assert plan.backend == "cuda"
    assert plan.torch_index_tag == "cu124"
    assert plan.vram_tier == "medium"


def test_compatibility_across_all_10_recipes() -> None:
    recipes = load_all_recipes()
    assert len(recipes) >= 10

    # CPU-only laptop
    cpu_prof = _make_profile(ram_gb=8.0, gpu=None)
    cpu_plan = resolve_compute_plan(cpu_prof)
    kokoro_cpu = evaluate_compatibility(recipes["kokoro-tts"], cpu_prof, cpu_plan)
    assert kokoro_cpu.level == "runs_great"
    llama_cpu = evaluate_compatibility(recipes["llama-cpp"], cpu_prof, cpu_plan)
    assert llama_cpu.level == "runs_great"
    assert llama_cpu.recommended_model_id == "qwen25-1.5b-q4"
    comfy_cpu = evaluate_compatibility(recipes["comfyui"], cpu_prof, cpu_plan)
    assert comfy_cpu.level == "cpu_slow"
    assert "--cpu" in comfy_cpu.resolved_args

    # 24GB RTX 4090 desktop
    gpu_4090 = GPUInfo(
        name="NVIDIA GeForce RTX 4090",
        vram_total_mb=24576,
        vram_free_mb=24000,
        compute_capability="8.9",
        cuda_max_version="12.8",
    )
    gpu_prof = _make_profile(ram_gb=64.0, gpu=gpu_4090, cuda_ver="12.8")
    gpu_plan = resolve_compute_plan(gpu_prof)
    for rec in recipes.values():
        rep = evaluate_compatibility(rec, gpu_prof, gpu_plan)
        assert rep.level == "runs_great", f"Expected runs_great for {rec.id} on RTX 4090, got {rep.level}"
    llama_gpu = evaluate_compatibility(recipes["llama-cpp"], gpu_prof, gpu_plan)
    assert llama_gpu.recommended_model_id == "qwen25-14b-q4"
    assert "-ngl" in llama_gpu.resolved_args
