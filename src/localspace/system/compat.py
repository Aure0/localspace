"""Hardware-to-backend resolver and recipe compatibility evaluator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from localspace.system.probe import SystemProfile

if TYPE_CHECKING:
    from localspace.recipes.schema import ModelSpec, Recipe

VramTier = Literal["cpu", "low", "medium", "high", "ultra"]
CompatLevel = Literal["runs_great", "tight_fit", "cpu_slow", "unsupported"]

# Ordered highest -> lowest PyTorch CUDA wheel thresholds
_CUDA_WHEEL_TABLE: tuple[tuple[tuple[int, int], str], ...] = (
    ((12, 8), "cu128"),
    ((12, 6), "cu126"),
    ((12, 4), "cu124"),
    ((12, 1), "cu121"),
    ((11, 8), "cu118"),
)

_LEGACY_CUDA_WHEEL_TABLE: tuple[tuple[tuple[int, int], str], ...] = (
    ((12, 6), "cu126"),
    ((12, 4), "cu124"),
    ((12, 1), "cu121"),
    ((11, 8), "cu118"),
)


class ComputePlan(BaseModel):
    """Resolved compute backend & package wheel strategy for this machine."""

    backend: Literal["cuda", "cpu"] = "cpu"
    vram_tier: VramTier = "cpu"
    torch_index_tag: str = "cpu"
    torch_index_url: str = "https://download.pytorch.org/whl/cpu"
    onnxruntime_package: str = "onnxruntime"
    cuda_major_minor: tuple[int, int] | None = None
    gpu_name: str | None = None
    vram_gb: float = 0.0
    reason: str = "No NVIDIA CUDA GPU detected — using CPU backend."
    warning: str | None = None


class CompatibilityReport(BaseModel):
    """Evaluates how well a specific AI Space runs on the detected machine."""

    space_id: str
    level: CompatLevel
    badge_label: str
    badge_icon: str
    backend: Literal["cuda", "cpu"]
    vram_tier: VramTier
    resolved_args: list[str] = Field(default_factory=list)
    recommended_model_id: str | None = None
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _parse_ver(v: str | None) -> tuple[int, int] | None:
    if not v:
        return None
    parts = v.strip().split(".")
    try:
        return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
    except ValueError:
        return None


def _vram_to_tier(vram_gb: float) -> VramTier:
    if vram_gb >= 22.0:
        return "ultra"
    if vram_gb >= 11.0:
        return "high"
    if vram_gb >= 6.0:
        return "medium"
    return "low"


def _select_cuda_tag(cuda_ver: tuple[int, int], legacy_arch: bool) -> str | None:
    table = _LEGACY_CUDA_WHEEL_TABLE if legacy_arch else _CUDA_WHEEL_TABLE
    for min_ver, tag in table:
        if cuda_ver >= min_ver:
            return tag
    return None


def resolve_compute_plan(
    profile: SystemProfile,
    force_cpu: bool = False,
    torch_index_override: str = "auto",
    vram_tier_override: str = "auto",
) -> ComputePlan:
    """Select the exact safest PyTorch CUDA wheel index, ONNX package, and VRAM tier."""
    if torch_index_override == "cpu":
        force_cpu = True

    if force_cpu or not profile.has_cuda or profile.primary_gpu is None:
        tier: VramTier = (
            vram_tier_override  # type: ignore[assignment]
            if vram_tier_override in ("cpu", "low", "medium", "high", "ultra")
            else "cpu"
        )
        return ComputePlan(
            backend="cpu",
            vram_tier=tier,
            torch_index_tag="cpu",
            torch_index_url="https://download.pytorch.org/whl/cpu",
            onnxruntime_package="onnxruntime",
            reason=(
                "CPU mode explicitly requested."
                if force_cpu
                else "No NVIDIA CUDA GPU detected — selecting optimized CPU wheels."
            ),
        )

    gpu = profile.primary_gpu
    cuda_ver = _parse_ver(profile.cuda_driver_version or gpu.cuda_max_version)
    comp_cap = gpu.compute_cap_tuple
    vram = gpu.vram_total_gb
    tier = (
        vram_tier_override  # type: ignore[assignment]
        if vram_tier_override in ("cpu", "low", "medium", "high", "ultra")
        else _vram_to_tier(vram)
    )

    warning: str | None = None
    if torch_index_override != "auto" and torch_index_override.startswith("cu"):
        tag = torch_index_override
        note = f"User Settings pinned PyTorch CUDA index to {tag} for {gpu.name}."
    elif cuda_ver is None:
        tag = "cu126"
        note = "Driver CUDA version unreadable; defaulting to stable cu126."
    else:
        legacy = comp_cap is not None and comp_cap < (7, 5)
        tag_opt = _select_cuda_tag(cuda_ver, legacy_arch=legacy)
        if tag_opt is None:
            return ComputePlan(
                backend="cpu",
                vram_tier="cpu",
                torch_index_tag="cpu",
                torch_index_url="https://download.pytorch.org/whl/cpu",
                onnxruntime_package="onnxruntime",
                gpu_name=gpu.name,
                vram_gb=vram,
                reason=f"NVIDIA driver CUDA {profile.cuda_driver_version} is below 11.8 — falling back to CPU.",
                warning="Update your NVIDIA driver to enable CUDA acceleration.",
            )
        tag = tag_opt
        if legacy:
            note = f"Legacy compute cap {gpu.compute_capability} detected; pinned to {tag} for full kernel support."
        else:
            note = f"Matched NVIDIA {gpu.name} (Driver CUDA {profile.cuda_driver_version}) -> PyTorch {tag}."
            if comp_cap is not None and comp_cap >= (12, 0) and cuda_ver < (12, 8):
                warning = (
                    f"Blackwell GPU ({gpu.name}) works best with CUDA 12.8+ drivers; "
                    f"current driver reports CUDA {profile.cuda_driver_version}."
                )

    return ComputePlan(
        backend="cuda",
        vram_tier=tier,
        torch_index_tag=tag,
        torch_index_url=f"https://download.pytorch.org/whl/{tag}",
        onnxruntime_package="onnxruntime-gpu",
        cuda_major_minor=cuda_ver,
        gpu_name=gpu.name,
        vram_gb=vram,
        reason=note,
        warning=warning,
    )


def resolve_space_compute_plan(
    profile: SystemProfile,
    config: Any,
    space_id: str,
    force_cpu: bool = False,
    profile_name: str | None = None,
) -> ComputePlan:
    """Resolve ComputePlan honoring Global Settings, Per-Space Settings, and active LaunchProfile."""
    eff = config.get_space_settings(space_id).resolve(profile_name=profile_name)
    if eff.backend_override == "cpu":
        effective_cpu = True
    elif eff.backend_override == "cuda":
        effective_cpu = False
    else:
        effective_cpu = force_cpu or config.prefer_cpu
    return resolve_compute_plan(
        profile,
        force_cpu=effective_cpu,
        torch_index_override=config.torch_index_override,
        vram_tier_override=eff.vram_tier_override,
    )


def pick_recommended_model(
    models: list[ModelSpec],
    profile: SystemProfile,
    plan: ComputePlan,
) -> ModelSpec | None:
    """Pick the best default model for the user's hardware tier."""
    if not models:
        return None
    for m in models:
        if plan.vram_tier in m.default_for_tiers:
            return m
    fitting: list[ModelSpec] = []
    for m in models:
        if plan.backend == "cuda":
            if m.min_vram_gb <= plan.vram_gb + 0.5 and m.min_ram_gb <= profile.ram_total_gb + 1.0:
                fitting.append(m)
        elif m.min_ram_gb <= profile.ram_total_gb + 1.0:
            fitting.append(m)
    if fitting:
        return max(fitting, key=lambda x: (x.min_vram_gb, x.size_gb))
    return min(models, key=lambda x: x.size_gb)


def _resolve_tier_args(recipe: Recipe, tier: VramTier, backend: Literal["cuda", "cpu"]) -> list[str]:
    if tier in recipe.launch.tier_args:
        return list(recipe.launch.tier_args[tier])
    if backend == "cuda":
        for fallback in ("medium", "low", "high", "ultra"):
            if fallback in recipe.launch.tier_args:
                return list(recipe.launch.tier_args[fallback])
    return list(recipe.launch.tier_args.get("cpu", []))


def evaluate_compatibility(
    recipe: Recipe,
    profile: SystemProfile,
    plan: ComputePlan,
) -> CompatibilityReport:
    """Compute compatibility tier, badges, warnings, and auto-tuned launch flags."""
    req = recipe.requirements
    reasons: list[str] = []
    warnings: list[str] = []
    if plan.warning:
        warnings.append(plan.warning)

    if profile.os_family not in req.platforms:
        return CompatibilityReport(
            space_id=recipe.id,
            level="unsupported",
            badge_label="Unsupported OS",
            badge_icon="✖",
            backend=plan.backend,
            vram_tier=plan.vram_tier,
            reasons=[f"Recipe supports {', '.join(req.platforms)}; host is {profile.os_family}."],
        )

    if profile.disk_free_gb > 0 and profile.disk_free_gb < req.disk_gb:
        warnings.append(
            f"Low disk space: {profile.disk_free_gb:.1f} GB free, recommended {req.disk_gb:.1f} GB."
        )

    if profile.ram_total_gb < req.min_ram_gb:
        warnings.append(
            f"System RAM ({profile.ram_total_gb:.1f} GB) is below recommended {req.min_ram_gb:.0f} GB."
        )

    tier_args = _resolve_tier_args(recipe, plan.vram_tier, plan.backend)
    rec_model = pick_recommended_model(recipe.models, profile, plan)

    if plan.backend == "cpu":
        if not req.cpu_supported:
            return CompatibilityReport(
                space_id=recipe.id,
                level="unsupported",
                badge_label="Needs CUDA GPU",
                badge_icon="✖",
                backend="cpu",
                vram_tier="cpu",
                resolved_args=tier_args,
                recommended_model_id=rec_model.id if rec_model else None,
                reasons=[f"Requires an NVIDIA CUDA GPU ({req.min_vram_gb:.0f} GB+ VRAM)."],
                warnings=warnings,
            )
        if req.min_vram_gb <= 0.1 or req.cpu_fast:
            level: CompatLevel = "runs_great"
            label = "Runs Great (CPU)"
            icon = "●"
            reasons.append(
                "Optimized for fast CPU execution (no GPU required)."
                if req.min_vram_gb <= 0.1
                else "Runs smoothly on CPU using quantized / ONNX kernels."
            )
        else:
            level = "cpu_slow"
            label = "CPU Mode (Slow)"
            icon = "◐"
            reasons.append(
                f"No CUDA GPU detected — auto-configured for CPU fallback (recommended GPU: {req.recommended_vram_gb:.0f} GB VRAM)."
            )
    else:
        vram = plan.vram_gb
        if vram >= req.recommended_vram_gb:
            level = "runs_great"
            label = "Runs Great"
            icon = "●"
            reasons.append(
                f"{plan.gpu_name} ({vram:.0f} GB VRAM) meets or exceeds {req.recommended_vram_gb:.0f} GB recommendation."
            )
        elif vram >= req.min_vram_gb:
            level = "tight_fit"
            label = "Tight Fit (Auto-Tuned)"
            icon = "▲"
            reasons.append(
                f"{plan.gpu_name} ({vram:.0f} GB VRAM) fits minimum ({req.min_vram_gb:.0f} GB); auto-enabling low-VRAM optimizations."
            )
        elif req.cpu_supported:
            level = "cpu_slow"
            label = "Low VRAM -> Offload"
            icon = "◐"
            # Use low-VRAM or CPU offload flags safely when below minimum VRAM
            tier_args = _resolve_tier_args(recipe, "cpu", "cpu")
            warnings.append(
                f"GPU has {vram:.1f} GB VRAM (min {req.min_vram_gb:.0f} GB); auto-switching to CPU/offload flags."
            )
        else:
            level = "unsupported"
            label = f"Needs {req.min_vram_gb:.0f}GB VRAM"
            icon = "✖"
            reasons.append(
                f"GPU has {vram:.1f} GB VRAM; minimum required is {req.min_vram_gb:.0f} GB."
            )

    return CompatibilityReport(
        space_id=recipe.id,
        level=level,
        badge_label=label,
        badge_icon=icon,
        backend=plan.backend,
        vram_tier=plan.vram_tier,
        resolved_args=tier_args,
        recommended_model_id=rec_model.id if rec_model else None,
        reasons=reasons,
        warnings=warnings,
    )
