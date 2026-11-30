"""System hardware probing, telemetry, toolchain bootstrapping, and compatibility."""

from localspace.system.compat import (
    CompatibilityReport,
    ComputePlan,
    evaluate_compatibility,
    pick_recommended_model,
    resolve_compute_plan,
)
from localspace.system.probe import GPUInfo, SystemProfile, ToolStatus, detect_tools, probe_system
from localspace.system.telemetry import (
    TelemetryHistory,
    TelemetrySample,
    reset_telemetry_cache,
    sample_telemetry,
)
from localspace.system.toolchain import ensure_ffmpeg, ensure_system_tools, ensure_uv

__all__ = [
    "CompatibilityReport",
    "ComputePlan",
    "GPUInfo",
    "SystemProfile",
    "TelemetryHistory",
    "TelemetrySample",
    "ToolStatus",
    "detect_tools",
    "ensure_ffmpeg",
    "ensure_system_tools",
    "ensure_uv",
    "evaluate_compatibility",
    "pick_recommended_model",
    "probe_system",
    "reset_telemetry_cache",
    "resolve_compute_plan",
    "sample_telemetry",
]
