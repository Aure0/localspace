"""Lightweight live telemetry sampler for CPU, RAM, and primary NVIDIA GPU metrics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache

import psutil

from localspace.system.probe import _find_nvidia_smi, _run_quick


@dataclass(slots=True)
class TelemetrySample:
    cpu_pct: float = 0.0
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_pct: float = 0.0
    gpu_util_pct: float | None = None
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None
    vram_pct: float | None = None
    gpu_temp_c: int | None = None


@dataclass(slots=True)
class TelemetryHistory:
    max_points: int = 40
    cpu: deque[float] = field(init=False)
    ram: deque[float] = field(init=False)
    gpu: deque[float] = field(init=False)
    vram: deque[float] = field(init=False)
    latest: TelemetrySample = field(default_factory=TelemetrySample)

    def __post_init__(self) -> None:
        self.cpu = deque(maxlen=self.max_points)
        self.ram = deque(maxlen=self.max_points)
        self.gpu = deque(maxlen=self.max_points)
        self.vram = deque(maxlen=self.max_points)

    def record(self, sample: TelemetrySample) -> None:
        self.latest = sample
        self.cpu.append(sample.cpu_pct)
        self.ram.append(sample.ram_pct)
        if sample.gpu_util_pct is not None:
            self.gpu.append(sample.gpu_util_pct)
        if sample.vram_pct is not None:
            self.vram.append(sample.vram_pct)


@lru_cache(maxsize=1)
def _cached_nvidia_smi() -> str | None:
    return _find_nvidia_smi()


def reset_telemetry_cache() -> None:
    """Clear cached nvidia-smi path (useful after hardware re-scan or in tests)."""
    _cached_nvidia_smi.cache_clear()


def sample_telemetry() -> TelemetrySample:
    """Capture a fast non-blocking snapshot of CPU, RAM, and highest-VRAM NVIDIA GPU."""
    cpu_pct = psutil.cpu_percent(interval=None)
    mem = psutil.virtual_memory()
    ram_total = round(mem.total / (1024**3), 2)
    ram_used = round((mem.total - mem.available) / (1024**3), 2)
    ram_pct = round(mem.percent, 1)

    sample = TelemetrySample(
        cpu_pct=round(cpu_pct, 1),
        ram_used_gb=ram_used,
        ram_total_gb=ram_total,
        ram_pct=ram_pct,
    )

    smi = _cached_nvidia_smi()
    if smi:
        rc, out = _run_quick(
            [
                smi,
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=1.5,
        )
        if rc == 0 and out.strip():
            # Select the GPU with highest total VRAM (matching SystemProfile.primary_gpu)
            best: tuple[float, float, float, int] | None = None
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 4:
                    continue
                try:
                    gpu_u = float(parts[0])
                    v_used = float(parts[1]) / 1024.0
                    v_tot = float(parts[2]) / 1024.0
                    temp = int(float(parts[3]))
                    if best is None or v_tot > best[2]:
                        best = (gpu_u, v_used, v_tot, temp)
                except ValueError:
                    continue
            if best is not None:
                gpu_u, v_used, v_tot, temp = best
                sample.gpu_util_pct = round(gpu_u, 1)
                sample.vram_used_gb = round(v_used, 2)
                sample.vram_total_gb = round(v_tot, 2)
                sample.vram_pct = round((v_used / v_tot) * 100.0, 1) if v_tot > 0 else 0.0
                sample.gpu_temp_c = temp

    return sample
