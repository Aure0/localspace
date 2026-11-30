"""Lightweight live telemetry sampler for CPU, RAM, and NVIDIA GPU metrics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import psutil

from localspace.system.probe import _find_nvidia_smi, _run_quick


@dataclass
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


@dataclass
class TelemetryHistory:
    max_points: int = 40
    cpu: deque[float] = field(default_factory=lambda: deque(maxlen=40))
    ram: deque[float] = field(default_factory=lambda: deque(maxlen=40))
    gpu: deque[float] = field(default_factory=lambda: deque(maxlen=40))
    vram: deque[float] = field(default_factory=lambda: deque(maxlen=40))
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


_CACHED_SMI: str | None | bool = False


def sample_telemetry() -> TelemetrySample:
    """Capture a fast non-blocking snapshot of CPU, RAM, and primary NVIDIA GPU."""
    global _CACHED_SMI
    if _CACHED_SMI is False:
        _CACHED_SMI = _find_nvidia_smi()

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

    if isinstance(_CACHED_SMI, str):
        rc, out = _run_quick(
            [
                _CACHED_SMI,
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=1.5,
        )
        if rc == 0 and out.strip():
            first = out.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 4:
                try:
                    gpu_u = float(parts[0])
                    v_used = float(parts[1]) / 1024.0
                    v_tot = float(parts[2]) / 1024.0
                    temp = int(float(parts[3]))
                    sample.gpu_util_pct = round(gpu_u, 1)
                    sample.vram_used_gb = round(v_used, 2)
                    sample.vram_total_gb = round(v_tot, 2)
                    sample.vram_pct = round((v_used / v_tot) * 100.0, 1) if v_tot > 0 else 0.0
                    sample.gpu_temp_c = temp
                except ValueError:
                    pass

    return sample
