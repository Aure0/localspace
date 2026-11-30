"""Fast, parallel cross-platform system hardware, GPU, CUDA, and toolchain auto-detection."""

from __future__ import annotations

import csv
import os
import platform
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import psutil
from pydantic import BaseModel, Field

from localspace.paths import get_bin_dir, get_home, is_linux, is_windows

_CUDA_BANNER_RE = re.compile(r"CUDA Version:\s*(\d+\.\d+)")
_COMP_CAP_RE = re.compile(r"^\d+\.\d+$")
_NVCC_REL_RE = re.compile(r"release\s+(\d+\.\d+)")
_PRETTY_NAME_RE = re.compile(r'^PRETTY_NAME="?([^"\n]+)"?', re.MULTILINE)


class GPUInfo(BaseModel):
    """Detected GPU hardware metadata."""

    index: int = 0
    vendor: Literal["nvidia", "amd", "intel", "other"] = "nvidia"
    name: str
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    vram_used_mb: int = 0
    driver_version: str | None = None
    compute_capability: str | None = None
    cuda_max_version: str | None = None
    utilization_pct: int | None = None
    temperature_c: int | None = None

    @property
    def vram_total_gb(self) -> float:
        return round(self.vram_total_mb / 1024.0, 2)

    @property
    def vram_free_gb(self) -> float:
        return round(self.vram_free_mb / 1024.0, 2)

    @property
    def compute_cap_tuple(self) -> tuple[int, int] | None:
        if not self.compute_capability:
            return None
        parts = self.compute_capability.split(".")
        try:
            return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
        except ValueError:
            return None


class ToolStatus(BaseModel):
    """Availability and version info for a system/managed tool."""

    name: str
    available: bool = False
    path: str | None = None
    version: str | None = None
    managed: bool = False


class SystemProfile(BaseModel):
    """Complete snapshot of host OS, CPU, RAM, Disk, GPUs, CUDA, and tools."""

    os_family: Literal["linux", "windows", "macos", "other"] = "linux"
    os_pretty: str = ""
    arch: str = "x86_64"
    python_version: str = ""
    cpu_model: str = "Unknown CPU"
    cpu_cores_physical: int = 1
    cpu_cores_logical: int = 1
    cpu_avx2: bool = False
    cpu_avx512: bool = False
    ram_total_gb: float = 0.0
    ram_available_gb: float = 0.0
    disk_total_gb: float = 0.0
    disk_free_gb: float = 0.0
    gpus: list[GPUInfo] = Field(default_factory=list)
    cuda_driver_version: str | None = None
    cuda_toolkit_version: str | None = None
    tools: dict[str, ToolStatus] = Field(default_factory=dict)

    @property
    def nvidia_gpus(self) -> list[GPUInfo]:
        return [g for g in self.gpus if g.vendor == "nvidia"]

    @property
    def primary_gpu(self) -> GPUInfo | None:
        nvs = self.nvidia_gpus
        if nvs:
            return max(nvs, key=lambda g: g.vram_total_mb)
        return self.gpus[0] if self.gpus else None

    @property
    def has_cuda(self) -> bool:
        return bool(self.nvidia_gpus)

    @property
    def best_vram_gb(self) -> float:
        nvs = self.nvidia_gpus
        if not nvs:
            return 0.0
        return max(g.vram_total_gb for g in nvs)

    @property
    def hardware_headline(self) -> str:
        gpu = self.primary_gpu
        if gpu and gpu.vendor == "nvidia":
            cuda_str = f" · CUDA {self.cuda_driver_version}" if self.cuda_driver_version else ""
            return f"{gpu.name} · {gpu.vram_total_gb:.0f}GB VRAM{cuda_str}"
        if gpu:
            return f"{gpu.name} (CPU Fallback) · {self.ram_total_gb:.0f}GB RAM"
        return f"{self.cpu_cores_logical}c CPU · {self.ram_total_gb:.1f}GB RAM · CPU Mode"


def _run_quick(cmd: list[str], timeout: float = 4.0) -> tuple[int, str]:
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if is_windows() else 0
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            creationflags=creationflags,
        )
        return proc.returncode, (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return -1, ""


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if is_windows():
        candidates = (
            Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
        )
        for c in candidates:
            if c.exists():
                return str(c)
    return None


def _safe_int(val: str) -> int:
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return 0


def _safe_opt_int(val: str) -> int | None:
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return None


def _detect_nvidia_gpus() -> tuple[list[GPUInfo], str | None]:
    smi = _find_nvidia_smi()
    if not smi:
        return [], None

    fields = (
        "index,name,memory.total,memory.free,memory.used,"
        "driver_version,compute_cap,utilization.gpu,temperature.gpu"
    )
    # Run banner check and CSV query concurrently to halve nvidia-smi latency
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_banner = pool.submit(_run_quick, [smi], 4.0)
        f_csv = pool.submit(
            _run_quick, [smi, f"--query-gpu={fields}", "--format=csv,noheader,nounits"], 4.0
        )
        rc_banner, out_banner = f_banner.result()
        rc, out = f_csv.result()

    cuda_ver: str | None = None
    if rc_banner == 0:
        m = _CUDA_BANNER_RE.search(out_banner)
        if m:
            cuda_ver = m.group(1)

    if rc != 0:
        return [], cuda_ver

    gpus: list[GPUInfo] = []
    for row in csv.reader(ln for ln in out.strip().splitlines() if ln.strip()):
        parts = [p.strip() for p in row]
        if len(parts) < 6 or "failed" in parts[0].lower():
            continue
        comp_cap = parts[6] if len(parts) > 6 and _COMP_CAP_RE.match(parts[6]) else None
        gpus.append(
            GPUInfo(
                index=_safe_int(parts[0]),
                vendor="nvidia",
                name=parts[1],
                vram_total_mb=_safe_int(parts[2]),
                vram_free_mb=_safe_int(parts[3]),
                vram_used_mb=_safe_int(parts[4]),
                driver_version=parts[5] if parts[5] not in ("", "[N/A]", "N/A") else None,
                compute_capability=comp_cap,
                cuda_max_version=cuda_ver,
                utilization_pct=_safe_opt_int(parts[7]) if len(parts) > 7 else None,
                temperature_c=_safe_opt_int(parts[8]) if len(parts) > 8 else None,
            )
        )
    return gpus, cuda_ver


def _detect_other_gpus() -> list[GPUInfo]:
    """Detect non-NVIDIA GPUs for informational reporting (AMD / Intel)."""
    gpus: list[GPUInfo] = []
    if is_linux():
        lspci = shutil.which("lspci")
        if lspci:
            rc, out = _run_quick([lspci], timeout=3.0)
            if rc == 0:
                idx = 0
                for line in out.splitlines():
                    low = line.lower()
                    if not any(k in low for k in ("vga compatible", "3d controller", "display controller")):
                        continue
                    if "nvidia" in low:
                        continue
                    desc = line.split(":", 2)[-1].strip()
                    if any(skip in desc.lower() for skip in ("bochs", "cirrus", "virtio", "qxl", "vmware")):
                        continue
                    vendor: Literal["amd", "intel", "other"] = (
                        "amd" if ("amd" in low or "ati" in low or "radeon" in low)
                        else ("intel" if "intel" in low else "other")
                    )
                    gpus.append(GPUInfo(index=idx, vendor=vendor, name=desc))
                    idx += 1
    elif is_windows():
        rc, out = _run_quick(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Csv -NoTypeInformation",
            ],
            timeout=4.0,
        )
        if rc == 0:
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            idx = 0
            for row in csv.reader(lines[1:]):
                if not row or not row[0].strip():
                    continue
                name = row[0].strip()
                low = name.lower()
                if "nvidia" in low or "microsoft basic" in low:
                    continue
                vendor = "amd" if ("amd" in low or "radeon" in low) else ("intel" if "intel" in low else "other")
                vram_mb = int(row[1]) // (1024 * 1024) if len(row) > 1 and row[1].strip().isdigit() else 0
                gpus.append(GPUInfo(index=idx, vendor=vendor, name=name, vram_total_mb=vram_mb))
                idx += 1
    return gpus


def _detect_nvcc_version() -> str | None:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return None
    rc, out = _run_quick([nvcc, "--version"], timeout=3.0)
    if rc == 0:
        m = _NVCC_REL_RE.search(out)
        if m:
            return m.group(1)
    return None


def _detect_cpu_info() -> tuple[str, bool, bool]:
    model = platform.processor() or "Unknown CPU"
    avx2 = False
    avx512 = False

    if is_linux():
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            try:
                got_model = False
                got_flags = False
                with cpuinfo.open("r", encoding="utf-8", errors="ignore") as fh:
                    for line in fh:
                        if not got_model and line.startswith("model name"):
                            _, _, rhs = line.partition(":")
                            if rhs.strip():
                                model = rhs.strip()
                                got_model = True
                        elif not got_flags and line.startswith("flags"):
                            _, _, rhs = line.partition(":")
                            flags = set(rhs.split())
                            avx2 = "avx2" in flags
                            avx512 = any(f.startswith("avx512") for f in flags)
                            got_flags = True
                        if got_model and got_flags:
                            break
            except OSError:
                pass
    elif is_windows():
        try:
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val:
                    model = str(val).strip()
        except Exception:
            pass
        avx2 = platform.machine().lower() in ("amd64", "x86_64")

    model = re.sub(r"\s+", " ", model).strip()
    return model, avx2, avx512


def _detect_os_pretty() -> tuple[Literal["linux", "windows", "macos", "other"], str]:
    if is_linux():
        os_release = Path("/etc/os-release")
        pretty = f"Linux {platform.release()}"
        if os_release.exists():
            try:
                txt = os_release.read_text(encoding="utf-8", errors="ignore")
                m = _PRETTY_NAME_RE.search(txt)
                if m:
                    pretty = m.group(1).strip()
            except OSError:
                pass
        return "linux", pretty
    if is_windows():
        ver = platform.version()
        rel = platform.release()
        try:
            build = int(ver.split(".")[-1])
            if rel == "10" and build >= 22000:
                rel = "11"
        except (ValueError, IndexError):
            pass
        return "windows", f"Windows {rel} ({ver})"
    if sys.platform == "darwin":
        return "macos", f"macOS {platform.mac_ver()[0]}"
    return "other", platform.platform()


def _normalize_arch() -> str:
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if machine in ("aarch64", "arm64"):
        return "arm64"
    return machine


def _find_tool(name: str, version_args: list[str], version_regex: str) -> ToolStatus:
    local_bin = get_bin_dir()
    exe_names = (f"{name}.exe", name) if is_windows() else (name,)
    found_path: str | None = None
    managed = False

    for ename in exe_names:
        candidate = local_bin / ename
        if candidate.is_file():
            found_path = str(candidate)
            managed = True
            break

    if not found_path:
        found_path = shutil.which(name)

    if not found_path:
        return ToolStatus(name=name, available=False)

    rc, out = _run_quick([found_path, *version_args], timeout=3.0)
    ver: str | None = None
    if rc == 0 or out.strip():
        m = re.search(version_regex, out)
        if m:
            ver = m.group(1)
    return ToolStatus(
        name=name,
        available=True,
        path=found_path,
        version=ver,
        managed=managed,
    )


def detect_tools() -> dict[str, ToolStatus]:
    """Detect uv, git, ffmpeg, and Python concurrently."""
    specs = (
        ("uv", ["--version"], r"uv\s+([\d\.]+)"),
        ("git", ["--version"], r"git version\s+([\d\.]+)"),
        ("ffmpeg", ["-version"], r"ffmpeg version\s+([^\s]+)"),
    )
    results: dict[str, ToolStatus] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = {name: pool.submit(_find_tool, name, args, rx) for name, args, rx in specs}
        for name, fut in futs.items():
            results[name] = fut.result()

    results["python"] = ToolStatus(
        name="python",
        available=True,
        path=sys.executable,
        version=platform.python_version(),
        managed=False,
    )
    return results


def _existing_disk_anchor(path: Path) -> Path:
    """Walk up from ``path`` until an existing directory is found for disk_usage()."""
    cur = path
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def probe_system(include_other_gpus: bool = True) -> SystemProfile:
    """Perform a fast, parallel cross-platform hardware & toolchain scan."""
    os_family, os_pretty = _detect_os_pretty()
    arch = _normalize_arch()
    cpu_model, avx2, avx512 = _detect_cpu_info()

    mem = psutil.virtual_memory()
    disk_target = _existing_disk_anchor(get_home())
    try:
        usage = shutil.disk_usage(disk_target)
        disk_total = round(usage.total / (1024**3), 1)
        disk_free = round(usage.free / (1024**3), 1)
    except OSError:
        disk_total, disk_free = 0.0, 0.0

    # Run independent subprocess probes in parallel for fast startup
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_nv = pool.submit(_detect_nvidia_gpus)
        f_nvcc = pool.submit(_detect_nvcc_version)
        f_tools = pool.submit(detect_tools)

        gpus, cuda_driver = f_nv.result()
        if include_other_gpus and not gpus:
            gpus.extend(_detect_other_gpus())
        nvcc_ver = f_nvcc.result()
        tools = f_tools.result()

    return SystemProfile(
        os_family=os_family,
        os_pretty=os_pretty,
        arch=arch,
        python_version=platform.python_version(),
        cpu_model=cpu_model,
        cpu_cores_physical=psutil.cpu_count(logical=False) or 1,
        cpu_cores_logical=psutil.cpu_count(logical=True) or 1,
        cpu_avx2=avx2,
        cpu_avx512=avx512,
        ram_total_gb=round(mem.total / (1024**3), 2),
        ram_available_gb=round(mem.available / (1024**3), 2),
        disk_total_gb=disk_total,
        disk_free_gb=disk_free,
        gpus=gpus,
        cuda_driver_version=cuda_driver,
        cuda_toolkit_version=nvcc_ver,
        tools=tools,
    )
