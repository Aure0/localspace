"""Zero-sudo atomic bootstrapping for uv and portable helper binaries (ffmpeg) on Linux & Windows."""

from __future__ import annotations

import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path

from localspace.http import download_resumable
from localspace.paths import ensure_base_dirs, get_bin_dir, is_linux, is_windows
from localspace.system.probe import ToolStatus, detect_tools

LogCallback = Callable[[str], None]


def _log(cb: LogCallback | None, msg: str) -> None:
    if cb:
        cb(msg)


def _download_with_log(url: str, dest: Path, log_cb: LogCallback | None) -> Path:
    last_pct = [-20]

    def on_prog(done: int, total: int) -> None:
        if total > 0:
            pct = int((done / total) * 100)
            if pct >= last_pct[0] + 20:
                last_pct[0] = pct
                _log(log_cb, f"  Downloading... {pct}% ({done / 1e6:.1f} MB)")

    return download_resumable(url, dest, progress_cb=on_prog, timeout=180.0)


def _stream_install_file(src_file, dest: Path, executable: bool = True) -> None:
    """Stream-copy binary to sibling temp file and atomically replace into ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst_fh:
            shutil.copyfileobj(src_file, dst_fh, length=1024 * 256)
        if executable and not is_windows():
            tmp_path.chmod(tmp_path.stat().st_mode | stat.S_IEXEC)
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _extract_selected_binaries(archive: Path, bin_dir: Path, targets: set[str]) -> None:
    """Stream-extract only the target executable names atomically into ``bin_dir``."""
    targets_lower = {t.lower() for t in targets}
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                base = Path(member.filename).name
                if base.lower() in targets_lower:
                    with zf.open(member, "r") as src:
                        _stream_install_file(src, bin_dir / base.lower(), executable=True)
    else:
        with tarfile.open(archive, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = Path(member.name).name
                if base.lower() in targets_lower:
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        with fobj:
                            _stream_install_file(fobj, bin_dir / base, executable=True)


def ensure_uv(log_cb: LogCallback | None = None, _tools: dict[str, ToolStatus] | None = None) -> Path:
    """Ensure ``uv`` is available; auto-install into ~/.localspace/bin if missing."""
    tools = _tools or detect_tools()
    if tools["uv"].available and tools["uv"].path:
        return Path(tools["uv"].path)

    ensure_base_dirs()
    bin_dir = get_bin_dir()
    _log(log_cb, "uv not found on PATH — auto-bootstrapping uv into ~/.localspace/bin ...")

    arch = platform.machine().lower()
    if is_linux():
        target = "aarch64-unknown-linux-gnu" if arch in ("arm64", "aarch64") else "x86_64-unknown-linux-gnu"
        ext = "tar.gz"
        wanted = {"uv", "uvx"}
    elif is_windows():
        target = "aarch64-pc-windows-msvc" if arch in ("arm64", "aarch64") else "x86_64-pc-windows-msvc"
        ext = "zip"
        wanted = {"uv.exe", "uvx.exe"}
    else:
        target = "aarch64-apple-darwin" if arch in ("arm64", "aarch64") else "x86_64-apple-darwin"
        ext = "tar.gz"
        wanted = {"uv", "uvx"}

    url = f"https://github.com/astral-sh/uv/releases/latest/download/uv-{target}.{ext}"
    try:
        with tempfile.TemporaryDirectory(prefix="localspace-uv-") as tmp:
            archive = Path(tmp) / f"uv.{ext}"
            _download_with_log(url, archive, log_cb)
            _extract_selected_binaries(archive, bin_dir, wanted)
        uv_exe = bin_dir / ("uv.exe" if is_windows() else "uv")
        if uv_exe.is_file():
            _log(log_cb, f"Installed managed uv at {uv_exe}")
            return uv_exe
    except Exception as exc:
        _log(log_cb, f"Direct uv binary download failed ({exc}); falling back to pip install uv...")

    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv"], check=True)
    found = shutil.which("uv")
    if found:
        return Path(found)
    raise RuntimeError("Could not install uv automatically. Please install uv from https://docs.astral.sh/uv/.")


def ensure_ffmpeg(log_cb: LogCallback | None = None, _tools: dict[str, ToolStatus] | None = None) -> Path:
    """Ensure ``ffmpeg`` is available; auto-download static portable build if missing."""
    tools = _tools or detect_tools()
    if tools["ffmpeg"].available and tools["ffmpeg"].path:
        return Path(tools["ffmpeg"].path)

    ensure_base_dirs()
    bin_dir = get_bin_dir()
    _log(log_cb, "ffmpeg not found — auto-downloading portable static ffmpeg into ~/.localspace/bin ...")

    arch = platform.machine().lower()
    if is_linux():
        if arch in ("arm64", "aarch64"):
            url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-gpl.tar.xz"
        else:
            url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz"
        ext, wanted, exe_name = "tar.xz", {"ffmpeg", "ffprobe"}, "ffmpeg"
    elif is_windows():
        url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"
        ext, wanted, exe_name = "zip", {"ffmpeg.exe", "ffprobe.exe"}, "ffmpeg.exe"
    else:
        raise RuntimeError("Portable ffmpeg auto-download is supported on Linux and Windows.")

    with tempfile.TemporaryDirectory(prefix="localspace-ffmpeg-") as tmp:
        archive = Path(tmp) / f"ffmpeg.{ext}"
        _download_with_log(url, archive, log_cb)
        _extract_selected_binaries(archive, bin_dir, wanted)

    exe = bin_dir / exe_name
    if exe.is_file():
        _log(log_cb, f"Installed portable ffmpeg at {exe}")
        return exe

    raise RuntimeError(
        "Failed to auto-fetch ffmpeg. Please install ffmpeg manually "
        "(Linux: `sudo apt install ffmpeg`, Windows: `winget install Gyan.FFmpeg`)."
    )


def git_install_hint() -> str:
    if is_windows():
        return "Install Git on Windows via `winget install --id Git.Git -e` or https://git-scm.com/download/win"
    return "Install Git on Linux via `sudo apt install git` (Ubuntu/Debian) or `sudo dnf install git` (Fedora)"


def ensure_system_tools(required: list[str], log_cb: LogCallback | None = None) -> dict[str, ToolStatus]:
    """Verify and auto-bootstrap all required toolchain binaries in a single initial scan."""
    if not required:
        return {}
    tools = detect_tools()
    changed = False
    for tool in required:
        if tool == "uv" and not tools["uv"].available:
            ensure_uv(log_cb, _tools=tools)
            changed = True
        elif tool == "ffmpeg" and not tools["ffmpeg"].available:
            ensure_ffmpeg(log_cb, _tools=tools)
            changed = True
        elif tool == "git" and not tools["git"].available:
            raise RuntimeError(f"Git is required for this Space. {git_install_hint()}")
    return detect_tools() if changed else tools
