"""Automatic bootstrapping for uv and portable helper binaries (ffmpeg) on Linux & Windows."""

from __future__ import annotations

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

import httpx

from localspace.paths import ensure_base_dirs, get_bin_dir, is_linux, is_windows
from localspace.system.probe import ToolStatus, detect_tools

LogCallback = Callable[[str], None]


def _log(cb: LogCallback | None, msg: str) -> None:
    if cb:
        cb(msg)


def _download_file(url: str, dest: Path, log_cb: LogCallback | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", "0"))
        downloaded = 0
        last_pct = -10
        with dest.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                fh.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int((downloaded / total) * 100)
                    if pct >= last_pct + 20:
                        last_pct = pct
                        _log(log_cb, f"  Downloading... {pct}% ({downloaded / 1e6:.1f} MB)")
    return dest


def ensure_uv(log_cb: LogCallback | None = None) -> Path:
    """Ensure ``uv`` is available; auto-install into ~/.localspace/bin if missing."""
    tools = detect_tools()
    if tools["uv"].available and tools["uv"].path:
        return Path(tools["uv"].path)

    ensure_base_dirs()
    bin_dir = get_bin_dir()
    _log(log_cb, "uv not found on PATH — auto-bootstrapping uv into ~/.localspace/bin ...")

    # Strategy 1: Fetch prebuilt standalone uv release from GitHub (fast, zero-sudo)
    arch = platform.machine().lower()
    if is_linux():
        target = "aarch64-unknown-linux-gnu" if arch in ("arm64", "aarch64") else "x86_64-unknown-linux-gnu"
        ext = "tar.gz"
    elif is_windows():
        target = "aarch64-pc-windows-msvc" if arch in ("arm64", "aarch64") else "x86_64-pc-windows-msvc"
        ext = "zip"
    else:
        target = "aarch64-apple-darwin" if arch in ("arm64", "aarch64") else "x86_64-apple-darwin"
        ext = "tar.gz"

    url = f"https://github.com/astral-sh/uv/releases/latest/download/uv-{target}.{ext}"
    try:
        with tempfile.TemporaryDirectory(prefix="localspace-uv-") as tmp:
            archive = Path(tmp) / f"uv.{ext}"
            _download_file(url, archive, log_cb)
            if ext == "zip":
                with zipfile.ZipFile(archive) as zf:
                    for member in zf.namelist():
                        base = Path(member).name
                        if base in ("uv.exe", "uvx.exe"):
                            out_path = bin_dir / base
                            out_path.write_bytes(zf.read(member))
            else:
                with tarfile.open(archive, "r:gz") as tf:
                    for member in tf.getmembers():
                        base = Path(member.name).name
                        if base in ("uv", "uvx") and member.isfile():
                            extracted = tf.extractfile(member)
                            if extracted:
                                out_path = bin_dir / base
                                out_path.write_bytes(extracted.read())
                                out_path.chmod(out_path.stat().st_mode | stat.S_IEXEC)
        uv_exe = bin_dir / ("uv.exe" if is_windows() else "uv")
        if uv_exe.exists():
            _log(log_cb, f"Installed managed uv at {uv_exe}")
            return uv_exe
    except Exception as exc:
        _log(log_cb, f"Direct uv binary download failed ({exc}); falling back to pip install uv...")

    # Strategy 2: Fallback via current Python's pip
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv"], check=True)
    found = shutil.which("uv")
    if found:
        return Path(found)
    raise RuntimeError("Could not install uv automatically. Please install uv from https://docs.astral.sh/uv/.")


def ensure_ffmpeg(log_cb: LogCallback | None = None) -> Path:
    """Ensure ``ffmpeg`` is available; auto-download static portable build if missing."""
    tools = detect_tools()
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
        with tempfile.TemporaryDirectory(prefix="localspace-ffmpeg-") as tmp:
            archive = Path(tmp) / "ffmpeg.tar.xz"
            _download_file(url, archive, log_cb)
            with tarfile.open(archive, "r:xz") as tf:
                for member in tf.getmembers():
                    base = Path(member.name).name
                    if base in ("ffmpeg", "ffprobe") and member.isfile():
                        fobj = tf.extractfile(member)
                        if fobj:
                            out = bin_dir / base
                            out.write_bytes(fobj.read())
                            out.chmod(out.stat().st_mode | stat.S_IEXEC)
        exe = bin_dir / "ffmpeg"
        if exe.exists():
            _log(log_cb, f"Installed portable ffmpeg at {exe}")
            return exe

    elif is_windows():
        url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"
        with tempfile.TemporaryDirectory(prefix="localspace-ffmpeg-") as tmp:
            archive = Path(tmp) / "ffmpeg.zip"
            _download_file(url, archive, log_cb)
            with zipfile.ZipFile(archive) as zf:
                for member in zf.namelist():
                    base = Path(member).name.lower()
                    if base in ("ffmpeg.exe", "ffprobe.exe"):
                        out = bin_dir / base
                        out.write_bytes(zf.read(member))
        exe = bin_dir / "ffmpeg.exe"
        if exe.exists():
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
    """Verify and auto-bootstrap all required toolchain binaries for a recipe."""
    for tool in required:
        if tool == "uv":
            ensure_uv(log_cb)
        elif tool == "ffmpeg":
            ensure_ffmpeg(log_cb)
        elif tool == "git":
            tools = detect_tools()
            if not tools["git"].available:
                raise RuntimeError(f"Git is required for this Space. {git_install_hint()}")
    return detect_tools()
