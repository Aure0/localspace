"""Cross-platform standalone Space window launcher (app-mode Chromium/Edge with browser fallback)."""

from __future__ import annotations

import os
import shutil
import subprocess
import webbrowser
from pathlib import Path

from localspace.paths import is_windows


def _find_app_mode_browser() -> Path | None:
    """Locate a Chromium-family browser supporting standalone ``--app=<url>`` windows."""
    if is_windows():
        candidates: list[Path] = []
        for env_var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.environ.get(env_var)
            if not base:
                continue
            root = Path(base)
            candidates.extend(
                [
                    root / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                    root / "Google" / "Chrome" / "Application" / "chrome.exe",
                    root / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
                    root / "Chromium" / "Application" / "chrome.exe",
                ]
            )
        for path in candidates:
            if path.is_file():
                return path
        for name in ("msedge.exe", "chrome.exe", "brave.exe"):
            found = shutil.which(name)
            if found:
                return Path(found)
        return None

    for name in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
        "brave-browser",
    ):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def open_space_window(url: str, *, app_window: bool = True, width: int = 1340, height: int = 900) -> str:
    """Open a running Space URL in a dedicated standalone window (or default browser tab).

    Returns a short description of how the window was opened.
    """
    if os.environ.get("LOCALSPACE_NO_BROWSER") == "1" or "PYTEST_CURRENT_TEST" in os.environ:
        return "suppressed (headless/test)"

    if app_window:
        browser = _find_app_mode_browser()
        if browser is not None:
            cmd = [
                str(browser),
                f"--app={url}",
                "--new-window",
                f"--window-size={width},{height}",
            ]
            kwargs: dict[str, object] = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if is_windows():
                kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                )
            else:
                kwargs["start_new_session"] = True
            try:
                subprocess.Popen(cmd, **kwargs)  # type: ignore[call-overload]
                return f"standalone app window ({browser.name})"
            except Exception:
                pass

    try:
        webbrowser.open(url, new=1)
        return "default browser window"
    except Exception:
        return "manual URL"
