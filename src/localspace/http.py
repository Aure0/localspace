"""Resilient HTTP client helpers with exponential backoff and atomic resumable downloads."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from localspace import __version__

ProgressHook = Callable[[int, int], None]

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
DEFAULT_USER_AGENT = f"LocalSpace/{__version__}"


def default_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    if extra:
        headers.update(extra)
    return headers


def _configured_http_proxy() -> str | None:
    try:
        from localspace.state import load_config

        return load_config().http_proxy
    except Exception:
        return None


def github_headers() -> dict[str, str]:
    headers = default_headers({"Accept": "application/vnd.github+json"})
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not tok:
        try:
            from localspace.state import load_config

            tok = load_config().github_token
        except Exception:
            tok = None
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def _friendly_http_error(resp: httpx.Response, url: str) -> RuntimeError:
    code = resp.status_code
    if code == 403 and "api.github.com" in url and resp.headers.get("x-ratelimit-remaining") == "0":
        return RuntimeError(
            "GitHub API rate limit exceeded (403). Set GitHub Token in Settings or export GITHUB_TOKEN and retry."
        )
    if code == 401 and "huggingface.co" in url:
        return RuntimeError(
            "HuggingFace authentication required (401). Set HuggingFace Token in Settings or export HF_TOKEN."
        )
    return RuntimeError(f"HTTP {code} fetching {url}")


def get_json_with_retry(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    retries: int = 3,
) -> Any:
    """Fetch JSON with automatic exponential backoff on transient errors."""
    last_exc: Exception | None = None
    hdrs = default_headers(headers)
    proxy = _configured_http_proxy()
    for attempt in range(retries):
        try:
            resp = httpx.get(url, headers=hdrs, follow_redirects=True, timeout=timeout, proxy=proxy)
            if resp.status_code in RETRYABLE_STATUS_CODES and attempt + 1 < retries:
                time.sleep(1.0 * (2**attempt))
                continue
            if resp.status_code >= 400:
                raise _friendly_http_error(resp, url)
            return resp.json()
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.0 * (2**attempt))
                continue
            raise RuntimeError(f"Network error fetching {url}: {exc}") from exc
    raise RuntimeError(f"Failed fetching {url}: {last_exc}")


def get_text_with_retry(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    max_bytes: int = 2 * 1024 * 1024,
    retries: int = 3,
) -> str:
    """Fetch bounded UTF-8 text (e.g. remote YAML recipe) with retries."""
    hdrs = default_headers(headers)
    proxy = _configured_http_proxy()
    for attempt in range(retries):
        try:
            with httpx.stream(
                "GET", url, headers=hdrs, follow_redirects=True, timeout=timeout, proxy=proxy
            ) as resp:
                if resp.status_code in RETRYABLE_STATUS_CODES and attempt + 1 < retries:
                    time.sleep(1.0 * (2**attempt))
                    continue
                if resp.status_code >= 400:
                    raise _friendly_http_error(resp, url)
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > max_bytes:
                        raise RuntimeError(f"Remote file exceeds {max_bytes // (1024 * 1024)} MB safety limit.")
                    chunks.append(chunk)
                return b"".join(chunks).decode("utf-8")
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            if attempt + 1 < retries:
                time.sleep(1.0 * (2**attempt))
                continue
            raise RuntimeError(f"Network error fetching {url}: {exc}") from exc
    raise RuntimeError(f"Failed fetching {url}")


def download_resumable(
    url: str,
    dest: Path,
    headers: dict[str, str] | None = None,
    progress_cb: ProgressHook | None = None,
    timeout: float = 300.0,
    retries: int = 3,
) -> Path:
    """Stream-download a file with HTTP Range resume, retries, and atomic swap."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    base_headers = default_headers(headers)
    proxy = _configured_http_proxy()

    for attempt in range(retries):
        existing = part.stat().st_size if part.exists() else 0
        req_headers = dict(base_headers)
        if existing > 0:
            req_headers["Range"] = f"bytes={existing}-"

        try:
            with httpx.stream(
                "GET", url, headers=req_headers, follow_redirects=True, timeout=timeout, proxy=proxy
            ) as resp:
                if resp.status_code == 416:
                    # Partial file already equals full remote size
                    if existing > 0:
                        os.replace(part, dest)
                        return dest
                    part.unlink(missing_ok=True)
                    continue

                if resp.status_code in RETRYABLE_STATUS_CODES and attempt + 1 < retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                if resp.status_code >= 400:
                    raise _friendly_http_error(resp, url)

                resuming = resp.status_code == 206 and existing > 0
                try:
                    content_len = int(resp.headers.get("content-length", "0"))
                except ValueError:
                    content_len = 0
                total = (existing + content_len) if resuming else content_len
                done = existing if resuming else 0
                mode = "ab" if resuming else "wb"

                with part.open(mode) as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)
                        done += len(chunk)
                        if progress_cb:
                            progress_cb(done, total)

            if not part.exists() or part.stat().st_size == 0:
                raise RuntimeError(f"Downloaded file from {url} is empty.")
            os.replace(part, dest)
            return dest

        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            if attempt + 1 < retries:
                time.sleep(1.5 * (2**attempt))
                continue
            raise RuntimeError(f"Download failed after {retries} attempts ({url}): {exc}") from exc

    raise RuntimeError(f"Download failed for {url}")
