"""Zero-error atomic Space installer powered by uv, hardware-locked wheels, and auto-patches."""

from __future__ import annotations

import codecs
import contextlib
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import psutil

from localspace.http import download_resumable, get_json_with_retry, github_headers
from localspace.paths import (
    atomic_write_text,
    build_managed_env,
    ensure_base_dirs,
    get_logs_dir,
    get_models_dir,
    get_space_bin_dir,
    get_space_dir,
    get_space_repo_dir,
    get_space_runners_dir,
    get_space_venv_dir,
    get_venv_python,
    is_linux,
    is_windows,
    safe_subpath,
)
from localspace.recipes.schema import GitHubReleaseSpec, PatchRule, Recipe
from localspace.state import SpaceInstallState, load_space_state, save_space_state
from localspace.system.compat import ComputePlan
from localspace.system.probe import SystemProfile
from localspace.system.toolchain import ensure_system_tools, ensure_uv

LogCallback = Callable[[str], None]
ProgressCallback = Callable[[int, int, str], None]
StatusCallback = Callable[[str], None]

_PEP503_RE = re.compile(r"[-_.]+")
_GIT_PKG_RE = re.compile(r"/([^/]+?)(?:\.git)?(?:@.*)?$")
_PKG_NAME_RE = re.compile(r"^([A-Za-z0-9_.-]+)")
_CUDA_ASSET_RE = re.compile(r"cuda-(\d+)\.(\d+)")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_UV_DL_RE = re.compile(r"(?:Downloading|Fetching)\s+([^\s(]+(?:\s*\([^)]+\))?)", re.IGNORECASE)


def _format_bytes(n: float) -> str:
    if n >= 1024**3:
        return f"{n / (1024**3):.2f} GB"
    if n >= 1024**2:
        return f"{n / (1024**2):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n:.0f} B"


def _format_eta(seconds: float) -> str:
    if seconds <= 0 or seconds > 86400:
        return "--:--"
    mm, ss = divmod(int(seconds), 60)
    if mm >= 60:
        hh, mm = divmod(mm, 60)
        return f"{hh}:{mm:02d}:{ss:02d}"
    return f"{mm:02d}:{ss:02d}"


class InstallError(RuntimeError):
    """Raised when a Space installation step fails cleanly with context."""


def _normalize_pkg(name: str) -> str:
    return _PEP503_RE.sub("-", name).lower()


def _parse_req_pkg_name(line: str) -> str | None:
    stripped = line.split("#", 1)[0].strip()
    if not stripped or stripped.startswith("-"):
        return None
    if "git+" in stripped:
        m = _GIT_PKG_RE.search(stripped)
        if m:
            return _normalize_pkg(m.group(1))
    # Handle "pkg @ https://...", "pkg[extra]>=1.0", "pkg==1.0; sys_platform=='win32'"
    m = _PKG_NAME_RE.match(stripped)
    if m:
        return _normalize_pkg(m.group(1))
    return None


def filter_requirements_file(src: Path, dest: Path, skip_packages: list[str]) -> Path:
    """Copy requirements file while stripping skipped packages (recursively for -r)."""
    skip_norm = {_normalize_pkg(p) for p in skip_packages}
    out_lines: list[str] = []

    def _process(file_path: Path, seen: set[Path]) -> None:
        resolved = file_path.resolve()
        if resolved in seen or not resolved.exists():
            return
        seen.add(resolved)
        for raw in resolved.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.split("#", 1)[0].strip()
            if s.startswith(("-r ", "--requirement ")):
                rel = s.split(None, 1)[1].strip()
                _process(file_path.parent / rel, seen)
                continue
            if s.startswith(("--index-url", "--extra-index-url")) and "pytorch.org" in s:
                out_lines.append(f"# [localspace stripped hardcoded torch index] {raw}")
                continue
            pkg_name = _parse_req_pkg_name(s)
            if pkg_name and pkg_name in skip_norm:
                out_lines.append(f"# [localspace managed] {raw}")
                continue
            if "git+" in s.lower() and any(sp in _normalize_pkg(s) for sp in skip_norm):
                out_lines.append(f"# [localspace managed] {raw}")
                continue
            out_lines.append(raw)

    _process(src, set())
    atomic_write_text(dest, "\n".join(out_lines) + "\n")
    return dest


def apply_patches(
    repo_dir: Path,
    patches: list[PatchRule],
    backend: str,
    log: Callable[[str], None],
) -> None:
    """Apply declarative zero-error repository patches safely within ``repo_dir``."""
    for rule in patches:
        if rule.only_if_backend and rule.only_if_backend != backend:
            continue
        target = safe_subpath(repo_dir, rule.target)
        if rule.description:
            log(f"  Applying patch: {rule.description}")
        if rule.kind == "write_file":
            atomic_write_text(target, rule.content or "")
        elif rule.kind == "replace_text":
            if target.exists() and rule.pattern:
                txt = target.read_text(encoding="utf-8", errors="ignore")
                if rule.pattern in txt:
                    atomic_write_text(target, txt.replace(rule.pattern, rule.replacement))
        elif rule.kind == "regex_replace":
            if target.exists() and rule.pattern:
                txt = target.read_text(encoding="utf-8", errors="ignore")
                new_txt = re.sub(rule.pattern, rule.replacement, txt, flags=re.MULTILINE)
                atomic_write_text(target, new_txt)
        elif rule.kind == "strip_requirement" and target.exists() and rule.pattern:
            filter_requirements_file(target, target, [rule.pattern])


_UV_NOISE_PREFIXES = (
    "DEBUG Unnecessary package:",
    "DEBUG Found workspace root:",
    "DEBUG Adding root workspace member:",
    "DEBUG Skipping `pyproject.toml`",
    "DEBUG Searching for user configuration",
    "DEBUG Tried ",
    "DEBUG Checking cache for",
    "DEBUG Found stale response",
    "DEBUG Found not-modified response",
    "DEBUG Found fresh response",
    "DEBUG Sending revalidation request",
    "DEBUG Sending fresh GET request",
    "DEBUG No cache entry for:",
    "DEBUG Adding transitive dependency",
    "DEBUG Searching for a compatible version",
    "DEBUG Recording",
)


def _net_bytes_recv() -> int:
    try:
        c = psutil.net_io_counters()
        return int(c.bytes_recv) if c else 0
    except Exception:
        return 0


def _run_stream(
    cmd: list[str],
    cwd: Path | None,
    env: dict[str, str],
    log: Callable[[str], None],
    *,
    raw_log_fh=None,
    filter_uv_noise: bool = False,
    quiet_cmd: bool = False,
    status_cb: StatusCallback | None = None,
) -> int:
    if not quiet_cmd:
        log(f"$ {' '.join(cmd)}")
    run_env = dict(env)
    run_env.setdefault("PYTHONUNBUFFERED", "1")
    run_env.setdefault("PYTHONIOENCODING", "utf-8")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if is_windows() else 0
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=creationflags,
    )
    assert proc.stdout is not None

    state_lock = threading.Lock()
    stop_heartbeat = threading.Event()
    last_output_t = [time.monotonic()]
    active_pkg = [""]
    cmd_start_t = time.monotonic()
    start_net = _net_bytes_recv()

    def _heartbeat() -> None:
        prev_net = start_net
        prev_t = time.monotonic()
        while not stop_heartbeat.wait(2.5):
            now = time.monotonic()
            with state_lock:
                idle = now - last_output_t[0]
                pkg = active_pkg[0]
            if idle < 2.2:
                prev_net = _net_bytes_recv()
                prev_t = now
                continue
            cur_net = _net_bytes_recv()
            dt = max(0.2, now - prev_t)
            rate = max(0.0, (cur_net - prev_net) / dt)
            total_rx = max(0, cur_net - start_net)
            elapsed = int(now - cmd_start_t)
            mm, ss = divmod(elapsed, 60)
            prev_net = cur_net
            prev_t = now

            label = f"Downloading {pkg}" if pkg else "Working / downloading packages"
            if rate > 50_000 or total_rx > 1_000_000:
                hb = f"⬇ {label}… {_format_bytes(total_rx)} received · {_format_bytes(rate)}/s · {mm:02d}:{ss:02d}"
            else:
                hb = f"⏳ {label}… still active ({mm:02d}:{ss:02d} elapsed)"
            if status_cb:
                with contextlib.suppress(Exception):
                    status_cb(hb)
            log(f"  {hb}")

    hb_thread: threading.Thread | None = None
    if not quiet_cmd:
        hb_thread = threading.Thread(target=_heartbeat, daemon=True)
        hb_thread.start()

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf = ""
    last_cr_emit = 0.0
    last_cr_text = ""

    def _emit_line(line_clean: str, is_cr: bool) -> None:
        nonlocal last_cr_emit, last_cr_text
        if not line_clean:
            return
        now = time.monotonic()
        with state_lock:
            last_output_t[0] = now
            m_dl = _UV_DL_RE.search(line_clean)
            if m_dl:
                active_pkg[0] = m_dl.group(1)
            elif line_clean.startswith(("Installed ", "Prepared ", "Audited ", "Resolved ")):
                active_pkg[0] = ""

        if filter_uv_noise and line_clean.startswith(_UV_NOISE_PREFIXES):
            if raw_log_fh is not None:
                raw_log_fh.write(f"  {line_clean}\n")
                raw_log_fh.flush()
            return

        if is_cr:
            is_final = "100%" in line_clean
            if line_clean == last_cr_text or (not is_final and (now - last_cr_emit) < 0.45):
                return
            last_cr_emit = now
            last_cr_text = line_clean
        else:
            last_cr_text = ""

        if status_cb and (is_cr or "%" in line_clean or line_clean.startswith(("Downloading ", "Prepared ", "Installed "))):
            with contextlib.suppress(Exception):
                status_cb(line_clean[:120])
        log(f"  {line_clean}")

    try:
        fd = proc.stdout.fileno()
        while True:
            try:
                raw = os.read(fd, 4096)
            except OSError:
                break
            if not raw:
                break
            buf += decoder.decode(raw, final=False).replace("\r\n", "\n")
            while True:
                nl = buf.find("\n")
                cr = buf.find("\r")
                if nl == -1 and cr == -1:
                    if len(buf) > 4096:
                        _emit_line(_ANSI_RE.sub("", buf).strip(), False)
                        buf = ""
                    break
                if nl != -1 and (cr == -1 or nl < cr):
                    seg = _ANSI_RE.sub("", buf[:nl]).strip()
                    buf = buf[nl + 1 :]
                    _emit_line(seg, False)
                else:
                    seg = _ANSI_RE.sub("", buf[:cr]).strip()
                    buf = buf[cr + 1 :]
                    _emit_line(seg, True)
        tail = _ANSI_RE.sub("", buf + decoder.decode(b"", final=True)).strip()
        if tail:
            _emit_line(tail, False)
    finally:
        stop_heartbeat.set()
        if hb_thread is not None:
            hb_thread.join(timeout=0.5)
        with contextlib.suppress(Exception):
            proc.stdout.close()

    rc = proc.wait()
    if not quiet_cmd:
        log(f"  [exit code {rc}]")
    return rc


def select_github_release_assets(
    assets: list[dict],
    os_family: str,
    arch: str,
    plan: ComputePlan,
    spec: GitHubReleaseSpec | None = None,
) -> tuple[dict, dict | None]:
    """Select the best main binary archive/executable + optional CUDA runtime archive."""
    names_map = {a["name"]: a for a in assets if "name" in a and "browser_download_url" in a}

    # 0. Explicit per-platform asset_patterns declared in recipe (e.g., LostRuins/koboldcpp)
    if spec and spec.asset_patterns:
        pattern_keys = (
            [f"{os_family}_{plan.backend}_{arch}", f"{os_family}_{plan.backend}", f"{os_family}_cpu", os_family]
            if plan.backend == "cuda"
            else [f"{os_family}_cpu_{arch}", f"{os_family}_cpu", os_family]
        )
        for pkey in pattern_keys:
            pat = spec.asset_patterns.get(pkey)
            if not pat:
                continue
            rx = re.compile(pat, re.IGNORECASE)
            matched = [asset for name, asset in names_map.items() if rx.fullmatch(name)]
            if matched:
                return matched[0], None

    arch_tokens = ("arm64", "aarch64") if arch == "arm64" else ("x64", "x86_64", "amd64")

    def _matches_os_arch(name: str) -> bool:
        low = name.lower()
        if not low.endswith((".tar.gz", ".zip")):
            return False
        if os_family == "windows":
            if "-win-" not in low:
                return False
        elif os_family == "linux":
            if not any(tok in low for tok in ("-ubuntu-", "-linux-")):
                return False
            if "s390x" in low or "snapdragon" in low:
                return False
        else:
            return False
        return any(tok in low for tok in arch_tokens)

    # 1. Match highest CUDA build <= driver CUDA version
    if plan.backend == "cuda" and plan.cuda_major_minor:
        cuda_candidates: list[tuple[tuple[int, int], dict]] = []
        for name, asset in names_map.items():
            low = name.lower()
            if low.startswith("cudart-") or not _matches_os_arch(name):
                continue
            m = _CUDA_ASSET_RE.search(low)
            if m:
                ver = (int(m.group(1)), int(m.group(2)))
                if ver <= plan.cuda_major_minor:
                    cuda_candidates.append((ver, asset))
        if cuda_candidates:
            cuda_candidates.sort(key=lambda item: item[0], reverse=True)
            best_ver, main_asset = cuda_candidates[0]
            ver_str = f"cuda-{best_ver[0]}.{best_ver[1]}"
            companion = next(
                (
                    asset
                    for name, asset in names_map.items()
                    if name.lower().startswith("cudart-")
                    and ver_str in name.lower()
                    and _matches_os_arch(name)
                ),
                None,
            )
            return main_asset, companion

    # 2. CPU fallback build
    cpu_candidates = [
        asset
        for name, asset in names_map.items()
        if not name.lower().startswith("cudart-")
        and _matches_os_arch(name)
        and not any(
            accel in name.lower()
            for accel in ("cuda", "rocm", "vulkan", "sycl", "openvino", "opencl", "zdnn")
        )
    ]
    if cpu_candidates:
        cpu_candidates.sort(key=lambda a: (len(a["name"]), a["name"]))
        return cpu_candidates[0], None

    raise InstallError(
        f"No compatible release binary found for {os_family}/{arch} ({plan.backend})."
    )


def _extract_archive_flat(archive: Path, dest_dir: Path) -> None:
    """Stream-extract executables and shared libraries safely into ``dest_dir`` (low RAM, zip-slip safe)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                fname = Path(member.filename).name
                if not fname or fname in (".", ".."):
                    continue
                out = dest_dir / fname
                with zf.open(member, "r") as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 256)
    else:
        with tarfile.open(archive, "r:*") as tf:
            for member in tf.getmembers():
                if not (member.isfile() or member.issym()):
                    continue
                fname = Path(member.name).name
                if not fname or fname in (".", ".."):
                    continue
                out = dest_dir / fname
                if member.issym():
                    if is_windows():
                        continue
                    # Sanitize symlink target to basename within dest_dir (blocks traversal escapes)
                    link_target = Path(member.linkname).name
                    if not link_target or link_target in (".", "..") or link_target == fname:
                        continue
                    if out.exists() or out.is_symlink():
                        out.unlink()
                    os.symlink(link_target, out)
                else:
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        with fobj, out.open("wb") as dst:
                            shutil.copyfileobj(fobj, dst, length=1024 * 256)
                        if member.mode & 0o111 and not is_windows():
                            out.chmod(out.stat().st_mode | stat.S_IEXEC)


def _download_with_log(
    url: str,
    dest: Path,
    log: Callable[[str], None],
    status_cb: StatusCallback | None = None,
) -> None:
    log(f"Downloading {dest.name} ...")
    t0 = time.monotonic()
    last_log_t = [0.0]
    last_log_pct = [-10]
    last_status_t = [0.0]

    def on_prog(done: int, total: int) -> None:
        now = time.monotonic()
        elapsed = max(0.05, now - t0)
        speed = done / elapsed
        if total > 0:
            pct = min(100, int((done / total) * 100))
            eta = _format_eta((total - done) / max(1.0, speed))
            msg = (
                f"⬇ {dest.name}: {pct}% · {_format_bytes(done)} / {_format_bytes(total)} "
                f"· {_format_bytes(speed)}/s · ETA {eta}"
            )
            if status_cb and (pct == 100 or (now - last_status_t[0]) >= 0.25):
                last_status_t[0] = now
                with contextlib.suppress(Exception):
                    status_cb(msg)
            if pct >= last_log_pct[0] + 5 or (now - last_log_t[0]) >= 2.5 or pct == 100:
                last_log_pct[0] = pct
                last_log_t[0] = now
                log(f"  {msg}")
        elif (now - last_log_t[0]) >= 2.0:
            last_log_t[0] = now
            msg = f"⬇ {dest.name}: {_format_bytes(done)} · {_format_bytes(speed)}/s"
            if status_cb:
                with contextlib.suppress(Exception):
                    status_cb(msg)
            log(f"  {msg}")

    download_resumable(url, dest, headers=github_headers(), progress_cb=on_prog, timeout=300.0)


def _install_github_release(
    recipe: Recipe,
    profile: SystemProfile,
    plan: ComputePlan,
    log: Callable[[str], None],
    progress: ProgressCallback | None,
    status_cb: StatusCallback | None = None,
) -> Path:
    spec: GitHubReleaseSpec | None = recipe.install.github_release
    if spec is None:
        raise InstallError("Recipe strategy is github_release but github_release spec is missing.")

    if progress:
        progress(1, 4, f"Querying {spec.repo} releases")
    releases = get_json_with_retry(
        f"https://api.github.com/repos/{spec.repo}/releases?per_page=10",
        headers=github_headers(),
        timeout=30.0,
    )

    chosen_release = next(
        (
            rel
            for rel in releases
            if re.match(spec.release_tag_regex, rel.get("tag_name", "")) and rel.get("assets")
        ),
        None,
    )
    if not chosen_release:
        raise InstallError(f"Could not find a matching release for {spec.repo}.")

    tag = chosen_release["tag_name"]
    log(f"Selected upstream release {spec.repo} @ {tag}")
    main_asset, companion_asset = select_github_release_assets(
        chosen_release["assets"], profile.os_family, profile.arch, plan, spec=spec
    )
    log(f"Matched release asset: {main_asset['name']}")
    if companion_asset:
        log(f"Matched CUDA runtime archive: {companion_asset['name']}")

    bin_dir = get_space_bin_dir(recipe.id)
    staging_dir = bin_dir.parent / ".bin-staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    exe_name = f"{spec.binary_name}.exe" if is_windows() else spec.binary_name
    try:
        if progress:
            progress(2, 4, f"Downloading {main_asset['name']}")
        with tempfile.TemporaryDirectory(prefix=f"localspace-{recipe.id}-") as tmp:
            tmp_path = Path(tmp)
            main_file = tmp_path / main_asset["name"]
            _download_with_log(
                main_asset["browser_download_url"], main_file, log, status_cb=status_cb
            )
            is_archive = main_file.name.lower().endswith((".tar.gz", ".tgz", ".zip"))
            if spec.single_binary or not is_archive:
                staged_binary = staging_dir / exe_name
                shutil.copy2(main_file, staged_binary)
                if not is_windows():
                    staged_binary.chmod(staged_binary.stat().st_mode | stat.S_IEXEC)
            else:
                _extract_archive_flat(main_file, staging_dir)

            if companion_asset:
                if progress:
                    progress(3, 4, f"Downloading {companion_asset['name']}")
                comp_file = tmp_path / companion_asset["name"]
                _download_with_log(
                    companion_asset["browser_download_url"], comp_file, log, status_cb=status_cb
                )
                _extract_archive_flat(comp_file, staging_dir)

        staged_binary = staging_dir / exe_name
        if not staged_binary.exists():
            for cand in staging_dir.iterdir():
                if cand.name.lower() == exe_name.lower():
                    staged_binary = cand
                    break
        if not staged_binary.exists():
            raise InstallError(f"Expected binary '{exe_name}' was not found inside downloaded release.")

        # Atomically swap staged binaries into bin_dir so failures never clobber a working install
        if bin_dir.exists():
            shutil.rmtree(bin_dir)
        os.replace(staging_dir, bin_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    binary_path = bin_dir / staged_binary.name
    if is_linux():
        binary_path.chmod(binary_path.stat().st_mode | stat.S_IEXEC)
    return binary_path


def sync_bundled_runner(
    recipe: Recipe,
    log: Callable[[str], None] | None = None,
) -> Path | None:
    """Copy a Space's bundled runner script AND shared ``_studio_kit.py`` helper into its space dir."""
    if not recipe.install.bundled_runner:
        return None
    runners_pkg = Path(__file__).resolve().parent.parent / "runners"
    src = runners_pkg / recipe.install.bundled_runner
    if not src.exists():
        raise InstallError(f"Bundled runner script missing: {src}")
    dest_dir = get_space_runners_dir(recipe.id)
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Always sync shared _studio_kit.py so all Studio WebUIs share the theme & live log framework
    studio_kit = runners_pkg / "_studio_kit.py"
    if studio_kit.exists():
        shutil.copy2(studio_kit, dest_dir / "_studio_kit.py")

    dest = dest_dir / src.name
    shutil.copy2(src, dest)
    if is_linux():
        dest.chmod(dest.stat().st_mode | stat.S_IEXEC)
    if log:
        log(f"Installed LocalSpace Studio runner -> {dest}")
    return dest


def _install_bundled_runner(recipe: Recipe, log: Callable[[str], None]) -> Path | None:
    return sync_bundled_runner(recipe, log=log)


def _write_torch_constraints(
    venv_python: Path,
    packages: list[str],
    dest: Path,
    env: dict[str, str],
) -> Path | None:
    """Pin installed PyTorch package versions so subsequent pip installs never overwrite CUDA wheels."""
    script = (
        "import importlib.metadata as m, sys\n"
        "for p in sys.argv[1:]:\n"
        "    try:\n"
        "        print(f'{p}=={m.version(p)}')\n"
        "    except Exception:\n"
        "        pass\n"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if is_windows() else 0
    proc = subprocess.run(
        [str(venv_python), "-c", script, *packages],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        creationflags=creationflags,
    )
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if "==" in ln]
    if not lines:
        return None
    atomic_write_text(dest, "\n".join(lines) + "\n")
    return dest


def _install_python_space(
    recipe: Recipe,
    compute_plan: ComputePlan,
    state: SpaceInstallState,
    space_dir: Path,
    log_file: Path,
    log: Callable[[str], None],
    progress_cb: ProgressCallback | None,
    raw_log_fh=None,
    status_cb: StatusCallback | None = None,
) -> None:
    from localspace.state import load_config

    cfg = load_config()
    eff = cfg.get_space_settings(recipe.id).resolve()
    global_env = cfg.global_env_overrides()

    python_ver = eff.python_version_override or recipe.install.python_version
    git_ref = eff.git_ref_override or recipe.install.git_ref

    total_steps = 6
    uv_exe = ensure_uv(log)
    venv_dir = get_space_venv_dir(recipe.id)
    repo_dir = get_space_repo_dir(recipe.id)

    # Step 1: Clone or update repository if python_git
    if progress_cb:
        progress_cb(1, total_steps, "Fetching source & applying patches")
    log("── Step 1/6: Source repository & compatibility patches ──")
    if recipe.install.strategy == "python_git":
        if not recipe.install.git_repo:
            raise InstallError("python_git recipe is missing git_repo.")
        env_git = build_managed_env(extra=global_env)
        if repo_dir.exists() and (repo_dir / ".git").exists():
            log(f"Updating existing repository at {repo_dir}...")
            _run_stream(
                ["git", "pull", "--ff-only"],
                cwd=repo_dir,
                env=env_git,
                log=log,
                raw_log_fh=raw_log_fh,
                status_cb=status_cb,
            )
        else:
            if repo_dir.exists():
                _rmtree_robust(repo_dir)
            cmd = ["git", "clone", "--depth", "1", "--progress"]
            if recipe.install.git_submodules:
                cmd.extend(["--recurse-submodules", "--shallow-submodules"])
            if git_ref:
                cmd.extend(["--branch", git_ref])
            cmd.extend([recipe.install.git_repo, str(repo_dir)])
            rc = _run_stream(
                cmd, cwd=space_dir, env=env_git, log=log, raw_log_fh=raw_log_fh, status_cb=status_cb
            )
            if rc != 0:
                raise InstallError(f"Failed to clone {recipe.install.git_repo} (exit {rc}).")
        state.repo_path = str(repo_dir)
        if recipe.install.patches:
            apply_patches(repo_dir, recipe.install.patches, compute_plan.backend, log)
    else:
        log(f"Strategy '{recipe.install.strategy}' uses managed PyPI wheels (no git clone needed).")

    # Step 2: Provision isolated Python via uv
    if progress_cb:
        progress_cb(2, total_steps, f"Creating isolated Python {python_ver} venv")
    log(f"── Step 2/6: Provisioning isolated Python {python_ver} venv at {venv_dir} ──")
    env_uv = build_managed_env(extra=global_env)
    if not venv_dir.exists() or not get_venv_python(venv_dir).exists():
        rc = _run_stream(
            [str(uv_exe), "venv", str(venv_dir), "--python", python_ver, "--seed", "-v"],
            cwd=space_dir,
            env=env_uv,
            log=log,
            raw_log_fh=raw_log_fh,
            filter_uv_noise=True,
            status_cb=status_cb,
        )
        if rc != 0:
            raise InstallError(
                f"Failed to create Python {python_ver} virtual environment."
            )
    else:
        log(f"Reusing existing isolated virtual environment: {venv_dir}")
    venv_python = get_venv_python(venv_dir)
    state.venv_path = str(venv_dir)
    state.python_version = python_ver

    # Step 3: Install hardware-matched PyTorch & ONNX Runtime FIRST
    if progress_cb:
        progress_cb(3, total_steps, f"Installing {compute_plan.backend.upper()} runtime libraries")
    log(f"── Step 3/6: Hardware-matched runtime libraries ({compute_plan.backend.upper()} / {compute_plan.torch_index_tag}) ──")
    env_venv = build_managed_env(extra=global_env, venv_dir=venv_dir)
    torch_constraints: Path | None = None
    if recipe.install.torch_required:
        torch_pkgs = [
            f"{p}{recipe.install.torch_version_spec}"
            if (p == "torch" and recipe.install.torch_version_spec)
            else p
            for p in recipe.install.torch_packages
        ]
        log(f"PyTorch packages: {', '.join(torch_pkgs)}")
        log(f"PyTorch wheel index: {compute_plan.torch_index_url}")
        cmd_torch = [
            str(uv_exe),
            "pip",
            "install",
            "-v",
            "--python",
            str(venv_python),
            "--index-url",
            compute_plan.torch_index_url,
            *torch_pkgs,
        ]
        rc = _run_stream(
            cmd_torch,
            cwd=space_dir,
            env=env_venv,
            log=log,
            raw_log_fh=raw_log_fh,
            filter_uv_noise=True,
            status_cb=status_cb,
        )
        if rc != 0:
            raise InstallError(
                f"Failed to install PyTorch ({compute_plan.torch_index_tag}). See log: {log_file}"
            )
        torch_constraints = _write_torch_constraints(
            venv_python,
            recipe.install.torch_packages,
            space_dir / ".localspace-torch-constraints.txt",
            env_venv,
        )
        if torch_constraints:
            pinned = torch_constraints.read_text(encoding="utf-8").strip().replace("\n", ", ")
            log(f"Locked PyTorch constraints: {pinned}")

    if recipe.install.onnxruntime_required:
        ort_pkg = compute_plan.onnxruntime_package
        log(f"Installing ONNX Runtime package: {ort_pkg}")
        rc = _run_stream(
            [str(uv_exe), "pip", "install", "-v", "--python", str(venv_python), ort_pkg],
            cwd=space_dir,
            env=env_venv,
            log=log,
            raw_log_fh=raw_log_fh,
            filter_uv_noise=True,
            status_cb=status_cb,
        )
        if rc != 0 and ort_pkg == "onnxruntime-gpu":
            log("onnxruntime-gpu install failed — falling back cleanly to onnxruntime (CPU)...")
            rc = _run_stream(
                [str(uv_exe), "pip", "install", "-v", "--python", str(venv_python), "onnxruntime"],
                cwd=space_dir,
                env=env_venv,
                log=log,
                raw_log_fh=raw_log_fh,
                filter_uv_noise=True,
                status_cb=status_cb,
            )
        if rc != 0:
            raise InstallError("Failed to install onnxruntime.")

    # Step 4: Install filtered requirements & extra packages with PyTorch constraint lock
    if progress_cb:
        progress_cb(4, total_steps, "Installing AI project & Studio UI dependencies")
    log("── Step 4/6: Installing AI project & Studio UI dependencies ──")
    install_args: list[str] = []
    for req_rel in recipe.install.requirements_files:
        src_req = repo_dir / req_rel
        if not src_req.exists():
            log(f"  Skipping missing requirements file: {src_req}")
            continue
        filtered = space_dir / f".localspace-{Path(req_rel).name}"
        filter_requirements_file(src_req, filtered, recipe.install.skip_packages)
        log(f"  Filtered requirements -> {filtered}")
        install_args.extend(["-r", str(filtered)])

    if recipe.install.extra_packages:
        log(f"  Recipe packages: {', '.join(recipe.install.extra_packages)}")
        install_args.extend(recipe.install.extra_packages)
    if eff.extra_pip_packages:
        log(f"  User-configured extra pip packages: {', '.join(eff.extra_pip_packages)}")
        install_args.extend(eff.extra_pip_packages)

    if install_args:
        base_pip = [str(uv_exe), "pip", "install", "-v", "--python", str(venv_python)]
        if recipe.install.torch_required:
            base_pip.extend(
                [
                    "--extra-index-url",
                    compute_plan.torch_index_url,
                    "--index-strategy",
                    "unsafe-best-match",
                ]
            )
            if torch_constraints is not None:
                base_pip.extend(["--constraint", str(torch_constraints)])
        rc = _run_stream(
            [*base_pip, *install_args],
            cwd=space_dir,
            env=env_venv,
            log=log,
            raw_log_fh=raw_log_fh,
            filter_uv_noise=True,
            status_cb=status_cb,
        )
        if rc != 0:
            log("Retrying dependency install with --no-build-isolation (self-heal)...")
            rc = _run_stream(
                [*base_pip, "--no-build-isolation", *install_args],
                cwd=space_dir,
                env=env_venv,
                log=log,
                raw_log_fh=raw_log_fh,
                filter_uv_noise=True,
                status_cb=status_cb,
            )
        if rc != 0:
            raise InstallError(f"Dependency installation failed (exit {rc}). Log: {log_file}")

    if recipe.install.editable_no_deps and repo_dir.exists():
        log(f"Installing repository editable package (--no-deps): {repo_dir}")
        rc = _run_stream(
            [str(uv_exe), "pip", "install", "-v", "--python", str(venv_python), "--no-deps", "-e", str(repo_dir)],
            cwd=repo_dir,
            env=env_venv,
            log=log,
            raw_log_fh=raw_log_fh,
            filter_uv_noise=True,
            status_cb=status_cb,
        )
        if rc != 0:
            raise InstallError("Failed editable package install (--no-deps).")

    # Step 5: Copy bundled LocalSpace Studio runner & shared studio kit
    if progress_cb:
        progress_cb(5, total_steps, "Configuring LocalSpace Studio runner")
    log("── Step 5/6: Configuring LocalSpace Studio runner ──")
    runner_path = _install_bundled_runner(recipe, log)

    # Step 6: Verification smoke test + runtime summary
    if progress_cb:
        progress_cb(6, total_steps, "Running post-install verification & runtime check")
    log("── Step 6/6: Post-install verification & runtime diagnostics ──")
    diag_script = (
        "import importlib.metadata as im, sys\n"
        "pkgs = list(im.distributions())\n"
        "print(f'Python: {sys.version.split()[0]} ({sys.executable}) | {len(pkgs)} packages installed')\n"
        "for name in ('torch', 'torchvision', 'gradio', 'transformers', 'diffusers', 'spandrel', 'onnxruntime'):\n"
        "    try:\n"
        "        print(f'  {name} == {im.version(name)}')\n"
        "    except Exception:\n"
        "        pass\n"
        "try:\n"
        "    import torch\n"
        "    if torch.cuda.is_available():\n"
        "        print(f'  CUDA Active: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})')\n"
        "    else:\n"
        "        print('  Compute Device: CPU')\n"
        "except Exception:\n"
        "    pass\n"
    )
    _run_stream(
        [str(venv_python), "-c", diag_script],
        cwd=space_dir,
        env=env_venv,
        log=log,
        raw_log_fh=raw_log_fh,
        quiet_cmd=True,
    )

    if recipe.install.verify_command:
        repl = {
            "{python}": str(venv_python),
            "{repo}": str(repo_dir),
            "{runner}": str(runner_path) if runner_path else "",
            "{models_dir}": str(get_models_dir()),
        }
        vcmd = []
        for token in recipe.install.verify_command:
            for k, v in repl.items():
                token = token.replace(k, v)
            vcmd.append(token)
        rc = _run_stream(
            vcmd,
            cwd=repo_dir if repo_dir.exists() else space_dir,
            env=env_venv,
            log=log,
            raw_log_fh=raw_log_fh,
        )
        if rc != 0:
            raise InstallError(f"Post-install verification failed (exit {rc}). Log: {log_file}")


def install_space(
    recipe: Recipe,
    profile: SystemProfile,
    plan: ComputePlan | None = None,
    force_cpu: bool = False,
    reinstall: bool = False,
    log_cb: LogCallback | None = None,
    progress_cb: ProgressCallback | None = None,
    status_cb: StatusCallback | None = None,
) -> SpaceInstallState:
    """Install a Local Space end-to-end with hardware-matched packages and verbose logging."""
    ensure_base_dirs()
    from localspace.state import load_config
    from localspace.system.compat import resolve_space_compute_plan

    cfg = load_config()
    compute_plan = plan or resolve_space_compute_plan(profile, cfg, recipe.id, force_cpu=force_cpu)

    log_file = get_logs_dir() / f"install-{recipe.id}.log"
    with log_file.open("w", encoding="utf-8") as log_fh:

        def log(msg: str) -> None:
            ts = datetime.now().strftime("%H:%M:%S")
            stamped = f"[{ts}] {msg}"
            log_fh.write(stamped + "\n")
            log_fh.flush()
            if log_cb:
                log_cb(stamped)

        state = load_space_state(recipe.id)
        state.status = "installing"
        state.last_error = None
        state.install_log = str(log_file)
        state.backend = compute_plan.backend
        state.torch_index = compute_plan.torch_index_tag
        save_space_state(state)

        try:
            log(f"=== Installing {recipe.name} ({recipe.id}) ===")
            log(f"Host: {profile.os_pretty} ({profile.arch}) · {profile.hardware_headline}")
            log(
                f"Compute Plan: {compute_plan.backend.upper()} ({compute_plan.torch_index_tag}) — {compute_plan.reason}"
            )
            log(f"Install Dir: {get_space_dir(recipe.id)}")
            log(f"Full Log File: {log_file}")

            if profile.disk_free_gb > 0 and profile.disk_free_gb < 0.3:
                raise InstallError(f"Insufficient disk space ({profile.disk_free_gb:.2f} GB free).")

            space_dir = get_space_dir(recipe.id)
            if reinstall and space_dir.exists():
                log("Reinstall requested — removing previous space environment...")
                for sub in (
                    get_space_venv_dir(recipe.id),
                    get_space_repo_dir(recipe.id),
                    get_space_bin_dir(recipe.id),
                ):
                    if sub.exists():
                        log(f"  Removing {sub.name}/ ...")
                        _rmtree_robust(sub)
            space_dir.mkdir(parents=True, exist_ok=True)

            ensure_system_tools(recipe.requirements.system_tools, log)

            if recipe.install.strategy == "github_release":
                binary_path = _install_github_release(
                    recipe, profile, compute_plan, log, progress_cb, status_cb=status_cb
                )
                state.binary_path = str(binary_path)
                if progress_cb:
                    progress_cb(4, 4, "Verifying binary")
                env = build_managed_env(extra_bin_dirs=[binary_path.parent])
                if is_linux():
                    prev_ld = env.get("LD_LIBRARY_PATH", "")
                    env["LD_LIBRARY_PATH"] = (
                        f"{binary_path.parent}:{prev_ld}" if prev_ld else str(binary_path.parent)
                    )
                if recipe.install.verify_command:
                    cmd = [c.replace("{binary}", str(binary_path)) for c in recipe.install.verify_command]
                    rc = _run_stream(
                        cmd, cwd=space_dir, env=env, log=log, raw_log_fh=log_fh, status_cb=status_cb
                    )
                    if rc != 0:
                        raise InstallError(f"Verification command exited with code {rc}.")
            else:
                _install_python_space(
                    recipe,
                    compute_plan,
                    state,
                    space_dir,
                    log_file,
                    log,
                    progress_cb,
                    raw_log_fh=log_fh,
                    status_cb=status_cb,
                )

            state.status = "installed"
            state.verified = True
            state.installed_at = datetime.now(timezone.utc).isoformat()
            state.last_error = None
            save_space_state(state)
            log(f"=== Successfully installed & verified {recipe.name}! ===")
            return state

        except Exception as exc:
            state.status = "broken"
            state.verified = False
            state.last_error = str(exc)
            save_space_state(state)
            log(f"ERROR: {exc}")
            raise InstallError(str(exc)) from exc


def _chmod_and_retry(func, path: str, _exc_info=None) -> None:
    """Windows-safe rmtree error handler clearing read-only bits (e.g. .git packfiles)."""
    with contextlib.suppress(OSError):
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
    with contextlib.suppress(OSError):
        func(path)


def _rmtree_robust(path: Path) -> None:
    if not path.exists():
        return
    try:
        shutil.rmtree(path, onexc=_chmod_and_retry)  # type: ignore[call-arg]
    except TypeError:
        shutil.rmtree(path, onerror=_chmod_and_retry)


def uninstall_space(
    space_id: str,
    purge_models: bool = False,
    *,
    log_cb: LogCallback | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> int:
    """Remove a Space's isolated environment & repo cleanly, streaming real-time file/MB progress."""
    def _log(msg: str) -> None:
        if log_cb:
            ts = datetime.now().strftime("%H:%M:%S")
            log_cb(f"[{ts}] {msg}")

    def _prog(pct: int, label: str) -> None:
        if progress_cb:
            progress_cb(max(0, min(100, pct)), label)

    space_dir = get_space_dir(space_id)
    freed_bytes = 0

    _prog(5, f"Scanning {space_id} files to remove...")
    _log(f"Scanning Space directory: {space_dir}")

    if purge_models:
        state = load_space_state(space_id)
        for rec in state.installed_models.values():
            p = Path(rec.local_path)
            if p.exists():
                _log(f"Removing linked model weights: {p}")
                if p.is_file():
                    with contextlib.suppress(OSError):
                        freed_bytes += p.stat().st_size
                        p.unlink(missing_ok=True)
                elif p.is_dir():
                    _rmtree_robust(p)

    if not space_dir.exists():
        _log("Space directory already absent — nothing to remove.")
        _prog(100, "Space removed")
        return freed_bytes

    files_to_remove: list[tuple[Path, int]] = []
    dirs_to_remove: list[Path] = []
    total_bytes = 0
    for root, dirs, files in os.walk(space_dir, topdown=False):
        root_p = Path(root)
        for fname in files:
            fp = root_p / fname
            sz = 0
            with contextlib.suppress(OSError):
                if not fp.is_symlink():
                    sz = fp.stat().st_size
            files_to_remove.append((fp, sz))
            total_bytes += sz
        dirs_to_remove.extend(root_p / dname for dname in dirs)

    total_items = len(files_to_remove) + len(dirs_to_remove) + 1
    _log(f"Found {len(files_to_remove):,} files across {len(dirs_to_remove):,} folders ({_format_bytes(total_bytes)})")
    _prog(12, f"Removing {len(files_to_remove):,} files ({_format_bytes(total_bytes)})...")

    last_emit_t = time.monotonic()
    last_log_t = time.monotonic()
    failed_paths = 0

    for removed_items, (fp, sz) in enumerate(files_to_remove, start=1):
        try:
            fp.unlink(missing_ok=True)
            freed_bytes += sz
        except PermissionError:
            try:
                os.chmod(fp, stat.S_IWRITE | stat.S_IREAD)
                fp.unlink(missing_ok=True)
                freed_bytes += sz
            except OSError:
                failed_paths += 1
        except OSError:
            failed_paths += 1
        now = time.monotonic()
        if (now - last_emit_t) >= 0.12 or removed_items == len(files_to_remove):
            last_emit_t = now
            pct = 12 + int((removed_items / max(1, total_items)) * 78)
            rel_top = fp.relative_to(space_dir).parts[0] if fp.is_relative_to(space_dir) else space_dir.name
            lbl = (
                f"Removing {rel_top}/ — {removed_items:,}/{len(files_to_remove):,} files "
                f"({_format_bytes(freed_bytes)} freed)"
            )
            _prog(pct, lbl)
            if (now - last_log_t) >= 0.9:
                last_log_t = now
                _log(f"  {lbl}")

    _prog(92, f"Cleaning up {len(dirs_to_remove):,} folders...")
    _log(f"Cleaning up {len(dirs_to_remove):,} folders...")
    for dp in dirs_to_remove:
        try:
            dp.rmdir()
        except OSError:
            _rmtree_robust(dp)

    _rmtree_robust(space_dir)
    if failed_paths:
        _log(f"! Note: {failed_paths} locked file(s) could not be unlinked immediately.")
    _log(f"✓ Removed {space_id} — reclaimed {_format_bytes(freed_bytes)}.")
    _prog(100, f"Removed {space_id} ({_format_bytes(freed_bytes)} freed)")
    return freed_bytes
