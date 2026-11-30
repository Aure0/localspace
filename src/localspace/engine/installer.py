"""Zero-error atomic Space installer powered by uv, hardware-matched wheels, and auto-patches."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import zipfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import httpx

from localspace.paths import (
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
)
from localspace.recipes.schema import GitHubReleaseSpec, PatchRule, Recipe
from localspace.state import SpaceInstallState, load_space_state, save_space_state
from localspace.system.compat import ComputePlan, resolve_compute_plan
from localspace.system.probe import SystemProfile
from localspace.system.toolchain import ensure_system_tools, ensure_uv

LogCallback = Callable[[str], None]
ProgressCallback = Callable[[int, int, str], None]


class InstallError(RuntimeError):
    """Raised when a Space installation step fails cleanly with context."""


def _parse_req_pkg_name(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or stripped.startswith("-"):
        return None
    # Handle git+https://.../torchmcubes.git or pkg==1.0 or pkg[extra]>=2.0
    if "git+" in stripped:
        m = re.search(r"/([^/]+?)(?:\.git)?(?:@.*)?$", stripped)
        if m:
            return m.group(1).lower().replace("_", "-")
    m = re.match(r"^([A-Za-z0-9_.-]+)", stripped)
    if m:
        return m.group(1).lower().replace("_", "-")
    return None


def filter_requirements_file(src: Path, dest: Path, skip_packages: list[str]) -> Path:
    """Copy requirements file while stripping skipped packages (recursively for -r)."""
    skip_norm = {p.lower().replace("_", "-") for p in skip_packages}
    out_lines: list[str] = []

    def _process(file_path: Path, seen: set[Path]) -> None:
        resolved = file_path.resolve()
        if resolved in seen or not resolved.exists():
            return
        seen.add(resolved)
        for raw in resolved.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if s.startswith(("-r ", "--requirement ")):
                rel = s.split(None, 1)[1].strip()
                _process(file_path.parent / rel, seen)
                continue
            # Also skip --extra-index-url / --index-url pointing to hardcoded pytorch CUDA builds
            if s.startswith(("--index-url", "--extra-index-url")) and "pytorch.org" in s:
                out_lines.append(f"# [localspace stripped hardcoded torch index] {raw}")
                continue
            pkg_name = _parse_req_pkg_name(s)
            if pkg_name and pkg_name in skip_norm:
                out_lines.append(f"# [localspace managed] {raw}")
                continue
            # Also catch git URLs mentioning a skipped package name
            if any(sp in s.lower() for sp in skip_norm) and "git+" in s.lower():
                out_lines.append(f"# [localspace managed] {raw}")
                continue
            out_lines.append(raw)

    _process(src, set())
    dest.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return dest


def apply_patches(
    repo_dir: Path,
    patches: list[PatchRule],
    backend: str,
    log: Callable[[str], None],
) -> None:
    """Apply declarative zero-error repository patches before installing dependencies."""
    for rule in patches:
        if rule.only_if_backend and rule.only_if_backend != backend:
            continue
        target = repo_dir / rule.target
        if rule.description:
            log(f"  Applying patch: {rule.description}")
        if rule.kind == "write_file":
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(rule.content or "", encoding="utf-8")
        elif rule.kind == "replace_text":
            if target.exists() and rule.pattern:
                txt = target.read_text(encoding="utf-8", errors="ignore")
                if rule.pattern in txt:
                    target.write_text(txt.replace(rule.pattern, rule.replacement), encoding="utf-8")
        elif rule.kind == "regex_replace":
            if target.exists() and rule.pattern:
                txt = target.read_text(encoding="utf-8", errors="ignore")
                new_txt = re.sub(rule.pattern, rule.replacement, txt, flags=re.MULTILINE)
                target.write_text(new_txt, encoding="utf-8")
        elif rule.kind == "strip_requirement":
            if target.exists() and rule.pattern:
                filter_requirements_file(target, target, [rule.pattern])


def _run_stream(
    cmd: list[str],
    cwd: Path | None,
    env: dict[str, str],
    log: Callable[[str], None],
) -> int:
    log(f"$ {' '.join(cmd)}")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if is_windows() else 0
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        creationflags=creationflags,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        line_clean = line.rstrip("\r\n")
        if line_clean:
            log(f"  {line_clean}")
    return proc.wait()


def _github_headers() -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "LocalSpace/0.1"}
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def select_github_release_assets(
    assets: list[dict],
    os_family: str,
    arch: str,
    plan: ComputePlan,
) -> tuple[dict, dict | None]:
    """Select the best main binary archive + optional CUDA runtime archive from GitHub release assets."""
    names_map = {a["name"]: a for a in assets if "name" in a and "browser_download_url" in a}
    arch_tokens = ["arm64", "aarch64"] if arch == "arm64" else ["x64", "x86_64", "amd64"]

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

    # 1. Try matching CUDA build <= driver CUDA version
    if plan.backend == "cuda" and plan.cuda_major_minor:
        cuda_candidates: list[tuple[tuple[int, int], dict]] = []
        for name, asset in names_map.items():
            low = name.lower()
            if low.startswith("cudart-") or not _matches_os_arch(name):
                continue
            m = re.search(r"cuda-(\d+)\.(\d+)", low)
            if m:
                ver = (int(m.group(1)), int(m.group(2)))
                if ver <= plan.cuda_major_minor:
                    cuda_candidates.append((ver, asset))
        if cuda_candidates:
            cuda_candidates.sort(key=lambda item: item[0], reverse=True)
            best_ver, main_asset = cuda_candidates[0]
            ver_str = f"cuda-{best_ver[0]}.{best_ver[1]}"
            companion: dict | None = None
            for name, asset in names_map.items():
                low = name.lower()
                if low.startswith("cudart-") and ver_str in low and _matches_os_arch(name):
                    companion = asset
                    break
            return main_asset, companion

    # 2. CPU fallback build
    cpu_candidates: list[dict] = []
    for name, asset in names_map.items():
        low = name.lower()
        if low.startswith("cudart-") or not _matches_os_arch(name):
            continue
        if any(accel in low for accel in ("cuda", "rocm", "vulkan", "sycl", "openvino", "opencl", "zdnn")):
            continue
        cpu_candidates.append(asset)
    if cpu_candidates:
        # Prefer standard ubuntu-x64 / win-cpu-x64 over distro-specific variants
        cpu_candidates.sort(key=lambda a: (len(a["name"]), a["name"]))
        return cpu_candidates[0], None

    raise InstallError(
        f"No compatible release binary found for {os_family}/{arch} ({plan.backend})."
    )


def _extract_archive_flat(archive: Path, dest_dir: Path) -> None:
    """Extract archive preserving executables and shared libraries into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                fname = Path(member.filename).name
                if not fname:
                    continue
                out = dest_dir / fname
                out.write_bytes(zf.read(member))
    else:
        with tarfile.open(archive, "r:*") as tf:
            for member in tf.getmembers():
                if not (member.isfile() or member.issym()):
                    continue
                fname = Path(member.name).name
                if not fname:
                    continue
                out = dest_dir / fname
                if member.issym():
                    if out.exists() or out.is_symlink():
                        out.unlink()
                    os.symlink(member.linkname, out)
                else:
                    fobj = tf.extractfile(member)
                    if fobj:
                        out.write_bytes(fobj.read())
                        if member.mode & 0o111:
                            out.chmod(out.stat().st_mode | stat.S_IEXEC)


def _download_stream(url: str, dest: Path, log: Callable[[str], None]) -> None:
    log(f"Downloading {dest.name} ...")
    with httpx.stream("GET", url, follow_redirects=True, timeout=300.0, headers=_github_headers()) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", "0"))
        done = 0
        last_pct = -10
        with dest.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                fh.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = int((done / total) * 100)
                    if pct >= last_pct + 20:
                        last_pct = pct
                        log(f"  {dest.name}: {pct}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)")


def _install_github_release(
    recipe: Recipe,
    profile: SystemProfile,
    plan: ComputePlan,
    log: Callable[[str], None],
    progress: ProgressCallback | None,
) -> Path:
    spec: GitHubReleaseSpec | None = recipe.install.github_release
    if spec is None:
        raise InstallError("Recipe strategy is github_release but github_release spec is missing.")

    if progress:
        progress(1, 4, f"Querying {spec.repo} releases")
    api_url = f"https://api.github.com/repos/{spec.repo}/releases?per_page=10"
    resp = httpx.get(api_url, headers=_github_headers(), timeout=30.0)
    resp.raise_for_status()
    releases = resp.json()

    chosen_release = None
    for rel in releases:
        tag = rel.get("tag_name", "")
        if re.match(spec.release_tag_regex, tag) and rel.get("assets"):
            chosen_release = rel
            break
    if not chosen_release:
        raise InstallError(f"Could not find a matching release for {spec.repo}.")

    tag = chosen_release["tag_name"]
    log(f"Selected upstream release {spec.repo} @ {tag}")
    main_asset, companion_asset = select_github_release_assets(
        chosen_release["assets"], profile.os_family, profile.arch, plan
    )
    log(f"Matched binary archive: {main_asset['name']}")
    if companion_asset:
        log(f"Matched CUDA runtime archive: {companion_asset['name']}")

    bin_dir = get_space_bin_dir(recipe.id)
    if bin_dir.exists():
        shutil.rmtree(bin_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)

    if progress:
        progress(2, 4, f"Downloading {main_asset['name']}")
    with tempfile.TemporaryDirectory(prefix=f"localspace-{recipe.id}-") as tmp:
        tmp_path = Path(tmp)
        main_file = tmp_path / main_asset["name"]
        _download_stream(main_asset["browser_download_url"], main_file, log)
        _extract_archive_flat(main_file, bin_dir)

        if companion_asset:
            if progress:
                progress(3, 4, f"Downloading {companion_asset['name']}")
            comp_file = tmp_path / companion_asset["name"]
            _download_stream(companion_asset["browser_download_url"], comp_file, log)
            _extract_archive_flat(comp_file, bin_dir)

    exe_name = f"{spec.binary_name}.exe" if is_windows() else spec.binary_name
    binary_path = bin_dir / exe_name
    if not binary_path.exists():
        # Search case-insensitively inside bin_dir
        for cand in bin_dir.iterdir():
            if cand.name.lower() == exe_name.lower():
                binary_path = cand
                break
    if not binary_path.exists():
        raise InstallError(f"Expected binary '{exe_name}' was not found inside downloaded archive.")
    if is_linux():
        binary_path.chmod(binary_path.stat().st_mode | stat.S_IEXEC)
    return binary_path


def _install_bundled_runner(recipe: Recipe, log: Callable[[str], None]) -> Path | None:
    if not recipe.install.bundled_runner:
        return None
    src = Path(__file__).resolve().parent.parent / "runners" / recipe.install.bundled_runner
    if not src.exists():
        raise InstallError(f"Bundled runner script missing: {src}")
    dest_dir = get_space_runners_dir(recipe.id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    shutil.copy2(src, dest)
    if is_linux():
        dest.chmod(dest.stat().st_mode | stat.S_IEXEC)
    log(f"Installed LocalSpace runner -> {dest}")
    return dest


def install_space(
    recipe: Recipe,
    profile: SystemProfile,
    plan: ComputePlan | None = None,
    force_cpu: bool = False,
    reinstall: bool = False,
    log_cb: LogCallback | None = None,
    progress_cb: ProgressCallback | None = None,
) -> SpaceInstallState:
    """Install a Local Space end-to-end with hardware-matched packages and verification."""
    ensure_base_dirs()
    compute_plan = plan or resolve_compute_plan(profile, force_cpu=force_cpu)

    log_file = get_logs_dir() / f"install-{recipe.id}.log"
    log_fh = log_file.open("w", encoding="utf-8")

    def log(msg: str) -> None:
        log_fh.write(msg + "\n")
        log_fh.flush()
        if log_cb:
            log_cb(msg)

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
        log(f"Compute Plan: {compute_plan.backend.upper()} ({compute_plan.torch_index_tag}) — {compute_plan.reason}")

        # Pre-flight disk check (warn, don't crash unless critically full < 0.3 GB)
        if profile.disk_free_gb > 0 and profile.disk_free_gb < 0.3:
            raise InstallError(f"Insufficient disk space ({profile.disk_free_gb:.2f} GB free).")

        space_dir = get_space_dir(recipe.id)
        if reinstall and space_dir.exists():
            log("Reinstall requested — removing previous space environment...")
            # Keep models record while resetting venv/repo/bin
            for sub in (
                get_space_venv_dir(recipe.id),
                get_space_repo_dir(recipe.id),
                get_space_bin_dir(recipe.id),
            ):
                if sub.exists():
                    shutil.rmtree(sub, ignore_errors=True)
        space_dir.mkdir(parents=True, exist_ok=True)

        # Ensure required helper binaries (uv, git, ffmpeg)
        ensure_system_tools(recipe.requirements.system_tools, log)

        if recipe.install.strategy == "github_release":
            binary_path = _install_github_release(recipe, profile, compute_plan, log, progress_cb)
            state.binary_path = str(binary_path)
            if progress_cb:
                progress_cb(4, 4, "Verifying binary")
            env = build_managed_env(extra_bin_dirs=[binary_path.parent])
            if is_linux():
                prev_ld = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = f"{binary_path.parent}:{prev_ld}" if prev_ld else str(binary_path.parent)
            if recipe.install.verify_command:
                cmd = [c.replace("{binary}", str(binary_path)) for c in recipe.install.verify_command]
                rc = _run_stream(cmd, cwd=space_dir, env=env, log=log)
                if rc != 0:
                    raise InstallError(f"Verification command exited with code {rc}.")
        else:
            total_steps = 6
            uv_exe = ensure_uv(log)
            venv_dir = get_space_venv_dir(recipe.id)
            repo_dir = get_space_repo_dir(recipe.id)

            # Step 1: Clone or update repository if python_git
            if progress_cb:
                progress_cb(1, total_steps, "Fetching source & applying patches")
            if recipe.install.strategy == "python_git":
                if not recipe.install.git_repo:
                    raise InstallError("python_git recipe is missing git_repo.")
                env_git = build_managed_env()
                if repo_dir.exists() and (repo_dir / ".git").exists():
                    log(f"Updating existing repository at {repo_dir}...")
                    _run_stream(["git", "pull", "--ff-only"], cwd=repo_dir, env=env_git, log=log)
                else:
                    if repo_dir.exists():
                        shutil.rmtree(repo_dir)
                    cmd = ["git", "clone", "--depth", "1"]
                    if recipe.install.git_ref:
                        cmd.extend(["--branch", recipe.install.git_ref])
                    cmd.extend([recipe.install.git_repo, str(repo_dir)])
                    rc = _run_stream(cmd, cwd=space_dir, env=env_git, log=log)
                    if rc != 0:
                        raise InstallError(f"Failed to clone {recipe.install.git_repo} (exit {rc}).")
                state.repo_path = str(repo_dir)
                if recipe.install.patches:
                    apply_patches(repo_dir, recipe.install.patches, compute_plan.backend, log)

            # Step 2: Provision isolated Python via uv
            if progress_cb:
                progress_cb(2, total_steps, f"Creating isolated Python {recipe.install.python_version} venv")
            env_uv = build_managed_env()
            if not venv_dir.exists() or not get_venv_python(venv_dir).exists():
                rc = _run_stream(
                    [
                        str(uv_exe),
                        "venv",
                        str(venv_dir),
                        "--python",
                        recipe.install.python_version,
                        "--seed",
                    ],
                    cwd=space_dir,
                    env=env_uv,
                    log=log,
                )
                if rc != 0:
                    raise InstallError(
                        f"Failed to create Python {recipe.install.python_version} virtual environment."
                    )
            venv_python = get_venv_python(venv_dir)
            state.venv_path = str(venv_dir)
            state.python_version = recipe.install.python_version

            # Step 3: Install hardware-matched PyTorch & ONNX Runtime FIRST
            if progress_cb:
                progress_cb(3, total_steps, f"Installing {compute_plan.backend.upper()} runtime libraries")
            env_venv = build_managed_env(venv_dir=venv_dir)
            if recipe.install.torch_required:
                torch_pkgs = list(recipe.install.torch_packages)
                if recipe.install.torch_version_spec:
                    torch_pkgs = [
                        f"{p}{recipe.install.torch_version_spec}" if p == "torch" else p
                        for p in torch_pkgs
                    ]
                cmd_torch = [
                    str(uv_exe),
                    "pip",
                    "install",
                    "--python",
                    str(venv_python),
                    "--index-url",
                    compute_plan.torch_index_url,
                    *torch_pkgs,
                ]
                rc = _run_stream(cmd_torch, cwd=space_dir, env=env_venv, log=log)
                if rc != 0:
                    raise InstallError(
                        f"Failed to install PyTorch ({compute_plan.torch_index_tag}). See log: {log_file}"
                    )

            if recipe.install.onnxruntime_required:
                ort_pkg = compute_plan.onnxruntime_package
                rc = _run_stream(
                    [str(uv_exe), "pip", "install", "--python", str(venv_python), ort_pkg],
                    cwd=space_dir,
                    env=env_venv,
                    log=log,
                )
                if rc != 0 and ort_pkg == "onnxruntime-gpu":
                    log("onnxruntime-gpu install failed — falling back cleanly to onnxruntime (CPU)...")
                    rc = _run_stream(
                        [str(uv_exe), "pip", "install", "--python", str(venv_python), "onnxruntime"],
                        cwd=space_dir,
                        env=env_venv,
                        log=log,
                    )
                if rc != 0:
                    raise InstallError("Failed to install onnxruntime.")

            # Step 4: Install filtered requirements & extra packages
            if progress_cb:
                progress_cb(4, total_steps, "Installing AI project dependencies")
            install_args: list[str] = []
            for req_rel in recipe.install.requirements_files:
                src_req = repo_dir / req_rel
                if not src_req.exists():
                    log(f"  Skipping missing requirements file: {src_req}")
                    continue
                filtered = space_dir / f".localspace-{Path(req_rel).name}"
                filter_requirements_file(src_req, filtered, recipe.install.skip_packages)
                install_args.extend(["-r", str(filtered)])

            if recipe.install.extra_packages:
                install_args.extend(recipe.install.extra_packages)

            if install_args:
                base_pip = [
                    str(uv_exe),
                    "pip",
                    "install",
                    "--python",
                    str(venv_python),
                ]
                if recipe.install.torch_required:
                    base_pip.extend(
                        [
                            "--extra-index-url",
                            compute_plan.torch_index_url,
                            "--index-strategy",
                            "unsafe-best-match",
                        ]
                    )
                rc = _run_stream([*base_pip, *install_args], cwd=space_dir, env=env_venv, log=log)
                if rc != 0:
                    log("Retrying dependency install with --no-build-isolation (self-heal)...")
                    rc = _run_stream(
                        [*base_pip, "--no-build-isolation", *install_args],
                        cwd=space_dir,
                        env=env_venv,
                        log=log,
                    )
                if rc != 0:
                    raise InstallError(f"Dependency installation failed (exit {rc}). Log: {log_file}")

            if recipe.install.editable_no_deps and repo_dir.exists():
                rc = _run_stream(
                    [str(uv_exe), "pip", "install", "--python", str(venv_python), "--no-deps", "-e", str(repo_dir)],
                    cwd=repo_dir,
                    env=env_venv,
                    log=log,
                )
                if rc != 0:
                    raise InstallError("Failed editable package install (--no-deps).")

            # Step 5: Copy bundled LocalSpace runner if configured
            if progress_cb:
                progress_cb(5, total_steps, "Configuring terminal runner")
            runner_path = _install_bundled_runner(recipe, log)

            # Step 6: Verification smoke test
            if progress_cb:
                progress_cb(6, total_steps, "Running post-install verification")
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
                rc = _run_stream(vcmd, cwd=repo_dir if repo_dir.exists() else space_dir, env=env_venv, log=log)
                if rc != 0:
                    raise InstallError(f"Post-install verification failed (exit {rc}). Log: {log_file}")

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
    finally:
        log_fh.close()


def uninstall_space(space_id: str, purge_models: bool = False) -> None:
    """Remove a Space's isolated environment and repository cleanly."""
    space_dir = get_space_dir(space_id)
    if purge_models:
        state = load_space_state(space_id)
        for rec in state.installed_models.values():
            p = Path(rec.local_path)
            if p.is_file():
                p.unlink(missing_ok=True)
            elif p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
    if space_dir.exists():
        shutil.rmtree(space_dir, ignore_errors=True)
