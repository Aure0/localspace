# Architecture & Internals

This document explains how **LocalSpace** detects host hardware, prevents dependency conflicts, installs heterogeneous AI/ML projects cleanly, supervises servers across Linux and Windows, and drives both the Textual TUI and Typer CLI.

---

## High-Level System Architecture

```mermaid
flowchart TD
    subgraph User["User Interfaces"]
        TUI["Textual TUI Hub\n(localspace.tui)"]
        CLI["Typer + Rich CLI\n(localspace.cli)"]
    end

    subgraph System["Hardware & Environment Layer (localspace.system)"]
        Probe["probe.py\nOS · CPU · RAM · Disk · nvidia-smi · tools"]
        Compat["compat.py\nPyTorch Wheel Resolver · VRAM Tiers · Badges"]
        Tool["toolchain.py\nZero-sudo uv & portable ffmpeg bootstrapper"]
        Telem["telemetry.py\nAsync non-blocking CPU/RAM/GPU metrics"]
    end

    subgraph Recipes["Declarative Catalog (localspace.recipes)"]
        Schema["schema.py\nStrict Pydantic v2 Recipe Models"]
        Loader["loader.py\n10 Built-ins + ~/.localspace/recipes/*.yaml"]
    end

    subgraph Engine["Execution Engine (localspace.engine)"]
        Inst["installer.py\nAtomic uv venv · Torch pinning · Patches · Releases"]
        Models["models.py\nResumable HF Hub & HTTP Range Model Vault"]
        Proc["process.py\nCross-platform ProcessSupervisor · Port Allocator"]
        Media["media.py\nTrueColor Half-Block Images · WAV Waveforms"]
    end

    User --> System
    User --> Recipes
    User --> Engine
    Compat --> Schema
    Inst --> Tool
    Inst --> Compat
    Proc --> Models
```

---

## Module Map

| Package / File | Responsibility |
|---|---|
| `src/localspace/paths.py` | Cross-platform paths (`~/.localspace` or `LOCALSPACE_HOME`), venv executable resolution (`bin/python` vs `Scripts/python.exe`), managed `PATH`/`HF_HOME`/`TORCH_HOME`/`PYTHONUTF8` environment construction |
| `src/localspace/state.py` | Pydantic persistence for `config.json` (`AppConfig`) and per-Space `state.json` (`SpaceInstallState`) with automatic missing-artifact integrity checks |
| `src/localspace/system/probe.py` | Zero-crash system inspection: OS pretty name, CPU model & AVX2/AVX-512 flags, `psutil` RAM, `disk_usage`, `nvidia-smi` multi-GPU query + CUDA driver parsing, non-NVIDIA GPU info, toolchain detection |
| `src/localspace/system/compat.py` | Computes `ComputePlan` (PyTorch index URL, ONNX package, VRAM tier) and `CompatibilityReport` (status badge, auto-selected CLI flags, recommended model, warnings) |
| `src/localspace/system/toolchain.py` | Zero-sudo standalone binary bootstrapper for `uv` (Astral GitHub releases) and portable `ffmpeg`/`ffprobe` (BtbN static builds) |
| `src/localspace/system/telemetry.py` | Lightweight sampler + fixed-length `deque` history powering TopBar and Hardware Doctor sparklines |
| `src/localspace/recipes/schema.py` | Strict Pydantic v2 schema for `Recipe`, `InstallSpec`, `PatchRule`, `GitHubReleaseSpec`, `ModelSpec`, `InputFieldSpec`, `LaunchModeSpec` |
| `src/localspace/recipes/loader.py` | Discovers built-in YAML recipes (`recipes/builtin/*.yaml`), overlays user recipes from `~/.localspace/recipes/`, validates/imports remote URLs, and scaffolds new templates |
| `src/localspace/engine/installer.py` | Atomic multi-step installer supporting `github_release`, `python_git`, and `python_pkg` strategies with requirements filtering, auto-patching, `--no-build-isolation` self-heal retry, and verification |
| `src/localspace/engine/models.py` | Shared Local Model Vault supporting `huggingface_hub` (`hf_hub_download` / `snapshot_download`) and resumable HTTP `Range` downloads |
| `src/localspace/engine/process.py` | Async `ProcessSupervisor` with free-port probing, regex & HTTP health readiness detection, streaming log ring buffers, and clean OS process-group cleanup (`killpg` on Linux, `taskkill /F /T` on Windows) |
| `src/localspace/engine/media.py` | Pure-terminal 24-bit TrueColor Unicode half-block (`▀`) image renderer (with RGBA alpha checkerboard compositing) and 16-bit WAV RMS waveform renderer |
| `src/localspace/runners/` | Self-contained helper scripts copied into hybrid Spaces (`faster_whisper_runner.py`, `kokoro_tts_runner.py`, `demucs_runner.py`, `upscale_cutout_runner.py`) emitting `LOCALSPACE_OUTPUT:<path>` markers |
| `src/localspace/tui/` | Full Textual 8.x application: 3 themes (`tokyo-night`, `catppuccin-mocha`, `high-contrast`), 4 main tabs, and 4 interactive modals (`InstallModal`, `RunnerModal`, `ChatModal`, `HelpModal`) |
| `src/localspace/cli/` | Typer + Rich CLI mirroring all TUI operations for terminal power users and scripting |

---

## Hardware-to-Backend Resolution Matrix

### PyTorch CUDA Wheel Selection (`resolve_compute_plan`)

LocalSpace inspects **both** the NVIDIA driver's max supported CUDA version (`nvidia-smi` banner) **and** the GPU's hardware compute capability (`compute_cap`):

| Detected Hardware | Selected Wheel Index | ONNX Package | Rationale |
|---|---|---|---|
| NVIDIA GPU, `compute_cap >= 7.5`, Driver CUDA `>= 12.8` (incl. Blackwell RTX 50-series `sm_120`) | `https://download.pytorch.org/whl/cu128` | `onnxruntime-gpu` | Full Blackwell & modern Ada/Ampere/Turing support |
| NVIDIA GPU, `compute_cap < 7.5` (Maxwell/Pascal/Volta `sm_50..70`), Driver CUDA `>= 12.6` | `https://download.pytorch.org/whl/cu126` | `onnxruntime-gpu` | Preserves kernel support dropped from newer `cu128+` builds |
| NVIDIA GPU, Driver CUDA `12.6`–`12.7` | `https://download.pytorch.org/whl/cu126` | `onnxruntime-gpu` | Matches driver max CUDA |
| NVIDIA GPU, Driver CUDA `12.4`–`12.5` | `https://download.pytorch.org/whl/cu124` | `onnxruntime-gpu` | Matches driver max CUDA |
| NVIDIA GPU, Driver CUDA `12.1`–`12.3` | `https://download.pytorch.org/whl/cu121` | `onnxruntime-gpu` | Matches driver max CUDA |
| NVIDIA GPU, Driver CUDA `11.8`–`12.0` | `https://download.pytorch.org/whl/cu118` | `onnxruntime-gpu` | Legacy driver CUDA 11.8 compatibility |
| No NVIDIA GPU, Driver CUDA `< 11.8`, or `--cpu` flag | `https://download.pytorch.org/whl/cpu` | `onnxruntime` | Fast optimized CPU fallback |

### VRAM Tiers

| Tier | VRAM Range | Typical Auto-Tuning |
|---|---|---|
| `cpu` | No CUDA GPU | `--cpu`, `--always-cpu`, `-ngl 0`, INT8 / small models |
| `low` | `< 6 GB` | `--lowvram`, `--always-low-vram`, `--tile 256`, `int8_float16`, 3B Q4_K_M |
| `medium` | `6 GB – 10.9 GB` | `--normalvram`, `--tile 512`, `float16`, `-ngl 99`, 7B Q4_K_M |
| `high` | `11 GB – 21.9 GB` | `--normalvram`, `float16`, larger context windows (`-c 16384`) |
| `ultra` | `>= 22 GB` | `--highvram`, un-tiled upscaling (`--tile 0`), 14B+ models, no CPU offload |

---

## Zero-Error Installation Pipeline

Every `python_git` / `python_pkg` Space follows a strict 6-stage pipeline engineered to eliminate the most common ML installation failures:

1. **Pre-Flight & Toolchain Auto-Bootstrap:** Verifies free disk space, ensures `uv` and `ffmpeg` (if required) exist (auto-downloading portable builds to `~/.localspace/bin/` when missing), and checks `git`.
2. **Source Fetch & Auto-Patch:** Performs a shallow `git clone --depth 1` (or `git pull --ff-only`) and applies declarative `PatchRule` fixes (e.g., generating `torchmcubes.py` backed by `PyMCubes` for TripoSR).
3. **Isolated Standalone Python Provisioning:** Runs `uv venv --python <exact_version> --seed`. Even if the user has Python 3.13 globally, a Space needing Python 3.10 receives a clean standalone CPython 3.10 automatically.
4. **Hardware-Pinned Runtime Install First:** Installs PyTorch (`--index-url <torch_index_url>`) and/or ONNX Runtime (`onnxruntime-gpu` with clean CPU fallback) *before* upstream project requirements.
5. **Filtered Requirements + Self-Heal Retry:** Generates `.localspace-<reqs>.txt` stripping `skip_packages` and hardcoded PyTorch index lines, then runs `uv pip install` with `--extra-index-url <torch_index_url> --index-strategy unsafe-best-match`. If a package fails due to build isolation (e.g. a C/CUDA extension expecting `torch` at build time), automatically retries with `--no-build-isolation`. Supports `editable_no_deps` for repos whose `pyproject.toml` hardcodes a single CUDA build (such as ACE-Step 1.5).
6. **Post-Install Smoke Test Verification:** Runs `verify_command` inside the isolated environment to confirm imports and CUDA visibility before marking `state.json` as `installed` and `verified: true`.

For `github_release` Spaces (e.g. `llama-cpp`), the installer queries GitHub Releases, dynamically selects the highest CUDA build `<= driver_cuda_version` (or CPU build), fetches any matching companion `cudart-*` archive, extracts executables and shared libraries side-by-side (configuring `LD_LIBRARY_PATH` on Linux), and verifies `--version`.
