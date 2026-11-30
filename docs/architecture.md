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
        Schema["schema.py\nStrict Pydantic v2 Models · 9 Categories"]
        Loader["loader.py\n55 Built-ins + Fork/Custom ~/.localspace/recipes/*.yaml"]
    end

    subgraph Settings["Layered Configuration (localspace.state)"]
        GlobalCfg["AppConfig\nTheme · CUDA/Torch Overrides · Tokens · Mirrors · Paths"]
        SpaceCfg["SpaceSettings & LaunchProfiles\nPer-Space Port/Host/Backend/Args/Env/Presets"]
    end

    subgraph Engine["Execution Engine (localspace.engine)"]
        Inst["installer.py\nAtomic uv venv · Torch Lock · Patches · Releases"]
        Models["models.py\nResumable HF Hub/Mirror & HTTP Range Model Vault"]
        Proc["process.py\nCross-platform ProcessSupervisor · Port Allocator"]
        Media["media.py\nTrueColor Half-Block Images · WAV Waveforms"]
    end

    User --> System
    User --> Recipes
    User --> Settings
    User --> Engine
    Compat --> Schema
    Compat --> Settings
    Inst --> Tool
    Inst --> Compat
    Inst --> Settings
    Proc --> Models
    Proc --> Settings
```

---

## Module Map

| Package / File | Responsibility |
|---|---|
| `src/localspace/http.py` | Resilient HTTP client with exponential-backoff retries, atomic `Range`-resumable streaming downloads, proxy & `github_token` support, and friendly GitHub/HuggingFace error reporting |
| `src/localspace/paths.py` | Cross-platform paths (`~/.localspace` or `LOCALSPACE_HOME`), mtime-cached custom `models_dir_override`/`outputs_dir_override`, strict `space_id`/`safe_subpath` traversal guards, atomic file writes, venv resolution, and deduplicated managed `PATH` environment |
| `src/localspace/state.py` | Crash-safe atomic Pydantic persistence for `AppConfig`, `SpaceSettings`, named `LaunchProfile`s, JSON export/import (secret-redacted), and per-Space `state.json` with Python executable integrity checks |
| `src/localspace/system/probe.py` | Parallel `ThreadPoolExecutor` system inspection: OS pretty name, streaming `/proc/cpuinfo`, `psutil` RAM, ancestor-safe `disk_usage`, concurrent `nvidia-smi` multi-GPU query + CUDA driver parsing, toolchain detection |
| `src/localspace/system/compat.py` | Table-driven `ComputePlan` (honoring `torch_index_override`, `backend_override`, `vram_tier_override`, Blackwell/legacy warnings), `resolve_space_compute_plan()`, and `CompatibilityReport` |
| `src/localspace/system/toolchain.py` | Zero-sudo streaming low-RAM atomic bootstrapper for `uv` and portable `ffmpeg`/`ffprobe` |
| `src/localspace/system/telemetry.py` | `slots=True` lightweight sampler tracking CPU, RAM, and primary highest-VRAM NVIDIA GPU with resettable cache |
| `src/localspace/recipes/schema.py` | Strict Pydantic v2 schema covering 9 categories (`llm`, `image`, `vision`, `video`, `speech`, `audio`, `3d`, `ocr`, `agents`), `PatchRule`, `GitHubReleaseSpec` (archives & single binaries), `ModelSpec`, `InputFieldSpec`, and `LaunchModeSpec` |
| `src/localspace/recipes/loader.py` | Process-cached 55 built-in YAML recipes overlaid with fresh user recipes from `~/.localspace/recipes/`, 1-click `fork_recipe()`, bounded URL import, and atomic scaffolding |
| `src/localspace/engine/installer.py` | Atomic multi-step installer with PyTorch version constraint locking (`.localspace-torch-constraints.txt`), per-Space Python/Git/pip overrides, PEP 503 requirements filtering, zip-slip-safe streaming extraction, single-binary GitHub releases, staging swaps, auto-patching, `--no-build-isolation` self-heal retry, and verification |
| `src/localspace/engine/models.py` | Shared Local Model Vault with fast `os.scandir` sizing, `select_model_for_space()` (honoring pinned default models), custom `HF_ENDPOINT` mirror support, and resumable HTTP `Range` downloads |
| `src/localspace/engine/process.py` | Async `ProcessSupervisor` layering Global + Recipe + Per-Space + LaunchProfile env/args/host/port, template expansion in `launch.env`, per-space launch locks, Windows-safe free-port probing, optional `auto_open_browser`, regex & HTTP health readiness detection, concurrent `stop_all`, and non-blocking cross-platform process-tree termination |
| `src/localspace/engine/media.py` | Resize-first 24-bit TrueColor Unicode half-block (`▀`) image renderer (<1 ms on 4K images) and strided `array('h')` WAV waveform renderer |
| `src/localspace/runners/` | 10 self-contained domain runners (`faster_whisper`, `kokoro_tts`, `demucs`, `upscale_cutout`, `transformers_chat`, `diffusers_studio`, `vision_tasks`, `audio_tasks`, `ocr`, `agent`) emitting `LOCALSPACE_OUTPUT:<path>` markers |
| `src/localspace/tui/` | Full Textual 8.x application: 3 themes (`tokyo-night`, `catppuccin-mocha`, `high-contrast`), 5 tabs including the 3-pane Category Rail browser & Global `SettingsView`, and 5 interactive modals (`InstallModal`, `RunnerModal`, `ChatModal`, `SpaceSettingsModal`, `HelpModal`) |
| `src/localspace/cli/` | Typer + Rich CLI mirroring all TUI operations (`doctor`, `list --grouped`, `info`, `favorite`, `install`, `run --profile`, `uninstall`, `config`, `models`, `recipes`) |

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

For `github_release` Spaces (e.g. `llama-cpp` archives or `koboldcpp` single-file executables), the installer queries GitHub Releases, supports declarative per-platform `asset_patterns` and `single_binary: true`, dynamically selects the highest CUDA build `<= driver_cuda_version` (or CPU build), fetches any matching companion `cudart-*` archive, stages executables and shared libraries atomically (configuring `LD_LIBRARY_PATH` on Linux), and verifies `--version`.
