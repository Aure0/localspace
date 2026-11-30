# Changelog

All notable changes to **LocalSpace** are documented in this file.

This project adheres to [Semantic Versioning](https://semver.org/) and updates its
documentation in [`docs/`](docs/README.md) alongside every feature, recipe, or CLI change.

## [Unreleased]

### Optimized & Hardened
- **Parallel Hardware Probing (`system/probe.py`)**: Runs `nvidia-smi` banner/CSV queries, `nvcc`, and `uv`/`git`/`ffmpeg` tool checks concurrently via `ThreadPoolExecutor`, streams `/proc/cpuinfo` block-0 only, and walks disk ancestors for non-existent custom `LOCALSPACE_HOME` paths.
- **Resilient HTTP Layer (`localspace/http.py`)**: Shared exponential-backoff retry client with atomic HTTP `Range` resumable downloads and actionable GitHub/HuggingFace rate-limit/auth errors.
- **PyTorch Constraint Locking (`engine/installer.py`)**: Pins exact installed `torch`/`torchvision`/`torchaudio` versions into `.localspace-torch-constraints.txt` before installing upstream requirements so PyPI can never overwrite CUDA wheels with CPU wheels.
- **Streaming Low-RAM & Traversal-Safe Extraction**: Stream-copies archives (`shutil.copyfileobj`) into atomic staging directories with Zip-Slip, symlink-escape, and strict `space_id`/`safe_subpath` validation.
- **Crash-Safe Atomic Persistence (`state.py`, `paths.py`)**: All JSON and YAML state writes use temp-file + `os.replace()`; `load_space_state` verifies the venv Python executable exists; `build_managed_env` deduplicates `PATH`.
- **50× Faster Terminal Image Previews (`engine/media.py`)**: Resizes RGBA images *before* alpha-checkerboard compositing (<1 ms on 4K images), closes PIL handles deterministically, and uses fast strided `array('h')` RMS WAV waveforms.
- **Lag-Free TUI & Non-Blocking Supervision (`tui/`, `engine/process.py`)**: Cached in-memory space state & lowercase search index (zero disk I/O per keystroke), built-in recipe LRU cache, per-space async start locks, concurrent `stop_all`, non-blocking Windows `taskkill`, `ChatModal` health-timeout guard & task cleanup, dragged-file quote stripping, and cached Spandrel/rembg sessions in `upscale_cutout_runner.py`.
- **CI Polish**: Upgraded workflow actions (`checkout@v5`, `setup-uv@v6` with `pyproject.toml` cache glob) for clean zero-warning cross-platform runs.

## [0.1.0] - 2026-11-30

### Added
- **System Hardware & Compute Auto-Detection** (`localspace.system`):
  - Cross-platform detection for Linux and Windows (OS, CPU model/cores/AVX2/AVX-512, RAM, Disk, NVIDIA GPUs via `nvidia-smi`, compute capability, driver max CUDA, and toolchain).
  - Automatic PyTorch CUDA wheel resolver (`cu128`, `cu126`, `cu124`, `cu121`, `cu118`, `cpu`) with Blackwell (`sm_120+`) and legacy Maxwell/Pascal/Volta (`sm_50..70`) handling.
  - Zero-sudo auto-bootstrapper for `uv` and static portable `ffmpeg` into `~/.localspace/bin/`.
  - Live non-blocking CPU / RAM / GPU / VRAM telemetry sampler with rolling sparkline histories.
- **Zero-Error Installer & Engine** (`localspace.engine`):
  - Isolated per-Space environments powered by `uv` standalone Python versions (`3.10` / `3.11` / `3.12`).
  - Hardware-pinned PyTorch & ONNX Runtime installation with automatic requirements filtering and declarative zero-error repo patching.
  - Prebuilt GitHub Release binary installer with dynamic CUDA version matching and companion `cudart` runtime extraction.
  - Resumable HuggingFace Hub & HTTP `Range` Local Model Vault (`~/.localspace/models/`).
  - Cross-platform `ProcessSupervisor` with automatic free-port allocation, readiness regex/HTTP health probing, and clean process-tree termination.
  - Terminal media previewers: 24-bit TrueColor half-block (`▀`) image rendering and WAV audio amplitude waveforms.
- **Curated Starter Top 10 Local AI Spaces** (`localspace.recipes.builtin`):
  - `llama-cpp`, `comfyui`, `fooocus`, `faster-whisper`, `kokoro-tts`, `ace-step`, `demucs`, `liveportrait`, `upscale-cutout`, and `triposr`.
  - Extensible declarative YAML recipe system with CLI scaffolding (`recipes new`), validation (`recipes validate`), and URL/file importing (`recipes add`).
- **Interactive Textual TUI Hub** (`localspace.tui`):
  - Four-tab dashboard (**Spaces**, **Running**, **Hardware**, **Models**), instant search, category/installed filters, and keyboard + mouse navigation.
  - Three persisted themes: **Tokyo Night**, **Catppuccin Mocha**, and **High Contrast (WCAG Accessible)**.
  - Hybrid launch modals: live install progress, dynamic terminal form runner with inline media previews, streaming local LLM terminal chat, and keyboard help overlay.
- **Direct CLI (`localspace` / `lspace`)** (`localspace.cli`):
  - Full Typer + Rich subcommands: `tui`, `doctor`, `list`, `info`, `install`, `run`, `uninstall`, `models`, and `recipes`.
- **Full Documentation Suite & CI**:
  - Detailed `README.md`, complete `docs/` guide set, `CONTRIBUTING.md`, and cross-platform Linux + Windows GitHub Actions CI.
