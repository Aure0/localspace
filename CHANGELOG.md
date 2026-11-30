# Changelog

All notable changes to **LocalSpace** are documented in this file.

This project adheres to [Semantic Versioning](https://semver.org/) and updates its
documentation in [`docs/`](docs/README.md) alongside every feature, recipe, or CLI change.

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
