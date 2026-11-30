# Changelog

All notable changes to **LocalSpace** are documented in this file.

This project adheres to [Semantic Versioning](https://semver.org/) and updates its
documentation in [`docs/`](docs/README.md) alongside every feature, recipe, or CLI change.

## [0.2.1] - 2026-11-30

### Improved (Studio-Grade TUI & CLI Visual Polish)
- **Zero-Tofu Cross-Platform Typography**: Replaced raw color emojis across every TUI tab, header, category rail, catalog item, modal, and Rich CLI table with universal single-width BMP geometric glyphs (`✦ ★ ✓ ▸ ◈ ◎ ▶ ♪ ♫ ◇ ▤ ❖ ◆ ↗ ⬇ ↻ ✕ ■ ⚙ ✎`) that align cleanly on Windows PowerShell 5.1, Windows Terminal, Linux, and macOS.
- **Bespoke 1-Row Flat Pill Buttons & Hairline Rounded Inputs**: Replaced Textual's default 3-row beveled buttons and thick half-block input borders with sleek 1-row flat pill buttons, refined legible disabled states, and clean hairline rounded `Input`, `Select`, and `TextArea` fields with subtle focus highlights.
- **Native `border-title` / `border-subtitle` Card Framing**: Upgraded all 3 catalog panes, Inspector cards, Hardware meters (with full-width progress bars & live subtitles), Running console, Model Vault zebra table, Global Settings cards, and all 5 modals (`SpaceSettingsModal`, `RunnerModal`, `HelpModal`, `InstallModal`, `ChatModal`) to native rounded titled frames inspired by `btop` and `lazygit`.
- **Smooth Prose Reflow & Balanced Responsive Layout**: Automatically unwraps hard YAML line breaks inside Inspector descriptions (`_reflow_prose()`), splits primary launch pills from management controls so buttons never clip, adds load-aware semantic colors to TopBar CPU/RAM/VRAM telemetry, instantly syncs the TopBar theme indicator (`watch_theme`), and fits all Footer shortcuts cleanly even on compact `116×32` terminals.

### Fixed
- **Windows / `uv tool install` Wheel Build**: Removed duplicate `[tool.hatch.build.targets.wheel.force-include]` entries in `pyproject.toml` that triggered `ValueError: A second file is being added to the wheel archive at the same path: localspace/runners/__init__.py` during `uv tool install git+...`, and added permanent `uv build --wheel` + archive integrity checks to GitHub Actions CI across Linux and Windows.

## [0.2.0] - 2026-11-30

### Added
- **55 Curated Local AI Spaces across 9 Categories** (expanded from 10 → **55**):
  - **💬 LLMs & Chat (6)**: `llama-cpp`, `koboldcpp`, `text-generation-webui`, `open-webui`, `aider-chat`, `transformers-chat`
  - **🎨 Image Gen (7)**: `comfyui`, `fooocus`, `sd-webui-forge`, `sdnext`, `invokeai`, `diffusers-studio`, `illusion-diffusion`
  - **👁 Vision & Edit (8)**: `upscale-cutout`, `iopaint`, `depth-anything-v2`, `sam2-studio`, `florence2-vision`, `clip-interrogator`, `codeformer-restore`, `yolo-vision`
  - **🎬 Video & Motion (6)**: `liveportrait`, `wangp`, `framepack`, `ltx-video`, `matanyone`, `rife-interpolate`
  - **🎙 Speech & Voice (7)**: `faster-whisper`, `kokoro-tts`, `f5-tts`, `chatterbox-tts`, `piper-tts`, `whisperx`, `dia-dialogue`
  - **🎵 Audio & Music (6)**: `ace-step`, `demucs`, `musicgen-studio`, `audio-separator`, `deepfilternet`, `bark-audio`
  - **🧊 3D Generation (5)**: `triposr`, `hunyuan3d-2`, `trellis-3d`, `dust3r`, `stable-fast-3d`
  - **📄 Docs & OCR (5)**: `docling`, `marker-pdf`, `surya-ocr`, `paddleocr-studio`, `markitdown`
  - **🤖 Agents & RAG (5)**: `smolagents-studio`, `kotaemon-rag`, `browser-use`, `open-interpreter`, `local-deep-research`
- **6 Reusable Hybrid Domain Runners** (`src/localspace/runners/`): `transformers_chat_runner.py`, `diffusers_studio_runner.py`, `vision_tasks_runner.py`, `audio_tasks_runner.py`, `ocr_runner.py`, and `agent_runner.py` supporting native terminal forms, inline TrueColor/WAV previews, and Gradio WebUIs.
- **Single-Binary GitHub Release Support**: Declarative `single_binary` & `asset_patterns` in `GitHubReleaseSpec` (enabling zero-compile prebuilt binaries like `LostRuins/koboldcpp` across Linux & Windows CUDA/CPU).
- **Comprehensive Global Settings, Per-Space Overrides & Launch Profiles** (`state.py`, `paths.py`, `http.py`, `compat.py`, `installer.py`, `models.py`, `process.py`):
  - **Global Settings**: theme, default sort/fit filter, telemetry interval, default host, auto-open browser, auto-download default model, global CPU force, `torch_index_override`, `CUDA_VISIBLE_DEVICES`, custom `models_dir_override` / `outputs_dir_override`, `HF_TOKEN`, `GITHUB_TOKEN`, `HF_ENDPOINT` mirror, `HTTP_PROXY`, and portable JSON export/import (secret-redacted by default).
  - **Per-Space Settings**: `★` Favorite, custom port/host, backend & VRAM tier override, pinned default model, extra CLI launch args, custom env vars, Python version override, Git ref override, extra pip packages, custom output dir, auto-open browser override, and unlimited named **Launch Profiles** (`Fast Draft`, `High Quality`, `CPU Safe`, or custom presets).
  - **1-Click Recipe Forking**: `fork_recipe()` (`✎ Fork YAML` / `localspace recipes fork <id>`) copies any built-in Space recipe into `~/.localspace/recipes/<id>.yaml`.
- **Upgraded 5-Tab, 3-Pane TUI**:
  - Left **Category Rail** with live counts (`All Spaces`, `★ Favorites`, `✓ Installed`, and all 9 categories).
  - Instant search + **Hardware Fit** filter (`All`, `Runs Great`, `CPU-Friendly`, `Compatible`) + **Sort** selector (`Category`, `Best Fit`, `Name`, `Installed`).
  - Dedicated **Tab `5` (`⚙ Settings`)** with sticky Save/Reset bar and **`SpaceSettingsModal` (`s`)** with quick profile templates and inline Inspector Profile switcher.
  - Batch-mounted async `ListView` updates (`await clear() + extend()`) for lag-free filtering across 55+ Spaces.
- **Expanded CLI**: `localspace list --grouped/--fit/--sort/--favorites/--search`, `localspace favorite`, `localspace recipes fork`, `localspace run --profile`, and full `localspace config` (`show/set/unset/reset/export/import`, `space`, `profile`).
- **Updated Living Documentation**: Added [`docs/settings.md`](docs/settings.md), expanded [`docs/spaces-catalog.md`](docs/spaces-catalog.md) to all 55 Spaces across 9 categories, refreshed [`README.md`](README.md), [`docs/tui-guide.md`](docs/tui-guide.md), [`docs/cli-reference.md`](docs/cli-reference.md), and captured updated high-DPI TUI screenshots.

### Optimized & Hardened (carried from pre-0.2.0 polish)
- Parallel `ThreadPoolExecutor` hardware probing (~25 ms), exponential-backoff resumable HTTP client, PyTorch version constraint locking (`.localspace-torch-constraints.txt`), Zip-Slip/symlink-safe streaming archive extraction, atomic JSON/YAML writes, 50× faster resize-first TrueColor image previews, strided `array('h')` WAV waveforms, non-blocking Windows/Linux process-tree termination, and expanded template variable expansion inside `launch.env`.

## [0.1.0] - 2026-11-30

### Added
- Initial release of **LocalSpace** with parallel hardware/CUDA detection, PyTorch wheel resolver, zero-sudo `uv`/`ffmpeg` bootstrapper, 10 starter Local AI Spaces, 4-tab Textual TUI (3 themes including WCAG High Contrast), Typer CLI, living `docs/`, and cross-platform Linux + Windows CI.
