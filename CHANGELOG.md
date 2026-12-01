# Changelog

All notable changes to **LocalSpace** are documented in this file.

This project adheres to [Semantic Versioning](https://semver.org/) and updates its
documentation in [`docs/`](docs/README.md) alongside every feature, recipe, or CLI change.

## [0.3.1] - 2026-12-01

### Fixed
- **Stopping a Space Never Exits LocalSpace (`process.py`, `running_view.py`, `app.py`)**:
  - Replaced `asyncio.StreamReader.readline()` with a chunked 4 KB `\r`+`\n` stream reader (`iter_stream_lines()`), eliminating asyncio's 64 KB `LimitOverrunError` crash on long carriage-return (`tqdm`) download progress bars — which previously re-raised into Textual and closed the entire app when clicking `■ Stop`.
  - Replaced direct `taskkill` termination with `psutil`-based descendant-only tree termination that explicitly protects LocalSpace's own PID and parent shell, plus `CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP` on Windows subprocesses.
  - Made `RunningView.refresh_processes()` async (`@work(exclusive=True)` with `await lv.clear(); await lv.extend(...)`) and wrapped all TUI lifecycle handlers in defensive error guards.

### Added & Improved
- **Instant, Verbose Feedback on Every Action Button (`action_modal.py`, `app.py`, `installer.py`, `space_detail.py`, `running_view.py`, `hardware_view.py`)**:
  - Clicking **✕ Remove**, **⬇ Download** (Model Vault / Space Inspector), or **⚡ Bootstrap Tools** now immediately opens a sleek live **`ActionProgressModal`** showing an elapsed timer, real `ProgressBar`, deleted file counts & MB/GB freed (handling Windows read-only `.git` files cleanly), and scrollable timestamped logs.
  - Clicking **↗ Launch Studio** immediately opens **Tab 2 (`▶ Running`)** at t=0 and streams every startup step live (model download → Studio runner sync → Gradio check → server launch → ready → standalone window opened).
  - Buttons show instant in-place states (`⏳ Launching…`, `⏳ Stopping…`, `⏳ Removing…`, `⏳ Scanning…`).
- **Real-Time Download Progress Everywhere (`installer.py`, `models.py`, `_studio_kit.py`, `install_modal.py`)**:
  - **Installations**: Chunked `\r`+`\n` streaming for live `git clone --progress`, live speed/ETA progress for GitHub release downloads, and a live network-speed download heartbeat during multi-GB `uv pip install` (PyTorch/CUDA wheels), displayed in a dedicated live status line inside `InstallModal`.
  - **Model Vault & Auto-Downloads**: Custom HuggingFace Hub `tqdm` bridge + HTTP resumable speed/ETA reporting streaming exact `%`, `MB / GB`, `MB/s`, and `ETA`.
  - **Inside Every Running Studio**: Enabled live `tqdm` / HuggingFace Hub progress in piped Studio subprocesses + shared `download_with_progress()` with in-place Studio console & Gradio progress bar updates.

## [0.3.0] - 2026-12-01

### Added (Full Standalone HuggingFace-Spaces / VoC Studio Architecture)
- **Full Creator-Grade Local Studios Across 54/55 Spaces**: Upgraded all 31 previously terminal-only Spaces to launch dedicated, interactive Gradio Studio WebUIs by default (`↗ Launch Studio`) with drag-and-drop file/image/audio/video uploaders, full creator & Visions-of-Chaos parameters, playable media outputs, download buttons, and zero manual file-path typing (while retaining `▶ Terminal CLI` as a secondary mode):
  - **Face Restore Studio (`codeformer-restore`)**: GFPGAN v1.4, GFPGAN v1.3, CodeFormer (with fidelity weight `w` slider), RestoreFormer, and tiled Real-ESRGAN x2/x4 background upscaling — plus OpenCV face detection, feathered elliptical paste-back, Lab color matching, interactive Before/After `ImageSlider`, detected faces gallery, and PNG/JPG/WEBP export.
  - **Suno Bark Generative Audio Studio (`bark-audio`)**: 130+ multilingual speaker presets across 13 languages, 1-click expression tag chips (`[laughter]`, `[laughs]`, `[sighs]`, `[music]`, `[gasps]`, `♪ ... ♪`, etc.), Semantic/Coarse/Fine temperature sliders, Min EOS probability, automatic long-form sentence chunking (>13s) with configurable silence gap, reproducible seeds, and Low-VRAM CPU offload.
  - **All Other Vision, Audio, Speech, Video, Document/OCR & Agent Studios**: Rebuilt `vision_tasks_runner.py` (SAM 2.1 click-to-segment + auto-everything, Florence-2 all 10 tasks + bbox overlays, CLIP Interrogator, YOLO11), `audio_tasks_runner.py` (MusicGen, Chatterbox TTS voice cloning, Piper TTS, WhisperX alignment/diarization, UVR Audio Separator, DeepFilterNet3), `demucs_runner.py` (multi-stem players), `ocr_runner.py` (Docling, Marker PDF, Surya OCR, PaddleOCR, MarkItDown), `agent_runner.py` (SmolAgents, Browser-Use, Open Interpreter, Aider AI Coder), `video_tasks_runner.py` (LTX-Video T2V/I2V, RIFE 2x/4x/8x interpolation), plus upgraded `upscale_cutout_runner.py`, `kokoro_tts_runner.py`, `faster_whisper_runner.py`, `diffusers_studio_runner.py`, and `transformers_chat_runner.py`.
- **Shared Studio Framework (`src/localspace/runners/_studio_kit.py`)**: Gives every Studio a unified Tokyo Night dark theme, live-updating **Real-Time Space Logs & Runtime Console** (teeing stdout/stderr + download progress + timings + GPU/CPU telemetry), **1-click Open Outputs Folder** button, and Gradio 4/5/6 compatibility.
- **Standalone Desktop App Window Launcher (`src/localspace/engine/browser.py`)**: Automatically opens launched Spaces in a clean standalone app window (`msedge.exe --app=<url>` / `chrome` / `brave` with browser fallback), controlled via `auto_open_browser` (now enabled by default) and `open_in_app_window` in Global Settings (`Tab 5`) and CLI (`localspace config`).
- **Ultra-Verbose Installation & Auto-Return Flow (`installer.py`, `install_modal.py`)**: Timestamped step headers, full hardware/CUDA/URL diagnostics, live `git clone --progress` and filtered `uv pip install -v` resolution/download/package streams, post-install Python/PyTorch/Gradio/CUDA runtime report, persistent log files (`~/.localspace/logs/install-<id>.log`), live elapsed timer, and an automatic 3-second return to the Space's page on success (with **`⏸ Inspect Logs`** pause option).
- **Automatic Runner Sync & One-Time Gradio Self-Heal (`process.py`)**: Launching any previously installed v0.2 Space automatically syncs the newest Studio runner + `_studio_kit.py` and installs `gradio` into its venv if missing.

### Fixed
- **Critical `RunnerModal` Silent No-Op Bug**: Fixed `self._running` colliding with Textual's internal `MessagePump._running` attribute in `RunnerModal` and `SpaceDetailPanel`, which previously caused clicking `▶ Run Space` to do nothing silently.
- **Rich Markup Swallowing Field Labels**: Escaped dynamic `InputFieldSpec` labels in `RunnerModal` with `Text(...)` so brackets like `[laughter]` and `[music]` render verbatim instead of disappearing as Rich markup tags.
- **Premature Ready Detection**: Fixed Studio launch ready signal timing so standalone windows only open once Gradio/uvicorn has actually bound its port.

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
