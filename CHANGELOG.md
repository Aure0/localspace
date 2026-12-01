# Changelog

All notable changes to **LocalSpace** are documented in this file.

This project adheres to [Semantic Versioning](https://semver.org/) and updates its
documentation in [`docs/`](docs/README.md) alongside every feature, recipe, or CLI change.

## [0.6.0] - 2026-12-01

### Added (Expansion Wave 3: 90 → **105 Curated Local AI Spaces**)
- **🎬 Video, Talking Heads, Lip-Sync & VFX (+8 → 14 total)** (`video_vfx_runner.py` + official WebUIs):
  - `sadtalker-studio` (**SadTalker Talking Photo**): Official `OpenTalker/SadTalker` WebUI with declarative host/port patch, automatic safetensors checkpoint download, and zero Windows `basicsr` compile traps.
  - `musetalk-lipsync` (**MuseTalk Real-Time Lip-Sync**): Official `TMElyralab/MuseTalk` real-time dubbing/lip-sync WebUI with native host/port flags and stripped TensorFlow bloat.
  - `echomimic-avatar` (**EchoMimic Audio Portrait**): Official `antgroup/echomimic` audio & landmark-driven portrait animation WebUI with automatic weights download.
  - `video-depth-anything` (**Video Depth Anything Studio**): Official `DepthAnything/Video-Depth-Anything` temporal depth WebUI using its built-in OpenCV fallback (skipping `decord`/`xformers` for clean Windows installs).
  - `cotracker3-motion` (**Meta CoTracker3 Motion Tracker**): Offline & Online dense N×N grid tracking across occlusions with VFX trail MP4 overlay & 2D trajectory `.csv` export.
  - `raft-optical-flow` (**RAFT Optical Flow VFX — VoC Classic**): Native TorchVision RAFT Large & Small optical flow color-wheels, Side-by-Side VFX plates, heatmaps & vector quiver overlays.
  - `video-upscale-studio` (**Real-ESRGAN Video Upscaler — VoC Classic**): Frame-by-frame Spandrel FP16 tiled 2x/4x upscaling across 4 official models with lossless FFmpeg audio passthrough.
  - `animatediff-studio` (**AnimateDiff-Lightning Studio**): ByteDance 2/4/8-step AnimateDiff-Lightning + 6 official Camera MotionLoRAs (Zoom In/Out, Pan Left/Right, Tilt Up/Down) tuned for 8 GB VRAM.
- **🧊 3D, Multi-View, Gaussian Splatting & Mesh Processing (+7 → 12 total)** (`studio_3d_runner.py`):
  - `triposg-3d` (**TripoSG High-Fidelity 3D**): Rectified-flow single-image 3D mesh synthesis (`VAST-AI/TripoSG`) with declarative lazy `diso` patch (zero `nvcc` required on Windows), BRIA RMBG, PyMeshLab face reduction & interactive 3D viewer.
  - `shap-e-3d` (**OpenAI Shap-E Text & Image-to-3D**): Clean pure-PyTorch replacement for `nvdiffrast`-blocked `InstantMesh` — Text-to-3D AND Image-to-3D vertex-colored `.glb`/`.ply` meshes + 360° GIFs in ~4 GB VRAM.
  - `zero123plus-multiview` (**Zero123++ 6-View Turntable**): Consistent 6-angle 3D turnaround sheet + auto-sliced individual PNG gallery & `.zip` export in FP16.
  - `dsine-normals-3d` (**DSINE Surface Normals Studio**): CVPR 2024 razor-sharp surface normal estimation with camera FOV control & Before/After slider.
  - `nerfstudio-splat` (**Nerfstudio & Splatfacto 3DGS**): Guided training (`splatfacto` / `nerfacto` / `neus-facto`), `.ply`/mesh export & 1-click live interactive 3D viewer dashboard.
  - `depth-to-3d-scene` (**Photo-to-3D Point Cloud & Mesh**): Lift any single photo into an interactive vertex-colored `.glb` relief mesh & `.ply` point cloud with flying-edge pruning (GPU & CPU fast).
  - `mesh-optimizer-3d` (**3D Asset Inspector & Remesher**): Instant 100% CPU Trimesh + PyMeshLab studio for topology inspection, hole closing, Quadric Edge Collapse decimation, Taubin smoothing, unit normalization & GLB/OBJ/STL/PLY conversion.

## [0.5.0] - 2026-12-01

### Added (Expansion Wave 2: 75 → **90 Curated Local AI Spaces**)
- **🎙 Speech, Voice Cloning & RVC (+7 → 14 total)** (`speech_pro_runner.py` + official WebUIs):
  - `applio-rvc` (**Applio RVC Voice Conversion**): Official `IAHispano/Applio` WebUI for RVC voice conversion, RMVPE/FCPE pitch extraction, FAISS index blending, and custom voice training (strips platform-specific NVIDIA/onnxruntime pins cleanly).
  - `seed-vc-studio` (**Seed-VC Zero-Shot Voice & Singing**): Official `Plachtaa/seed-vc` V1 (Voice & Singing) + V2 (Voice & Style) zero-shot converter from a 1–10s clip with declarative host/port binding.
  - `fish-speech-studio` (**Fish Speech 1.5 Voice Studio**): Official `fishaudio/fish-speech` pinned to `v1.5.1` with ungated `fish-speech-1.5` auto-download and Windows-clean dependencies (skipping `pyaudio`).
  - `cosyvoice-studio` (**Fun-CosyVoice 2 Multilingual TTS**): Official `FunAudioLLM/CosyVoice` with automatic shallow git submodule cloning (`Matcha-TTS`) and ungated `CosyVoice2-0.5B` auto-download.
  - `parler-tts-studio` (**Parler-TTS Voice Designer**): Plain-English voice persona designer (`parler-tts-mini-v1.1` 34 speakers, `mini-expresso`, `mini-v1`) with 1-click narrator/podcast/ASMR presets.
  - `orpheus-tts-studio` (**Orpheus 3B Expressive TTS**): Pure-PyTorch BF16 + CPU-offloaded SNAC 24 kHz studio (fits in 8 GB VRAM, zero vLLM needed!) defaulting to ungated `unsloth/orpheus-3b-0.1-ft` with 8 voices and 1-click `<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>` chips.
  - `silero-vad-studio` (**Silero VAD & Smart Audio Cutter**): Real-time CPU silence remover exporting clean WAV, timestamped `.srt`, Audacity labels, and `.zip` split clips (zero `torchcodec` DLL dependencies).
- **🎵 Music, Foley SFX, Restoration & MIDI (+8 → 14 total)** (`audio_music_runner.py` + official `MMAudio`):
  - `stable-audio-open` (**Stable Audio Open 1.0 Studio**): Up to 47s 44.1 kHz stereo music & soundscapes via native Diffusers `StableAudioPipeline` with FP16 model offload.
  - `audioldm2-sfx` (**AudioLDM 2 Text-to-SFX & Music**): Ungated CVSSP diffusion (`audioldm2`, `audioldm2-music`, `audioldm2-large`) in FP16 with model offload.
  - `mmaudio-foley` (**MMAudio Video-to-Audio Foley**): Official `hkchengrex/MMAudio` WebUI installed cleanly with PyAV binary wheels (skipping fragile `torchcodec` DLLs on Windows).
  - `tangoflux-sfx` (**TangoFlux Ultra-Fast 44.1kHz SFX**): Ungated 44.1 kHz stereo rectified-flow SFX up to 30s in ~3s on 8 GB VRAM.
  - `basic-pitch-midi` (**Spotify Basic Pitch Audio-to-MIDI**): Polyphonic transcription on Python 3.10 ONNX (zero TensorFlow!) with visual Piano-Roll PNG & instant synthesized audio playback.
  - `audiosr-upscale` (**AudioSR 48kHz Super-Resolution**): Reconstruct 8–16 kHz audio to crisp 48 kHz Hi-Fi with Before/After spectrogram proof.
  - `voicefixer-restore` (**VoiceFixer Speech Restoration**): All-in-one denoise, dereverb & declip across 3 modes with Before/After spectrograms.
  - `clap-audio-search` (**LAION CLAP Audio Tagger**): Zero-shot CLIP-for-Audio classifier with custom English labels, 1-click Genre/Instrument/Foley/Mood presets, confidence bars & JSON export.
- **Engine Upgrade (`schema.py`, `installer.py`)**: Added declarative `git_submodules: true` support (`--recurse-submodules --shallow-submodules`) for upstream repositories that depend on vendored git submodules.

## [0.4.0] - 2026-12-01

### Added (Expansion Wave 1: 55 → **75 Curated Local AI Spaces**)
- **🎨 Image Gen & Editing (+8 → 15 total)** (`creative_image_runner.py` + official `IC-Light`):
  - `instruct-pix2pix` (**InstructPix2Pix Studio**): Natural-language photo editing (`timbrooks/instruct-pix2pix` + `MagicBrush`), Text/Image CFG, sampler switcher, Before/After slider, FP16 model offload.
  - `controlnet-studio` (**ControlNet Multi-Mode Studio**): 6 structural modes (Canny, Depth, Scribble, Lineart, SoftEdge HED, OpenPose) with live control-map preview, guidance window sliders, and switchable SD 1.5 checkpoints.
  - `ic-light-relight` (**IC-Light AI Relighting**): Official `lllyasviel/IC-Light` upstream WebUI with declarative host/port patches and both Foreground (`webui`) and Background-Conditioned (`webui_bg`) relighting modes.
  - `flux-schnell-studio` (**FLUX.1 Schnell 8GB Studio**): Tuned for 8 GB VRAM + 32 GB RAM via BF16 sequential CPU offload + tiled VAE; defaults to ungated Apache-2.0 `Shuttle-3.1 Aesthetic` & `FLUX.1-Lite 8B` (plus official `FLUX.1-schnell` option).
  - `sdxl-lightning-studio` (**SDXL-Lightning Studio**): ByteDance 2/4/8-step full 1024px SDXL Txt2Img & Img2Img studio with Euler Trailing scheduling and model CPU offload.
  - `neural-style-studio` (**Neural Style & DeepDream — VoC Classic**): Pure-PyTorch VGG19 Gatys style transfer (with YCbCr color preservation & Before/After slider) + multi-octave DeepDream feature explorer.
  - `pbr-texture-studio` (**PBR & Seamless Texture Studio**): Circular `Conv2d` seamless tileable texture generator (with 2×2 seam preview) + Marigold v1.1 Albedo/Normal/Roughness/Metallic/Height `.zip` PBR pack extractor.
  - `svg-vector-studio` (**VTracer SVG Vectorizer**): Rust-powered CPU raster-to-SVG studio with 5 presets, all 11 official spline/clustering parameters, and live native SVG preview.
- **👁 Vision, Restoration & Science (+7 → 15 total)** (`vision_science_runner.py`):
  - `ddcolor-colorize` (**DDColor Photo Colorizer**): Wraps `piddnad/DDColor` cleanly with zero external `basicsr` pip deps, 4 official HuggingFace models, Lab saturation boost, and Before/After slider.
  - `marigold-vision` (**Marigold Dense Vision Suite**): Native Diffusers Depth v1.1 (16-bit export), Surface Normals v1.1, Intrinsic Lighting & PBR Appearance with ensemble uncertainty & optional fast TAESD VAE.
  - `depth-pro-studio` (**Apple Depth Pro Metric Depth**): Real-world depth in meters + EXIF-free focal length (35mm eq & FOV), 16-bit millimeter PNG, and pure-NumPy colorized 3D `.ply` point cloud export.
  - `grounding-dino-studio` (**Grounding DINO Open-Vocab**): Zero-shot text-prompted object detection via pure-PyTorch `transformers` (zero C++/CUDA builds on Windows) with auto-cropped objects gallery & JSON export.
  - `moondream-vision` (**Moondream2 Vision AI**): 1.9B local VLM (`rev 2025-06-21`) with Captioning, Visual Q&A + Reasoning toggle, Object Detection boxes, and Point Localization crosshairs.
  - `smolvlm2-video` (**SmolVLM2 Image & Video AI**): Compact 256M–2.2B multimodal image & video understanding with pure OpenCV uniform keyframe sampling (zero `decord` wheel headaches on Windows).
  - `photo-denoise-deblur` (**SCUNet & SwinIR Photo Restoration**): VoC Classic blind denoising & JPEG artifact removal via Spandrel with 8 official KAIR/SwinIR weights, live download progress, and tiled 8 GB VRAM inference.
- **📄 Docs, Math & Scientific OCR (+5 → 10 total)** (`ocr_runner.py`):
  - `pix2text-math` (**Pix2Text Math & Doc OCR**): Open-source Mathpix alternative for equations, layouts, and tables with live Markdown/KaTeX rendering.
  - `smoldocling-ocr` (**IBM SmolDocling-256M OCR**): Ultra-compact 256M VLM (<1 GB VRAM, Apache-2.0 — modern replacement for deprecated Texify) extracting full pages, LaTeX formulas, tables, code, and charts.
  - `easyocr-studio` (**EasyOCR 80+ Language Studio**): Multi-language scene & document OCR with polygon overlay and CSV/JSON export.
  - `rapidocr-studio` (**RapidOCR Ultra-Fast ONNX**): Millisecond offline PP-OCRv4 on CPU with zero PyTorch required.
  - `trocr-handwriting` (**Microsoft TrOCR Handwriting**): Cursive/handwritten & printed OCR with automatic OpenCV horizontal-projection multi-line page segmentation.

### Fixed & Hardened
- **100% Unique Default Ports Across All 75 Spaces**: Deduplicated 13 pre-existing port overlaps across legacy Spaces (`7894`–`7906`) and assigned Wave 1 Spaces `7910`–`7929`, permanently enforced by automated CI tests.
- **Non-Cancelling Coalesced TUI ListView Rebuilds (`app.py`, `running_view.py`)**: Replaced `@work(exclusive=True)` mid-flight cancellation on `#space-list` and `#running-list` with a busy/pending coalescing loop, preventing Textual `CancelledError` DOM-pruning races as the catalog scales to 75–105+ Spaces.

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
