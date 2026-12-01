<div align="center">

# ✦ LocalSpace

**105 open-source local AI & ML Spaces — auto-detected, zero-error installed, deeply customizable, and launched directly from your terminal.**

[![CI](https://github.com/Aure0/localspace/actions/workflows/ci.yml/badge.svg)](https://github.com/Aure0/localspace/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.6.0-7aa2f7.svg)](CHANGELOG.md)
[![Spaces](https://img.shields.io/badge/curated%20spaces-105%20across%209%20categories-9ece6a.svg)](docs/spaces-catalog.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-7aa2f7.svg)](https://www.python.org/downloads/)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20Windows-9ece6a.svg)](#installation)
[![License: MIT](https://img.shields.io/badge/license-MIT-bb9af7.svg)](LICENSE)

*Think of **LocalSpace** as the AI/ML auto-installer power of **Visions of Chaos** combined with a local, open-source **HuggingFace Spaces** hub — wrapped in a fast, accessible, modern terminal interface.*

![LocalSpace v0.6.0 3-Pane Interactive TUI Hub](docs/assets/tui-spaces.png)

[Installation](#installation) · [Quick Start](#quick-start) · [105 Spaces (9 Categories)](#105-curated-local-ai-spaces-9-categories) · [Settings & Profiles](docs/settings.md) · [Troubleshooting](#troubleshooting) · [Full Documentation](docs/README.md)

</div>

---

## ✨ Why LocalSpace?

Installing open-source AI/ML projects locally usually means juggling mismatched Python versions, broken PyTorch CUDA wheels, missing `ffmpeg`, C++ compiler crashes (`torchmcubes`), conflicting `requirements.txt` pins, and cryptic CUDA OOM errors.

**LocalSpace automates all of it in one terminal tool:**

- **🔍 Deep Hardware & Version Auto-Detection** — Parallel hardware probing (~25 ms) detects OS, architecture, CPU (AVX2 / AVX-512), RAM, free disk, NVIDIA GPUs via `nvidia-smi`, VRAM, GPU compute capability (`sm_61` through Blackwell `sm_120`), driver max CUDA version, and toolchain (`uv`, `git`, `ffmpeg`).
- **🛡️ Zero-Error Isolated Environments** — Uses [`uv`](https://docs.astral.sh/uv/) to download the exact required standalone Python version (`3.10` / `3.11` / `3.12`) per Space, installs and constraint-locks hardware-matched PyTorch (`cu128`..`cu118`/`cpu`) and ONNX Runtime wheels first, strips conflicting pins from upstream `requirements.txt`, applies declarative auto-patches, supports git submodules & single-binary prebuilt GitHub releases (`llama.cpp`, `KoboldCpp`), and auto-fetches static portable `ffmpeg` with zero `sudo`/Admin rights.
- **📚 105 Curated Local AI Spaces across 9 Categories** — Consumer-hardware-friendly picks (explicitly tuned for **8 GB VRAM + 32 GB RAM** GPUs & CPU laptops) spanning **LLMs & Chat**, **Image Gen**, **Vision & Edit**, **Video & Motion**, **Speech & Voice**, **Audio & Music**, **3D Generation**, **Docs & OCR**, and **Agents & RAG** — **104 of 105** launch full standalone desktop Studio WebUIs with 100% unique default ports!
- **🎛️ Full Global + Per-Space Settings & Launch Profiles (Zero Code Edits)** — Dedicated **Settings Tab (`5`)**, **Per-Space Settings Modal (`s`)**, and **`localspace config` CLI** let you customize ports, bind hosts, compute backend, VRAM tier, pinned models, extra CLI flags, custom env vars, Python/Git/pip overrides, HuggingFace mirrors/tokens, custom storage folders, named **Launch Profiles** (`Fast Draft`, `High Quality`, `CPU Safe`), and 1-click **Fork to Custom YAML**.
- **🖥️ 3-Pane Terminal-First UX + Accessibility** — Browse by **Category Rail** (`All Spaces`, `★ Favorites`, `✓ Installed`, + 9 categories), filter by **Hardware Fit**, sort instantly, preview TrueColor images & WAV waveforms right in the terminal, and switch themes (`t`) between **Tokyo Night**, **Catppuccin Mocha**, and **High Contrast (WCAG AAA)**.

![LocalSpace Global Settings Tab](docs/assets/tui-settings.png)

---

## 📦 Installation

> **Need the complete platform-by-platform guide (Ubuntu, Fedora, Arch, Windows 10/11, WSL2, custom storage paths)?** See [`docs/installation.md`](docs/installation.md).

### Prerequisites

| Requirement | Notes |
|---|---|
| **OS** | Linux (`x86_64` / `arm64`) or Windows 10 / 11 (`x64`) |
| **Python** | Python **3.10+** (only needed to run LocalSpace itself; `uv` auto-downloads standalone Python versions for every AI Space!) |
| **Git** | Required for Git-based AI Spaces (`ComfyUI`, `Fooocus`, `SD WebUI Forge`, `IC-Light`, `Applio`, `Fish Speech`, `SadTalker`, `TripoSG`, etc.) |
| **NVIDIA GPU (Optional)** | Standard up-to-date NVIDIA GPU driver. **No full CUDA Toolkit (`nvcc`), Docker, Node.js, or Visual Studio C++ Build Tools required** — LocalSpace fetches prebuilt CUDA wheels & runtime libraries automatically. CPU-only systems work out of the box too! |
| **`uv` & `ffmpeg`** | Auto-bootstrapped into `~/.localspace/bin/` on demand with zero `sudo`/Admin rights. |

### Option 1: Install with `uv` (Recommended — Fastest)

First install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) if you don't already have it:

**Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then install **LocalSpace** directly from GitHub:

```bash
uv tool install git+https://github.com/Aure0/localspace.git
```

Ensure `uv`'s tool bin directory is on your `PATH` (restart your terminal after running):

```bash
uv tool update-shell
```

### Option 2: Install with `pipx`

```bash
pipx install git+https://github.com/Aure0/localspace.git
```

### Option 3: Install from Source (Developers & Contributors)

**Linux:**
```bash
git clone https://github.com/Aure0/localspace.git
cd localspace
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"

# Run directly from the venv:
.venv/bin/localspace doctor
# Or expose globally in editable mode:
uv tool install --editable .
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/Aure0/localspace.git
cd localspace
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"

# Run directly from the venv:
.venv\Scripts\localspace.exe doctor
# Or expose globally in editable mode:
uv tool install --editable .
```

### Verify Your Installation

Run the built-in System Doctor to confirm hardware detection, PyTorch wheel matching, and toolchain health:

```bash
localspace doctor
localspace doctor --bootstrap   # Optional: pre-install managed uv & portable ffmpeg
```

---

## ⚡ Quick Start

### Launch the Full-Screen Interactive TUI Hub

```bash
localspace
# Short alias also installed:
lspace
```

Choose a starting theme or preview CPU mode directly:

```bash
localspace tui --theme high-contrast
localspace tui --theme catppuccin-mocha
localspace tui --cpu
```

### Or Use Direct CLI Subcommands

```bash
# 1. Inspect detected hardware, NVIDIA driver, CUDA wheel match & tools
localspace doctor

# 2. Browse all 105 curated Spaces grouped by category, or filter by fit/category/favorites
localspace list --grouped
localspace list --category 3d
localspace list --fit cpu_friendly --sort name

# 3. Star Favorites & customize Global or Per-Space settings without editing code
localspace favorite llama-cpp --on
localspace config set default_host 0.0.0.0
localspace config space set comfyui port 8899
localspace config space set comfyui extra_args "--preview-method auto"
localspace config profile save llama-cpp "Fast Draft" --vram-tier low --args "--ctx-size 4096"

# 4. Install & run any Space cleanly in its own isolated environment
localspace install mesh-optimizer-3d
localspace run mesh-optimizer-3d
localspace run llama-cpp --profile "Fast Draft"

# 5. Manage local model weights & fork/import YAML recipes
localspace models list
localspace recipes fork comfyui
localspace recipes add https://example.com/my-space.yaml
```

### TUI Keyboard Shortcuts

| Key | Action |
|---|---|
| `1` – `5` | Switch tabs: **Spaces** · **Running** · **Hardware** · **Models** · **Settings** |
| `↑` `↓` or `j` `k` | Navigate Spaces catalog |
| `/` | Focus instant search bar |
| `f` | Toggle `★` Favorite on selected Space |
| `s` | Open `⚙` Per-Space Settings & Launch Profiles modal |
| `i` | Jump to `✓ Installed` Spaces filter |
| `t` | Cycle Theme (**Tokyo Night** → **Catppuccin Mocha** → **High Contrast**) |
| `r` | Refresh catalog, hardware & settings |
| `?` | Open Shortcuts & Accessibility Help modal |
| `Esc` | Close active modal |
| `q` | Quit LocalSpace (cleanly terminates managed child processes) |

---

## 🚀 105 Curated Local AI Spaces (9 Categories)

| Category | Count | Included Local AI Spaces |
|---|---:|---|
| 💬 **LLMs & Chat** (`llm`) | 6 | `llama-cpp` · `koboldcpp` · `text-generation-webui` · `open-webui` · `aider-chat` · `transformers-chat` |
| 🎨 **Image Gen** (`image`) | 15 | `comfyui` · `fooocus` · `sd-webui-forge` · `sdnext` · `invokeai` · `diffusers-studio` · `illusion-diffusion` · `instruct-pix2pix` · `controlnet-studio` · `ic-light-relight` · `flux-schnell-studio` · `sdxl-lightning-studio` · `neural-style-studio` · `pbr-texture-studio` · `svg-vector-studio` |
| 👁 **Vision & Edit** (`vision`) | 15 | `upscale-cutout` · `iopaint` · `depth-anything-v2` · `sam2-studio` · `florence2-vision` · `clip-interrogator` · `codeformer-restore` · `yolo-vision` · `ddcolor-colorize` · `marigold-vision` · `depth-pro-studio` · `grounding-dino-studio` · `moondream-vision` · `smolvlm2-video` · `photo-denoise-deblur` |
| 🎬 **Video & Motion** (`video`) | 14 | `liveportrait` · `wangp` · `framepack` · `ltx-video` · `matanyone` · `rife-interpolate` · `sadtalker-studio` · `musetalk-lipsync` · `echomimic-avatar` · `video-depth-anything` · `cotracker3-motion` · `raft-optical-flow` · `video-upscale-studio` · `animatediff-studio` |
| 🎙 **Speech & Voice** (`speech`) | 14 | `faster-whisper` · `kokoro-tts` · `f5-tts` · `chatterbox-tts` · `piper-tts` · `whisperx` · `dia-dialogue` · `applio-rvc` · `seed-vc-studio` · `fish-speech-studio` · `cosyvoice-studio` · `parler-tts-studio` · `orpheus-tts-studio` · `silero-vad-studio` |
| 🎵 **Audio & Music** (`audio`) | 14 | `ace-step` · `demucs` · `musicgen-studio` · `audio-separator` · `deepfilternet` · `bark-audio` · `stable-audio-open` · `audioldm2-sfx` · `mmaudio-foley` · `tangoflux-sfx` · `basic-pitch-midi` · `audiosr-upscale` · `voicefixer-restore` · `clap-audio-search` |
| 🧊 **3D Generation** (`3d`) | 12 | `triposr` · `hunyuan3d-2` · `trellis-3d` · `dust3r` · `stable-fast-3d` · `triposg-3d` · `shap-e-3d` · `zero123plus-multiview` · `dsine-normals-3d` · `nerfstudio-splat` · `depth-to-3d-scene` · `mesh-optimizer-3d` |
| 📄 **Docs & OCR** (`ocr`) | 10 | `docling` · `marker-pdf` · `surya-ocr` · `paddleocr-studio` · `markitdown` · `pix2text-math` · `smoldocling-ocr` · `easyocr-studio` · `rapidocr-studio` · `trocr-handwriting` |
| 🤖 **Agents & RAG** (`agents`) | 5 | `smolagents-studio` · `kotaemon-rag` · `browser-use` · `open-interpreter` · `local-deep-research` |

👉 See **[`docs/spaces-catalog.md`](docs/spaces-catalog.md)** for the full table of all **105 Spaces** with VRAM/RAM requirements, CPU speed badges, unique default ports, install strategies, and launch modes — and **[`docs/settings.md`](docs/settings.md)** for customizing every Space & creating Launch Profiles!

---

## 🔧 Troubleshooting

> For the complete issue-by-issue handbook, see [`docs/troubleshooting.md`](docs/troubleshooting.md).

### 1. `localspace: command not found` after installation
Your user tool bin directory isn't on `PATH` yet.
- **Linux**: Add `~/.local/bin` to your shell profile or run `uv tool update-shell`, then open a new terminal:
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  ```
- **Windows (PowerShell)**: Run `uv tool update-shell`, then close and reopen PowerShell / Windows Terminal.

### 2. NVIDIA GPU not detected (stuck in CPU Mode)
LocalSpace probes GPUs via `nvidia-smi`.
1. Run `nvidia-smi` directly in your terminal. If it fails or isn't found, install or update the official [NVIDIA GPU Driver](https://www.nvidia.com/drivers).
2. Check that your driver reports **CUDA Version 11.8 or higher** in `nvidia-smi` (older drivers fall back to CPU automatically).
3. On **WSL2**, install the NVIDIA driver on the **Windows host** (never install a separate Linux driver inside WSL2) — `nvidia-smi` is exposed automatically inside WSL2.
4. Run `localspace doctor` to confirm detection.

### 3. PyTorch CUDA errors on older GPUs (GTX 10-series / Volta) or RTX 50-series (Blackwell)
LocalSpace handles both automatically:
- **RTX 50-series (`sm_120`)** automatically selects PyTorch `cu128` wheels (ensure driver supports CUDA 12.8+).
- **GTX 10-series / Titan V (`sm_50..70`)** automatically clamps to `cu126`/`cu124` for full kernel compatibility.
- If you upgraded your GPU or NVIDIA driver after installing a Space, run:
  ```bash
  localspace install <space-id> --reinstall
  ```

### 4. Out of VRAM (CUDA OOM) or low RAM
- LocalSpace automatically injects `--lowvram`, `--offload_to_cpu`, tiled upscaling, or quantized `Q4_K_M` models based on detected VRAM.
- If another app (browser, game, another AI Space) is occupying VRAM, stop running Spaces in the **Running** tab (`2`) or force CPU execution:
  ```bash
  localspace run <space-id> --cpu
  ```

### 5. `git` or `ffmpeg` missing errors
- **`ffmpeg`**: Run `localspace doctor --bootstrap` (or click **⚡ Bootstrap Missing Tools** on the Hardware tab `3`) to auto-download static portable `ffmpeg` into `~/.localspace/bin/` without sudo/admin.
- **`git`**:
  - Ubuntu/Debian: `sudo apt install git`
  - Fedora: `sudo dnf install git`
  - Arch: `sudo pacman -S git`
  - Windows: `winget install --id Git.Git -e`

### 6. Windows path / spaces in username / storage location
Some upstream AI projects dislike spaces in paths or long paths on Windows, or you may want large models stored on a secondary SSD (`D:\LocalSpace`):
- Set `LOCALSPACE_HOME` before launching:
  ```powershell
  # Windows PowerShell (persistent)
  setx LOCALSPACE_HOME "D:\LocalSpace"
  ```
  ```bash
  # Linux (~/.bashrc or ~/.zshrc)
  export LOCALSPACE_HOME="/mnt/fast-ssd/localspace"
  ```
- On Windows, enable Long Paths if a deeply nested Git repo fails to clone:
  ```powershell
  # Run in an elevated PowerShell window:
  New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
  ```

### 7. HuggingFace / GitHub rate limits or gated models
Set tokens directly via Settings Tab (`5`) or the CLI without editing config files:
```bash
localspace config set huggingface_token hf_your_token_here
localspace config set github_token ghp_your_token_here
# Optional HuggingFace mirror:
localspace config set hf_endpoint https://hf-mirror.com
```

### 8. Inspecting install/runtime logs & repairing a broken Space
Every install and server run writes a complete log under `~/.localspace/logs/`:
```bash
ls ~/.localspace/logs/
# Repair or cleanly reinstall any Space:
localspace install <space-id> --reinstall --verbose
```

---

## 📚 Documentation

LocalSpace maintains living documentation in [`docs/`](docs/README.md) that is updated alongside every release:

- **[Documentation Home](docs/README.md)** — Index & living-docs map
- **[Installation Guide](docs/installation.md)** — Linux, Windows, WSL2, NVIDIA drivers, storage layout, upgrades
- **[TUI User Guide](docs/tui-guide.md)** — 5-tab, 3-pane Category Rail tour, themes, accessibility & previews
- **[Settings & Launch Profiles Guide](docs/settings.md)** — Global Settings, Per-Space overrides, Launch Profiles, Fork YAML & JSON backup
- **[CLI Reference](docs/cli-reference.md)** — Every subcommand, flag, and JSON output schema
- **[55 Curated Spaces Catalog](docs/spaces-catalog.md)** — Complete categorized guide across all 9 AI categories
- **[Recipe Authoring Guide](docs/recipe-authoring.md)** — Add any open-source AI/ML project in YAML
- **[Architecture & Internals](docs/architecture.md)** — System design, PyTorch CUDA matrix, zero-error engine & layered settings
- **[Troubleshooting Handbook](docs/troubleshooting.md)** — Full symptom-by-symptom diagnostics
- **[Contributing](CONTRIBUTING.md)** & **[Changelog](CHANGELOG.md)**

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
