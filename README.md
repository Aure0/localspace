<div align="center">

# ✦ LocalSpace

**Open-source local AI/ML Spaces — auto-detected, zero-error installed, and launched directly from your terminal.**

[![CI](https://github.com/Aure0/localspace/actions/workflows/ci.yml/badge.svg)](https://github.com/Aure0/localspace/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-7aa2f7.svg)](https://www.python.org/downloads/)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20Windows-9ece6a.svg)](#installation)
[![License: MIT](https://img.shields.io/badge/license-MIT-bb9af7.svg)](LICENSE)

*Think of **LocalSpace** as the AI/ML auto-installer power of **Visions of Chaos** combined with a local, open-source **HuggingFace Spaces** hub — wrapped in a fast, accessible, modern terminal interface.*

![LocalSpace Interactive TUI Hub](docs/assets/tui-spaces.png)

[Installation](#installation) · [Quick Start](#quick-start) · [Starter 10 Spaces](#starter-top-10-local-ai-spaces) · [Troubleshooting](#troubleshooting) · [Full Documentation](docs/README.md)

</div>

---

## ✨ Why LocalSpace?

Installing open-source AI/ML projects locally usually means juggling mismatched Python versions, broken PyTorch CUDA wheels, missing `ffmpeg`, C++ compiler crashes (`torchmcubes`), conflicting `requirements.txt` pins, and cryptic CUDA OOM errors.

**LocalSpace automates all of it in one terminal tool:**

- **🔍 Deep Hardware & Version Auto-Detection** — Automatically detects OS, architecture, CPU (AVX2 / AVX-512), RAM, free disk, NVIDIA GPUs via `nvidia-smi`, VRAM, GPU compute capability (`sm_61` through Blackwell `sm_120`), driver max CUDA version, and installed toolchain (`uv`, `git`, `ffmpeg`).
- **🛡️ Zero-Error Isolated Environments** — Uses [`uv`](https://docs.astral.sh/uv/) to download the exact required standalone Python version (`3.10` / `3.11` / `3.12`) per Space, pins hardware-matched PyTorch (`cu128` / `cu126` / `cu124` / `cu121` / `cu118` / `cpu`) and ONNX Runtime wheels first, strips conflicting pins from upstream `requirements.txt`, applies declarative auto-patches (e.g., replacing TripoSR's fragile C++ `torchmcubes` build with a prebuilt `PyMCubes` shim), and auto-fetches static portable `ffmpeg` without admin/sudo.
- **🎯 Hardware-Aware Smart Defaults** — Every Space displays a real-time compatibility badge (`● Runs Great`, `▲ Tight Fit`, `◐ CPU Mode`, `✖ Needs GPU`) and automatically picks ideal VRAM flags (`--lowvram`, `--cpu`, `-ngl`, `--offload_to_cpu`) and GGUF/ONNX model tiers.
- **🖥️ Hybrid Terminal-First UX** — Chat with local LLMs (`llama.cpp`), transcribe audio (`Faster-Whisper`), synthesize speech (`Kokoro-82M`), separate song stems (`Demucs`), and upscale/remove backgrounds (`Real-ESRGAN & BiRefNet`) **directly inside the terminal** with 24-bit TrueColor inline image previews and Unicode audio waveforms — or launch & supervise full WebUIs (**ComfyUI**, **Fooocus**, **ACE-Step**, **LivePortrait**, **TripoSR**) with live log streaming and automatic free-port allocation.
- **♿ Accessible & Themeable** — Full keyboard + mouse parity, plus instant theme cycling (`t`) between **Tokyo Night**, **Catppuccin Mocha**, and **High Contrast (WCAG AAA)**.
- **🧩 Declarative YAML Recipes** — Easily expand beyond the first 10 Spaces by dropping a `.yaml` file into `~/.localspace/recipes/` or running `localspace recipes add <url>`.

---

## 📦 Installation

> **Need the complete platform-by-platform guide (Ubuntu, Fedora, Arch, Windows 10/11, WSL2, custom storage paths)?** See [`docs/installation.md`](docs/installation.md).

### Prerequisites

| Requirement | Notes |
|---|---|
| **OS** | Linux (`x86_64` / `arm64`) or Windows 10 / 11 (`x64`) |
| **Python** | Python **3.10+** (only needed to run LocalSpace itself; `uv` auto-downloads standalone Python versions for every AI Space!) |
| **Git** | Required for Git-based AI Spaces (`ComfyUI`, `Fooocus`, `ACE-Step`, `LivePortrait`, `TripoSR`) |
| **NVIDIA GPU (Optional)** | Standard up-to-date NVIDIA GPU driver. **You do NOT need the full CUDA Toolkit (`nvcc`) or Visual Studio C++ Build Tools** — LocalSpace fetches prebuilt CUDA wheels & runtime libraries automatically. CPU-only systems work out of the box too! |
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
```

Optionally pre-install portable `ffmpeg` and `uv` into `~/.localspace/bin/` right away:

```bash
localspace doctor --bootstrap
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

# 2. Browse all curated Local AI Spaces & compatibility badges
localspace list
localspace list --category speech

# 3. Inspect hardware fit, auto-tuned flags, and models for any Space
localspace info comfyui

# 4. Install any Space cleanly into its own isolated environment
localspace install kokoro-tts
localspace install llama-cpp --with-default-model

# 5. Run in Native Terminal mode or supervised WebUI mode
localspace run kokoro-tts
localspace run llama-cpp --mode webui
localspace run faster-whisper --arg input_file=./podcast.mp3 --arg format=srt

# 6. Manage local model weights & reclaim disk space
localspace models list
localspace models download llama-cpp qwen25-7b-q4
localspace models rm llama-cpp qwen25-7b-q4

# 7. Expand LocalSpace with custom or community YAML recipes
localspace recipes new my-ai-app
localspace recipes validate ~/.localspace/recipes/my-ai-app.yaml
localspace recipes add https://example.com/my-space.yaml
```

### TUI Keyboard Shortcuts

| Key | Action |
|---|---|
| `1` `2` `3` `4` | Switch tabs: **Spaces** · **Running** · **Hardware** · **Models** |
| `↑` `↓` or `j` `k` | Navigate Spaces catalog |
| `/` | Focus instant search bar |
| `i` | Toggle **Installed Only** filter |
| `t` | Cycle Theme (**Tokyo Night** → **Catppuccin Mocha** → **High Contrast**) |
| `?` | Open Shortcuts & Accessibility Help modal |
| `Esc` | Close active modal |
| `q` | Quit LocalSpace (cleanly terminates managed child processes) |

---

## 🚀 Starter Top 10 Local AI Spaces

| # | Space ID | Project | Category | Strategy | Launch Modes |
|---|---|---|---|---|---|
| 1 | `llama-cpp` | **llama.cpp Studio** | 💬 LLM & Chat | Prebuilt Release (+ `cudart`) | Terminal Chat + WebUI |
| 2 | `comfyui` | **ComfyUI** | 🧩 Image & Video | `uv` Py 3.12 + Git + PyTorch | Managed WebUI |
| 3 | `fooocus` | **Fooocus SDXL** | 🎨 Image Gen | `uv` Py 3.10 + Git + PyTorch/ONNX | Managed WebUI |
| 4 | `faster-whisper` | **Faster-Whisper** | 🎙 Speech-to-Text | `uv` Py 3.11 + CTranslate2 + FFmpeg | Terminal Studio + WebUI |
| 5 | `kokoro-tts` | **Kokoro-82M TTS** | 🗣 Voice & TTS | `uv` Py 3.11 + ONNX Runtime | Terminal Studio + WebUI |
| 6 | `ace-step` | **ACE-Step 1.5** | 🎵 Music Gen | `uv` Py 3.11 + Git (decoupled PyTorch) | Managed WebUI |
| 7 | `demucs` | **Demucs** | 🎚 Stem Separation | `uv` Py 3.11 + PyTorch + FFmpeg | Terminal Studio |
| 8 | `liveportrait` | **LivePortrait** | 🎬 Portrait Video | `uv` Py 3.10 + Git + PyTorch/ONNX/FFmpeg | Managed WebUI + Terminal |
| 9 | `upscale-cutout` | **Real-ESRGAN & BiRefNet** | ✨ Vision & Upscale | `uv` Py 3.11 + Spandrel + Rembg | Terminal (Inline Preview) + WebUI |
| 10 | `triposr` | **TripoSR 3D** | 🧊 Image-to-3D | `uv` Py 3.11 + Git + PyMCubes shim | Managed WebUI + Terminal |

See [`docs/spaces-catalog.md`](docs/spaces-catalog.md) for full VRAM/RAM tiers, auto-tuned flags, model lists, and zero-error patches for each Space.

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

### 7. HuggingFace rate limits or gated models
Set a free [HuggingFace access token](https://huggingface.co/settings/tokens) via environment variable or `~/.localspace/config.json`:
```bash
export HF_TOKEN="hf_your_token_here"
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
- **[TUI User Guide](docs/tui-guide.md)** — Visual tour of tabs, modals, themes, accessibility & previews
- **[CLI Reference](docs/cli-reference.md)** — Every subcommand, flag, and JSON output schema
- **[Starter 10 Spaces Catalog](docs/spaces-catalog.md)** — Hardware tiers, models, flags & patches per Space
- **[Recipe Authoring Guide](docs/recipe-authoring.md)** — Add any open-source AI/ML project in YAML
- **[Architecture & Internals](docs/architecture.md)** — System design, PyTorch CUDA matrix, zero-error engine
- **[Troubleshooting Handbook](docs/troubleshooting.md)** — Full symptom-by-symptom diagnostics
- **[Contributing](CONTRIBUTING.md)** & **[Changelog](CHANGELOG.md)**

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
