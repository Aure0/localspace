# Installation Guide

This guide covers installing **LocalSpace** on **Linux**, **Windows 10/11**, and **WSL2**, configuring NVIDIA GPU acceleration cleanly, customizing storage paths, upgrading, and cleanly uninstalling.

---

## 1. System Requirements

- **Operating System:**
  - **Linux:** Any modern 64-bit distribution (`x86_64` or `arm64`) — Ubuntu 22.04/24.04+, Debian 12+, Fedora 39+, Arch Linux, Pop!_OS, etc.
  - **Windows:** Windows 10 (build 19041+) or Windows 11 (`x64`). Recommend [**Windows Terminal**](https://apps.microsoft.com/detail/9n0dx20hk701) for crisp 24-bit TrueColor rendering, Unicode icons, and inline image previews.
- **Python:** Python 3.10, 3.11, or 3.12 (required only for installing LocalSpace itself; every AI Space automatically receives its own standalone Python version managed by `uv`).
- **Disk Space:**
  - LocalSpace itself: ~50 MB.
  - Installed AI Spaces & models: plan for **10–50 GB** depending on how many Spaces and model checkpoints you install.
- **GPU (Optional):**
  - **NVIDIA GPU (CUDA):** Any GTX/RTX/Quadro/Tesla/Blackwell GPU with a driver supporting CUDA 11.8+.
  - **CPU-only:** Fully supported for CPU-fast Spaces (`llama-cpp`, `faster-whisper`, `kokoro-tts`, `demucs`, `upscale-cutout`) and supported in CPU fallback mode for heavier generative Spaces.

---

## 2. Installing Prerequisites

### Linux (Ubuntu / Debian)
```bash
sudo apt-get update
sudo apt-get install -y git curl python3
```

### Linux (Fedora)
```bash
sudo dnf install -y git curl python3
```

### Linux (Arch)
```bash
sudo pacman -S --needed git curl python
```

### Windows 10 / 11 (PowerShell)
```powershell
# Install Git (if not already installed)
winget install --id Git.Git -e --source winget

# Install uv (ultra-fast Python & environment manager)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
> Close and reopen your terminal after installing `git` or `uv` so the updated `PATH` takes effect.

### Installing `uv` on Linux
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env" 2>/dev/null || export PATH="$HOME/.local/bin:$PATH"
```

---

## 3. Installing LocalSpace

### Method A: `uv tool install` (Recommended)

Installs `localspace` and its short alias `lspace` into an isolated tool environment accessible globally from any directory:

```bash
uv tool install git+https://github.com/Aure0/localspace.git
uv tool update-shell
```

### Method B: `pipx`

```bash
pipx install git+https://github.com/Aure0/localspace.git
```

### Method C: Developer / Editable Install from Source

```bash
git clone https://github.com/Aure0/localspace.git
cd localspace
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
```

To also expose `localspace` / `lspace` globally while developing locally:

```bash
uv tool install --editable . --force
```

---

## 4. NVIDIA GPU & CUDA Setup (Zero Toolkit Required)

Unlike many manual AI guides, **LocalSpace does NOT require installing the multi-gigabyte CUDA Toolkit (`nvcc`) or Visual Studio C++ Build Tools.**

1. Install or update your standard **NVIDIA Graphics Driver**:
   - **Windows:** Install the latest Game Ready or Studio Driver from [nvidia.com/drivers](https://www.nvidia.com/drivers).
   - **Linux:** Use your distribution's NVIDIA driver package (e.g., `sudo ubuntu-drivers install` on Ubuntu) or NVIDIA's official driver installer.
   - **WSL2:** Install the NVIDIA driver on your **Windows host** only — WSL2 automatically exposes `/usr/lib/wsl/lib/nvidia-smi`.
2. Verify driver visibility:
   ```bash
   nvidia-smi
   ```
3. Run `localspace doctor` to see the exact PyTorch wheel index (`cu128`, `cu126`, `cu124`, `cu121`, `cu118`, or `cpu`) that LocalSpace automatically selects for your card and driver.

---

## 5. Customizing Storage Directory (`LOCALSPACE_HOME`)

By default, LocalSpace stores all isolated environments, downloaded models, outputs, and logs in `~/.localspace` (chosen deliberately to avoid spaces in Windows `AppData` paths that break upstream ML scripts):

```
~/.localspace/
├── bin/          # Auto-bootstrapped uv, portable ffmpeg & ffprobe
├── config.json   # Theme, default host, HF token, preferences
├── logs/         # Complete install-*.log and run-*.log files
├── models/       # Shared Local Model Vault (huggingface/, torch/, gguf/, kokoro/, upscalers/)
├── outputs/      # Generated audio, transcripts, upscaled images, 3D meshes
├── recipes/      # Your custom & imported community YAML recipes
└── spaces/       # Per-Space isolated venv/, repo/, bin/, runners/, state.json
```

To store everything on a larger secondary drive (e.g. an NVMe SSD):

**Linux (`~/.bashrc` or `~/.zshrc`):**
```bash
export LOCALSPACE_HOME="/mnt/nvme/localspace"
```

**Windows (PowerShell):**
```powershell
setx LOCALSPACE_HOME "D:\LocalSpace"
```

---

## 6. Upgrading & Uninstalling

### Upgrade LocalSpace
```bash
uv tool upgrade localspace
# Or reinstall latest from GitHub:
uv tool install --force git+https://github.com/Aure0/localspace.git
```

### Uninstall a Single AI Space
```bash
localspace uninstall <space-id>
# Also delete models downloaded for that Space:
localspace uninstall <space-id> --purge-models
```

### Uninstall LocalSpace Completely
```bash
uv tool uninstall localspace
# Optionally remove all Spaces, models, and config:
rm -rf ~/.localspace   # Linux
# Remove-Item -Recurse -Force "$env:USERPROFILE\.localspace"   # Windows PowerShell
```
