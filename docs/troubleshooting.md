# Troubleshooting Handbook

This guide covers solutions to common installation, GPU/CUDA, model download, runtime, Windows, and Linux issues.

---

## Diagnostics First

When troubleshooting any issue, start with:

```bash
localspace doctor
```

And check the complete log for the Space in question:

```bash
# Install logs:
cat ~/.localspace/logs/install-<space-id>.log

# Runtime server logs:
cat ~/.localspace/logs/run-<space-id>.log
```

---

## 1. Installation & PATH Issues

### `localspace: command not found` (Linux) or `not recognized` (Windows)
- **Cause:** `~/.local/bin` (Linux) or `%USERPROFILE%\.local\bin` (Windows) is not on your shell `PATH`.
- **Fix:**
  ```bash
  uv tool update-shell
  ```
  Then **close and reopen** your terminal window. On Linux you can also add `export PATH="$HOME/.local/bin:$PATH"` to `~/.bashrc` or `~/.zshrc`.

### `git` not found when installing Git-based Spaces
- **Linux:** `sudo apt install git` (Ubuntu/Debian), `sudo dnf install git` (Fedora), `sudo pacman -S git` (Arch).
- **Windows:** `winget install --id Git.Git -e` and reopen PowerShell.

### `ffmpeg` missing or audio/video decoding fails
- **Fix:** Auto-download portable static `ffmpeg` and `ffprobe` (zero admin/sudo required):
  ```bash
  localspace doctor --bootstrap
  ```
  Or press `3` in the TUI and click **⚡ Bootstrap Missing Tools**.

### A Python package failed to build from source during install
- LocalSpace automatically retries failed installs with `--no-build-isolation` and strips conflicting `torch`/`torchmcubes`/`onnxruntime` pins.
- If a freshly updated upstream repo breaks on a new dependency, inspect `~/.localspace/logs/install-<space-id>.log` and run a clean reinstall:
  ```bash
  localspace install <space-id> --reinstall --verbose
  ```

---

## 2. NVIDIA GPU & CUDA Issues

### `localspace doctor` shows "CPU Mode" even though I have an NVIDIA GPU
1. Verify `nvidia-smi` works directly in your terminal.
2. **Windows:** Make sure your NVIDIA driver is installed; LocalSpace automatically checks `PATH`, `C:\Windows\System32\nvidia-smi.exe`, and `C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe`.
3. **Linux:** Check `nvidia-smi`; if it prints `NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver`, reboot after driver install or disable Secure Boot / sign the kernel module.
4. **WSL2:** Never install Linux NVIDIA drivers inside WSL2. Update your Windows NVIDIA Game Ready / Studio driver instead.
5. **Old driver (< CUDA 11.8):** Update your NVIDIA driver so `nvidia-smi` reports CUDA Version `11.8` or newer.

### `CUDA error: no kernel image is available for execution on the device`
- **Cause:** PyTorch wheels installed before a GPU swap or driver update don't include kernels for your current GPU architecture (e.g., upgrading to an RTX 50-series Blackwell `sm_120`, or running an older GTX 10-series Pascal `sm_61` with `cu128`).
- **Fix:** Reinstall the Space so LocalSpace re-evaluates your GPU's compute capability and selects the matching wheel index (`cu128` vs `cu126`/`cu124`):
  ```bash
  localspace install <space-id> --reinstall
  ```

### Out of Memory (`torch.cuda.OutOfMemoryError` / CUDA OOM)
- Stop any other running Spaces in the **Running** tab (`2`) and close VRAM-heavy apps (games, extra browser tabs).
- Confirm LocalSpace isn't running with stale flags by checking `localspace info <space-id>`.
- For tight VRAM cards (4–6 GB), choose a smaller model quantization in the **Models** tab (`4`) or run in CPU fallback mode:
  ```bash
  localspace run <space-id> --cpu
  ```

---

## 3. Model Download & Network Issues

### HuggingFace Hub `401 Unauthorized` or `429 Too Many Requests`
- Some repositories require a free HuggingFace token or throttle anonymous downloads.
- Set `HF_TOKEN` in your shell:
  ```bash
  export HF_TOKEN="hf_..."
  ```
  Or persist `"huggingface_token": "hf_..."` in `~/.localspace/config.json`.

### Interrupted large model downloads
- Direct URL downloads (such as Kokoro ONNX checkpoints) automatically resume using HTTP `Range` headers from `.part` files.
- HuggingFace downloads resume automatically via `huggingface_hub` cache. Simply re-run `localspace models download <space-id>`.

### GitHub API `403 rate limit exceeded` when installing `llama-cpp`
- Unauthenticated GitHub API requests are capped at 60/hour per IP.
- Export `GITHUB_TOKEN` (a free personal access token with public read access) to raise the limit to 5,000/hour:
  ```bash
  export GITHUB_TOKEN="ghp_..."
  ```

---

## 4. Runtime, Ports & Browser Issues

### "Port already in use"
- LocalSpace automatically scans upward from each Space's `default_port` to find a free TCP port. You can also specify a port explicitly:
  ```bash
  localspace run comfyui --port 8199
  ```

### WebUI launched, but browser didn't open or remote terminal
- Look at the **Running** tab (`2`) or CLI startup panel for the exact local URL (`http://127.0.0.1:<port>`).
- Over SSH, forward the port (`ssh -L 8188:127.0.0.1:8188 user@host`) and open the URL locally.

### Leftover background process after crash
- Quitting LocalSpace with `q` (TUI) or `Ctrl+C` (CLI) terminates the entire child process group cleanly (`killpg` on Linux, `taskkill /F /T` on Windows).
- If your terminal was force-killed externally, stop any lingering Python/llama-server process via your OS task manager or `pkill -f llama-server`.

---

## 5. Windows-Specific Tips

- **Terminal rendering / garbled icons or colors:** Use [**Windows Terminal**](https://apps.microsoft.com/detail/9n0dx20hk701) instead of legacy `conhost.exe` (`cmd.exe`) for crisp 24-bit TrueColor, box borders, and inline half-block image previews.
- **Spaces in Windows username (`C:\Users\First Last`):** Set `LOCALSPACE_HOME` to a clean path with no spaces:
  ```powershell
  setx LOCALSPACE_HOME "C:\LocalSpace"
  ```
- **Git clone fails with `Filename too long`:** Enable Git & Windows Long Paths:
  ```powershell
  git config --global core.longpaths true
  ```

---

## Filing a Bug Report

Include the JSON output of `localspace doctor --json` and the relevant `~/.localspace/logs/install-<id>.log` or `run-<id>.log` when opening an issue at [github.com/Aure0/localspace/issues](https://github.com/Aure0/localspace/issues).
