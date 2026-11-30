# TUI User Guide

Launch the full-screen interactive terminal hub anytime with:

```bash
localspace
# or
lspace
```

LocalSpace supports **both full keyboard navigation and full mouse click/scroll support** across modern Linux terminals and Windows Terminal.

---

## 1. Spaces Catalog (`1`)

![LocalSpace Spaces Hub — Tokyo Night](assets/tui-spaces.png)

- **Top Status Bar:** Shows brand/version, detected hardware headline (GPU + VRAM + CUDA or CPU + RAM), live CPU/RAM/VRAM telemetry, active Spaces count, and current theme.
- **Filter Strip:**
  - Press `/` to jump straight into instant search (matches Space name, ID, tagline, description, and `#tags`).
  - Click any category pill (**All**, **LLM**, **Image**, **Video**, **Speech**, **Audio**, **Vision**, **3D**).
  - Press `i` (or click **✓ Installed**) to show only installed Spaces.
- **Left Catalog List:** Shows every Space with its status (`▶ RUNNING`, `✓ READY`, `! REPAIR`, or `○`) and hardware compatibility indicator (`● Runs Great`, `▲ Tight Fit`, `◐ CPU Mode`, `✖ Needs GPU`).
- **Right Space Inspector:** Displays full description, big accessible action buttons (**Install**, **Terminal Chat / Studio**, **Launch WebUI**, **Reinstall**, **Uninstall**), a side-by-side **Hardware Fit & Auto-Configuration** card showing the exact flags LocalSpace will inject, and one-click model downloads.

---

## 2. Running Console (`2`)

Manages all active background servers (`ComfyUI`, `Fooocus`, `llama-server`, `ACE-Step`, `LivePortrait`, `TripoSR`, Gradio studios):

- Displays live status (`STARTING` → `RUNNING` → `STOPPED`), bound port, clickable local URL (`http://127.0.0.1:<port>`), and PID.
- Streams colorized stdout/stderr logs in real time while saving complete logs to `~/.localspace/logs/run-<space-id>.log`.
- Includes one-click **🌐 Open URL**, **■ Stop**, and **Stop All** buttons.

---

## 3. Hardware Doctor & Telemetry (`3`)

![LocalSpace Hardware Doctor](assets/tui-hardware.png)

- **Live Telemetry Cards:** Real-time updating progress bars and rolling sparklines for CPU %, System RAM, and NVIDIA GPU/VRAM utilization + temperature.
- **Detected Hardware & Compute Plan:** Shows exact OS, CPU instruction sets (`AVX2`/`AVX-512`), GPU compute capability, resolved PyTorch wheel index URL, and ONNX Runtime package.
- **Toolchain Health:** Displays status for `uv`, `git`, `ffmpeg`, and `python` with one-click **⚡ Bootstrap Missing Tools** and **↻ Re-Scan** actions.

---

## 4. Local Model Vault (`4`)

Lists every model across all curated and custom Spaces in an interactive table showing size, minimum VRAM, download status, and hardware recommendation (`★ Recommended`), alongside total disk usage in `~/.localspace/models/`. Download or delete models directly from the table.

---

## 5. Interactive Modals

- **Live Install Modal:** Multi-step progress bar + live streaming `uv`/`git`/verification logs + instant **▶ Launch Now** button once verified.
- **Native Terminal Form Runner:** Auto-generated from each Space's YAML `inputs` (text inputs, multiline textareas, dropdown selects, toggles, validated file pickers). When a Space emits an image or WAV audio output, LocalSpace renders a **24-bit TrueColor half-block image preview** or **Unicode amplitude waveform** right inside the modal!
- **Native Terminal LLM Chat (`llama-cpp`):** Automatically ensures your hardware-matched GGUF model is downloaded, starts `llama-server`, and streams Markdown-formatted responses with approximate tokens/sec speed directly inside the TUI.

---

## 6. Themes & Accessibility

Press `t` at any time to cycle through three built-in themes (saved automatically to `~/.localspace/config.json`):

1. **Tokyo Night** *(Default)* — Calm dark slate with electric blue/violet accents.
2. **Catppuccin Mocha** — Soft pastel contrast dark palette.
3. **High Contrast (WCAG AAA)** — Pure `#000000` background, `#ffffff` foreground, and vivid high-contrast interactive accents for low-vision accessibility.

![LocalSpace High Contrast Theme](assets/tui-high-contrast.png)

---

## Complete Keyboard Shortcuts

| Key | Action |
|---|---|
| `1` / `2` / `3` / `4` | Switch between Spaces, Running, Hardware, and Models tabs |
| `↑` `↓` or `j` `k` | Move selection up/down in the Spaces list |
| `/` | Focus search bar |
| `i` | Toggle Installed Spaces only |
| `t` | Cycle theme (Tokyo Night → Catppuccin Mocha → High Contrast) |
| `?` | Open keyboard shortcuts & CLI help overlay |
| `Esc` | Dismiss active modal |
| `q` | Quit LocalSpace (cleanly stops all managed servers) |
| `Ctrl+P` | Open Textual Command Palette |
