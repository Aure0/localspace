# 🖥 TUI User Guide

Launch the full-screen interactive LocalSpace Terminal Hub anytime by running:

```bash
localspace
# or
lspace --theme catppuccin-mocha
```

![LocalSpace v0.3.0 3-Pane Spaces Hub](assets/tui-spaces.png)

---

## Five-Tab Dashboard Overview

Press **`1`–`5`** (or click tab headers with your mouse) to switch instantly:

| Key | Tab | Purpose |
|---|---|---|
| `1` | **✦ Spaces** | 3-Pane Category Rail, 55-Space Catalog, Hardware Fit & Sort filters, Space Inspector, ★ Favorites, `⚙ Settings`, Launch Profiles, and `✎ Fork YAML` |
| `2` | **▶ Running** | Live process supervisor for active Studio WebUIs & servers with real-time streaming logs, `↗ Open Window` launcher, persistent log paths, and clean Stop / Stop All |
| `3` | **⚡ Hardware** | Live CPU, RAM, and GPU/VRAM rolling sparklines, complete System Doctor specs, and 1-click toolchain bootstrapper (`uv` & portable `ffmpeg`) |
| `4` | **📦 Models** | Shared Local Model Vault (`~/.localspace/models/`) with disk usage totals, resumable downloads, and 1-click deletion |
| `5` | **⚙ Settings** | Categorized Global Settings dashboard (themes, Standalone App Window & Auto-Open switches, GPU/CUDA wheel override, storage paths, tokens, HF mirror, proxy, JSON export/import) |

---

## 3-Pane Spaces Browser (`1`)

1. **Top Filter Toolbar**:
   - **Instant Search (`/`)**: Filters all 55 Spaces across name, ID, category, tagline, description, and tags with zero disk I/O per keystroke.
   - **Hardware Fit Filter**: Narrow the catalog to `All Spaces`, `● Runs Great`, `⚡ CPU-Friendly`, or `✓ Compatible` (hides GPU-only Spaces on CPU-only hosts).
   - **Sort Selector**: Sort by `Category`, `Best Fit`, `Name A–Z`, or `Installed First`.
2. **Left Pane — Category Rail**:
   - Quick views: `✦ All Spaces (55)`, `★ Favorites`, and `✓ Installed` with live counts.
   - All **9 AI Categories**: LLMs & Chat, Image Gen, Vision & Edit, Video & Motion, Speech & Voice, Audio & Music, 3D Generation, Docs & OCR, and Agents & RAG.
3. **Middle Pane — Space List**:
   - Shows `★` for starred Favorites, `⚙` for Spaces with custom settings or Launch Profiles, status glyph (`▶` running, `✓` installed, `!` repair, `○` available), and color-coded hardware compatibility pill.
4. **Right Pane — Space Inspector**:
   - **Verbose Install & Auto-Return**: Clicking **⬇ Install** opens a live, timestamped verbose installation log (`~/.localspace/logs/install-<id>.log`) with elapsed timer; on completion it shows a success banner and automatically returns to the Space's page after 3 seconds (or click **⏸ Inspect Logs** to pause).
   - **Primary Action Bar**: Install / Repair / **↗ Launch Studio** (opens a dedicated standalone desktop Studio window with full controls & live logs) / **▶ Terminal CLI** / Stop / Reinstall / Uninstall.
   - **Customization Utility Bar**: `★ Starred` toggle (`f`), `⚙ Settings` modal (`s`), `✎ Fork YAML`, and an inline **Launch Profile** quick-switcher whenever profiles are saved on the Space.
   - **Hardware Fit & Effective Configuration**: Shows effective backend, VRAM tier, combined auto-tuned + custom CLI flags, resolved endpoint URL, active overrides, and downloadable models.

---

## Global & Per-Space Settings in the TUI

- Press **`s`** on any Space to open the **Per-Space Settings & Launch Profiles Modal** (supports quick templates: `⚡ Fast Draft`, `💎 High Quality`, `🖥 CPU Safe`, plus custom profiles, port, host, model, extra CLI flags, env vars, Python version, Git ref, extra pip packages, and custom output directory).
- Press **`5`** to open the **Global Settings Tab** with a sticky `✓ Save & Apply Global Settings` footer — changes take effect immediately across themes, compute plans, telemetry cadence, and paths.

---

## Themes & Accessibility

Press **`t`** at any time to cycle themes (persisted automatically to `~/.localspace/config.json`):

1. **Tokyo Night** *(default)* — calm deep-indigo surfaces with crisp blue/mint/amber accents.
2. **Catppuccin Mocha** — warm pastel dark palette easy on the eyes for long sessions.
3. **High Contrast (WCAG AAA)** — pure black canvas with ultra-high-contrast borders and neon-clear status glyphs for maximum readability.

![LocalSpace High Contrast Theme](assets/tui-high-contrast.png)

---

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `1` – `5` | Switch between Spaces, Running, Hardware, Models, and Settings tabs |
| `↑` `↓` / `j` `k` | Navigate Space list |
| `/` | Focus instant search bar |
| `f` | Toggle `★` Favorite on selected Space |
| `s` | Open `⚙` Per-Space Settings & Launch Profiles modal |
| `i` | Toggle jump to `✓ Installed` Spaces |
| `t` | Cycle color theme |
| `r` | Refresh catalog, hardware fit, and settings |
| `?` | Toggle keyboard shortcuts & CLI cheat sheet |
| `Esc` | Close active modal |
| `q` | Quit LocalSpace (cleanly terminates supervised child servers) |
