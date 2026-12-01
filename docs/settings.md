# ⚙ Settings & Launch Profiles Guide

LocalSpace v0.2 gives you **complete control over every Global and Per-Space option without ever touching Python code or manually editing JSON files**. Every option is configurable via:

- **TUI Tab `5` (`⚙ Settings`)** — Global Settings dashboard with sticky Save/Reset bar
- **TUI Per-Space Settings Modal (`s` or `⚙ Settings`)** — Per-Space overrides & named Launch Profiles
- **CLI (`localspace config ...`)** — Fully scriptable get/set/unset/reset/export/import commands

All settings are saved atomically to `~/.localspace/config.json` (or `$LOCALSPACE_HOME/config.json`).

![LocalSpace Global Settings Tab](assets/tui-settings.png)

---

## 1. Global Settings

Configure global defaults in **Tab `5` (`⚙ Settings`)** or with `localspace config set <key> <value>`:

| Key | Default | Description |
|---|---|---|
| `theme` | `"tokyo-night"` | TUI color theme: `tokyo-night`, `catppuccin-mocha`, or `high-contrast` (WCAG AAA) |
| `default_sort` | `"category"` | Default catalog sort: `category`, `fit`, `name`, or `installed` |
| `default_fit_filter` | `"all"` | Default hardware fit filter: `all`, `runs_great`, `cpu_friendly`, or `compatible` |
| `telemetry_interval_sec` | `2.0` | Live CPU/RAM/GPU sparkline refresh interval (`0.5`–`30.0` seconds) |
| `default_host` | `"127.0.0.1"` | Default WebUI/server bind address (use `0.0.0.0` to expose on your LAN) |
| `auto_open_browser` | `true` | Automatically open the Space Studio window as soon as its local server reports ready |
| `open_in_app_window` | `true` | Launch Space Studios in a clean standalone desktop app window (`msedge`/`chrome --app=`) with browser fallback |
| `auto_download_default_model` | `true` | Automatically fetch the recommended default model on first launch if missing |
| `prefer_cpu` | `false` | Force CPU compute backend globally across all Spaces |
| `torch_index_override` | `"auto"` | Pin PyTorch wheel index (`auto`, `cu128`, `cu126`, `cu124`, `cu121`, `cu118`, `cpu`) |
| `cuda_visible_devices` | `null` | Multi-GPU selector injected as `CUDA_VISIBLE_DEVICES` (e.g. `"0"` or `"0,1"`) |
| `models_dir_override` | `null` | Custom directory for the Local Model Vault (and `HF_HOME` / `TORCH_HOME`) |
| `outputs_dir_override` | `null` | Custom root directory for generated images, audio, meshes, and Markdown |
| `huggingface_token` | `null` | HuggingFace token (`HF_TOKEN`) for gated models (e.g. Stable Fast 3D, Llama, FLUX) |
| `github_token` | `null` | GitHub PAT (`GITHUB_TOKEN`) to lift GitHub API rate limits from 60 to 5,000 req/hr |
| `hf_endpoint` | `null` | Custom HuggingFace mirror URL (e.g. `https://hf-mirror.com`) |
| `http_proxy` | `null` | HTTP/HTTPS proxy URL applied to LocalSpace downloads and child processes |

### Global CLI Examples

```bash
# View all current global & per-Space settings (tokens redacted)
localspace config show

# Expose local WebUIs to your home LAN and auto-open your browser
localspace config set default_host 0.0.0.0
localspace config set auto_open_browser true

# Pin a specific PyTorch CUDA wheel tag or GPU index
localspace config set torch_index_override cu126
localspace config set cuda_visible_devices 0

# Move the Local Model Vault to a secondary SSD
localspace config set models_dir_override /mnt/fast-ssd/ai-models

# Set a HuggingFace mirror or token
localspace config set hf_endpoint https://hf-mirror.com
localspace config set huggingface_token hf_xxxxxxxxx

# Reset a single key back to default
localspace config unset torch_index_override
```

---

## 2. Per-Space Settings

Press **`s`** on any selected Space (or click **`⚙ Settings`** in the Space Inspector) to open the **Space Settings Modal**:

![LocalSpace Per-Space Settings Modal](assets/tui-space-settings.png)

Every Space supports independent overrides for:

| Setting | CLI Key / Alias | What It Controls |
|---|---|---|
| **Favorite** | `favorite` | Pin to `★ Favorites` in the Category Rail (`f` shortcut or `localspace favorite <id>`) |
| **Compute Backend** | `backend` (`backend_override`) | `auto` (inherit global), `cuda`, or `cpu` |
| **VRAM Tier** | `vram_tier` (`vram_tier_override`) | Force recipe `tier_args`: `auto`, `cpu`, `low`, `medium`, `high`, or `ultra` |
| **Custom Port** | `port` | Override default server port (`1024`–`65535`) |
| **Custom Host** | `host` | Override bind host for this Space only (e.g. `0.0.0.0`) |
| **Default Model** | `model` (`default_model_id`) | Pin a specific downloadable model ID as default for this Space |
| **Extra CLI Args** | `args` (`extra_args`) | Appended verbatim to the launch command (e.g. `--ctx-size 8192 --flash-attn`) |
| **Custom Env Vars** | `env.<KEY>` | Layered on top of global & recipe environment variables |
| **Output Folder** | `output_dir` (`output_dir_override`) | Save generated files for this Space into a custom directory |
| **Auto-Open Browser** | `auto_open_browser` | `inherit`, `true` (always), or `false` (never) |
| **Python Version** | `python` (`python_version_override`) | Override the `uv` Python version used on install/reinstall (e.g. `3.10` or `3.12`) |
| **Git Branch / Tag** | `git_ref` (`git_ref_override`) | Pin a specific branch, tag, or commit for `python_git` recipes |
| **Extra Pip Packages** | `pip` (`extra_pip_packages`) | Install additional wheels into the Space venv (e.g. `xformers sageattention`) |

### Per-Space CLI Examples

```bash
# Configure ComfyUI with custom port, low-VRAM flag, and custom env var
localspace config space set comfyui port 8899
localspace config space set comfyui extra_args "--preview-method auto --fast"
localspace config space set comfyui env.PYTORCH_CUDA_ALLOC_CONF "expandable_segments:True"
localspace config space show comfyui

# Pin Qwen 2.5 7B on llama-cpp and save outputs to a custom folder
localspace config space set llama-cpp model qwen25-7b-q4
localspace config space set upscale-cutout output_dir ~/Pictures/AI-Upscales

# Reset a Space back to recipe defaults (preserves ★ Favorite status)
localspace config space reset comfyui
```

---

## 3. Named Launch Profiles (Presets)

Each Space can store unlimited **named Launch Profiles** (e.g. `"Fast Draft"`, `"High Quality"`, `"CPU Safe"`, `"LAN Server"`). A Launch Profile layers on top of base Space settings whenever activated — in the Space Settings Modal, via the Inspector's inline Profile dropdown, or on the CLI with `--profile`.

### Precedence Order (Lowest → Highest)

1. **Built-in Recipe YAML** (`tier_args`, `launch.env`, `default_port`, `models`)
2. **Global Settings** (`default_host`, `prefer_cpu`, `torch_index_override`, `CUDA_VISIBLE_DEVICES`, `HF_ENDPOINT`, `HF_TOKEN`, `HTTP_PROXY`)
3. **Per-Space Base Settings** (`port`, `host`, `backend_override`, `vram_tier_override`, `extra_args`, `env`, `default_model_id`)
4. **Active / `--profile` Launch Profile** (overrides scalar fields and appends `extra_args` / merges `env`)
5. **Explicit CLI Flags** (`--port`, `--host`, `--cpu`, `--mode` on `localspace run`)

### Launch Profile CLI Examples

```bash
# Create two presets for llama.cpp Studio
localspace config profile save llama-cpp "Fast Draft" \
  --model qwen25-1.5b-q4 --vram-tier low --args "--ctx-size 4096"

localspace config profile save llama-cpp "Deep Context" \
  --model qwen25-7b-q4 --vram-tier high --port 8090 --args "--ctx-size 16384"

# Switch the active default profile or invoke one-off
localspace config profile use llama-cpp "Fast Draft"
localspace run llama-cpp --profile "Deep Context"

# List or remove profiles
localspace config profile list llama-cpp
localspace config profile rm llama-cpp "Fast Draft"
```

---

## 4. Forking Built-in Recipes to Custom YAML

Need even deeper control (custom patches, brand-new model entries, or custom runner flags)? Click **`✎ Fork YAML`** in the Space Inspector — or run:

```bash
localspace recipes fork comfyui
```

LocalSpace copies the built-in recipe cleanly into `~/.localspace/recipes/comfyui.yaml`, which automatically overlays the built-in definition and displays a `[Custom YAML]` badge in the TUI.

---

## 5. Portable Backup & Restore (Export / Import)

Transfer your entire LocalSpace setup (themes, favorites, per-Space ports/flags/env, and all Launch Profiles) between Linux and Windows machines:

```bash
# Export settings (API tokens are automatically redacted by default!)
localspace config export ~/localspace-settings.json

# Import on another machine (add --merge-spaces to preserve local per-Space tweaks)
localspace config import ~/localspace-settings.json --merge-spaces
```
