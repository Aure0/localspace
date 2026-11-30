# CLI Reference

Both `localspace` and its short alias `lspace` invoke the same CLI. Running `localspace` with no subcommand opens the full-screen interactive TUI.

---

## Global Options

```bash
localspace [--version | -V] [--theme THEME] [--cpu] [COMMAND]
```

| Flag | Description |
|---|---|
| `-V`, `--version` | Print installed LocalSpace version and exit |
| `--theme` | Start TUI with `tokyo-night`, `catppuccin-mocha`, or `high-contrast` |
| `--cpu` | Force CPU compute backend (ignores NVIDIA CUDA even if present) |
| `--help` | Show command help |

---

## `localspace tui`
Explicitly launches the full-screen Textual TUI hub.

```bash
localspace tui [--theme tokyo-night|catppuccin-mocha|high-contrast] [--cpu]
```

---

## `localspace doctor`
Scans host OS, CPU, RAM, disk, NVIDIA GPUs, driver CUDA version, PyTorch wheel resolution, and toolchain health (`uv`, `git`, `ffmpeg`, `python`).

```bash
localspace doctor [--json] [--bootstrap] [--cpu]
```

| Flag | Description |
|---|---|
| `--json` | Output structured JSON (`{"system": ..., "compute_plan": ...}`) for automation |
| `--bootstrap` | Auto-download missing managed helpers (`uv`, portable static `ffmpeg`) into `~/.localspace/bin/` |
| `--cpu` | Preview the resolved compute plan in CPU-only mode |

---

## `localspace list`
Displays all curated and custom Spaces with real-time compatibility badges, install status, and launch modes.

```bash
localspace list [--category CAT] [--installed] [--json] [--cpu]
```

| Flag | Description |
|---|---|
| `-c`, `--category` | Filter by `llm`, `image`, `video`, `speech`, `audio`, `vision`, or `3d` |
| `-i`, `--installed` | Show only installed Spaces |
| `--json` | Emit catalog + compatibility reports as JSON |
| `--cpu` | Evaluate compatibility assuming CPU-only execution |

---

## `localspace info <space-id>`
Shows a detailed hardware fit card, auto-tuned CLI flags, install strategy, repository link, and model catalog for a single Space.

```bash
localspace info comfyui
localspace info llama-cpp --cpu
```

---

## `localspace install <space-id>`
Installs a Space into its own isolated environment under `~/.localspace/spaces/<space-id>/`, runs auto-patches, and executes a verification smoke test.

```bash
localspace install <space-id> [--cpu] [--reinstall] [--with-default-model] [--verbose]
```

| Flag | Description |
|---|---|
| `--cpu` | Install CPU-only PyTorch/ONNX/binary builds even on CUDA hardware |
| `--reinstall` | Wipe existing `venv/`, `repo/`, `bin/` and reinstall cleanly |
| `--with-default-model` | Immediately download the hardware-recommended default model after install |
| `-v`, `--verbose` | Stream full `uv`, `git`, and verification stdout/stderr to the terminal |

---

## `localspace run <space-id>`
Launches a Space in Native Terminal mode (interactive prompts or `--arg key=value` flags with inline image/waveform previews) or supervised WebUI/server mode (`Ctrl+C` cleanly stops the process tree).

```bash
localspace run <space-id> [--mode MODE] [--port PORT] [--host HOST] [--cpu] [--yes] [--arg KEY=VALUE]...
```

| Flag | Description |
|---|---|
| `-m`, `--mode` | Launch mode key from the recipe (e.g. `terminal`, `webui`, `terminal_chat`) |
| `-p`, `--port` | Preferred local TCP port (auto-increments if busy) |
| `--host` | Bind host for server modes (default `127.0.0.1`) |
| `--cpu` | Override hardware flags to CPU tier |
| `-y`, `--yes` | Auto-install the Space without interactive confirmation if not yet installed |
| `-a`, `--arg` | Repeatable `key=value` input parameter for `native_runner` modes |

**Examples:**
```bash
# Interactive guided prompts:
localspace run kokoro-tts

# Non-interactive scripted execution:
localspace run kokoro-tts \
  --arg text="Hello from LocalSpace!" \
  --arg voice=af_heart \
  --arg speed=1.0 \
  --arg lang=en-us

# Upscale an image with TrueColor preview in terminal:
localspace run upscale-cutout --arg input_file=./photo.png --arg task=upscale-x4

# Launch ComfyUI WebUI on port 9000:
localspace run comfyui --port 9000
```

---

## `localspace uninstall <space-id>`
Cleanly removes an installed Space's isolated environment and repository.

```bash
localspace uninstall <space-id> [--purge-models]
```

---

## `localspace models`
Inspect, download, and delete checkpoints stored in the shared Local Model Vault (`~/.localspace/models/`).

```bash
localspace models list
localspace models download <space-id> [model-id]
localspace models rm <space-id> <model-id>
```

> Omitting `[model-id]` in `models download` automatically fetches the best model for your detected hardware tier.

---

## `localspace recipes`
Manage built-in and custom YAML recipes in `~/.localspace/recipes/`.

```bash
localspace recipes list
localspace recipes new <slug-id>
localspace recipes validate <path-to-yaml>
localspace recipes add <local-path-or-https-url>
```
