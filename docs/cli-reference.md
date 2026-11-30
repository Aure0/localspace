# ⌨ CLI Reference

LocalSpace ships both **`localspace`** and the shorter alias **`lspace`**. Running either with no arguments opens the full-screen interactive TUI.

---

## Core Commands

### `localspace [tui]`
Launch the interactive Terminal Hub.

```bash
localspace
localspace tui --theme high-contrast --cpu
```

### `localspace doctor`
Inspect OS, CPU, RAM, Disk, NVIDIA GPU/CUDA, resolved PyTorch CUDA wheel index, and toolchain health (`uv`, `git`, `ffmpeg`, `python`).

```bash
localspace doctor
localspace doctor --bootstrap   # Auto-install managed uv & portable ffmpeg
localspace doctor --json        # Machine-readable JSON report
localspace doctor --cpu         # Preview CPU compute plan
```

### `localspace list`
Browse all **55 curated Local AI Spaces** with hardware fit badges, category grouping, filtering, and sorting.

```bash
localspace list                              # Flat catalog table (55 Spaces)
localspace list --grouped                    # Grouped into 9 clean category tables
localspace list --category ocr               # Filter: llm|image|vision|video|speech|audio|3d|ocr|agents
localspace list --fit cpu_friendly           # Filter: all|runs_great|cpu_friendly|compatible
localspace list --sort fit                   # Sort: category|fit|name|installed
localspace list --favorites                  # Only ★ starred Spaces
localspace list --installed                  # Only installed Spaces
localspace list --search whisper             # Instant text/tag search
localspace list --json                       # Structured JSON output
```

### `localspace info <space_id>`
Show detailed requirements, effective auto-tuned + custom CLI flags, active per-Space settings, Launch Profiles, and downloadable models.

```bash
localspace info llama-cpp
localspace info comfyui --profile "High Quality"
```

### `localspace favorite <space_id>`
Pin or unpin a Space to `★ Favorites`.

```bash
localspace favorite llama-cpp        # Toggle favorite
localspace favorite comfyui --on     # Star
localspace favorite comfyui --off    # Unstar
```

### `localspace install <space_id>`
Zero-error isolated installation (auto-provisions Python via `uv`, installs hardware-locked PyTorch/ONNX, applies recipe patches, and runs post-install verification). Honors Global & Per-Space settings (`python_version_override`, `git_ref_override`, `extra_pip_packages`, `torch_index_override`).

```bash
localspace install kokoro-tts --with-default-model
localspace install markitdown
localspace install comfyui --reinstall --verbose
localspace install faster-whisper --cpu
```

### `localspace run <space_id>`
Launch an installed Space in Native Terminal Studio, Terminal Chat, or supervised WebUI mode — automatically applying your Space Settings and active (or `--profile`) Launch Profile.

```bash
# Interactive terminal prompt or WebUI launch
localspace run kokoro-tts
localspace run comfyui --port 8190 --host 0.0.0.0

# Launch with a saved Launch Profile
localspace run llama-cpp --profile "Fast Draft"

# Non-interactive scriptable execution with --arg key=value
localspace run markitdown --arg input_file=./report.pdf
localspace run kokoro-tts --arg text="Hello from LocalSpace!" --arg voice=af_heart
```

### `localspace uninstall <space_id>`
Cleanly remove a Space's isolated virtual environment and cloned repo (preserving shared models unless `--purge-models` is passed).

```bash
localspace uninstall comfyui
localspace uninstall llama-cpp --purge-models
```

---

## Settings & Launch Profiles (`localspace config`)

See the full **[Settings & Launch Profiles Guide](settings.md)** for every supported key.

### Global Settings
```bash
localspace config show [--json] [--show-secrets]
localspace config set <key> <value>
localspace config unset <key>
localspace config reset [--all]
localspace config export <file.json> [--include-secrets]
localspace config import <file.json> [--merge-spaces]
```

### Per-Space Settings (`localspace config space`)
```bash
localspace config space show <space_id> [--json]
localspace config space set <space_id> <key> <value>
localspace config space unset <space_id> <key>
localspace config space reset <space_id>
```
Supported keys: `port`, `host`, `backend`, `vram_tier`, `model`, `extra_args`, `env.<VAR>`, `python_version`, `git_ref`, `extra_pip_packages`, `output_dir`, `auto_open_browser`, `favorite`, `active_profile`.

### Launch Profiles (`localspace config profile`)
```bash
localspace config profile list <space_id>
localspace config profile save <space_id> <name> [--mode M] [--model ID] [--port P] [--host H] [--backend B] [--vram-tier T] [--args "..."] [--env K=V]
localspace config profile use <space_id> <name|none>
localspace config profile rm <space_id> <name>
```

---

## Model Vault (`localspace models`)

```bash
localspace models list
localspace models download llama-cpp [model_id]
localspace models rm llama-cpp qwen25-1.5b-q4
```

---

## YAML Recipes (`localspace recipes`)

```bash
localspace recipes list                    # List all 55 built-in + custom recipes
localspace recipes fork <space_id>         # Copy built-in YAML into ~/.localspace/recipes/
localspace recipes add <path_or_url>       # Import & validate a community recipe
localspace recipes new <space_id>          # Scaffold a new starter recipe YAML
localspace recipes validate <file.yaml>    # Strict Pydantic schema validation
```
