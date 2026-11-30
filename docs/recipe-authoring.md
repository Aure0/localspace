# Recipe Authoring Guide

Every AI/ML project in **LocalSpace** is defined by a single declarative YAML recipe validated against a strict Pydantic v2 schema ([`src/localspace/recipes/schema.py`](../src/localspace/recipes/schema.py)).

Adding a new open-source AI project takes under a minute and requires **zero Python changes** to LocalSpace itself.

---

## Quick Workflow

```bash
# 1. Scaffold a ready-to-edit YAML recipe in ~/.localspace/recipes/
localspace recipes new my-ai-app

# 2. Edit ~/.localspace/recipes/my-ai-app.yaml

# 3. Validate syntax & schema
localspace recipes validate ~/.localspace/recipes/my-ai-app.yaml

# 4. Inspect hardware fit and install!
localspace info my-ai-app
localspace install my-ai-app --verbose
```

To import a recipe shared by someone else via file or URL:

```bash
localspace recipes add ./cool-space.yaml
localspace recipes add https://raw.githubusercontent.com/user/repo/main/cool-space.yaml
```

To fork any built-in Space into `~/.localspace/recipes/<id>.yaml` for full customization:

```bash
localspace recipes fork comfyui
```

> **Overrides:** Placing a recipe in `~/.localspace/recipes/` with the same `id` as a built-in Space cleanly overrides the built-in recipe. For quick port/flag/env/profile tweaks, you can also use **Per-Space Settings** (`s` in the TUI or `localspace config space set`) without even forking YAML!

---

## Complete YAML Schema Reference

```yaml
id: my-ai-app                       # Unique slug (lowercase, hyphens)
name: "My AI App"                   # Human display name
tagline: "One-line summary"
description: |
  Detailed multi-line description displayed in the Space Inspector.
category: image                     # llm | image | vision | video | speech | audio | 3d | ocr | agents
icon: "✦"
tags: ["diffusion", "gradio"]
homepage: "https://example.com"
repo_url: "https://github.com/owner/repo"
license: "MIT"

requirements:
  min_vram_gb: 4                    # Minimum NVIDIA VRAM (0 if CPU-first)
  recommended_vram_gb: 8            # VRAM for "Runs Great" badge
  min_ram_gb: 8                     # Recommended system RAM
  disk_gb: 5                        # Approximate disk footprint
  cpu_supported: true               # False -> marks "Needs CUDA GPU" on CPU hosts
  cpu_fast: false                   # True -> marks "Runs Great (CPU)" instead of "CPU Mode (Slow)"
  platforms: ["linux", "windows"]   # Supported OS families
  system_tools: ["uv", "git", "ffmpeg"]  # uv & ffmpeg auto-bootstrapped if missing

install:
  strategy: python_git              # python_git | python_pkg | github_release
  python_version: "3.11"            # Exact CPython version auto-fetched by uv
  git_repo: "https://github.com/owner/repo.git"
  git_ref: null                     # Optional branch or tag
  torch_required: true              # Install hardware-matched PyTorch first
  torch_packages: ["torch", "torchvision", "torchaudio"]
  torch_version_spec: null          # Optional version pin, e.g. "==2.6.0"
  onnxruntime_required: false       # Install onnxruntime-gpu (CUDA) or onnxruntime (CPU)
  requirements_files: ["requirements.txt"]
  skip_packages: ["torch", "torchvision", "torchaudio"]
  extra_packages: ["gradio>=5.0.0"]
  editable_no_deps: false           # Set true if pyproject.toml hardcodes a single CUDA torch build
  bundled_runner: null              # Optional script filename inside localspace/runners/
  github_release:                   # Required only for strategy: github_release
    repo: "LostRuins/koboldcpp"
    release_tag_regex: "^v\\d+"
    binary_name: "koboldcpp"
    single_binary: true             # True for standalone binaries; false for .zip/.tar.gz archives
    asset_patterns:                 # Optional regex per <os>_<backend>
      linux_cuda: "^koboldcpp-linux-x64$"
      linux_cpu: "^koboldcpp-linux-x64-nocuda$"
      windows_cuda: "^koboldcpp\\.exe$"
      windows_cpu: "^koboldcpp-nocuda\\.exe$"
  patches: []                       # Zero-error repository auto-patches (see below)
  verify_command: ["{python}", "-c", "import torch; print(torch.cuda.is_available())"]
  post_install_notes: "Optional helpful tip shown in the Space Inspector."

models:
  - id: my-default-model
    name: "Example Model (Q4_K_M)"
    source: huggingface             # huggingface | url
    repo_id: "owner/repo-name"      # Required for source: huggingface
    filename: "model.safetensors"   # Optional: omit to snapshot_download allow_patterns
    allow_patterns: []              # Used with snapshot_download when filename is omitted
    url: null                       # Required for source: url (supports HTTP Range resume)
    dest_subdir: "repo:models/checkpoints"  # Prefix "repo:" puts files inside cloned repo; otherwise ~/.localspace/models/<subdir>
    size_gb: 2.5
    min_vram_gb: 4
    min_ram_gb: 8
    default_for_tiers: ["cpu", "low", "medium", "high", "ultra"]
    description: "Short explanation shown in Model Vault."

launch:
  default_mode: webui
  env:
    PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True"
  tier_args:                        # Injected wherever "{tier_args}" appears in command
    cpu: ["--cpu"]
    low: ["--lowvram"]
    medium: []
    high: []
    ultra: ["--highvram"]
  modes:
    webui:
      kind: webui                   # webui | native_runner | native_chat
      label: "Launch WebUI"
      description: "Starts the browser UI."
      command: ["{python}", "app.py", "--host", "{host}", "--port", "{port}", "{tier_args}"]
      working_dir: repo             # repo | space | outputs
      default_port: 7860
      ready_pattern: 'Running on local URL|127\.0\.0\.1'
      health_path: "/"
```

---

## Declarative Zero-Error Patches (`install.patches`)

Upstream ML repositories frequently ship broken pins or C++ extensions that fail without NVCC/MSVC. Use `patches` to fix them automatically before installation:

| `kind` | Behavior |
|---|---|
| `write_file` | Create or overwrite `target` inside the cloned repo with `content` (great for compatibility shims like `TripoSR`'s `torchmcubes.py`) |
| `replace_text` | Exact string replacement (`pattern` → `replacement`) in `target` |
| `regex_replace` | Multiline regex replacement (`pattern` → `replacement`) in `target` |
| `strip_requirement` | Remove a conflicting dependency from a requirements file |

Set `only_if_backend: cpu` or `only_if_backend: cuda` to scope a patch to one compute backend.

---

## Native Terminal Runner Forms (`kind: native_runner`)

To give any CLI tool a gorgeous interactive form inside the TUI (and interactive prompts in `localspace run`), add `inputs` to a `native_runner` mode:

```yaml
    terminal:
      kind: native_runner
      label: "Terminal Studio"
      command: ["{python}", "infer.py", "--out", "{output_dir}", "{tier_args}"]
      working_dir: repo
      output_type: image            # text | image | audio | mesh | files
      inputs:
        - name: prompt
          label: "Prompt"
          type: textarea            # text | textarea | file | select | number | bool
          required: true
          flag: "--prompt"
        - name: input_image
          label: "Reference Image"
          type: file
          placeholder: "/path/to/image.png"
          flag: "--image"
        - name: quality
          label: "Quality Preset"
          type: select
          default: "balanced"
          options: ["fast", "balanced", "high"]
          flag: "--quality"
        - name: enhance
          label: "Enhance Details"
          type: bool
          default: true
          flag: "--enhance"
```

### Template Placeholders Available in `command` & `verify_command`

- `{python}` — Space's isolated venv Python executable
- `{binary}` — Installed executable path (for `github_release` Spaces)
- `{repo}` — Cloned repository directory (`~/.localspace/spaces/<id>/repo`)
- `{runner}` — Installed bundled runner script path
- `{host}` — Bound host (`127.0.0.1`)
- `{port}` — Auto-allocated free TCP port
- `{model_path}` — Resolved path to selected downloaded model
- `{models_dir}` — Shared Model Vault root (`~/.localspace/models`)
- `{output_dir}` — Space output directory (`~/.localspace/outputs/<id>`)
- `{tier_args}` — Expanded hardware-tuned CLI flags for the host's VRAM tier

### Emitting Inline Terminal Previews

Any script launched by `native_runner` can print:

```
LOCALSPACE_OUTPUT:/absolute/path/to/generated_file.png
```

LocalSpace automatically detects this marker and renders:
- **`.png` / `.jpg` / `.webp`** → 24-bit TrueColor half-block image preview
- **`.wav`** → Unicode amplitude waveform + duration/sample-rate metadata
- **Other files** → Formatted output path summary
