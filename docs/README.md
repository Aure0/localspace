# ✦ LocalSpace Documentation

Welcome to the official documentation for **LocalSpace** — the auto-detecting, zero-error local AI/ML launcher and Local Spaces hub for your terminal.

> **Living Documentation:** This `docs/` folder is maintained alongside the codebase on every commit and release. See [`CONTRIBUTING.md`](../CONTRIBUTING.md) for the documentation update checklist.

## Documentation Map

| Guide | What You'll Learn |
|---|---|
| **[Installation Guide](installation.md)** | Installing LocalSpace on Linux (Ubuntu/Debian/Fedora/Arch), Windows 10/11, and WSL2; NVIDIA driver setup; custom storage (`LOCALSPACE_HOME`); upgrading & uninstalling |
| **[TUI User Guide](tui-guide.md)** | Navigating the 4-tab interactive dashboard, themes (including WCAG High Contrast), keyboard shortcuts, Terminal Chat, Native Form Runners, and inline image/waveform previews |
| **[CLI Reference](cli-reference.md)** | Complete reference for `localspace` / `lspace` subcommands (`doctor`, `list`, `info`, `install`, `run`, `uninstall`, `models`, `recipes`, `tui`) with examples and `--json` output |
| **[Starter Spaces Catalog](spaces-catalog.md)** | Deep breakdown of all 10 built-in AI Spaces: VRAM/RAM requirements, auto-tuned tier flags, recommended models, and built-in zero-error patches |
| **[Recipe Authoring Guide](recipe-authoring.md)** | Full YAML schema reference to add your own open-source AI/ML projects, write declarative patches, define native terminal forms, and share community recipes |
| **[Architecture & Internals](architecture.md)** | How LocalSpace detects hardware, resolves PyTorch CUDA wheels, isolates Python via `uv`, supervises processes cross-platform, and renders terminal media |
| **[Troubleshooting Handbook](troubleshooting.md)** | Fast fixes for GPU/CUDA detection, PyTorch compatibility, VRAM OOM, Windows/Linux path issues, HuggingFace downloads, ports, and log inspection |

## Quick Links

- Project README: [`README.md`](../README.md)
- Release History: [`CHANGELOG.md`](../CHANGELOG.md)
- Contributing & Dev Setup: [`CONTRIBUTING.md`](../CONTRIBUTING.md)
- GitHub Repository: [github.com/Aure0/localspace](https://github.com/Aure0/localspace)
