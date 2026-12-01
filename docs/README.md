# ✦ LocalSpace Documentation

Welcome to the official documentation for **LocalSpace v0.6.0** — the auto-detecting, zero-error local AI/ML launcher and **105-Space** Local Spaces hub for your terminal.

> **Living Documentation:** This `docs/` folder is maintained alongside the codebase on every commit and release. See [`CONTRIBUTING.md`](../CONTRIBUTING.md) for the documentation update checklist.

## Documentation Map

| Guide | What You'll Learn |
|---|---|
| **[Installation Guide](installation.md)** | Installing LocalSpace on Linux (Ubuntu/Debian/Fedora/Arch), Windows 10/11, and WSL2; NVIDIA driver setup; custom storage (`LOCALSPACE_HOME`); upgrading & uninstalling |
| **[TUI User Guide](tui-guide.md)** | Mastering the 5-tab interactive dashboard, 3-pane Category Rail browser, Hardware Fit & Sort filters, ★ Favorites, Per-Space Settings Modal, Launch Profiles, themes (including WCAG High Contrast), and keyboard shortcuts |
| **[Settings & Launch Profiles Guide](settings.md)** | Full control over Global Settings, Per-Space overrides (port, host, backend, VRAM tier, extra CLI flags, env vars, Python/Git/pip overrides, custom output dir), named Launch Profiles, Forking Recipe YAMLs, and JSON backup/restore |
| **[CLI Reference](cli-reference.md)** | Complete reference for `localspace` / `lspace` subcommands (`doctor`, `list`, `info`, `favorite`, `install`, `run`, `uninstall`, `config`, `models`, `recipes`, `tui`) with examples and `--json` output |
| **[105 Curated Spaces Catalog](spaces-catalog.md)** | Complete categorized directory of all **105 built-in Local AI Spaces** across **9 categories** (LLMs, Image Gen, Vision & Edit, Video, Speech, Audio & Music, 3D, Docs & OCR, Agents & RAG) |
| **[Recipe Authoring Guide](recipe-authoring.md)** | Full YAML schema reference to add your own open-source AI/ML projects, fork built-in recipes, write declarative patches, configure single-binary GitHub releases, and define native terminal forms |
| **[Architecture & Internals](architecture.md)** | How LocalSpace detects hardware in parallel, resolves PyTorch CUDA wheels, locks constraints, isolates Python via `uv`, layers Global/Space/Profile settings, supervises processes cross-platform, and renders terminal media |
| **[Troubleshooting Handbook](troubleshooting.md)** | Fast fixes for GPU/CUDA detection, PyTorch compatibility, VRAM OOM, Windows/Linux path issues, HuggingFace mirrors/tokens, GitHub API limits, ports, and log inspection |

## Quick Links

- Project README: [`README.md`](../README.md)
- Release History: [`CHANGELOG.md`](../CHANGELOG.md)
- Contributing & Dev Setup: [`CONTRIBUTING.md`](../CONTRIBUTING.md)
- GitHub Repository: [github.com/Aure0/localspace](https://github.com/Aure0/localspace)
