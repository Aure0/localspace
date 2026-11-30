# Contributing to LocalSpace

Thank you for helping make open-source local AI effortless to install and run!

## Development Setup

```bash
git clone https://github.com/Aure0/localspace.git
cd localspace
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
```

Run the test suite and linter before submitting changes:

```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests
```

On Windows PowerShell:

```powershell
.venv\Scripts\pytest.exe -v
.venv\Scripts\ruff.exe check src tests
```

## Documentation Policy (Living Docs)

**Every change to LocalSpace must keep `docs/` and `CHANGELOG.md` up to date in the same PR/commit:**

- **New or updated Space recipe** → Update [`docs/spaces-catalog.md`](docs/spaces-catalog.md) and the starter catalog summary in [`README.md`](README.md).
- **New or modified CLI subcommand/flag** → Update [`docs/cli-reference.md`](docs/cli-reference.md).
- **TUI shortcut, tab, modal, or theme changes** → Update [`docs/tui-guide.md`](docs/tui-guide.md) (and refresh screenshots in `docs/assets/` when layouts change).
- **Recipe schema changes** → Update [`docs/recipe-authoring.md`](docs/recipe-authoring.md).
- **Hardware/backend or installer engine changes** → Update [`docs/architecture.md`](docs/architecture.md) and [`docs/troubleshooting.md`](docs/troubleshooting.md).
- **Any user-facing change** → Add an entry under `CHANGELOG.md`.

## Adding a New Local AI Space

1. Scaffold a recipe:
   ```bash
   localspace recipes new my-space-id
   ```
2. Follow [`docs/recipe-authoring.md`](docs/recipe-authoring.md) to configure hardware tiers, PyTorch/ONNX wheels, skip-packages, zero-error patches, models, and launch modes.
3. Validate it:
   ```bash
   localspace recipes validate ~/.localspace/recipes/my-space-id.yaml
   ```
4. Move the validated YAML into `src/localspace/recipes/builtin/`, test install + launch on CPU and/or CUDA, and update `docs/spaces-catalog.md` and `tests/test_recipes_and_engine.py`.
