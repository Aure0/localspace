"""Dedicated Global Settings dashboard tab (Tab 5) for full user control without editing code."""

from __future__ import annotations

from pathlib import Path

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Input, Select, Static, Switch

from localspace.paths import get_config_file, get_models_dir, get_outputs_dir
from localspace.state import (
    AppConfig,
    export_config_file,
    import_config_file,
    save_config,
)
from localspace.tui.themes import THEME_LABELS, THEME_ORDER


class SettingsView(Vertical):
    """Categorized Global Settings editor with always-visible Save bar, JSON backup/restore, and reset."""

    class ConfigUpdated(Message):
        def __init__(self, config: AppConfig, message: str) -> None:
            super().__init__()
            self.config = config
            self.message = message

    def __init__(self, config: AppConfig) -> None:
        super().__init__(id="settings-view")
        self._config = config.model_copy(deep=True)

    def compose(self) -> ComposeResult:
        cfg = self._config
        theme_opts = [(THEME_LABELS.get(t, t), t) for t in THEME_ORDER]
        sort_opts = [
            ("Category (Default)", "category"),
            ("Best Hardware Fit", "fit"),
            ("Name (A–Z)", "name"),
            ("Installed First", "installed"),
        ]
        fit_opts = [
            ("All Spaces", "all"),
            ("● Runs Great Only", "runs_great"),
            ("⚡ CPU-Friendly Only", "cpu_friendly"),
            ("✓ Hide Unsupported", "compatible"),
        ]
        torch_opts = [
            ("Auto-Detect Safe CUDA/CPU", "auto"),
            ("CUDA 12.8 (cu128 — Blackwell/Latest)", "cu128"),
            ("CUDA 12.6 (cu126)", "cu126"),
            ("CUDA 12.4 (cu124)", "cu124"),
            ("CUDA 12.1 (cu121)", "cu121"),
            ("CUDA 11.8 (cu118 — Legacy)", "cu118"),
            ("CPU-Only Wheels (cpu)", "cpu"),
        ]

        with VerticalScroll(id="settings-scroll"):
            header = Text()
            header.append("⚙ Global LocalSpace Settings", style="bold")
            header.append(f"   ({get_config_file()})", style="dim")
            header.append(
                "\nConfigure themes, GPU/CUDA overrides, storage directories, tokens, mirrors, and defaults.",
                style="dim",
            )
            yield Static(header, classes="detail-hero")

            # 1. Appearance & Catalog
            with Vertical(classes="section-card"):
                yield Static("1. Appearance & Catalog Defaults", classes="section-title")
                with Horizontal(classes="settings-grid-row"):
                    with Vertical(classes="settings-col"):
                        yield Static("Color Theme", classes="form-field-label")
                        yield Select(
                            theme_opts,
                            value=cfg.theme if cfg.theme in THEME_ORDER else THEME_ORDER[0],
                            allow_blank=False,
                            id="gs-theme",
                        )
                    with Vertical(classes="settings-col"):
                        yield Static("Default Catalog Sort", classes="form-field-label")
                        yield Select(sort_opts, value=cfg.default_sort, allow_blank=False, id="gs-sort")
                    with Vertical(classes="settings-col"):
                        yield Static("Default Fit Filter", classes="form-field-label")
                        yield Select(fit_opts, value=cfg.default_fit_filter, allow_blank=False, id="gs-fit")
                    with Vertical(classes="settings-col"):
                        yield Static("Telemetry Interval (s)", classes="form-field-label")
                        yield Input(value=str(cfg.telemetry_interval_sec), placeholder="2.0", id="gs-telemetry")

            # 2. Compute & GPU
            with Vertical(classes="section-card"):
                yield Static("2. Compute, GPU & PyTorch Wheel Overrides", classes="section-title")
                with Horizontal(classes="settings-grid-row"):
                    with Vertical(classes="settings-col"):
                        yield Static("PyTorch Wheel Index Override", classes="form-field-label")
                        yield Select(torch_opts, value=cfg.torch_index_override, allow_blank=False, id="gs-torch-idx")
                    with Vertical(classes="settings-col"):
                        yield Static("CUDA_VISIBLE_DEVICES (Multi-GPU)", classes="form-field-label")
                        yield Input(
                            value=cfg.cuda_visible_devices or "",
                            placeholder="Auto (e.g. 0 or 0,1)",
                            id="gs-cuda-devices",
                        )
                    with Vertical(classes="settings-col-narrow"):
                        yield Static("Force CPU Globally", classes="form-field-label")
                        yield Switch(value=cfg.prefer_cpu, id="gs-prefer-cpu")

            # 3. Launch & Storage
            with Vertical(classes="section-card"):
                yield Static("3. Launch Behavior & Storage Directories", classes="section-title")
                with Horizontal(classes="settings-grid-row"):
                    with Vertical(classes="settings-col"):
                        yield Static("Default Bind Host", classes="form-field-label")
                        yield Input(value=cfg.default_host, placeholder="127.0.0.1 or 0.0.0.0", id="gs-host")
                    with Vertical(classes="settings-col-narrow"):
                        yield Static("Auto-Open Browser", classes="form-field-label")
                        yield Switch(value=cfg.auto_open_browser, id="gs-open-browser")
                    with Vertical(classes="settings-col-narrow"):
                        yield Static("Auto-Download Default Model", classes="form-field-label")
                        yield Switch(value=cfg.auto_download_default_model, id="gs-auto-model")

                with Horizontal(classes="settings-grid-row"):
                    with Vertical(classes="settings-col"):
                        yield Static(f"Models Vault Directory Override (active: {get_models_dir()})", classes="form-field-label")
                        yield Input(
                            value=cfg.models_dir_override or "",
                            placeholder="Leave blank for ~/.localspace/models",
                            id="gs-models-dir",
                        )
                    with Vertical(classes="settings-col"):
                        yield Static(f"Outputs Directory Override (active: {get_outputs_dir()})", classes="form-field-label")
                        yield Input(
                            value=cfg.outputs_dir_override or "",
                            placeholder="Leave blank for ~/.localspace/outputs",
                            id="gs-outputs-dir",
                        )

            # 4. Tokens & Network
            with Vertical(classes="section-card"):
                yield Static("4. API Tokens, Mirrors & Proxy", classes="section-title")
                with Horizontal(classes="settings-grid-row"):
                    with Vertical(classes="settings-col"):
                        yield Static("HuggingFace Token (HF_TOKEN — gated models)", classes="form-field-label")
                        yield Input(
                            value=cfg.huggingface_token or "",
                            placeholder="hf_...",
                            password=True,
                            id="gs-hf-token",
                        )
                    with Vertical(classes="settings-col"):
                        yield Static("GitHub Token (GITHUB_TOKEN — higher API limits)", classes="form-field-label")
                        yield Input(
                            value=cfg.github_token or "",
                            placeholder="ghp_...",
                            password=True,
                            id="gs-gh-token",
                        )
                with Horizontal(classes="settings-grid-row"):
                    with Vertical(classes="settings-col"):
                        yield Static("HuggingFace Mirror Endpoint (HF_ENDPOINT)", classes="form-field-label")
                        yield Input(
                            value=cfg.hf_endpoint or "",
                            placeholder="Default: https://huggingface.co (e.g. https://hf-mirror.com)",
                            id="gs-hf-endpoint",
                        )
                    with Vertical(classes="settings-col"):
                        yield Static("HTTP / HTTPS Proxy", classes="form-field-label")
                        yield Input(
                            value=cfg.http_proxy or "",
                            placeholder="e.g. http://127.0.0.1:7890",
                            id="gs-proxy",
                        )

            # 5. Backup & Restore
            with Vertical(classes="section-card"):
                yield Static("5. Backup & Restore JSON", classes="section-title")
                with Horizontal(classes="settings-row"):
                    yield Input(
                        value=str(Path.home() / "localspace-settings-backup.json"),
                        placeholder="/path/to/settings.json",
                        id="gs-backup-path",
                    )
                    yield Button("⬆ Export JSON", id="btn-gs-export", variant="default")
                    yield Button("⬇ Import JSON", id="btn-gs-import", variant="default")

        # Always-visible sticky Save/Reset bar
        with Horizontal(id="settings-footer"):
            yield Static("", id="gs-status")
            yield Button("↺ Reset Global Defaults", id="btn-gs-reset", variant="error")
            yield Button("✓ Save & Apply Global Settings", id="btn-gs-save", variant="success")

    def sync_from_config(self, config: AppConfig) -> None:
        """Keep widget inputs in sync when settings change elsewhere (e.g. theme cycle)."""
        self._config = config.model_copy(deep=True)
        if not self.is_mounted:
            return
        self.query_one("#gs-theme", Select).value = (
            config.theme if config.theme in THEME_ORDER else THEME_ORDER[0]
        )
        self.query_one("#gs-sort", Select).value = config.default_sort
        self.query_one("#gs-fit", Select).value = config.default_fit_filter
        self.query_one("#gs-telemetry", Input).value = str(config.telemetry_interval_sec)
        self.query_one("#gs-torch-idx", Select).value = config.torch_index_override
        self.query_one("#gs-cuda-devices", Input).value = config.cuda_visible_devices or ""
        self.query_one("#gs-prefer-cpu", Switch).value = config.prefer_cpu
        self.query_one("#gs-host", Input).value = config.default_host
        self.query_one("#gs-open-browser", Switch).value = config.auto_open_browser
        self.query_one("#gs-auto-model", Switch).value = config.auto_download_default_model
        self.query_one("#gs-models-dir", Input).value = config.models_dir_override or ""
        self.query_one("#gs-outputs-dir", Input).value = config.outputs_dir_override or ""
        self.query_one("#gs-hf-token", Input).value = config.huggingface_token or ""
        self.query_one("#gs-gh-token", Input).value = config.github_token or ""
        self.query_one("#gs-hf-endpoint", Input).value = config.hf_endpoint or ""
        self.query_one("#gs-proxy", Input).value = config.http_proxy or ""

    def _set_status(self, msg: str, error: bool = False) -> None:
        self.query_one("#gs-status", Static).update(
            Text(msg, style="bold red" if error else "bold green")
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""

        if bid == "btn-gs-save":
            try:
                interval = float(self.query_one("#gs-telemetry", Input).value.strip() or "2.0")
                if not (0.5 <= interval <= 30.0):
                    raise ValueError("Telemetry interval must be between 0.5 and 30.0 seconds.")
            except ValueError as exc:
                self._set_status(str(exc), error=True)
                return

            updated = self._config.model_copy(deep=True)
            updated.theme = str(self.query_one("#gs-theme", Select).value)
            updated.default_sort = str(self.query_one("#gs-sort", Select).value)  # type: ignore[assignment]
            updated.default_fit_filter = str(self.query_one("#gs-fit", Select).value)  # type: ignore[assignment]
            updated.telemetry_interval_sec = interval
            updated.torch_index_override = str(self.query_one("#gs-torch-idx", Select).value)  # type: ignore[assignment]
            updated.cuda_visible_devices = self.query_one("#gs-cuda-devices", Input).value.strip() or None
            updated.prefer_cpu = self.query_one("#gs-prefer-cpu", Switch).value
            updated.default_host = self.query_one("#gs-host", Input).value.strip() or "127.0.0.1"
            updated.auto_open_browser = self.query_one("#gs-open-browser", Switch).value
            updated.auto_download_default_model = self.query_one("#gs-auto-model", Switch).value
            updated.models_dir_override = self.query_one("#gs-models-dir", Input).value.strip() or None
            updated.outputs_dir_override = self.query_one("#gs-outputs-dir", Input).value.strip() or None
            updated.huggingface_token = self.query_one("#gs-hf-token", Input).value.strip() or None
            updated.github_token = self.query_one("#gs-gh-token", Input).value.strip() or None
            updated.hf_endpoint = self.query_one("#gs-hf-endpoint", Input).value.strip() or None
            updated.http_proxy = self.query_one("#gs-proxy", Input).value.strip() or None

            save_config(updated)
            self._config = updated
            self._set_status("✓ Saved & applied Global Settings!")
            self.post_message(self.ConfigUpdated(updated, "Global settings saved & applied."))
            return

        if bid == "btn-gs-reset":
            fresh = AppConfig(space_settings=self._config.space_settings)
            save_config(fresh)
            self.sync_from_config(fresh)
            self._set_status("↺ Reset Global Settings to defaults (per-Space settings preserved).")
            self.post_message(self.ConfigUpdated(fresh, "Global settings reset to defaults."))
            return

        if bid == "btn-gs-export":
            raw_path = self.query_one("#gs-backup-path", Input).value.strip()
            if not raw_path:
                self._set_status("Specify an export file path first.", error=True)
                return
            try:
                out = export_config_file(Path(raw_path), include_secrets=False)
                self._set_status(f"✓ Exported settings (tokens redacted) -> {out}")
            except Exception as exc:
                self._set_status(f"Export failed: {exc}", error=True)
            return

        if bid == "btn-gs-import":
            raw_path = self.query_one("#gs-backup-path", Input).value.strip()
            if not raw_path:
                self._set_status("Specify a JSON settings file to import.", error=True)
                return
            try:
                imported = import_config_file(Path(raw_path))
                self.sync_from_config(imported)
                self._set_status(f"✓ Imported settings from {raw_path}")
                self.post_message(self.ConfigUpdated(imported, "Imported settings JSON."))
            except Exception as exc:
                self._set_status(f"Import failed: {exc}", error=True)
