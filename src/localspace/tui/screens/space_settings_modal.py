"""Comprehensive Per-Space Settings & Launch Profiles modal (zero code edits required)."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Select, Static, TextArea

from localspace.recipes.schema import Recipe
from localspace.state import (
    AppConfig,
    LaunchProfile,
    SpaceSettings,
    format_args_text,
    format_env_text,
    parse_args_text,
    parse_env_text,
    save_config,
)


class SpaceSettingsModal(ModalScreen[bool | None]):
    """Interactive editor for per-Space compute, runtime, install overrides, and named Launch Profiles."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, recipe: Recipe, config: AppConfig) -> None:
        super().__init__()
        self._recipe = recipe
        self._config = config
        self._ss: SpaceSettings = config.get_space_settings(recipe.id).model_copy(deep=True)
        self._syncing = False

    def _default_port_hint(self) -> str:
        mode = self._recipe.launch.modes.get(self._recipe.launch.default_mode)
        if mode and mode.default_port:
            return f"Recipe default: {mode.default_port}"
        return "Auto"

    def _profile_options(self) -> list[tuple[str, str]]:
        return [
            ("(None — Base Space Settings)", "__none__"),
            *((f"Preset: {name}", name) for name in sorted(self._ss.profiles.keys())),
        ]

    def compose(self) -> ComposeResult:
        ss = self._ss
        model_opts = [("(Auto — hardware recommended)", "__auto__")] + [
            (f"{m.name} ({m.size_gb:.1f} GB)", m.id) for m in self._recipe.models
        ]
        cur_model = ss.default_model_id if any(m.id == ss.default_model_id for m in self._recipe.models) else "__auto__"
        cur_browser = "inherit" if ss.auto_open_browser is None else ("always" if ss.auto_open_browser else "never")
        cur_prof = ss.active_profile if ss.active_profile in ss.profiles else "__none__"

        with Vertical(classes="modal-dialog"):
            hdr = Text()
            hdr.append(f"⚙ Space Settings — {self._recipe.icon} {self._recipe.name}", style="bold")
            hdr.append(f"  ({self._recipe.id})", style="dim")
            hdr.append("\nCustomize compute, flags, environment, models, and Launch Profiles without editing code.", style="dim")
            yield Static(hdr, classes="modal-header")

            with VerticalScroll(id="space-settings-scroll"):
                # 1. Launch Profiles (Presets)
                with Vertical(classes="section-card"):
                    yield Static("1. Launch Profiles (Named Presets)", classes="section-title")
                    yield Static(
                        "Switch presets or save your current settings below as a reusable profile.",
                        classes="form-field-help",
                    )
                    with Horizontal(classes="settings-row"):
                        yield Select(
                            self._profile_options(),
                            value=cur_prof,
                            allow_blank=False,
                            id="ss-active-profile",
                        )
                        yield Input(placeholder="New profile name (e.g. Fast Draft)", id="ss-profile-name")
                        yield Button("💾 Save Profile", id="btn-ss-save-profile", variant="primary")
                        yield Button("🗑 Delete", id="btn-ss-del-profile", variant="error")
                    with Horizontal(classes="settings-quick-row"):
                        yield Static("Quick Templates:", classes="settings-inline-label")
                        yield Button("⚡ Fast Draft", id="btn-preset-fast", variant="default")
                        yield Button("💎 High Quality", id="btn-preset-quality", variant="default")
                        yield Button("🖥 CPU Safe", id="btn-preset-cpu", variant="default")

                # 2. Compute & Runtime Overrides
                with Vertical(classes="section-card"):
                    yield Static("2. Compute, Model & Server Overrides", classes="section-title")
                    with Horizontal(classes="settings-grid-row"):
                        with Vertical(classes="settings-col"):
                            yield Static("Compute Backend", classes="form-field-label")
                            yield Select(
                                [("Auto (Inherit Global)", "auto"), ("Force CUDA GPU", "cuda"), ("Force CPU", "cpu")],
                                value=ss.backend_override,
                                allow_blank=False,
                                id="ss-backend",
                            )
                        with Vertical(classes="settings-col"):
                            yield Static("VRAM Tier Override", classes="form-field-label")
                            yield Select(
                                [
                                    ("Auto-Detect VRAM", "auto"),
                                    ("CPU Tier", "cpu"),
                                    ("Low (4–6 GB)", "low"),
                                    ("Medium (6–10 GB)", "medium"),
                                    ("High (12–16 GB)", "high"),
                                    ("Ultra (24+ GB)", "ultra"),
                                ],
                                value=ss.vram_tier_override,
                                allow_blank=False,
                                id="ss-vram-tier",
                            )
                        with Vertical(classes="settings-col"):
                            yield Static("Auto-Open Browser", classes="form-field-label")
                            yield Select(
                                [("Inherit Global", "inherit"), ("Always Open", "always"), ("Never Open", "never")],
                                value=cur_browser,
                                allow_blank=False,
                                id="ss-browser",
                            )

                    with Horizontal(classes="settings-grid-row"):
                        with Vertical(classes="settings-col"):
                            yield Static("Custom Server Port", classes="form-field-label")
                            yield Input(
                                value=str(ss.port) if ss.port else "",
                                placeholder=self._default_port_hint(),
                                id="ss-port",
                            )
                        with Vertical(classes="settings-col"):
                            yield Static("Custom Bind Host", classes="form-field-label")
                            yield Input(
                                value=ss.host or "",
                                placeholder=f"Global: {self._config.default_host} (or 0.0.0.0 for LAN)",
                                id="ss-host",
                            )
                        with Vertical(classes="settings-col"):
                            yield Static("Preferred Default Model", classes="form-field-label")
                            yield Select(model_opts, value=cur_model, allow_blank=False, id="ss-model")

                # 3. Custom CLI Flags, Env & Output Dir
                with Vertical(classes="section-card"):
                    yield Static("3. Extra Launch Flags, Environment Variables & Output Folder", classes="section-title")
                    yield Static("Extra CLI Launch Arguments (appended automatically on launch)", classes="form-field-label")
                    yield Input(
                        value=format_args_text(ss.extra_args),
                        placeholder="e.g. --lowvram --preview-method auto --ctx-size 8192",
                        id="ss-extra-args",
                    )
                    yield Static("Custom Environment Variables (one KEY=VALUE per line)", classes="form-field-label")
                    env_ta = TextArea(format_env_text(ss.env), id="ss-env")
                    env_ta.styles.height = 5
                    yield env_ta
                    yield Static("Custom Output Directory Override (blank = default ~/.localspace/outputs/<id>)", classes="form-field-label")
                    yield Input(
                        value=ss.output_dir_override or "",
                        placeholder="/path/to/custom/outputs",
                        id="ss-output-dir",
                    )

                # 4. Install & Dependency Overrides
                with Vertical(classes="section-card"):
                    yield Static("4. Installation & Dependency Overrides (applied on Install / Reinstall)", classes="section-title")
                    with Horizontal(classes="settings-grid-row"):
                        with Vertical(classes="settings-col"):
                            yield Static("Python Version Override", classes="form-field-label")
                            yield Input(
                                value=ss.python_version_override or "",
                                placeholder=f"Recipe default: {self._recipe.install.python_version}",
                                id="ss-python",
                            )
                        with Vertical(classes="settings-col"):
                            yield Static("Git Branch / Tag / Ref", classes="form-field-label")
                            yield Input(
                                value=ss.git_ref_override or "",
                                placeholder=self._recipe.install.git_ref or "Default branch",
                                id="ss-git-ref",
                            )
                    yield Static("Extra Pip Packages (space or comma separated)", classes="form-field-label")
                    yield Input(
                        value=" ".join(ss.extra_pip_packages),
                        placeholder="e.g. xformers sageattention triton",
                        id="ss-extra-pip",
                    )

            yield Static("", id="ss-status")
            with Horizontal(classes="modal-footer"):
                yield Button("↺ Reset Defaults", id="btn-ss-reset", variant="error")
                yield Button("Cancel", id="btn-ss-cancel", variant="default")
                yield Button("✓ Save Space Settings", id="btn-ss-save", variant="success")

    def _set_status(self, msg: str, error: bool = False) -> None:
        st = self.query_one("#ss-status", Static)
        st.update(Text(msg, style="bold red" if error else "bold green"))

    def _read_form_into_settings(self) -> tuple[SpaceSettings, str | None]:
        ss = self._ss.model_copy(deep=True)

        port_raw = self.query_one("#ss-port", Input).value.strip()
        if port_raw:
            try:
                p = int(port_raw)
                if not (1024 <= p <= 65535):
                    return ss, "Port must be between 1024 and 65535."
                ss.port = p
            except ValueError:
                return ss, f"Invalid port number: {port_raw!r}"
        else:
            ss.port = None

        ss.host = self.query_one("#ss-host", Input).value.strip() or None
        ss.backend_override = str(self.query_one("#ss-backend", Select).value)  # type: ignore[assignment]
        ss.vram_tier_override = str(self.query_one("#ss-vram-tier", Select).value)  # type: ignore[assignment]

        browser_val = str(self.query_one("#ss-browser", Select).value)
        ss.auto_open_browser = None if browser_val == "inherit" else (browser_val == "always")

        model_val = str(self.query_one("#ss-model", Select).value)
        ss.default_model_id = None if model_val == "__auto__" else model_val

        ss.extra_args = parse_args_text(self.query_one("#ss-extra-args", Input).value)
        ss.env = parse_env_text(self.query_one("#ss-env", TextArea).text)
        ss.output_dir_override = self.query_one("#ss-output-dir", Input).value.strip() or None

        ss.python_version_override = self.query_one("#ss-python", Input).value.strip() or None
        ss.git_ref_override = self.query_one("#ss-git-ref", Input).value.strip() or None
        pip_raw = self.query_one("#ss-extra-pip", Input).value.strip()
        ss.extra_pip_packages = [p for p in pip_raw.replace(",", " ").split() if p]

        prof_val = str(self.query_one("#ss-active-profile", Select).value)
        ss.active_profile = None if prof_val == "__none__" else prof_val
        return ss, None

    def _refresh_profile_dropdown(self, active: str | None) -> None:
        self._syncing = True
        try:
            sel = self.query_one("#ss-active-profile", Select)
            sel.set_options(self._profile_options())
            sel.value = active if (active and active in self._ss.profiles) else "__none__"
        finally:
            self._syncing = False

    def _apply_quick_preset(self, name: str, backend: str, vram_tier: str, extra_args: list[str], desc: str) -> None:
        prof = LaunchProfile(
            name=name,
            description=desc,
            backend_override=backend,  # type: ignore[arg-type]
            vram_tier_override=vram_tier,  # type: ignore[arg-type]
            extra_args=extra_args,
        )
        self._ss.profiles[name] = prof
        self._ss.active_profile = name
        self._refresh_profile_dropdown(name)
        self._set_status(f"Created & activated Launch Profile '{name}' ({desc}). Click Save to apply!")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-ss-cancel":
            self.dismiss(None)
            return

        if bid == "btn-ss-reset":
            self._config.reset_space_settings(self._recipe.id, keep_favorite=True)
            save_config(self._config)
            self.dismiss(True)
            return

        if bid == "btn-preset-fast":
            self._apply_quick_preset("Fast Draft", "auto", "low", [], "Low-VRAM / quick iteration preset")
            return
        if bid == "btn-preset-quality":
            self._apply_quick_preset("High Quality", "auto", "high", [], "High-tier quality preset")
            return
        if bid == "btn-preset-cpu":
            self._apply_quick_preset("CPU Safe", "cpu", "cpu", [], "Force CPU execution safely")
            return

        if bid == "btn-ss-save-profile":
            pname = self.query_one("#ss-profile-name", Input).value.strip()
            if not pname:
                self._set_status("Enter a profile name first (e.g. Fast Draft).", error=True)
                return
            ss, err = self._read_form_into_settings()
            if err:
                self._set_status(err, error=True)
                return
            prof = LaunchProfile(
                name=pname,
                port=ss.port,
                host=ss.host,
                model_id=ss.default_model_id,
                backend_override=ss.backend_override,
                vram_tier_override=ss.vram_tier_override,
                extra_args=list(ss.extra_args),
                env=dict(ss.env),
            )
            self._ss.profiles[pname] = prof
            self._ss.active_profile = pname
            self._refresh_profile_dropdown(pname)
            self.query_one("#ss-profile-name", Input).value = ""
            self._set_status(f"Saved Launch Profile '{pname}'. Click 'Save Space Settings' to persist.")
            return

        if bid == "btn-ss-del-profile":
            sel_val = str(self.query_one("#ss-active-profile", Select).value)
            if sel_val == "__none__" or sel_val not in self._ss.profiles:
                self._set_status("Select a saved profile to delete.", error=True)
                return
            del self._ss.profiles[sel_val]
            self._ss.active_profile = None
            self._refresh_profile_dropdown(None)
            self._set_status(f"Deleted profile '{sel_val}'. Click Save to persist.")
            return

        if bid == "btn-ss-save":
            ss, err = self._read_form_into_settings()
            if err:
                self._set_status(err, error=True)
                return
            self._config.set_space_settings(self._recipe.id, ss)
            save_config(self._config)
            self.dismiss(True)

    def action_cancel(self) -> None:
        self.dismiss(None)
