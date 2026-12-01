"""Rich CLI visual renderers for LocalSpace subcommands."""

from __future__ import annotations

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from localspace import __version__
from localspace.engine.models import is_model_downloaded
from localspace.paths import get_config_file, get_home, get_models_dir, get_outputs_dir
from localspace.recipes.loader import CATEGORY_META, CATEGORY_ORDER
from localspace.recipes.schema import Recipe
from localspace.state import AppConfig, SpaceInstallState, SpaceSettings
from localspace.system.compat import CompatibilityReport, ComputePlan
from localspace.system.probe import SystemProfile
from localspace.tui.themes import CATEGORY_GLYPHS

console = Console()

COMPAT_CLI_COLORS = {
    "runs_great": "bold green",
    "tight_fit": "bold yellow",
    "cpu_slow": "yellow",
    "unsupported": "bold red",
}


def print_banner() -> None:
    t = Text()
    t.append("✦ LocalSpace", style="bold #7aa2f7")
    t.append(f" v{__version__}", style="dim")
    t.append("  ·  Open-Source Local AI Spaces in Your Terminal", style="dim italic")
    console.print(t)


def render_doctor(profile: SystemProfile, plan: ComputePlan) -> None:
    """Render a crisp, high-readability System Doctor & Compute Plan report."""
    print_banner()
    console.print()

    hw = Table.grid(padding=(0, 2))
    hw.add_column(style="bold cyan", width=22)
    hw.add_column()
    hw.add_row("Operating System", f"{profile.os_pretty} ({profile.arch})")
    avx = ", ".join(x for x, ok in (("AVX2", profile.cpu_avx2), ("AVX-512", profile.cpu_avx512)) if ok)
    hw.add_row(
        "CPU",
        f"{profile.cpu_model} ({profile.cpu_cores_physical}P/{profile.cpu_cores_logical}L)"
        + (f" [{avx}]" if avx else ""),
    )
    hw.add_row("System RAM", f"{profile.ram_total_gb:.2f} GB total ({profile.ram_available_gb:.2f} GB free)")
    hw.add_row("Storage", f"{profile.disk_free_gb:.1f} GB free / {profile.disk_total_gb:.1f} GB ({get_home()})")

    if profile.nvidia_gpus:
        for g in profile.nvidia_gpus:
            cap = f" · sm_{g.compute_capability.replace('.', '')}" if g.compute_capability else ""
            drv = f" · Driver {g.driver_version}" if g.driver_version else ""
            hw.add_row(
                f"NVIDIA GPU #{g.index}",
                Text(f"{g.name} · {g.vram_total_gb:.1f} GB VRAM{cap}{drv}", style="bold green"),
            )
        hw.add_row("Driver Max CUDA", profile.cuda_driver_version or "Unknown")
        hw.add_row("CUDA Toolkit (nvcc)", profile.cuda_toolkit_version or "Not needed (prebuilt wheels)")
    else:
        hw.add_row("GPU", Text("No NVIDIA CUDA GPU detected — using optimized CPU fallback", style="yellow"))

    hw.add_row("Resolved Backend", Text(f"{plan.backend.upper()} (VRAM Tier: {plan.vram_tier})", style="bold magenta"))
    hw.add_row("PyTorch Wheel Index", Text(plan.torch_index_url, style="underline cyan"))
    hw.add_row("ONNX Runtime Pkg", plan.onnxruntime_package)
    hw.add_row("Auto-Selection Note", Text(plan.reason, style="dim"))

    console.print(Panel(hw, title="[bold]◆ Hardware & Compute Plan[/bold]", border_style="#7aa2f7", box=box.ROUNDED))

    tools_tbl = Table(box=box.ROUNDED, border_style="dim", expand=True, title="Toolchain Health")
    tools_tbl.add_column("Tool", style="bold")
    tools_tbl.add_column("Status")
    tools_tbl.add_column("Version")
    tools_tbl.add_column("Location", style="dim")

    for name in ("uv", "git", "ffmpeg", "python"):
        st = profile.tools.get(name)
        if st and st.available:
            badge = "[bold green]✓ Ready (Managed)[/bold green]" if st.managed else "[bold green]✓ Ready[/bold green]"
            tools_tbl.add_row(name, badge, st.version or "-", st.path or "-")
        else:
            note = "[yellow]○ Auto-installed on demand[/yellow]" if name in ("uv", "ffmpeg") else "[red]✖ Missing[/red]"
            tools_tbl.add_row(name, note, "-", "Run `localspace doctor --bootstrap`" if name in ("uv", "ffmpeg") else "Install git")

    console.print(tools_tbl)


def _add_space_rows(
    tbl: Table,
    recipes: list[Recipe],
    states: dict[str, SpaceInstallState],
    compats: dict[str, CompatibilityReport],
    config: AppConfig | None = None,
    include_category: bool = True,
) -> None:
    favs = config.favorite_ids() if config else set()
    for rec in recipes:
        st = states[rec.id]
        comp = compats[rec.id]
        ss = config.get_space_settings(rec.id) if config else SpaceSettings()
        cat_label, _ = CATEGORY_META.get(rec.category, (rec.category, "✦"))
        cat_glyph = CATEGORY_GLYPHS.get(rec.category, "✦")
        cstyle = COMPAT_CLI_COLORS.get(comp.level, "white")
        status_str = {
            "installed": "[bold green]✓ Installed[/bold green]",
            "broken": "[bold red]! Repair[/bold red]",
            "installing": "[yellow]… Installing[/yellow]",
        }.get(st.status, "[dim]○ Available[/dim]")
        modes = ", ".join(rec.launch.modes.keys())
        star = "[bold yellow]★ [/bold yellow]" if rec.id in favs else ""
        gear = " [cyan]⚙[/cyan]" if ss.has_overrides() else ""
        title_cell = f"{star}[bold]{rec.name}[/bold]{gear}\n[dim]{rec.tagline}[/dim]"
        if include_category:
            tbl.add_row(
                rec.id,
                title_cell,
                f"{cat_glyph} {cat_label}",
                Text(f"{comp.badge_icon} {comp.badge_label}", style=cstyle),
                status_str,
                modes,
            )
        else:
            tbl.add_row(
                rec.id,
                title_cell,
                Text(f"{comp.badge_icon} {comp.badge_label}", style=cstyle),
                status_str,
                modes,
            )


def render_spaces_table(
    recipes: list[Recipe],
    states: dict[str, SpaceInstallState],
    compats: dict[str, CompatibilityReport],
    config: AppConfig | None = None,
    grouped: bool = False,
) -> None:
    if grouped:
        by_cat: dict[str, list[Recipe]] = {}
        for r in recipes:
            by_cat.setdefault(r.category, []).append(r)
        for cat in CATEGORY_ORDER:
            items = by_cat.get(cat)
            if not items:
                continue
            cat_label, _ = CATEGORY_META.get(cat, (cat.title(), "✦"))
            cat_glyph = CATEGORY_GLYPHS.get(cat, "✦")
            tbl = Table(
                title=f"{cat_glyph} {cat_label} ({len(items)})",
                box=box.ROUNDED,
                border_style="#7aa2f7",
                header_style="bold cyan",
                expand=True,
            )
            tbl.add_column("ID", style="bold cyan", no_wrap=True)
            tbl.add_column("Space", ratio=3)
            tbl.add_column("Compatibility", no_wrap=True)
            tbl.add_column("Status", no_wrap=True)
            tbl.add_column("Modes", style="dim", no_wrap=True)
            _add_space_rows(tbl, items, states, compats, config=config, include_category=False)
            console.print(tbl)
        console.print(f"[dim]Showing {len(recipes)} Space(s) across {len(by_cat)} category(ies).[/dim]")
        return

    tbl = Table(
        title=f"✦ LocalSpace Curated Catalog ({len(recipes)} Spaces)",
        box=box.ROUNDED,
        border_style="#7aa2f7",
        header_style="bold cyan",
        expand=True,
    )
    tbl.add_column("ID", style="bold cyan", no_wrap=True)
    tbl.add_column("Space", ratio=3)
    tbl.add_column("Category", no_wrap=True)
    tbl.add_column("Compatibility", no_wrap=True)
    tbl.add_column("Status", no_wrap=True)
    tbl.add_column("Modes", style="dim", no_wrap=True)
    _add_space_rows(tbl, recipes, states, compats, config=config, include_category=True)
    console.print(tbl)


def render_space_info(
    recipe: Recipe,
    state: SpaceInstallState,
    compat: CompatibilityReport,
    plan: ComputePlan,
    config: AppConfig | None = None,
) -> None:
    cat_label, _ = CATEGORY_META.get(recipe.category, (recipe.category, "✦"))
    cat_glyph = CATEGORY_GLYPHS.get(recipe.category, "✦")
    ss = config.get_space_settings(recipe.id) if config else SpaceSettings()
    eff = ss.resolve()

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan", width=20)
    grid.add_column()
    grid.add_row("Tagline", recipe.tagline)
    grid.add_row("Category", f"{cat_glyph} {cat_label}  ·  License: {recipe.license}")
    grid.add_row("Status", state.status.upper() + (f" ({state.backend})" if state.status == "installed" else ""))
    grid.add_row(
        "Compatibility",
        Text(f"{compat.badge_icon} {compat.badge_label}", style=COMPAT_CLI_COLORS.get(compat.level, "white")),
    )
    grid.add_row(
        "Requirements",
        f"VRAM min {recipe.requirements.min_vram_gb:.0f}GB / rec {recipe.requirements.recommended_vram_gb:.0f}GB · "
        f"RAM {recipe.requirements.min_ram_gb:.0f}GB · Disk ~{recipe.requirements.disk_gb:.0f}GB",
    )
    combined = [*compat.resolved_args, *eff.extra_args]
    grid.add_row(
        "Effective Flags",
        " ".join(combined) if combined else "(default optimal flags)",
    )
    py_ver = eff.python_version_override or recipe.install.python_version
    grid.add_row(
        "Install Strategy",
        f"{recipe.install.strategy} (Python {py_ver})"
        if recipe.install.strategy != "github_release"
        else "Prebuilt GitHub Release",
    )
    if ss.has_overrides() or ss.favorite:
        bits = []
        if ss.favorite:
            bits.append("★ Favorite")
        if eff.profile_name:
            bits.append(f"profile={eff.profile_name}")
        if eff.backend_override != "auto":
            bits.append(f"backend={eff.backend_override}")
        if eff.vram_tier_override != "auto":
            bits.append(f"vram_tier={eff.vram_tier_override}")
        if eff.port:
            bits.append(f"port={eff.port}")
        if eff.host:
            bits.append(f"host={eff.host}")
        if eff.env:
            bits.append(f"{len(eff.env)} custom env var(s)")
        grid.add_row("Space Settings", Text(" · ".join(bits), style="bold magenta"))
    if recipe.repo_url:
        grid.add_row("Repository", recipe.repo_url)
    grid.add_row("Description", recipe.description.strip())

    console.print(
        Panel(
            grid,
            title=f"[bold]{cat_glyph} {recipe.name} ({recipe.id})[/bold]",
            border_style="#7aa2f7",
            box=box.ROUNDED,
        )
    )

    if recipe.models:
        mtbl = Table(title="Available Models", box=box.SIMPLE_HEAVY, expand=True)
        mtbl.add_column("Model ID", style="bold")
        mtbl.add_column("Name")
        mtbl.add_column("Size")
        mtbl.add_column("Status")
        for m in recipe.models:
            dl = is_model_downloaded(recipe.id, m)
            tag = ""
            if eff.default_model_id == m.id:
                tag = " [bold magenta]⚙ Pinned Default[/bold magenta]"
            elif m.id == compat.recommended_model_id:
                tag = " [bold yellow]★ Recommended[/bold yellow]"
            mtbl.add_row(
                m.id,
                m.name + tag,
                f"{m.size_gb:.2f} GB",
                "[bold green]✓ Ready[/bold green]" if dl else "[dim]Not downloaded[/dim]",
            )
        console.print(mtbl)


def render_global_config(config: AppConfig, show_secrets: bool = False) -> None:
    """Render Global Settings & customized per-Space overview cleanly."""
    tbl = Table(
        title=f"⚙ LocalSpace Global Settings ({get_config_file()})",
        box=box.ROUNDED,
        border_style="#7aa2f7",
        expand=True,
    )
    tbl.add_column("Key", style="bold cyan", no_wrap=True)
    tbl.add_column("Value")
    tbl.add_column("Notes", style="dim")

    def _secret(v: str | None) -> str:
        if not v:
            return "[dim](not set)[/dim]"
        return v if show_secrets else f"{v[:4]}••••{v[-2:]}" if len(v) > 8 else "••••••"

    rows = [
        ("theme", config.theme, "tokyo-night | catppuccin-mocha | high-contrast"),
        ("default_sort", config.default_sort, "category | fit | name | installed"),
        ("default_fit_filter", config.default_fit_filter, "all | runs_great | cpu_friendly | compatible"),
        ("telemetry_interval_sec", str(config.telemetry_interval_sec), "Live CPU/RAM/GPU refresh cadence"),
        ("default_host", config.default_host, "Default WebUI bind address"),
        ("auto_open_browser", str(config.auto_open_browser), "Open Space window automatically when Studio is ready"),
        ("open_in_app_window", str(config.open_in_app_window), "Launch Spaces in a dedicated standalone app window"),
        ("auto_download_default_model", str(config.auto_download_default_model), "Auto-fetch default GGUF/model on launch"),
        ("prefer_cpu", str(config.prefer_cpu), "Force CPU backend globally"),
        ("torch_index_override", config.torch_index_override, "auto | cu128 | cu126 | cu124 | cu121 | cu118 | cpu"),
        ("cuda_visible_devices", config.cuda_visible_devices or "(auto)", "Multi-GPU selector (e.g. 0 or 0,1)"),
        ("models_dir_override", config.models_dir_override or f"(default: {get_models_dir()})", "Local Model Vault location"),
        ("outputs_dir_override", config.outputs_dir_override or f"(default: {get_outputs_dir()})", "Generated media output location"),
        ("huggingface_token", _secret(config.huggingface_token), "HF_TOKEN for gated checkpoints"),
        ("github_token", _secret(config.github_token), "GITHUB_TOKEN for higher API rate limits"),
        ("hf_endpoint", config.hf_endpoint or "(default: https://huggingface.co)", "Custom HF Hub mirror"),
        ("http_proxy", config.http_proxy or "(none)", "HTTP/HTTPS proxy URL"),
    ]
    for k, v, note in rows:
        tbl.add_row(k, v, note)
    console.print(tbl)

    if config.space_settings:
        stbl = Table(title="Per-Space Customizations & Favorites", box=box.SIMPLE_HEAVY, expand=True)
        stbl.add_column("Space ID", style="bold cyan")
        stbl.add_column("Fav")
        stbl.add_column("Active Profile")
        stbl.add_column("Overrides")
        for sid, ss in sorted(config.space_settings.items()):
            bits = []
            if ss.backend_override != "auto":
                bits.append(f"backend={ss.backend_override}")
            if ss.vram_tier_override != "auto":
                bits.append(f"tier={ss.vram_tier_override}")
            if ss.port:
                bits.append(f"port={ss.port}")
            if ss.host:
                bits.append(f"host={ss.host}")
            if ss.default_model_id:
                bits.append(f"model={ss.default_model_id}")
            if ss.extra_args:
                bits.append(f"args={len(ss.extra_args)}")
            if ss.env:
                bits.append(f"env={len(ss.env)}")
            if ss.profiles:
                bits.append(f"profiles={len(ss.profiles)}")
            stbl.add_row(
                sid,
                "[bold yellow]★[/bold yellow]" if ss.favorite else "[dim]-[/dim]",
                ss.active_profile or "[dim]base[/dim]",
                ", ".join(bits) or "[dim]-[/dim]",
            )
        console.print(stbl)


def render_space_settings(space_id: str, ss: SpaceSettings) -> None:
    """Render full per-Space settings and saved Launch Profiles."""
    tbl = Table(
        title=f"⚙ Space Settings: {space_id}",
        box=box.ROUNDED,
        border_style="#7aa2f7",
        expand=True,
    )
    tbl.add_column("Setting", style="bold cyan", width=26)
    tbl.add_column("Value")
    tbl.add_row("favorite", "★ Yes" if ss.favorite else "No")
    tbl.add_row("active_profile", ss.active_profile or "(none — base settings)")
    tbl.add_row("backend_override", ss.backend_override)
    tbl.add_row("vram_tier_override", ss.vram_tier_override)
    tbl.add_row("port", str(ss.port) if ss.port else "(recipe default)")
    tbl.add_row("host", ss.host or "(inherit global)")
    tbl.add_row("default_model_id", ss.default_model_id or "(auto)")
    tbl.add_row("extra_args", " ".join(ss.extra_args) if ss.extra_args else "(none)")
    tbl.add_row(
        "env",
        "\n".join(f"{k}={v}" for k, v in ss.env.items()) if ss.env else "(none)",
    )
    tbl.add_row("python_version_override", ss.python_version_override or "(recipe default)")
    tbl.add_row("git_ref_override", ss.git_ref_override or "(recipe default)")
    tbl.add_row("extra_pip_packages", ", ".join(ss.extra_pip_packages) if ss.extra_pip_packages else "(none)")
    tbl.add_row("output_dir_override", ss.output_dir_override or "(default)")
    tbl.add_row(
        "auto_open_browser",
        "inherit" if ss.auto_open_browser is None else str(ss.auto_open_browser),
    )
    console.print(tbl)

    if ss.profiles:
        ptbl = Table(title="Saved Launch Profiles", box=box.SIMPLE_HEAVY, expand=True)
        ptbl.add_column("Profile", style="bold yellow")
        ptbl.add_column("Backend / Tier")
        ptbl.add_column("Model / Port")
        ptbl.add_column("Extra Args & Env")
        for pname, prof in sorted(ss.profiles.items()):
            mark = " (ACTIVE)" if ss.active_profile == pname else ""
            ptbl.add_row(
                pname + mark,
                f"{prof.backend_override} / {prof.vram_tier_override}",
                f"{prof.model_id or 'auto'} · port {prof.port or 'auto'}",
                f"{' '.join(prof.extra_args) or '-'} | {len(prof.env)} env",
            )
        console.print(ptbl)
