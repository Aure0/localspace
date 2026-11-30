"""Rich CLI visual renderers for LocalSpace subcommands."""

from __future__ import annotations

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from localspace import __version__
from localspace.engine.models import is_model_downloaded
from localspace.paths import get_home
from localspace.recipes.loader import CATEGORY_META
from localspace.recipes.schema import Recipe
from localspace.state import SpaceInstallState
from localspace.system.compat import CompatibilityReport, ComputePlan
from localspace.system.probe import SystemProfile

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

    console.print(Panel(hw, title="[bold]⚡ Hardware & Compute Plan[/bold]", border_style="#7aa2f7", box=box.ROUNDED))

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


def render_spaces_table(
    recipes: list[Recipe],
    states: dict[str, SpaceInstallState],
    compats: dict[str, CompatibilityReport],
) -> None:
    tbl = Table(
        title="✦ LocalSpace Curated Catalog",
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

    for rec in recipes:
        st = states[rec.id]
        comp = compats[rec.id]
        cat_label, cat_icon = CATEGORY_META.get(rec.category, (rec.category, "✦"))
        cstyle = COMPAT_CLI_COLORS.get(comp.level, "white")
        status_str = {
            "installed": "[bold green]✓ Installed[/bold green]",
            "broken": "[bold red]! Repair[/bold red]",
            "installing": "[yellow]… Installing[/yellow]",
        }.get(st.status, "[dim]○ Available[/dim]")
        modes = ", ".join(rec.launch.modes.keys())
        tbl.add_row(
            rec.id,
            f"{rec.icon} [bold]{rec.name}[/bold]\n[dim]{rec.tagline}[/dim]",
            f"{cat_icon} {cat_label}",
            Text(f"{comp.badge_icon} {comp.badge_label}", style=cstyle),
            status_str,
            modes,
        )

    console.print(tbl)


def render_space_info(
    recipe: Recipe,
    state: SpaceInstallState,
    compat: CompatibilityReport,
    plan: ComputePlan,
) -> None:
    cat_label, cat_icon = CATEGORY_META.get(recipe.category, (recipe.category, "✦"))
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan", width=20)
    grid.add_column()
    grid.add_row("Tagline", recipe.tagline)
    grid.add_row("Category", f"{cat_icon} {cat_label}  ·  License: {recipe.license}")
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
    grid.add_row(
        "Auto-Tuned Flags",
        " ".join(compat.resolved_args) if compat.resolved_args else "(default optimal flags)",
    )
    grid.add_row("Install Strategy", f"{recipe.install.strategy} (Python {recipe.install.python_version})" if recipe.install.strategy != "github_release" else "Prebuilt GitHub Release")
    if recipe.repo_url:
        grid.add_row("Repository", recipe.repo_url)
    grid.add_row("Description", recipe.description.strip())

    console.print(
        Panel(
            grid,
            title=f"[bold]{recipe.icon} {recipe.name} ({recipe.id})[/bold]",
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
            rec_tag = " [bold yellow]★ Recommended[/bold yellow]" if m.id == compat.recommended_model_id else ""
            mtbl.add_row(
                m.id,
                m.name + rec_tag,
                f"{m.size_gb:.2f} GB",
                "[bold green]✓ Ready[/bold green]" if dl else "[dim]Not downloaded[/dim]",
            )
        console.print(mtbl)
