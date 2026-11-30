"""Typer CLI entry point combining full-screen TUI hub and scriptable subcommands."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import typer
from rich import box
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

from localspace import __version__
from localspace.cli.render import (
    console,
    render_doctor,
    render_global_config,
    render_space_info,
    render_space_settings,
    render_spaces_table,
)
from localspace.engine.installer import InstallError, install_space, uninstall_space
from localspace.engine.media import render_image_halfblock, render_wav_waveform
from localspace.engine.models import (
    delete_model,
    download_model,
    get_expected_model_path,
    get_vault_disk_usage_bytes,
    is_model_downloaded,
    select_model_for_space,
)
from localspace.engine.process import ProcessSupervisor, resolve_launch_command
from localspace.paths import get_models_dir, get_user_recipes_dir
from localspace.recipes.loader import (
    CATEGORY_ORDER,
    fork_recipe,
    get_recipe,
    import_recipe,
    load_all_recipes,
    load_recipe_file,
    scaffold_recipe,
)
from localspace.state import (
    AppConfig,
    LaunchProfile,
    export_config_file,
    import_config_file,
    load_config,
    load_space_state,
    parse_args_text,
    save_config,
    set_global_config_value,
    set_space_setting_value,
    unset_global_config_value,
    unset_space_setting_value,
)
from localspace.system.compat import (
    evaluate_compatibility,
    resolve_compute_plan,
    resolve_space_compute_plan,
)
from localspace.system.probe import probe_system
from localspace.system.toolchain import ensure_ffmpeg, ensure_uv

app = typer.Typer(
    name="localspace",
    help="✦ LocalSpace — Auto-detecting, zero-error local AI/ML launcher & 55+ Local Spaces hub.",
    no_args_is_help=False,
    rich_markup_mode="rich",
)

models_app = typer.Typer(help="Manage downloaded AI model weights in the Local Model Vault.")
recipes_app = typer.Typer(help="Browse, import, fork, validate, and scaffold YAML Space recipes.")
config_app = typer.Typer(help="Manage Global Settings, Per-Space Settings, and named Launch Profiles.")
config_space_app = typer.Typer(help="View or modify per-Space overrides (port, backend, extra_args, env, etc.).")
config_profile_app = typer.Typer(help="Create, activate, list, or delete named Launch Profiles for a Space.")

config_app.add_typer(config_space_app, name="space")
config_app.add_typer(config_profile_app, name="profile")
app.add_typer(models_app, name="models")
app.add_typer(recipes_app, name="recipes")
app.add_typer(config_app, name="config")

_FIT_RANK = {"runs_great": 0, "tight_fit": 1, "cpu_slow": 2, "unsupported": 3}
_CAT_RANK = {cat: idx for idx, cat in enumerate(CATEGORY_ORDER)}


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"localspace {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def default_callback(
    ctx: typer.Context,
    version: bool = typer.Option(
        False, "--version", "-V", callback=_version_callback, is_eager=True, help="Show version and exit."
    ),
    theme: str | None = typer.Option(
        None, "--theme", help="TUI theme: tokyo-night, catppuccin-mocha, high-contrast."
    ),
    cpu: bool = typer.Option(False, "--cpu", help="Force CPU compute backend."),
) -> None:
    """Launch the interactive LocalSpace Terminal Hub when called with no subcommand."""
    if ctx.invoked_subcommand is None:
        from localspace.tui import LocalSpaceApp

        LocalSpaceApp(initial_theme=theme, force_cpu=cpu).run()


@app.command()
def tui(
    theme: str | None = typer.Option(
        None, "--theme", help="Theme: tokyo-night, catppuccin-mocha, high-contrast."
    ),
    cpu: bool = typer.Option(False, "--cpu", help="Force CPU mode."),
) -> None:
    """Open the full-screen interactive LocalSpace Terminal UI."""
    from localspace.tui import LocalSpaceApp

    LocalSpaceApp(initial_theme=theme, force_cpu=cpu).run()


@app.command()
def doctor(
    as_json: bool = typer.Option(False, "--json", help="Emit hardware & toolchain report as JSON."),
    bootstrap: bool = typer.Option(
        False, "--bootstrap", help="Auto-install missing managed tools (uv, portable ffmpeg)."
    ),
    cpu: bool = typer.Option(False, "--cpu", help="Preview compute plan in CPU-only mode."),
) -> None:
    """Inspect OS, CPU, RAM, Disk, NVIDIA GPU/CUDA, PyTorch wheel match & toolchain health."""
    if bootstrap:
        with console.status("[bold cyan]Bootstrapping uv and portable ffmpeg...[/bold cyan]"):
            ensure_uv(lambda m: console.print(f"[dim]{m}[/dim]"))
            ensure_ffmpeg(lambda m: console.print(f"[dim]{m}[/dim]"))

    cfg = load_config()
    profile = probe_system()
    plan = resolve_compute_plan(
        profile,
        force_cpu=cpu or cfg.prefer_cpu,
        torch_index_override=cfg.torch_index_override,
    )

    if as_json:
        payload = {
            "system": profile.model_dump(),
            "compute_plan": plan.model_dump(),
        }
        console.print_json(json.dumps(payload))
        return

    render_doctor(profile, plan)


@app.command("list")
def list_spaces(
    category: str | None = typer.Option(
        None,
        "--category",
        "-c",
        help="Filter by category (llm, image, vision, video, speech, audio, 3d, ocr, agents).",
    ),
    grouped: bool = typer.Option(False, "--grouped", "-g", help="Group Spaces into clean per-category tables."),
    favorites: bool = typer.Option(False, "--favorites", "-f", help="Show only ★ favorited Spaces."),
    installed: bool = typer.Option(False, "--installed", "-i", help="Show only installed Spaces."),
    fit: str = typer.Option(
        "all",
        "--fit",
        help="Hardware fit filter: all, runs_great, cpu_friendly, compatible.",
    ),
    sort: str = typer.Option(
        "category",
        "--sort",
        help="Sort order: category, fit, name, installed.",
    ),
    search: str | None = typer.Option(None, "--search", "-q", help="Search by name, ID, tagline, or tag."),
    as_json: bool = typer.Option(False, "--json", help="Emit catalog as JSON."),
    cpu: bool = typer.Option(False, "--cpu", help="Evaluate compatibility in CPU mode."),
) -> None:
    """List all curated Local AI Spaces with hardware compatibility badges."""
    cfg = load_config()
    profile = probe_system()
    all_recipes = load_all_recipes()
    fav_ids = cfg.favorite_ids()
    query = search.lower().strip() if search else ""

    filtered = []
    states = {}
    compats = {}
    for rec in all_recipes.values():
        if category and rec.category != category.lower():
            continue
        if favorites and rec.id not in fav_ids:
            continue
        st = load_space_state(rec.id)
        if installed and st.status != "installed":
            continue
        plan = resolve_space_compute_plan(profile, cfg, rec.id, force_cpu=cpu)
        comp = evaluate_compatibility(rec, profile, plan)
        if fit == "runs_great" and comp.level != "runs_great":
            continue
        if fit == "cpu_friendly" and not (
            rec.requirements.cpu_supported
            and (rec.requirements.cpu_fast or rec.requirements.min_vram_gb <= 0.1)
        ):
            continue
        if fit == "compatible" and comp.level == "unsupported":
            continue
        if query:
            hay = " ".join((rec.id, rec.name, rec.category, rec.tagline, rec.description, *rec.tags)).lower()
            if query not in hay:
                continue
        filtered.append(rec)
        states[rec.id] = st
        compats[rec.id] = comp

    if sort == "name":
        filtered.sort(key=lambda r: r.name.lower())
    elif sort == "fit":
        filtered.sort(key=lambda r: (_FIT_RANK.get(compats[r.id].level, 9), r.name.lower()))
    elif sort == "installed":
        filtered.sort(key=lambda r: (0 if states[r.id].status == "installed" else 1, r.name.lower()))
    else:
        filtered.sort(key=lambda r: (_CAT_RANK.get(r.category, 99), r.name.lower()))

    if as_json:
        data = [
            {
                "id": r.id,
                "name": r.name,
                "category": r.category,
                "tagline": r.tagline,
                "favorite": r.id in fav_ids,
                "status": states[r.id].status,
                "compatibility": compats[r.id].model_dump(),
            }
            for r in filtered
        ]
        console.print_json(json.dumps(data))
        return

    render_spaces_table(filtered, states, compats, config=cfg, grouped=grouped)


@app.command()
def info(
    space_id: str = typer.Argument(..., help="Space ID (e.g. comfyui, kokoro-tts, llama-cpp)."),
    cpu: bool = typer.Option(False, "--cpu", help="Evaluate compatibility in CPU mode."),
    profile_name: str | None = typer.Option(None, "--profile", help="Preview with a named Launch Profile."),
) -> None:
    """Inspect detailed hardware fit, effective settings, flags, and models for a Space."""
    try:
        recipe = get_recipe(space_id)
    except KeyError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1) from None

    cfg = load_config()
    profile = probe_system()
    plan = resolve_space_compute_plan(profile, cfg, recipe.id, force_cpu=cpu, profile_name=profile_name)
    compat = evaluate_compatibility(recipe, profile, plan)
    state = load_space_state(recipe.id)
    render_space_info(recipe, state, compat, plan, config=cfg)


@app.command()
def favorite(
    space_id: str = typer.Argument(..., help="Space ID to star or unstar."),
    on: bool = typer.Option(False, "--on", help="Always add to Favorites."),
    off: bool = typer.Option(False, "--off", help="Always remove from Favorites."),
) -> None:
    """Pin or unpin a Space to ★ Favorites."""
    try:
        rec = get_recipe(space_id)
    except KeyError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1) from None
    cfg = load_config()
    if on:
        set_space_setting_value(cfg, rec.id, "favorite", "true")
        now_fav = True
    elif off:
        set_space_setting_value(cfg, rec.id, "favorite", "false")
        now_fav = False
    else:
        now_fav = cfg.toggle_favorite(rec.id)
    save_config(cfg)
    icon = "[bold yellow]★ Favorited[/bold yellow]" if now_fav else "[dim]☆ Removed from Favorites[/dim]"
    console.print(f"{icon}: [bold]{rec.name}[/bold] ({rec.id})")


@app.command()
def install(
    space_id: str = typer.Argument(..., help="Space ID to install."),
    cpu: bool = typer.Option(False, "--cpu", help="Force CPU wheels even if NVIDIA GPU is present."),
    reinstall: bool = typer.Option(False, "--reinstall", help="Clean and reinstall the Space."),
    with_default_model: bool = typer.Option(
        False, "--with-default-model", help="Also download the recommended default model."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Stream full installer output."),
) -> None:
    """Install a Local AI Space into a zero-error isolated environment."""
    try:
        recipe = get_recipe(space_id)
    except KeyError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1) from None

    cfg = load_config()
    profile = probe_system()
    plan = resolve_space_compute_plan(profile, cfg, recipe.id, force_cpu=cpu)
    compat = evaluate_compatibility(recipe, profile, plan)

    if compat.level == "unsupported":
        console.print(f"[bold red]Cannot install {recipe.name}:[/bold red] {' '.join(compat.reasons)}")
        raise typer.Exit(1) from None

    console.print(
        Panel(
            f"[bold]{recipe.icon} Installing {recipe.name}[/bold]\n"
            f"Backend: [cyan]{plan.backend.upper()} ({plan.torch_index_tag})[/cyan] · {compat.badge_icon} {compat.badge_label}",
            border_style="#7aa2f7",
            box=box.ROUNDED,
        )
    )

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Preparing...", total=100)

            def on_prog(step: int, total: int, label: str) -> None:
                progress.update(
                    task, completed=int((step / max(1, total)) * 100), description=f"[{step}/{total}] {label}"
                )

            def on_log(line: str) -> None:
                if verbose:
                    progress.console.print(f"[dim]{line}[/dim]")

            state = install_space(
                recipe=recipe,
                profile=profile,
                plan=plan,
                force_cpu=cpu,
                reinstall=reinstall,
                log_cb=on_log,
                progress_cb=on_prog,
            )
            progress.update(task, completed=100, description="[bold green]Installed & Verified[/bold green]")

        console.print(f"\n[bold green]✓ {recipe.name} installed cleanly![/bold green]")
        console.print(f"  Launch with: [bold cyan]localspace run {recipe.id}[/bold cyan]")

        if with_default_model and recipe.models:
            eff = cfg.get_space_settings(recipe.id).resolve()
            model = select_model_for_space(recipe, compat, preferred_model_id=eff.default_model_id)
            if model and not is_model_downloaded(recipe.id, model):
                console.print(f"\n[cyan]⬇ Downloading model: {model.name}...[/cyan]")
                path = download_model(recipe, model, hf_token=cfg.huggingface_token)
                console.print(f"[bold green]✓ Model ready:[/bold green] {path}")
        elif state.install_log:
            console.print(f"  [dim]Install log: {state.install_log}[/dim]")

    except InstallError as exc:
        console.print(f"\n[bold red]✖ Installation failed:[/bold red] {exc}")
        st = load_space_state(recipe.id)
        if st.install_log:
            console.print(f"  Inspect full log: [cyan]{st.install_log}[/cyan]")
        raise typer.Exit(1) from None


@app.command()
def run(
    space_id: str = typer.Argument(..., help="Space ID to launch."),
    mode: str | None = typer.Option(None, "--mode", "-m", help="Launch mode key (e.g. terminal, webui, terminal_chat)."),
    profile_name: str | None = typer.Option(None, "--profile", help="Use a saved named Launch Profile."),
    port: int | None = typer.Option(None, "--port", "-p", help="Override server port for WebUI/server modes."),
    host: str | None = typer.Option(None, "--host", help="Bind host for server modes (defaults to Space/Global setting)."),
    cpu: bool = typer.Option(False, "--cpu", help="Force CPU flags."),
    auto_install: bool = typer.Option(False, "--yes", "-y", help="Auto-install Space/model without prompting."),
    arg: list[str] = typer.Option([], "--arg", "-a", help="Key=Value input parameter for terminal runner modes."),
) -> None:
    """Launch an installed Space in Native Terminal mode or supervised WebUI mode."""
    try:
        recipe = get_recipe(space_id)
    except KeyError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1) from None

    cfg = load_config()
    eff = cfg.get_space_settings(recipe.id).resolve(profile_name=profile_name)
    profile = probe_system()
    plan = resolve_space_compute_plan(profile, cfg, recipe.id, force_cpu=cpu, profile_name=profile_name)
    compat = evaluate_compatibility(recipe, profile, plan)

    state = load_space_state(recipe.id)
    if state.status != "installed":
        if auto_install or Confirm.ask(f"{recipe.name} is not installed yet. Install it now?", default=True):
            install_space(recipe, profile, plan, force_cpu=cpu, log_cb=lambda m: console.print(f"[dim]{m}[/dim]"))
        else:
            raise typer.Exit(1) from None

    chosen_mode_key = mode or eff.mode or recipe.launch.default_mode
    if chosen_mode_key not in recipe.launch.modes:
        available = ", ".join(recipe.launch.modes.keys())
        console.print(f"[bold red]Unknown mode '{chosen_mode_key}'. Available: {available}[/bold red]")
        raise typer.Exit(1) from None

    mspec = recipe.launch.modes[chosen_mode_key]

    # ── Native Terminal Runner Mode ───────────────────────────────────────────
    if mspec.kind == "native_runner":
        parsed_args: dict[str, Any] = {}
        for item in arg:
            if "=" in item:
                k, v = item.split("=", 1)
                parsed_args[k.strip()] = v.strip()

        input_values: dict[str, Any] = {}
        for field_spec in mspec.inputs:
            if field_spec.name in parsed_args:
                raw_val = parsed_args[field_spec.name]
                input_values[field_spec.name] = (
                    raw_val.lower() in ("1", "true", "yes", "on") if field_spec.type == "bool" else raw_val
                )
            elif not sys.stdin.isatty():
                input_values[field_spec.name] = field_spec.default
            else:
                if field_spec.type == "bool":
                    input_values[field_spec.name] = Confirm.ask(
                        f"[bold cyan]{field_spec.label}[/bold cyan]",
                        default=bool(field_spec.default),
                    )
                elif field_spec.type == "select":
                    input_values[field_spec.name] = Prompt.ask(
                        f"[bold cyan]{field_spec.label}[/bold cyan]",
                        choices=field_spec.options,
                        default=str(field_spec.default or field_spec.options[0]),
                    )
                else:
                    val = Prompt.ask(
                        f"[bold cyan]{field_spec.label}[/bold cyan]",
                        default=str(field_spec.default or ""),
                    )
                    if field_spec.type == "file" and len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                        val = val[1:-1].strip()
                    input_values[field_spec.name] = val

            if field_spec.required and not input_values.get(field_spec.name):
                console.print(f"[bold red]Missing required parameter:[/bold red] {field_spec.name} ({field_spec.label})")
                raise typer.Exit(1) from None

        cmd, cwd, env = resolve_launch_command(
            recipe=recipe,
            mode=mspec,
            compat=compat,
            input_values=input_values,
            profile_name=profile_name,
        )
        console.print(f"\n[bold cyan]▶ Running {recipe.name} ({mspec.label})...[/bold cyan]")
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        outputs: list[Path] = []
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                clean = line.rstrip("\r\n")
                if clean.startswith("LOCALSPACE_OUTPUT:"):
                    outputs.append(Path(clean.split(":", 1)[1].strip()))
                else:
                    console.print(clean, markup=False)
            rc = proc.wait()
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted — terminating child process...[/yellow]")
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise typer.Exit(130) from None

        if rc != 0:
            console.print(f"[bold red]Exited with code {rc}[/bold red]")
            raise typer.Exit(rc)

        for out_path in outputs:
            if not out_path.exists():
                continue
            ext = out_path.suffix.lower()
            if ext in (".png", ".jpg", ".jpeg", ".webp"):
                console.print(
                    Panel(
                        render_image_halfblock(out_path, max_width=64, max_height=20),
                        title=f"[bold green]✨ {out_path}[/bold green]",
                        border_style="green",
                    )
                )
            elif ext == ".wav":
                console.print(
                    Panel(
                        render_wav_waveform(out_path, width=56),
                        title=f"[bold cyan]🔊 {out_path}[/bold cyan]",
                        border_style="cyan",
                    )
                )
        return

    # ── WebUI or Native Chat Server Mode ──────────────────────────────────────
    model_path: Path | None = None
    if any("{model_path}" in tok for tok in mspec.command) and recipe.models:
        chosen_model = select_model_for_space(recipe, compat, preferred_model_id=eff.default_model_id)
        if chosen_model is not None:
            model_path = get_expected_model_path(recipe.id, chosen_model)
            if not is_model_downloaded(recipe.id, chosen_model):
                console.print(
                    f"[cyan]⬇ Downloading model: {chosen_model.name} ({chosen_model.size_gb:.1f} GB)...[/cyan]"
                )
                model_path = download_model(recipe, chosen_model, hf_token=cfg.huggingface_token)

    async def _run_supervised() -> None:
        sup = ProcessSupervisor()
        sup.add_listener(lambda _sid, ln: console.print(ln, markup=False))
        mp = await sup.start(
            recipe=recipe,
            mode_key=chosen_mode_key,
            compat=compat,
            host=host,
            preferred_port=port,
            model_path=model_path,
            profile_name=profile_name,
        )
        console.print(
            Panel(
                f"[bold green]{recipe.icon} {recipe.name} started![/bold green]\n"
                f"Local URL: [bold underline cyan]{mp.url}[/bold underline cyan]\n"
                f"[dim]Press Ctrl+C to stop cleanly.[/dim]",
                border_style="green",
                box=box.ROUNDED,
            )
        )
        try:
            assert mp.process is not None
            await mp.process.wait()
        except (KeyboardInterrupt, asyncio.CancelledError):
            console.print("\n[yellow]Stopping Space cleanly...[/yellow]")
            await sup.stop(recipe.id)

    try:
        asyncio.run(_run_supervised())
    except KeyboardInterrupt:
        pass


@app.command()
def uninstall(
    space_id: str = typer.Argument(..., help="Space ID to uninstall."),
    purge_models: bool = typer.Option(False, "--purge-models", help="Also delete downloaded model weights."),
) -> None:
    """Remove an installed Space's isolated environment and cloned repo."""
    uninstall_space(space_id, purge_models=purge_models)
    console.print(f"[bold green]✓ Uninstalled {space_id}[/bold green]")


# ── Global, Per-Space & Launch Profile Config Subcommands ─────────────────────


@config_app.command("show")
def config_show(
    as_json: bool = typer.Option(False, "--json", help="Emit configuration as JSON."),
    show_secrets: bool = typer.Option(False, "--show-secrets", help="Display unredacted API tokens."),
) -> None:
    """Display Global Settings and all per-Space overrides."""
    cfg = load_config()
    if as_json:
        dump = cfg.model_copy(deep=True)
        if not show_secrets:
            if dump.huggingface_token:
                dump.huggingface_token = "***"
            if dump.github_token:
                dump.github_token = "***"
        console.print_json(dump.model_dump_json())
        return
    render_global_config(cfg, show_secrets=show_secrets)


@config_app.command("set", context_settings={"ignore_unknown_options": True})
def config_set(
    key: str = typer.Argument(..., help="Global setting key (e.g. theme, default_host, prefer_cpu, torch_index_override, hf_endpoint)."),
    value: str = typer.Argument(..., help="Value to set."),
) -> None:
    """Set a Global LocalSpace configuration option cleanly without editing JSON."""
    cfg = load_config()
    try:
        updated = set_global_config_value(cfg, key, value)
    except Exception as exc:
        console.print(f"[bold red]✖ Invalid setting:[/bold red] {exc}")
        raise typer.Exit(1) from None
    save_config(updated)
    console.print(f"[bold green]✓ Set global[/bold green] [cyan]{key}[/cyan] = {getattr(updated, key)!r}")


@config_app.command("unset")
def config_unset(
    key: str = typer.Argument(..., help="Global setting key to restore to default."),
) -> None:
    """Restore a single Global setting back to its default value."""
    cfg = load_config()
    try:
        updated = unset_global_config_value(cfg, key)
    except Exception as exc:
        console.print(f"[bold red]✖ Error:[/bold red] {exc}")
        raise typer.Exit(1) from None
    save_config(updated)
    console.print(f"[bold green]↺ Reset global[/bold green] [cyan]{key}[/cyan] to default ({getattr(updated, key)!r})")


@config_app.command("reset")
def config_reset(
    all_spaces: bool = typer.Option(False, "--all", help="Also clear all per-Space settings & Launch Profiles."),
) -> None:
    """Reset Global Settings to defaults (preserves per-Space settings unless --all is passed)."""
    cur = load_config()
    fresh = AppConfig(space_settings={} if all_spaces else cur.space_settings)
    save_config(fresh)
    console.print("[bold green]↺ Configuration reset cleanly.[/bold green]")


@config_app.command("export")
def config_export(
    dest: Path = typer.Argument(..., help="Destination JSON file path."),
    include_secrets: bool = typer.Option(False, "--include-secrets", help="Include API tokens in exported file."),
) -> None:
    """Export all Global & Per-Space settings to a shareable JSON backup."""
    out = export_config_file(dest, include_secrets=include_secrets)
    console.print(f"[bold green]✓ Exported settings ->[/bold green] {out}")


@config_app.command("import")
def config_import(
    src: Path = typer.Argument(..., help="Source JSON settings file path."),
    merge_spaces: bool = typer.Option(False, "--merge-spaces", help="Merge imported per-Space overrides into existing ones."),
) -> None:
    """Import and validate Global & Per-Space settings from JSON."""
    try:
        import_config_file(src, merge_spaces=merge_spaces)
        console.print(f"[bold green]✓ Imported settings from[/bold green] {src}")
    except Exception as exc:
        console.print(f"[bold red]✖ Import failed:[/bold red] {exc}")
        raise typer.Exit(1) from None


@config_space_app.command("show")
def config_space_show(
    space_id: str = typer.Argument(..., help="Space ID."),
    as_json: bool = typer.Option(False, "--json", help="Emit per-Space settings as JSON."),
) -> None:
    """Show all settings & saved Launch Profiles for a specific Space."""
    try:
        get_recipe(space_id)
    except KeyError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1) from None
    ss = load_config().get_space_settings(space_id)
    if as_json:
        console.print_json(ss.model_dump_json())
        return
    render_space_settings(space_id, ss)


@config_space_app.command("set", context_settings={"ignore_unknown_options": True})
def config_space_set(
    space_id: str = typer.Argument(..., help="Space ID."),
    key: str = typer.Argument(..., help="Key: port, host, backend, vram_tier, model, extra_args, env.<VAR>, python_version, git_ref, extra_pip_packages, output_dir, auto_open_browser, favorite, active_profile."),
    value: str = typer.Argument(..., help="Value to set."),
) -> None:
    """Set a per-Space override cleanly from the CLI."""
    try:
        get_recipe(space_id)
        cfg = load_config()
        set_space_setting_value(cfg, space_id, key, value)
        save_config(cfg)
        console.print(f"[bold green]✓ Updated {space_id}[/bold green] · [cyan]{key}[/cyan] = {value!r}")
    except Exception as exc:
        console.print(f"[bold red]✖ Failed:[/bold red] {exc}")
        raise typer.Exit(1) from None


@config_space_app.command("unset")
def config_space_unset(
    space_id: str = typer.Argument(..., help="Space ID."),
    key: str = typer.Argument(..., help="Setting key or env.<VAR> to clear."),
) -> None:
    """Clear a single per-Space setting back to default."""
    try:
        cfg = load_config()
        unset_space_setting_value(cfg, space_id, key)
        save_config(cfg)
        console.print(f"[bold green]↺ Cleared {space_id}[/bold green] · [cyan]{key}[/cyan]")
    except Exception as exc:
        console.print(f"[bold red]✖ Failed:[/bold red] {exc}")
        raise typer.Exit(1) from None


@config_space_app.command("reset")
def config_space_reset(
    space_id: str = typer.Argument(..., help="Space ID."),
) -> None:
    """Reset all overrides and profiles for a Space back to recipe defaults."""
    cfg = load_config()
    cfg.reset_space_settings(space_id, keep_favorite=True)
    save_config(cfg)
    console.print(f"[bold green]↺ Reset Space settings for {space_id}.[/bold green]")


@config_profile_app.command("list")
def config_profile_list(space_id: str = typer.Argument(..., help="Space ID.")) -> None:
    """List saved Launch Profiles for a Space."""
    ss = load_config().get_space_settings(space_id)
    if not ss.profiles:
        console.print(f"[dim]No Launch Profiles saved for {space_id} yet.[/dim]")
        return
    render_space_settings(space_id, ss)


@config_profile_app.command("save")
def config_profile_save(
    space_id: str = typer.Argument(..., help="Space ID."),
    profile_name: str = typer.Argument(..., help="Profile name (e.g. Fast Draft, High Quality)."),
    mode: str | None = typer.Option(None, "--mode", help="Default launch mode key for this profile."),
    model: str | None = typer.Option(None, "--model", help="Preferred model ID for this profile."),
    port: int | None = typer.Option(None, "--port", help="Custom port for this profile."),
    host: str | None = typer.Option(None, "--host", help="Custom host for this profile."),
    backend: str = typer.Option("auto", "--backend", help="Backend override: auto, cuda, cpu."),
    vram_tier: str = typer.Option("auto", "--vram-tier", help="VRAM tier: auto, cpu, low, medium, high, ultra."),
    args: str = typer.Option("", "--args", help="Extra CLI arguments string."),
    env_var: list[str] = typer.Option([], "--env", help="KEY=VALUE environment variable (repeatable)."),
    activate: bool = typer.Option(True, "--activate/--no-activate", help="Make this profile active immediately."),
) -> None:
    """Create or update a named Launch Profile for a Space."""
    try:
        get_recipe(space_id)
        env_map: dict[str, str] = {}
        for item in env_var:
            if "=" in item:
                k, v = item.split("=", 1)
                env_map[k.strip()] = v.strip()
        prof = LaunchProfile(
            name=profile_name,
            mode=mode,
            model_id=model,
            port=port,
            host=host,
            backend_override=backend,  # type: ignore[arg-type]
            vram_tier_override=vram_tier,  # type: ignore[arg-type]
            extra_args=parse_args_text(args),
            env=env_map,
        )
        cfg = load_config()
        ss = cfg.get_space_settings(space_id).model_copy(deep=True)
        ss.profiles[profile_name] = prof
        if activate:
            ss.active_profile = profile_name
        cfg.set_space_settings(space_id, ss)
        save_config(cfg)
        console.print(f"[bold green]✓ Saved Launch Profile '{profile_name}' for {space_id}[/bold green]")
    except Exception as exc:
        console.print(f"[bold red]✖ Failed:[/bold red] {exc}")
        raise typer.Exit(1) from None


@config_profile_app.command("use")
def config_profile_use(
    space_id: str = typer.Argument(..., help="Space ID."),
    profile_name: str = typer.Argument(..., help="Profile name to activate, or 'none' to use base settings."),
) -> None:
    """Activate (or deactivate) a saved Launch Profile for a Space."""
    cfg = load_config()
    ss = cfg.get_space_settings(space_id).model_copy(deep=True)
    if profile_name.lower() in ("none", "base", "default", "off"):
        ss.active_profile = None
        cfg.set_space_settings(space_id, ss)
        save_config(cfg)
        console.print(f"[bold green]✓ Deactivated Launch Profile for {space_id} (using base settings).[/bold green]")
        return
    if profile_name not in ss.profiles:
        avail = ", ".join(sorted(ss.profiles.keys())) or "(none)"
        console.print(f"[bold red]Unknown profile '{profile_name}'. Available: {avail}[/bold red]")
        raise typer.Exit(1) from None
    ss.active_profile = profile_name
    cfg.set_space_settings(space_id, ss)
    save_config(cfg)
    console.print(f"[bold green]✓ Active Launch Profile for {space_id}:[/bold green] {profile_name}")


@config_profile_app.command("rm")
def config_profile_rm(
    space_id: str = typer.Argument(..., help="Space ID."),
    profile_name: str = typer.Argument(..., help="Profile name to delete."),
) -> None:
    """Delete a saved Launch Profile from a Space."""
    cfg = load_config()
    ss = cfg.get_space_settings(space_id).model_copy(deep=True)
    if profile_name not in ss.profiles:
        console.print(f"[yellow]Profile '{profile_name}' not found on {space_id}.[/yellow]")
        return
    del ss.profiles[profile_name]
    if ss.active_profile == profile_name:
        ss.active_profile = None
    cfg.set_space_settings(space_id, ss)
    save_config(cfg)
    console.print(f"[bold green]✓ Deleted profile '{profile_name}' from {space_id}.[/bold green]")


# ── Models Subcommands ────────────────────────────────────────────────────────


@models_app.command("list")
def models_list() -> None:
    """List all models across Spaces and show Local Model Vault disk usage."""
    recipes = load_all_recipes()
    usage_gb = get_vault_disk_usage_bytes() / (1024**3)
    tbl = Table(
        title=f"📦 Local Model Vault ({get_models_dir()} · {usage_gb:.2f} GB used)",
        box=box.ROUNDED,
        border_style="#7aa2f7",
        expand=True,
    )
    tbl.add_column("Space", style="bold")
    tbl.add_column("Model ID", style="cyan")
    tbl.add_column("Name")
    tbl.add_column("Size")
    tbl.add_column("Status")

    for rec in recipes.values():
        for m in rec.models:
            dl = is_model_downloaded(rec.id, m)
            tbl.add_row(
                rec.id,
                m.id,
                m.name,
                f"{m.size_gb:.2f} GB",
                "[bold green]✓ Downloaded[/bold green]" if dl else "[dim]Available[/dim]",
            )
    console.print(tbl)


@models_app.command("download")
def models_download(
    space_id: str = typer.Argument(..., help="Space ID."),
    model_id: str | None = typer.Argument(None, help="Model ID (defaults to hardware-recommended model)."),
) -> None:
    """Download a model checkpoint into the Local Model Vault with resume support."""
    recipe = get_recipe(space_id)
    if not recipe.models:
        console.print(f"[yellow]{recipe.name} downloads its weights automatically on first launch.[/yellow]")
        return
    cfg = load_config()
    if model_id:
        model = next((m for m in recipe.models if m.id == model_id), None)
        if not model:
            avail = ", ".join(m.id for m in recipe.models)
            console.print(f"[red]Unknown model '{model_id}'. Available: {avail}[/red]")
            raise typer.Exit(1) from None
    else:
        profile = probe_system()
        plan = resolve_space_compute_plan(profile, cfg, recipe.id)
        compat = evaluate_compatibility(recipe, profile, plan)
        eff = cfg.get_space_settings(recipe.id).resolve()
        model = select_model_for_space(recipe, compat, preferred_model_id=eff.default_model_id) or recipe.models[0]

    console.print(f"[cyan]⬇ Downloading {model.name} ({model.size_gb:.2f} GB)...[/cyan]")
    path = download_model(recipe, model, hf_token=cfg.huggingface_token)
    console.print(f"[bold green]✓ Saved to:[/bold green] {path}")


@models_app.command("rm")
def models_rm(
    space_id: str = typer.Argument(..., help="Space ID."),
    model_id: str = typer.Argument(..., help="Model ID to delete."),
) -> None:
    """Delete a downloaded model checkpoint to free disk space."""
    recipe = get_recipe(space_id)
    model = next((m for m in recipe.models if m.id == model_id), None)
    if not model:
        console.print(f"[red]Unknown model '{model_id}'.[/red]")
        raise typer.Exit(1) from None
    if delete_model(recipe, model):
        console.print(f"[bold green]✓ Deleted {model.name}[/bold green]")
    else:
        console.print(f"[yellow]{model.name} is not downloaded.[/yellow]")


# ── Recipes Subcommands ───────────────────────────────────────────────────────


@recipes_app.command("list")
def recipes_list() -> None:
    """List built-in and custom user YAML recipes."""
    recipes = load_all_recipes()
    tbl = Table(title=f"YAML Recipes ({len(recipes)} total · Custom dir: {get_user_recipes_dir()})", box=box.ROUNDED, expand=True)
    tbl.add_column("ID", style="bold")
    tbl.add_column("Name")
    tbl.add_column("Category")
    tbl.add_column("Source")
    tbl.add_column("Path", style="dim")
    for r in recipes.values():
        src = "[magenta]Custom[/magenta]" if r.is_custom else "[cyan]Built-in[/cyan]"
        tbl.add_row(r.id, r.name, r.category, src, r.source_path or "-")
    console.print(tbl)


@recipes_app.command("add")
def recipes_add(
    source: str = typer.Argument(..., help="Local YAML file path or HTTP(S) URL."),
) -> None:
    """Import and validate a community or custom Space YAML recipe."""
    try:
        rec, dest = import_recipe(source)
        console.print(f"[bold green]✓ Imported Space '{rec.name}' ({rec.id}) -> {dest}[/bold green]")
    except Exception as exc:
        console.print(f"[bold red]✖ Failed to import recipe:[/bold red] {exc}")
        raise typer.Exit(1) from None


@recipes_app.command("fork")
def recipes_fork(
    space_id: str = typer.Argument(..., help="Built-in Space ID to fork into ~/.localspace/recipes/."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite an existing custom fork."),
) -> None:
    """Copy a built-in Space recipe YAML into ~/.localspace/recipes/ for full customization."""
    try:
        dest = fork_recipe(space_id, overwrite=overwrite)
        console.print(f"[bold green]✓ Forked custom recipe YAML ->[/bold green] {dest}")
    except Exception as exc:
        console.print(f"[bold red]✖ Fork failed:[/bold red] {exc}")
        raise typer.Exit(1) from None


@recipes_app.command("new")
def recipes_new(
    space_id: str = typer.Argument(..., help="Slug ID for the new Space (e.g. my-ai-tool)."),
) -> None:
    """Scaffold a starter YAML recipe in ~/.localspace/recipes/ ready to customize."""
    path = scaffold_recipe(space_id)
    console.print(f"[bold green]✓ Created recipe template:[/bold green] {path}")


@recipes_app.command("validate")
def recipes_validate(
    path: Path = typer.Argument(..., help="Path to YAML recipe file to validate."),
) -> None:
    """Validate a YAML recipe against LocalSpace's strict Pydantic schema."""
    try:
        rec = load_recipe_file(path)
        console.print(
            Text(
                f"✓ Valid recipe: {rec.icon} {rec.name} ({rec.id}) · {len(rec.launch.modes)} launch mode(s)",
                style="bold green",
            )
        )
    except Exception as exc:
        console.print(f"[bold red]✖ Validation failed:[/bold red] {exc}")
        raise typer.Exit(1) from None


def main() -> None:
    app()


if __name__ == "__main__":
    main()
