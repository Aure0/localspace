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
from localspace.cli.render import console, render_doctor, render_space_info, render_spaces_table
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
    get_recipe,
    import_recipe,
    load_all_recipes,
    load_recipe_file,
    scaffold_recipe,
)
from localspace.state import load_config, load_space_state
from localspace.system.compat import evaluate_compatibility, resolve_compute_plan
from localspace.system.probe import probe_system
from localspace.system.toolchain import ensure_ffmpeg, ensure_uv

app = typer.Typer(
    name="localspace",
    help="✦ LocalSpace — Auto-detecting, zero-error local AI/ML launcher & Local Spaces hub.",
    no_args_is_help=False,
    rich_markup_mode="rich",
)

models_app = typer.Typer(help="Manage downloaded AI model weights in the Local Model Vault.")
recipes_app = typer.Typer(help="Browse, import, validate, and scaffold YAML Space recipes.")
app.add_typer(models_app, name="models")
app.add_typer(recipes_app, name="recipes")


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

    profile = probe_system()
    plan = resolve_compute_plan(profile, force_cpu=cpu)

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
    category: str | None = typer.Option(None, "--category", "-c", help="Filter by category (llm, image, video, speech, audio, vision, 3d)."),
    installed: bool = typer.Option(False, "--installed", "-i", help="Show only installed Spaces."),
    as_json: bool = typer.Option(False, "--json", help="Emit catalog as JSON."),
    cpu: bool = typer.Option(False, "--cpu", help="Evaluate compatibility in CPU mode."),
) -> None:
    """List all curated Local AI Spaces with hardware compatibility badges."""
    profile = probe_system()
    plan = resolve_compute_plan(profile, force_cpu=cpu)
    all_recipes = load_all_recipes()

    filtered = []
    states = {}
    compats = {}
    for rec in all_recipes.values():
        if category and rec.category != category.lower():
            continue
        st = load_space_state(rec.id)
        if installed and st.status != "installed":
            continue
        comp = evaluate_compatibility(rec, profile, plan)
        filtered.append(rec)
        states[rec.id] = st
        compats[rec.id] = comp

    if as_json:
        data = [
            {
                "id": r.id,
                "name": r.name,
                "category": r.category,
                "tagline": r.tagline,
                "status": states[r.id].status,
                "compatibility": compats[r.id].model_dump(),
            }
            for r in filtered
        ]
        console.print_json(json.dumps(data))
        return

    render_spaces_table(filtered, states, compats)


@app.command()
def info(
    space_id: str = typer.Argument(..., help="Space ID (e.g. comfyui, kokoro-tts, llama-cpp)."),
    cpu: bool = typer.Option(False, "--cpu", help="Evaluate compatibility in CPU mode."),
) -> None:
    """Inspect detailed hardware fit, auto-tuned flags, and models for a Space."""
    try:
        recipe = get_recipe(space_id)
    except KeyError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1) from None

    profile = probe_system()
    plan = resolve_compute_plan(profile, force_cpu=cpu)
    compat = evaluate_compatibility(recipe, profile, plan)
    state = load_space_state(recipe.id)
    render_space_info(recipe, state, compat, plan)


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

    profile = probe_system()
    plan = resolve_compute_plan(profile, force_cpu=cpu)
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
                progress.update(task, completed=int((step / max(1, total)) * 100), description=f"[{step}/{total}] {label}")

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

        if with_default_model and compat.recommended_model_id:
            model = next((m for m in recipe.models if m.id == compat.recommended_model_id), None)
            if model and not is_model_downloaded(recipe.id, model):
                console.print(f"\n[cyan]⬇ Downloading recommended model: {model.name}...[/cyan]")
                path = download_model(recipe, model, hf_token=load_config().huggingface_token)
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
    port: int | None = typer.Option(None, "--port", "-p", help="Override server port for WebUI/server modes."),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for server modes."),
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

    profile = probe_system()
    plan = resolve_compute_plan(profile, force_cpu=cpu)
    compat = evaluate_compatibility(recipe, profile, plan)

    state = load_space_state(recipe.id)
    if state.status != "installed":
        if auto_install or Confirm.ask(f"{recipe.name} is not installed yet. Install it now?", default=True):
            install_space(recipe, profile, plan, force_cpu=cpu, log_cb=lambda m: console.print(f"[dim]{m}[/dim]"))
        else:
            raise typer.Exit(1) from None

    chosen_mode_key = mode or recipe.launch.default_mode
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
        chosen_model = select_model_for_space(recipe, compat)
        if chosen_model is not None:
            model_path = get_expected_model_path(recipe.id, chosen_model)
            if not is_model_downloaded(recipe.id, chosen_model):
                console.print(
                    f"[cyan]⬇ Downloading recommended model: {chosen_model.name} ({chosen_model.size_gb:.1f} GB)...[/cyan]"
                )
                model_path = download_model(
                    recipe, chosen_model, hf_token=load_config().huggingface_token
                )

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
    if model_id:
        model = next((m for m in recipe.models if m.id == model_id), None)
        if not model:
            avail = ", ".join(m.id for m in recipe.models)
            console.print(f"[red]Unknown model '{model_id}'. Available: {avail}[/red]")
            raise typer.Exit(1) from None
    else:
        profile = probe_system()
        plan = resolve_compute_plan(profile)
        compat = evaluate_compatibility(recipe, profile, plan)
        model = next((m for m in recipe.models if m.id == compat.recommended_model_id), recipe.models[0])

    console.print(f"[cyan]⬇ Downloading {model.name} ({model.size_gb:.2f} GB)...[/cyan]")
    path = download_model(recipe, model, hf_token=load_config().huggingface_token)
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
    tbl = Table(title=f"YAML Recipes (Custom dir: {get_user_recipes_dir()})", box=box.ROUNDED, expand=True)
    tbl.add_column("ID", style="bold")
    tbl.add_column("Name")
    tbl.add_column("Source")
    tbl.add_column("Path", style="dim")
    for r in recipes.values():
        src = "[magenta]Custom[/magenta]" if r.is_custom else "[cyan]Built-in[/cyan]"
        tbl.add_row(r.id, r.name, src, r.source_path or "-")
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
            Text(f"✓ Valid recipe: {rec.icon} {rec.name} ({rec.id}) · {len(rec.launch.modes)} launch mode(s)", style="bold green")
        )
    except Exception as exc:
        console.print(f"[bold red]✖ Validation failed:[/bold red] {exc}")
        raise typer.Exit(1) from None


def main() -> None:
    app()


if __name__ == "__main__":
    main()
