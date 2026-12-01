"""Hardware Doctor & Live Telemetry tab with native border-title meters, sparklines & toolchain bootstrap."""

from __future__ import annotations

from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Button, ProgressBar, Sparkline, Static

from localspace.paths import get_home
from localspace.system.compat import ComputePlan
from localspace.system.probe import SystemProfile
from localspace.system.telemetry import TelemetryHistory


class HardwareView(Vertical):
    """Live telemetry sparklines, full hardware specs, and one-click toolchain bootstrapper."""

    class RescanRequested(Message):
        pass

    class BootstrapRequested(Message):
        pass

    def __init__(self, profile: SystemProfile, plan: ComputePlan) -> None:
        super().__init__()
        self._profile = profile
        self._plan = plan

    def compose(self) -> ComposeResult:
        with Horizontal(id="hw-meters-row"):
            cpu_card = Vertical(
                ProgressBar(total=100, show_eta=False, id="cpu-bar"),
                Sparkline([0.0], id="cpu-spark"),
                id="cpu-meter-card",
                classes="meter-card",
            )
            cpu_card.border_title = "CPU Usage"
            cpu_card.border_subtitle = "0%"
            yield cpu_card

            ram_card = Vertical(
                ProgressBar(total=100, show_eta=False, id="ram-bar"),
                Sparkline([0.0], id="ram-spark"),
                id="ram-meter-card",
                classes="meter-card",
            )
            ram_card.border_title = "System RAM"
            ram_card.border_subtitle = "0%"
            yield ram_card

            gpu_card = Vertical(
                ProgressBar(total=100, show_eta=False, id="gpu-bar"),
                Sparkline([0.0], id="gpu-spark"),
                id="gpu-meter-card",
                classes="meter-card",
            )
            gpu_card.border_title = "GPU / VRAM"
            gpu_card.border_subtitle = "CPU Mode"
            yield gpu_card

        with Horizontal(id="hw-bottom-row"):
            specs_card = Vertical(
                Static(self._render_specs(), id="hw-specs-content"),
                id="hw-specs-card",
            )
            specs_card.border_title = "Detected Hardware & Compute Plan"
            yield specs_card

            tools_card = Vertical(
                Static(self._render_tools(), id="hw-tools-content"),
                Horizontal(
                    Button("⚡ Bootstrap Tools", id="btn-bootstrap", variant="primary"),
                    Button("↻ Re-Scan", id="btn-rescan", variant="default"),
                    classes="detail-actions",
                ),
                id="hw-tools-card",
            )
            tools_card.border_title = "Toolchain & Runtime Health"
            yield tools_card

    def _render_specs(self) -> Table:
        p = self._profile
        plan = self._plan
        t = Table.grid(padding=(0, 2))
        t.add_column(style="bold dim", width=20)
        t.add_column()
        t.add_row("Operating System", f"{p.os_pretty} ({p.arch})")
        avx_tags = [tag for tag, ok in (("AVX2", p.cpu_avx2), ("AVX-512", p.cpu_avx512)) if ok]
        avx_str = f" [{', '.join(avx_tags)}]" if avx_tags else ""
        t.add_row("Processor", f"{p.cpu_model} ({p.cpu_cores_physical}P/{p.cpu_cores_logical}L){avx_str}")
        t.add_row("Memory (RAM)", f"{p.ram_total_gb:.2f} GB total · {p.ram_available_gb:.2f} GB available")
        t.add_row("Storage", f"{p.disk_free_gb:.1f} GB free / {p.disk_total_gb:.1f} GB ({get_home()})")

        if p.nvidia_gpus:
            for g in p.nvidia_gpus:
                cap = f" · sm_{g.compute_capability.replace('.', '')}" if g.compute_capability else ""
                drv = f" · Driver {g.driver_version}" if g.driver_version else ""
                t.add_row(
                    f"NVIDIA GPU #{g.index}",
                    Text(f"{g.name} ({g.vram_total_gb:.1f} GB VRAM{cap}{drv})", style="bold green"),
                )
            t.add_row("Driver Max CUDA", p.cuda_driver_version or "Unknown")
            t.add_row("NVCC Toolkit", p.cuda_toolkit_version or "Not required (prebuilt wheels used)")
        elif p.gpus:
            for g in p.gpus:
                t.add_row(f"GPU ({g.vendor.upper()})", f"{g.name} (CPU fallback)")
        else:
            t.add_row("GPU", Text("None detected — optimized CPU mode active", style="yellow"))

        t.add_row("Resolved Backend", Text(f"{plan.backend.upper()} (VRAM Tier: {plan.vram_tier})", style="bold cyan"))
        t.add_row("PyTorch Wheel Index", Text(plan.torch_index_url, style="underline cyan"))
        t.add_row("ONNX Runtime", plan.onnxruntime_package)
        t.add_row("Decision Note", Text(plan.reason, style="dim"))
        return t

    def _render_tools(self) -> Text:
        out = Text()
        for name in ("uv", "git", "ffmpeg", "python"):
            st = self._profile.tools.get(name)
            if st and st.available:
                out.append("  ✓ ", style="bold green")
                out.append(f"{name:<8}", style="bold")
                ver = st.version or "installed"
                tag = " (managed)" if st.managed else ""
                out.append(f"{ver}{tag}\n", style="dim")
            else:
                out.append("  ✖ ", style="bold yellow")
                out.append(f"{name:<8}", style="bold")
                auto = "auto-bootstrapped on demand" if name in ("uv", "ffmpeg") else "install required for git repos"
                out.append(f"missing ({auto})\n", style="yellow")
        out.append("\nTip: ", style="bold cyan")
        out.append(
            "LocalSpace automatically installs isolated Python versions via uv and portable ffmpeg without sudo/admin rights.\n",
            style="dim",
        )
        return out

    def refresh_hardware(self, profile: SystemProfile, plan: ComputePlan) -> None:
        self._profile = profile
        self._plan = plan
        if self.is_mounted:
            try:
                self.query_one("#hw-specs-content", Static).update(self._render_specs())
                self.query_one("#hw-tools-content", Static).update(self._render_tools())
                rescan_btn = self.query_one("#btn-rescan", Button)
                rescan_btn.label = "↻ Re-Scan"
                rescan_btn.disabled = False
            except NoMatches:
                pass

    def update_telemetry(self, history: TelemetryHistory) -> None:
        if not self.is_mounted:
            return
        s = history.latest
        try:
            self.query_one("#cpu-meter-card", Vertical).border_subtitle = f"{s.cpu_pct:.0f}%"
            self.query_one("#cpu-bar", ProgressBar).update(progress=s.cpu_pct)
            cpu_pts = list(history.cpu)
            self.query_one("#cpu-spark", Sparkline).data = [0.0, *cpu_pts] if len(cpu_pts) == 1 else (cpu_pts or [0.0, 0.01])

            self.query_one("#ram-meter-card", Vertical).border_subtitle = (
                f"{s.ram_used_gb:.1f}/{s.ram_total_gb:.0f} GB ({s.ram_pct:.0f}%)"
            )
            self.query_one("#ram-bar", ProgressBar).update(progress=s.ram_pct)
            ram_pts = list(history.ram)
            self.query_one("#ram-spark", Sparkline).data = [0.0, *ram_pts] if len(ram_pts) == 1 else (ram_pts or [0.0, 0.01])

            gpu_card = self.query_one("#gpu-meter-card", Vertical)
            gpu_spark = self.query_one("#gpu-spark", Sparkline)
            if s.vram_pct is not None and s.vram_total_gb is not None and s.vram_used_gb is not None:
                temp = f" · {s.gpu_temp_c}°C" if s.gpu_temp_c is not None else ""
                util = f" · {s.gpu_util_pct:.0f}%" if s.gpu_util_pct is not None else ""
                gpu_card.border_subtitle = f"{s.vram_used_gb:.1f}/{s.vram_total_gb:.0f} GB{util}{temp}"
                self.query_one("#gpu-bar", ProgressBar).update(progress=s.vram_pct)
                gpu_spark.display = True
                v_pts = list(history.vram)
                gpu_spark.data = [0.0, *v_pts] if len(v_pts) == 1 else (v_pts or [0.0, 0.01])
            else:
                gpu_card.border_subtitle = "CPU Mode (No CUDA)"
                self.query_one("#gpu-bar", ProgressBar).update(progress=0)
                gpu_spark.display = False
        except NoMatches:
            pass

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-rescan":
            event.button.label = "⏳ Scanning…"
            event.button.disabled = True
            self.post_message(self.RescanRequested())
        elif event.button.id == "btn-bootstrap":
            self.post_message(self.BootstrapRequested())
