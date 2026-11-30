"""Top brand bar with detected hardware pill and live telemetry summary."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.widget import Widget
from textual.widgets import Static

from localspace import __version__
from localspace.system.probe import SystemProfile
from localspace.system.telemetry import TelemetrySample
from localspace.tui.themes import THEME_LABELS


class TopBar(Widget):
    """Persistent top status bar showing brand, hardware summary, and live metrics."""

    def __init__(self, profile: SystemProfile, theme_name: str = "tokyo-night") -> None:
        super().__init__()
        self._profile = profile
        self._theme_name = theme_name

    def compose(self) -> ComposeResult:
        yield Static(self._brand_text(), id="brand-box")
        yield Static(self._hw_text(), id="hw-pill")
        yield Static(self._telemetry_text(TelemetrySample(), 0), id="telemetry-pill")

    def _brand_text(self) -> Text:
        t = Text()
        t.append("✦ ", style="bold #7aa2f7")
        t.append("LocalSpace", style="bold")
        t.append(f" v{__version__}", style="dim")
        return t

    def _hw_text(self) -> Text:
        t = Text()
        if self._profile.has_cuda:
            t.append("⚡ ", style="bold green")
        else:
            t.append("🖥 ", style="bold cyan")
        t.append(self._profile.hardware_headline, style="bold")
        return t

    def _telemetry_text(self, sample: TelemetrySample, running_count: int) -> Text:
        t = Text()
        t.append(f"CPU {sample.cpu_pct:4.0f}%", style="cyan")
        t.append(" │ ", style="dim")
        t.append(f"RAM {sample.ram_used_gb:.1f}/{sample.ram_total_gb:.0f}G", style="magenta")
        if sample.vram_total_gb is not None and sample.vram_used_gb is not None:
            t.append(" │ ", style="dim")
            t.append(f"VRAM {sample.vram_used_gb:.1f}/{sample.vram_total_gb:.0f}G", style="green")
        t.append(" │ ", style="dim")
        if running_count > 0:
            t.append(f"▶ {running_count} Active", style="bold green")
        else:
            t.append("○ Idle", style="dim")
        t.append(" │ ", style="dim")
        t.append(THEME_LABELS.get(self._theme_name, self._theme_name), style="dim italic")
        return t

    def update_profile(self, profile: SystemProfile) -> None:
        self._profile = profile
        if self.is_mounted:
            self.query_one("#hw-pill", Static).update(self._hw_text())

    def update_telemetry(self, sample: TelemetrySample, running_count: int, theme_name: str) -> None:
        self._theme_name = theme_name
        if self.is_mounted:
            self.query_one("#telemetry-pill", Static).update(
                self._telemetry_text(sample, running_count)
            )
