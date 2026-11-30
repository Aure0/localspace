"""Pure-terminal TrueColor image previews and audio waveform summaries."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from PIL import Image
from rich.text import Text


def render_image_halfblock(image_path: Path, max_width: int = 64, max_height: int = 24) -> Text:
    """Render any image as crisp 24-bit TrueColor Unicode half-blocks (▀) for any terminal."""
    img = Image.open(image_path)
    # Composite transparency onto a subtle dark checkerboard so cutouts look sharp
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (26, 27, 38, 255))
        pixels = bg.load()
        cell = max(4, min(rgba.width, rgba.height) // 24)
        for y in range(rgba.height):
            for x in range(rgba.width):
                if ((x // cell) + (y // cell)) % 2 == 0:
                    pixels[x, y] = (38, 42, 60, 255)
        img = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        img = img.convert("RGB")

    # Each character cell encodes 1 column x 2 vertical pixels
    target_px_w = max(8, max_width)
    target_px_h = max(8, max_height * 2)
    scale = min(target_px_w / img.width, target_px_h / img.height, 1.0)
    new_w = max(2, int(round(img.width * scale)))
    new_h = max(2, int(round(img.height * scale)))
    if new_h % 2 == 1:
        new_h += 1

    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    px = resized.load()

    out = Text()
    for y in range(0, new_h, 2):
        for x in range(new_w):
            r1, g1, b1 = px[x, y]
            r2, g2, b2 = px[x, y + 1] if (y + 1) < new_h else (0, 0, 0)
            out.append("▀", style=f"rgb({r1},{g1},{b1}) on rgb({r2},{g2},{b2})")
        if y + 2 < new_h:
            out.append("\n")
    return out


def render_wav_waveform(wav_path: Path, width: int = 56) -> str:
    """Return a clean Unicode amplitude bar waveform and metadata line for a WAV file."""
    bars = "▁▂▃▄▅▆▇█"
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            duration = n_frames / float(framerate) if framerate else 0.0
            raw = wf.readframes(min(n_frames, framerate * 60))
    except Exception:
        return f"Audio file: {wav_path.name} ({wav_path.stat().st_size / 1024:.1f} KB)"

    if sampwidth != 2 or not raw:
        return f"WAV · {duration:.2f}s · {framerate} Hz · {n_channels}ch · {wav_path.name}"

    total_samples = len(raw) // 2
    step = max(1, total_samples // width)
    amps: list[float] = []
    for i in range(0, total_samples, step):
        chunk = raw[i * 2 : min(total_samples, i + step) * 2]
        if not chunk:
            continue
        vals = struct.unpack(f"<{len(chunk) // 2}h", chunk)
        rms = math.sqrt(sum(v * v for v in vals) / len(vals)) / 32768.0
        amps.append(rms)
        if len(amps) >= width:
            break

    peak = max(amps) if amps else 1.0
    if peak <= 0:
        peak = 1.0
    wave_str = "".join(bars[min(len(bars) - 1, int((a / peak) * (len(bars) - 1)))] for a in amps)
    return (
        f"Duration: {duration:.2f}s · {framerate // 1000} kHz · {n_channels}ch · "
        f"{wav_path.stat().st_size / 1024:.1f} KB\n"
        f"{wave_str}"
    )
