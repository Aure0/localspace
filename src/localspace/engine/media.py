"""Fast pure-terminal TrueColor image previews and audio waveform summaries."""

from __future__ import annotations

import array
import math
import sys
import wave
from pathlib import Path

from PIL import Image
from rich.text import Text

_WAVE_BARS = "▁▂▃▄▅▆▇█"


def render_image_halfblock(image_path: Path, max_width: int = 64, max_height: int = 24) -> Text:
    """Render any image as crisp 24-bit TrueColor Unicode half-blocks (▀).

    Resizes BEFORE alpha-checkerboard compositing so even 4K upscaled outputs render in <1 ms.
    """
    with Image.open(image_path) as raw_img:
        has_alpha = raw_img.mode in ("RGBA", "LA") or (
            raw_img.mode == "P" and "transparency" in raw_img.info
        )
        # Each terminal cell encodes 1 column x 2 vertical pixels
        target_px_w = max(8, max_width)
        target_px_h = max(8, max_height * 2)
        scale = min(target_px_w / max(1, raw_img.width), target_px_h / max(1, raw_img.height), 1.0)
        new_w = max(2, int(round(raw_img.width * scale)))
        new_h = max(2, int(round(raw_img.height * scale)))
        if new_h % 2 == 1:
            new_h += 1

        if has_alpha:
            rgba = raw_img.convert("RGBA").resize((new_w, new_h), Image.Resampling.LANCZOS)
            bg = Image.new("RGBA", (new_w, new_h), (26, 27, 38, 255))
            bg_px = bg.load()
            cell = max(2, min(new_w, new_h) // 10)
            for y in range(new_h):
                cy = y // cell
                for x in range(new_w):
                    if ((x // cell) + cy) % 2 == 0:
                        bg_px[x, y] = (38, 42, 60, 255)
            resized = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            resized = raw_img.convert("RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)

    px = resized.load()
    out = Text()
    for y in range(0, new_h, 2):
        y2 = y + 1
        for x in range(new_w):
            r1, g1, b1 = px[x, y]
            r2, g2, b2 = px[x, y2] if y2 < new_h else (0, 0, 0)
            out.append("▀", style=f"rgb({r1},{g1},{b1}) on rgb({r2},{g2},{b2})")
        if y + 2 < new_h:
            out.append("\n")
    return out


def render_wav_waveform(wav_path: Path, width: int = 56) -> str:
    """Return a clean Unicode amplitude bar waveform and metadata line for a WAV file."""
    size_kb = wav_path.stat().st_size / 1024.0 if wav_path.exists() else 0.0
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            duration = n_frames / float(framerate) if framerate else 0.0
            raw = wf.readframes(min(n_frames, framerate * 60))
    except Exception:
        return f"Audio file: {wav_path.name} ({size_kb:.1f} KB)"

    if sampwidth != 2 or not raw:
        return f"WAV · {duration:.2f}s · {framerate} Hz · {n_channels}ch · {wav_path.name}"

    samples = array.array("h")
    samples.frombytes(raw[: (len(raw) // 2) * 2])
    if sys.byteorder != "little":
        samples.byteswap()

    total_samples = len(samples)
    if total_samples == 0:
        return f"WAV · {duration:.2f}s · {framerate} Hz · {n_channels}ch · {wav_path.name}"

    # Stride sampling keeps long audio clips instantaneous
    step = max(1, total_samples // width)
    sub_stride = max(1, step // 256)
    amps: list[float] = []
    for i in range(0, total_samples, step):
        seg = samples[i : i + step : sub_stride]
        if not seg:
            continue
        rms = math.sqrt(sum(v * v for v in seg) / len(seg)) / 32768.0
        amps.append(rms)
        if len(amps) >= width:
            break

    peak = max(amps) if amps else 1.0
    if peak <= 0:
        peak = 1.0
    max_idx = len(_WAVE_BARS) - 1
    wave_str = "".join(_WAVE_BARS[min(max_idx, int((a / peak) * max_idx))] for a in amps)
    return (
        f"Duration: {duration:.2f}s · {framerate // 1000} kHz · {n_channels}ch · {size_kb:.1f} KB\n"
        f"{wave_str}"
    )
