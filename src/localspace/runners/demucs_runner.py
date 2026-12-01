#!/usr/bin/env python3
"""LocalSpace Meta Demucs v4 Studio (Gradio WebUI with playable multi-stem mixer & CLI fallback)."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from _studio_kit import (
    StudioLogger,
    detect_runtime_info,
    launch_studio,
    make_blocks,
    render_live_log_panel,
    render_studio_header,
)


def _run_demucs_cli(
    src: Path,
    out_dir: Path,
    model: str,
    two_stems: str,
    fmt: str,
    device: str,
    shifts: int = 1,
    overlap: float = 0.25,
    clip_mode: str = "rescale",
    int24: bool = False,
    mp3_bitrate: int = 320,
    logger: StudioLogger | None = None,
) -> list[Path]:
    cmd = [
        sys.executable,
        "-m",
        "demucs.separate",
        "-n",
        model,
        "-d",
        device,
        "--shifts",
        str(int(shifts)),
        "--overlap",
        f"{float(overlap):.2f}",
        "--clip-mode",
        clip_mode,
        "-o",
        str(out_dir),
    ]
    if two_stems and two_stems != "all":
        cmd.extend(["--two-stems", two_stems])
    if fmt == "mp3":
        cmd.extend(["--mp3", "--mp3-bitrate", str(int(mp3_bitrate))])
    elif fmt == "flac":
        cmd.append("--flac")
    elif int24:
        cmd.append("--int24")
    cmd.append(str(src))

    if logger:
        logger.step(f"Running Demucs ({model} on {device.upper()}, shifts={shifts}, overlap={overlap:.2f})...")
        logger.log(f"$ {' '.join(cmd)}")
    else:
        print(f"Running Demucs ({model}) on {device}...", flush=True)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        clean = line.strip()
        if clean:
            if logger:
                logger.log(f"  {clean}")
            else:
                print(clean, flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Demucs exited with code {rc}")

    stem_dir = out_dir / model / src.stem
    if not stem_dir.exists():
        return []
    return sorted(f for f in stem_dir.iterdir() if f.is_file())


def _launch_webui(args: argparse.Namespace) -> int:
    import gradio as gr

    logger = StudioLogger("Demucs v4 Stem Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def separate(audio_path: str | None, model: str, two_stems: str, fmt: str, shifts: int, overlap: float, clip_mode: str, int24: bool, mp3_bitrate: int):
        if not audio_path:
            return None, None, None, None, None, "Upload an audio track first.", logger.text()
        try:
            t0 = time.perf_counter()
            files = _run_demucs_cli(
                src=Path(audio_path),
                out_dir=out_dir,
                model=model,
                two_stems=two_stems,
                fmt=fmt,
                device=device,
                shifts=shifts,
                overlap=overlap,
                clip_mode=clip_mode,
                int24=int24,
                mp3_bitrate=mp3_bitrate,
                logger=logger,
            )
            by_name = {f.stem.lower(): str(f) for f in files}
            vocals = by_name.get("vocals") or (str(files[0]) if len(files) >= 1 else None)
            drums = by_name.get("drums") or by_name.get("no_vocals") or (str(files[1]) if len(files) >= 2 else None)
            bass = by_name.get("bass") or (str(files[2]) if len(files) >= 3 else None)
            other = by_name.get("other") or (str(files[3]) if len(files) >= 4 else None)
            elapsed = time.perf_counter() - t0
            names = ", ".join(f.name for f in files)
            logger.ok(f"Separated {len(files)} stems in {elapsed:.1f}s ({names})")
            return (
                vocals,
                drums,
                bass,
                other,
                [str(f) for f in files],
                f"**✓ Separated {len(files)} stem(s) in {elapsed:.1f}s** (`{names}`)",
                logger.text(),
            )
        except Exception as exc:
            logger.error(f"Demucs failed: {exc}", exc)
            return None, None, None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Meta Demucs v4 Stem Separation Studio") as demo:
        render_studio_header(
            "Meta Demucs v4 Hybrid Transformer Stem Separation Studio",
            "Split any song into studio-quality Vocals, Drums, Bass, Other, Guitar & Piano stems with playable multi-track players.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                audio_in = gr.Audio(label="Input Song (WAV / MP3 / FLAC / OGG)", type="filepath")
                model_dd = gr.Dropdown(
                    ["htdemucs", "htdemucs_ft", "htdemucs_6s", "mdx_extra", "mdx_extra_q"],
                    value="htdemucs",
                    label="Demucs Model (htdemucs_ft = highest quality, htdemucs_6s = 6 stems incl. Guitar/Piano)",
                )
                with gr.Row():
                    stems_dd = gr.Dropdown(["all", "vocals", "drums", "bass", "other"], value="all", label="Split Mode")
                    fmt_dd = gr.Dropdown(["wav", "flac", "mp3"], value="wav", label="Output Format")
                with gr.Accordion("Quality, Shifts, Overlap & Mastering", open=False):
                    with gr.Row():
                        shifts_sl = gr.Slider(1, 10, value=1, step=1, label="Random Shifts (higher = better quality, slower)")
                        ov_sl = gr.Slider(0.10, 0.75, value=0.25, step=0.05, label="Segment Overlap")
                    with gr.Row():
                        clip_dd = gr.Dropdown(["rescale", "clamp"], value="rescale", label="Clipping Strategy")
                        int24_cb = gr.Checkbox(value=False, label="24-bit WAV")
                        br_dd = gr.Dropdown([192, 256, 320], value=320, label="MP3 Bitrate (kbps)")
                btn = gr.Button("♫ Separate Stems", variant="primary", size="lg")
            with gr.Column(scale=6):
                status_md = gr.Markdown("")
                s_vocals = gr.Audio(label="Vocals (or Stem 1)", type="filepath")
                s_drums = gr.Audio(label="Drums / No-Vocals (or Stem 2)", type="filepath")
                s_bass = gr.Audio(label="Bass (or Stem 3)", type="filepath")
                s_other = gr.Audio(label="Other (or Stem 4)", type="filepath")
                files_out = gr.File(label="Download All Stems (incl. Guitar/Piano for 6s)")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(
            separate,
            [audio_in, model_dd, stems_dd, fmt_dd, shifts_sl, ov_sl, clip_dd, int24_cb, br_dd],
            [s_vocals, s_drums, s_bass, s_other, files_out, status_md, log_box],
        )
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


def main() -> int:
    parser = argparse.ArgumentParser(description="LocalSpace Demucs Stem Separator")
    parser.add_argument("--webui", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7866)
    parser.add_argument("--input", default="")
    parser.add_argument("--model", default="htdemucs")
    parser.add_argument("--two-stems", default="all")
    parser.add_argument("--format", default="wav", choices=["wav", "mp3", "flac"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    if args.webui:
        return _launch_webui(args)

    src = Path(args.input).expanduser().resolve()
    if not src.exists():
        print(f"ERROR: Audio file not found: {src}", file=sys.stderr)
        return 1
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cpu" if args.device == "cpu" else "cuda"
    files = _run_demucs_cli(src, out_dir, args.model, args.two_stems, args.format, dev)
    for f in files:
        print(f"LOCALSPACE_OUTPUT:{f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
