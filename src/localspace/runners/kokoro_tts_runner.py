#!/usr/bin/env python3
"""LocalSpace Kokoro-82M ONNX Voice Studio (Gradio WebUI with voice blending & long-text + CLI)."""

from __future__ import annotations

import argparse
import os
import time
import urllib.request
from pathlib import Path

from _studio_kit import (
    StudioLogger,
    detect_runtime_info,
    launch_studio,
    make_blocks,
    render_live_log_panel,
    render_studio_header,
)

BASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"


def _download_if_missing(url: str, dest: Path, logger: StudioLogger | None = None) -> Path:
    import shutil

    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    msg = f"Downloading {dest.name} from GitHub releases..."
    if logger:
        logger.step(msg)
    else:
        print(msg, flush=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "LocalSpace/0.3"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out_fh:
            shutil.copyfileobj(resp, out_fh, length=1024 * 256)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    done = f"Saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)"
    if logger:
        logger.ok(done)
    else:
        print(done, flush=True)
    return dest


def _ensure_models(models_dir: Path, provider: str, logger: StudioLogger | None = None) -> tuple[Path, Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    fp32 = models_dir / "kokoro-v1.0.onnx"
    int8 = models_dir / "kokoro-v1.0.int8.onnx"
    if fp32.exists():
        model_path = fp32
    elif int8.exists():
        model_path = int8
    else:
        fname = "kokoro-v1.0.int8.onnx" if provider == "cpu" else "kokoro-v1.0.onnx"
        model_path = _download_if_missing(f"{BASE_URL}/{fname}", models_dir / fname, logger=logger)
    voices_path = _download_if_missing(f"{BASE_URL}/voices-v1.0.bin", models_dir / "voices-v1.0.bin", logger=logger)
    return model_path, voices_path


def _load_kokoro(models_dir: Path, provider: str, logger: StudioLogger | None = None):
    if provider == "cpu":
        os.environ.setdefault("ONNX_PROVIDER", "CPUExecutionProvider")
    from kokoro_onnx import Kokoro

    model_path, voices_path = _ensure_models(models_dir, provider, logger=logger)
    return Kokoro(str(model_path), str(voices_path))


def run_speak(args: argparse.Namespace) -> int:
    import soundfile as sf

    t0 = time.perf_counter()
    models_dir = Path(args.models_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    kokoro = _load_kokoro(models_dir, args.provider)
    samples, sample_rate = kokoro.create(args.text, voice=args.voice, speed=float(args.speed), lang=args.lang)
    out_file = out_dir / f"kokoro_{args.voice}_{time.strftime('%Y%m%d-%H%M%S')}.wav"
    sf.write(str(out_file), samples, sample_rate)
    dur = len(samples) / float(sample_rate)
    print(f"Synthesized {dur:.2f}s in {time.perf_counter() - t0:.2f}s -> {out_file}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_file}", flush=True)
    return 0


def run_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import soundfile as sf

    logger = StudioLogger("Kokoro-82M Voice Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info(args.provider)
    models_dir = Path(args.models_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.step(f"Initializing Kokoro-82M ONNX ({args.provider})...")
    kokoro = _load_kokoro(models_dir, args.provider, logger=logger)
    voices = sorted(kokoro.get_voices()) if hasattr(kokoro, "get_voices") else [
        "af_heart", "af_bella", "af_nicole", "am_adam", "bf_emma", "bm_george"
    ]
    logger.ok(f"Kokoro-82M ready with {len(voices)} neural voice presets.")

    def synth_ui(text: str, voice: str, voice_b: str, blend: float, speed: float, lang: str, fmt: str):
        if not text.strip():
            return None, None, "Please enter text to synthesize.", logger.text()
        try:
            t0 = time.perf_counter()
            chosen_voice = voice
            if voice_b and voice_b != "None" and blend > 0.0 and hasattr(kokoro, "get_voice_style"):
                va = kokoro.get_voice_style(voice)
                vb = kokoro.get_voice_style(voice_b)
                chosen_voice = va * (1.0 - float(blend)) + vb * float(blend)
                logger.step(f"Synthesizing blended voice ({voice} + {int(blend*100)}% {voice_b}, speed={speed:.2f}x, lang={lang})...")
            else:
                logger.step(f"Synthesizing '{voice}' (speed={speed:.2f}x, lang={lang})...")
            samples, sr = kokoro.create(text.strip(), voice=chosen_voice, speed=float(speed), lang=lang)
            ext = fmt.lower()
            out_file = out_dir / f"kokoro_{voice}_{time.strftime('%Y%m%d-%H%M%S')}.{ext}"
            sf.write(str(out_file), samples, sr)
            dur = len(samples) / float(sr)
            elapsed = time.perf_counter() - t0
            rtf = dur / elapsed if elapsed > 0 else 0.0
            summary = f"Generated {dur:.2f}s of 24kHz audio in {elapsed:.2f}s ({rtf:.1f}× real-time) -> {out_file.name}"
            logger.ok(summary)
            return str(out_file), str(out_file), f"**✓ {summary}**", logger.text()
        except Exception as exc:
            logger.error(f"Kokoro TTS failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Kokoro-82M Voice Studio") as demo:
        render_studio_header(
            "Kokoro-82M Neural Voice & Voice-Blending Studio",
            "Expressive 24kHz offline speech synthesis with 50+ studio voices, real-time voice blending, speed & multi-language control.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=6):
                text_in = gr.Textbox(
                    label="Text to Speak",
                    lines=5,
                    value="Hello from LocalSpace! Kokoro-82M delivers warm, natural 24kHz neural speech right on your machine.",
                )
                with gr.Row():
                    voice_dd = gr.Dropdown(voices, value="af_heart" if "af_heart" in voices else voices[0], label="Primary Voice")
                    lang_dd = gr.Dropdown(["en-us", "en-gb", "es", "fr-fr", "it", "ja", "cmn", "hi", "pt-br"], value="en-us", label="Language / Accent")
                with gr.Row():
                    speed_sl = gr.Slider(0.5, 2.0, value=1.0, step=0.05, label="Speaking Speed")
                    fmt_dd = gr.Dropdown(["WAV", "FLAC"], value="WAV", label="Output Format")
                with gr.Accordion("Voice Blending (Mix Two Voices Together)", open=False), gr.Row():
                    voice_b_dd = gr.Dropdown(["None", *voices], value="None", label="Secondary Voice to Blend")
                    blend_sl = gr.Slider(0.0, 1.0, value=0.35, step=0.05, label="Blend Ratio (0 = Primary Only, 1 = Secondary Only)")
                btn = gr.Button("♪ Generate Speech", variant="primary", size="lg")
            with gr.Column(scale=5):
                audio_out = gr.Audio(label="Generated Speech", type="filepath")
                status = gr.Markdown("")
                file_out = gr.File(label="Download Audio File")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(synth_ui, [text_in, voice_dd, voice_b_dd, blend_sl, speed_sl, lang_dd, fmt_dd], [audio_out, file_out, status, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


def main() -> int:
    parser = argparse.ArgumentParser(description="LocalSpace Kokoro TTS Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_sp = sub.add_parser("speak")
    p_sp.add_argument("--text", required=True)
    p_sp.add_argument("--voice", default="af_heart")
    p_sp.add_argument("--speed", type=float, default=1.0)
    p_sp.add_argument("--lang", default="en-us")
    p_sp.add_argument("--models-dir", required=True)
    p_sp.add_argument("--output-dir", default=".")
    p_sp.add_argument("--provider", default="cpu")

    p_ui = sub.add_parser("webui")
    p_ui.add_argument("--models-dir", required=True)
    p_ui.add_argument("--output-dir", default=".")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=7862)
    p_ui.add_argument("--provider", default="cpu")

    args = parser.parse_args()
    return run_speak(args) if args.cmd == "speak" else run_webui(args)


if __name__ == "__main__":
    raise SystemExit(main())
