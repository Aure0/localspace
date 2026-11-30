#!/usr/bin/env python3
"""LocalSpace runner for Kokoro-82M ONNX TTS (Native Terminal CLI + Gradio WebUI)."""

from __future__ import annotations

import argparse
import os
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"


def _download_if_missing(url: str, dest: Path) -> Path:
    import shutil

    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {dest.name} from GitHub releases...", flush=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "LocalSpace/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out_fh:
            shutil.copyfileobj(resp, out_fh, length=1024 * 256)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    print(f"Saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dest


def _ensure_models(models_dir: Path, provider: str) -> tuple[Path, Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    # Use full fp32 if already present, otherwise download int8 for CPU or fp32 for CUDA
    fp32 = models_dir / "kokoro-v1.0.onnx"
    int8 = models_dir / "kokoro-v1.0.int8.onnx"
    if fp32.exists():
        model_path = fp32
    elif int8.exists():
        model_path = int8
    else:
        fname = "kokoro-v1.0.int8.onnx" if provider == "cpu" else "kokoro-v1.0.onnx"
        model_path = _download_if_missing(f"{BASE_URL}/{fname}", models_dir / fname)

    voices_path = _download_if_missing(f"{BASE_URL}/voices-v1.0.bin", models_dir / "voices-v1.0.bin")
    return model_path, voices_path


def _load_kokoro(models_dir: Path, provider: str):
    if provider == "cpu":
        os.environ.setdefault("ONNX_PROVIDER", "CPUExecutionProvider")
    from kokoro_onnx import Kokoro

    model_path, voices_path = _ensure_models(models_dir, provider)
    return Kokoro(str(model_path), str(voices_path))


def run_speak(args: argparse.Namespace) -> int:
    import soundfile as sf

    t0 = time.perf_counter()
    models_dir = Path(args.models_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Initializing Kokoro-82M ({args.provider})...", flush=True)
    kokoro = _load_kokoro(models_dir, args.provider)
    print(f"Synthesizing voice '{args.voice}' ({args.lang}, speed {args.speed}x)...", flush=True)

    samples, sample_rate = kokoro.create(
        args.text,
        voice=args.voice,
        speed=float(args.speed),
        lang=args.lang,
    )
    duration = len(samples) / float(sample_rate)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_file = out_dir / f"kokoro_{args.voice}_{stamp}.wav"
    sf.write(str(out_file), samples, sample_rate)

    elapsed = time.perf_counter() - t0
    rtf = duration / elapsed if elapsed > 0 else 0.0
    print(
        f"Synthesized {duration:.2f}s of 24kHz audio in {elapsed:.2f}s ({rtf:.1f}x real-time)!",
        flush=True,
    )
    print(f"Saved: {out_file}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_file}", flush=True)
    return 0


def run_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import soundfile as sf

    models_dir = Path(args.models_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    kokoro = _load_kokoro(models_dir, args.provider)
    voices = sorted(kokoro.get_voices()) if hasattr(kokoro, "get_voices") else [
        "af_heart", "af_bella", "af_nicole", "am_adam", "bf_emma", "bm_george"
    ]

    def synth_ui(text: str, voice: str, speed: float, lang: str):
        if not text.strip():
            return None, "Please enter some text."
        t0 = time.perf_counter()
        samples, sr = kokoro.create(text.strip(), voice=voice, speed=float(speed), lang=lang)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_file = out_dir / f"kokoro_{voice}_{stamp}.wav"
        sf.write(str(out_file), samples, sr)
        dur = len(samples) / float(sr)
        return str(out_file), f"Generated {dur:.2f}s audio in {time.perf_counter() - t0:.2f}s -> {out_file.name}"

    with gr.Blocks(title="LocalSpace · Kokoro-82M TTS") as demo:
        gr.Markdown("# 🗣 Kokoro-82M Local Voice Studio")
        text_in = gr.Textbox(
            label="Text to Speak",
            lines=4,
            value="Hello from LocalSpace! Neural text-to-speech running completely locally.",
        )
        with gr.Row():
            voice_dd = gr.Dropdown(voices, value="af_heart" if "af_heart" in voices else voices[0], label="Voice")
            speed_sl = gr.Slider(0.5, 2.0, value=1.0, step=0.05, label="Speed")
            lang_dd = gr.Dropdown(["en-us", "en-gb", "es", "fr-fr", "it", "ja", "cmn"], value="en-us", label="Language")
        btn = gr.Button("Generate Speech", variant="primary")
        audio_out = gr.Audio(label="Generated Speech", type="filepath")
        status = gr.Markdown()
        btn.click(synth_ui, [text_in, voice_dd, speed_sl, lang_dd], [audio_out, status])

    demo.launch(server_name=args.host, server_port=args.port, show_error=True)
    return 0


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
    if args.cmd == "speak":
        return run_speak(args)
    return run_webui(args)


if __name__ == "__main__":
    raise SystemExit(main())
