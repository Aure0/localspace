#!/usr/bin/env python3
"""LocalSpace Faster-Whisper Studio (Gradio WebUI with SRT/VTT export, translate, beam/VAD & Live Logs + CLI)."""

from __future__ import annotations

import argparse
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


def _fmt_ts(seconds: float, vtt: bool = False) -> str:
    ms = int(round(seconds * 1000))
    hrs, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    sep = "." if vtt else ","
    return f"{hrs:02d}:{mins:02d}:{secs:02d}{sep}{millis:03d}"


def run_transcribe(args: argparse.Namespace) -> int:
    from faster_whisper import WhisperModel

    src = Path(args.input).expanduser().resolve()
    if not src.exists():
        print(f"ERROR: Input file not found: {src}", file=sys.stderr)
        return 1
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    segments, info = model.transcribe(str(src), language=args.language.strip() or None, vad_filter=args.vad, beam_size=5)
    lines_txt, lines_srt, lines_vtt = [], [], ["WEBVTT", ""]
    for idx, seg in enumerate(segments, start=1):
        text = seg.text.strip()
        print(f"[{_fmt_ts(seg.start, vtt=True)} -> {_fmt_ts(seg.end, vtt=True)}] {text}", flush=True)
        lines_txt.append(text)
        lines_srt.extend([str(idx), f"{_fmt_ts(seg.start)} --> {_fmt_ts(seg.end)}", text, ""])
        lines_vtt.extend([f"{_fmt_ts(seg.start, vtt=True)} --> {_fmt_ts(seg.end, vtt=True)}", text, ""])
    ext = args.format.lower()
    out_file = out_dir / f"{src.stem}_{time.strftime('%Y%m%d-%H%M%S')}.{ext}"
    out_file.write_text("\n".join(lines_srt if ext == "srt" else (lines_vtt if ext == "vtt" else lines_txt)) + "\n", encoding="utf-8")
    print(f"Done in {time.perf_counter() - t0:.1f}s ({info.language}) -> {out_file}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_file}", flush=True)
    return 0


def run_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from faster_whisper import WhisperModel

    logger = StudioLogger("Faster-Whisper Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded: dict[str, WhisperModel] = {}

    def _get_model(name: str) -> WhisperModel:
        if name not in loaded:
            logger.step(f"Loading Faster-Whisper '{name}' ({args.device}, {args.compute_type})...")
            loaded[name] = WhisperModel(name, device=args.device, compute_type=args.compute_type)
            logger.ok(f"Loaded '{name}'.")
        return loaded[name]

    def transcribe_ui(audio_path: str | None, model_name: str, task: str, language: str, beam_size: int, vad: bool, word_ts: bool, init_prompt: str):
        if not audio_path:
            return "", "", None, "Upload or record an audio/video file first.", logger.text()
        try:
            t0 = time.perf_counter()
            model = _get_model(model_name)
            logger.step(f"Running {task} on {Path(audio_path).name} (beam={beam_size}, vad={vad})...")
            lang_arg = None if (not language or language == "Auto-Detect") else language
            segs, info = model.transcribe(
                audio_path,
                task=task,
                language=lang_arg,
                beam_size=int(beam_size),
                vad_filter=bool(vad),
                word_timestamps=bool(word_ts),
                initial_prompt=init_prompt.strip() or None,
            )
            out_lines, plain, lines_srt, lines_vtt = [], [], [], ["WEBVTT", ""]
            for idx, s in enumerate(segs, start=1):
                txt = s.text.strip()
                out_lines.append(f"[{_fmt_ts(s.start, vtt=True)} -> {_fmt_ts(s.end, vtt=True)}] {txt}")
                plain.append(txt)
                lines_srt.extend([str(idx), f"{_fmt_ts(s.start)} --> {_fmt_ts(s.end)}", txt, ""])
                lines_vtt.extend([f"{_fmt_ts(s.start, vtt=True)} --> {_fmt_ts(s.end, vtt=True)}", txt, ""])
            stamp = time.strftime("%Y%m%d-%H%M%S")
            stem = Path(audio_path).stem
            f_srt = out_dir / f"{stem}_{stamp}.srt"
            f_vtt = out_dir / f"{stem}_{stamp}.vtt"
            f_txt = out_dir / f"{stem}_{stamp}.txt"
            f_srt.write_text("\n".join(lines_srt), encoding="utf-8")
            f_vtt.write_text("\n".join(lines_vtt), encoding="utf-8")
            f_txt.write_text("\n".join(plain) + "\n", encoding="utf-8")
            elapsed = time.perf_counter() - t0
            summary = f"Language: {info.language} ({info.language_probability:.0%}) · {info.duration:.1f}s audio transcribed in {elapsed:.1f}s"
            logger.ok(summary)
            return "\n".join(out_lines), "\n".join(plain), [str(f_srt), str(f_vtt), str(f_txt)], f"**✓ {summary}**", logger.text()
        except Exception as exc:
            logger.error(f"Whisper transcription failed: {exc}", exc)
            return "", "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Faster-Whisper Transcription Studio") as demo:
        render_studio_header(
            "Faster-Whisper CTranslate2 Transcription & Subtitle Studio",
            "4× faster speech-to-text, English translation, Silero VAD silence filtering, and instant SRT/VTT/TXT export.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                audio_in = gr.Audio(type="filepath", label="Audio / Video File (Upload or Record Microphone)")
                with gr.Row():
                    model_dd = gr.Dropdown(["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"], value="small", label="Whisper Model")
                    task_rd = gr.Radio(["transcribe", "translate"], value="transcribe", label="Task (translate -> English)")
                with gr.Row():
                    lang_dd = gr.Dropdown(["Auto-Detect", "en", "fr", "de", "es", "it", "pt", "ja", "ko", "zh", "ru", "ar"], value="Auto-Detect", label="Spoken Language")
                    beam_sl = gr.Slider(1, 10, value=5, step=1, label="Beam Size")
                with gr.Row():
                    vad_cb = gr.Checkbox(value=True, label="Silero VAD Silence Filter")
                    word_cb = gr.Checkbox(value=False, label="Word Timestamps")
                prompt_tb = gr.Textbox(label="Optional Vocabulary / Context Hint", placeholder="Names, acronyms, technical terms...")
                btn = gr.Button("♪ Transcribe Audio", variant="primary", size="lg")
            with gr.Column(scale=6):
                status = gr.Markdown("")
                ts_out = gr.Textbox(label="Timestamped Transcript", lines=12)
                plain_out = gr.Textbox(label="Plain Text", lines=6)
                files_out = gr.File(label="Download Subtitles (SRT / VTT / TXT)")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(transcribe_ui, [audio_in, model_dd, task_rd, lang_dd, beam_sl, vad_cb, word_cb, prompt_tb], [ts_out, plain_out, files_out, status, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


def main() -> int:
    parser = argparse.ArgumentParser(description="LocalSpace Faster-Whisper Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_tr = sub.add_parser("transcribe")
    p_tr.add_argument("--input", required=True)
    p_tr.add_argument("--model", default="small")
    p_tr.add_argument("--language", default="")
    p_tr.add_argument("--format", default="txt", choices=["txt", "srt", "vtt"])
    p_tr.add_argument("--vad", action="store_true", default=False)
    p_tr.add_argument("--output-dir", default=".")
    p_tr.add_argument("--device", default="cpu")
    p_tr.add_argument("--compute-type", default="int8")

    p_ui = sub.add_parser("webui")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=7861)
    p_ui.add_argument("--output-dir", default=".")
    p_ui.add_argument("--device", default="cpu")
    p_ui.add_argument("--compute-type", default="int8")

    args = parser.parse_args()
    return run_transcribe(args) if args.cmd == "transcribe" else run_webui(args)


if __name__ == "__main__":
    raise SystemExit(main())
