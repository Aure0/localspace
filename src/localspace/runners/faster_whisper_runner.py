#!/usr/bin/env python3
"""LocalSpace runner for Faster-Whisper (Native Terminal CLI + Optional Gradio WebUI)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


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

    print(f"Loading Whisper '{args.model}' on {args.device} ({args.compute_type})...", flush=True)
    t0 = time.perf_counter()
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    print(f"Model ready in {time.perf_counter() - t0:.1f}s. Transcribing {src.name}...", flush=True)

    lang = args.language.strip() or None
    segments, info = model.transcribe(
        str(src),
        language=lang,
        vad_filter=args.vad,
        beam_size=5,
    )
    print(
        f"Detected language: {info.language} (confidence {info.language_probability:.0%}) · "
        f"Duration: {info.duration:.1f}s",
        flush=True,
    )

    lines_txt: list[str] = []
    lines_srt: list[str] = []
    lines_vtt: list[str] = ["WEBVTT", ""]

    for idx, seg in enumerate(segments, start=1):
        text = seg.text.strip()
        print(f"[{_fmt_ts(seg.start, vtt=True)} -> {_fmt_ts(seg.end, vtt=True)}] {text}", flush=True)
        lines_txt.append(text)
        lines_srt.extend([str(idx), f"{_fmt_ts(seg.start)} --> {_fmt_ts(seg.end)}", text, ""])
        lines_vtt.extend([f"{_fmt_ts(seg.start, vtt=True)} --> {_fmt_ts(seg.end, vtt=True)}", text, ""])

    stamp = time.strftime("%Y%m%d-%H%M%S")
    ext = args.format.lower()
    out_file = out_dir / f"{src.stem}_{stamp}.{ext}"
    if ext == "srt":
        out_file.write_text("\n".join(lines_srt), encoding="utf-8")
    elif ext == "vtt":
        out_file.write_text("\n".join(lines_vtt), encoding="utf-8")
    else:
        out_file.write_text("\n".join(lines_txt) + "\n", encoding="utf-8")

    print(f"\nDone in {time.perf_counter() - t0:.1f}s -> {out_file}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_file}", flush=True)
    return 0


def run_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from faster_whisper import WhisperModel

    loaded: dict[str, WhisperModel] = {}

    def _get_model(name: str) -> WhisperModel:
        if name not in loaded:
            loaded[name] = WhisperModel(name, device=args.device, compute_type=args.compute_type)
        return loaded[name]

    def transcribe_ui(audio_path: str, model_name: str, language: str, vad: bool) -> tuple[str, str]:
        if not audio_path:
            return "Please upload an audio or video file.", ""
        model = _get_model(model_name)
        segs, info = model.transcribe(audio_path, language=language.strip() or None, vad_filter=vad)
        out_lines = []
        plain = []
        for s in segs:
            txt = s.text.strip()
            out_lines.append(f"[{_fmt_ts(s.start, vtt=True)} -> {_fmt_ts(s.end, vtt=True)}] {txt}")
            plain.append(txt)
        header = f"Language: {info.language} ({info.language_probability:.0%}) · Duration: {info.duration:.1f}s\n\n"
        return header + "\n".join(out_lines), "\n".join(plain)

    with gr.Blocks(title="LocalSpace · Faster-Whisper") as demo:
        gr.Markdown("# 🎙 Faster-Whisper Local Transcriber")
        with gr.Row():
            audio_in = gr.Audio(type="filepath", label="Audio File")
            with gr.Column():
                model_dd = gr.Dropdown(
                    ["tiny", "base", "small", "medium", "large-v3-turbo"],
                    value="small",
                    label="Model",
                )
                lang_tb = gr.Textbox(label="Language (optional, e.g. en, es, ja)", value="")
                vad_cb = gr.Checkbox(label="VAD Silence Filter", value=True)
                btn = gr.Button("Transcribe", variant="primary")
        ts_out = gr.Textbox(label="Timestamped Transcript", lines=12)
        plain_out = gr.Textbox(label="Plain Text", lines=6)
        btn.click(transcribe_ui, [audio_in, model_dd, lang_tb, vad_cb], [ts_out, plain_out])

    demo.launch(server_name=args.host, server_port=args.port, show_error=True)
    return 0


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
    p_ui.add_argument("--device", default="cpu")
    p_ui.add_argument("--compute-type", default="int8")

    args = parser.parse_args()
    if args.cmd == "transcribe":
        return run_transcribe(args)
    return run_webui(args)


if __name__ == "__main__":
    raise SystemExit(main())
