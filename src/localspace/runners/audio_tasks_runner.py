#!/usr/bin/env python3
"""LocalSpace Audio & Speech Studios: Suno Bark, MusicGen, Chatterbox TTS, Piper TTS, WhisperX, UVR Audio Separator & DeepFilterNet3."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from _studio_kit import (
    StudioLogger,
    detect_runtime_info,
    launch_studio,
    make_blocks,
    render_live_log_panel,
    render_studio_header,
)


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _fmt_ts(seconds: float, vtt: bool = False) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    hrs, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    sep = "." if vtt else ","
    return f"{hrs:02d}:{mins:02d}:{secs:02d}{sep}{millis:03d}"


def _set_seed(seed: int) -> None:
    if seed < 0:
        return
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Suno Bark Generative Audio Studio (Full VoC / HuggingFace Spaces Parameters)
# ═══════════════════════════════════════════════════════════════════════════════

_BARK_LANGS = [
    ("en", "English"),
    ("fr", "French"),
    ("de", "German"),
    ("es", "Spanish"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("tr", "Turkish"),
    ("zh", "Chinese"),
    ("hi", "Hindi"),
]

_BARK_SPEAKERS: list[tuple[str, str]] = [("Random / Unconditional (No Preset)", "")] + [
    (f"{lang_name} — Speaker {idx} (v2/{code}_speaker_{idx})", f"v2/{code}_speaker_{idx}")
    for code, lang_name in _BARK_LANGS
    for idx in range(10)
]

_BARK_TAG_CHIPS = [
    "[laughter]",
    "[laughs]",
    "[sighs]",
    "[music]",
    "[gasps]",
    "[clears throat]",
    "♪ ... ♪",
    "...",
    "—",
    "[MAN]",
    "[WOMAN]",
]


def _split_bark_chunks(text: str, max_chars: int = 210) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?…\n])\s+", text)
    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if cur and len(cur) + 1 + len(sent) > max_chars:
            chunks.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        chunks.append(cur)
    return chunks or [text]


def _launch_bark_webui(args: argparse.Namespace) -> int:
    import gradio as gr

    logger = StudioLogger("Bark Generative Audio Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple[str, str], tuple[Any, Any]] = {}

    logger.step(f"Booting Suno Bark Studio on {badge}")

    def _get_bark(model_id: str, precision: str):
        import torch
        from transformers import AutoProcessor, BarkModel

        key = (model_id, precision)
        if key in cache:
            return cache[key]
        cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        use_fp16 = device == "cuda" and precision != "FP32 (Full Precision)"
        dtype = torch.float16 if use_fp16 else torch.float32
        logger.step(f"Loading {model_id} (dtype={dtype}, mode={precision})... First run downloads weights from HuggingFace.")
        proc = AutoProcessor.from_pretrained(model_id)
        model = BarkModel.from_pretrained(model_id, torch_dtype=dtype)
        if device == "cuda":
            if precision == "Low-VRAM CPU Offload" and hasattr(model, "enable_cpu_offload"):
                model.enable_cpu_offload()
                logger.ok("Enabled Bark Low-VRAM CPU Offload.")
            else:
                model = model.to("cuda")
        else:
            model = model.to("cpu")
        cache[key] = (proc, model)
        logger.ok(f"Loaded {model_id} ready for synthesis.")
        return proc, model

    def generate_bark(
        prompt: str,
        model_id: str,
        speaker_value: str,
        semantic_temp: float,
        coarse_temp: float,
        fine_temp: float,
        min_eos_p: float,
        chunk_long: bool,
        silence_gap: float,
        seed: int,
        precision: str,
    ):
        if not prompt or not prompt.strip():
            logger.warn("Please enter an audio prompt.")
            return None, None, "Enter a prompt to generate audio.", logger.text()
        try:
            import numpy as np
            import scipy.io.wavfile as wavfile
            import torch

            t0 = time.perf_counter()
            _set_seed(int(seed))
            proc, model = _get_bark(model_id, precision)
            sr = int(model.generation_config.sample_rate)
            chunks = _split_bark_chunks(prompt) if chunk_long else [prompt.strip()]
            voice_preset = speaker_value or None
            logger.step(
                f"Synthesizing {len(chunks)} chunk(s) | model={model_id} | voice={voice_preset or 'random'} | "
                f"temps=({semantic_temp:.2f}/{coarse_temp:.2f}/{fine_temp:.2f}) | min_eos={min_eos_p:.2f} | seed={seed}"
            )

            pieces: list[Any] = []
            sil = np.zeros(int(sr * max(0.0, float(silence_gap))), dtype=np.float32)
            for idx, chunk in enumerate(chunks, start=1):
                logger.log(f"  Chunk {idx}/{len(chunks)}: {chunk[:90]}{'...' if len(chunk) > 90 else ''}")
                inputs = proc(chunk, voice_preset=voice_preset)
                target_dev = "cuda" if (device == "cuda" and precision != "Low-VRAM CPU Offload") else "cpu"
                inputs = {k: v.to(target_dev) for k, v in inputs.items()}
                with torch.inference_mode():
                    audio_arr = (
                        model.generate(
                            **inputs,
                            do_sample=True,
                            semantic_temperature=float(semantic_temp),
                            coarse_temperature=float(coarse_temp),
                            fine_temperature=float(fine_temp),
                            min_eos_p=float(min_eos_p),
                        )
                        .cpu()
                        .float()
                        .numpy()
                        .squeeze()
                    )
                pieces.append(audio_arr.astype(np.float32))
                if idx < len(chunks) and len(sil) > 0:
                    pieces.append(sil)

            full_audio = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
            # Peak-normalize gently if exceeding [-1, 1]
            peak = float(np.max(np.abs(full_audio))) if len(full_audio) > 0 else 1.0
            if peak > 0.99:
                full_audio = (full_audio / peak) * 0.98

            out_wav = out_dir / f"bark-{_stamp()}.wav"
            wavfile.write(str(out_wav), rate=sr, data=(full_audio * 32767.0).clip(-32768, 32767).astype(np.int16))
            dur = len(full_audio) / float(sr)
            elapsed = time.perf_counter() - t0
            summary = f"Generated {dur:.2f}s of {sr // 1000}kHz audio in {elapsed:.1f}s -> {out_wav.name}"
            logger.ok(summary)
            return str(out_wav), str(out_wav), f"**✓ {summary}**", logger.text()
        except Exception as exc:
            logger.error(f"Bark generation failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Suno Bark Generative Audio Studio") as demo:
        render_studio_header(
            "Suno Bark Generative Audio Studio",
            "Expressive multilingual speech, laughter, sighs, music, singing, and sound effects with full temperature, chunking & 130+ speaker presets.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=6):
                prompt_tb = gr.Textbox(
                    label="Audio Prompt (Speech, Singing, Non-Verbal Tags & SFX)",
                    lines=5,
                    value="Hello! [laughs] This is Bark generating expressive speech, sighs [sighs], and sound effects completely locally.",
                )
                gr.Markdown("**Quick-Insert Expression Tags** *(click to append to prompt)*:")
                with gr.Row():
                    for tag in _BARK_TAG_CHIPS[:6]:
                        b = gr.Button(tag, size="sm")
                        b.click(lambda cur, t=tag: f"{cur.rstrip()} {t} " if cur else f"{t} ", [prompt_tb], [prompt_tb])
                with gr.Row():
                    for tag in _BARK_TAG_CHIPS[6:]:
                        b = gr.Button(tag, size="sm")
                        b.click(lambda cur, t=tag: f"{cur.rstrip()} {t} " if cur else f"{t} ", [prompt_tb], [prompt_tb])

                with gr.Row():
                    model_dd = gr.Dropdown(
                        ["suno/bark-small", "suno/bark"],
                        value="suno/bark-small",
                        label="Bark Checkpoint",
                    )
                    speaker_dd = gr.Dropdown(
                        choices=_BARK_SPEAKERS,
                        value="v2/en_speaker_6",
                        label="Speaker Preset (130+ Multilingual Voices)",
                    )
                with gr.Row():
                    sem_sl = gr.Slider(0.1, 1.2, value=0.7, step=0.05, label="Semantic (Text) Temp")
                    coarse_sl = gr.Slider(0.1, 1.2, value=0.7, step=0.05, label="Coarse Waveform Temp")
                    fine_sl = gr.Slider(0.1, 1.2, value=0.5, step=0.05, label="Fine Detail Temp")

                with gr.Accordion("Long-Form Chunking, EOS, Seed & Memory Mode", open=False):
                    with gr.Row():
                        eos_sl = gr.Slider(0.05, 0.50, value=0.20, step=0.05, label="Min EOS Probability (lower = longer)")
                        seed_num = gr.Number(value=-1, precision=0, label="Seed (-1 = Random)")
                    with gr.Row():
                        chunk_cb = gr.Checkbox(value=True, label="Auto-Chunk Long Scripts (>13s)")
                        gap_sl = gr.Slider(0.0, 1.5, value=0.25, step=0.05, label="Silence Between Chunks (s)")
                    prec_dd = gr.Dropdown(
                        ["Auto FP16 (CUDA)", "Low-VRAM CPU Offload", "FP32 (Full Precision)"],
                        value="Auto FP16 (CUDA)" if is_cuda else "FP32 (Full Precision)",
                        label="Precision & VRAM Strategy",
                    )

                btn_gen = gr.Button("♪ Generate Bark Audio", variant="primary", size="lg")

            with gr.Column(scale=5):
                audio_out = gr.Audio(label="Generated Audio Player", type="filepath")
                status_md = gr.Markdown("Configure your prompt & speaker preset, then click **♪ Generate Bark Audio**.")
                file_out = gr.File(label="Download Saved WAV")

        log_box = render_live_log_panel(logger, out_dir)
        btn_gen.click(
            generate_bark,
            inputs=[
                prompt_tb,
                model_dd,
                speaker_dd,
                sem_sl,
                coarse_sl,
                fine_sl,
                eos_sl,
                chunk_cb,
                gap_sl,
                seed_num,
                prec_dd,
            ],
            outputs=[audio_out, file_out, status_md, log_box],
        )

    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Meta MusicGen Composer Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_musicgen_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import numpy as np
    import scipy.io.wavfile as wavfile
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    logger = StudioLogger("MusicGen Composer Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, tuple[Any, Any]] = {}

    def compose(prompt: str, model_id: str, duration: float, cfg_scale: float, temp: float, top_k: int, top_p: float, seed: int):
        if not prompt.strip():
            return None, None, "Enter a music description prompt.", logger.text()
        try:
            t0 = time.perf_counter()
            _set_seed(int(seed))
            if model_id not in cache:
                cache.clear()
                logger.step(f"Loading {model_id} on {device.upper()}...")
                proc = AutoProcessor.from_pretrained(model_id)
                mdl = MusicgenForConditionalGeneration.from_pretrained(model_id).to(device)
                cache[model_id] = (proc, mdl)
                logger.ok(f"Loaded {model_id}")
            proc, mdl = cache[model_id]
            max_tokens = max(50, int(float(duration) * 50))
            logger.step(f"Composing {duration:.0f}s track ({max_tokens} tokens, cfg={cfg_scale}, temp={temp}, top_k={top_k})...")
            inputs = proc(text=[prompt.strip()], padding=True, return_tensors="pt").to(device)
            with torch.inference_mode():
                audio_values = mdl.generate(
                    **inputs,
                    do_sample=True,
                    guidance_scale=float(cfg_scale),
                    temperature=float(temp),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    max_new_tokens=max_tokens,
                )
            sr = int(mdl.config.audio_encoder.sampling_rate)
            arr = audio_values[0].cpu().float().numpy()
            if arr.ndim == 2:
                arr = arr.T if arr.shape[0] <= 2 else arr[0]
            out_wav = out_dir / f"musicgen-{_stamp()}.wav"
            wavfile.write(str(out_wav), rate=sr, data=(arr * 32767.0).clip(-32768, 32767).astype(np.int16))
            elapsed = time.perf_counter() - t0
            logger.ok(f"Composed {duration:.0f}s music in {elapsed:.1f}s -> {out_wav.name}")
            return str(out_wav), str(out_wav), f"**✓ Composed in {elapsed:.1f}s** (`{out_wav.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"MusicGen failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Meta MusicGen Composer Studio") as demo:
        render_studio_header(
            "Meta MusicGen Text-to-Music Composer Studio",
            "Generate original stereo or mono instrumentals, ambient soundscapes, and beats locally with full CFG & sampling controls.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=6):
                prompt_tb = gr.Textbox(
                    label="Music Prompt (Genre, Instruments, Mood, BPM)",
                    lines=4,
                    value="Warm lo-fi chillhop beat with mellow Fender Rhodes chords, soft vinyl crackle, deep bass, 85 BPM",
                )
                model_dd = gr.Dropdown(
                    [
                        "facebook/musicgen-small",
                        "facebook/musicgen-medium",
                        "facebook/musicgen-large",
                        "facebook/musicgen-stereo-small",
                        "facebook/musicgen-stereo-medium",
                    ],
                    value="facebook/musicgen-small",
                    label="MusicGen Model",
                )
                with gr.Row():
                    dur_sl = gr.Slider(2, 30, value=10, step=1, label="Duration (seconds)")
                    cfg_sl = gr.Slider(1.0, 10.0, value=3.0, step=0.5, label="Guidance Scale (CFG)")
                with gr.Row():
                    temp_sl = gr.Slider(0.2, 1.8, value=1.0, step=0.05, label="Temperature")
                    topk_sl = gr.Slider(0, 500, value=250, step=10, label="Top-K")
                    topp_sl = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Top-P (0 = off)")
                seed_num = gr.Number(value=-1, precision=0, label="Seed (-1 = Random)")
                btn = gr.Button("♫ Compose Track", variant="primary", size="lg")
            with gr.Column(scale=5):
                audio_out = gr.Audio(label="Generated Track", type="filepath")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download WAV")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(compose, [prompt_tb, model_dd, dur_sl, cfg_sl, temp_sl, topk_sl, topp_sl, seed_num], [audio_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Resemble AI Chatterbox TTS Voice Cloning Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_chatterbox_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import torchaudio as ta
    from chatterbox.tts import ChatterboxTTS

    logger = StudioLogger("Chatterbox TTS Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def synth(text: str, ref_audio: str | None, exag: float, cfg_w: float, temp: float, seed: int):
        if not text.strip():
            return None, None, "Enter text to synthesize.", logger.text()
        try:
            t0 = time.perf_counter()
            _set_seed(int(seed))
            if "model" not in holder:
                logger.step(f"Loading Chatterbox TTS on {device.upper()}...")
                holder["model"] = ChatterboxTTS.from_pretrained(device=device)
                logger.ok("Chatterbox TTS loaded.")
            mdl = holder["model"]
            kwargs: dict[str, Any] = {"exaggeration": float(exag), "cfg_weight": float(cfg_w), "temperature": float(temp)}
            if ref_audio and Path(ref_audio).exists():
                kwargs["audio_prompt_path"] = ref_audio
                logger.step(f"Cloning voice from {Path(ref_audio).name} (exag={exag:.2f}, cfg={cfg_w:.2f})...")
            else:
                logger.step(f"Synthesizing with default voice (exag={exag:.2f}, cfg={cfg_w:.2f})...")
            wav = mdl.generate(text.strip(), **kwargs)
            out_wav = out_dir / f"chatterbox-{_stamp()}.wav"
            ta.save(str(out_wav), wav, mdl.sr)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Saved Chatterbox audio in {elapsed:.1f}s -> {out_wav.name}")
            return str(out_wav), str(out_wav), f"**✓ Generated in {elapsed:.1f}s** (`{out_wav.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"Chatterbox failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Chatterbox TTS Voice Cloning Studio") as demo:
        render_studio_header(
            "Resemble AI Chatterbox — Expressive TTS & Zero-Shot Voice Cloning",
            "Control emotional exaggeration, pacing (CFG), and clone any voice from a 5–15 second reference clip.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=6):
                txt = gr.Textbox(
                    label="Text to Speak",
                    lines=4,
                    value="Welcome to LocalSpace! Chatterbox brings expressive neural speech and zero-shot voice cloning right to your desk.",
                )
                ref = gr.Audio(label="Optional Reference Voice Clip (Upload or Record 5–15s)", type="filepath")
                with gr.Row():
                    exag_sl = gr.Slider(0.0, 2.0, value=0.5, step=0.05, label="Emotion Exaggeration")
                    cfg_sl = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="CFG / Pace Weight")
                with gr.Row():
                    temp_sl = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Temperature")
                    seed_num = gr.Number(value=-1, precision=0, label="Seed (-1 = Random)")
                btn = gr.Button("♪ Synthesize Speech", variant="primary", size="lg")
            with gr.Column(scale=5):
                audio_out = gr.Audio(label="Synthesized Voice", type="filepath")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download WAV")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(synth, [txt, ref, exag_sl, cfg_sl, temp_sl, seed_num], [audio_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Piper Ultra-Fast Neural TTS Studio
# ═══════════════════════════════════════════════════════════════════════════════

_PIPER_VOICES = [
    "en_US-lessac-medium",
    "en_US-lessac-high",
    "en_US-amy-medium",
    "en_US-ryan-high",
    "en_US-libritts_r-medium",
    "en_GB-alba-medium",
    "en_GB-northern_english_male-medium",
    "fr_FR-siwis-medium",
    "fr_FR-upmc-medium",
    "de_DE-thorsten-high",
    "es_ES-davefx-medium",
    "it_IT-paola-medium",
    "pt_BR-faber-medium",
    "ru_RU-dmitri-medium",
    "zh_CN-huayan-medium",
]


def _launch_piper_webui(args: argparse.Namespace) -> int:
    import gradio as gr

    logger = StudioLogger("Piper Neural TTS Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("cpu")
    out_dir = Path(args.output_dir).expanduser().resolve()
    models_dir = Path(args.models_dir).expanduser().resolve() / "piper-tts"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    def synth_piper(text: str, voice: str, length_scale: float, noise_scale: float, noise_w: float, sent_sil: float):
        if not text.strip():
            return None, None, "Enter text to speak.", logger.text()
        try:
            t0 = time.perf_counter()
            onnx_file = models_dir / f"{voice}.onnx"
            if not onnx_file.exists():
                logger.step(f"Downloading Piper voice '{voice}' into {models_dir}...")
                subprocess.run(
                    [sys.executable, "-m", "piper.download_voices", "--download-dir", str(models_dir), voice],
                    check=True,
                )
                logger.ok(f"Downloaded voice '{voice}'.")
            out_wav = out_dir / f"piper-{voice}-{_stamp()}.wav"
            logger.step(f"Synthesizing speech ({voice}, length={length_scale:.2f}, noise={noise_scale:.2f})...")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "piper",
                    "--model",
                    str(onnx_file),
                    "--output_file",
                    str(out_wav),
                    "--length_scale",
                    f"{float(length_scale):.3f}",
                    "--noise_scale",
                    f"{float(noise_scale):.3f}",
                    "--noise_w",
                    f"{float(noise_w):.3f}",
                    "--sentence_silence",
                    f"{float(sent_sil):.3f}",
                ],
                input=text.strip(),
                text=True,
                check=True,
            )
            elapsed = time.perf_counter() - t0
            logger.ok(f"Synthesized in {elapsed:.2f}s -> {out_wav.name}")
            return str(out_wav), str(out_wav), f"**✓ Synthesized in {elapsed:.2f}s** (`{out_wav.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"Piper failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Piper Neural TTS Studio") as demo:
        render_studio_header(
            "Piper Ultra-Fast Local Neural TTS Studio",
            "Blazing-fast ONNX neural text-to-speech in 15+ curated multilingual voices with speed, prosody & pause controls.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=6):
                txt = gr.Textbox(
                    label="Text to Speak",
                    lines=5,
                    value="Hello from LocalSpace! Piper delivers crisp offline neural speech faster than real time even on CPU.",
                )
                voice_dd = gr.Dropdown(_PIPER_VOICES, value="en_US-lessac-medium", allow_custom_value=True, label="Voice Model (Select or type any Piper voice ID)")
                with gr.Row():
                    len_sl = gr.Slider(0.5, 2.0, value=1.0, step=0.05, label="Length Scale (lower = faster)")
                    noise_sl = gr.Slider(0.0, 1.5, value=0.667, step=0.05, label="Expressiveness (Noise Scale)")
                with gr.Row():
                    nw_sl = gr.Slider(0.0, 1.5, value=0.8, step=0.05, label="Phoneme Width (Noise W)")
                    sil_sl = gr.Slider(0.0, 2.0, value=0.2, step=0.05, label="Sentence Silence (s)")
                btn = gr.Button("♪ Speak Now", variant="primary", size="lg")
            with gr.Column(scale=5):
                audio_out = gr.Audio(label="Generated Audio", type="filepath")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download WAV")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(synth_piper, [txt, voice_dd, len_sl, noise_sl, nw_sl, sil_sl], [audio_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 5. WhisperX Transcription, Word Alignment & Diarization Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_whisperx_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import whisperx

    logger = StudioLogger("WhisperX Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cache: dict[tuple[str, str], Any] = {}

    def transcribe(audio_path: str | None, model_name: str, compute_type: str, language: str, batch_size: int, do_align: bool, do_diarize: bool):
        if not audio_path:
            return "", "", None, "Upload or record audio first.", logger.text()
        try:
            t0 = time.perf_counter()
            key = (model_name, compute_type)
            if key not in model_cache:
                logger.step(f"Loading WhisperX '{model_name}' on {device.upper()} ({compute_type})...")
                model_cache[key] = whisperx.load_model(model_name, device, compute_type=compute_type)
                logger.ok(f"Loaded WhisperX '{model_name}'.")
            model = model_cache[key]
            logger.step(f"Transcribing {Path(audio_path).name} (batch={batch_size})...")
            audio = whisperx.load_audio(audio_path)
            lang_arg = None if (not language or language == "Auto-Detect") else language
            result = model.transcribe(audio, batch_size=int(batch_size), language=lang_arg)
            lang = result.get("language", "en")
            logger.log(f"Detected language: {lang}")

            if do_align:
                try:
                    logger.step(f"Running phoneme word-level alignment ({lang})...")
                    align_model, meta = whisperx.load_align_model(language_code=lang, device=device)
                    result = whisperx.align(result["segments"], align_model, meta, audio, device)
                except Exception as exc:
                    logger.warn(f"Word alignment skipped: {exc}")

            if do_diarize:
                hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
                if not hf_tok:
                    logger.warn("Speaker diarization requires HF_TOKEN in LocalSpace Global Settings — skipping.")
                else:
                    try:
                        logger.step("Running pyannote speaker diarization...")
                        diarizer = whisperx.DiarizationPipeline(use_auth_token=hf_tok, device=device)
                        diar_segs = diarizer(audio)
                        result = whisperx.assign_word_speakers(diar_segs, result)
                    except Exception as exc:
                        logger.warn(f"Diarization skipped: {exc}")

            lines_ts, lines_plain, lines_srt = [], [], []
            for idx, seg in enumerate(result.get("segments", []), start=1):
                st, et = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
                spk = f"[{seg['speaker']}] " if seg.get("speaker") else ""
                txt = seg.get("text", "").strip()
                lines_ts.append(f"[{_fmt_ts(st, vtt=True)} -> {_fmt_ts(et, vtt=True)}] {spk}{txt}")
                lines_plain.append(f"{spk}{txt}")
                lines_srt.extend([str(idx), f"{_fmt_ts(st)} --> {_fmt_ts(et)}", f"{spk}{txt}", ""])

            stamp = _stamp()
            stem = Path(audio_path).stem
            out_srt = out_dir / f"{stem}-whisperx-{stamp}.srt"
            out_json = out_dir / f"{stem}-whisperx-{stamp}.json"
            out_srt.write_text("\n".join(lines_srt), encoding="utf-8")
            out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Transcribed {len(lines_ts)} segments in {elapsed:.1f}s -> {out_srt.name}")
            return (
                "\n".join(lines_ts),
                "\n".join(lines_plain),
                [str(out_srt), str(out_json)],
                f"**✓ Language: `{lang}` · {len(lines_ts)} segments in {elapsed:.1f}s**",
                logger.text(),
            )
        except Exception as exc:
            logger.error(f"WhisperX failed: {exc}", exc)
            return "", "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · WhisperX Studio") as demo:
        render_studio_header(
            "WhisperX Studio — Word-Timestamped Transcription & Speaker Diarization",
            "70× faster batched Whisper ASR with Wav2Vec2 word alignment, speaker labels, and SRT/JSON subtitle export.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                audio_in = gr.Audio(label="Audio / Video File (or Record Microphone)", type="filepath")
                with gr.Row():
                    model_dd = gr.Dropdown(["tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo"], value="small", label="Whisper Model")
                    comp_dd = gr.Dropdown(["float16", "int8", "float32"], value="float16" if is_cuda else "int8", label="Compute Precision")
                with gr.Row():
                    lang_dd = gr.Dropdown(["Auto-Detect", "en", "fr", "de", "es", "it", "pt", "ja", "ko", "zh", "ru", "ar"], value="Auto-Detect", label="Language")
                    batch_sl = gr.Slider(1, 32, value=8 if is_cuda else 2, step=1, label="Batch Size")
                with gr.Row():
                    align_cb = gr.Checkbox(value=True, label="Word-Level Alignment")
                    diar_cb = gr.Checkbox(value=False, label="Speaker Diarization (needs HF_TOKEN)")
                btn = gr.Button("✦ Transcribe & Align", variant="primary", size="lg")
            with gr.Column(scale=6):
                status_md = gr.Markdown("")
                ts_out = gr.Textbox(label="Timestamped Transcript", lines=12)
                plain_out = gr.Textbox(label="Plain Text", lines=6)
                files_out = gr.File(label="Download SRT & Word-Aligned JSON")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(transcribe, [audio_in, model_dd, comp_dd, lang_dd, batch_sl, align_cb, diar_cb], [ts_out, plain_out, files_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 6. UVR / Audio Separator (RoFormer · MDX-Net · Demucs) Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_separator_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from audio_separator.separator import Separator

    logger = StudioLogger("UVR Audio Separator Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def separate_ui(audio_path: str | None, model_name: str, fmt: str, single_stem: str, norm_thresh: float, amp_thresh: float):
        if not audio_path:
            return None, None, None, "Upload an audio file first.", logger.text()
        try:
            t0 = time.perf_counter()
            logger.step(f"Loading {model_name} (format={fmt}, single_stem={single_stem})...")
            sep = Separator(
                output_dir=str(out_dir),
                output_format=fmt,
                normalization_threshold=float(norm_thresh),
                amplification_threshold=float(amp_thresh),
                output_single_stem=None if single_stem == "All Stems" else single_stem,
            )
            sep.load_model(model_filename=model_name)
            logger.step(f"Separating {Path(audio_path).name}...")
            raw_outs = sep.separate(audio_path)
            paths = [str((out_dir / p) if not Path(p).is_absolute() else Path(p)) for p in raw_outs]
            elapsed = time.perf_counter() - t0
            logger.ok(f"Separated {len(paths)} stem(s) in {elapsed:.1f}s")
            s1 = paths[0] if len(paths) >= 1 else None
            s2 = paths[1] if len(paths) >= 2 else None
            return s1, s2, paths, f"**✓ Separated {len(paths)} stem(s) in {elapsed:.1f}s**", logger.text()
        except Exception as exc:
            logger.error(f"Audio Separator failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · UVR Audio Separator Studio") as demo:
        render_studio_header(
            "UVR Audio Separator Studio (RoFormer · MDX-Net · Demucs · De-Reverb)",
            "Studio-grade vocal isolation, karaoke instrumental extraction, de-echo, and de-reverb with playable stems.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                audio_in = gr.Audio(label="Input Audio Track", type="filepath")
                model_dd = gr.Dropdown(
                    [
                        "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
                        "UVR-MDX-NET-Inst_HQ_3.onnx",
                        "UVR_MDXNET_KARA_2.onnx",
                        "htdemucs_ft.yaml",
                        "UVR-DeEcho-DeReverb.pth",
                    ],
                    value="UVR-MDX-NET-Inst_HQ_3.onnx",
                    allow_custom_value=True,
                    label="Separation Model",
                )
                with gr.Row():
                    fmt_dd = gr.Dropdown(["WAV", "FLAC", "MP3"], value="WAV", label="Output Format")
                    stem_dd = gr.Dropdown(["All Stems", "Vocals", "Instrumental"], value="All Stems", label="Stem Selection")
                with gr.Row():
                    norm_sl = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Normalization Threshold")
                    amp_sl = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Amplification Threshold")
                btn = gr.Button("♫ Separate Stems", variant="primary", size="lg")
            with gr.Column(scale=6):
                status_md = gr.Markdown("")
                stem1 = gr.Audio(label="Stem 1 (e.g. Vocals / Primary)", type="filepath")
                stem2 = gr.Audio(label="Stem 2 (e.g. Instrumental / Secondary)", type="filepath")
                files_out = gr.File(label="All Separated Stem Files")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(separate_ui, [audio_in, model_dd, fmt_dd, stem_dd, norm_sl, amp_sl], [stem1, stem2, files_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 7. DeepFilterNet3 Speech Denoiser Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_deepfilternet_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from df.enhance import enhance, init_df, load_audio, save_audio

    logger = StudioLogger("DeepFilterNet3 Speech Denoiser")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def denoise(audio_path: str | None, atten_lim_db: float, post_filter: bool):
        if not audio_path:
            return None, None, "Upload or record noisy speech first.", logger.text()
        try:
            t0 = time.perf_counter()
            key = f"pf_{post_filter}"
            if key not in holder:
                logger.step(f"Initializing DeepFilterNet3 (post_filter={post_filter})...")
                holder[key] = init_df(post_filter=bool(post_filter))
                logger.ok("DeepFilterNet3 ready.")
            model, df_state, _ = holder[key]
            logger.step(f"Denoising {Path(audio_path).name} (atten_lim={atten_lim_db:.0f} dB)...")
            audio, _ = load_audio(audio_path, sr=df_state.sr())
            lim = None if float(atten_lim_db) >= 99.0 else float(atten_lim_db)
            enhanced = enhance(model, df_state, audio, atten_lim_db=lim)
            out_wav = out_dir / f"{Path(audio_path).stem}-denoised-{_stamp()}.wav"
            save_audio(str(out_wav), enhanced, df_state.sr())
            elapsed = time.perf_counter() - t0
            logger.ok(f"Denoised in {elapsed:.2f}s -> {out_wav.name}")
            return str(out_wav), str(out_wav), f"**✓ Cleaned in {elapsed:.2f}s** (`{out_wav.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"DeepFilterNet3 failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · DeepFilterNet3 Speech Denoiser") as demo:
        render_studio_header(
            "DeepFilterNet3 Real-Time 48kHz Speech Denoiser",
            "Remove fan noise, keyboard clicks, street traffic, and room hiss from podcasts & voice recordings.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                audio_in = gr.Audio(label="Noisy Speech Input (Upload or Record)", type="filepath")
                atten_sl = gr.Slider(6, 100, value=100, step=2, label="Attenuation Limit (dB — 100 = Max Noise Removal)")
                pf_cb = gr.Checkbox(value=False, label="Extra Post-Filter (Stronger suppression for heavy noise)")
                btn = gr.Button("✦ Denoise Audio", variant="primary", size="lg")
            with gr.Column(scale=6):
                audio_out = gr.Audio(label="Cleaned 48kHz Speech", type="filepath")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download Cleaned WAV")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(denoise, [audio_in, atten_sl, pf_cb], [audio_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# CLI Fallback Implementations
# ═══════════════════════════════════════════════════════════════════════════════

def _run_musicgen(args: argparse.Namespace) -> None:
    import scipy.io.wavfile as wavfile
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    device = "cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
    model_id = args.model or "facebook/musicgen-small"
    print(f"Loading {model_id} on {device.upper()}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    model = MusicgenForConditionalGeneration.from_pretrained(model_id).to(device)
    inputs = processor(text=[args.prompt], padding=True, return_tensors="pt").to(device)
    max_new_tokens = max(50, int(args.duration * 50))
    print(f"Composing ~{args.duration:.0f}s audio track...", flush=True)
    with torch.inference_mode():
        audio_values = model.generate(**inputs, max_new_tokens=max_new_tokens)
    sr = model.config.audio_encoder.sampling_rate
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / f"musicgen-{_stamp()}.wav"
    wavfile.write(str(out_wav), rate=sr, data=audio_values[0, 0].cpu().numpy())
    print(f"Saved music -> {out_wav}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_wav}", flush=True)


def _run_bark(args: argparse.Namespace) -> None:
    import numpy as np
    import scipy.io.wavfile as wavfile
    import torch
    from transformers import AutoProcessor, BarkModel

    device = "cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
    model_id = args.model or "suno/bark-small"
    print(f"Loading {model_id} on {device.upper()}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    model = BarkModel.from_pretrained(model_id).to(device)
    inputs = processor(args.prompt, voice_preset=args.voice or "v2/en_speaker_6")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    print("Synthesizing expressive Bark audio...", flush=True)
    with torch.inference_mode():
        audio_arr = model.generate(**inputs).cpu().float().numpy().squeeze()
    sr = model.generation_config.sample_rate
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / f"bark-{_stamp()}.wav"
    wavfile.write(str(out_wav), rate=sr, data=(audio_arr * 32767.0).clip(-32768, 32767).astype(np.int16))
    print(f"Saved Bark audio -> {out_wav}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_wav}", flush=True)


def _run_piper(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / f"piper-{_stamp()}.wav"
    voice = args.voice or "en_US-lessac-medium"
    models_dir = Path(args.models_dir) / "piper-tts"
    models_dir.mkdir(parents=True, exist_ok=True)
    onnx_file = models_dir / f"{voice}.onnx"
    if not onnx_file.exists():
        print(f"Downloading Piper voice '{voice}'...", flush=True)
        subprocess.run([sys.executable, "-m", "piper.download_voices", "--download-dir", str(models_dir), voice], check=True)
    print(f"Synthesizing speech with Piper ({voice})...", flush=True)
    subprocess.run([sys.executable, "-m", "piper", "--model", str(onnx_file), "--output_file", str(out_wav)], input=args.prompt, text=True, check=True)
    print(f"Saved Piper audio -> {out_wav}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_wav}", flush=True)


def _run_chatterbox(args: argparse.Namespace) -> None:
    import torch
    import torchaudio as ta
    from chatterbox.tts import ChatterboxTTS

    device = "cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
    print(f"Loading Chatterbox TTS on {device.upper()}...", flush=True)
    model = ChatterboxTTS.from_pretrained(device=device)
    kwargs: dict[str, Any] = {"exaggeration": args.exaggeration, "cfg_weight": args.cfg_weight}
    if args.reference_audio and Path(args.reference_audio).exists():
        kwargs["audio_prompt_path"] = args.reference_audio
    wav = model.generate(args.prompt, **kwargs)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / f"chatterbox-{_stamp()}.wav"
    ta.save(str(out_wav), wav, model.sr)
    print(f"Saved Chatterbox audio -> {out_wav}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_wav}", flush=True)


def _run_whisperx(args: argparse.Namespace) -> None:
    import torch
    import whisperx

    device = "cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    model_name = args.model or "small"
    print(f"Loading WhisperX '{model_name}' on {device.upper()} ({compute_type})...", flush=True)
    model = whisperx.load_model(model_name, device, compute_type=compute_type)
    audio = whisperx.load_audio(args.input)
    result = model.transcribe(audio, batch_size=8 if device == "cuda" else 2)
    lang = result.get("language", "en")
    try:
        align_model, meta = whisperx.load_align_model(language_code=lang, device=device)
        result = whisperx.align(result["segments"], align_model, meta, audio, device)
    except Exception as exc:
        print(f"Word alignment skipped ({exc})", flush=True)
    lines = [f"[{s.get('start', 0):6.2f}s -> {s.get('end', 0):6.2f}s] {s.get('text', '').strip()}" for s in result.get("segments", [])]
    transcript = "\n".join(lines)
    print("\n" + transcript + "\n", flush=True)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_txt = out_dir / f"{Path(args.input).stem}-whisperx-{_stamp()}.txt"
    out_txt.write_text(transcript + "\n", encoding="utf-8")
    print(f"LOCALSPACE_OUTPUT:{out_txt}", flush=True)


def _run_audio_separator(args: argparse.Namespace) -> None:
    from audio_separator.separator import Separator

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = args.model or "UVR-MDX-NET-Inst_HQ_3.onnx"
    print(f"Separating stems with {model_name}...", flush=True)
    sep = Separator(output_dir=str(out_dir), output_format="WAV")
    sep.load_model(model_filename=model_name)
    for item in sep.separate(args.input):
        p = Path(item) if Path(item).is_absolute() else (out_dir / item)
        print(f"Saved stem -> {p}", flush=True)
        print(f"LOCALSPACE_OUTPUT:{p}", flush=True)


def _run_deepfilternet(args: argparse.Namespace) -> None:
    from df.enhance import enhance, init_df, load_audio, save_audio

    print("Loading DeepFilterNet3 speech denoiser...", flush=True)
    model, df_state, _ = init_df()
    audio, _ = load_audio(args.input, sr=df_state.sr())
    enhanced = enhance(model, df_state, audio)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / f"{Path(args.input).stem}-denoised-{_stamp()}.wav"
    save_audio(str(out_wav), enhanced, df_state.sr())
    print(f"Saved denoised audio -> {out_wav}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_wav}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Audio & Speech Studios Runner")
    p.add_argument(
        "--task",
        required=True,
        choices=["musicgen", "bark", "piper", "chatterbox", "whisperx", "separator", "deepfilternet"],
    )
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7875)
    p.add_argument("--input", default="")
    p.add_argument("--prompt", default="Warm lo-fi chillhop beat with mellow electric piano and vinyl crackle")
    p.add_argument("--model", default="")
    p.add_argument("--voice", default="")
    p.add_argument("--reference-audio", default="")
    p.add_argument("--duration", type=float, default=8.0)
    p.add_argument("--exaggeration", type=float, default=0.5)
    p.add_argument("--cfg-weight", type=float, default=0.5)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--models-dir", default=".")
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()

    if args.webui:
        webui_dispatch = {
            "bark": _launch_bark_webui,
            "musicgen": _launch_musicgen_webui,
            "chatterbox": _launch_chatterbox_webui,
            "piper": _launch_piper_webui,
            "whisperx": _launch_whisperx_webui,
            "separator": _launch_separator_webui,
            "deepfilternet": _launch_deepfilternet_webui,
        }
        raise SystemExit(webui_dispatch[args.task](args))

    cli_dispatch = {
        "musicgen": _run_musicgen,
        "bark": _run_bark,
        "piper": _run_piper,
        "chatterbox": _run_chatterbox,
        "whisperx": _run_whisperx,
        "separator": _run_audio_separator,
        "deepfilternet": _run_deepfilternet,
    }
    cli_dispatch[args.task](args)


if __name__ == "__main__":
    main()
