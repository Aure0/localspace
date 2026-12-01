#!/usr/bin/env python3
"""LocalSpace Music, Foley SFX, Audio Restoration & MIDI Studios.

Covers 7 creator-grade Audio Studios tuned for 8 GB VRAM + 32 GB RAM:
  - stable_audio : Stable Audio Open 1.0 / Small (47s 44.1 kHz stereo music & soundscapes)
  - audioldm2    : AudioLDM 2 Text-to-SFX & Music (ungated cvssp/audioldm2 family)
  - tangoflux    : TangoFlux Ultra-Fast 44.1 kHz Rectified-Flow Stereo SFX (ungated)
  - basic_pitch  : Spotify Basic Pitch Audio-to-MIDI with Piano-Roll PNG & Synth Preview
  - audiosr      : AudioSR 48 kHz Super-Resolution with Before/After Spectrogram comparison
  - voicefixer   : VoiceFixer 44.1 kHz Speech Restoration (3 modes + Spectrogram comparison)
  - clap_tagger  : LAION CLAP Zero-Shot Audio/Music/Mood Tagger with Confidence Bars & JSON
"""

from __future__ import annotations

import argparse
import gc
import json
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


def _clear_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _ensure_wav_path(src_path: str, work_dir: Path) -> Path:
    """Convert non-WAV audio (MP3/M4A/FLAC/OGG) to clean WAV via ffmpeg if needed."""
    p = Path(src_path)
    if p.suffix.lower() == ".wav":
        return p
    out = work_dir / f"{p.stem}-conv-{_stamp()}.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(p), str(out)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out


def _render_spectrogram_compare(before_path: str, after_path: str, title_left: str = "Input", title_right: str = "Restored") -> Any:
    """Render a sleek Tokyo Night side-by-side log-frequency spectrogram comparison PIL image."""
    import io

    import librosa
    import librosa.display
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    y1, sr1 = librosa.load(before_path, sr=None, mono=True)
    y2, sr2 = librosa.load(after_path, sr=None, mono=True)
    sr_ref = max(int(sr1), int(sr2))
    if sr1 != sr_ref:
        y1 = librosa.resample(y1, orig_sr=sr1, target_sr=sr_ref)
    if sr2 != sr_ref:
        y2 = librosa.resample(y2, orig_sr=sr2, target_sr=sr_ref)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=130, facecolor="#13151f")
    for ax, y, ttl in zip(axes, (y1, y2), (f"{title_left} ({sr1 // 1000} kHz)", f"{title_right} ({sr2 // 1000} kHz)"), strict=False):
        s_db = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024)), ref=np.max)
        ax.set_facecolor("#0f111a")
        librosa.display.specshow(s_db, sr=sr_ref, x_axis="time", y_axis="hz", ax=ax, cmap="magma")
        ax.set_title(ttl, color="#c8d3f5", fontsize=11, pad=6)
        ax.tick_params(colors="#9aa5ce", labelsize=8)
        ax.xaxis.label.set_color("#9aa5ce")
        ax.yaxis.label.set_color("#9aa5ce")
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="#13151f")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Stable Audio Open 1.0 Studio (47s 44.1 kHz Stereo Music & Soundscapes)
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_stable_audio(args: argparse.Namespace) -> int:
    import gradio as gr
    import soundfile as sf
    import torch
    from diffusers import StableAudioPipeline

    logger = StudioLogger("Stable Audio Open Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Any] = {}

    def generate(prompt: str, neg: str, model_id: str, duration: float, steps: int, cfg: float, seed: int):
        if not prompt.strip():
            return None, None, "Enter an audio/music prompt.", logger.text()
        try:
            t0 = time.perf_counter()
            if model_id not in cache:
                cache.clear()
                _clear_cuda()
                logger.step(f"Loading {model_id} on {device.upper()} ({dtype})...")
                pipe = StableAudioPipeline.from_pretrained(model_id, torch_dtype=dtype)
                if device == "cuda":
                    try:
                        pipe.enable_model_cpu_offload()
                    except Exception:
                        pipe.to("cuda")
                else:
                    pipe.to("cpu")
                cache[model_id] = pipe
                logger.ok(f"Loaded {model_id}")
            pipe = cache[model_id]
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            gen = torch.Generator(device="cpu").manual_seed(used_seed)
            logger.step(f"Synthesizing {duration:.1f}s stereo 44.1 kHz audio ({steps} steps, cfg={cfg}, seed={used_seed})...")
            audio = pipe(
                prompt.strip(),
                negative_prompt=neg.strip() or None,
                num_inference_steps=int(steps),
                audio_end_in_s=float(duration),
                guidance_scale=float(cfg),
                num_waveforms_per_prompt=1,
                generator=gen,
            ).audios[0]
            wav_np = audio.T.detach().float().cpu().numpy()
            sr = int(pipe.vae.sampling_rate)
            out_wav = out_dir / f"stable-audio-{_stamp()}.wav"
            sf.write(str(out_wav), wav_np, sr)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated {duration:.1f}s stereo WAV in {elapsed:.1f}s -> {out_wav.name}")
            return str(out_wav), str(out_wav), f"**✓ {duration:.1f}s Stereo @ {sr} Hz in {elapsed:.1f}s · Seed `{used_seed}`**", logger.text()
        except Exception as exc:
            hint = ""
            if "401" in str(exc) or "gated" in str(exc).lower():
                hint = " — Tip: Accept Stability AI's license on HuggingFace and paste your HF Token in LocalSpace Tab 5 (Settings)."
            logger.error(f"Stable Audio failed: {exc}{hint}", exc)
            return None, None, f"**✖ Error:** `{exc}`{hint}", logger.text()

    with make_blocks("LocalSpace · Stable Audio Open 1.0 Studio") as demo:
        render_studio_header(
            "Stability AI — Stable Audio Open 1.0 Stereo Studio",
            "Generate up to 47 seconds of crisp 44.1 kHz stereo music loops, cinematic soundscapes, drum beats, and sound effects on 8 GB GPUs.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["44.1 kHz Stereo · Up to 47s", "Requires Free HF Token"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                p_tb = gr.Textbox(
                    label="Audio / Music Prompt",
                    lines=3,
                    value="122 BPM warm analog synthwave arpeggio with punchy retro drum machine and lush stereo chorus pad, studio master",
                )
                n_tb = gr.Textbox(label="Negative Prompt", value="low quality, muffled, distortion, clipping, noise")
                mdl_dd = gr.Dropdown(
                    ["stabilityai/stable-audio-open-1.0", "stabilityai/stable-audio-open-small"],
                    value="stabilityai/stable-audio-open-1.0",
                    label="Checkpoint (accept license on HF + set Token in Tab 5)",
                )
                with gr.Row():
                    dur_sl = gr.Slider(2.0, 47.0, value=15.0, step=1.0, label="Duration (seconds)")
                    st_sl = gr.Slider(10, 200, value=100, step=10, label="Inference Steps")
                with gr.Row():
                    cfg_sl = gr.Slider(1.0, 15.0, value=7.0, step=0.5, label="Guidance Scale (CFG)")
                    sd_num = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                btn = gr.Button("🎵 Generate 44.1 kHz Stereo Audio", variant="primary", size="lg")
            with gr.Column(scale=6):
                aud_out = gr.Audio(label="Generated 44.1 kHz Stereo Output", type="filepath")
                status_md = gr.Markdown("Tip: For ungated zero-token SFX generation, also try **TangoFlux** or **AudioLDM 2**!")
                file_out = gr.File(label="Download WAV")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(generate, [p_tb, n_tb, mdl_dd, dur_sl, st_sl, cfg_sl, sd_num], [aud_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 2. AudioLDM 2 Text-to-SFX & Music Studio (Ungated)
# ═══════════════════════════════════════════════════════════════════════════════

_AUDIOLDM2_MODELS = {
    "AudioLDM 2 General (SFX, Foley & Speech)": "cvssp/audioldm2",
    "AudioLDM 2 Music (Dedicated Music Model)": "cvssp/audioldm2-music",
    "AudioLDM 2 Large (Highest Fidelity)": "cvssp/audioldm2-large",
}


def _launch_audioldm2(args: argparse.Namespace) -> int:
    import gradio as gr
    import soundfile as sf
    import torch
    from diffusers import AudioLDM2Pipeline

    logger = StudioLogger("AudioLDM 2 Text-to-SFX & Music")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Any] = {}

    def generate(prompt: str, neg: str, model_label: str, duration: float, steps: int, cfg: float, seed: int):
        if not prompt.strip():
            return None, None, "Enter a sound effect or music prompt.", logger.text()
        try:
            t0 = time.perf_counter()
            model_id = _AUDIOLDM2_MODELS[model_label]
            if model_id not in cache:
                cache.clear()
                _clear_cuda()
                logger.step(f"Loading {model_id} on {device.upper()} ({dtype})...")
                pipe = AudioLDM2Pipeline.from_pretrained(model_id, torch_dtype=dtype)
                if device == "cuda":
                    try:
                        pipe.enable_model_cpu_offload()
                    except Exception:
                        pipe.to("cuda")
                else:
                    pipe.to("cpu")
                cache[model_id] = pipe
                logger.ok(f"Loaded {model_id}")
            pipe = cache[model_id]
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            gen = torch.Generator(device="cpu").manual_seed(used_seed)
            logger.step(f"Generating {duration:.1f}s audio with {model_id.split('/')[-1]} ({steps} steps, seed={used_seed})...")
            audio = pipe(
                prompt.strip(),
                negative_prompt=neg.strip() or None,
                num_inference_steps=int(steps),
                audio_length_in_s=float(duration),
                guidance_scale=float(cfg),
                generator=gen,
            ).audios[0]
            out_wav = out_dir / f"audioldm2-{_stamp()}.wav"
            sf.write(str(out_wav), audio, 16000)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated {duration:.1f}s WAV in {elapsed:.1f}s -> {out_wav.name}")
            return str(out_wav), str(out_wav), f"**✓ {duration:.1f}s in {elapsed:.1f}s · Seed `{used_seed}`**", logger.text()
        except Exception as exc:
            logger.error(f"AudioLDM 2 failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · AudioLDM 2 SFX & Music Studio") as demo:
        render_studio_header(
            "AudioLDM 2 — Text-to-SFX, Foley & Music Diffusion Studio",
            "Versatile ungated audio diffusion supporting sound effects, foley, ambience, and full musical clips across 3 official CVSSP checkpoints.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["100% Ungated", "FP16 + Model Offload"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                p_tb = gr.Textbox(
                    label="Sound / Music Prompt",
                    lines=3,
                    value="Heavy rain falling on a wooden cabin roof with distant rolling thunder and a cozy crackling fireplace",
                )
                n_tb = gr.Textbox(label="Negative Prompt", value="low quality, harsh noise, distortion")
                mdl_dd = gr.Dropdown(list(_AUDIOLDM2_MODELS.keys()), value=list(_AUDIOLDM2_MODELS.keys())[0], label="AudioLDM 2 Model")
                with gr.Row():
                    dur_sl = gr.Slider(2.5, 15.0, value=8.0, step=0.5, label="Duration (seconds)")
                    st_sl = gr.Slider(20, 200, value=100, step=10, label="Inference Steps")
                with gr.Row():
                    cfg_sl = gr.Slider(1.0, 10.0, value=3.5, step=0.5, label="Guidance Scale")
                    sd_num = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                btn = gr.Button("🔊 Generate Sound / Music", variant="primary", size="lg")
            with gr.Column(scale=6):
                aud_out = gr.Audio(label="Generated Audio", type="filepath")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download WAV")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(generate, [p_tb, n_tb, mdl_dd, dur_sl, st_sl, cfg_sl, sd_num], [aud_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 3. TangoFlux Ultra-Fast 44.1 kHz Stereo SFX Studio (Ungated!)
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_tangoflux(args: argparse.Namespace) -> int:
    import gradio as gr
    import soundfile as sf
    import torch

    logger = StudioLogger("TangoFlux Ultra-Fast 44.1kHz SFX")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.repo_dir:
        rpath = str(Path(args.repo_dir).expanduser().resolve())
        if rpath not in sys.path:
            sys.path.insert(0, rpath)
    holder: dict[str, Any] = {}

    def generate(prompt: str, duration: float, steps: int, guidance: float, seed: int):
        if not prompt.strip():
            return None, None, "Enter a sound effect description.", logger.text()
        try:
            t0 = time.perf_counter()
            if "model" not in holder:
                from tangoflux import TangoFluxInference  # type: ignore[import-not-found]

                logger.step(f"Loading declare-lab/TangoFlux (44.1 kHz stereo Flow-Matching) on {device.upper()}...")
                holder["model"] = TangoFluxInference(name="declare-lab/TangoFlux", device=device)
                logger.ok("TangoFlux ready.")
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            torch.manual_seed(used_seed)
            logger.step(f"Generating {duration:.1f}s 44.1 kHz SFX ({steps} steps, cfg={guidance}, seed={used_seed})...")
            wave = holder["model"].generate(prompt.strip(), steps=int(steps), duration=float(duration), guidance_scale=float(guidance))
            wav_np = wave.T.detach().float().cpu().numpy() if wave.ndim == 2 else wave.detach().float().cpu().numpy()
            out_wav = out_dir / f"tangoflux-{_stamp()}.wav"
            sf.write(str(out_wav), wav_np, 44100)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated {duration:.1f}s stereo SFX in {elapsed:.1f}s -> {out_wav.name}")
            return str(out_wav), str(out_wav), f"**✓ {duration:.1f}s @ 44.1 kHz Stereo in {elapsed:.1f}s · Seed `{used_seed}`**", logger.text()
        except Exception as exc:
            logger.error(f"TangoFlux failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · TangoFlux 44.1 kHz Stereo SFX Studio") as demo:
        render_studio_header(
            "TangoFlux — Ultra-Fast 44.1 kHz Rectified-Flow Sound Effects Studio",
            "Generate crisp, studio-grade 44.1 kHz stereo foley, game audio, sci-fi effects, and soundscapes up to 30 seconds in ~3 seconds — 100% ungated.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["44.1 kHz Stereo", "Ungated · ~3s Generation"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                p_tb = gr.Textbox(
                    label="Sound Effect Prompt",
                    lines=3,
                    value="Sci-fi laser sword igniting with a deep plasma hum, followed by two crisp metallic energy swings",
                )
                with gr.Row():
                    dur_sl = gr.Slider(1.0, 30.0, value=10.0, step=1.0, label="Duration (seconds)")
                    st_sl = gr.Slider(10, 100, value=50, step=5, label="Flow Steps")
                with gr.Row():
                    cfg_sl = gr.Slider(1.0, 10.0, value=4.5, step=0.5, label="Guidance Scale")
                    sd_num = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                btn = gr.Button("⚡ Generate 44.1 kHz SFX", variant="primary", size="lg")
            with gr.Column(scale=6):
                aud_out = gr.Audio(label="Generated 44.1 kHz Stereo SFX", type="filepath")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download WAV")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(generate, [p_tb, dur_sl, st_sl, cfg_sl, sd_num], [aud_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Spotify Basic Pitch Audio-to-MIDI Studio (with Piano-Roll & Synth Preview!)
# ═══════════════════════════════════════════════════════════════════════════════

def _render_pianoroll_pil(midi_data: Any) -> Any:
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=130, facecolor="#13151f")
    ax.set_facecolor("#0f111a")
    all_notes = [n for inst in midi_data.instruments for n in inst.notes]
    if all_notes:
        pitches = [n.pitch for n in all_notes]
        for n in all_notes:
            ax.barh(n.pitch, max(0.02, n.end - n.start), left=n.start, height=0.8, color="#7aa2f7", alpha=0.88, edgecolor="#c8d3f5", linewidth=0.3)
        ax.set_ylim(max(0, min(pitches) - 3), min(127, max(pitches) + 3))
    ax.set_xlabel("Time (seconds)", color="#9aa5ce")
    ax.set_ylabel("MIDI Pitch", color="#9aa5ce")
    ax.set_title(f"Transcribed Piano Roll ({len(all_notes)} notes)", color="#c8d3f5", fontsize=11)
    ax.tick_params(colors="#9aa5ce", labelsize=8)
    ax.grid(color="#292e45", linestyle="--", linewidth=0.5, alpha=0.6)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="#13151f")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _launch_basic_pitch(args: argparse.Namespace) -> int:
    import gradio as gr
    import soundfile as sf
    from basic_pitch import ICASSP_2022_MODEL_PATH  # type: ignore[import-not-found]
    from basic_pitch.inference import predict  # type: ignore[import-not-found]

    logger = StudioLogger("Spotify Basic Pitch Audio-to-MIDI")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("cpu")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def transcribe_midi(audio_path: str | None, onset_t: float, frame_t: float, min_note_ms: float, min_hz: float, max_hz: float, pitch_bends: bool, tempo: float):
        if not audio_path:
            return None, None, None, "Upload an audio track (piano, guitar, vocals, synth) first.", logger.text()
        try:
            t0 = time.perf_counter()
            src = Path(audio_path)
            logger.step(f"Transcribing {src.name} to polyphonic MIDI (onset={onset_t:.2f}, frame={frame_t:.2f})...")
            _, midi_data, note_events = predict(
                str(src),
                ICASSP_2022_MODEL_PATH,
                onset_threshold=float(onset_t),
                frame_threshold=float(frame_t),
                minimum_note_length=float(min_note_ms),
                minimum_frequency=float(min_hz) if float(min_hz) > 0 else None,
                maximum_frequency=float(max_hz) if float(max_hz) > 0 else None,
                multiple_pitch_bends=bool(pitch_bends),
                midi_tempo=float(tempo),
            )
            out_mid = out_dir / f"{src.stem}-basic-pitch-{_stamp()}.mid"
            midi_data.write(str(out_mid))
            roll_pil = _render_pianoroll_pil(midi_data)

            # Synthesize instant playable audio preview of the transcribed MIDI
            synth_wav = out_dir / f"{src.stem}-midi-preview-{_stamp()}.wav"
            try:
                wave = midi_data.synthesize(fs=22050)
                if len(wave) > 0:
                    peak = max(1e-5, float(abs(wave).max()))
                    sf.write(str(synth_wav), (wave / peak * 0.85).astype("float32"), 22050)
                else:
                    synth_wav = None
            except Exception as exc:
                logger.warn(f"MIDI synth preview skipped: {exc}")
                synth_wav = None

            elapsed = time.perf_counter() - t0
            logger.ok(f"Transcribed {len(note_events)} notes in {elapsed:.2f}s -> {out_mid.name}")
            return roll_pil, str(synth_wav) if synth_wav else None, str(out_mid), f"**✓ {len(note_events)} polyphonic notes transcribed in {elapsed:.2f}s** (`{out_mid.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"Basic Pitch failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Spotify Basic Pitch Audio-to-MIDI") as demo:
        render_studio_header(
            "Spotify Basic Pitch — Polyphonic Audio-to-MIDI Transcription Studio",
            "Convert piano, guitar, vocals, or full stems into editable .mid MIDI files with pitch-bend support, visual piano-roll preview, and instant synth playback.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["ONNX CPU Fast", "Polyphonic + Pitch Bends"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                aud_in = gr.Audio(type="filepath", label="Input Instrument / Vocal Audio")
                with gr.Row():
                    on_sl = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Note Onset Threshold")
                    fr_sl = gr.Slider(0.1, 0.9, value=0.3, step=0.05, label="Frame Confidence Threshold")
                with gr.Row():
                    ml_sl = gr.Slider(20, 400, value=127, step=10, label="Min Note Length (ms)")
                    bpm_sl = gr.Slider(40, 220, value=120, step=1, label="MIDI Tempo (BPM)")
                with gr.Row():
                    min_hz = gr.Number(value=32, label="Min Freq (Hz, 0=Off)")
                    max_hz = gr.Number(value=3000, label="Max Freq (Hz, 0=Off)")
                pb_cb = gr.Checkbox(value=True, label="Include Expressive Pitch Bends")
                btn = gr.Button("🎹 Transcribe Audio to MIDI", variant="primary", size="lg")
            with gr.Column(scale=6):
                roll_out = gr.Image(type="pil", label="Transcribed Piano Roll", height=300)
                synth_out = gr.Audio(label="Instant MIDI Synth Preview", type="filepath")
                status_md = gr.Markdown("Upload any melodic audio clip to extract MIDI notes.")
                mid_out = gr.File(label="Download .mid MIDI File")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(transcribe_midi, [aud_in, on_sl, fr_sl, ml_sl, min_hz, max_hz, pb_cb, bpm_sl], [roll_out, synth_out, mid_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 5. AudioSR 48 kHz Audio Super-Resolution Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_audiosr(args: argparse.Namespace) -> int:
    import audiosr  # type: ignore[import-not-found]
    import gradio as gr
    import numpy as np
    import soundfile as sf

    logger = StudioLogger("AudioSR 48kHz Super-Resolution")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Any] = {}

    def upscale(audio_path: str | None, model_name: str, steps: int, guidance: float, seed: int):
        if not audio_path:
            return None, None, None, "Upload a low-bitrate or muffled audio file first.", logger.text()
        try:
            t0 = time.perf_counter()
            if model_name not in cache:
                cache.clear()
                _clear_cuda()
                logger.step(f"Loading AudioSR ({model_name}) on {device.upper()} (downloads checkpoint on first run)...")
                cache[model_name] = audiosr.build_model(model_name=model_name, device=device)
                logger.ok(f"AudioSR ({model_name}) ready.")
            wav_in = _ensure_wav_path(audio_path, out_dir)
            used_seed = int(seed) if int(seed) >= 0 else 42
            logger.step(f"Upscaling {wav_in.name} to 48 kHz Hi-Fi ({model_name}, steps={steps}, cfg={guidance})...")
            wave = audiosr.super_resolution(
                cache[model_name],
                str(wav_in),
                seed=used_seed,
                guidance_scale=float(guidance),
                ddim_steps=int(steps),
            )
            arr = np.squeeze(wave).astype(np.float32)
            out_wav = out_dir / f"{Path(audio_path).stem}-audiosr-48k-{_stamp()}.wav"
            sf.write(str(out_wav), arr, 48000)
            spec = _render_spectrogram_compare(str(wav_in), str(out_wav), "Original Input", "AudioSR 48 kHz")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Upscaled to 48 kHz in {elapsed:.1f}s -> {out_wav.name}")
            return str(out_wav), spec, str(out_wav), f"**✓ Restored to 48 kHz Hi-Fi in {elapsed:.1f}s** (`{out_wav.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"AudioSR failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · AudioSR 48 kHz Super-Resolution") as demo:
        render_studio_header(
            "AudioSR — 48 kHz Neural Audio Super-Resolution Studio",
            "Restore missing high frequencies in muffled 8–16 kHz speech, vintage recordings, AI-generated music, and compressed MP3s up to crisp 48 kHz Hi-Fi.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["48 kHz Bandwidth Extension", "Live Spectrogram Proof"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                aud_in = gr.Audio(type="filepath", label="Input Low-Res / Muffled Audio")
                mdl_rd = gr.Radio(["basic", "speech"], value="basic", label="AudioSR Model ('basic' = Music/SFX/All, 'speech' = Voice)")
                with gr.Row():
                    st_sl = gr.Slider(20, 100, value=50, step=10, label="DDIM Diffusion Steps")
                    cfg_sl = gr.Slider(1.0, 7.0, value=3.5, step=0.5, label="Guidance Scale")
                    sd_num = gr.Number(value=42, precision=0, label="Seed")
                btn = gr.Button("✨ Upscale to 48 kHz Hi-Fi", variant="primary", size="lg")
            with gr.Column(scale=6):
                aud_out = gr.Audio(label="48 kHz Super-Resolved Audio", type="filepath")
                spec_out = gr.Image(type="pil", label="Before vs After Frequency Spectrogram", height=260)
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download 48 kHz WAV")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(upscale, [aud_in, mdl_rd, st_sl, cfg_sl, sd_num], [aud_out, spec_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 6. VoiceFixer Speech Restoration Studio (Denoise + Dereverb + Declips)
# ═══════════════════════════════════════════════════════════════════════════════

_VF_MODES = {
    "Mode 0 — Standard Balanced Restoration": 0,
    "Mode 1 — Deep Denoise & Dereverb (Pre-Filter)": 1,
    "Mode 2 — Severely Degraded / Historical Audio": 2,
}


def _launch_voicefixer(args: argparse.Namespace) -> int:
    import gradio as gr
    from voicefixer import VoiceFixer  # type: ignore[import-not-found]

    logger = StudioLogger("VoiceFixer Speech Restoration")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def restore(audio_path: str | None, mode_label: str):
        if not audio_path:
            return None, None, None, "Upload a noisy, clipped, or reverberant voice recording first.", logger.text()
        try:
            t0 = time.perf_counter()
            if "vf" not in holder:
                logger.step("Loading VoiceFixer 44.1 kHz neural speech restoration model...")
                holder["vf"] = VoiceFixer()
                logger.ok("VoiceFixer ready.")
            wav_in = _ensure_wav_path(audio_path, out_dir)
            out_wav = out_dir / f"{Path(audio_path).stem}-voicefixer-{_stamp()}.wav"
            mode_idx = _VF_MODES[mode_label]
            logger.step(f"Restoring {wav_in.name} (mode={mode_idx}, cuda={device == 'cuda'})...")
            holder["vf"].restore(input=str(wav_in), output=str(out_wav), cuda=(device == "cuda"), mode=mode_idx)
            spec = _render_spectrogram_compare(str(wav_in), str(out_wav), "Degraded Input", f"VoiceFixer Mode {mode_idx}")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Restored speech in {elapsed:.1f}s -> {out_wav.name}")
            return str(out_wav), spec, str(out_wav), f"**✓ Speech restored in {elapsed:.1f}s (44.1 kHz)** (`{out_wav.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"VoiceFixer failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · VoiceFixer Speech Restoration") as demo:
        render_studio_header(
            "VoiceFixer — All-in-One Speech Denoise, Dereverb & Declips Studio",
            "Repair clipped microphones, heavy room echo, telephone bandwidth, and historical recordings back to studio 44.1 kHz speech with spectrogram comparison.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["Denoise · Dereverb · Declip · 44.1 kHz"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                aud_in = gr.Audio(type="filepath", label="Input Degraded Voice Recording")
                mode_dd = gr.Dropdown(list(_VF_MODES.keys()), value=list(_VF_MODES.keys())[0], label="Restoration Strength Mode")
                btn = gr.Button("✦ Restore Speech", variant="primary", size="lg")
            with gr.Column(scale=6):
                aud_out = gr.Audio(label="Restored 44.1 kHz Speech", type="filepath")
                spec_out = gr.Image(type="pil", label="Before vs After Spectrogram", height=260)
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download Restored WAV")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(restore, [aud_in, mode_dd], [aud_out, spec_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 7. LAION CLAP Zero-Shot Audio & Music Tagger Studio
# ═══════════════════════════════════════════════════════════════════════════════

_CLAP_MODELS = {
    "LAION CLAP General (SFX, Environment & Speech)": "laion/larger_clap_general",
    "LAION CLAP Music & Speech (Instruments & Genres)": "laion/larger_clap_music_and_speech",
    "LAION CLAP Compact (Fast CPU)": "laion/clap-htsat-unfused",
}

_CLAP_PRESETS = {
    "Music Genres": "electronic synthwave, lo-fi hip hop, acoustic folk guitar, classical orchestra, heavy rock metal, jazz saxophone, ambient cinematic soundtrack, pop dance",
    "Instruments": "acoustic piano, electric guitar, acoustic guitar, drum kit beat, violin strings, brass trumpet, bass synthesizer, human singing vocals, flute",
    "Foley & Environment": "heavy rain storm, thunder clap, ocean waves, forest birds chirping, crackling fire, city street traffic, footsteps on gravel, dog barking, car engine, wind blowing",
    "Mood & Atmosphere": "happy uplifting joyful, melancholic sad emotional, tense suspenseful horror, calm peaceful relaxing, energetic epic heroic, dark mysterious cyberpunk",
}


def _launch_clap_tagger(args: argparse.Namespace) -> int:
    import gradio as gr
    import librosa
    import torch
    from transformers import ClapModel, ClapProcessor

    logger = StudioLogger("LAION CLAP Zero-Shot Audio Tagger")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, tuple[Any, Any]] = {}

    def classify(audio_path: str | None, labels_raw: str, model_label: str):
        if not audio_path:
            return {}, "", None, "Upload an audio clip first.", logger.text()
        tags = [t.strip() for t in labels_raw.replace("\n", ",").split(",") if t.strip()]
        if len(tags) < 2:
            return {}, "", None, "Enter at least 2 comma-separated candidate labels.", logger.text()
        try:
            t0 = time.perf_counter()
            model_id = _CLAP_MODELS[model_label]
            if model_id not in cache:
                cache.clear()
                _clear_cuda()
                logger.step(f"Loading {model_id} on {device.upper()}...")
                proc = ClapProcessor.from_pretrained(model_id)
                mdl = ClapModel.from_pretrained(model_id).to(device).eval()
                cache[model_id] = (proc, mdl)
                logger.ok(f"Loaded {model_id}")
            proc, mdl = cache[model_id]
            logger.step(f"Scoring {Path(audio_path).name} against {len(tags)} candidate labels...")
            y, _ = librosa.load(audio_path, sr=48000, mono=True)
            inputs = proc(text=tags, audios=[y], sampling_rate=48000, return_tensors="pt", padding=True).to(device)
            with torch.inference_mode():
                out = mdl(**inputs)
                probs = out.logits_per_audio.softmax(dim=-1)[0].detach().float().cpu().tolist()
            ranked = sorted(zip(tags, probs, strict=False), key=lambda x: x[1], reverse=True)
            label_dict = {k: round(float(v), 4) for k, v in ranked}
            out_json = out_dir / f"{Path(audio_path).stem}-clap-tags-{_stamp()}.json"
            out_json.write_text(json.dumps({"file": Path(audio_path).name, "model": model_id, "scores": label_dict}, indent=2), encoding="utf-8")
            elapsed = time.perf_counter() - t0
            top_k, top_v = ranked[0]
            logger.ok(f"Top match: '{top_k}' ({top_v:.1%}) in {elapsed:.2f}s -> {out_json.name}")
            return label_dict, json.dumps(label_dict, indent=2), str(out_json), f"**✓ Top Match: `{top_k}` ({top_v:.1%}) in {elapsed:.2f}s**", logger.text()
        except Exception as exc:
            logger.error(f"CLAP tagging failed: {exc}", exc)
            return {}, "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · LAION CLAP Zero-Shot Audio Tagger") as demo:
        render_studio_header(
            "LAION CLAP — Zero-Shot Audio, Music, Instrument & Mood Tagger",
            "Classify any sound effect, song, or field recording against ANY custom English labels you type — like CLIP for audio, blazing fast on GPU or CPU.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["Zero-Shot Any Labels", "48 kHz Audio Encoder"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                aud_in = gr.Audio(type="filepath", label="Input Audio / Music / SFX Clip")
                preset_dd = gr.Dropdown(list(_CLAP_PRESETS.keys()), value="Music Genres", label="1-Click Label Set Preset")
                lbl_tb = gr.Textbox(label="Candidate Labels (comma-separated)", lines=4, value=_CLAP_PRESETS["Music Genres"])
                mdl_dd = gr.Dropdown(list(_CLAP_MODELS.keys()), value=list(_CLAP_MODELS.keys())[0], label="CLAP Model")
                btn = gr.Button("🏷 Classify Audio", variant="primary", size="lg")
            with gr.Column(scale=6):
                lbl_out = gr.Label(label="Zero-Shot Confidence Scores", num_top_classes=10)
                status_md = gr.Markdown("")
                json_out = gr.Textbox(label="JSON Scores", lines=8)
                file_out = gr.File(label="Download JSON")
        log_box = render_live_log_panel(logger, out_dir)
        preset_dd.change(lambda k: _CLAP_PRESETS[k], [preset_dd], [lbl_tb])
        btn.click(classify, [aud_in, lbl_tb, mdl_dd], [lbl_out, json_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# Entrypoint
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Music, SFX, Audio Restoration & MIDI Studios")
    p.add_argument(
        "--task",
        required=True,
        choices=["stable_audio", "audioldm2", "tangoflux", "basic_pitch", "audiosr", "voicefixer", "clap_tagger"],
    )
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7937)
    p.add_argument("--device", default="auto")
    p.add_argument("--repo-dir", default="")
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()

    dispatch = {
        "stable_audio": _launch_stable_audio,
        "audioldm2": _launch_audioldm2,
        "tangoflux": _launch_tangoflux,
        "basic_pitch": _launch_basic_pitch,
        "audiosr": _launch_audiosr,
        "voicefixer": _launch_voicefixer,
        "clap_tagger": _launch_clap_tagger,
    }
    raise SystemExit(dispatch[args.task](args))


if __name__ == "__main__":
    main()
