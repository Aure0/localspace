#!/usr/bin/env python3
"""LocalSpace Pro Speech Studios: Parler-TTS Voice Designer, Orpheus Expressive TTS & Silero VAD Smart Cutter."""

from __future__ import annotations

import argparse
import gc
import subprocess
import tempfile
import time
import zipfile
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


def _load_audio_mono_16k(path: str) -> tuple[Any, int]:
    """Read any WAV/MP3/FLAC/OGG/M4A file to float32 mono 16 kHz cleanly without torchcodec DLL headaches."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    try:
        data, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", path, "-ac", "1", "-ar", "16000", tmp_wav],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            data, sr = sf.read(tmp_wav, dtype="float32", always_2d=False)
        finally:
            Path(tmp_wav).unlink(missing_ok=True)

    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        from math import gcd

        g = gcd(16000, int(sr))
        data = resample_poly(data, 16000 // g, int(sr) // g).astype(np.float32)
        sr = 16000
    return data.astype(np.float32), int(sr)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Parler-TTS Natural-Language Voice Designer
# ═══════════════════════════════════════════════════════════════════════════════

_PARLER_MODELS = {
    "Parler-TTS Mini v1.1 (Recommended — 34 Named Speakers)": "parler-tts/parler-tts-mini-v1.1",
    "Parler-TTS Mini Expresso (Expressive Emotions)": "parler-tts/parler-tts-mini-expresso",
    "Parler-TTS Mini v1.0 (Classic)": "parler-tts/parler-tts-mini-v1",
}

_PARLER_PRESETS = {
    "Warm Studio Narrator (Jon)": "Jon's voice is warm, deep, and resonant, delivered at a steady moderate pace with very clear studio-grade audio and zero background noise.",
    "Expressive Podcast Host (Lea)": "Lea speaks with lively enthusiasm and natural expressiveness at a slightly brisk pace in a close, crisp studio recording.",
    "Calm Documentary Voice (Gary)": "Gary's low, calm male voice speaks slowly and thoughtfully with crisp articulation and intimate microphone clarity.",
    "Cheerful Friendly Guide (Jenna)": "Jenna speaks in a bright, warm, upbeat tone at a clear natural pace with pristine studio quality and no reverberation.",
    "Dramatic Whisper / ASMR": "A soft, intimate female voice speaks very slowly and gently right next to the microphone with extremely clean studio acoustics.",
}


def _launch_parler_tts(args: argparse.Namespace) -> int:
    import gradio as gr
    import soundfile as sf
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration  # type: ignore[import-not-found]
    from transformers import AutoTokenizer

    logger = StudioLogger("Parler-TTS Voice Designer")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, tuple[Any, Any, Any]] = {}

    def _get_model(model_id: str):
        if model_id not in cache:
            cache.clear()
            _clear_cuda()
            logger.step(f"Loading {model_id} on {device.upper()} ({dtype})...")
            mdl = ParlerTTSForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(device)
            tok = AutoTokenizer.from_pretrained(model_id)
            desc_tok = AutoTokenizer.from_pretrained(mdl.config.text_encoder._name_or_path)
            mdl.eval()
            cache[model_id] = (mdl, tok, desc_tok)
            logger.ok(f"Loaded {model_id}")
        return cache[model_id]

    def synthesize(text: str, voice_desc: str, model_label: str, temperature: float, seed: int):
        if not text.strip():
            return None, None, "Enter speech text first.", logger.text()
        try:
            t0 = time.perf_counter()
            model_id = _PARLER_MODELS[model_label]
            mdl, tok, desc_tok = _get_model(model_id)
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            torch.manual_seed(used_seed)
            logger.step(f"Synthesizing Parler-TTS ({model_id.split('/')[-1]}, temp={temperature}, seed={used_seed})...")

            desc_inputs = desc_tok(voice_desc.strip(), return_tensors="pt").to(device)
            prompt_inputs = tok(text.strip(), return_tensors="pt").to(device)
            with torch.inference_mode():
                generation = mdl.generate(
                    input_ids=desc_inputs.input_ids,
                    attention_mask=desc_inputs.attention_mask,
                    prompt_input_ids=prompt_inputs.input_ids,
                    prompt_attention_mask=prompt_inputs.attention_mask,
                    do_sample=(float(temperature) > 0.05),
                    temperature=max(0.1, float(temperature)),
                )
            audio = generation.detach().float().cpu().numpy().squeeze()
            sr = int(mdl.config.sampling_rate)
            out_wav = out_dir / f"parler-tts-{_stamp()}.wav"
            sf.write(str(out_wav), audio, sr)
            dur = len(audio) / max(1, sr)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated {dur:.1f}s audio in {elapsed:.1f}s (seed={used_seed}) -> {out_wav.name}")
            return str(out_wav), str(out_wav), f"**✓ {dur:.1f}s @ {sr} Hz in {elapsed:.1f}s · Seed `{used_seed}`**", logger.text()
        except Exception as exc:
            logger.error(f"Parler-TTS failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Parler-TTS Voice Designer Studio") as demo:
        render_studio_header(
            "HuggingFace Parler-TTS — Natural-Language Voice Designer",
            "Design any custom voice simply by describing gender, pitch, pacing, emotion, accent, and microphone acoustics in plain English.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["34 Named Speakers (v1.1)", "~2.5 GB VRAM FP16"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                text_tb = gr.Textbox(
                    label="Text to Speak",
                    lines=4,
                    value="Welcome to LocalSpace! Every single voice you hear can be designed right here on your own GPU with plain English descriptions.",
                )
                preset_dd = gr.Dropdown(list(_PARLER_PRESETS.keys()), value="Warm Studio Narrator (Jon)", label="1-Click Voice Persona Preset")
                desc_tb = gr.Textbox(label="Voice Style Description (Prompt)", lines=3, value=_PARLER_PRESETS["Warm Studio Narrator (Jon)"])
                mdl_dd = gr.Dropdown(list(_PARLER_MODELS.keys()), value=list(_PARLER_MODELS.keys())[0], label="Parler-TTS Checkpoint")
                with gr.Row():
                    tmp_sl = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Temperature (Expressiveness)")
                    sd_num = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                btn = gr.Button("🎙 Generate Designed Voice", variant="primary", size="lg")
            with gr.Column(scale=6):
                aud_out = gr.Audio(label="Generated Speech", type="filepath")
                status_md = gr.Markdown("Pick a voice persona or write your own description, then click **🎙 Generate Designed Voice**.")
                file_out = gr.File(label="Download WAV")
        log_box = render_live_log_panel(logger, out_dir)
        preset_dd.change(lambda k: _PARLER_PRESETS[k], [preset_dd], [desc_tb])
        btn.click(synthesize, [text_tb, desc_tb, mdl_dd, tmp_sl, sd_num], [aud_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Orpheus 3B Expressive TTS Studio (Ungated Unsloth Weights + SNAC 24 kHz)
# ═══════════════════════════════════════════════════════════════════════════════

_ORPHEUS_VOICES = ["tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe"]
_ORPHEUS_TAGS = ["<laugh>", "<chuckle>", "<sigh>", "<gasp>", "<cough>", "<sniffle>", "<groan>", "<yawn>"]


def _decode_orpheus_snac(token_ids: list[int], snac_model: Any, snac_device: str):
    import torch

    # Keep only tokens after the last start-of-speech token (128257) and strip end-of-speech (128258)
    start_tok, stop_tok, base = 128257, 128258, 128266
    if start_tok in token_ids:
        last_idx = len(token_ids) - 1 - token_ids[::-1].index(start_tok)
        token_ids = token_ids[last_idx + 1 :]
    codes = [t for t in token_ids if t != stop_tok and t >= base]
    n_frames = len(codes) // 7
    if n_frames == 0:
        raise RuntimeError("Orpheus generated zero SNAC audio frames — try a slightly longer prompt or higher max_tokens.")
    codes = codes[: n_frames * 7]

    l1: list[int] = []
    l2: list[int] = []
    l3: list[int] = []
    for i in range(n_frames):
        off = 7 * i
        l1.append(max(0, min(4095, codes[off] - base)))
        l2.append(max(0, min(4095, codes[off + 1] - base - 4096)))
        l3.append(max(0, min(4095, codes[off + 2] - base - 2 * 4096)))
        l3.append(max(0, min(4095, codes[off + 3] - base - 3 * 4096)))
        l2.append(max(0, min(4095, codes[off + 4] - base - 4 * 4096)))
        l3.append(max(0, min(4095, codes[off + 5] - base - 5 * 4096)))
        l3.append(max(0, min(4095, codes[off + 6] - base - 6 * 4096)))

    tensors = [
        torch.tensor(l1, dtype=torch.long, device=snac_device).unsqueeze(0),
        torch.tensor(l2, dtype=torch.long, device=snac_device).unsqueeze(0),
        torch.tensor(l3, dtype=torch.long, device=snac_device).unsqueeze(0),
    ]
    with torch.inference_mode():
        wav = snac_model.decode(tensors)
    return wav.detach().float().cpu().squeeze().numpy()


def _launch_orpheus_tts(args: argparse.Namespace) -> int:
    import gradio as gr
    import soundfile as sf
    import torch
    from snac import SNAC  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger = StudioLogger("Orpheus 3B Expressive TTS")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device == "cuda" else torch.float32)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def _get_models(model_id: str):
        if holder.get("id") != model_id:
            holder.clear()
            _clear_cuda()
            logger.step(f"Loading Orpheus 3B ({model_id}) on {device.upper()} ({dtype}) — ~6.2 GB VRAM...")
            tok = AutoTokenizer.from_pretrained(model_id)
            mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map="auto" if device == "cuda" else None)
            if device != "cuda":
                mdl = mdl.to("cpu")
            mdl.eval()
            logger.step("Loading SNAC 24 kHz neural audio codec (hubertsiuzdak/snac_24khz)...")
            snac_dev = "cpu"  # Keeps 8 GB VRAM cleanly dedicated to the 3B LM!
            snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(snac_dev).eval()
            holder.update({"id": model_id, "tok": tok, "mdl": mdl, "snac": snac, "snac_dev": snac_dev})
            logger.ok("Orpheus 3B + SNAC 24 kHz ready.")
        return holder["tok"], holder["mdl"], holder["snac"], holder["snac_dev"]

    def synthesize(text: str, voice: str, model_id: str, temp: float, top_p: float, rep_pen: float, max_tokens: int, seed: int):
        if not text.strip():
            return None, None, "Enter text to synthesize.", logger.text()
        try:
            t0 = time.perf_counter()
            tok, mdl, snac, snac_dev = _get_models(model_id)
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            torch.manual_seed(used_seed)

            prompt = f"{voice}: {text.strip()}"
            prompt_ids = tok(prompt, return_tensors="pt").input_ids
            start_t = torch.tensor([[128259]], dtype=torch.int64)
            end_t = torch.tensor([[128009, 128260]], dtype=torch.int64)
            full_ids = torch.cat([start_t, prompt_ids, end_t], dim=1).to(mdl.device)
            attn_mask = torch.ones_like(full_ids)

            logger.step(f"Generating Orpheus speech (voice={voice}, temp={temp}, max_tokens={max_tokens})...")
            with torch.inference_mode():
                out_ids = mdl.generate(
                    input_ids=full_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=int(max_tokens),
                    do_sample=True,
                    temperature=float(temp),
                    top_p=float(top_p),
                    repetition_penalty=float(rep_pen),
                    eos_token_id=128258,
                )
            gen_tokens = out_ids[0, full_ids.shape[1] :].tolist()
            wav = _decode_orpheus_snac(gen_tokens, snac, snac_dev)
            out_wav = out_dir / f"orpheus-{voice}-{_stamp()}.wav"
            sf.write(str(out_wav), wav, 24000)
            dur = len(wav) / 24000.0
            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated {dur:.1f}s 24 kHz expressive speech in {elapsed:.1f}s -> {out_wav.name}")
            return str(out_wav), str(out_wav), f"**✓ {dur:.1f}s @ 24 kHz in {elapsed:.1f}s · Voice `{voice}` · Seed `{used_seed}`**", logger.text()
        except Exception as exc:
            logger.error(f"Orpheus TTS failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Orpheus 3B Expressive TTS Studio") as demo:
        render_studio_header(
            "Orpheus 3B — Human-Like Expressive Emotion TTS Studio",
            "Pure-PyTorch BF16 + SNAC 24 kHz speech synthesis (zero vLLM required!) with 8 natural voices and inline <laugh>, <chuckle>, <sigh>, and <gasp> emotion tags.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["Ungated Unsloth Mirror", "8 GB VRAM Ready"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                text_tb = gr.Textbox(
                    label="Expressive Script (supports emotion tags below)",
                    lines=4,
                    value="Wait, you built all of this to run completely locally? <chuckle> Honestly, <sigh> that is seriously impressive!",
                )
                with gr.Row():
                    tag_btns = [gr.Button(t, size="sm") for t in _ORPHEUS_TAGS[:4]]
                with gr.Row():
                    tag_btns += [gr.Button(t, size="sm") for t in _ORPHEUS_TAGS[4:]]
                with gr.Row():
                    voice_dd = gr.Dropdown(_ORPHEUS_VOICES, value="tara", label="Voice Speaker")
                    mdl_dd = gr.Dropdown(
                        ["unsloth/orpheus-3b-0.1-ft", "canopylabs/orpheus-3b-0.1-ft"],
                        value="unsloth/orpheus-3b-0.1-ft",
                        label="Checkpoint (Unsloth = Ungated)",
                    )
                with gr.Row():
                    tmp_sl = gr.Slider(0.1, 1.2, value=0.6, step=0.05, label="Temperature")
                    topp_sl = gr.Slider(0.5, 1.0, value=0.95, step=0.05, label="Top-P")
                    rep_sl = gr.Slider(1.0, 1.5, value=1.1, step=0.05, label="Repetition Penalty")
                with gr.Row():
                    tok_sl = gr.Slider(200, 2400, value=1200, step=100, label="Max Audio Tokens")
                    sd_num = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                btn = gr.Button("💬 Synthesize Expressive Speech", variant="primary", size="lg")
            with gr.Column(scale=6):
                aud_out = gr.Audio(label="Generated 24 kHz Speech", type="filepath")
                status_md = gr.Markdown("Click any emotion tag chip to insert it into your script.")
                file_out = gr.File(label="Download WAV")
        log_box = render_live_log_panel(logger, out_dir)
        for tag, b in zip(_ORPHEUS_TAGS, tag_btns, strict=False):
            b.click(lambda cur, tg=tag: f"{cur.rstrip()} {tg} " if cur else f"{tg} ", [text_tb], [text_tb])
        btn.click(synthesize, [text_tb, voice_dd, mdl_dd, tmp_sl, topp_sl, rep_sl, tok_sl, sd_num], [aud_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Silero VAD & Smart Audio Silence Cutter Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _fmt_srt_ts(sec: float) -> str:
    ms = int(round(sec * 1000))
    hh, rem = divmod(ms, 3_600_000)
    mm, rem = divmod(rem, 60_000)
    ss, ms = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def _launch_silero_vad(args: argparse.Namespace) -> int:
    import gradio as gr
    import numpy as np
    import soundfile as sf
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad  # type: ignore[import-not-found]

    logger = StudioLogger("Silero VAD & Smart Audio Cutter")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("cpu")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def process_vad(audio_path: str | None, threshold: float, min_speech_ms: int, min_silence_ms: int, speech_pad_ms: int, gap_ms: int):
        if not audio_path:
            return None, "", None, None, None, "Upload an audio recording first.", logger.text()
        try:
            t0 = time.perf_counter()
            if "model" not in holder:
                logger.step("Loading Silero VAD v6 neural voice activity detector...")
                holder["model"] = load_silero_vad()
                logger.ok("Silero VAD ready (CPU real-time).")
            wav_np, sr = _load_audio_mono_16k(audio_path)
            orig_dur = len(wav_np) / float(sr)
            logger.step(f"Analyzing {Path(audio_path).name} ({orig_dur:.1f}s @ 16 kHz, thresh={threshold:.2f})...")
            ts = get_speech_timestamps(
                torch.from_numpy(wav_np),
                holder["model"],
                threshold=float(threshold),
                sampling_rate=sr,
                min_speech_duration_ms=int(min_speech_ms),
                min_silence_duration_ms=int(min_silence_ms),
                speech_pad_ms=int(speech_pad_ms),
                return_seconds=False,
            )
            if not ts:
                logger.warn("No speech segments detected — try lowering the Speech Threshold slider.")
                return None, "No speech detected.", None, None, None, "**! No speech detected (lower threshold).**", logger.text()

            stem = Path(audio_path).stem
            stamp = _stamp()
            pad_zeros = np.zeros(int(sr * int(gap_ms) / 1000.0), dtype=np.float32)
            chunks: list[Any] = []
            srt_lines: list[str] = []
            audacity_lines: list[str] = []
            report_lines: list[str] = []
            zip_path = out_dir / f"{stem}-clips-{stamp}.zip"

            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for idx, seg in enumerate(ts, start=1):
                    s0, s1 = int(seg["start"]), int(seg["end"])
                    clip = wav_np[s0:s1]
                    chunks.append(clip)
                    if idx < len(ts) and len(pad_zeros) > 0:
                        chunks.append(pad_zeros)
                    t_start, t_end = s0 / float(sr), s1 / float(sr)
                    srt_lines.append(f"{idx}\n{_fmt_srt_ts(t_start)} --> {_fmt_srt_ts(t_end)}\n[Speech Segment #{idx}]\n")
                    audacity_lines.append(f"{t_start:.3f}\t{t_end:.3f}\tSpeech_{idx:03d}")
                    report_lines.append(f"#{idx:02d}  {t_start:7.2f}s → {t_end:7.2f}s  ({t_end - t_start:.2f}s)")
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                        cpath = tf.name
                    try:
                        sf.write(cpath, clip, sr)
                        zf.write(cpath, arcname=f"{stem}_seg_{idx:03d}.wav")
                    finally:
                        Path(cpath).unlink(missing_ok=True)

            merged = np.concatenate(chunks)
            clean_wav = out_dir / f"{stem}-vad-clean-{stamp}.wav"
            sf.write(str(clean_wav), merged, sr)
            srt_file = out_dir / f"{stem}-vad-{stamp}.srt"
            srt_file.write_text("\n".join(srt_lines), encoding="utf-8")
            lbl_file = out_dir / f"{stem}-audacity-labels-{stamp}.txt"
            lbl_file.write_text("\n".join(audacity_lines) + "\n", encoding="utf-8")

            clean_dur = len(merged) / float(sr)
            saved_pct = max(0.0, (1.0 - clean_dur / max(0.01, orig_dur)) * 100.0)
            elapsed = time.perf_counter() - t0
            summary = (
                f"**✓ Found {len(ts)} speech segments in {elapsed:.2f}s** · "
                f"{orig_dur:.1f}s → **{clean_dur:.1f}s** ({saved_pct:.0f}% dead air removed)"
            )
            logger.ok(summary.replace("**", ""))
            return str(clean_wav), "\n".join(report_lines), str(srt_file), str(lbl_file), str(zip_path), summary, logger.text()
        except Exception as exc:
            logger.error(f"Silero VAD failed: {exc}", exc)
            return None, "", None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Silero VAD & Smart Audio Cutter") as demo:
        render_studio_header(
            "Silero VAD v6 — Real-Time Voice Activity Detector & Smart Silence Cutter",
            "Automatically strip dead air from podcasts & voiceovers, split recordings into individual speech clips (.zip), and export SRT + Audacity labels on CPU.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["CPU Real-Time", "SRT + Audacity + Clips ZIP"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                aud_in = gr.Audio(type="filepath", label="Upload Audio Recording (WAV / MP3 / FLAC / M4A)")
                thr_sl = gr.Slider(0.10, 0.90, value=0.50, step=0.05, label="Speech Probability Threshold")
                with gr.Row():
                    ms_sl = gr.Slider(50, 1500, value=250, step=50, label="Min Speech Duration (ms)")
                    sil_sl = gr.Slider(100, 2000, value=300, step=50, label="Min Silence Split (ms)")
                with gr.Row():
                    pad_sl = gr.Slider(0, 400, value=60, step=20, label="Speech Edge Padding (ms)")
                    gap_sl = gr.Slider(0, 600, value=120, step=20, label="Joined Output Breath Gap (ms)")
                btn = gr.Button("✂ Detect Speech & Remove Silence", variant="primary", size="lg")
            with gr.Column(scale=6):
                aud_out = gr.Audio(label="Silence-Removed Clean Audio", type="filepath")
                status_md = gr.Markdown("Upload any podcast, interview, or dataset recording.")
                seg_tb = gr.Textbox(label="Detected Speech Timestamps", lines=10)
                with gr.Row():
                    srt_out = gr.File(label="SRT Subtitles")
                    lbl_out = gr.File(label="Audacity Labels")
                    zip_out = gr.File(label="Split Speech Clips (.zip)")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(process_vad, [aud_in, thr_sl, ms_sl, sil_sl, pad_sl, gap_sl], [aud_out, seg_tb, srt_out, lbl_out, zip_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# Entrypoint
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Pro Speech Studios")
    p.add_argument("--task", required=True, choices=["parler_tts", "orpheus_tts", "silero_vad"])
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7934)
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()

    dispatch = {
        "parler_tts": _launch_parler_tts,
        "orpheus_tts": _launch_orpheus_tts,
        "silero_vad": _launch_silero_vad,
    }
    raise SystemExit(dispatch[args.task](args))


if __name__ == "__main__":
    main()
