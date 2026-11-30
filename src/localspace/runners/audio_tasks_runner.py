"""LocalSpace Audio & Speech runner: MusicGen, Bark, Piper TTS, Chatterbox, WhisperX, UVR & DeepFilterNet."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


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
    audio_np = audio_values[0, 0].cpu().numpy()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / f"musicgen-{_stamp()}.wav"
    wavfile.write(str(out_wav), rate=sr, data=audio_np)
    print(f"Saved music -> {out_wav}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_wav}", flush=True)


def _run_bark(args: argparse.Namespace) -> None:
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
        audio_arr = model.generate(**inputs).cpu().numpy().squeeze()
    sr = model.generation_config.sample_rate

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / f"bark-{_stamp()}.wav"
    wavfile.write(str(out_wav), rate=sr, data=audio_arr)
    print(f"Saved Bark audio -> {out_wav}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_wav}", flush=True)


def _run_piper(args: argparse.Namespace) -> None:
    import subprocess
    import sys

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / f"piper-{_stamp()}.wav"
    voice = args.voice or "en_US-lessac-medium"
    models_dir = Path(args.models_dir) / "piper-tts"
    models_dir.mkdir(parents=True, exist_ok=True)
    onnx_file = models_dir / f"{voice}.onnx"
    if not onnx_file.exists():
        print(f"Downloading Piper voice '{voice}'...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "piper.download_voices", "--download-dir", str(models_dir), voice],
            check=True,
        )
    print(f"Synthesizing speech with Piper ({voice})...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "piper", "--model", str(onnx_file), "--output_file", str(out_wav)],
        input=args.prompt,
        text=True,
        check=True,
    )
    print(f"Saved Piper audio -> {out_wav}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_wav}", flush=True)


def _run_chatterbox(args: argparse.Namespace) -> None:
    import torch
    import torchaudio as ta
    from chatterbox.tts import ChatterboxTTS

    device = "cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
    print(f"Loading Chatterbox TTS on {device.upper()}...", flush=True)
    model = ChatterboxTTS.from_pretrained(device=device)
    kwargs = {"exaggeration": args.exaggeration, "cfg_weight": args.cfg_weight}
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
    import json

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
    print(f"Detected language: {lang} — aligning word timestamps...", flush=True)
    try:
        align_model, meta = whisperx.load_align_model(language_code=lang, device=device)
        result = whisperx.align(result["segments"], align_model, meta, audio, device)
    except Exception as exc:
        print(f"Word alignment skipped ({exc})", flush=True)

    lines = []
    for seg in result.get("segments", []):
        st, et = seg.get("start", 0.0), seg.get("end", 0.0)
        lines.append(f"[{st:6.2f}s -> {et:6.2f}s] {seg.get('text', '').strip()}")
    transcript = "\n".join(lines)
    print("\n" + transcript + "\n", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).stem
    out_txt = out_dir / f"{stem}-whisperx-{_stamp()}.txt"
    out_json = out_dir / f"{stem}-whisperx-{_stamp()}.json"
    out_txt.write_text(transcript + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"LOCALSPACE_OUTPUT:{out_txt}", flush=True)


def _run_audio_separator(args: argparse.Namespace) -> None:
    from audio_separator.separator import Separator

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = args.model or "UVR-MDX-NET-Inst_HQ_3.onnx"
    print(f"Separating stems with {model_name}...", flush=True)
    sep = Separator(output_dir=str(out_dir), output_format="WAV")
    sep.load_model(model_filename=model_name)
    outputs = sep.separate(args.input)
    for item in outputs:
        p = Path(item)
        if not p.is_absolute():
            p = out_dir / p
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
    p = argparse.ArgumentParser(description="LocalSpace Audio & Speech Tasks Runner")
    p.add_argument(
        "--task",
        required=True,
        choices=["musicgen", "bark", "piper", "chatterbox", "whisperx", "separator", "deepfilternet"],
    )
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

    dispatch = {
        "musicgen": _run_musicgen,
        "bark": _run_bark,
        "piper": _run_piper,
        "chatterbox": _run_chatterbox,
        "whisperx": _run_whisperx,
        "separator": _run_audio_separator,
        "deepfilternet": _run_deepfilternet,
    }
    dispatch[args.task](args)


if __name__ == "__main__":
    main()
