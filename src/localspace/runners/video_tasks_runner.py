#!/usr/bin/env python3
"""LocalSpace Video Studios: LTX-Video DiT Studio & RIFE Frame Interpolation Studio."""

from __future__ import annotations

import argparse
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


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Lightricks LTX-Video Studio (Text-to-Video & Image-to-Video)
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_ltx_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from diffusers import LTXImageToVideoPipeline, LTXPipeline
    from diffusers.utils import export_to_video

    logger = StudioLogger("LTX-Video Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pipes: dict[str, Any] = {}

    def _get_pipe(kind: str, model_id: str, offload: bool):
        key = f"{kind}:{model_id}:{offload}"
        if key in pipes:
            return pipes[key]
        pipes.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device == "cuda" else torch.float32)
        cls = LTXImageToVideoPipeline if kind == "i2v" else LTXPipeline
        logger.step(f"Loading {model_id} ({kind.upper()}, {dtype}, cpu_offload={offload})...")
        pipe = cls.from_pretrained(model_id, torch_dtype=dtype)
        if device == "cuda":
            if offload and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
        else:
            pipe.to("cpu")
        pipes[key] = pipe
        logger.ok(f"Loaded {model_id}")
        return pipe

    def generate_video(
        prompt: str,
        neg_prompt: str,
        init_img,
        model_id: str,
        width: int,
        height: int,
        num_frames: int,
        fps: int,
        steps: int,
        guidance: float,
        seed: int,
        offload: bool,
    ):
        if not prompt.strip():
            return None, None, "Enter a video prompt.", logger.text()
        try:
            t0 = time.perf_counter()
            kind = "i2v" if init_img is not None else "t2v"
            pipe = _get_pipe(kind, model_id, bool(offload))
            gen = torch.Generator(device="cpu").manual_seed(int(seed)) if int(seed) >= 0 else None
            logger.step(
                f"Generating {kind.upper()} {width}x{height} · {num_frames} frames @ {fps}fps ({steps} steps, cfg={guidance})..."
            )
            kwargs: dict[str, Any] = {
                "prompt": prompt.strip(),
                "negative_prompt": neg_prompt.strip() or None,
                "width": int(width),
                "height": int(height),
                "num_frames": int(num_frames),
                "num_inference_steps": int(steps),
                "guidance_scale": float(guidance),
                "generator": gen,
            }
            if init_img is not None:
                kwargs["image"] = init_img.convert("RGB").resize((int(width), int(height)))
            with torch.inference_mode():
                frames = pipe(**kwargs).frames[0]
            out_mp4 = out_dir / f"ltx-video-{_stamp()}.mp4"
            export_to_video(frames, str(out_mp4), fps=int(fps))
            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated {num_frames} frames in {elapsed:.1f}s -> {out_mp4.name}")
            return str(out_mp4), str(out_mp4), f"**✓ Generated in {elapsed:.1f}s** (`{out_mp4.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"LTX-Video failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Lightricks LTX-Video Studio") as demo:
        render_studio_header(
            "Lightricks LTX-Video DiT Studio (Text-to-Video & Image-to-Video)",
            "Fast consumer-GPU 24fps DiT video generation with optional starting-frame conditioning, negative prompts, CFG & seed control.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                prompt_tb = gr.Textbox(
                    label="Video Prompt (Scene, Camera Motion, Lighting)",
                    lines=4,
                    value="A glowing paper lantern drifting down a misty mountain river at dusk, cinematic tracking shot, soft reflections, 24fps",
                )
                neg_tb = gr.Textbox(
                    label="Negative Prompt",
                    value="worst quality, inconsistent motion, blurry, jittery, distorted, watermark",
                )
                img_in = gr.Image(type="pil", label="Optional Starting Frame (Image-to-Video Mode)", height=200)
                model_dd = gr.Dropdown(["Lightricks/LTX-Video"], value="Lightricks/LTX-Video", allow_custom_value=True, label="Diffusers Checkpoint")
                with gr.Row():
                    w_dd = gr.Dropdown([512, 704, 768, 960, 1216], value=704, label="Width")
                    h_dd = gr.Dropdown([384, 480, 512, 704], value=480, label="Height")
                    fr_dd = gr.Dropdown([25, 41, 65, 97, 121], value=65, label="Frames")
                with gr.Row():
                    fps_sl = gr.Slider(8, 30, value=24, step=1, label="Output FPS")
                    steps_sl = gr.Slider(10, 60, value=30, step=2, label="Inference Steps")
                    cfg_sl = gr.Slider(1.0, 10.0, value=3.0, step=0.5, label="Guidance Scale")
                with gr.Row():
                    seed_num = gr.Number(value=-1, precision=0, label="Seed (-1 = Random)")
                    off_cb = gr.Checkbox(value=True, label="Low-VRAM CPU Offload")
                btn = gr.Button("▶ Generate Video", variant="primary", size="lg")
            with gr.Column(scale=6):
                vid_out = gr.Video(label="Generated MP4 Video")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download MP4")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(
            generate_video,
            [prompt_tb, neg_tb, img_in, model_dd, w_dd, h_dd, fr_dd, fps_sl, steps_sl, cfg_sl, seed_num, off_cb],
            [vid_out, file_out, status_md, log_box],
        )
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 2. RIFE Optical-Flow Frame Interpolation Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_rife_webui(args: argparse.Namespace) -> int:
    import gradio as gr

    logger = StudioLogger("RIFE Frame Interpolation Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    repo_dir = Path(args.repo_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def interpolate(video_path: str | None, mult_label: str, scale: float, uhd: bool, fp16: bool, target_fps: int):
        if not video_path:
            return None, None, "Upload a video clip first.", logger.text()
        try:
            t0 = time.perf_counter()
            exp = {"2x FPS": 1, "4x FPS": 2, "8x FPS": 3}.get(mult_label, 1)
            out_mp4 = out_dir / f"{Path(video_path).stem}-rife-{2**exp}x-{_stamp()}.mp4"
            cmd = [
                sys.executable,
                str(repo_dir / "inference_video.py"),
                "--video",
                str(video_path),
                "--exp",
                str(exp),
                "--scale",
                f"{float(scale):.2f}",
                "--output",
                str(out_mp4),
            ]
            if uhd:
                cmd.append("--UHD")
            if fp16 and is_cuda:
                cmd.append("--fp16")
            if int(target_fps) > 0:
                cmd.extend(["--fps", str(int(target_fps))])

            logger.step(f"Running RIFE {mult_label} interpolation on {Path(video_path).name}...")
            logger.log(f"$ {' '.join(cmd)}")
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_dir),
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
                    logger.log(f"  {clean}")
            rc = proc.wait()
            if rc != 0 or not out_mp4.exists():
                raise RuntimeError(
                    f"RIFE exited with code {rc}. Ensure pretrained RIFE v4 weights are in {repo_dir / 'train_log'}."
                )
            elapsed = time.perf_counter() - t0
            logger.ok(f"Interpolated video saved in {elapsed:.1f}s -> {out_mp4.name}")
            return str(out_mp4), str(out_mp4), f"**✓ Interpolated ({mult_label}) in {elapsed:.1f}s**", logger.text()
        except Exception as exc:
            logger.error(f"RIFE failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · RIFE Frame Interpolation Studio") as demo:
        render_studio_header(
            "RIFE Real-Time Optical-Flow Frame Interpolation Studio",
            "Smoothly upscale 24/30fps videos to 60/120/240fps or silky-smooth AI slow motion.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                vid_in = gr.Video(label="Input Video Clip (MP4 / MOV / MKV)")
                mult_rd = gr.Radio(["2x FPS", "4x FPS", "8x FPS"], value="2x FPS", label="Frame Multiplication")
                with gr.Row():
                    scale_dd = gr.Dropdown([0.25, 0.5, 1.0, 2.0], value=1.0, label="Flow Scale (0.5 recommended for 4K)")
                    fps_num = gr.Number(value=0, precision=0, label="Override Output FPS (0 = auto multiply)")
                with gr.Row():
                    uhd_cb = gr.Checkbox(value=False, label="UHD 4K Mode")
                    fp16_cb = gr.Checkbox(value=is_cuda, label="FP16 Half Precision (CUDA)")
                btn = gr.Button("▶ Interpolate Video", variant="primary", size="lg")
            with gr.Column(scale=6):
                vid_out = gr.Video(label="Interpolated High-FPS Video")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download Output MP4")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(interpolate, [vid_in, mult_rd, scale_dd, uhd_cb, fp16_cb, fps_num], [vid_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


def main() -> int:
    p = argparse.ArgumentParser(description="LocalSpace Video Studios Runner")
    p.add_argument("--task", required=True, choices=["ltx", "rife"])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7892)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--repo-dir", default=".")
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()
    if args.task == "ltx":
        return _launch_ltx_webui(args)
    return _launch_rife_webui(args)


if __name__ == "__main__":
    raise SystemExit(main())
