#!/usr/bin/env python3
"""LocalSpace Diffusers Studio & Illusion Diffusion Studio (Full VoC / HuggingFace Spaces WebUI + CLI)."""

from __future__ import annotations

import argparse
import math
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


def _pick_device_and_dtype(device_arg: str):
    import torch

    if device_arg == "cpu" or not torch.cuda.is_available():
        return "cpu", torch.float32
    return "cuda", torch.float16


def _save_image(img, output_dir: Path, prefix: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{prefix}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.png"
    img.save(out_path)
    return out_path


def _load_text2img(model_id: str, device: str, dtype, logger: StudioLogger | None = None):
    from diffusers import AutoPipelineForText2Image

    msg = f"Loading Diffusers pipeline {model_id} on {device.upper()} ({dtype})..."
    if logger:
        logger.step(msg)
    else:
        print(msg, flush=True)
    kwargs: dict[str, Any] = {"torch_dtype": dtype}
    if device == "cuda" and "xl" in model_id.lower():
        kwargs["variant"] = "fp16"
    try:
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)
    except Exception:
        kwargs.pop("variant", None)
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)
    if device == "cuda":
        pipe.enable_attention_slicing()
        try:
            pipe.enable_model_cpu_offload()
        except Exception:
            pipe.to("cuda")
    else:
        pipe.to("cpu")
    if logger:
        logger.ok(f"Pipeline {model_id} ready.")
    return pipe


def _load_illusion(base_model: str, controlnet_id: str, device: str, dtype, logger: StudioLogger | None = None):
    from diffusers import (
        ControlNetModel,
        StableDiffusionControlNetPipeline,
        UniPCMultistepScheduler,
    )

    msg = f"Loading ControlNet ({controlnet_id}) + {base_model}..."
    if logger:
        logger.step(msg)
    else:
        print(msg, flush=True)
    controlnet = ControlNetModel.from_pretrained(controlnet_id, torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        base_model, controlnet=controlnet, torch_dtype=dtype, safety_checker=None
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    if device == "cuda":
        pipe.enable_attention_slicing()
        try:
            pipe.enable_model_cpu_offload()
        except Exception:
            pipe.to("cuda")
    else:
        pipe.to("cpu")
    if logger:
        logger.ok("Illusion Diffusion ControlNet pipeline ready.")
    return pipe


def _make_pattern_image(pattern_path: str | None, pattern_type: str, size: int = 512):
    from PIL import Image, ImageDraw

    if pattern_path and Path(pattern_path).exists():
        return Image.open(pattern_path).convert("RGB").resize((size, size))
    img = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(img)
    if pattern_type == "spiral":
        cx, cy = size // 2, size // 2
        pts = [
            (cx + (deg / 1440.0) * (size * 0.48) * math.cos(math.radians(deg)), cy + (deg / 1440.0) * (size * 0.48) * math.sin(math.radians(deg)))
            for deg in range(0, 1440, 6)
        ]
        draw.line(pts, fill="black", width=max(10, size // 28))
    elif pattern_type == "rings":
        step = max(24, size // 12)
        for i, r in enumerate(range(size // 2, 0, -step)):
            draw.ellipse((size // 2 - r, size // 2 - r, size // 2 + r, size // 2 + r), fill="black" if i % 2 == 0 else "white")
    else:
        cell = max(32, size // 8)
        for y in range(0, size, cell):
            for x in range(0, size, cell):
                if ((x // cell) + (y // cell)) % 2 == 0:
                    draw.rectangle((x, y, x + cell, y + cell), fill="black")
    return img


def run_generate(args: argparse.Namespace) -> None:
    import torch

    device, dtype = _pick_device_and_dtype(args.device)
    gen = torch.Generator(device="cpu").manual_seed(args.seed) if args.seed >= 0 else None
    if args.task == "illusion":
        pipe = _load_illusion(args.model, args.controlnet, device, dtype)
        cond_img = _make_pattern_image(args.pattern_image, args.pattern, size=args.width)
        result = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            image=cond_img,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            controlnet_conditioning_scale=args.illusion_strength,
            generator=gen,
        ).images[0]
        out_path = _save_image(result, Path(args.output_dir), "illusion")
    else:
        pipe = _load_text2img(args.model, device, dtype)
        result = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt or None,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            generator=gen,
        ).images[0]
        out_path = _save_image(result, Path(args.output_dir), "diffusers")
    print(f"Saved -> {out_path}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_path}", flush=True)


def run_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch

    title = "Illusion Diffusion & QR Art Studio" if args.task == "illusion" else "Diffusers Turbo Image Studio"
    logger = StudioLogger(title)
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    _, dtype = _pick_device_and_dtype(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe_cache: dict[str, Any] = {}

    if args.task == "illusion":
        def gen_illusion(prompt: str, neg_prompt: str, pattern_img, pattern_kind: str, strength: float, start_ctrl: float, end_ctrl: float, steps: int, guidance: float, size: int, seed: int):
            if not prompt.strip():
                return None, None, "Enter a scene prompt.", logger.text()
            try:
                t0 = time.perf_counter()
                if "illusion" not in pipe_cache:
                    pipe_cache["illusion"] = _load_illusion(args.model, args.controlnet, device, dtype, logger=logger)
                pipe = pipe_cache["illusion"]
                cond = pattern_img.convert("RGB").resize((int(size), int(size))) if pattern_img is not None else _make_pattern_image(None, pattern_kind, int(size))
                used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
                gen = torch.Generator(device="cpu").manual_seed(used_seed)
                logger.step(f"Generating {size}x{size} optical illusion (strength={strength:.2f}, steps={steps}, seed={used_seed})...")
                img = pipe(
                    prompt=prompt.strip(),
                    negative_prompt=neg_prompt.strip() or None,
                    image=cond,
                    num_inference_steps=int(steps),
                    guidance_scale=float(guidance),
                    controlnet_conditioning_scale=float(strength),
                    control_guidance_start=float(start_ctrl),
                    control_guidance_end=float(end_ctrl),
                    generator=gen,
                ).images[0]
                out_path = _save_image(img, out_dir, "illusion")
                elapsed = time.perf_counter() - t0
                logger.ok(f"Generated illusion in {elapsed:.1f}s (seed={used_seed}) -> {out_path.name}")
                return img, str(out_path), f"**✓ Seed `{used_seed}` · {elapsed:.1f}s** (`{out_path.name}`)", logger.text()
            except Exception as exc:
                logger.error(f"Illusion Diffusion failed: {exc}", exc)
                return None, None, f"**✖ Error:** `{exc}`", logger.text()

        with make_blocks("LocalSpace · Illusion Diffusion & QR Art Studio") as demo:
            render_studio_header(
                "Illusion Diffusion & Artistic QR Code Studio",
                "Blend hidden spirals, checkerboards, logos, or QR codes into breathtaking scenes with ControlNet guidance controls.",
                badge,
                is_cuda,
                out_dir,
            )
            with gr.Row():
                with gr.Column(scale=5):
                    prompt_tb = gr.Textbox(label="Scene Prompt", lines=3, value="Medieval European village street at golden sunset, warm oil painting, cinematic lighting")
                    neg_tb = gr.Textbox(label="Negative Prompt", value="low quality, blurry, ugly, watermark, distorted")
                    pat_img = gr.Image(label="Optional Custom Pattern / Logo / QR Image (leave blank to use preset)", type="pil", height=220)
                    pat_rd = gr.Radio(["checkerboard", "spiral", "rings"], value="spiral", label="Built-in Optical Pattern Preset")
                    str_sl = gr.Slider(0.3, 2.5, value=1.1, step=0.05, label="Illusion Strength (ControlNet Scale)")
                    with gr.Row():
                        start_sl = gr.Slider(0.0, 0.5, value=0.0, step=0.05, label="Control Guidance Start")
                        end_sl = gr.Slider(0.5, 1.0, value=1.0, step=0.05, label="Control Guidance End")
                    with gr.Row():
                        steps_sl = gr.Slider(10, 50, value=25, step=1, label="Inference Steps")
                        cfg_sl = gr.Slider(1.0, 15.0, value=7.5, step=0.5, label="CFG Guidance")
                    with gr.Row():
                        size_dd = gr.Dropdown([512, 640, 768], value=512, label="Resolution")
                        seed_num = gr.Number(value=-1, precision=0, label="Seed (-1 = Random)")
                    btn = gr.Button("◈ Generate Optical Illusion", variant="primary", size="lg")
                with gr.Column(scale=6):
                    img_out = gr.Image(type="pil", label="Generated Optical Illusion", height=480)
                    status = gr.Markdown("")
                    file_out = gr.File(label="Download PNG")
            log_box = render_live_log_panel(logger, out_dir)
            btn.click(gen_illusion, [prompt_tb, neg_tb, pat_img, pat_rd, str_sl, start_sl, end_sl, steps_sl, cfg_sl, size_dd, seed_num], [img_out, file_out, status, log_box])
        return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])

    # Text-to-Image Diffusers Turbo Studio
    def gen_t2i(prompt: str, neg_prompt: str, model_id: str, width: int, height: int, steps: int, guidance: float, num_images: int, seed: int):
        if not prompt.strip():
            return [], None, "Enter a prompt.", logger.text()
        try:
            t0 = time.perf_counter()
            if model_id not in pipe_cache:
                pipe_cache.clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                pipe_cache[model_id] = _load_text2img(model_id, device, dtype, logger=logger)
            pipe = pipe_cache[model_id]
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            gen = torch.Generator(device="cpu").manual_seed(used_seed)
            logger.step(f"Generating {num_images} image(s) {width}x{height} ({steps} steps, cfg={guidance}, seed={used_seed})...")
            res = pipe(
                prompt=prompt.strip(),
                negative_prompt=neg_prompt.strip() or None,
                width=int(width),
                height=int(height),
                num_inference_steps=int(steps),
                guidance_scale=float(guidance),
                num_images_per_prompt=int(num_images),
                generator=gen,
            ).images
            saved = [str(_save_image(im, out_dir, f"diffusers-{i+1}")) for i, im in enumerate(res)]
            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated {len(res)} image(s) in {elapsed:.1f}s (seed={used_seed})")
            return res, saved, f"**✓ {len(res)} image(s) · Seed `{used_seed}` · {elapsed:.1f}s**", logger.text()
        except Exception as exc:
            logger.error(f"Diffusers generation failed: {exc}", exc)
            return [], None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Diffusers Turbo Image Studio") as demo:
        render_studio_header(
            "HuggingFace Diffusers Turbo Image Studio",
            "1–4 step SDXL-Turbo & SD-Turbo synthesis with batch gallery, negative prompts, aspect ratios, CFG & reproducible seeds.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                prompt_tb = gr.Textbox(label="Prompt", lines=4, value="A cinematic cyberpunk ramen alley in Tokyo during neon rain, ultra detailed 8k photography")
                neg_tb = gr.Textbox(label="Negative Prompt (used when CFG > 0)", value="blurry, lowres, watermark, deformed")
                model_dd = gr.Dropdown(
                    ["stabilityai/sdxl-turbo", "stabilityai/sd-turbo", "runwayml/stable-diffusion-v1-5"],
                    value=args.model,
                    allow_custom_value=True,
                    label="Diffusers Checkpoint (Select or paste any HuggingFace repo ID)",
                )
                with gr.Row():
                    w_sl = gr.Slider(256, 1024, value=512, step=64, label="Width")
                    h_sl = gr.Slider(256, 1024, value=512, step=64, label="Height")
                with gr.Row():
                    steps_sl = gr.Slider(1, 50, value=4, step=1, label="Steps (1–4 for Turbo)")
                    cfg_sl = gr.Slider(0.0, 15.0, value=0.0, step=0.5, label="CFG Scale (0.0 for Turbo)")
                with gr.Row():
                    batch_sl = gr.Slider(1, 4, value=1, step=1, label="Batch Size")
                    seed_num = gr.Number(value=-1, precision=0, label="Seed (-1 = Random)")
                btn = gr.Button("◈ Generate Image(s)", variant="primary", size="lg")
            with gr.Column(scale=6):
                gal_out = gr.Gallery(label="Generated Images", columns=2, height=460)
                status = gr.Markdown("")
                files_out = gr.File(label="Download Saved PNGs")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(gen_t2i, [prompt_tb, neg_tb, model_dd, w_sl, h_sl, steps_sl, cfg_sl, batch_sl, seed_num], [gal_out, files_out, status, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Diffusers Studio Runner")
    p.add_argument("--task", default="text2img", choices=["text2img", "illusion"])
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7864)
    p.add_argument("--model", default="stabilityai/sdxl-turbo")
    p.add_argument("--controlnet", default="monster-labs/control_v1p_sd15_qrcode_monster")
    p.add_argument("--prompt", default="A glowing bioluminescent forest at twilight, ultra detailed digital art")
    p.add_argument("--negative-prompt", default="")
    p.add_argument("--pattern", default="checkerboard", choices=["checkerboard", "spiral", "rings"])
    p.add_argument("--pattern-image", default="")
    p.add_argument("--illusion-strength", type=float, default=1.1)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--guidance", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()
    if args.webui:
        raise SystemExit(run_webui(args))
    run_generate(args)


if __name__ == "__main__":
    main()
