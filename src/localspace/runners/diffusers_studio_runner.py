"""LocalSpace hybrid Diffusers runner for fast image generation & ControlNet optical illusions."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path


def _pick_device_and_dtype(device_arg: str):
    import torch

    if device_arg == "cpu" or not torch.cuda.is_available():
        return "cpu", torch.float32
    return "cuda", torch.float16


def _save_image(img, output_dir: Path, prefix: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = output_dir / f"{prefix}-{stamp}.png"
    img.save(out_path)
    return out_path


def _load_text2img(model_id: str, device: str, dtype):
    from diffusers import AutoPipelineForText2Image

    print(f"Loading pipeline {model_id} on {device.upper()}...", flush=True)
    kwargs = {"torch_dtype": dtype}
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
    return pipe


def _load_illusion(base_model: str, controlnet_id: str, device: str, dtype):
    from diffusers import (
        ControlNetModel,
        StableDiffusionControlNetPipeline,
        UniPCMultistepScheduler,
    )

    print(f"Loading ControlNet ({controlnet_id}) + {base_model}...", flush=True)
    controlnet = ControlNetModel.from_pretrained(controlnet_id, torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        base_model,
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None,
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
    return pipe


def _make_pattern_image(pattern_path: str | None, pattern_type: str, size: int = 512):
    from PIL import Image, ImageDraw

    if pattern_path and Path(pattern_path).exists():
        return Image.open(pattern_path).convert("RGB").resize((size, size))

    img = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(img)
    if pattern_type == "spiral":
        import math

        cx, cy = size // 2, size // 2
        pts = []
        for deg in range(0, 1440, 6):
            rad = math.radians(deg)
            r = (deg / 1440.0) * (size * 0.48)
            pts.append((cx + r * math.cos(rad), cy + r * math.sin(rad)))
        draw.line(pts, fill="black", width=max(10, size // 28))
    elif pattern_type == "rings":
        step = max(24, size // 12)
        for i, radius in enumerate(range(size // 2, 0, -step)):
            color = "black" if i % 2 == 0 else "white"
            draw.ellipse(
                (size // 2 - radius, size // 2 - radius, size // 2 + radius, size // 2 + radius),
                fill=color,
            )
    else:
        # Classic checkerboard optical illusion pattern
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
        print("Generating optical illusion image...", flush=True)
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
        print(f"Generating {args.width}x{args.height} image ({args.steps} steps)...", flush=True)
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


def run_webui(args: argparse.Namespace) -> None:
    import gradio as gr
    import torch

    device, dtype = _pick_device_and_dtype(args.device)
    out_dir = Path(args.output_dir)

    if args.task == "illusion":
        pipe = _load_illusion(args.model, args.controlnet, device, dtype)

        def gen_illusion(prompt: str, pattern_img, pattern_kind: str, strength: float, steps: int, seed: int):
            cond = pattern_img.convert("RGB").resize((512, 512)) if pattern_img is not None else _make_pattern_image(None, pattern_kind, 512)
            gen = torch.Generator(device="cpu").manual_seed(int(seed)) if seed >= 0 else None
            img = pipe(
                prompt=prompt,
                negative_prompt="low quality, blurry, watermark",
                image=cond,
                num_inference_steps=int(steps),
                guidance_scale=7.5,
                controlnet_conditioning_scale=float(strength),
                generator=gen,
            ).images[0]
            _save_image(img, out_dir, "illusion")
            return img

        demo = gr.Interface(
            fn=gen_illusion,
            inputs=[
                gr.Textbox(label="Prompt", value="Medieval European village street at sunset, detailed oil painting"),
                gr.Image(label="Optional Pattern / QR Image", type="pil"),
                gr.Dropdown(["checkerboard", "spiral", "rings"], value="checkerboard", label="Built-in Pattern (if no image)"),
                gr.Slider(0.4, 2.0, value=1.15, step=0.05, label="Illusion Strength"),
                gr.Slider(10, 40, value=20, step=1, label="Steps"),
                gr.Number(value=-1, label="Seed (-1 random)"),
            ],
            outputs=gr.Image(label="Generated Illusion"),
            title="LocalSpace · ControlNet Illusion & Artistic QR Studio",
        )
    else:
        pipe = _load_text2img(args.model, device, dtype)

        def gen_img(prompt: str, steps: int, guidance: float, width: int, height: int, seed: int):
            gen = torch.Generator(device="cpu").manual_seed(int(seed)) if seed >= 0 else None
            img = pipe(
                prompt=prompt,
                num_inference_steps=int(steps),
                guidance_scale=float(guidance),
                width=int(width),
                height=int(height),
                generator=gen,
            ).images[0]
            _save_image(img, out_dir, "diffusers")
            return img

        demo = gr.Interface(
            fn=gen_img,
            inputs=[
                gr.Textbox(label="Prompt", value="A cinematic cyberpunk greenhouse filled with glowing bioluminescent orchids, 8k"),
                gr.Slider(1, 30, value=args.steps, step=1, label="Steps"),
                gr.Slider(0.0, 10.0, value=args.guidance, step=0.5, label="Guidance Scale"),
                gr.Slider(256, 1024, value=args.width, step=64, label="Width"),
                gr.Slider(256, 1024, value=args.height, step=64, label="Height"),
                gr.Number(value=-1, label="Seed (-1 random)"),
            ],
            outputs=gr.Image(label="Generated Image"),
            title=f"LocalSpace · Diffusers Studio ({args.model})",
        )

    demo.launch(server_name=args.host, server_port=args.port, inbrowser=False)


def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Diffusers & ControlNet Illusion Runner")
    p.add_argument("--task", default="text2img", choices=["text2img", "illusion"])
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7863)
    p.add_argument("--model", default="stabilityai/sd-turbo")
    p.add_argument("--controlnet", default="monster-labs/control_v1p_sd15_qrcode_monster")
    p.add_argument("--prompt", default="A cozy sunlit studio workshop full of plants and analog synthesizers")
    p.add_argument("--negative-prompt", default="lowres, blurry, ugly, watermark")
    p.add_argument("--pattern", default="checkerboard", choices=["checkerboard", "spiral", "rings"])
    p.add_argument("--pattern-image", default="")
    p.add_argument("--illusion-strength", type=float, default=1.15)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--guidance", type=float, default=0.0)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()
    if args.webui:
        run_webui(args)
    else:
        run_generate(args)


if __name__ == "__main__":
    main()
