#!/usr/bin/env python3
"""LocalSpace Creative Image & Vector Studios.

Covers 7 creator-grade Local Studios (8 GB VRAM optimized via FP16/BF16, CPU offload & VAE tiling):
  - instruct_pix2pix : InstructPix2Pix & MagicBrush natural-language photo editor
  - controlnet       : Multi-mode ControlNet (Canny, Depth, Scribble, Lineart, SoftEdge, OpenPose)
  - flux_schnell     : FLUX.1 Schnell / Shuttle-3.1 / FLUX.1-Lite 4-step 8 GB Studio
  - sdxl_lightning   : ByteDance SDXL-Lightning (2/4/8-step) & SDXL LCM Txt2Img + Img2Img Studio
  - neural_style     : Classic VoC VGG19 Gatys Neural Style Transfer + DeepDream Explorer
  - pbr_texture      : Seamless Tileable Texture Generator + Marigold PBR Material Map Extractor
  - vtracer          : Rust-powered VTracer Raster-to-SVG Vectorizer with live SVG preview
"""

from __future__ import annotations

import argparse
import gc
import html
import io
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from _studio_kit import (
    StudioLogger,
    detect_runtime_info,
    fmt_bytes,
    launch_studio,
    make_blocks,
    render_live_log_panel,
    render_studio_header,
)


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _save_image(img: Any, output_dir: Path, prefix: str, fmt: str = "png") -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    ext = fmt.lower().replace("jpeg", "jpg")
    out_path = output_dir / f"{prefix}-{_stamp()}.{ext}"
    kw: dict[str, Any] = {"quality": 95} if ext in ("jpg", "webp") else {}
    img.save(out_path, **kw)
    return out_path


def _clear_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _optimize_diffusers_pipe(pipe: Any, device: str, memory_mode: str = "auto") -> None:
    """Apply 8 GB VRAM friendly optimizations cleanly across Diffusers pipelines."""
    for fn_name in ("enable_attention_slicing", "enable_vae_slicing", "enable_vae_tiling"):
        fn = getattr(pipe, fn_name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
    vae = getattr(pipe, "vae", None)
    if vae is not None:
        for fn_name in ("enable_slicing", "enable_tiling"):
            fn = getattr(vae, fn_name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass

    if device != "cuda":
        pipe.to("cpu")
        return

    if memory_mode == "sequential":
        try:
            pipe.enable_sequential_cpu_offload()
            return
        except Exception:
            pass
    if memory_mode in ("auto", "model_offload"):
        try:
            pipe.enable_model_cpu_offload()
            return
        except Exception:
            pass
    pipe.to("cuda")


def _fit_multiple(img: Any, max_dim: int = 768, multiple: int = 8) -> Any:
    w, h = img.size
    scale = min(1.0, float(max_dim) / max(w, h)) if max(w, h) > max_dim else 1.0
    nw = max(multiple * 8, (int(w * scale) // multiple) * multiple)
    nh = max(multiple * 8, (int(h * scale) // multiple) * multiple)
    if (nw, nh) != (w, h):
        from PIL import Image

        return img.resize((nw, nh), Image.Resampling.LANCZOS)
    return img


# ═══════════════════════════════════════════════════════════════════════════════
# 1. InstructPix2Pix & MagicBrush Photo Editor
# ═══════════════════════════════════════════════════════════════════════════════

_IP2P_MODELS = {
    "InstructPix2Pix (Classic Official)": "timbrooks/instruct-pix2pix",
    "MagicBrush (Fine-Tuned Realism)": "osunlp/InstructPix2Pix-MagicBrush",
}


def _launch_instruct_pix2pix(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from diffusers import (
        DDIMScheduler,
        DPMSolverMultistepScheduler,
        EulerAncestralDiscreteScheduler,
        StableDiffusionInstructPix2PixPipeline,
    )

    logger = StudioLogger("InstructPix2Pix Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    has_slider = hasattr(gr, "ImageSlider")
    cache: dict[str, Any] = {}

    def _get_pipe(model_label: str):
        model_id = _IP2P_MODELS.get(model_label, "timbrooks/instruct-pix2pix")
        if model_id not in cache:
            cache.clear()
            _clear_cuda()
            logger.step(f"Loading {model_id} on {device.upper()} ({dtype})...")
            pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
                model_id, torch_dtype=dtype, safety_checker=None
            )
            _optimize_diffusers_pipe(pipe, device, "model_offload")
            cache[model_id] = pipe
            logger.ok(f"Loaded {model_id}")
        return cache[model_id]

    def edit_photo(
        img,
        instruction: str,
        neg_prompt: str,
        model_label: str,
        scheduler_name: str,
        steps: int,
        text_cfg: float,
        image_cfg: float,
        max_res: int,
        seed: int,
    ):
        if img is None:
            return None, None, None, "Upload an input image first.", logger.text()
        if not instruction.strip():
            return None, None, None, "Enter an editing instruction (e.g. 'turn it into a watercolor painting').", logger.text()
        try:
            t0 = time.perf_counter()
            pipe = _get_pipe(model_label)
            if scheduler_name == "DPM++ 2M Karras":
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
            elif scheduler_name == "DDIM":
                pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
            else:
                pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

            src = _fit_multiple(img.convert("RGB"), max_dim=int(max_res), multiple=8)
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            gen = torch.Generator(device="cpu").manual_seed(used_seed)
            logger.step(
                f"Editing {src.width}x{src.height} ('{instruction.strip()[:60]}') | "
                f"steps={steps}, text_cfg={text_cfg}, img_cfg={image_cfg}, seed={used_seed}..."
            )
            result = pipe(
                prompt=instruction.strip(),
                negative_prompt=neg_prompt.strip() or None,
                image=src,
                num_inference_steps=int(steps),
                guidance_scale=float(text_cfg),
                image_guidance_scale=float(image_cfg),
                generator=gen,
            ).images[0]
            out_path = _save_image(result, out_dir, "instruct-pix2pix")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Edited in {elapsed:.1f}s (seed={used_seed}) -> {out_path.name}")
            slider_val = (src.resize(result.size), result) if has_slider else result
            return slider_val, result, str(out_path), f"**✓ Edited in {elapsed:.1f}s · Seed `{used_seed}`** (`{out_path.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"InstructPix2Pix failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · InstructPix2Pix Studio") as demo:
        render_studio_header(
            "InstructPix2Pix & MagicBrush Natural-Language Photo Editor",
            "Edit any photograph using plain English instructions — swap seasons, apply painting styles, change lighting, or restyle objects.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["8 GB VRAM FP16 + Offload"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Source Photo (Drag & Drop)", height=340)
                instr_tb = gr.Textbox(
                    label="Edit Instruction",
                    placeholder="e.g. Make it a snowy winter night with glowing lanterns",
                    value="Turn this into a warm golden-hour oil painting by Monet",
                    lines=2,
                )
                neg_tb = gr.Textbox(label="Negative Prompt", value="blurry, distorted, low quality, artifacts")
                with gr.Row():
                    model_dd = gr.Dropdown(list(_IP2P_MODELS.keys()), value=list(_IP2P_MODELS.keys())[0], label="Model")
                    sched_dd = gr.Dropdown(["Euler Ancestral", "DPM++ 2M Karras", "DDIM"], value="Euler Ancestral", label="Sampler")
                with gr.Row():
                    tcfg_sl = gr.Slider(1.0, 15.0, value=7.5, step=0.5, label="Text Guidance (Edit Strength)")
                    icfg_sl = gr.Slider(1.0, 3.0, value=1.5, step=0.1, label="Image Guidance (Preserve Original)")
                with gr.Row():
                    steps_sl = gr.Slider(10, 60, value=25, step=1, label="Steps")
                    res_dd = gr.Dropdown([512, 640, 768, 1024], value=768, label="Max Edge (px)")
                    seed_num = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                btn = gr.Button("✦ Apply Photo Edit", variant="primary", size="lg")
            with gr.Column(scale=6):
                if has_slider:
                    compare_out = gr.ImageSlider(label="Interactive Before / After", height=440)
                else:
                    compare_out = gr.Image(type="pil", label="Edited Result", height=440)
                status_md = gr.Markdown("Upload a photo and type an instruction.")
                with gr.Tabs():
                    with gr.Tab("Full Edited Image"):
                        full_out = gr.Image(type="pil", label="Edited Output")
                    with gr.Tab("Download PNG"):
                        file_out = gr.File(label="Saved Image")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(
            edit_photo,
            [img_in, instr_tb, neg_tb, model_dd, sched_dd, steps_sl, tcfg_sl, icfg_sl, res_dd, seed_num],
            [compare_out, full_out, file_out, status_md, log_box],
        )
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 2. ControlNet Multi-Mode Studio (Canny / Depth / Scribble / Lineart / SoftEdge / OpenPose)
# ═══════════════════════════════════════════════════════════════════════════════

_CN_MODES: dict[str, str] = {
    "Canny Edges": "lllyasviel/sd-controlnet-canny",
    "Depth Map": "lllyasviel/sd-controlnet-depth",
    "Scribble / Sketch": "lllyasviel/sd-controlnet-scribble",
    "Lineart": "lllyasviel/control_v11p_sd15_lineart",
    "SoftEdge (HED)": "lllyasviel/control_v11p_sd15_softedge",
    "OpenPose Skeleton": "lllyasviel/control_v11p_sd15_openpose",
}

_CN_BASES: dict[str, str] = {
    "Realistic Vision V5.1": "SG161222/Realistic_Vision_V5.1_noVAE",
    "DreamShaper 8": "Lykon/dreamshaper-8",
    "Stable Diffusion v1.5": "sd-legacy/stable-diffusion-v1-5",
}


def _preprocess_control_image(pil_img: Any, mode_name: str, low_t: int, high_t: int, skip_preproc: bool, logger: StudioLogger):
    import cv2
    import numpy as np
    from PIL import Image

    rgb = np.array(pil_img.convert("RGB"))
    if skip_preproc:
        return pil_img.convert("RGB")

    if mode_name == "Canny Edges":
        edges = cv2.Canny(rgb, int(low_t), int(high_t))
        return Image.fromarray(np.stack([edges, edges, edges], axis=-1))

    if mode_name == "Scribble / Sketch":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, max(20, int(low_t) // 2), max(60, int(high_t) // 2))
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
        return Image.fromarray(np.stack([edges, edges, edges], axis=-1))

    if mode_name == "Lineart":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (15, 15), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        inv_sketch = 255 - sketch
        return Image.fromarray(np.stack([inv_sketch] * 3, axis=-1))

    if mode_name == "SoftEdge (HED)":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        mag = (mag / max(1.0, float(mag.max())) * 255.0).clip(0, 255).astype(np.uint8)
        mag = cv2.GaussianBlur(mag, (3, 3), 0)
        return Image.fromarray(np.stack([mag] * 3, axis=-1))

    if mode_name == "Depth Map":
        try:
            from transformers import pipeline as hf_pipeline

            logger.step("Running Depth Anything V2 Small depth preprocessor...")
            dep = hf_pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
            dmap = dep(pil_img.convert("RGB"))["depth"]
            return dmap.convert("RGB")
        except Exception as exc:
            logger.warn(f"Depth preprocessor fallback to luminance map: {exc}")
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            return Image.fromarray(np.stack([gray] * 3, axis=-1))

    if mode_name == "OpenPose Skeleton":
        try:
            from controlnet_aux import OpenposeDetector  # type: ignore[import-not-found]

            logger.step("Running OpenPose keypoint detector...")
            det = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
            return det(pil_img.convert("RGB")).convert("RGB")
        except Exception as exc:
            logger.warn(f"OpenPose annotator unavailable ({exc}); pass a pre-rendered pose map or enable 'Skip Preprocessor'.")
            return pil_img.convert("RGB")

    return pil_img.convert("RGB")


def _launch_controlnet(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from diffusers import (
        ControlNetModel,
        StableDiffusionControlNetPipeline,
        UniPCMultistepScheduler,
    )

    logger = StudioLogger("ControlNet Multi-Mode Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe_cache: dict[tuple[str, str], Any] = {}

    def preview_cond(img, mode_name: str, low_t: int, high_t: int, skip_preproc: bool):
        if img is None:
            return None, "Upload a reference image to preview its control map.", logger.text()
        try:
            src = _fit_multiple(img.convert("RGB"), max_dim=768, multiple=8)
            cond = _preprocess_control_image(src, mode_name, low_t, high_t, skip_preproc, logger)
            logger.ok(f"Generated {mode_name} control map ({cond.width}x{cond.height}).")
            return cond, f"**✓ {mode_name} control map ready ({cond.width}×{cond.height})**", logger.text()
        except Exception as exc:
            logger.error(f"Preprocessor failed: {exc}", exc)
            return None, f"**✖ Error:** `{exc}`", logger.text()

    def generate(
        img,
        prompt: str,
        neg_prompt: str,
        mode_name: str,
        base_label: str,
        cn_scale: float,
        start_g: float,
        end_g: float,
        steps: int,
        cfg: float,
        low_t: int,
        high_t: int,
        skip_preproc: bool,
        max_res: int,
        seed: int,
    ):
        if img is None:
            return None, None, None, "Upload a guide image first.", logger.text()
        if not prompt.strip():
            return None, None, None, "Enter a generation prompt.", logger.text()
        try:
            t0 = time.perf_counter()
            base_id = _CN_BASES[base_label]
            cn_id = _CN_MODES[mode_name]
            src = _fit_multiple(img.convert("RGB"), max_dim=int(max_res), multiple=8)
            cond = _preprocess_control_image(src, mode_name, low_t, high_t, skip_preproc, logger)

            key = (base_id, cn_id)
            if key not in pipe_cache:
                pipe_cache.clear()
                _clear_cuda()
                logger.step(f"Loading ControlNet ({cn_id}) + {base_id}...")
                cn = ControlNetModel.from_pretrained(cn_id, torch_dtype=dtype)
                pipe = StableDiffusionControlNetPipeline.from_pretrained(
                    base_id, controlnet=cn, torch_dtype=dtype, safety_checker=None
                )
                pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
                _optimize_diffusers_pipe(pipe, device, "model_offload")
                pipe_cache[key] = pipe
                logger.ok("ControlNet pipeline ready.")
            pipe = pipe_cache[key]

            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            gen = torch.Generator(device="cpu").manual_seed(used_seed)
            logger.step(f"Generating {cond.width}x{cond.height} ({mode_name}, scale={cn_scale:.2f}, steps={steps})...")
            res = pipe(
                prompt=prompt.strip(),
                negative_prompt=neg_prompt.strip() or None,
                image=cond,
                num_inference_steps=int(steps),
                guidance_scale=float(cfg),
                controlnet_conditioning_scale=float(cn_scale),
                control_guidance_start=float(start_g),
                control_guidance_end=float(end_g),
                generator=gen,
            ).images[0]
            out_path = _save_image(res, out_dir, "controlnet")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated in {elapsed:.1f}s (seed={used_seed}) -> {out_path.name}")
            return cond, res, str(out_path), f"**✓ {mode_name} · Seed `{used_seed}` · {elapsed:.1f}s** (`{out_path.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"ControlNet failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · ControlNet Multi-Mode Studio") as demo:
        render_studio_header(
            "ControlNet Multi-Mode Guided Generation Studio",
            "Structure-locked image generation using Canny, Depth, Scribble, Lineart, SoftEdge, or OpenPose guidance with live control-map preview.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["6 ControlNet Modes", "UniPC Fast Sampler"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Structure Reference Image", height=280)
                with gr.Row():
                    mode_dd = gr.Dropdown(list(_CN_MODES.keys()), value="Canny Edges", label="ControlNet Mode")
                    base_dd = gr.Dropdown(list(_CN_BASES.keys()), value=list(_CN_BASES.keys())[0], label="Base Checkpoint")
                prompt_tb = gr.Textbox(
                    label="Prompt",
                    lines=2,
                    value="Architectural photography, ultra-detailed cyberpunk neon street, dramatic lighting, 8k",
                )
                neg_tb = gr.Textbox(label="Negative Prompt", value="lowres, blurry, ugly, deformed, watermark")
                with gr.Row():
                    scale_sl = gr.Slider(0.1, 2.0, value=1.0, step=0.05, label="ControlNet Weight")
                    steps_sl = gr.Slider(10, 50, value=25, step=1, label="Steps")
                    cfg_sl = gr.Slider(1.0, 15.0, value=7.5, step=0.5, label="CFG Scale")
                with gr.Accordion("Preprocessor & Guidance Window", open=False):
                    with gr.Row():
                        start_sl = gr.Slider(0.0, 0.5, value=0.0, step=0.05, label="Guidance Start")
                        end_sl = gr.Slider(0.5, 1.0, value=1.0, step=0.05, label="Guidance End")
                    with gr.Row():
                        low_sl = gr.Slider(10, 200, value=100, step=5, label="Canny Low Threshold")
                        high_sl = gr.Slider(50, 300, value=200, step=5, label="Canny High Threshold")
                    with gr.Row():
                        res_dd = gr.Dropdown([512, 640, 768], value=640, label="Max Resolution")
                        seed_num = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                    skip_cb = gr.Checkbox(value=False, label="Input is Already a Control Map (Skip Preprocessor)")
                with gr.Row():
                    btn_prev = gr.Button("◎ Preview Control Map", size="lg")
                    btn_gen = gr.Button("✦ Generate Guided Image", variant="primary", size="lg")
            with gr.Column(scale=6):
                with gr.Row():
                    cond_out = gr.Image(type="pil", label="Conditioning Control Map", height=320)
                    gen_out = gr.Image(type="pil", label="Generated Output", height=320)
                status_md = gr.Markdown("Upload an image, preview the control map, then click **✦ Generate Guided Image**.")
                file_out = gr.File(label="Download PNG")
        log_box = render_live_log_panel(logger, out_dir)
        btn_prev.click(preview_cond, [img_in, mode_dd, low_sl, high_sl, skip_cb], [cond_out, status_md, log_box])
        btn_gen.click(
            generate,
            [img_in, prompt_tb, neg_tb, mode_dd, base_dd, scale_sl, start_sl, end_sl, steps_sl, cfg_sl, low_sl, high_sl, skip_cb, res_dd, seed_num],
            [cond_out, gen_out, file_out, status_md, log_box],
        )
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 3. FLUX.1 Schnell 8GB Studio (Shuttle-3.1 Ungated / FLUX.1-Lite 8B / Official Schnell)
# ═══════════════════════════════════════════════════════════════════════════════

_FLUX_MODELS: dict[str, tuple[str, int, float]] = {
    "Shuttle-3.1 Aesthetic (4-Step FLUX Schnell · Ungated)": ("shuttleai/shuttle-3.1-aesthetic", 4, 3.5),
    "FLUX.1-Lite 8B Alpha (Compact 8 GB Friendly · Ungated)": ("Freepik/flux.1-lite-8B", 22, 3.5),
    "Shuttle-3 Diffusion (4-Step FLUX Schnell · Ungated)": ("shuttleai/shuttle-3-diffusion", 4, 3.5),
    "Official FLUX.1-schnell (Requires HF Token in Settings)": ("black-forest-labs/FLUX.1-schnell", 4, 0.0),
}

_FLUX_ASPECTS: dict[str, tuple[int, int]] = {
    "1:1 Square (1024×1024)": (1024, 1024),
    "1:1 Fast (768×768)": (768, 768),
    "16:9 Widescreen (1280×720)": (1280, 720),
    "9:16 Portrait (720×1280)": (720, 1280),
    "4:3 Classic (1024×768)": (1024, 768),
    "3:2 Photo (1152×768)": (1152, 768),
}


def _launch_flux_schnell(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from diffusers import FluxPipeline

    logger = StudioLogger("FLUX.1 Schnell 8GB Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    vram_gb = 0.0
    if is_cuda:
        try:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        except Exception:
            pass
    default_mem = "sequential" if (is_cuda and vram_gb < 11.5) else "model_offload"
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe_cache: dict[tuple[str, str], Any] = {}

    def on_model_change(label: str):
        _, rec_steps, rec_cfg = _FLUX_MODELS[label]
        return rec_steps, rec_cfg

    def generate(prompt: str, model_label: str, aspect: str, steps: int, guidance: float, mem_mode: str, seed: int):
        if not prompt.strip():
            return None, None, "Enter a prompt.", logger.text()
        try:
            t0 = time.perf_counter()
            model_id, _, _ = _FLUX_MODELS[model_label]
            key = (model_id, mem_mode)
            if key not in pipe_cache:
                pipe_cache.clear()
                _clear_cuda()
                dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device == "cuda" else torch.float32)
                logger.step(f"Loading {model_id} ({dtype}, memory={mem_mode}) — first run downloads ~16-23 GB weights...")
                pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=dtype)
                _optimize_diffusers_pipe(pipe, device, mem_mode)
                pipe_cache[key] = pipe
                logger.ok(f"FLUX pipeline ready ({mem_mode}).")
            pipe = pipe_cache[key]
            w, h = _FLUX_ASPECTS[aspect]
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            gen = torch.Generator(device="cpu").manual_seed(used_seed)
            logger.step(f"Synthesizing {w}x{h} FLUX image ({steps} steps, guidance={guidance}, seed={used_seed})...")
            img = pipe(
                prompt=prompt.strip(),
                width=w,
                height=h,
                num_inference_steps=int(steps),
                guidance_scale=float(guidance),
                max_sequence_length=256,
                generator=gen,
            ).images[0]
            out_path = _save_image(img, out_dir, "flux-schnell")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated FLUX image in {elapsed:.1f}s (seed={used_seed}) -> {out_path.name}")
            return img, str(out_path), f"**✓ {w}×{h} · {steps} steps · Seed `{used_seed}` · {elapsed:.1f}s** (`{out_path.name}`)", logger.text()
        except Exception as exc:
            hint = ""
            if "401" in str(exc) or "gated" in str(exc).lower():
                hint = " — Tip: Use the ungated Shuttle-3.1 / FLUX.1-Lite preset, or add your HuggingFace Token in LocalSpace Tab 5 (Settings)."
            logger.error(f"FLUX generation failed: {exc}{hint}", exc)
            return None, None, f"**✖ Error:** `{exc}`{hint}", logger.text()

    with make_blocks("LocalSpace · FLUX.1 Schnell 8GB Studio") as demo:
        render_studio_header(
            "FLUX.1 Schnell & FLUX.1-Lite 8 GB Studio",
            "Photorealistic 4-step FLUX generation tuned for 8 GB VRAM + 32 GB RAM via sequential CPU offload and tiled VAE — zero gating required.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=[f"Auto VRAM Mode: {default_mem}", "BF16 + Tiled VAE"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                prompt_tb = gr.Textbox(
                    label="Prompt",
                    lines=4,
                    value="Cinematic photograph of a cozy Tokyo vinyl listening bar at night, warm tungsten lamps, rain on glass window, Leica M11 35mm f/1.4, subtle film grain",
                )
                model_dd = gr.Dropdown(list(_FLUX_MODELS.keys()), value=list(_FLUX_MODELS.keys())[0], label="FLUX Model Variant")
                aspect_dd = gr.Dropdown(list(_FLUX_ASPECTS.keys()), value="1:1 Square (1024×1024)", label="Aspect Ratio & Resolution")
                with gr.Row():
                    steps_sl = gr.Slider(1, 30, value=4, step=1, label="Inference Steps")
                    cfg_sl = gr.Slider(0.0, 7.0, value=3.5, step=0.5, label="Guidance Scale (0.0 for Official Schnell)")
                with gr.Row():
                    mem_dd = gr.Dropdown(
                        [("Sequential Offload (8 GB VRAM Safe)", "sequential"), ("Model Offload (12+ GB VRAM)", "model_offload"), ("Full GPU (24+ GB VRAM)", "full")],
                        value=default_mem,
                        label="VRAM Offload Strategy",
                    )
                    seed_num = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                btn = gr.Button("✦ Generate FLUX Image", variant="primary", size="lg")
            with gr.Column(scale=6):
                img_out = gr.Image(type="pil", label="FLUX Output", height=480)
                status_md = gr.Markdown("Ready — default Shuttle-3.1 runs in 4 steps with zero HF login.")
                file_out = gr.File(label="Download PNG")
        log_box = render_live_log_panel(logger, out_dir)
        model_dd.change(on_model_change, [model_dd], [steps_sl, cfg_sl])
        btn.click(generate, [prompt_tb, model_dd, aspect_dd, steps_sl, cfg_sl, mem_dd, seed_num], [img_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 4. ByteDance SDXL-Lightning (2/4/8-step) & Img2Img Studio
# ═══════════════════════════════════════════════════════════════════════════════

_SDXL_LIGHTNING_CKPTS: dict[str, tuple[str, int]] = {
    "SDXL-Lightning 4-Step (Best Speed/Quality)": ("sdxl_lightning_4step_unet.safetensors", 4),
    "SDXL-Lightning 8-Step (Maximum Detail)": ("sdxl_lightning_8step_unet.safetensors", 8),
    "SDXL-Lightning 2-Step (Ultra-Fast Draft)": ("sdxl_lightning_2step_unet.safetensors", 2),
}


def _launch_sdxl_lightning(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from diffusers import (
        EulerDiscreteScheduler,
        StableDiffusionXLImg2ImgPipeline,
        StableDiffusionXLPipeline,
        UNet2DConditionModel,
    )
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    logger = StudioLogger("SDXL-Lightning Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe_cache: dict[str, Any] = {}

    def _get_pipes(variant_label: str):
        ckpt_name, _ = _SDXL_LIGHTNING_CKPTS[variant_label]
        if ckpt_name not in pipe_cache:
            pipe_cache.clear()
            _clear_cuda()
            base = "stabilityai/stable-diffusion-xl-base-1.0"
            logger.step(f"Downloading/loading ByteDance/SDXL-Lightning ({ckpt_name}) + SDXL base...")
            unet = UNet2DConditionModel.from_config(base, subfolder="unet").to(dtype=dtype)
            unet_file = hf_hub_download("ByteDance/SDXL-Lightning", ckpt_name)
            unet.load_state_dict(load_file(unet_file, device="cpu"))
            kw: dict[str, Any] = {"unet": unet, "torch_dtype": dtype}
            if device == "cuda":
                kw["variant"] = "fp16"
            t2i = StableDiffusionXLPipeline.from_pretrained(base, **kw)
            t2i.scheduler = EulerDiscreteScheduler.from_config(t2i.scheduler.config, timestep_spacing="trailing")
            _optimize_diffusers_pipe(t2i, device, "model_offload")
            i2i = StableDiffusionXLImg2ImgPipeline(**t2i.components)
            _optimize_diffusers_pipe(i2i, device, "model_offload")
            pipe_cache[ckpt_name] = (t2i, i2i)
            logger.ok(f"SDXL-Lightning ({ckpt_name}) ready.")
        return pipe_cache[ckpt_name]

    def on_variant_change(label: str):
        return _SDXL_LIGHTNING_CKPTS[label][1]

    def run_t2i(prompt: str, neg: str, variant: str, aspect: str, steps: int, cfg: float, count: int, seed: int):
        if not prompt.strip():
            return [], None, "Enter a prompt.", logger.text()
        try:
            t0 = time.perf_counter()
            t2i, _ = _get_pipes(variant)
            w, h = _FLUX_ASPECTS[aspect]
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            imgs: list[Any] = []
            saved: list[str] = []
            for i in range(int(count)):
                gen = torch.Generator(device="cpu").manual_seed(used_seed + i)
                logger.step(f"Generating {i + 1}/{count} ({w}x{h}, {steps} steps, seed={used_seed + i})...")
                im = t2i(
                    prompt=prompt.strip(),
                    negative_prompt=neg.strip() or None,
                    width=w,
                    height=h,
                    num_inference_steps=int(steps),
                    guidance_scale=float(cfg),
                    generator=gen,
                ).images[0]
                imgs.append(im)
                saved.append(str(_save_image(im, out_dir, f"sdxl-lightning-{i + 1}")))
            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated {len(imgs)} image(s) in {elapsed:.1f}s")
            return imgs, saved[-1], f"**✓ {len(imgs)} image(s) in {elapsed:.1f}s · Base Seed `{used_seed}`**", logger.text()
        except Exception as exc:
            logger.error(f"SDXL-Lightning failed: {exc}", exc)
            return [], None, f"**✖ Error:** `{exc}`", logger.text()

    def run_i2i(init_img, prompt: str, neg: str, variant: str, strength: float, steps: int, cfg: float, seed: int):
        if init_img is None or not prompt.strip():
            return None, None, "Upload an input image and enter a prompt.", logger.text()
        try:
            t0 = time.perf_counter()
            _, i2i = _get_pipes(variant)
            src = _fit_multiple(init_img.convert("RGB"), max_dim=1024, multiple=8)
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            gen = torch.Generator(device="cpu").manual_seed(used_seed)
            eff_steps = max(4, int(round(int(steps) / max(0.2, float(strength)))))
            logger.step(f"Img2Img {src.width}x{src.height} (strength={strength:.2f}, steps={eff_steps})...")
            im = i2i(
                prompt=prompt.strip(),
                negative_prompt=neg.strip() or None,
                image=src,
                strength=float(strength),
                num_inference_steps=eff_steps,
                guidance_scale=float(cfg),
                generator=gen,
            ).images[0]
            out_path = _save_image(im, out_dir, "sdxl-lightning-i2i")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Img2Img finished in {elapsed:.1f}s -> {out_path.name}")
            return im, str(out_path), f"**✓ Seed `{used_seed}` · {elapsed:.1f}s** (`{out_path.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"SDXL-Lightning Img2Img failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · SDXL-Lightning Studio") as demo:
        render_studio_header(
            "ByteDance SDXL-Lightning 2/4/8-Step Studio",
            "Full 1024×1024 SDXL image generation & Img2Img in 2 to 8 steps using distilled Lightning UNets + Euler Trailing scheduler.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["8 GB VRAM Model Offload + Tiled VAE"],
        )
        with gr.Tabs():
            with gr.Tab("Text-to-Image"), gr.Row():
                with gr.Column(scale=5):
                    p_tb = gr.Textbox(
                        label="Prompt",
                        lines=3,
                        value="Majestic bioluminescent jellyfish floating above an ancient sunken cathedral, volumetric underwater rays, hyperdetailed concept art",
                    )
                    n_tb = gr.Textbox(label="Negative Prompt (effective when CFG > 0)", value="blurry, lowres, watermark")
                    var_dd = gr.Dropdown(list(_SDXL_LIGHTNING_CKPTS.keys()), value=list(_SDXL_LIGHTNING_CKPTS.keys())[0], label="Lightning UNet")
                    asp_dd = gr.Dropdown(list(_FLUX_ASPECTS.keys()), value="1:1 Square (1024×1024)", label="Resolution")
                    with gr.Row():
                        st_sl = gr.Slider(2, 12, value=4, step=1, label="Steps")
                        cfg_sl = gr.Slider(0.0, 4.0, value=0.0, step=0.5, label="CFG (0.0 Official Lightning)")
                    with gr.Row():
                        cnt_sl = gr.Slider(1, 4, value=1, step=1, label="Batch Count")
                        sd_num = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                    btn_t2i = gr.Button("⚡ Generate with SDXL-Lightning", variant="primary", size="lg")
                with gr.Column(scale=6):
                    gal_out = gr.Gallery(label="Generated Images", columns=2, height=440)
                    st_md = gr.Markdown("")
                    f_out = gr.File(label="Download Latest PNG")
            with gr.Tab("Image-to-Image"), gr.Row():
                with gr.Column(scale=5):
                    i2i_in = gr.Image(type="pil", label="Initial Image", height=280)
                    i2i_p = gr.Textbox(label="Prompt", lines=2, value="Studio Ghibli hand-painted anime illustration, lush sunlight")
                    i2i_n = gr.Textbox(label="Negative Prompt", value="blurry, distorted")
                    i2i_var = gr.Dropdown(list(_SDXL_LIGHTNING_CKPTS.keys()), value=list(_SDXL_LIGHTNING_CKPTS.keys())[0], label="Lightning UNet")
                    with gr.Row():
                        i2i_str = gr.Slider(0.2, 0.95, value=0.6, step=0.05, label="Denoise Strength")
                        i2i_st = gr.Slider(2, 10, value=4, step=1, label="Target Steps")
                        i2i_cfg = gr.Slider(0.0, 3.0, value=0.0, step=0.5, label="CFG")
                        i2i_sd = gr.Number(value=-1, precision=0, label="Seed")
                    btn_i2i = gr.Button("⚡ Restyle Image", variant="primary", size="lg")
                with gr.Column(scale=6):
                    i2i_out = gr.Image(type="pil", label="Restyled Result", height=440)
                    i2i_md = gr.Markdown("")
                    i2i_file = gr.File(label="Download PNG")

        log_box = render_live_log_panel(logger, out_dir)
        var_dd.change(on_variant_change, [var_dd], [st_sl])
        btn_t2i.click(run_t2i, [p_tb, n_tb, var_dd, asp_dd, st_sl, cfg_sl, cnt_sl, sd_num], [gal_out, f_out, st_md, log_box])
        btn_i2i.click(run_i2i, [i2i_in, i2i_p, i2i_n, i2i_var, i2i_str, i2i_st, i2i_cfg, i2i_sd], [i2i_out, i2i_file, i2i_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Classic VoC Neural Style Transfer (VGG19 Gatys) & DeepDream Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_neural_style(args: argparse.Namespace) -> int:
    import gradio as gr
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import models, transforms

    logger = StudioLogger("Neural Style & DeepDream Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    has_slider = hasattr(gr, "ImageSlider")
    vgg_cache: dict[str, Any] = {}

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def _get_vgg():
        if "vgg19" not in vgg_cache:
            logger.step("Loading VGG19 pretrained convolutional backbone (downloads once ~550 MB)...")
            feats = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.eval().to(device)
            for p in feats.parameters():
                p.requires_grad_(False)
            vgg_cache["vgg19"] = feats
            logger.ok("VGG19 backbone ready.")
        return vgg_cache["vgg19"]

    def _pil_to_t(pil_img: Image.Image, max_size: int) -> torch.Tensor:
        w, h = pil_img.size
        scale = min(1.0, float(max_size) / max(w, h))
        img = pil_img.convert("RGB").resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.Resampling.LANCZOS)
        return transforms.ToTensor()(img).unsqueeze(0).to(device)

    def _t_to_pil(t: torch.Tensor) -> Image.Image:
        arr = (t.detach().squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(arr)

    def _gram(x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        f = x.view(b * c, h * w)
        return torch.mm(f, f.t()) / float(b * c * h * w)

    def _preserve_colors(content_pil: Image.Image, stylized_pil: Image.Image) -> Image.Image:
        c_ycbcr = np.array(content_pil.resize(stylized_pil.size, Image.Resampling.LANCZOS).convert("YCbCr"))
        s_ycbcr = np.array(stylized_pil.convert("YCbCr"))
        merged = np.stack([s_ycbcr[:, :, 0], c_ycbcr[:, :, 1], c_ycbcr[:, :, 2]], axis=-1)
        return Image.fromarray(merged, mode="YCbCr").convert("RGB")

    def run_nst(
        content_img,
        style_img,
        max_size: int,
        iterations: int,
        style_weight: float,
        content_weight: float,
        tv_weight: float,
        lr: float,
        preserve_color: bool,
        progress=gr.Progress(track_tqdm=False),
    ):
        if content_img is None or style_img is None:
            return None, None, None, "Upload BOTH a Content photo and a Style artwork.", logger.text()
        try:
            t0 = time.perf_counter()
            vgg = _get_vgg()
            m, s = mean.to(device), std.to(device)
            content_t = _pil_to_t(content_img, int(max_size))
            style_t = _pil_to_t(style_img, int(max_size))
            content_layers = {21}  # conv4_2
            style_layers = {0, 5, 10, 19, 28}  # conv1_1..conv5_1

            def extract(x: torch.Tensor):
                x = (x - m) / s
                feats = {}
                for idx, layer in enumerate(vgg):
                    x = layer(x)
                    if idx in content_layers or idx in style_layers:
                        feats[idx] = x
                    if idx >= 28:
                        break
                return feats

            with torch.no_grad():
                c_targets = {k: v.detach() for k, v in extract(content_t).items() if k in content_layers}
                s_targets = {k: _gram(v).detach() for k, v in extract(style_t).items() if k in style_layers}

            target = content_t.clone().requires_grad_(True)
            opt = torch.optim.Adam([target], lr=float(lr))
            total_it = int(iterations)
            logger.step(f"Running Gatys VGG19 Style Transfer ({content_t.shape[3]}x{content_t.shape[2]}, {total_it} iters)...")
            for step in range(1, total_it + 1):
                opt.zero_grad()
                feats = extract(target.clamp(0, 1))
                c_loss = sum(F.mse_loss(feats[k], c_targets[k]) for k in content_layers)
                s_loss = sum(F.mse_loss(_gram(feats[k]), s_targets[k]) for k in style_layers)
                tv_loss = (
                    torch.mean(torch.abs(target[:, :, :, :-1] - target[:, :, :, 1:]))
                    + torch.mean(torch.abs(target[:, :, :-1, :] - target[:, :, 1:, :]))
                )
                loss = float(content_weight) * c_loss + float(style_weight) * s_loss + float(tv_weight) * tv_loss
                loss.backward()
                opt.step()
                with torch.no_grad():
                    target.clamp_(0, 1)
                if step % max(1, total_it // 10) == 0 or step == total_it:
                    msg = f"NST iter {step}/{total_it} · loss={loss.item():.2f}"
                    logger.progress(msg)
                    progress(step / total_it, desc=msg)

            res_pil = _t_to_pil(target)
            if preserve_color:
                res_pil = _preserve_colors(content_img.convert("RGB"), res_pil)
            out_path = _save_image(res_pil, out_dir, "neural-style")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Style Transfer finished in {elapsed:.1f}s -> {out_path.name}")
            src_disp = content_img.convert("RGB").resize(res_pil.size)
            slider_val = (src_disp, res_pil) if has_slider else res_pil
            return slider_val, res_pil, str(out_path), f"**✓ Stylized in {elapsed:.1f}s ({res_pil.width}×{res_pil.height})** (`{out_path.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"Neural Style Transfer failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    _DREAM_LAYERS = {
        "Texture Swirls (conv3_3 · idx 14)": 14,
        "Geometric Patterns (conv4_1 · idx 19)": 19,
        "Eyes & Organic Motifs (conv4_3 · idx 23)": 23,
        "Deep Hallucinations (conv5_1 · idx 28)": 28,
        "Psychedelic Max (conv5_3 · idx 32)": 32,
    }

    def run_deepdream(
        img,
        layer_label: str,
        octaves: int,
        octave_scale: float,
        iters_per_oct: int,
        step_size: float,
        max_size: int,
        progress=gr.Progress(track_tqdm=False),
    ):
        if img is None:
            return None, None, "Upload an image for DeepDream.", logger.text()
        try:
            t0 = time.perf_counter()
            vgg = _get_vgg()
            m, s = mean.to(device), std.to(device)
            target_idx = _DREAM_LAYERS[layer_label]
            base_t = _pil_to_t(img, int(max_size))
            _, _, h0, w0 = base_t.shape
            n_oct = int(octaves)
            logger.step(f"Running DeepDream ({layer_label}, {n_oct} octaves × {iters_per_oct} iters)...")

            # Build octave pyramid from small to full resolution
            shapes = [
                (max(64, int(h0 / (float(octave_scale) ** i))), max(64, int(w0 / (float(octave_scale) ** i))))
                for i in reversed(range(n_oct))
            ]
            dream_t = F.interpolate(base_t, size=shapes[0], mode="bilinear", align_corners=False)
            total_steps = n_oct * int(iters_per_oct)
            done = 0
            for oi, (oh, ow) in enumerate(shapes):
                if oi > 0:
                    orig_prev = F.interpolate(base_t, size=shapes[oi - 1], mode="bilinear", align_corners=False)
                    detail = dream_t - orig_prev
                    detail_up = F.interpolate(detail, size=(oh, ow), mode="bilinear", align_corners=False)
                    orig_cur = F.interpolate(base_t, size=(oh, ow), mode="bilinear", align_corners=False)
                    dream_t = (orig_cur + detail_up).clamp(0, 1)

                for _ in range(int(iters_per_oct)):
                    shift_y = int(torch.randint(-16, 17, (1,)).item())
                    shift_x = int(torch.randint(-16, 17, (1,)).item())
                    rolled = torch.roll(dream_t, shifts=(shift_y, shift_x), dims=(2, 3)).detach().requires_grad_(True)
                    x = (rolled - m) / s
                    for idx, layer in enumerate(vgg):
                        x = layer(x)
                        if idx == target_idx:
                            break
                    loss = x.norm()
                    loss.backward()
                    grad = rolled.grad
                    assert grad is not None
                    grad = grad / (grad.std() + 1e-8)
                    with torch.no_grad():
                        rolled = (rolled + float(step_size) * grad).clamp(0, 1)
                        dream_t = torch.roll(rolled, shifts=(-shift_y, -shift_x), dims=(2, 3))
                    done += 1
                msg = f"DeepDream octave {oi + 1}/{n_oct} ({ow}x{oh})"
                logger.progress(msg)
                progress(done / max(1, total_steps), desc=msg)

            res_pil = _t_to_pil(dream_t)
            out_path = _save_image(res_pil, out_dir, "deepdream")
            elapsed = time.perf_counter() - t0
            logger.ok(f"DeepDream finished in {elapsed:.1f}s -> {out_path.name}")
            return res_pil, str(out_path), f"**✓ DeepDream complete in {elapsed:.1f}s** (`{out_path.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"DeepDream failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Neural Style & DeepDream (VoC)") as demo:
        render_studio_header(
            "Visions of Chaos Classic — Neural Style Transfer & DeepDream Studio",
            "Pure-PyTorch VGG19 Gatys Neural Style Transfer (with YCbCr color preservation) and multi-octave DeepDream feature amplifier.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["VoC Classic", "< 2 GB VRAM"],
        )
        with gr.Tabs():
            with gr.Tab("Neural Style Transfer (Gatys VGG19)"), gr.Row():
                with gr.Column(scale=5):
                    with gr.Row():
                        c_in = gr.Image(type="pil", label="Content Photo", height=240)
                        s_in = gr.Image(type="pil", label="Style Artwork", height=240)
                    with gr.Row():
                        max_sl = gr.Slider(256, 1280, value=640, step=64, label="Max Output Edge (px)")
                        iter_sl = gr.Slider(50, 600, value=220, step=10, label="Optimization Steps")
                    with gr.Row():
                        sw_sl = gr.Slider(1e3, 1e6, value=1e5, step=1e4, label="Style Weight")
                        cw_sl = gr.Slider(0.1, 10.0, value=1.0, step=0.1, label="Content Weight")
                    with gr.Row():
                        tv_sl = gr.Slider(0.0, 20.0, value=2.0, step=0.5, label="Smoothness (TV Weight)")
                        lr_sl = gr.Slider(0.005, 0.08, value=0.025, step=0.005, label="Learning Rate")
                    col_cb = gr.Checkbox(value=False, label="Preserve Original Photo Colors (Luminance-Only Style)")
                    btn_nst = gr.Button("✦ Transfer Style", variant="primary", size="lg")
                with gr.Column(scale=6):
                    if has_slider:
                        nst_cmp = gr.ImageSlider(label="Before / After Comparison", height=400)
                    else:
                        nst_cmp = gr.Image(type="pil", label="Stylized Result", height=400)
                    nst_md = gr.Markdown("")
                    with gr.Row():
                        nst_full = gr.Image(type="pil", label="Full Result", height=200)
                        nst_file = gr.File(label="Download PNG")

            with gr.Tab("DeepDream Explorer"), gr.Row():
                with gr.Column(scale=5):
                    dd_in = gr.Image(type="pil", label="Input Image", height=280)
                    dd_layer = gr.Dropdown(list(_DREAM_LAYERS.keys()), value="Eyes & Organic Motifs (conv4_3 · idx 23)", label="Target VGG19 Layer")
                    with gr.Row():
                        dd_oct = gr.Slider(1, 6, value=4, step=1, label="Octaves")
                        dd_sc = gr.Slider(1.1, 1.8, value=1.4, step=0.05, label="Octave Scale")
                    with gr.Row():
                        dd_it = gr.Slider(5, 60, value=20, step=1, label="Iterations / Octave")
                        dd_step = gr.Slider(0.005, 0.06, value=0.02, step=0.005, label="Dream Strength (Step Size)")
                    dd_max = gr.Slider(256, 1280, value=768, step=64, label="Max Edge (px)")
                    btn_dd = gr.Button("🌀 Run DeepDream", variant="primary", size="lg")
                with gr.Column(scale=6):
                    dd_out = gr.Image(type="pil", label="DeepDream Result", height=440)
                    dd_md = gr.Markdown("")
                    dd_file = gr.File(label="Download PNG")

        log_box = render_live_log_panel(logger, out_dir)
        btn_nst.click(run_nst, [c_in, s_in, max_sl, iter_sl, sw_sl, cw_sl, tv_sl, lr_sl, col_cb], [nst_cmp, nst_full, nst_file, nst_md, log_box])
        btn_dd.click(run_deepdream, [dd_in, dd_layer, dd_oct, dd_sc, dd_it, dd_step, dd_max], [dd_out, dd_file, dd_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 6. PBR & Seamless Texture Studio (Circular Conv2d Tiling + Marigold PBR Maps)
# ═══════════════════════════════════════════════════════════════════════════════

def _patch_circular_conv2d(model: Any, enabled: bool = True) -> int:
    import torch.nn as nn

    mode = "circular" if enabled else "zeros"
    count = 0
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            module.padding_mode = mode
            count += 1
    return count


def _make_tiled_preview(img: Any, repeats: int = 2) -> Any:
    from PIL import Image

    w, h = img.size
    canvas = Image.new("RGB", (w * repeats, h * repeats))
    for r in range(repeats):
        for c in range(repeats):
            canvas.paste(img, (c * w, r * h))
    return canvas


def _launch_pbr_texture(args: argparse.Namespace) -> int:
    import gradio as gr
    import numpy as np
    import torch
    from PIL import Image

    logger = StudioLogger("PBR & Seamless Texture Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Any] = {}

    _TEX_MODELS = {
        "SDXL-Turbo (Fast 4-Step 512–768px)": ("stabilityai/sdxl-turbo", 4, 0.0),
        "SD-Turbo (Ultra-Fast 4-Step 512px)": ("stabilityai/sd-turbo", 4, 0.0),
        "Realistic Vision V5.1 (Detailed 25-Step)": ("SG161222/Realistic_Vision_V5.1_noVAE", 25, 7.5),
    }

    def gen_seamless(prompt: str, neg: str, model_label: str, size: int, steps: int, cfg: float, seamless: bool, seed: int):
        if not prompt.strip():
            return None, None, None, "Enter a material/texture description.", logger.text()
        try:
            from diffusers import AutoPipelineForText2Image

            t0 = time.perf_counter()
            model_id, _, _ = _TEX_MODELS[model_label]
            if ("tex", model_id) not in cache:
                cache.clear()
                _clear_cuda()
                logger.step(f"Loading texture generator {model_id}...")
                kw: dict[str, Any] = {"torch_dtype": dtype}
                if device == "cuda" and "xl" in model_id.lower():
                    kw["variant"] = "fp16"
                try:
                    pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kw)
                except Exception:
                    kw.pop("variant", None)
                    pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kw)
                _optimize_diffusers_pipe(pipe, device, "model_offload")
                cache[("tex", model_id)] = pipe
                logger.ok(f"Loaded {model_id}")
            pipe = cache[("tex", model_id)]
            n_u = _patch_circular_conv2d(pipe.unet, enabled=bool(seamless))
            n_v = _patch_circular_conv2d(pipe.vae, enabled=bool(seamless))
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            gen = torch.Generator(device="cpu").manual_seed(used_seed)
            logger.step(f"Generating {size}x{size} {'seamless ' if seamless else ''}texture (patched {n_u + n_v} Conv2d layers)...")
            img = pipe(
                prompt=f"{prompt.strip()}, top-down flat orthographic PBR surface texture, even lighting, high detail",
                negative_prompt=(neg.strip() or None) if float(cfg) > 0 else None,
                width=int(size),
                height=int(size),
                num_inference_steps=int(steps),
                guidance_scale=float(cfg),
                generator=gen,
            ).images[0]
            tiled = _make_tiled_preview(img, 2)
            out_path = _save_image(img, out_dir, "seamless-texture")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Texture generated in {elapsed:.1f}s -> {out_path.name}")
            return img, tiled, str(out_path), f"**✓ {size}×{size} {'Seamless' if seamless else 'Standard'} · Seed `{used_seed}` · {elapsed:.1f}s**", logger.text()
        except Exception as exc:
            logger.error(f"Seamless texture failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    def extract_pbr(img, steps: int, ensemble: int):
        if img is None:
            return [], None, "Upload a texture or surface photo first.", logger.text()
        try:
            from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline

            t0 = time.perf_counter()
            rgb = img.convert("RGB")
            logger.step("Extracting Albedo, Roughness & Metallicity via Marigold IID Appearance v1.1...")
            if "pbr_app" not in cache:
                cache.clear()
                _clear_cuda()
                kw = {"torch_dtype": dtype, "variant": "fp16"} if device == "cuda" else {"torch_dtype": dtype}
                p_app = MarigoldIntrinsicsPipeline.from_pretrained("prs-eth/marigold-iid-appearance-v1-1", **kw)
                _optimize_diffusers_pipe(p_app, device, "model_offload")
                cache["pbr_app"] = p_app
            out_app = cache["pbr_app"](rgb, num_inference_steps=int(steps), ensemble_size=int(ensemble))
            vis_app = cache["pbr_app"].image_processor.visualize_intrinsics(out_app.prediction, cache["pbr_app"].target_properties)[0]

            logger.step("Extracting Surface Normal Map via Marigold Normals v1.1...")
            if "pbr_norm" not in cache:
                kw = {"torch_dtype": dtype, "variant": "fp16"} if device == "cuda" else {"torch_dtype": dtype}
                p_norm = MarigoldNormalsPipeline.from_pretrained("prs-eth/marigold-normals-v1-1", **kw)
                _optimize_diffusers_pipe(p_norm, device, "model_offload")
                cache["pbr_norm"] = p_norm
            out_norm = cache["pbr_norm"](rgb, num_inference_steps=int(steps), ensemble_size=int(ensemble))
            normal_pil = cache["pbr_norm"].image_processor.visualize_normals(out_norm.prediction)[0]

            # Derive Height / AO grayscale from normal Z + albedo luminance for Blender/Unreal completeness
            albedo_pil = vis_app.get("albedo", rgb)
            rough_pil = vis_app.get("roughness")
            metal_pil = vis_app.get("metallicity")
            gray = np.array(albedo_pil.convert("L"), dtype=np.float32)
            height_pil = Image.fromarray(((gray - gray.min()) / max(1.0, float(gray.max() - gray.min())) * 255.0).astype(np.uint8))

            maps: list[tuple[Image.Image, str]] = [("Albedo", albedo_pil), ("Normal", normal_pil)]
            if rough_pil is not None:
                maps.append(("Roughness", rough_pil))
            if metal_pil is not None:
                maps.append(("Metallicity", metal_pil))
            maps.append(("Height (Derived)", height_pil))

            zip_path = out_dir / f"pbr-material-pack-{_stamp()}.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for label, mimg in maps:
                    buf = io.BytesIO()
                    mimg.save(buf, format="PNG")
                    zf.writestr(f"{label.lower().split()[0]}.png", buf.getvalue())

            elapsed = time.perf_counter() - t0
            logger.ok(f"Extracted {len(maps)} PBR maps in {elapsed:.1f}s -> {zip_path.name}")
            gallery = [(mimg, label) for label, mimg in maps]
            return gallery, str(zip_path), f"**✓ Extracted {len(maps)} PBR Maps in {elapsed:.1f}s** (`{zip_path.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"PBR extraction failed: {exc}", exc)
            return [], None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · PBR & Seamless Texture Studio") as demo:
        render_studio_header(
            "PBR & Seamless Tileable Texture Studio",
            "Generate 100% seamless tileable 3D textures via circular-padding diffusion AND extract Albedo, Normal, Roughness, Metallic & Height maps ready for Blender / Unreal / Unity.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["2×2 Seam Preview", "ZIP PBR Export"],
        )
        with gr.Tabs():
            with gr.Tab("1 · Seamless Texture Generator"), gr.Row():
                with gr.Column(scale=5):
                    tp_tb = gr.Textbox(label="Material / Texture Prompt", lines=2, value="Mossy weathered medieval cobblestone floor with subtle damp cracks")
                    tn_tb = gr.Textbox(label="Negative Prompt", value="perspective, shadows, borders, watermark")
                    tm_dd = gr.Dropdown(list(_TEX_MODELS.keys()), value=list(_TEX_MODELS.keys())[0], label="Generator Model")
                    with gr.Row():
                        ts_dd = gr.Dropdown([512, 768, 1024], value=512, label="Tile Resolution")
                        tst_sl = gr.Slider(1, 35, value=4, step=1, label="Steps")
                        tcfg_sl = gr.Slider(0.0, 12.0, value=0.0, step=0.5, label="CFG")
                    with gr.Row():
                        seam_cb = gr.Checkbox(value=True, label="Circular Seamless Tiling (Zero Seams)")
                        tsd_num = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                    btn_tex = gr.Button("✦ Generate Seamless Texture", variant="primary", size="lg")
                with gr.Column(scale=6):
                    with gr.Row():
                        t_single = gr.Image(type="pil", label="1×1 Tile Texture", height=320)
                        t_tiled = gr.Image(type="pil", label="2×2 Seam Verification Preview", height=320)
                    t_md = gr.Markdown("")
                    t_file = gr.File(label="Download Tile PNG")
            with gr.Tab("2 · PBR Map Extractor (Albedo / Normal / Roughness / Metallic)"), gr.Row():
                with gr.Column(scale=4):
                    pbr_in = gr.Image(type="pil", label="Source Texture / Surface Photo", height=320)
                    with gr.Row():
                        pbr_st = gr.Slider(1, 10, value=4, step=1, label="Denoising Steps")
                        pbr_en = gr.Slider(1, 5, value=1, step=1, label="Ensemble Size")
                    btn_pbr = gr.Button("◈ Extract Full PBR Material Pack", variant="primary", size="lg")
                    pbr_md = gr.Markdown("")
                    pbr_zip = gr.File(label="Download PBR Maps (.zip)")
                with gr.Column(scale=7):
                    pbr_gal = gr.Gallery(label="Extracted PBR Maps", columns=3, height=440)

        log_box = render_live_log_panel(logger, out_dir)
        tm_dd.change(lambda lbl: (_TEX_MODELS[lbl][1], _TEX_MODELS[lbl][2]), [tm_dd], [tst_sl, tcfg_sl])
        btn_tex.click(gen_seamless, [tp_tb, tn_tb, tm_dd, ts_dd, tst_sl, tcfg_sl, seam_cb, tsd_num], [t_single, t_tiled, t_file, t_md, log_box])
        btn_pbr.click(extract_pbr, [pbr_in, pbr_st, pbr_en], [pbr_gal, pbr_zip, pbr_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 7. VTracer Rust SVG Vectorizer Studio (Instant CPU Rocket!)
# ═══════════════════════════════════════════════════════════════════════════════

_VTRACER_PRESETS: dict[str, tuple[Any, ...]] = {
    "Logo / Flat Icon (Crisp Splines)": ("color", "stacked", "spline", 4, 6, 16, 60, 4.0, 10, 45, 3),
    "Photograph (High Color Detail)": ("color", "stacked", "spline", 2, 8, 8, 55, 3.5, 10, 45, 3),
    "Poster / Sticker (Clean Shapes)": ("color", "stacked", "spline", 10, 5, 32, 65, 5.0, 10, 50, 3),
    "Black & White Lineart / Ink": ("binary", "stacked", "spline", 4, 6, 16, 60, 4.0, 10, 45, 3),
    "Pixel Art (Exact Crisp Polygons)": ("color", "cutout", "none", 0, 8, 0, 90, 1.0, 1, 90, 2),
}


def _vtracer_convert(
    input_path: str,
    output_path: str,
    *,
    colormode: str = "color",
    hierarchical: str = "stacked",
    mode: str = "spline",
    filter_speckle: int = 4,
    color_precision: int = 6,
    layer_difference: int = 16,
    corner_threshold: int = 60,
    length_threshold: float = 4.0,
    max_iterations: int = 10,
    splice_threshold: int = 45,
    path_precision: int = 3,
) -> None:
    """Invoke vtracer seamlessly across v1.0+ (Config + convert_file) and legacy v0.6.x APIs."""
    import vtracer

    if hasattr(vtracer, "Config") and hasattr(vtracer, "convert_file"):
        clustering = "bw" if colormode in ("binary", "bw") else "color-cluster"
        cfg = vtracer.Config(
            clustering=clustering,
            hierarchical=hierarchical,
            mode=mode,
            filter_speckle=int(filter_speckle),
            color_precision=int(color_precision),
            layer_difference=int(layer_difference),
            corner_threshold=int(corner_threshold),
            length_threshold=float(length_threshold),
            max_iterations=int(max_iterations),
            splice_threshold=int(splice_threshold),
            path_precision=int(path_precision),
        )
        vtracer.convert_file(str(input_path), str(output_path), config=cfg)
        return

    vtracer.convert_image_to_svg_py(
        str(input_path),
        str(output_path),
        colormode=colormode,
        hierarchical=hierarchical,
        mode=mode,
        filter_speckle=int(filter_speckle),
        color_precision=int(color_precision),
        layer_difference=int(layer_difference),
        corner_threshold=int(corner_threshold),
        length_threshold=float(length_threshold),
        max_iterations=int(max_iterations),
        splice_threshold=int(splice_threshold),
        path_precision=int(path_precision),
    )


def _launch_vtracer(args: argparse.Namespace) -> int:
    import gradio as gr

    logger = StudioLogger("VTracer SVG Vectorizer")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("cpu")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def _render_svg_preview(svg_text: str, bg_mode: str) -> str:
        bg_css = {
            "Checkerboard": "background: repeating-conic-gradient(#24283b 0% 25%, #1a1d2c 0% 50%) 50% / 20px 20px;",
            "Dark": "background: #0f111a;",
            "Light": "background: #f8fafc;",
        }.get(bg_mode, "background: #0f111a;")
        safe_inner = svg_text.replace("<script", "&lt;script").replace("</script>", "&lt;/script&gt;")
        return (
            f'<div style="{bg_css} border:1px solid #3b4261; border-radius:10px; padding:16px; '
            f'display:flex; align-items:center; justify-content:center; min-height:380px; max-height:520px; overflow:auto;">'
            f'<div style="max-width:100%; max-height:480px;">{safe_inner}</div></div>'
        )

    def vectorize(
        img_path: str | None,
        colormode: str,
        hierarchical: str,
        mode: str,
        filter_speckle: int,
        color_precision: int,
        layer_difference: int,
        corner_threshold: int,
        length_threshold: float,
        max_iterations: int,
        splice_threshold: int,
        path_precision: int,
        bg_mode: str,
    ):
        if not img_path:
            return "<p style='color:#9aa5ce'>Upload a PNG, JPG, or WebP image to vectorize.</p>", "", None, "Upload an image first.", logger.text()
        try:
            t0 = time.perf_counter()
            src = Path(img_path)
            out_svg = out_dir / f"{src.stem}-vector-{_stamp()}.svg"
            logger.step(f"Vectorizing {src.name} (colormode={colormode}, mode={mode}, speckle={filter_speckle})...")
            _vtracer_convert(
                str(src),
                str(out_svg),
                colormode=colormode,
                hierarchical=hierarchical,
                mode=mode,
                filter_speckle=int(filter_speckle),
                color_precision=int(color_precision),
                layer_difference=int(layer_difference),
                corner_threshold=int(corner_threshold),
                length_threshold=float(length_threshold),
                max_iterations=int(max_iterations),
                splice_threshold=int(splice_threshold),
                path_precision=int(path_precision),
            )
            svg_text = out_svg.read_text(encoding="utf-8", errors="replace")
            path_count = svg_text.count("<path")
            sz = out_svg.stat().st_size
            elapsed = time.perf_counter() - t0
            logger.ok(f"Vectorized {path_count:,} paths ({fmt_bytes(sz)}) in {elapsed:.2f}s -> {out_svg.name}")
            preview_html = _render_svg_preview(svg_text, bg_mode)
            summary = f"**✓ Vectorized in {elapsed:.2f}s · {path_count:,} SVG paths · {fmt_bytes(sz)}** (`{html.escape(out_svg.name)}`)"
            return preview_html, svg_text[:30000], str(out_svg), summary, logger.text()
        except Exception as exc:
            logger.error(f"VTracer failed: {exc}", exc)
            return "", "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · VTracer SVG Vectorizer Studio") as demo:
        render_studio_header(
            "VTracer Rust-Powered Raster-to-SVG Vectorizer Studio",
            "Convert logos, icons, illustrations, pixel art, and photos into clean, infinitely scalable SVG vector graphics in milliseconds — 100% CPU.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["Rust Native Engine", "11 Official Controls"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="filepath", label="Source Image (PNG / JPG / WebP)", height=280)
                preset_dd = gr.Dropdown(list(_VTRACER_PRESETS.keys()), value="Logo / Flat Icon (Crisp Splines)", label="1-Click Vector Preset")
                with gr.Row():
                    cm_rd = gr.Radio(["color", "binary"], value="color", label="Color Mode")
                    hi_rd = gr.Radio(["stacked", "cutout"], value="stacked", label="Clustering Hierarchy")
                    md_rd = gr.Radio(["spline", "polygon", "none"], value="spline", label="Curve Fitting Mode")
                with gr.Row():
                    sp_sl = gr.Slider(0, 64, value=4, step=1, label="Filter Speckle (px)")
                    cp_sl = gr.Slider(1, 8, value=6, step=1, label="Color Precision (bits)")
                    ld_sl = gr.Slider(0, 128, value=16, step=2, label="Gradient Step / Layer Diff")
                with gr.Accordion("Fine Curve & Path Precision Controls", open=False):
                    with gr.Row():
                        ct_sl = gr.Slider(0, 180, value=60, step=5, label="Corner Threshold (°)")
                        lt_sl = gr.Slider(1.0, 10.0, value=4.0, step=0.5, label="Segment Length Threshold")
                    with gr.Row():
                        mi_sl = gr.Slider(1, 30, value=10, step=1, label="Max Spline Iterations")
                        st_sl = gr.Slider(0, 180, value=45, step=5, label="Splice Threshold (°)")
                        pp_sl = gr.Slider(1, 8, value=3, step=1, label="Decimal Path Precision")
                bg_rd = gr.Radio(["Checkerboard", "Dark", "Light"], value="Checkerboard", label="Preview Backdrop")
                btn = gr.Button("✦ Vectorize to SVG", variant="primary", size="lg")
            with gr.Column(scale=6):
                with gr.Tabs():
                    with gr.Tab("Live SVG Vector Preview"):
                        svg_prev = gr.HTML("<p style='color:#9aa5ce; padding:24px;'>Upload an image and click <b>✦ Vectorize to SVG</b>.</p>")
                    with gr.Tab("SVG XML Source"):
                        svg_code = gr.Textbox(label="SVG Source Code", lines=18)
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download .svg File")

        log_box = render_live_log_panel(logger, out_dir)
        preset_dd.change(
            lambda p: _VTRACER_PRESETS[p],
            [preset_dd],
            [cm_rd, hi_rd, md_rd, sp_sl, cp_sl, ld_sl, ct_sl, lt_sl, mi_sl, st_sl, pp_sl],
        )
        btn.click(
            vectorize,
            [img_in, cm_rd, hi_rd, md_rd, sp_sl, cp_sl, ld_sl, ct_sl, lt_sl, mi_sl, st_sl, pp_sl, bg_rd],
            [svg_prev, svg_code, file_out, status_md, log_box],
        )
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# Entrypoint
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Creative Image & Vector Studios")
    p.add_argument(
        "--task",
        required=True,
        choices=[
            "instruct_pix2pix",
            "controlnet",
            "flux_schnell",
            "sdxl_lightning",
            "neural_style",
            "pbr_texture",
            "vtracer",
        ],
    )
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7910)
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", default=".")
    p.add_argument("--models-dir", default=".")
    p.add_argument("--input", default="")
    args = p.parse_args()

    dispatch = {
        "instruct_pix2pix": _launch_instruct_pix2pix,
        "controlnet": _launch_controlnet,
        "flux_schnell": _launch_flux_schnell,
        "sdxl_lightning": _launch_sdxl_lightning,
        "neural_style": _launch_neural_style,
        "pbr_texture": _launch_pbr_texture,
        "vtracer": _launch_vtracer,
    }
    if args.webui or not args.input:
        raise SystemExit(dispatch[args.task](args))

    # Minimal CLI fallback for vtracer batch usage
    if args.task == "vtracer":
        out_dir = Path(args.output_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_svg = out_dir / f"{Path(args.input).stem}-{_stamp()}.svg"
        _vtracer_convert(args.input, str(out_svg))
        print(f"Saved SVG -> {out_svg}", flush=True)
        print(f"LOCALSPACE_OUTPUT:{out_svg}", flush=True)
        return
    raise SystemExit(dispatch[args.task](args))


if __name__ == "__main__":
    main()
