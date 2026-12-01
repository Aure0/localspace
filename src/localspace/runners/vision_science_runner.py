#!/usr/bin/env python3
"""LocalSpace Vision, Restoration & Science Studios.

Covers 7 creator-grade Local Studios tuned for 8 GB VRAM + 32 GB RAM:
  - ddcolor        : DDColor Photorealistic B&W Photo Colorizer (wraps piddnad/DDColor)
  - marigold       : Marigold Dense Vision Suite (Depth v1.1, Normals v1.1, IID Lighting & Appearance)
  - depth_pro      : Apple Depth Pro Zero-Shot Metric Depth (meters, FOV/focal length, 16-bit PNG & 3D .ply)
  - grounding_dino : Grounding DINO Open-Vocabulary Zero-Shot Object Detector + Crops & JSON
  - moondream      : Moondream2 Local VLM (Caption, Visual Q&A + Reasoning, Detect, Point)
  - smolvlm2       : HuggingFace SmolVLM2 Image & Video Analyzer (OpenCV frame sampler, zero decord)
  - photo_restore  : SCUNet & SwinIR Photo Denoising & JPEG Artifact Restoration (Spandrel tiled)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from _studio_kit import (
    StudioLogger,
    detect_runtime_info,
    download_with_progress,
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


def _colorize_depth_array(depth_2d: Any, colormap_name: str, invert: bool = False) -> Any:
    import cv2
    import numpy as np
    from PIL import Image

    arr = np.asarray(depth_2d, dtype=np.float32)
    lo = float(np.percentile(arr, 1))
    hi = float(np.percentile(arr, 99))
    norm = np.clip((arr - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    if invert:
        norm = 1.0 - norm
    u8 = (norm * 255.0).round().astype(np.uint8)
    if colormap_name == "Grayscale":
        return Image.fromarray(np.stack([u8, u8, u8], axis=-1))
    cmap_map = {
        "Turbo": cv2.COLORMAP_TURBO,
        "Spectral": cv2.COLORMAP_JET,
        "Inferno": cv2.COLORMAP_INFERNO,
        "Magma": cv2.COLORMAP_MAGMA,
        "Plasma": cv2.COLORMAP_PLASMA,
        "Viridis": cv2.COLORMAP_VIRIDIS,
    }
    bgr = cv2.applyColorMap(u8, cmap_map.get(colormap_name, cv2.COLORMAP_TURBO))
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


# ═══════════════════════════════════════════════════════════════════════════════
# 1. DDColor Photo Colorizer Studio (piddnad/DDColor)
# ═══════════════════════════════════════════════════════════════════════════════

_DDCOLOR_PRESETS: dict[str, str] = {
    "DDColor ModelScope (Balanced Photorealism)": "ddcolor_modelscope",
    "DDColor Artistic (Vibrant & Vivid)": "ddcolor_artistic",
    "DDColor Paper (Natural Classic)": "ddcolor_paper",
    "DDColor Paper Tiny (Ultra-Fast / Low VRAM)": "ddcolor_paper_tiny",
}


def _launch_ddcolor(args: argparse.Namespace) -> int:
    import cv2
    import gradio as gr
    import numpy as np
    import torch
    from PIL import Image

    logger = StudioLogger("DDColor Photo Colorizer")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.repo_dir:
        repo_path = str(Path(args.repo_dir).expanduser().resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

    has_slider = hasattr(gr, "ImageSlider")
    cache: dict[tuple[str, int], Any] = {}

    def _get_colorizer(model_key: str, input_size: int):
        k = (model_key, int(input_size))
        if k not in cache:
            cache.clear()
            _clear_cuda()
            from ddcolor import ColorizationPipeline, DDColor  # type: ignore[import-not-found]
            from huggingface_hub import PyTorchModelHubMixin

            class _DDColorHF(DDColor, PyTorchModelHubMixin):
                def __init__(self, config=None, **kwargs):
                    if isinstance(config, dict):
                        kwargs = {**config, **kwargs}
                    super().__init__(**kwargs)

            repo_id = f"piddnad/{model_key}"
            logger.step(f"Loading {repo_id} (input_size={input_size}) on {device.upper()}...")
            dev_obj = torch.device(device)
            model = _DDColorHF.from_pretrained(repo_id).to(dev_obj)
            model.eval()
            cache[k] = ColorizationPipeline(model, input_size=int(input_size), device=dev_obj)
            logger.ok(f"Loaded {repo_id}")
        return cache[k]

    def colorize(img, preset_label: str, input_size: int, saturation: float, force_gray_input: bool):
        if img is None:
            return None, None, None, "Upload a black-and-white or vintage photo first.", logger.text()
        try:
            t0 = time.perf_counter()
            model_key = _DDCOLOR_PRESETS[preset_label]
            pipe = _get_colorizer(model_key, int(input_size))
            rgb = np.array(img.convert("RGB"))
            if force_gray_input:
                g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                rgb = np.stack([g, g, g], axis=-1)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            logger.step(f"Colorizing {rgb.shape[1]}x{rgb.shape[0]} with {model_key} (size={input_size}, sat={saturation:.2f})...")
            out_bgr = pipe.process(bgr)
            out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
            if abs(float(saturation) - 1.0) > 0.01:
                lab = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                lab[:, :, 1] = np.clip(128.0 + (lab[:, :, 1] - 128.0) * float(saturation), 0, 255)
                lab[:, :, 2] = np.clip(128.0 + (lab[:, :, 2] - 128.0) * float(saturation), 0, 255)
                out_rgb = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
            out_pil = Image.fromarray(out_rgb)
            out_path = out_dir / f"ddcolor-{model_key}-{_stamp()}.png"
            out_pil.save(out_path)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Colorized in {elapsed:.2f}s -> {out_path.name}")
            before_pil = Image.fromarray(rgb)
            slider_val = (before_pil, out_pil) if has_slider else out_pil
            return slider_val, out_pil, str(out_path), f"**✓ Colorized in {elapsed:.2f}s** (`{out_path.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"DDColor failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · DDColor Photo Colorizer Studio") as demo:
        render_studio_header(
            "DDColor Photorealistic B&W Photo Colorizer Studio",
            "ICCV dual-decoder colorization for vintage portraits, historical film, landscapes, and anime — with saturation tuning and Before/After slider.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["4 Official Models", "Zero basicsr"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Input B&W / Vintage Photo", height=340)
                preset_dd = gr.Dropdown(list(_DDCOLOR_PRESETS.keys()), value=list(_DDCOLOR_PRESETS.keys())[0], label="DDColor Model Preset")
                with gr.Row():
                    sz_dd = gr.Dropdown([256, 512, 768, 1024], value=512, label="Color Decoder Size (px)")
                    sat_sl = gr.Slider(0.4, 1.8, value=1.0, step=0.05, label="Chroma Saturation Boost")
                gray_cb = gr.Checkbox(value=False, label="Strip Existing Color First (Re-colorize Color Photo)")
                btn = gr.Button("✦ Colorize Photograph", variant="primary", size="lg")
            with gr.Column(scale=6):
                if has_slider:
                    cmp_out = gr.ImageSlider(label="Before / After Comparison", height=440)
                else:
                    cmp_out = gr.Image(type="pil", label="Colorized Output", height=440)
                status_md = gr.Markdown("Upload a B&W photo and click **✦ Colorize Photograph**.")
                with gr.Row():
                    full_out = gr.Image(type="pil", label="Full Resolution", height=200)
                    file_out = gr.File(label="Download PNG")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(colorize, [img_in, preset_dd, sz_dd, sat_sl, gray_cb], [cmp_out, full_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Marigold Dense Vision Suite (Depth v1.1, Normals v1.1, IID Lighting & Appearance)
# ═══════════════════════════════════════════════════════════════════════════════

_MARIGOLD_MODES: dict[str, tuple[str, str]] = {
    "Depth Map v1.1 (Affine-Invariant)": ("depth", "prs-eth/marigold-depth-v1-1"),
    "Surface Normals v1.1 (3D Orientation)": ("normals", "prs-eth/marigold-normals-v1-1"),
    "Intrinsic Appearance (Albedo · Roughness · Metallicity)": ("iid", "prs-eth/marigold-iid-appearance-v1-1"),
    "Intrinsic Lighting (Albedo · Shading · Residual)": ("iid", "prs-eth/marigold-iid-lighting-v1-1"),
}


def _launch_marigold(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from diffusers import (
        AutoencoderTiny,
        MarigoldDepthPipeline,
        MarigoldIntrinsicsPipeline,
        MarigoldNormalsPipeline,
    )

    logger = StudioLogger("Marigold Dense Vision Suite")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple[str, bool], Any] = {}

    def _get_pipe(mode_label: str, use_taesd: bool):
        kind, repo_id = _MARIGOLD_MODES[mode_label]
        key = (repo_id, bool(use_taesd))
        if key not in cache:
            cache.clear()
            _clear_cuda()
            cls = {"depth": MarigoldDepthPipeline, "normals": MarigoldNormalsPipeline, "iid": MarigoldIntrinsicsPipeline}[kind]
            kw: dict[str, Any] = {"torch_dtype": dtype}
            if device == "cuda":
                kw["variant"] = "fp16"
            logger.step(f"Loading {repo_id} ({dtype}, fast_taesd={use_taesd})...")
            pipe = cls.from_pretrained(repo_id, **kw)
            if use_taesd:
                try:
                    pipe.vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=dtype)
                    logger.log("Swapped in TAESD fast VAE decoder.")
                except Exception as exc:
                    logger.warn(f"TAESD swap skipped: {exc}")
            if device == "cuda":
                try:
                    pipe.enable_model_cpu_offload()
                except Exception:
                    pipe.to("cuda")
            else:
                pipe.to("cpu")
            cache[key] = pipe
            logger.ok(f"Loaded {repo_id}")
        return kind, cache[key]

    def run_marigold(img, mode_label: str, steps: int, ensemble: int, proc_res: int, cmap: str, use_taesd: bool, seed: int):
        if img is None:
            return [], None, "Upload an image first.", logger.text()
        try:
            t0 = time.perf_counter()
            kind, pipe = _get_pipe(mode_label, use_taesd)
            rgb = img.convert("RGB")
            gen = torch.Generator(device="cpu").manual_seed(int(seed)) if int(seed) >= 0 else None
            logger.step(f"Running Marigold {mode_label} (steps={steps}, ensemble={ensemble}, res={proc_res})...")
            out = pipe(
                rgb,
                num_inference_steps=int(steps),
                ensemble_size=int(ensemble),
                processing_resolution=int(proc_res),
                generator=gen,
            )
            gal: list[tuple[Any, str]] = []
            primary_file: Path | None = None

            if kind == "depth":
                vis = pipe.image_processor.visualize_depth(out.prediction, color_map=cmap)[0]
                d16 = pipe.image_processor.export_depth_to_16bit_png(out.prediction)[0]
                p_vis = out_dir / f"marigold-depth-vis-{_stamp()}.png"
                p_16 = out_dir / f"marigold-depth-16bit-{_stamp()}.png"
                vis.save(p_vis)
                d16.save(p_16)
                primary_file = p_16
                gal.append((vis, f"Depth ({cmap})"))
                gal.append((d16, "16-Bit Raw Depth"))
            elif kind == "normals":
                vis = pipe.image_processor.visualize_normals(out.prediction)[0]
                p_vis = out_dir / f"marigold-normals-{_stamp()}.png"
                vis.save(p_vis)
                primary_file = p_vis
                gal.append((vis, "Surface Normals"))
            else:
                vis_dict = pipe.image_processor.visualize_intrinsics(out.prediction, pipe.target_properties)[0]
                for prop_name, pimg in vis_dict.items():
                    fp = out_dir / f"marigold-{prop_name}-{_stamp()}.png"
                    pimg.save(fp)
                    if primary_file is None:
                        primary_file = fp
                    gal.append((pimg, prop_name.capitalize()))

            if getattr(out, "uncertainty", None) is not None:
                try:
                    unc = pipe.image_processor.visualize_uncertainty(out.uncertainty)[0]
                    gal.append((unc, "Ensemble Uncertainty"))
                except Exception:
                    pass

            elapsed = time.perf_counter() - t0
            logger.ok(f"Marigold finished in {elapsed:.1f}s ({len(gal)} outputs)")
            return gal, str(primary_file) if primary_file else None, f"**✓ Completed in {elapsed:.1f}s ({len(gal)} output maps)**", logger.text()
        except Exception as exc:
            logger.error(f"Marigold failed: {exc}", exc)
            return [], None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Marigold Dense Vision Suite") as demo:
        render_studio_header(
            "ETH Zurich Marigold Dense Vision Suite (CVPR Best Paper)",
            "Diffusion-powered Depth v1.1 (with 16-bit export), Surface Normals v1.1, Intrinsic Lighting, and PBR Appearance decomposition.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["FP16 + Model Offload", "Uncertainty Ensembling"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Input Image", height=320)
                mode_dd = gr.Dropdown(list(_MARIGOLD_MODES.keys()), value=list(_MARIGOLD_MODES.keys())[0], label="Marigold Vision Task")
                with gr.Row():
                    steps_sl = gr.Slider(1, 20, value=4, step=1, label="Denoising Steps (1–4 optimal for v1.1)")
                    ens_sl = gr.Slider(1, 10, value=1, step=1, label="Ensemble Size (>=3 yields Uncertainty)")
                with gr.Row():
                    res_dd = gr.Dropdown([0, 512, 768, 1024], value=768, label="Processing Resolution (0=Native)")
                    cmap_dd = gr.Dropdown(["Spectral", "Turbo", "Inferno", "Magma", "Greys"], value="Spectral", label="Depth Colormap")
                with gr.Row():
                    tae_cb = gr.Checkbox(value=False, label="Use Fast TAESD VAE Decoder")
                    seed_num = gr.Number(value=42, precision=0, label="Seed (-1=Rand)")
                btn = gr.Button("◈ Estimate Dense Geometry", variant="primary", size="lg")
            with gr.Column(scale=6):
                gal_out = gr.Gallery(label="Marigold Predictions", columns=2, height=440)
                status_md = gr.Markdown("Upload an image and select Depth, Normals, or Intrinsic Decomposition.")
                file_out = gr.File(label="Download Primary / 16-Bit Map")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_marigold, [img_in, mode_dd, steps_sl, ens_sl, res_dd, cmap_dd, tae_cb, seed_num], [gal_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Apple Depth Pro Metric Depth Studio (Real Meters, FOV/Focal Length & 3D .ply)
# ═══════════════════════════════════════════════════════════════════════════════

def _export_metric_ply(rgb_np: Any, depth_m: Any, focal_px: float, out_ply: Path, max_dim: int = 384, max_depth_m: float = 50.0) -> int:
    import cv2
    import numpy as np

    h, w = depth_m.shape
    scale = min(1.0, float(max_dim) / max(h, w))
    nw, nh = max(32, int(w * scale)), max(32, int(h * scale))
    d_small = cv2.resize(depth_m.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    c_small = cv2.resize(rgb_np, (nw, nh), interpolation=cv2.INTER_AREA)
    f_scaled = max(10.0, float(focal_px) * scale)

    ys, xs = np.meshgrid(np.arange(nh, dtype=np.float32), np.arange(nw, dtype=np.float32), indexing="ij")
    z = d_small
    valid = np.isfinite(z) & (z > 0.05) & (z <= float(max_depth_m))
    x = (xs[valid] - nw * 0.5) * z[valid] / f_scaled
    y = -(ys[valid] - nh * 0.5) * z[valid] / f_scaled
    z_out = -z[valid]
    cols = c_small[valid]

    n_pts = int(x.shape[0])
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {n_pts}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with out_ply.open("w", encoding="utf-8") as fh:
        fh.write(header)
        for xi, yi, zi, (r, g, b) in zip(x, y, z_out, cols, strict=False):
            fh.write(f"{xi:.4f} {yi:.4f} {zi:.4f} {int(r)} {int(g)} {int(b)}\n")
    return n_pts


def _launch_depth_pro(args: argparse.Namespace) -> int:
    import gradio as gr
    import numpy as np
    import torch
    from PIL import Image
    from transformers import DepthProForDepthEstimation, DepthProImageProcessor

    logger = StudioLogger("Apple Depth Pro Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def estimate(img, cmap: str, invert: bool, export_ply: bool, ply_max_m: float):
        if img is None:
            return None, None, None, "Upload a photograph first.", logger.text()
        try:
            t0 = time.perf_counter()
            if "model" not in holder:
                logger.step(f"Loading apple/DepthPro-hf on {device.upper()} ({dtype})...")
                holder["proc"] = DepthProImageProcessor.from_pretrained("apple/DepthPro-hf")
                holder["model"] = DepthProForDepthEstimation.from_pretrained(
                    "apple/DepthPro-hf", use_fov_model=True, torch_dtype=dtype
                ).to(device)
                holder["model"].eval()
                logger.ok("Apple Depth Pro ready.")
            proc, model = holder["proc"], holder["model"]
            rgb_pil = img.convert("RGB")
            logger.step(f"Estimating metric depth + focal length ({rgb_pil.width}x{rgb_pil.height})...")
            inputs = proc(images=rgb_pil, return_tensors="pt").to(device)
            if device == "cuda":
                inputs = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in inputs.items()}
            with torch.inference_mode():
                outputs = model(**inputs)
            post = proc.post_process_depth_estimation(outputs, target_sizes=[(rgb_pil.height, rgb_pil.width)])[0]
            depth_m = post["predicted_depth"].detach().float().cpu().numpy()
            focal_px = float(post["focal_length"].item()) if post.get("focal_length") is not None else float(rgb_pil.width)
            fov_deg = float(post["field_of_view"].item()) if post.get("field_of_view") is not None else math.degrees(2 * math.atan(rgb_pil.width / (2 * focal_px)))
            eq_35mm = 36.0 * (focal_px / max(1.0, float(rgb_pil.width)))

            vis = _colorize_depth_array(depth_m, cmap, invert=bool(invert))
            p_vis = out_dir / f"depth-pro-vis-{_stamp()}.png"
            vis.save(p_vis)

            # 16-bit metric PNG (millimeters capped at 65.535 m)
            d16_arr = np.clip(depth_m * 1000.0, 0, 65535).round().astype(np.uint16)
            p_16 = out_dir / f"depth-pro-metric-mm-16bit-{_stamp()}.png"
            Image.fromarray(d16_arr).save(p_16)

            ply_path: Path | None = None
            ply_info = ""
            if export_ply:
                ply_path = out_dir / f"depth-pro-cloud-{_stamp()}.ply"
                n_pts = _export_metric_ply(np.array(rgb_pil), depth_m, focal_px, ply_path, max_depth_m=float(ply_max_m))
                ply_info = f" · 3D Point Cloud: `{ply_path.name}` ({n_pts:,} vertices)"

            elapsed = time.perf_counter() - t0
            d_min, d_med, d_max = float(np.percentile(depth_m, 2)), float(np.median(depth_m)), float(np.percentile(depth_m, 98))
            summary = (
                f"**✓ Estimated in {elapsed:.2f}s** · Depth range: **{d_min:.2f} m – {d_max:.2f} m** (median **{d_med:.2f} m**) · "
                f"Focal Length: **{eq_35mm:.1f} mm** (35mm eq · {focal_px:.0f} px · FOV **{fov_deg:.1f}°**){ply_info}"
            )
            logger.ok(summary.replace("**", ""))
            return vis, str(p_16), str(ply_path) if ply_path else None, summary, logger.text()
        except Exception as exc:
            logger.error(f"Depth Pro failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Apple Depth Pro Metric Depth Studio") as demo:
        render_studio_header(
            "Apple Depth Pro — Sharp Metric Depth & Focal-Length Studio",
            "Zero-shot absolute metric depth in real meters + camera focal-length estimation (even without EXIF), 16-bit millimeter PNG, and 3D .ply point cloud export.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["Real Metric Meters", "3D .PLY Point Cloud"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Input Photograph", height=340)
                with gr.Row():
                    cmap_dd = gr.Dropdown(["Turbo", "Spectral", "Inferno", "Magma", "Plasma", "Viridis", "Grayscale"], value="Turbo", label="Depth Colormap")
                    inv_cb = gr.Checkbox(value=True, label="Invert (Near = Bright/Warm)")
                with gr.Row():
                    ply_cb = gr.Checkbox(value=True, label="Export Colorized 3D .PLY Point Cloud")
                    ply_max = gr.Slider(5.0, 200.0, value=40.0, step=5.0, label="Point Cloud Far Clip (meters)")
                btn = gr.Button("🗻 Estimate Metric Depth", variant="primary", size="lg")
            with gr.Column(scale=6):
                img_out = gr.Image(type="pil", label="Metric Depth Visualization", height=380)
                status_md = gr.Markdown("Upload any photo to estimate real-world meters and lens focal length.")
                with gr.Row():
                    file_16 = gr.File(label="16-Bit Metric Depth PNG (mm)")
                    file_ply = gr.File(label="3D Point Cloud (.ply)")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(estimate, [img_in, cmap_dd, inv_cb, ply_cb, ply_max], [img_out, file_16, file_ply, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Grounding DINO Open-Vocabulary Zero-Shot Object Detector
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_grounding_dino(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from PIL import ImageDraw
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    logger = StudioLogger("Grounding DINO Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, tuple[Any, Any]] = {}

    def _normalize_queries(raw: str) -> str:
        parts = [p.strip().lower() for p in raw.replace("\n", ",").replace(".", ",").split(",") if p.strip()]
        return ". ".join(parts) + "." if parts else "object."

    def detect(img, queries: str, model_id: str, box_thresh: float, text_thresh: float):
        if img is None:
            return None, [], "", None, "Upload an image first.", logger.text()
        try:
            t0 = time.perf_counter()
            if model_id not in cache:
                cache.clear()
                _clear_cuda()
                logger.step(f"Loading {model_id} on {device.upper()}...")
                proc = AutoProcessor.from_pretrained(model_id)
                mdl = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
                mdl.eval()
                cache[model_id] = (proc, mdl)
                logger.ok(f"Loaded {model_id}")
            proc, mdl = cache[model_id]
            rgb = img.convert("RGB")
            norm_q = _normalize_queries(queries)
            logger.step(f"Detecting '{norm_q}' (box={box_thresh:.2f}, text={text_thresh:.2f})...")
            inputs = proc(images=rgb, text=norm_q, return_tensors="pt").to(device)
            with torch.inference_mode():
                outputs = mdl(**inputs)
            try:
                res = proc.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    threshold=float(box_thresh),
                    text_threshold=float(text_thresh),
                    target_sizes=[(rgb.height, rgb.width)],
                )[0]
            except TypeError:
                res = proc.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    box_threshold=float(box_thresh),
                    text_threshold=float(text_thresh),
                    target_sizes=[(rgb.height, rgb.width)],
                )[0]

            vis = rgb.copy()
            draw = ImageDraw.Draw(vis)
            palette = ["#7aa2f7", "#9ece6a", "#e0af68", "#f7768e", "#bb9af7", "#7dcfff"]
            crops: list[tuple[Any, str]] = []
            rows: list[dict[str, Any]] = []
            labels = res.get("text_labels") or res.get("labels") or []
            for idx, (box, score, lbl) in enumerate(zip(res["boxes"], res["scores"], labels, strict=False)):
                col = palette[idx % len(palette)]
                x0, y0, x1, y1 = [float(v) for v in box.tolist()]
                sc = round(float(score.item()), 3)
                draw.rectangle([x0, y0, x1, y1], outline=col, width=3)
                tag = f"{lbl} ({sc:.0%})"
                draw.rectangle([x0, max(0, y0 - 18), min(rgb.width, x0 + len(tag) * 7 + 8), y0], fill=col)
                draw.text((x0 + 4, max(0, y0 - 16)), tag, fill="#13151f")
                cx0, cy0 = max(0, int(x0)), max(0, int(y0))
                cx1, cy1 = min(rgb.width, int(x1)), min(rgb.height, int(y1))
                if cx1 - cx0 >= 8 and cy1 - cy0 >= 8:
                    crops.append((rgb.crop((cx0, cy0, cx1, cy1)), tag))
                rows.append({"label": str(lbl), "score": sc, "bbox_xyxy": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]})

            p_img = out_dir / f"grounding-dino-{_stamp()}.png"
            p_json = out_dir / f"grounding-dino-{_stamp()}.json"
            vis.save(p_img)
            p_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Detected {len(rows)} object(s) in {elapsed:.2f}s -> {p_img.name}")
            return vis, crops, json.dumps(rows, indent=2), str(p_json), f"**✓ Found {len(rows)} object(s) in {elapsed:.2f}s**", logger.text()
        except Exception as exc:
            logger.error(f"Grounding DINO failed: {exc}", exc)
            return None, [], "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Grounding DINO Open-Vocab Studio") as demo:
        render_studio_header(
            "Grounding DINO Open-Vocabulary Object Detector",
            "Type ANY object description in plain English — zero fixed classes, zero C++ CUDA compile headaches, with auto-cropped detections and JSON export.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["Pure PyTorch Transformers", "Zero-Shot Detection"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Input Image", height=320)
                q_tb = gr.Textbox(
                    label="Objects to Detect (comma or period separated)",
                    value="person, coffee cup, laptop, eyeglasses, dog, car",
                    lines=2,
                )
                mdl_dd = gr.Dropdown(
                    ["IDEA-Research/grounding-dino-base", "IDEA-Research/grounding-dino-tiny"],
                    value="IDEA-Research/grounding-dino-base",
                    label="Checkpoint",
                )
                with gr.Row():
                    b_sl = gr.Slider(0.05, 0.90, value=0.32, step=0.02, label="Box Threshold")
                    t_sl = gr.Slider(0.05, 0.90, value=0.25, step=0.02, label="Text Threshold")
                btn = gr.Button("🎯 Detect Objects", variant="primary", size="lg")
            with gr.Column(scale=6):
                img_out = gr.Image(type="pil", label="Annotated Detections", height=360)
                status_md = gr.Markdown("")
                with gr.Tabs():
                    with gr.Tab("Detected Object Crops"):
                        crops_gal = gr.Gallery(label="Cropped Objects", columns=4, height=200)
                    with gr.Tab("JSON Detections"):
                        json_out = gr.Textbox(label="Structured JSON", lines=10)
                        file_out = gr.File(label="Download JSON")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(detect, [img_in, q_tb, mdl_dd, b_sl, t_sl], [img_out, crops_gal, json_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Moondream2 Local Vision AI (Caption, VQA + Reasoning, Detect, Point)
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_moondream(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from PIL import ImageDraw
    from transformers import AutoModelForCausalLM

    logger = StudioLogger("Moondream2 Vision Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def _get_model():
        if "mdl" not in holder:
            logger.step(f"Loading vikhyatk/moondream2 (rev 2025-06-21) on {device.upper()} ({dtype})...")
            mdl = AutoModelForCausalLM.from_pretrained(
                "vikhyatk/moondream2",
                revision="2025-06-21",
                trust_remote_code=True,
                torch_dtype=dtype,
            ).to(device)
            mdl.eval()
            holder["mdl"] = mdl
            logger.ok("Moondream2 ready.")
        return holder["mdl"]

    def run_task(img, mode: str, prompt_text: str, caption_len: str, use_reasoning: bool):
        if img is None:
            return None, "", "Upload an image first.", logger.text()
        try:
            t0 = time.perf_counter()
            mdl = _get_model()
            rgb = img.convert("RGB")
            vis = rgb.copy()
            draw = ImageDraw.Draw(vis)
            logger.step(f"Moondream2 [{mode}]...")

            if mode == "Caption":
                res = mdl.caption(rgb, length=caption_len)
                out_text = str(res.get("caption", res))
            elif mode == "Visual Q&A":
                q = prompt_text.strip() or "Describe what is happening in this image in detail."
                try:
                    res = mdl.query(rgb, q, reasoning=bool(use_reasoning))
                except TypeError:
                    res = mdl.query(rgb, q)
                ans = str(res.get("answer", res))
                rsn = res.get("reasoning")
                if isinstance(rsn, dict) and rsn.get("text"):
                    out_text = f"Reasoning:\n{rsn['text']}\n\nAnswer:\n{ans}"
                else:
                    out_text = ans
            elif mode == "Object Detection":
                obj = prompt_text.strip() or "person"
                res = mdl.detect(rgb, obj)
                objs = res.get("objects", [])
                for i, o in enumerate(objs):
                    x0 = o["x_min"] * rgb.width
                    y0 = o["y_min"] * rgb.height
                    x1 = o["x_max"] * rgb.width
                    y1 = o["y_max"] * rgb.height
                    draw.rectangle([x0, y0, x1, y1], outline="#7aa2f7", width=3)
                    draw.text((x0 + 4, max(0, y0 - 15)), f"{obj} #{i + 1}", fill="#7aa2f7")
                out_text = json.dumps({"query": obj, "count": len(objs), "objects": objs}, indent=2)
            else:  # Point Localization
                obj = prompt_text.strip() or "eyes"
                res = mdl.point(rgb, obj)
                pts = res.get("points", [])
                r = max(6, min(rgb.width, rgb.height) // 70)
                for i, pt in enumerate(pts):
                    px, py = pt["x"] * rgb.width, pt["y"] * rgb.height
                    draw.ellipse([px - r, py - r, px + r, py + r], outline="#f7768e", width=3)
                    draw.line([px - r * 1.6, py, px + r * 1.6, py], fill="#9ece6a", width=2)
                    draw.line([px, py - r * 1.6, px, py + r * 1.6], fill="#9ece6a", width=2)
                    draw.text((px + r + 3, py - r), f"#{i + 1}", fill="#e0af68")
                out_text = json.dumps({"query": obj, "count": len(pts), "points": pts}, indent=2)

            elapsed = time.perf_counter() - t0
            out_txt = out_dir / f"moondream2-{_stamp()}.txt"
            out_txt.write_text(out_text + "\n", encoding="utf-8")
            logger.ok(f"Moondream2 {mode} finished in {elapsed:.2f}s -> {out_txt.name}")
            return vis, out_text, f"**✓ {mode} completed in {elapsed:.2f}s** (`{out_txt.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"Moondream2 failed: {exc}", exc)
            return None, "", f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Moondream2 Vision Studio") as demo:
        render_studio_header(
            "Moondream2 Local Vision AI Studio (1.9B)",
            "Ultra-fast local vision-language model supporting Captioning, Visual Q&A (with Reasoning), Object Detection boxes, and Point Localization.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["~4 GB VRAM FP16", "Zero Native DLLs"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Input Image", height=320)
                mode_rd = gr.Radio(["Caption", "Visual Q&A", "Object Detection", "Point Localization"], value="Visual Q&A", label="Task Mode")
                prompt_tb = gr.Textbox(
                    label="Question or Target Object (for Q&A / Detect / Point)",
                    value="What is in this image and what mood does it convey?",
                    lines=2,
                )
                with gr.Row():
                    len_rd = gr.Radio(["short", "normal", "long"], value="normal", label="Caption Length")
                    rsn_cb = gr.Checkbox(value=False, label="Enable Step-by-Step Reasoning (Q&A)")
                btn = gr.Button("🌙 Run Moondream2", variant="primary", size="lg")
            with gr.Column(scale=6):
                img_out = gr.Image(type="pil", label="Visual Overlay (Boxes / Points)", height=320)
                status_md = gr.Markdown("")
                txt_out = gr.Textbox(label="Answer / Caption / Coordinates", lines=10)
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_task, [img_in, mode_rd, prompt_tb, len_rd, rsn_cb], [img_out, txt_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 6. SmolVLM2 Image & Video AI Studio (OpenCV Uniform Frame Sampling — Zero decord)
# ═══════════════════════════════════════════════════════════════════════════════

_SMOLVLM_MODELS = [
    "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
]


def _sample_video_frames(video_path: str, num_frames: int, max_edge: int = 512) -> tuple[list[Any], float]:
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    dur = total / max(1.0, fps)
    indices = [int(round(i * max(0, total - 1) / max(1, num_frames - 1))) for i in range(num_frames)] if total > 0 else list(range(num_frames))
    frames: list[Any] = []
    for idx in sorted(set(indices)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame_bgr = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        if max(pil.size) > max_edge:
            s = max_edge / float(max(pil.size))
            pil = pil.resize((max(32, int(pil.width * s)), max(32, int(pil.height * s))), Image.Resampling.LANCZOS)
        frames.append(pil)
    cap.release()
    if not frames:
        raise RuntimeError("No video frames could be decoded.")
    return frames, dur


def _launch_smolvlm2(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    logger = StudioLogger("SmolVLM2 Image & Video Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device == "cuda" else torch.float32)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, tuple[Any, Any]] = {}

    def _get_vlm(model_id: str):
        if model_id not in cache:
            cache.clear()
            _clear_cuda()
            logger.step(f"Loading {model_id} on {device.upper()} ({dtype})...")
            proc = AutoProcessor.from_pretrained(model_id)
            mdl = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype).to(device)
            mdl.eval()
            cache[model_id] = (proc, mdl)
            logger.ok(f"Loaded {model_id}")
        return cache[model_id]

    def _infer(model_id: str, images: list[Any], prompt: str, max_tokens: int, temp: float) -> str:
        proc, mdl = _get_vlm(model_id)
        content: list[dict[str, Any]] = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": prompt.strip()})
        messages = [{"role": "user", "content": content}]
        text_prompt = proc.apply_chat_template(messages, add_generation_prompt=True)
        inputs = proc(text=text_prompt, images=images, return_tensors="pt").to(device)
        if device == "cuda":
            inputs = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in inputs.items()}
        gen_kw: dict[str, Any] = {"max_new_tokens": int(max_tokens)}
        if float(temp) > 0.01:
            gen_kw.update({"do_sample": True, "temperature": float(temp)})
        else:
            gen_kw["do_sample"] = False
        with torch.inference_mode():
            out_ids = mdl.generate(**inputs, **gen_kw)
        trimmed = out_ids[:, inputs["input_ids"].shape[1] :]
        return proc.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    def analyze_image(img, prompt: str, model_id: str, max_tokens: int, temp: float):
        if img is None:
            return "", "Upload an image first.", logger.text()
        try:
            t0 = time.perf_counter()
            rgb = img.convert("RGB")
            logger.step(f"Analyzing image ({rgb.width}x{rgb.height}) with {model_id.split('/')[-1]}...")
            ans = _infer(model_id, [rgb], prompt or "Describe this image thoroughly.", max_tokens, temp)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Answered in {elapsed:.2f}s ({len(ans)} chars)")
            return ans, f"**✓ Completed in {elapsed:.2f}s**", logger.text()
        except Exception as exc:
            logger.error(f"SmolVLM2 image analysis failed: {exc}", exc)
            return "", f"**✖ Error:** `{exc}`", logger.text()

    def analyze_video(video_path: str | None, prompt: str, model_id: str, n_frames: int, max_tokens: int, temp: float):
        if not video_path:
            return [], "", "Upload an MP4/MOV/WebM video clip first.", logger.text()
        try:
            t0 = time.perf_counter()
            logger.step(f"Sampling {n_frames} uniform frames from {Path(video_path).name}...")
            frames, dur = _sample_video_frames(video_path, int(n_frames), max_edge=512)
            logger.step(f"Analyzing {len(frames)} frames ({dur:.1f}s clip) with {model_id.split('/')[-1]}...")
            ans = _infer(model_id, frames, prompt or "Describe the sequence of events in this video.", max_tokens, temp)
            elapsed = time.perf_counter() - t0
            out_txt = out_dir / f"smolvlm2-video-{_stamp()}.txt"
            out_txt.write_text(ans + "\n", encoding="utf-8")
            logger.ok(f"Video analyzed in {elapsed:.2f}s -> {out_txt.name}")
            return [(f, f"Frame #{i + 1}") for i, f in enumerate(frames)], ans, f"**✓ Analyzed {len(frames)} frames ({dur:.1f}s video) in {elapsed:.2f}s**", logger.text()
        except Exception as exc:
            logger.error(f"SmolVLM2 video analysis failed: {exc}", exc)
            return [], "", f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · SmolVLM2 Image & Video AI Studio") as demo:
        render_studio_header(
            "HuggingFace SmolVLM2 Multimodal Image & Video AI Studio",
            "Ask questions about photos or full video clips locally in 1–5 GB VRAM — 256M, 500M, and flagship 2.2B models included.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["8 GB VRAM BF16", "OpenCV Video Sampler"],
        )
        with gr.Tabs():
            with gr.Tab("Video Understanding"), gr.Row():
                with gr.Column(scale=5):
                    vid_in = gr.Video(label="Upload Video Clip (MP4 / WebM / MOV)", height=280)
                    vp_tb = gr.Textbox(label="Question / Analysis Prompt", value="Describe what happens step-by-step in this video clip.", lines=2)
                    vm_dd = gr.Dropdown(_SMOLVLM_MODELS, value=_SMOLVLM_MODELS[0], label="SmolVLM2 Model")
                    with gr.Row():
                        vf_sl = gr.Slider(4, 24, value=8, step=2, label="Sampled Frames")
                        vt_sl = gr.Slider(64, 1024, value=384, step=32, label="Max Tokens")
                        vtmp_sl = gr.Slider(0.0, 1.0, value=0.0, step=0.1, label="Temperature (0=Greedy)")
                    btn_v = gr.Button("🎬 Analyze Video", variant="primary", size="lg")
                with gr.Column(scale=6):
                    v_gal = gr.Gallery(label="Sampled Video Keyframes", columns=4, height=220)
                    v_md = gr.Markdown("")
                    v_out = gr.Textbox(label="Video Analysis", lines=10)
            with gr.Tab("Image Understanding"), gr.Row():
                with gr.Column(scale=5):
                    img_in = gr.Image(type="pil", label="Upload Image", height=300)
                    ip_tb = gr.Textbox(label="Question / Prompt", value="Describe this image in rich detail including any visible text.", lines=2)
                    im_dd = gr.Dropdown(_SMOLVLM_MODELS, value=_SMOLVLM_MODELS[0], label="SmolVLM2 Model")
                    with gr.Row():
                        it_sl = gr.Slider(64, 1024, value=384, step=32, label="Max Tokens")
                        itmp_sl = gr.Slider(0.0, 1.0, value=0.0, step=0.1, label="Temperature")
                    btn_i = gr.Button("👁 Analyze Image", variant="primary", size="lg")
                with gr.Column(scale=6):
                    i_md = gr.Markdown("")
                    i_out = gr.Textbox(label="Image Analysis", lines=16)
        log_box = render_live_log_panel(logger, out_dir)
        btn_v.click(analyze_video, [vid_in, vp_tb, vm_dd, vf_sl, vt_sl, vtmp_sl], [v_gal, v_out, v_md, log_box])
        btn_i.click(analyze_image, [img_in, ip_tb, im_dd, it_sl, itmp_sl], [i_out, i_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 7. SCUNet & SwinIR Photo Restoration Studio (VoC Classic via Spandrel)
# ═══════════════════════════════════════════════════════════════════════════════

_RESTORE_MODELS: dict[str, tuple[str, str]] = {
    "SCUNet Color Real GAN (Recommended — Real Photo Denoise & Sharp)": (
        "scunet_color_real_gan.pth",
        "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_gan.pth",
    ),
    "SCUNet Color Real PSNR (Ultra-Clean Natural Denoise)": (
        "scunet_color_real_psnr.pth",
        "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
    ),
    "SCUNet Gaussian Noise σ=25 (Moderate ISO Grain)": (
        "scunet_color_25.pth",
        "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_25.pth",
    ),
    "SCUNet Gaussian Noise σ=50 (Heavy Low-Light Noise)": (
        "scunet_color_50.pth",
        "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_50.pth",
    ),
    "SwinIR-M JPEG Compression Removal (Strong Q=20)": (
        "006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg20.pth",
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg20.pth",
    ),
    "SwinIR-M JPEG Compression Removal (Balanced Q=40)": (
        "006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg40.pth",
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg40.pth",
    ),
    "SwinIR-M Color Denoise σ=25": (
        "005_colorDN_DFWB_s128w8_SwinIR-M_noise25.pth",
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/005_colorDN_DFWB_s128w8_SwinIR-M_noise25.pth",
    ),
    "SwinIR-M Color Denoise σ=50": (
        "005_colorDN_DFWB_s128w8_SwinIR-M_noise50.pth",
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/005_colorDN_DFWB_s128w8_SwinIR-M_noise50.pth",
    ),
}


def _launch_photo_restore(args: argparse.Namespace) -> int:
    import cv2
    import gradio as gr
    import numpy as np
    import spandrel
    import torch
    from PIL import Image

    logger = StudioLogger("SCUNet & SwinIR Restoration Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    models_dir = Path(args.models_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    has_slider = hasattr(gr, "ImageSlider")
    cache: dict[str, Any] = {}

    def _run_tiled(model: Any, rgb_np: Any, tile: int, overlap: int) -> Any:
        arr = rgb_np.astype(np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
        _, _, h, w = t.shape
        with torch.inference_mode():
            if tile <= 0 or (h <= tile and w <= tile):
                out = model(t)
            else:
                out = torch.zeros_like(t)
                for y in range(0, h, tile):
                    for x in range(0, w, tile):
                        y0, y1 = max(0, y - overlap), min(h, y + tile + overlap)
                        x0, x1 = max(0, x - overlap), min(w, x + tile + overlap)
                        patch = model(t[:, :, y0:y1, x0:x1])
                        oy0, oy1 = y - y0, min(h, y + tile) - y0
                        ox0, ox1 = x - x0, min(w, x + tile) - x0
                        out[:, :, y : min(h, y + tile), x : min(w, x + tile)] = patch[:, :, oy0:oy1, ox0:ox1]
        return (out.squeeze(0).float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

    def restore(img, model_label: str, tile_size: int, overlap: int, strength: float, sharpen: float, fmt: str, progress=gr.Progress(track_tqdm=False)):
        if img is None:
            return None, None, None, "Upload a noisy or JPEG-compressed image first.", logger.text()
        try:
            t0 = time.perf_counter()
            fname, url = _RESTORE_MODELS[model_label]
            wpath = models_dir / "photo-restore" / fname
            download_with_progress(url, wpath, logger=logger, gr_progress=progress, label=fname, min_valid_bytes=100_000)
            if fname not in cache:
                cache.clear()
                _clear_cuda()
                logger.step(f"Loading {fname} via Spandrel on {device.upper()}...")
                mdl = spandrel.ModelLoader(device=torch.device(device)).load_from_file(str(wpath))
                mdl.eval()
                cache[fname] = mdl
                logger.ok(f"Loaded architecture: {mdl.architecture.name}")
            rgb = np.array(img.convert("RGB"))
            logger.step(f"Restoring {rgb.shape[1]}x{rgb.shape[0]} (tile={tile_size}, overlap={overlap})...")
            restored = _run_tiled(cache[fname], rgb, int(tile_size), int(overlap))
            if float(strength) < 0.999:
                restored = cv2.addWeighted(restored, float(strength), rgb, 1.0 - float(strength), 0)
            if float(sharpen) > 0.01:
                blur = cv2.GaussianBlur(restored, (0, 0), sigmaX=1.3)
                restored = cv2.addWeighted(restored, 1.0 + float(sharpen) * 0.6, blur, -float(sharpen) * 0.6, 0)

            out_pil = Image.fromarray(restored)
            ext = fmt.lower().replace("jpeg", "jpg")
            out_path = out_dir / f"photo-restore-{_stamp()}.{ext}"
            out_pil.save(out_path, **({"quality": 95} if ext in ("jpg", "webp") else {}))
            elapsed = time.perf_counter() - t0
            logger.ok(f"Restored in {elapsed:.2f}s -> {out_path.name}")
            slider_val = (img.convert("RGB"), out_pil) if has_slider else out_pil
            return slider_val, out_pil, str(out_path), f"**✓ Restored in {elapsed:.2f}s** (`{out_path.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"Photo restoration failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · SCUNet & SwinIR Photo Restoration Studio") as demo:
        render_studio_header(
            "SCUNet & SwinIR Blind Denoising & JPEG Artifact Restoration (VoC Classic)",
            "Remove heavy low-light ISO grain, sensor noise, and ugly JPEG compression blocks with 8 official KAIR/SwinIR models and tiled 8 GB VRAM inference.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["8 Official Weights", "Tiled Spandrel Engine"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Noisy / Compressed Photo", height=340)
                mdl_dd = gr.Dropdown(list(_RESTORE_MODELS.keys()), value=list(_RESTORE_MODELS.keys())[0], label="Restoration Model")
                with gr.Row():
                    str_sl = gr.Slider(0.1, 1.0, value=1.0, step=0.05, label="Restoration Blend Strength")
                    shp_sl = gr.Slider(0.0, 1.0, value=0.1, step=0.05, label="Detail Unsharp Polish")
                with gr.Row():
                    tile_dd = gr.Dropdown([0, 256, 384, 512, 768], value=384, label="Tile Size (0=Off)")
                    ov_sl = gr.Slider(8, 48, value=24, step=8, label="Tile Overlap (px)")
                    fmt_dd = gr.Dropdown(["PNG", "JPG", "WEBP"], value="PNG", label="Format")
                btn = gr.Button("✨ Restore Photo", variant="primary", size="lg")
            with gr.Column(scale=6):
                if has_slider:
                    cmp_out = gr.ImageSlider(label="Before / After Comparison", height=440)
                else:
                    cmp_out = gr.Image(type="pil", label="Restored Output", height=440)
                status_md = gr.Markdown("Upload a noisy or heavily compressed image to restore.")
                with gr.Row():
                    full_out = gr.Image(type="pil", label="Full Resolution", height=200)
                    file_out = gr.File(label="Download Output")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(restore, [img_in, mdl_dd, tile_dd, ov_sl, str_sl, shp_sl, fmt_dd], [cmp_out, full_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# Entrypoint
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Vision, Restoration & Science Studios")
    p.add_argument(
        "--task",
        required=True,
        choices=["ddcolor", "marigold", "depth_pro", "grounding_dino", "moondream", "smolvlm2", "photo_restore"],
    )
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7918)
    p.add_argument("--device", default="auto")
    p.add_argument("--repo-dir", default="")
    p.add_argument("--models-dir", default=".")
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()

    dispatch = {
        "ddcolor": _launch_ddcolor,
        "marigold": _launch_marigold,
        "depth_pro": _launch_depth_pro,
        "grounding_dino": _launch_grounding_dino,
        "moondream": _launch_moondream,
        "smolvlm2": _launch_smolvlm2,
        "photo_restore": _launch_photo_restore,
    }
    raise SystemExit(dispatch[args.task](args))


if __name__ == "__main__":
    main()
