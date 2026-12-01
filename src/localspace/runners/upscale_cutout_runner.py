#!/usr/bin/env python3
"""LocalSpace Vision Studio runner: Real-ESRGAN (Spandrel) + BiRefNet (rembg) with Before/After Slider & Live Logs."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from _studio_kit import (
    StudioLogger,
    detect_runtime_info,
    launch_studio,
    make_blocks,
    render_live_log_panel,
    render_studio_header,
)


def _ensure_upscaler_weights(models_dir: Path, scale: int, logger: StudioLogger | None = None) -> Path:
    from huggingface_hub import hf_hub_download

    fname = "RealESRGAN_x2.pth" if scale == 2 else "RealESRGAN_x4.pth"
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / fname
    if target.exists() and target.stat().st_size > 0:
        return target
    msg = f"Downloading {fname} from HuggingFace (ai-forever/Real-ESRGAN)..."
    if logger:
        logger.step(msg)
    else:
        print(msg, flush=True)
    downloaded = hf_hub_download(repo_id="ai-forever/Real-ESRGAN", filename=fname, local_dir=str(models_dir))
    return Path(downloaded)


_UPSCALER_CACHE: dict[tuple[int, str], tuple] = {}
_REMBG_CACHE: dict[str, object] = {}


def _get_upscaler(models_dir: Path, scale: int, device: str, logger: StudioLogger | None = None):
    import spandrel
    import torch

    dev = torch.device("cuda" if device != "cpu" and torch.cuda.is_available() else "cpu")
    key = (scale, str(dev))
    if key in _UPSCALER_CACHE:
        return _UPSCALER_CACHE[key]

    weights = _ensure_upscaler_weights(models_dir, scale, logger=logger)
    msg = f"Loading Real-ESRGAN x{scale} via Spandrel on {dev}..."
    if logger:
        logger.step(msg)
    else:
        print(msg, flush=True)
    model = spandrel.ModelLoader(device=dev).load_from_file(str(weights))
    model.eval()
    use_half = dev.type == "cuda"
    if use_half:
        model = model.half()
    _UPSCALER_CACHE[key] = (model, dev, use_half)
    return model, dev, use_half


def _upscale_image(img, models_dir: Path, scale: int, device: str, tile: int = 512, logger: StudioLogger | None = None):
    import numpy as np
    import torch
    from PIL import Image

    model, dev, use_half = _get_upscaler(models_dir, scale, device, logger=logger)
    has_alpha = img.mode == "RGBA"
    alpha_band = img.split()[3] if has_alpha else None
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dev)
    if use_half:
        tensor = tensor.half()

    _, _, h, w = tensor.shape
    with torch.inference_mode():
        if tile <= 0 or (h <= tile and w <= tile):
            out = model(tensor)
        else:
            pad = 16
            out = torch.zeros((1, 3, h * scale, w * scale), dtype=tensor.dtype, device=dev)
            for y in range(0, h, tile):
                for x in range(0, w, tile):
                    y0, y1 = max(0, y - pad), min(h, y + tile + pad)
                    x0, x1 = max(0, x - pad), min(w, x + tile + pad)
                    patch = model(tensor[:, :, y0:y1, x0:x1])
                    oy0, oy1 = (y - y0) * scale, (min(h, y + tile) - y0) * scale
                    ox0, ox1 = (x - x0) * scale, (min(w, x + tile) - x0) * scale
                    out[:, :, y * scale : min(h, y + tile) * scale, x * scale : min(w, x + tile) * scale] = patch[
                        :, :, oy0:oy1, ox0:ox1
                    ]

    out_np = (out.squeeze(0).float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    result = Image.fromarray(out_np, mode="RGB")
    if has_alpha and alpha_band is not None:
        result.putalpha(alpha_band.resize(result.size, Image.Resampling.LANCZOS))
    return result


def _remove_bg(img, model_name: str, alpha_matting: bool = False, only_mask: bool = False, logger: StudioLogger | None = None):
    from rembg import new_session, remove

    session = _REMBG_CACHE.get(model_name)
    if session is None:
        msg = f"Loading background removal model '{model_name}'..."
        if logger:
            logger.step(msg)
        else:
            print(msg, flush=True)
        session = new_session(model_name)
        _REMBG_CACHE[model_name] = session
    return remove(img, session=session, alpha_matting=alpha_matting, only_mask=only_mask)


def run_process(args: argparse.Namespace) -> int:
    from PIL import Image

    src = Path(args.input).expanduser().resolve()
    if not src.exists():
        print(f"ERROR: Image file not found: {src}", file=sys.stderr)
        return 1
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path(args.models_dir).expanduser().resolve()
    t0 = time.perf_counter()
    with Image.open(src) as opened:
        img = opened.copy()
    print(f"Loaded {src.name} ({img.width}x{img.height}, {img.mode})", flush=True)
    if args.task == "remove-bg":
        res = _remove_bg(img, args.cutout_model)
    elif args.task == "upscale-x2":
        res = _upscale_image(img, models_dir, scale=2, device=args.device, tile=args.tile)
    elif args.task == "upscale-x4":
        res = _upscale_image(img, models_dir, scale=4, device=args.device, tile=args.tile)
    else:
        res = _upscale_image(_remove_bg(img, args.cutout_model), models_dir, scale=4, device=args.device, tile=args.tile)
    out_file = out_dir / f"{src.stem}_{args.task}_{time.strftime('%Y%m%d-%H%M%S')}.png"
    res.save(out_file)
    print(f"Done in {time.perf_counter() - t0:.2f}s · Output: {res.width}x{res.height} -> {out_file}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_file}", flush=True)
    return 0


def run_webui(args: argparse.Namespace) -> int:
    import gradio as gr

    logger = StudioLogger("Upscale & Cutout Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info(args.device)
    models_dir = Path(args.models_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    has_slider = hasattr(gr, "ImageSlider")

    def process_ui(img, task: str, cutout_model: str, tile: int, alpha_matting: bool, only_mask: bool, fmt: str):
        if img is None:
            return None, None, None, "Upload an image to start.", logger.text()
        try:
            t0 = time.perf_counter()
            logger.step(f"Running {task} on {img.width}x{img.height} (model={cutout_model}, tile={tile})...")
            if task == "remove-bg":
                res = _remove_bg(img, cutout_model, alpha_matting=alpha_matting, only_mask=only_mask, logger=logger)
            elif task == "upscale-x2":
                res = _upscale_image(img, models_dir, 2, args.device, tile=int(tile), logger=logger)
            elif task == "upscale-x4":
                res = _upscale_image(img, models_dir, 4, args.device, tile=int(tile), logger=logger)
            else:
                cut = _remove_bg(img, cutout_model, alpha_matting=alpha_matting, only_mask=False, logger=logger)
                res = _upscale_image(cut, models_dir, 4, args.device, tile=int(tile), logger=logger)
            ext = fmt.lower()
            out_file = out_dir / f"vision_{task}_{time.strftime('%Y%m%d-%H%M%S')}.{ext}"
            save_img = res.convert("RGB") if ext in ("jpg", "jpeg") else res
            save_img.save(out_file)
            elapsed = time.perf_counter() - t0
            summary = f"Completed {task} ({img.width}x{img.height} -> {res.width}x{res.height}) in {elapsed:.2f}s -> {out_file.name}"
            logger.ok(summary)
            slider_val = (img.convert("RGB").resize(res.size), res.convert("RGB")) if has_slider else res
            return slider_val, res, str(out_file), f"**✓ {summary}**", logger.text()
        except Exception as exc:
            logger.error(f"Vision Studio failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Real-ESRGAN Upscaler & BiRefNet Cutout Studio") as demo:
        render_studio_header(
            "Real-ESRGAN 4× Super-Resolution & BiRefNet Cutout Studio",
            "Upscale images 2×/4× with tiled Spandrel inference and create clean alpha-matted transparent cutouts.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Input Image (Drag & Drop)", height=360)
                task_dd = gr.Radio(
                    ["remove-bg", "upscale-x2", "upscale-x4", "cutout-and-upscale"],
                    value="upscale-x4",
                    label="Operation",
                )
                cm_dd = gr.Dropdown(
                    ["birefnet-general-lite", "birefnet-general", "birefnet-portrait", "isnet-general-use", "u2net"],
                    value="birefnet-general-lite",
                    label="Background Removal Model",
                )
                with gr.Row():
                    tile_dd = gr.Dropdown([0, 256, 512, 768], value=int(args.tile), label="Tile Size (0 = Off)")
                    fmt_dd = gr.Dropdown(["PNG", "WEBP", "JPG"], value="PNG", label="Output Format")
                with gr.Row():
                    am_cb = gr.Checkbox(value=False, label="Alpha Matting (Finer hair edges)")
                    msk_cb = gr.Checkbox(value=False, label="Return Binary Mask Only")
                btn = gr.Button("◈ Process Image", variant="primary", size="lg")
            with gr.Column(scale=6):
                if has_slider:
                    cmp_out = gr.ImageSlider(label="Before / After Comparison", height=380)
                else:
                    cmp_out = gr.Image(type="pil", label="Processed Result", height=380)
                status = gr.Markdown("")
                with gr.Tabs():
                    with gr.Tab("Full Result (with Alpha)"):
                        full_out = gr.Image(type="pil", label="Output Image")
                    with gr.Tab("Download File"):
                        file_out = gr.File(label="Saved Output")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(process_ui, [img_in, task_dd, cm_dd, tile_dd, am_cb, msk_cb, fmt_dd], [cmp_out, full_out, file_out, status, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


def main() -> int:
    parser = argparse.ArgumentParser(description="LocalSpace Vision Studio Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_pr = sub.add_parser("process")
    p_pr.add_argument("--task", required=True, choices=["remove-bg", "upscale-x2", "upscale-x4", "cutout-and-upscale"])
    p_pr.add_argument("--input", required=True)
    p_pr.add_argument("--cutout-model", default="birefnet-general-lite")
    p_pr.add_argument("--models-dir", required=True)
    p_pr.add_argument("--output-dir", default=".")
    p_pr.add_argument("--device", default="cpu")
    p_pr.add_argument("--tile", type=int, default=512)

    p_ui = sub.add_parser("webui")
    p_ui.add_argument("--models-dir", required=True)
    p_ui.add_argument("--output-dir", default=".")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=7863)
    p_ui.add_argument("--device", default="cpu")
    p_ui.add_argument("--tile", type=int, default=512)

    args = parser.parse_args()
    return run_process(args) if args.cmd == "process" else run_webui(args)


if __name__ == "__main__":
    raise SystemExit(main())
