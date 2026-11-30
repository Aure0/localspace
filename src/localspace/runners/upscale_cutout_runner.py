#!/usr/bin/env python3
"""LocalSpace Vision Studio runner: Real-ESRGAN (Spandrel) + BiRefNet (rembg)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def _ensure_upscaler_weights(models_dir: Path, scale: int) -> Path:
    from huggingface_hub import hf_hub_download

    fname = "RealESRGAN_x2.pth" if scale == 2 else "RealESRGAN_x4.pth"
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / fname
    if target.exists() and target.stat().st_size > 0:
        return target
    print(f"Downloading {fname} from HuggingFace (ai-forever/Real-ESRGAN)...", flush=True)
    downloaded = hf_hub_download(
        repo_id="ai-forever/Real-ESRGAN",
        filename=fname,
        local_dir=str(models_dir),
    )
    return Path(downloaded)


_UPSCALER_CACHE: dict[tuple[int, str], tuple] = {}
_REMBG_CACHE: dict[str, object] = {}


def _get_upscaler(models_dir: Path, scale: int, device: str):
    import spandrel
    import torch

    dev = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
    key = (scale, str(dev))
    if key in _UPSCALER_CACHE:
        return _UPSCALER_CACHE[key]

    weights = _ensure_upscaler_weights(models_dir, scale)
    print(f"Loading Real-ESRGAN x{scale} via Spandrel on {dev}...", flush=True)
    model = spandrel.ModelLoader(device=dev).load_from_file(str(weights))
    model.eval()
    use_half = dev.type == "cuda"
    if use_half:
        model = model.half()
    _UPSCALER_CACHE[key] = (model, dev, use_half)
    return model, dev, use_half


def _upscale_image(img, models_dir: Path, scale: int, device: str, tile: int = 512):
    import numpy as np
    import torch
    from PIL import Image

    model, dev, use_half = _get_upscaler(models_dir, scale, device)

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


def _remove_bg(img, model_name: str):
    from rembg import new_session, remove

    session = _REMBG_CACHE.get(model_name)
    if session is None:
        print(f"Loading background removal model '{model_name}'...", flush=True)
        session = new_session(model_name)
        _REMBG_CACHE[model_name] = session
    return remove(img, session=session)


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
        cut = _remove_bg(img, args.cutout_model)
        res = _upscale_image(cut, models_dir, scale=4, device=args.device, tile=args.tile)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_file = out_dir / f"{src.stem}_{args.task}_{stamp}.png"
    res.save(out_file)
    print(
        f"Done in {time.perf_counter() - t0:.2f}s · Output: {res.width}x{res.height} -> {out_file}",
        flush=True,
    )
    print(f"LOCALSPACE_OUTPUT:{out_file}", flush=True)
    return 0


def run_webui(args: argparse.Namespace) -> int:
    import gradio as gr

    models_dir = Path(args.models_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def process_ui(img, task: str, cutout_model: str):
        if img is None:
            return None, "Upload an image to start."
        t0 = time.perf_counter()
        if task == "remove-bg":
            res = _remove_bg(img, cutout_model)
        elif task == "upscale-x2":
            res = _upscale_image(img, models_dir, 2, args.device, args.tile)
        elif task == "upscale-x4":
            res = _upscale_image(img, models_dir, 4, args.device, args.tile)
        else:
            res = _upscale_image(_remove_bg(img, cutout_model), models_dir, 4, args.device, args.tile)
        out_file = out_dir / f"vision_{task}_{time.strftime('%Y%m%d-%H%M%S')}.png"
        res.save(out_file)
        return res, f"Completed {task} ({res.width}x{res.height}) in {time.perf_counter() - t0:.2f}s -> {out_file.name}"

    with gr.Blocks(title="LocalSpace · Vision Studio") as demo:
        gr.Markdown("# ✨ Real-ESRGAN Upscaler & BiRefNet Cutout Studio")
        with gr.Row():
            img_in = gr.Image(type="pil", label="Input Image")
            img_out = gr.Image(type="pil", label="Result")
        with gr.Row():
            task_dd = gr.Dropdown(
                ["remove-bg", "upscale-x4", "upscale-x2", "cutout-and-upscale"],
                value="remove-bg",
                label="Operation",
            )
            cm_dd = gr.Dropdown(
                ["birefnet-general-lite", "birefnet-general", "isnet-general-use", "u2net"],
                value="birefnet-general-lite",
                label="Background Model",
            )
            btn = gr.Button("Run", variant="primary")
        info = gr.Markdown()
        btn.click(process_ui, [img_in, task_dd, cm_dd], [img_out, info])

    demo.launch(server_name=args.host, server_port=args.port, show_error=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LocalSpace Real-ESRGAN & BiRefNet Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pr = sub.add_parser("process")
    p_pr.add_argument("--input", required=True)
    p_pr.add_argument("--task", default="remove-bg")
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
    if args.cmd == "process":
        return run_process(args)
    return run_webui(args)


if __name__ == "__main__":
    raise SystemExit(main())
