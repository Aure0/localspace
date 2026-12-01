#!/usr/bin/env python3
"""LocalSpace Vision Studios: Face Restore (GFPGAN/CodeFormer/RestoreFormer), SAM 2, Florence-2, CLIP Interrogator & YOLO11."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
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
# Face Restore Studio (GFPGAN v1.4 / v1.3, CodeFormer, RestoreFormer + Real-ESRGAN)
# ═══════════════════════════════════════════════════════════════════════════════

_FACE_MODELS: dict[str, dict[str, str]] = {
    "GFPGAN v1.4 (Recommended — Sharp & Clean)": {
        "filename": "GFPGANv1.4.pth",
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        "kind": "face",
    },
    "CodeFormer (Best Fidelity Control)": {
        "filename": "codeformer.pth",
        "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        "kind": "codeformer",
    },
    "GFPGAN v1.3 (Natural Portrait)": {
        "filename": "GFPGANv1.3.pth",
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth",
        "kind": "face",
    },
    "RestoreFormer (High-Detail Portrait)": {
        "filename": "RestoreFormer.pth",
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/RestoreFormer.pth",
        "kind": "face",
    },
    "Real-ESRGAN x2 (Whole-Image Enhance)": {
        "filename": "RealESRGAN_x2.pth",
        "hf_repo": "ai-forever/Real-ESRGAN",
        "kind": "upscale",
    },
    "Real-ESRGAN x4 (Whole-Image Upscale)": {
        "filename": "RealESRGAN_x4.pth",
        "hf_repo": "ai-forever/Real-ESRGAN",
        "kind": "upscale",
    },
}

_SPANDREL_CACHE: dict[tuple[str, str], Any] = {}


def _download_file(url: str, dest: Path, logger: StudioLogger | None = None) -> Path:
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    msg = f"Downloading model weights {dest.name}..."
    if logger:
        logger.step(msg)
    else:
        print(msg, flush=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "LocalSpace/0.3"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            last_pct = -1
            with tmp.open("wb") as fh:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = int(done * 100 / total)
                        if pct >= last_pct + 15:
                            last_pct = pct
                            pmsg = f"  {dest.name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB ({pct}%)"
                            if logger:
                                logger.log(pmsg)
                            else:
                                print(pmsg, flush=True)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    done_msg = f"Cached {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)"
    if logger:
        logger.ok(done_msg)
    else:
        print(done_msg, flush=True)
    return dest


def _ensure_weight(spec: dict[str, str], models_dir: Path, logger: StudioLogger | None = None) -> Path:
    target = models_dir / "face-restore" / spec["filename"]
    if target.exists() and target.stat().st_size > 100_000:
        return target
    if "url" in spec:
        return _download_file(spec["url"], target, logger=logger)
    from huggingface_hub import hf_hub_download

    target.parent.mkdir(parents=True, exist_ok=True)
    if logger:
        logger.step(f"Downloading {spec['filename']} from HuggingFace ({spec['hf_repo']})...")
    else:
        print(f"Downloading {spec['filename']} from {spec['hf_repo']}...", flush=True)
    path = hf_hub_download(repo_id=spec["hf_repo"], filename=spec["filename"], local_dir=str(target.parent))
    return Path(path)


def _load_spandrel(weight_path: Path, device: str, logger: StudioLogger | None = None):
    import spandrel
    import torch

    dev = "cuda" if (device != "cpu" and torch.cuda.is_available()) else "cpu"
    key = (str(weight_path), dev)
    if key in _SPANDREL_CACHE:
        return _SPANDREL_CACHE[key], dev

    if logger:
        logger.step(f"Loading {weight_path.name} via Spandrel on {dev.upper()}...")
    else:
        print(f"Loading {weight_path.name} on {dev.upper()}...", flush=True)
    model = spandrel.ModelLoader(device=torch.device(dev)).load_from_file(str(weight_path))
    model.eval()
    _SPANDREL_CACHE[key] = model
    if logger:
        logger.ok(f"Loaded architecture: {model.architecture.name} on {dev.upper()}")
    return model, dev


def _run_tiled_spandrel(model: Any, rgb_np: Any, dev: str, tile: int = 512) -> Any:
    import numpy as np
    import torch

    arr = rgb_np.astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dev)
    scale = max(1, int(getattr(model, "scale", 1)))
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
                    out[
                        :,
                        :,
                        y * scale : min(h, y + tile) * scale,
                        x * scale : min(w, x + tile) * scale,
                    ] = patch[:, :, oy0:oy1, ox0:ox1]
    return (out.squeeze(0).float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def _detect_faces_cv2(rgb_np: Any, min_neighbors: int = 5) -> list[tuple[int, int, int, int]]:
    import cv2

    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    cascades = [
        Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml",
        Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml",
    ]
    faces: list[tuple[int, int, int, int]] = []
    min_dim = max(32, min(rgb_np.shape[0], rgb_np.shape[1]) // 16)
    for cpath in cascades:
        if not cpath.exists():
            continue
        clf = cv2.CascadeClassifier(str(cpath))
        detected = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=min_neighbors, minSize=(min_dim, min_dim))
        if len(detected) > 0:
            faces = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in detected]
            break
    return faces


def _restore_face_patch(
    model: Any,
    patch_rgb: Any,
    dev: str,
    kind: str,
    fidelity: float,
) -> Any:
    import cv2
    import numpy as np
    import torch

    ph, pw = patch_rgb.shape[:2]
    resized = cv2.resize(patch_rgb, (512, 512), interpolation=cv2.INTER_CUBIC)
    arr = resized.astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dev)

    with torch.inference_mode():
        if kind == "codeformer":
            # CodeFormer expects [-1, 1] normalized input on inner model or [0, 1] via spandrel wrapper
            try:
                out_t = model.model(t * 2.0 - 1.0, w=float(fidelity), adain=True)[0]
                out_t = (out_t * 0.5 + 0.5).clamp(0, 1)
            except Exception:
                out_t = model(t).clamp(0, 1)
        else:
            out_t = model(t).clamp(0, 1)

    restored_512 = (out_t.squeeze(0).float().permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    # Apply fidelity identity blending for non-CodeFormer models (0.0 = 100% restored, 1.0 = 60% restored + 40% original)
    if kind != "codeformer" and fidelity > 0.0:
        alpha = max(0.25, 1.0 - float(fidelity) * 0.65)
        restored_512 = cv2.addWeighted(restored_512, alpha, resized, 1.0 - alpha, 0)
    return cv2.resize(restored_512, (pw, ph), interpolation=cv2.INTER_LANCZOS4)


def _color_match_lab(src_rgb: Any, ref_rgb: Any) -> Any:
    import cv2
    import numpy as np

    src_lab = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    for c in (1, 2):
        s_mean, s_std = src_lab[:, :, c].mean(), src_lab[:, :, c].std() + 1e-5
        r_mean, r_std = ref_lab[:, :, c].mean(), ref_lab[:, :, c].std() + 1e-5
        src_lab[:, :, c] = ((src_lab[:, :, c] - s_mean) * (r_std / s_std) + r_mean).clip(0, 255)
    return cv2.cvtColor(src_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _process_face_restore(
    pil_img: Any,
    model_label: str,
    upscale: int,
    fidelity: float,
    bg_upsampler: str,
    detection_mode: str,
    face_padding: float,
    tile_size: int,
    color_match: bool,
    sharpen: float,
    output_format: str,
    device_arg: str,
    models_dir: Path,
    output_dir: Path,
    logger: StudioLogger | None = None,
) -> tuple[Any, list[Any], Path, str]:
    import cv2
    import numpy as np
    from PIL import Image

    t0 = time.perf_counter()
    rgb = np.array(pil_img.convert("RGB"))
    orig_h, orig_w = rgb.shape[:2]
    if logger:
        logger.step(
            f"Starting Face Restore ({model_label} | upscale={upscale}x | fidelity={fidelity:.2f} | "
            f"bg={bg_upsampler} | mode={detection_mode} | input={orig_w}x{orig_h})"
        )

    spec = _FACE_MODELS.get(model_label) or next(iter(_FACE_MODELS.values()))
    weight_path = _ensure_weight(spec, models_dir, logger=logger)
    model, dev = _load_spandrel(weight_path, device_arg, logger=logger)

    face_crops: list[Any] = []

    if spec["kind"] == "upscale":
        if logger:
            logger.step(f"Running whole-image Real-ESRGAN enhancement (tile={tile_size})...")
        result_rgb = _run_tiled_spandrel(model, rgb, dev, tile=tile_size)
        if upscale > 0:
            target_w, target_h = orig_w * upscale, orig_h * upscale
            if result_rgb.shape[1] != target_w or result_rgb.shape[0] != target_h:
                result_rgb = cv2.resize(result_rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    else:
        # Step 1: Optional background upscaling
        target_w, target_h = orig_w * upscale, orig_h * upscale
        if bg_upsampler in ("Real-ESRGAN x2", "Real-ESRGAN x4") and upscale > 1:
            bg_key = (
                "Real-ESRGAN x2 (Whole-Image Enhance)"
                if bg_upsampler == "Real-ESRGAN x2"
                else "Real-ESRGAN x4 (Whole-Image Upscale)"
            )
            bg_w = _ensure_weight(_FACE_MODELS[bg_key], models_dir, logger=logger)
            bg_model, bg_dev = _load_spandrel(bg_w, device_arg, logger=logger)
            if logger:
                logger.step(f"Upscaling background with {bg_upsampler} (tile={tile_size})...")
            canvas = _run_tiled_spandrel(bg_model, rgb, bg_dev, tile=tile_size)
            if canvas.shape[1] != target_w or canvas.shape[0] != target_h:
                canvas = cv2.resize(canvas, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        elif upscale > 1:
            canvas = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        else:
            canvas = rgb.copy()

        # Step 2: Face detection & restoration
        if detection_mode == "Pre-Aligned / Whole Portrait":
            if logger:
                logger.step("Restoring whole image as aligned face portrait...")
            restored_full = _restore_face_patch(model, canvas, dev, spec["kind"], fidelity)
            if color_match:
                restored_full = _color_match_lab(restored_full, canvas)
            face_crops.append(Image.fromarray(restored_full))
            result_rgb = restored_full
        else:
            faces = _detect_faces_cv2(rgb)
            if logger:
                logger.log(f"Detected {len(faces)} face(s) in image.")
            if not faces:
                if logger:
                    logger.warn("No frontal face bounding box detected — restoring full portrait crop directly.")
                restored_full = _restore_face_patch(model, canvas, dev, spec["kind"], fidelity)
                if color_match:
                    restored_full = _color_match_lab(restored_full, canvas)
                face_crops.append(Image.fromarray(restored_full))
                result_rgb = restored_full
            else:
                if detection_mode == "Center Face Only" and len(faces) > 1:
                    cx_img, cy_img = orig_w / 2.0, orig_h / 2.0
                    faces.sort(key=lambda f: (f[0] + f[2] / 2 - cx_img) ** 2 + (f[1] + f[3] / 2 - cy_img) ** 2)
                    faces = faces[:1]

                result_rgb = canvas.copy()
                ch, cw = result_rgb.shape[:2]
                for idx, (fx, fy, fw, fh) in enumerate(faces, start=1):
                    side = int(max(fw, fh) * face_padding * upscale)
                    cx = int((fx + fw / 2.0) * upscale)
                    cy = int((fy + fh * 0.45) * upscale)
                    x0 = max(0, cx - side // 2)
                    y0 = max(0, cy - side // 2)
                    x1 = min(cw, x0 + side)
                    y1 = min(ch, y0 + side)
                    if x1 - x0 < 24 or y1 - y0 < 24:
                        continue
                    if logger:
                        logger.step(f"Restoring Face #{idx} ({x1 - x0}x{y1 - y0}px)...")
                    patch = result_rgb[y0:y1, x0:x1]
                    restored_patch = _restore_face_patch(model, patch, dev, spec["kind"], fidelity)
                    if color_match:
                        restored_patch = _color_match_lab(restored_patch, patch)
                    face_crops.append(Image.fromarray(restored_patch))

                    # Smooth feathered elliptical blend mask to eliminate seams
                    ph, pw = patch.shape[:2]
                    mask = np.zeros((ph, pw), dtype=np.float32)
                    cv2.ellipse(
                        mask,
                        (pw // 2, ph // 2),
                        (int(pw * 0.44), int(ph * 0.46)),
                        0,
                        0,
                        360,
                        1.0,
                        -1,
                    )
                    ksize = max(15, (min(ph, pw) // 8) | 1)
                    mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)[:, :, None]
                    blended = (restored_patch.astype(np.float32) * mask + patch.astype(np.float32) * (1.0 - mask))
                    result_rgb[y0:y1, x0:x1] = blended.clip(0, 255).astype(np.uint8)

    # Optional crisp unsharp polish
    if sharpen > 0.01:
        blur = cv2.GaussianBlur(result_rgb, (0, 0), sigmaX=1.5)
        result_rgb = cv2.addWeighted(result_rgb, 1.0 + sharpen * 0.6, blur, -sharpen * 0.6, 0)

    out_pil = Image.fromarray(result_rgb)
    output_dir.mkdir(parents=True, exist_ok=True)
    ext = output_format.lower().replace("jpeg", "jpg")
    out_path = output_dir / f"face-restore-{_stamp()}.{ext}"
    save_kwargs: dict[str, Any] = {}
    if ext == "jpg" or ext == "webp":
        save_kwargs["quality"] = 95
    out_pil.save(out_path, **save_kwargs)

    elapsed = time.perf_counter() - t0
    summary = (
        f"Restored in {elapsed:.2f}s · {orig_w}x{orig_h} -> {out_pil.width}x{out_pil.height} "
        f"({len(face_crops)} face(s)) · Saved: {out_path.name}"
    )
    if logger:
        logger.ok(summary)
    return out_pil, face_crops, out_path, summary


def _launch_face_restore_webui(args: argparse.Namespace) -> int:
    import gradio as gr

    logger = StudioLogger("Face Restore Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    models_dir = Path(args.models_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.step(f"Booting Face Restore Studio on {badge}")
    has_slider = hasattr(gr, "ImageSlider")

    def on_restore(
        img,
        model_label: str,
        upscale: int,
        fidelity: float,
        bg_upsampler: str,
        detection_mode: str,
        face_padding: float,
        tile_size: int,
        color_match: bool,
        sharpen: float,
        output_format: str,
    ):
        if img is None:
            logger.warn("Please upload or drag-and-drop a portrait image first.")
            return None, None, [], None, "Upload an image to restore.", logger.text()
        try:
            out_pil, crops, out_path, summary = _process_face_restore(
                pil_img=img,
                model_label=model_label,
                upscale=int(upscale),
                fidelity=float(fidelity),
                bg_upsampler=bg_upsampler,
                detection_mode=detection_mode,
                face_padding=float(face_padding),
                tile_size=int(tile_size),
                color_match=bool(color_match),
                sharpen=float(sharpen),
                output_format=output_format,
                device_arg=args.device,
                models_dir=models_dir,
                output_dir=out_dir,
                logger=logger,
            )
            slider_val = (img.convert("RGB").resize(out_pil.size), out_pil) if has_slider else out_pil
            return slider_val, out_pil, crops, str(out_path), f"**✓ {summary}**", logger.text()
        except Exception as exc:
            logger.error(f"Restoration failed: {exc}", exc)
            return None, None, [], None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Face Restore Studio") as demo:
        render_studio_header(
            "Face Restore Studio (GFPGAN · CodeFormer · RestoreFormer)",
            "Restore blurry, vintage, compressed, or AI-distorted portraits with Before/After slider, background upscaling, and live logs.",
            badge,
            is_cuda,
            out_dir,
        )

        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Input Portrait (Drag & Drop or Click to Browse)", height=360)
                model_dd = gr.Dropdown(
                    choices=list(_FACE_MODELS.keys()),
                    value=list(_FACE_MODELS.keys())[0],
                    label="Restoration Model",
                )
                with gr.Row():
                    upscale_rd = gr.Radio([1, 2, 4], value=2, label="Upscale Factor")
                    bg_dd = gr.Dropdown(
                        ["None (Lanczos)", "Real-ESRGAN x2", "Real-ESRGAN x4"],
                        value="Real-ESRGAN x2",
                        label="Background Upsampler",
                    )
                fidelity_sl = gr.Slider(
                    0.0,
                    1.0,
                    value=0.5,
                    step=0.05,
                    label="Fidelity Weight (w) — 0.0 Max Restoration Detail ↔ 1.0 Max Identity Preservation",
                )
                with gr.Accordion("Advanced Face Detection, Tiling & Polish", open=False):
                    det_dd = gr.Dropdown(
                        ["Auto Detect All Faces", "Center Face Only", "Pre-Aligned / Whole Portrait"],
                        value="Auto Detect All Faces",
                        label="Face Detection Mode",
                    )
                    with gr.Row():
                        pad_sl = gr.Slider(1.3, 2.5, value=1.8, step=0.1, label="Face Crop Padding")
                        tile_dd = gr.Dropdown([0, 256, 512, 768], value=512, label="Upscale Tile Size (0=Off)")
                    with gr.Row():
                        color_cb = gr.Checkbox(value=True, label="Lab Color Match (Seamless Blend)")
                        sharpen_sl = gr.Slider(0.0, 1.0, value=0.15, step=0.05, label="Detail Unsharp Polish")
                    fmt_dd = gr.Dropdown(["PNG", "JPG", "WEBP"], value="PNG", label="Output Format")

                btn_run = gr.Button("✦ Restore Portrait", variant="primary", size="lg")

            with gr.Column(scale=6):
                if has_slider:
                    compare_out = gr.ImageSlider(label="Interactive Before / After Comparison", height=400)
                else:
                    compare_out = gr.Image(type="pil", label="Restored Result", height=400)
                status_md = gr.Markdown("Upload a portrait and click **✦ Restore Portrait**.")
                with gr.Tabs():
                    with gr.Tab("Full Resolution Output"):
                        full_out = gr.Image(type="pil", label="Restored Portrait (Full Res)")
                    with gr.Tab("Detected Restored Faces"):
                        faces_gal = gr.Gallery(label="Individual Restored Faces", columns=4, height=220)
                    with gr.Tab("Download File"):
                        file_out = gr.File(label="Saved High-Res Output")

        log_box = render_live_log_panel(logger, out_dir)
        btn_run.click(
            on_restore,
            inputs=[
                img_in,
                model_dd,
                upscale_rd,
                fidelity_sl,
                bg_dd,
                det_dd,
                pad_sl,
                tile_dd,
                color_cb,
                sharpen_sl,
                fmt_dd,
            ],
            outputs=[compare_out, full_out, faces_gal, file_out, status_md, log_box],
        )

    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# Florence-2 Vision Studio
# ═══════════════════════════════════════════════════════════════════════════════

_FLORENCE_TASKS = [
    "<MORE_DETAILED_CAPTION>",
    "<DETAILED_CAPTION>",
    "<CAPTION>",
    "<OD>",
    "<DENSE_REGION_CAPTION>",
    "<REGION_PROPOSAL>",
    "<OCR>",
    "<OCR_WITH_REGION>",
    "<CAPTION_TO_PHRASE_GROUNDING>",
    "<OPEN_VOCABULARY_DETECTION>",
]


def _draw_florence_boxes(pil_img: Any, parsed: Any) -> Any:
    from PIL import ImageDraw

    vis = pil_img.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    palette = ["#7aa2f7", "#9ece6a", "#e0af68", "#f7768e", "#bb9af7", "#7dcfff"]
    data = next(iter(parsed.values())) if isinstance(parsed, dict) and parsed else None
    if isinstance(data, dict) and "bboxes" in data:
        labels = data.get("labels") or data.get("bboxes_labels") or [""] * len(data["bboxes"])
        for i, (box, lbl) in enumerate(zip(data["bboxes"], labels, strict=False)):
            col = palette[i % len(palette)]
            x0, y0, x1, y1 = [float(v) for v in box]
            draw.rectangle([x0, y0, x1, y1], outline=col, width=3)
            if lbl:
                draw.text((x0 + 4, max(0, y0 - 14)), str(lbl), fill=col)
    elif isinstance(data, dict) and "quad_boxes" in data:
        labels = data.get("labels") or [""] * len(data["quad_boxes"])
        for i, (qb, lbl) in enumerate(zip(data["quad_boxes"], labels, strict=False)):
            col = palette[i % len(palette)]
            pts = [(qb[j], qb[j + 1]) for j in range(0, min(8, len(qb)), 2)]
            if len(pts) >= 4:
                draw.polygon(pts, outline=col)
                if lbl:
                    draw.text(pts[0], str(lbl), fill=col)
    return vis


def _launch_florence2_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    logger = StudioLogger("Florence-2 Vision Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, tuple[Any, Any]] = {}

    def run_florence(img, model_id: str, task_prompt: str, text_input: str, max_tokens: int, num_beams: int):
        if img is None:
            return None, "Upload an image first.", "", logger.text()
        try:
            t0 = time.perf_counter()
            dtype = torch.float16 if device == "cuda" else torch.float32
            if model_id not in cache:
                logger.step(f"Loading {model_id} on {device.upper()} ({dtype})...")
                proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
                mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=True).to(device)
                cache[model_id] = (proc, mdl)
                logger.ok(f"Loaded {model_id}")
            proc, mdl = cache[model_id]
            full_prompt = task_prompt + (text_input.strip() if text_input.strip() else "")
            logger.step(f"Running {task_prompt} (beams={num_beams}, max_tokens={max_tokens})...")
            rgb = img.convert("RGB")
            inputs = proc(text=full_prompt, images=rgb, return_tensors="pt").to(device, dtype)
            with torch.inference_mode():
                gen_ids = mdl.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=int(max_tokens),
                    num_beams=int(num_beams),
                )
            text = proc.batch_decode(gen_ids, skip_special_tokens=False)[0]
            parsed = proc.post_process_generation(text, task=task_prompt, image_size=(rgb.width, rgb.height))
            annotated = _draw_florence_boxes(rgb, parsed)
            val = parsed.get(task_prompt, parsed)
            pretty = json.dumps(val, indent=2, ensure_ascii=False) if isinstance(val, (dict, list)) else str(val)
            out_txt = out_dir / f"florence2-{_stamp()}.txt"
            out_txt.write_text(pretty + "\n", encoding="utf-8")
            logger.ok(f"Completed {task_prompt} in {time.perf_counter() - t0:.2f}s -> {out_txt.name}")
            return annotated, pretty, f"**✓ Completed in {time.perf_counter() - t0:.2f}s** (`{out_txt.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"Florence-2 error: {exc}", exc)
            return None, f"Error: {exc}", f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Florence-2 Vision Studio") as demo:
        render_studio_header(
            "Microsoft Florence-2 Multimodal Vision Studio",
            "Unified captioning, dense region descriptions, object detection, phrase grounding, and OCR with bounding-box overlay.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Input Image", height=340)
                model_dd = gr.Dropdown(
                    [
                        "microsoft/Florence-2-base",
                        "microsoft/Florence-2-large",
                        "microsoft/Florence-2-base-ft",
                        "microsoft/Florence-2-large-ft",
                    ],
                    value="microsoft/Florence-2-base",
                    label="Florence-2 Checkpoint",
                )
                task_dd = gr.Dropdown(_FLORENCE_TASKS, value="<MORE_DETAILED_CAPTION>", label="Vision Task")
                txt_in = gr.Textbox(
                    label="Optional Text Prompt (for Phrase Grounding / Open-Vocab Detection)",
                    placeholder="e.g. a red car, sunglasses, dog",
                )
                with gr.Row():
                    tok_sl = gr.Slider(64, 1024, value=512, step=32, label="Max New Tokens")
                    beam_sl = gr.Slider(1, 5, value=3, step=1, label="Beam Search Width")
                btn = gr.Button("✦ Run Florence-2", variant="primary", size="lg")
            with gr.Column(scale=6):
                img_out = gr.Image(type="pil", label="Annotated Output / Bounding Boxes", height=340)
                status_md = gr.Markdown("")
                text_out = gr.Textbox(label="Generated Caption / OCR / Structured Output", lines=10)
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(
            run_florence,
            inputs=[img_in, model_dd, task_dd, txt_in, tok_sl, beam_sl],
            outputs=[img_out, text_out, status_md, log_box],
        )
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# CLIP Interrogator Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_clip_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from clip_interrogator import Config, Interrogator

    logger = StudioLogger("CLIP Interrogator Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ci_cache: dict[tuple[str, str], Any] = {}

    def interrogate(img, mode: str, clip_model: str, caption_model: str, chunk_size: int, max_flavors: int):
        if img is None:
            return "", "Upload an image first.", logger.text()
        try:
            t0 = time.perf_counter()
            key = (clip_model, caption_model)
            if key not in ci_cache:
                logger.step(f"Loading CLIP ({clip_model}) + Captioner ({caption_model}) on {device.upper()}...")
                cfg = Config(clip_model_name=clip_model, caption_model_name=caption_model, chunk_size=int(chunk_size))
                cfg.device = device
                ci_cache[key] = Interrogator(cfg)
                logger.ok("CLIP Interrogator ready.")
            ci = ci_cache[key]
            rgb = img.convert("RGB")
            logger.step(f"Interrogating image (mode={mode}, max_flavors={max_flavors})...")
            if mode == "fast":
                prompt = ci.interrogate_fast(rgb)
            elif mode == "classic":
                prompt = ci.interrogate_classic(rgb)
            elif mode == "negative":
                prompt = ci.interrogate_negative(rgb)
            else:
                prompt = ci.interrogate(rgb, max_flavors=int(max_flavors))
            out_txt = out_dir / f"clip-prompt-{_stamp()}.txt"
            out_txt.write_text(prompt + "\n", encoding="utf-8")
            logger.ok(f"Prompt generated in {time.perf_counter() - t0:.2f}s -> {out_txt.name}")
            return prompt, f"**✓ Completed in {time.perf_counter() - t0:.2f}s** (`{out_txt.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"CLIP Interrogator failed: {exc}", exc)
            return "", f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · CLIP Interrogator Studio") as demo:
        render_studio_header(
            "CLIP Interrogator Prompt Reverse-Engineering Studio",
            "Turn any artwork or photograph into a rich Stable Diffusion / Flux / Midjourney style prompt.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Reference Image", height=340)
                mode_rd = gr.Radio(["best", "fast", "classic", "negative"], value="best", label="Interrogation Mode")
                clip_dd = gr.Dropdown(
                    [
                        "ViT-L-14/openai",
                        "ViT-H-14/laion2b_s32b_b79k",
                        "ViT-bigG-14/laion2b_s39b_b160k",
                    ],
                    value="ViT-L-14/openai",
                    label="CLIP Backbone",
                )
                cap_dd = gr.Dropdown(["blip-large", "blip-base", "blip2-2.7b"], value="blip-large", label="Caption Model")
                with gr.Row():
                    chunk_sl = gr.Slider(256, 2048, value=1024, step=256, label="Batch Chunk Size")
                    flav_sl = gr.Slider(2, 32, value=16, step=2, label="Max Style Flavors (best mode)")
                btn = gr.Button("✦ Reverse-Engineer Prompt", variant="primary", size="lg")
            with gr.Column(scale=6):
                prompt_out = gr.Textbox(label="Generated Prompt (Ready to Copy)", lines=12)
                status_md = gr.Markdown("")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(
            interrogate,
            inputs=[img_in, mode_rd, clip_dd, cap_dd, chunk_sl, flav_sl],
            outputs=[prompt_out, status_md, log_box],
        )
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# Ultralytics YOLO11 Detection / Segmentation / Pose Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_yolo_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from PIL import Image
    from ultralytics import YOLO

    logger = StudioLogger("YOLO11 Vision Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Any] = {}

    def detect_ui(
        img,
        model_name: str,
        conf: float,
        iou: float,
        imgsz: int,
        max_det: int,
        show_labels: bool,
        show_conf: bool,
        show_boxes: bool,
    ):
        if img is None:
            return None, "Upload an image first.", "", logger.text()
        try:
            t0 = time.perf_counter()
            if model_name not in cache:
                logger.step(f"Loading Ultralytics {model_name}...")
                cache[model_name] = YOLO(model_name)
                logger.ok(f"Loaded {model_name}")
            model = cache[model_name]
            dev_opt = "cpu" if device == "cpu" else None
            logger.step(f"Running inference ({model_name}, conf={conf:.2f}, iou={iou:.2f}, imgsz={imgsz})...")
            results = model.predict(
                source=img.convert("RGB"),
                conf=float(conf),
                iou=float(iou),
                imgsz=int(imgsz),
                max_det=int(max_det),
                device=dev_opt,
                verbose=False,
            )
            res = results[0]
            out_img = out_dir / f"yolo-{Path(model_name).stem}-{_stamp()}.png"
            plotted_bgr = res.plot(labels=show_labels, conf=show_conf, boxes=show_boxes)
            plotted_rgb = Image.fromarray(plotted_bgr[:, :, ::-1])
            plotted_rgb.save(out_img)

            rows: list[dict[str, Any]] = []
            counts: dict[str, int] = {}
            if res.boxes is not None:
                for b in res.boxes:
                    cid = int(b.cls.item())
                    lbl = res.names.get(cid, str(cid))
                    score = round(float(b.conf.item()), 3)
                    xyxy = [round(v, 1) for v in b.xyxy[0].tolist()]
                    counts[lbl] = counts.get(lbl, 0) + 1
                    rows.append({"class": lbl, "confidence": score, "bbox_xyxy": xyxy})
            summary = ", ".join(f"**{k}** ×{v}" for k, v in sorted(counts.items())) or "No objects detected."
            elapsed = time.perf_counter() - t0
            logger.ok(f"Detected {len(rows)} object(s) in {elapsed:.2f}s -> {out_img.name}")
            return (
                plotted_rgb,
                f"**✓ {len(rows)} detection(s) in {elapsed:.2f}s:** {summary}",
                json.dumps(rows, indent=2),
                logger.text(),
            )
        except Exception as exc:
            logger.error(f"YOLO inference failed: {exc}", exc)
            return None, f"**✖ Error:** `{exc}`", "", logger.text()

    with make_blocks("LocalSpace · Ultralytics YOLO11 Studio") as demo:
        render_studio_header(
            "Ultralytics YOLO11 Detection · Segmentation · Pose · OBB Studio",
            "Real-time object detection, instance masks, human skeleton pose estimation, and oriented bounding boxes.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Input Image", height=340)
                model_dd = gr.Dropdown(
                    [
                        "yolo11n.pt",
                        "yolo11s.pt",
                        "yolo11m.pt",
                        "yolo11l.pt",
                        "yolo11x.pt",
                        "yolo11n-seg.pt",
                        "yolo11m-seg.pt",
                        "yolo11n-pose.pt",
                        "yolo11m-pose.pt",
                        "yolo11n-obb.pt",
                    ],
                    value="yolo11n.pt",
                    label="YOLO11 Model & Task",
                )
                with gr.Row():
                    conf_sl = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence Threshold")
                    iou_sl = gr.Slider(0.10, 0.95, value=0.45, step=0.05, label="IoU NMS Threshold")
                with gr.Row():
                    imgsz_dd = gr.Dropdown([320, 480, 640, 960, 1280], value=640, label="Inference Image Size")
                    max_sl = gr.Slider(10, 300, value=100, step=10, label="Max Detections")
                with gr.Row():
                    lbl_cb = gr.Checkbox(value=True, label="Show Labels")
                    cnf_cb = gr.Checkbox(value=True, label="Show Confidence")
                    box_cb = gr.Checkbox(value=True, label="Show Boxes")
                btn = gr.Button("✦ Detect Objects", variant="primary", size="lg")
            with gr.Column(scale=6):
                img_out = gr.Image(type="pil", label="Annotated Detection Result", height=380)
                status_md = gr.Markdown("")
                json_out = gr.Code(label="Structured Detections (JSON)", language="json")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(
            detect_ui,
            inputs=[img_in, model_dd, conf_sl, iou_sl, imgsz_dd, max_sl, lbl_cb, cnf_cb, box_cb],
            outputs=[img_out, status_md, json_out, log_box],
        )
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# Segment Anything 2 (SAM 2.1) Interactive Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_sam2_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    logger = StudioLogger("SAM 2.1 Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_cache: dict[str, Any] = {}
    auto_cache: dict[tuple[Any, ...], Any] = {}

    def _draw_points(img, pts: list[list[int]], labels: list[int]):
        if img is None:
            return None
        vis = img.convert("RGB").copy()
        draw = ImageDraw.Draw(vis)
        r = max(5, min(vis.width, vis.height) // 80)
        for (px, py), lbl in zip(pts, labels, strict=False):
            col = "#9ece6a" if lbl == 1 else "#f7768e"
            draw.ellipse((px - r, py - r, px + r, py + r), fill=col, outline="white", width=2)
        return vis

    def on_click_point(img, point_type: str, pts: list, labels: list, evt: gr.SelectData):
        if img is None:
            return img, pts, labels, "Upload an image first."
        px, py = int(evt.index[0]), int(evt.index[1])
        lbl = 1 if point_type == "Foreground (+)" else 0
        pts = [*pts, [px, py]]
        labels = [*labels, lbl]
        logger.log(f"Added {'foreground (+)' if lbl == 1 else 'background (-)'} point at ({px}, {py})")
        return _draw_points(img, pts, labels), pts, labels, f"Selected {len(pts)} point(s): {pts}"

    def on_clear_points(img):
        return img, [], [], "Points cleared."

    def segment_points(img, model_id: str, pts: list, labels: list, multimask: bool):
        if img is None:
            return None, None, None, "Upload an image first.", logger.text()
        if not pts:
            return None, None, None, "Click at least one point on the image (or use Auto-Segment Everything).", logger.text()
        try:
            t0 = time.perf_counter()
            if model_id not in pred_cache:
                logger.step(f"Loading SAM 2 Predictor ({model_id}) on {device.upper()}...")
                pred_cache[model_id] = SAM2ImagePredictor.from_pretrained(model_id, device=device)
                logger.ok(f"Loaded {model_id}")
            predictor = pred_cache[model_id]
            img_np = np.array(img.convert("RGB"))
            with torch.inference_mode():
                predictor.set_image(img_np)
                masks, scores, _ = predictor.predict(
                    point_coords=np.array(pts),
                    point_labels=np.array(labels),
                    multimask_output=bool(multimask),
                )
            best_idx = int(np.argmax(scores))
            best = masks[best_idx] > 0
            overlay = img_np.copy()
            overlay[best] = (overlay[best] * 0.45 + np.array([122, 162, 247]) * 0.55).astype(np.uint8)
            rgba = np.dstack([img_np, (best.astype(np.uint8) * 255)])
            mask_img = Image.fromarray(best.astype(np.uint8) * 255)
            cutout_img = Image.fromarray(rgba, mode="RGBA")
            overlay_img = Image.fromarray(overlay)

            stamp = _stamp()
            out_cut = out_dir / f"sam2-cutout-{stamp}.png"
            cutout_img.save(out_cut)
            logger.ok(
                f"Segmented object (score={float(scores[best_idx]):.3f}) in {time.perf_counter() - t0:.2f}s -> {out_cut.name}"
            )
            return overlay_img, cutout_img, mask_img, f"**✓ Score {float(scores[best_idx]):.3f} · Saved `{out_cut.name}`**", logger.text()
        except Exception as exc:
            logger.error(f"SAM 2 failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    def segment_everything(img, model_id: str, pps: int, iou_th: float, stab_th: float, min_area: int):
        if img is None:
            return None, "Upload an image first.", logger.text()
        try:
            t0 = time.perf_counter()
            key = (model_id, int(pps), float(iou_th), float(stab_th), int(min_area))
            if key not in auto_cache:
                logger.step(f"Loading SAM 2 Automatic Mask Generator ({model_id})...")
                auto_cache[key] = SAM2AutomaticMaskGenerator.from_pretrained(
                    model_id,
                    device=device,
                    points_per_side=int(pps),
                    pred_iou_thresh=float(iou_th),
                    stability_score_thresh=float(stab_th),
                    min_mask_region_area=int(min_area),
                )
            gen = auto_cache[key]
            img_np = np.array(img.convert("RGB"))
            logger.step(f"Generating all masks (points_per_side={pps})...")
            with torch.inference_mode():
                masks = gen.generate(img_np)
            rng = np.random.default_rng(42)
            overlay = img_np.copy()
            for m in sorted(masks, key=lambda x: x["area"], reverse=True)[:80]:
                color = rng.integers(60, 240, size=3)
                seg = m["segmentation"]
                overlay[seg] = (overlay[seg] * 0.5 + color * 0.5).astype(np.uint8)
            out_img = Image.fromarray(overlay)
            out_path = out_dir / f"sam2-everything-{_stamp()}.png"
            out_img.save(out_path)
            logger.ok(f"Generated {len(masks)} masks in {time.perf_counter() - t0:.2f}s -> {out_path.name}")
            return out_img, f"**✓ Found {len(masks)} masks in {time.perf_counter() - t0:.2f}s** (`{out_path.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"SAM 2 auto-mask failed: {exc}", exc)
            return None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Segment Anything 2 (SAM 2.1) Studio") as demo:
        render_studio_header(
            "Meta Segment Anything 2 (SAM 2.1) Interactive Studio",
            "Click directly on objects to create pixel-accurate transparent RGBA cutouts, or auto-segment every object in a scene.",
            badge,
            is_cuda,
            out_dir,
        )
        model_dd = gr.Dropdown(
            [
                "facebook/sam2.1-hiera-tiny",
                "facebook/sam2.1-hiera-small",
                "facebook/sam2.1-hiera-base-plus",
                "facebook/sam2.1-hiera-large",
            ],
            value="facebook/sam2.1-hiera-tiny",
            label="SAM 2.1 Model Checkpoint",
        )
        pts_state = gr.State([])
        lbl_state = gr.State([])
        orig_state = gr.State(None)

        with gr.Tabs():
            with gr.Tab("Interactive Click-to-Segment"):
                with gr.Row():
                    with gr.Column(scale=5):
                        click_img = gr.Image(type="pil", label="Upload Image & Click Objects to Segment", height=380)
                        pt_mode = gr.Radio(["Foreground (+)", "Background (-)"], value="Foreground (+)", label="Click Mode")
                        with gr.Row():
                            multi_cb = gr.Checkbox(value=True, label="Multi-Mask Best Pick")
                            btn_clr = gr.Button("Clear Points")
                        pt_info = gr.Markdown("Upload an image, then click on the object you want to cut out.")
                        btn_seg = gr.Button("✦ Segment & Export Cutout", variant="primary", size="lg")
                    with gr.Column(scale=6):
                        with gr.Tabs():
                            with gr.Tab("Overlay"):
                                ov_out = gr.Image(type="pil", label="Mask Overlay", height=360)
                            with gr.Tab("Transparent Cutout (RGBA)"):
                                cut_out = gr.Image(type="pil", label="Transparent Cutout PNG", height=360)
                            with gr.Tab("Binary Mask"):
                                msk_out = gr.Image(type="pil", label="Binary Mask", height=360)
                        seg_status = gr.Markdown("")

                click_img.upload(lambda im: (im, [], [], "Image loaded — click on objects to add points."), [click_img], [orig_state, pts_state, lbl_state, pt_info])
                click_img.select(on_click_point, [orig_state, pt_mode, pts_state, lbl_state], [click_img, pts_state, lbl_state, pt_info])
                btn_clr.click(on_clear_points, [orig_state], [click_img, pts_state, lbl_state, pt_info])

            with gr.Tab("Auto-Segment Everything"), gr.Row():
                with gr.Column(scale=5):
                    auto_in = gr.Image(type="pil", label="Input Image", height=340)
                    pps_sl = gr.Slider(8, 64, value=32, step=8, label="Points Per Side (Density)")
                    with gr.Row():
                        iou_sl = gr.Slider(0.5, 0.99, value=0.86, step=0.02, label="Predicted IoU Threshold")
                        stab_sl = gr.Slider(0.5, 0.99, value=0.92, step=0.02, label="Stability Threshold")
                    area_sl = gr.Slider(0, 2000, value=100, step=50, label="Min Mask Region Area (px)")
                    btn_auto = gr.Button("✦ Segment Everything", variant="primary", size="lg")
                with gr.Column(scale=6):
                    auto_out = gr.Image(type="pil", label="All Detected Segments", height=380)
                    auto_status = gr.Markdown("")

        log_box = render_live_log_panel(logger, out_dir)
        btn_seg.click(segment_points, [orig_state, model_dd, pts_state, lbl_state, multi_cb], [ov_out, cut_out, msk_out, seg_status, log_box])
        btn_auto.click(segment_everything, [auto_in, model_dd, pps_sl, iou_sl, stab_sl, area_sl], [auto_out, auto_status, log_box])

    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# CLI / Terminal Fallback Tasks (kept working 100% for CLI & scripting!)
# ═══════════════════════════════════════════════════════════════════════════════

def _run_florence2(args: argparse.Namespace) -> None:
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    device = "cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_id = args.model or "microsoft/Florence-2-base"
    print(f"Loading {model_id} on {device.upper()}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=True).to(device)
    img = Image.open(args.input).convert("RGB")
    task_prompt = args.prompt_task or "<MORE_DETAILED_CAPTION>"
    inputs = processor(text=task_prompt, images=img, return_tensors="pt").to(device, dtype)
    with torch.inference_mode():
        gen_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=512,
            num_beams=3,
        )
    text = processor.batch_decode(gen_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(text, task=task_prompt, image_size=(img.width, img.height))
    result_str = str(parsed.get(task_prompt, parsed))
    print(f"\n[{task_prompt}]\n{result_str}\n", flush=True)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_txt = out_dir / f"florence2-{_stamp()}.txt"
    out_txt.write_text(f"Task: {task_prompt}\nImage: {args.input}\n\n{result_str}\n", encoding="utf-8")
    print(f"LOCALSPACE_OUTPUT:{out_txt}", flush=True)


def _run_clip_interrogator(args: argparse.Namespace) -> None:
    from clip_interrogator import Config, Interrogator
    from PIL import Image

    print(f"Loading CLIP Interrogator ({args.clip_model})...", flush=True)
    cfg = Config(clip_model_name=args.clip_model, caption_model_name=args.caption_model)
    if args.device == "cpu":
        cfg.device = "cpu"
    ci = Interrogator(cfg)
    img = Image.open(args.input).convert("RGB")
    prompt = ci.interrogate_fast(img) if args.mode == "fast" else (ci.interrogate_classic(img) if args.mode == "classic" else ci.interrogate(img))
    print(f"\nPrompt:\n{prompt}\n", flush=True)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_txt = out_dir / f"clip-prompt-{_stamp()}.txt"
    out_txt.write_text(prompt + "\n", encoding="utf-8")
    print(f"LOCALSPACE_OUTPUT:{out_txt}", flush=True)


def _run_yolo(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    model_name = args.model or "yolo11n.pt"
    print(f"Loading Ultralytics {model_name}...", flush=True)
    model = YOLO(model_name)
    device = "cpu" if args.device == "cpu" else None
    results = model.predict(source=args.input, conf=args.conf, device=device, verbose=False)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img = out_dir / f"yolo-{Path(args.input).stem}-{_stamp()}.png"
    res = results[0]
    res.save(filename=str(out_img))
    counts: dict[str, int] = {}
    if res.boxes is not None:
        for cls_id in res.boxes.cls.tolist():
            label = res.names.get(int(cls_id), str(int(cls_id)))
            counts[label] = counts.get(label, 0) + 1
    print("Detections:", ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())) or "none", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_img}", flush=True)


def _run_face_restore(args: argparse.Namespace) -> None:
    from PIL import Image

    pil = Image.open(args.input).convert("RGB")
    _, _, out_path, summary = _process_face_restore(
        pil_img=pil,
        model_label=list(_FACE_MODELS.keys())[0],
        upscale=int(args.upscale),
        fidelity=0.5,
        bg_upsampler="Real-ESRGAN x2",
        detection_mode="Auto Detect All Faces",
        face_padding=1.8,
        tile_size=512,
        color_match=True,
        sharpen=0.15,
        output_format="PNG",
        device_arg=args.device,
        models_dir=Path(args.models_dir).expanduser().resolve(),
        output_dir=Path(args.output_dir).expanduser().resolve(),
    )
    print(summary, flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_path}", flush=True)


def _run_sam2(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model_id = args.model or "facebook/sam2.1-hiera-tiny"
    device = "cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
    print(f"Loading SAM 2 ({model_id}) on {device.upper()}...", flush=True)
    img_np = np.array(Image.open(args.input).convert("RGB"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img = out_dir / f"sam2-{Path(args.input).stem}-{_stamp()}.png"
    if args.point:
        px, py = (int(v.strip()) for v in args.point.split(",", 1))
        predictor = SAM2ImagePredictor.from_pretrained(model_id, device=device)
        with torch.inference_mode():
            predictor.set_image(img_np)
            masks, scores, _ = predictor.predict(
                point_coords=np.array([[px, py]]), point_labels=np.array([1]), multimask_output=True
            )
        best = masks[int(np.argmax(scores))] > 0
        overlay = img_np.copy()
        overlay[best] = (overlay[best] * 0.45 + np.array([122, 162, 247]) * 0.55).astype(np.uint8)
        Image.fromarray(overlay).save(out_img)
    else:
        gen = SAM2AutomaticMaskGenerator.from_pretrained(model_id, device=device)
        with torch.inference_mode():
            masks = gen.generate(img_np)
        rng = np.random.default_rng(42)
        overlay = img_np.copy()
        for m in sorted(masks, key=lambda x: x["area"], reverse=True)[:40]:
            overlay[m["segmentation"]] = (overlay[m["segmentation"]] * 0.5 + rng.integers(60, 240, size=3) * 0.5).astype(np.uint8)
        Image.fromarray(overlay).save(out_img)
    print(f"LOCALSPACE_OUTPUT:{out_img}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Vision Tasks Runner & Gradio Studios")
    p.add_argument("--task", required=True, choices=["florence2", "clip", "yolo", "restore", "sam2"])
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7870)
    p.add_argument("--input", default="")
    p.add_argument("--models-dir", default=".")
    p.add_argument("--output-dir", default=".")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--model", default="")
    p.add_argument("--prompt-task", default="<MORE_DETAILED_CAPTION>")
    p.add_argument("--clip-model", default="ViT-L-14/openai")
    p.add_argument("--caption-model", default="blip-base")
    p.add_argument("--mode", default="fast", choices=["fast", "classic", "best"])
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--upscale", type=int, default=2)
    p.add_argument("--point", default="")
    args = p.parse_args()

    if args.webui:
        webui_dispatch = {
            "restore": _launch_face_restore_webui,
            "florence2": _launch_florence2_webui,
            "clip": _launch_clip_webui,
            "yolo": _launch_yolo_webui,
            "sam2": _launch_sam2_webui,
        }
        raise SystemExit(webui_dispatch[args.task](args))

    if not args.input:
        raise SystemExit("--input is required in CLI mode (or pass --webui to launch Studio).")
    cli_dispatch = {
        "florence2": _run_florence2,
        "clip": _run_clip_interrogator,
        "yolo": _run_yolo,
        "restore": _run_face_restore,
        "sam2": _run_sam2,
    }
    cli_dispatch[args.task](args)


if __name__ == "__main__":
    main()
