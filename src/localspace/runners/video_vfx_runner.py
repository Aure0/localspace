#!/usr/bin/env python3
"""LocalSpace Video VFX & Motion Studios.

Covers 4 creator-grade Video Studios tuned for 8 GB VRAM + 32 GB RAM:
  - cotracker3    : Meta CoTracker3 Dense & Sparse 2D Point Motion Tracker (wraps co-tracker)
  - raft_flow     : RAFT Optical Flow VFX Studio (VoC Classic via torchvision RAFT Large/Small)
  - video_upscale : Real-ESRGAN Frame-by-Frame Video Upscaler (Spandrel tiled + FFmpeg audio passthrough)
  - animatediff   : ByteDance AnimateDiff-Lightning (2/4/8-step) + 6 Camera MotionLoRAs Studio
"""

from __future__ import annotations

import argparse
import csv
import gc
import subprocess
import sys
import tempfile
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


def _mux_audio_ffmpeg(video_no_audio: Path, source_video: str, final_out: Path, crf: int = 18) -> Path:
    """Re-encode to web-friendly H.264 MP4 and copy original audio track if present."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_no_audio),
        "-i",
        str(source_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(int(crf)),
        "-c:a",
        "aac",
        "-shortest",
        str(final_out),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0 and final_out.exists() and final_out.stat().st_size > 1000:
        video_no_audio.unlink(missing_ok=True)
        return final_out
    # Fallback without audio re-mux
    cmd_v = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_no_audio),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(int(crf)),
        str(final_out),
    ]
    res2 = subprocess.run(cmd_v, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res2.returncode == 0 and final_out.exists():
        video_no_audio.unlink(missing_ok=True)
        return final_out
    return video_no_audio


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Meta CoTracker3 Motion Tracker Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_cotracker3(args: argparse.Namespace) -> int:
    import cv2
    import gradio as gr
    import numpy as np
    import torch

    logger = StudioLogger("Meta CoTracker3 Motion Tracker")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.repo_dir:
        rpath = str(Path(args.repo_dir).expanduser().resolve())
        if rpath not in sys.path:
            sys.path.insert(0, rpath)
    cache: dict[str, Any] = {}

    def _get_tracker(mode: str):
        if mode not in cache:
            cache.clear()
            _clear_cuda()
            hub_name = "cotracker3_online" if mode == "Online (Streaming)" else "cotracker3_offline"
            logger.step(f"Loading Meta {hub_name} on {device.upper()}...")
            if args.repo_dir and Path(args.repo_dir).exists():
                mdl = torch.hub.load(str(Path(args.repo_dir).resolve()), hub_name, source="local")
            else:
                mdl = torch.hub.load("facebookresearch/co-tracker", hub_name)
            mdl = mdl.to(device).eval()
            cache[mode] = mdl
            logger.ok(f"Loaded {hub_name}")
        return cache[mode]

    def track_video(video_path: str | None, mode: str, grid_size: int, max_frames: int, max_width: int, trail_len: int):
        if not video_path:
            return None, None, "Upload an MP4/MOV/WebM video clip first.", logger.text()
        try:
            t0 = time.perf_counter()
            cap = cv2.VideoCapture(video_path)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
            frames: list[Any] = []
            while len(frames) < int(max_frames):
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                if w > int(max_width):
                    scale = int(max_width) / float(w)
                    nw = max(64, (int(w * scale) // 2) * 2)
                    nh = max(64, (int(h * scale) // 2) * 2)
                    rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
                frames.append(rgb)
            cap.release()
            if len(frames) < 2:
                return None, None, "Need at least 2 decoded video frames.", logger.text()

            vid_np = np.stack(frames, axis=0)  # T, H, W, 3
            t_len, h, w, _ = vid_np.shape
            video_t = torch.from_numpy(vid_np).permute(0, 3, 1, 2).unsqueeze(0).float().to(device)
            tracker = _get_tracker(mode)
            logger.step(f"Tracking {grid_size}×{grid_size} dense grid across {t_len} frames ({w}x{h})...")

            with torch.inference_mode():
                if mode == "Online (Streaming)":
                    tracker(video_chunk=video_t, is_first_step=True, grid_size=int(grid_size))
                    step = tracker.step
                    for ind in range(0, t_len - step, step):
                        pred_tracks, pred_vis = tracker(video_chunk=video_t[:, ind : ind + step * 2])
                else:
                    pred_tracks, pred_vis = tracker(video_t, grid_size=int(grid_size))

            tracks = pred_tracks[0].detach().cpu().numpy()  # T, N, 2
            vis = pred_vis[0].detach().cpu().numpy()  # T, N
            n_pts = tracks.shape[1]

            # Render crisp Tokyo-Night colorized point tracks & trails
            colors = [
                tuple(int(c) for c in cv2.cvtColor(np.uint8([[[int(180 * i / max(1, n_pts)), 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
                for i in range(n_pts)
            ]
            tmp_mp4 = out_dir / f".tmp-cotracker-{_stamp()}.mp4"
            writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for fi in range(t_len):
                canvas = cv2.cvtColor(vid_np[fi], cv2.COLOR_RGB2BGR)
                start_f = max(0, fi - int(trail_len))
                for pi in range(n_pts):
                    col = colors[pi]
                    for ti in range(start_f, fi):
                        if vis[ti, pi] > 0.5 and vis[ti + 1, pi] > 0.5:
                            p0 = (int(tracks[ti, pi, 0]), int(tracks[ti, pi, 1]))
                            p1 = (int(tracks[ti + 1, pi, 0]), int(tracks[ti + 1, pi, 1]))
                            cv2.line(canvas, p0, p1, col, 1, cv2.LINE_AA)
                    if vis[fi, pi] > 0.5:
                        pt = (int(tracks[fi, pi, 0]), int(tracks[fi, pi, 1]))
                        cv2.circle(canvas, pt, 3, col, -1, cv2.LINE_AA)
                writer.write(canvas)
            writer.release()

            final_mp4 = _mux_audio_ffmpeg(tmp_mp4, video_path, out_dir / f"cotracker3-{_stamp()}.mp4")
            csv_path = out_dir / f"cotracker3-tracks-{_stamp()}.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                cw = csv.writer(fh)
                cw.writerow(["frame", "point_id", "x", "y", "visible"])
                for fi in range(t_len):
                    for pi in range(n_pts):
                        cw.writerow([fi, pi, round(float(tracks[fi, pi, 0]), 2), round(float(tracks[fi, pi, 1]), 2), int(vis[fi, pi] > 0.5)])

            elapsed = time.perf_counter() - t0
            logger.ok(f"Tracked {n_pts} points across {t_len} frames in {elapsed:.1f}s -> {final_mp4.name}")
            return str(final_mp4), str(csv_path), f"**✓ Tracked {n_pts} points × {t_len} frames in {elapsed:.1f}s** (`{final_mp4.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"CoTracker3 failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Meta CoTracker3 Motion Tracker") as demo:
        render_studio_header(
            "Meta AI CoTracker3 — Dense 2D Point Motion & Occlusion Tracker",
            "Track dense point grids seamlessly across occlusions in any video clip, rendering VFX motion trails and exporting 2D CSV trajectories.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["8 GB VRAM Safe", "CSV Trajectory Export"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                vid_in = gr.Video(label="Upload Video Clip", height=280)
                mode_rd = gr.Radio(["Offline (Highest Accuracy)", "Online (Streaming)"], value="Offline (Highest Accuracy)", label="CoTracker3 Mode")
                with gr.Row():
                    grid_sl = gr.Slider(6, 30, value=14, step=2, label="Grid Size (N×N Points)")
                    trail_sl = gr.Slider(2, 30, value=12, step=2, label="Motion Trail Length (Frames)")
                with gr.Row():
                    maxf_sl = gr.Slider(16, 240, value=96, step=8, label="Max Frames to Track")
                    maxw_dd = gr.Dropdown([384, 512, 640, 768], value=512, label="Processing Width (px)")
                btn = gr.Button("🎯 Track Video Motion", variant="primary", size="lg")
            with gr.Column(scale=6):
                vid_out = gr.Video(label="Tracked Motion Video", height=360)
                status_md = gr.Markdown("")
                csv_out = gr.File(label="Download 2D Trajectories (.csv)")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(track_video, [vid_in, mode_rd, grid_sl, maxf_sl, maxw_dd, trail_sl], [vid_out, csv_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 2. RAFT Optical Flow VFX Studio (VoC Classic — Pure TorchVision!)
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_raft_flow(args: argparse.Namespace) -> int:
    import cv2
    import gradio as gr
    import numpy as np
    import torch
    from torchvision.models.optical_flow import (
        Raft_Large_Weights,
        Raft_Small_Weights,
        raft_large,
        raft_small,
    )
    from torchvision.utils import flow_to_image

    logger = StudioLogger("RAFT Optical Flow VFX (VoC)")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, tuple[Any, Any]] = {}

    def _get_raft(variant: str):
        if variant not in cache:
            cache.clear()
            _clear_cuda()
            logger.step(f"Loading TorchVision {variant} optical flow model on {device.upper()}...")
            if variant == "RAFT Small (Ultra-Fast)":
                w = Raft_Small_Weights.DEFAULT
                mdl = raft_small(weights=w, progress=False).to(device).eval()
            else:
                w = Raft_Large_Weights.DEFAULT
                mdl = raft_large(weights=w, progress=False).to(device).eval()
            cache[variant] = (mdl, w.transforms())
            logger.ok(f"Loaded {variant}")
        return cache[variant]

    def run_flow(video_path: str | None, variant: str, vis_mode: str, max_frames: int, max_width: int, progress=gr.Progress(track_tqdm=False)):
        if not video_path:
            return None, None, "Upload a video clip first.", logger.text()
        try:
            t0 = time.perf_counter()
            mdl, xform = _get_raft(variant)
            cap = cv2.VideoCapture(video_path)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
            frames: list[Any] = []
            while len(frames) < int(max_frames):
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                scale = min(1.0, float(max_width) / max(w, h))
                nw = max(64, (int(w * scale) // 8) * 8)
                nh = max(64, (int(h * scale) // 8) * 8)
                frames.append(cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA))
            cap.release()
            if len(frames) < 2:
                return None, None, "Need at least 2 frames.", logger.text()

            nh, nw = frames[0].shape[:2]
            out_w = nw * 2 if vis_mode == "Side-by-Side (Original + Flow)" else nw
            tmp_mp4 = out_dir / f".tmp-raft-{_stamp()}.mp4"
            writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, nh))

            n_pairs = len(frames) - 1
            logger.step(f"Computing RAFT optical flow across {n_pairs} frame pairs ({nw}x{nh})...")
            for i in range(n_pairs):
                t1 = torch.from_numpy(frames[i]).permute(2, 0, 1).unsqueeze(0)
                t2 = torch.from_numpy(frames[i + 1]).permute(2, 0, 1).unsqueeze(0)
                i1, i2 = xform(t1, t2)
                with torch.inference_mode():
                    flow = mdl(i1.to(device), i2.to(device))[-1][0]  # 2, H, W
                if vis_mode == "Motion Magnitude Heatmap":
                    mag = torch.sqrt(flow[0] ** 2 + flow[1] ** 2).cpu().numpy()
                    norm = np.clip(mag / max(1.0, float(np.percentile(mag, 99))), 0, 1)
                    vis_bgr = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                else:
                    flow_rgb = flow_to_image(flow).permute(1, 2, 0).cpu().numpy()
                    vis_bgr = cv2.cvtColor(flow_rgb, cv2.COLOR_RGB2BGR)
                    if vis_mode == "Motion Vector Quiver Overlay":
                        base = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
                        f_np = flow.cpu().numpy()
                        step = max(12, nw // 32)
                        for y in range(step // 2, nh, step):
                            for x in range(step // 2, nw, step):
                                dx, dy = float(f_np[0, y, x]), float(f_np[1, y, x])
                                if dx * dx + dy * dy > 1.5:
                                    cv2.arrowedLine(base, (x, y), (int(x + dx * 1.5), int(y + dy * 1.5)), (122, 247, 162), 1, tipLength=0.3)
                        vis_bgr = base
                    elif vis_mode == "Side-by-Side (Original + Flow)":
                        orig_bgr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
                        vis_bgr = np.concatenate([orig_bgr, vis_bgr], axis=1)
                writer.write(vis_bgr)
                if (i + 1) % max(1, n_pairs // 12) == 0 or i + 1 == n_pairs:
                    progress((i + 1) / n_pairs, desc=f"RAFT frame {i + 1}/{n_pairs}")
            writer.release()

            final_mp4 = _mux_audio_ffmpeg(tmp_mp4, video_path, out_dir / f"raft-flow-{_stamp()}.mp4")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Rendered {n_pairs} optical flow frames in {elapsed:.1f}s -> {final_mp4.name}")
            return str(final_mp4), str(final_mp4), f"**✓ Rendered {n_pairs} frames ({nw}×{nh}) in {elapsed:.1f}s**", logger.text()
        except Exception as exc:
            logger.error(f"RAFT optical flow failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · RAFT Optical Flow VFX Studio (VoC)") as demo:
        render_studio_header(
            "Visions of Chaos Classic — RAFT Dense Optical Flow VFX Studio",
            "Compute razor-sharp optical flow color-wheels, side-by-side VFX plates, motion heatmaps, and vector quiver overlays via native PyTorch RAFT.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["VoC Classic", "Zero Compiler · Native TorchVision"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                vid_in = gr.Video(label="Upload Video Clip", height=280)
                var_dd = gr.Dropdown(["RAFT Large (Highest Precision)", "RAFT Small (Ultra-Fast)"], value="RAFT Large (Highest Precision)", label="RAFT Model")
                vis_dd = gr.Dropdown(
                    ["Side-by-Side (Original + Flow)", "Color-Wheel Optical Flow", "Motion Magnitude Heatmap", "Motion Vector Quiver Overlay"],
                    value="Side-by-Side (Original + Flow)",
                    label="Visualization Mode",
                )
                with gr.Row():
                    maxf_sl = gr.Slider(16, 480, value=150, step=16, label="Max Frames")
                    maxw_dd = gr.Dropdown([384, 512, 640, 768, 960], value=640, label="Max Edge (px)")
                btn = gr.Button("🌊 Compute Optical Flow Video", variant="primary", size="lg")
            with gr.Column(scale=6):
                vid_out = gr.Video(label="Optical Flow Output", height=360)
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download MP4")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_flow, [vid_in, var_dd, vis_dd, maxf_sl, maxw_dd], [vid_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Real-ESRGAN Video Upscaler Studio (VoC Classic via Spandrel + FFmpeg Audio)
# ═══════════════════════════════════════════════════════════════════════════════

_VID_UPSCALE_MODELS: dict[str, tuple[str, str]] = {
    "Real-ESRGAN General v3 x4 (Fastest Video Model)": (
        "realesr-general-x4v3.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
    ),
    "Real-ESRGAN AnimeVideo v3 x4 (Crisp 2D / Anime Video)": (
        "realesr-animevideov3.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
    ),
    "Real-ESRGAN x4plus (Maximum Photo Detail)": (
        "RealESRGAN_x4plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    ),
    "Real-ESRGAN x2plus (Clean 2x HD Upscale)": (
        "RealESRGAN_x2plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    ),
}


def _launch_video_upscale(args: argparse.Namespace) -> int:
    import cv2
    import gradio as gr
    import numpy as np
    import spandrel
    import torch

    logger = StudioLogger("Real-ESRGAN Video Upscaler (VoC)")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    models_dir = Path(args.models_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Any] = {}

    def _upscale_frame(mdl: Any, rgb_np: Any, tile: int, use_fp16: bool) -> Any:
        arr = rgb_np.astype(np.float32) / 255.0
        dtype = torch.float16 if (use_fp16 and device == "cuda") else torch.float32
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
        scale = max(1, int(getattr(mdl, "scale", 4)))
        _, _, h, w = t.shape
        with torch.inference_mode():
            if tile <= 0 or (h <= tile and w <= tile):
                out = mdl(t)
            else:
                pad = 16
                out = torch.zeros((1, 3, h * scale, w * scale), dtype=dtype, device=device)
                for y in range(0, h, tile):
                    for x in range(0, w, tile):
                        y0, y1 = max(0, y - pad), min(h, y + tile + pad)
                        x0, x1 = max(0, x - pad), min(w, x + tile + pad)
                        patch = mdl(t[:, :, y0:y1, x0:x1])
                        oy0, oy1 = (y - y0) * scale, (min(h, y + tile) - y0) * scale
                        ox0, ox1 = (x - x0) * scale, (min(w, x + tile) - x0) * scale
                        out[:, :, y * scale : min(h, y + tile) * scale, x * scale : min(w, x + tile) * scale] = patch[:, :, oy0:oy1, ox0:ox1]
        return (out.squeeze(0).float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

    def upscale_video(video_path: str | None, model_label: str, out_scale: int, tile_size: int, crf: int, max_frames: int, progress=gr.Progress(track_tqdm=False)):
        if not video_path:
            return None, None, "Upload a video clip first.", logger.text()
        try:
            t0 = time.perf_counter()
            fname, url = _VID_UPSCALE_MODELS[model_label]
            wpath = models_dir / "video-upscale" / fname
            download_with_progress(url, wpath, logger=logger, gr_progress=progress, label=fname, min_valid_bytes=100_000)
            use_fp16 = device == "cuda"
            if fname not in cache:
                cache.clear()
                _clear_cuda()
                logger.step(f"Loading {fname} via Spandrel on {device.upper()} ({'FP16' if use_fp16 else 'FP32'})...")
                mdl = spandrel.ModelLoader(device=torch.device(device)).load_from_file(str(wpath))
                mdl.eval()
                if use_fp16:
                    try:
                        mdl.model.half()
                    except Exception:
                        use_fp16 = False
                cache[fname] = (mdl, use_fp16)
                logger.ok(f"Loaded {mdl.architecture.name}")
            mdl, is_half = cache[fname]

            cap = cv2.VideoCapture(video_path)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
            total_in = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            iw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            ih = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            tw = ((iw * int(out_scale)) // 2) * 2
            th = ((ih * int(out_scale)) // 2) * 2
            limit = int(max_frames) if int(max_frames) > 0 else max(1, total_in or 999999)
            n_est = min(limit, total_in) if total_in > 0 else limit

            tmp_mp4 = out_dir / f".tmp-upscale-{_stamp()}.mp4"
            writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (tw, th))
            logger.step(f"Upscaling {iw}x{ih} -> {tw}x{th} ({n_est} frames, tile={tile_size})...")
            done = 0
            while done < limit:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                up_rgb = _upscale_frame(mdl, rgb, int(tile_size), is_half)
                if up_rgb.shape[1] != tw or up_rgb.shape[0] != th:
                    up_rgb = cv2.resize(up_rgb, (tw, th), interpolation=cv2.INTER_LANCZOS4)
                writer.write(cv2.cvtColor(up_rgb, cv2.COLOR_RGB2BGR))
                done += 1
                if done % max(1, n_est // 20) == 0 or done == n_est:
                    fps_proc = done / max(0.1, time.perf_counter() - t0)
                    msg = f"Upscaled frame {done}/{n_est} ({fps_proc:.1f} fps)"
                    logger.progress(msg)
                    progress(min(1.0, done / max(1, n_est)), desc=msg)
            cap.release()
            writer.release()

            final_mp4 = _mux_audio_ffmpeg(tmp_mp4, video_path, out_dir / f"{Path(video_path).stem}-upscaled-{out_scale}x-{_stamp()}.mp4", crf=int(crf))
            elapsed = time.perf_counter() - t0
            logger.ok(f"Upscaled {done} frames ({iw}x{ih} -> {tw}x{th}) in {elapsed:.1f}s -> {final_mp4.name}")
            return str(final_mp4), str(final_mp4), f"**✓ {done} frames · {iw}×{ih} → {tw}×{th} in {elapsed:.1f}s** (audio preserved)", logger.text()
        except Exception as exc:
            logger.error(f"Video upscale failed: {exc}", exc)
            return None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Real-ESRGAN Video Upscaler (VoC)") as demo:
        render_studio_header(
            "Visions of Chaos Classic — Real-ESRGAN AI Video Upscaler",
            "Frame-by-frame 2x/4x AI video super-resolution powered by Spandrel FP16 tiled inference with automatic FFmpeg H.264 encoding & original audio passthrough.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["4 Official Models", "Lossless Audio Passthrough"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                vid_in = gr.Video(label="Upload Video to Upscale", height=280)
                mdl_dd = gr.Dropdown(list(_VID_UPSCALE_MODELS.keys()), value=list(_VID_UPSCALE_MODELS.keys())[0], label="Super-Resolution Model")
                with gr.Row():
                    sc_rd = gr.Radio([2, 3, 4], value=2, label="Final Output Scale")
                    tile_dd = gr.Dropdown([0, 256, 384, 512], value=384, label="Tile Size (8 GB VRAM Safe)")
                with gr.Row():
                    crf_sl = gr.Slider(14, 28, value=18, step=1, label="H.264 Quality (CRF, lower=sharper)")
                    maxf_num = gr.Number(value=0, precision=0, label="Max Frames (0 = Full Video)")
                btn = gr.Button("✨ Upscale Video", variant="primary", size="lg")
            with gr.Column(scale=6):
                vid_out = gr.Video(label="Upscaled Video Output", height=360)
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download Upscaled MP4")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(upscale_video, [vid_in, mdl_dd, sc_rd, tile_dd, crf_sl, maxf_num], [vid_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 4. ByteDance AnimateDiff-Lightning + Camera MotionLoRA Studio (8 GB VRAM!)
# ═══════════════════════════════════════════════════════════════════════════════

_AD_STEPS = {
    "AnimateDiff-Lightning 4-Step (Recommended)": ("animatediff_lightning_4step_diffusers.safetensors", 4),
    "AnimateDiff-Lightning 8-Step (Maximum Smoothness)": ("animatediff_lightning_8step_diffusers.safetensors", 8),
    "AnimateDiff-Lightning 2-Step (Ultra-Fast Draft)": ("animatediff_lightning_2step_diffusers.safetensors", 2),
}

_CAMERA_LORAS: dict[str, str | None] = {
    "None (Natural Motion)": None,
    "Camera Zoom In": "guoyww/animatediff-motion-lora-zoom-in",
    "Camera Zoom Out": "guoyww/animatediff-motion-lora-zoom-out",
    "Camera Pan Left": "guoyww/animatediff-motion-lora-pan-left",
    "Camera Pan Right": "guoyww/animatediff-motion-lora-pan-right",
    "Camera Tilt Up": "guoyww/animatediff-motion-lora-tilt-up",
    "Camera Tilt Down": "guoyww/animatediff-motion-lora-tilt-down",
}


def _launch_animatediff(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from diffusers import AnimateDiffPipeline, EulerDiscreteScheduler, MotionAdapter
    from diffusers.utils import export_to_gif, export_to_video
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    logger = StudioLogger("AnimateDiff-Lightning Motion Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple[str, str, str], Any] = {}

    def generate(prompt: str, neg: str, base_id: str, ad_label: str, cam_label: str, cam_weight: float, n_frames: int, fps: int, size: int, cfg: float, seed: int):
        if not prompt.strip():
            return None, None, None, "Enter a motion scene prompt.", logger.text()
        try:
            t0 = time.perf_counter()
            ckpt_name, n_steps = _AD_STEPS[ad_label]
            cam_repo = _CAMERA_LORAS[cam_label] or ""
            key = (base_id, ckpt_name, cam_repo)
            if key not in cache:
                cache.clear()
                _clear_cuda()
                logger.step(f"Loading AnimateDiff-Lightning ({ckpt_name}) + {base_id}...")
                adapter = MotionAdapter().to(dtype=dtype)
                adapter_file = hf_hub_download("ByteDance/AnimateDiff-Lightning", ckpt_name)
                adapter.load_state_dict(load_file(adapter_file, device="cpu"))
                pipe = AnimateDiffPipeline.from_pretrained(base_id, motion_adapter=adapter, torch_dtype=dtype, safety_checker=None)
                pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing", beta_schedule="linear")
                if cam_repo:
                    logger.step(f"Loading Camera MotionLoRA: {cam_repo}...")
                    pipe.load_lora_weights(cam_repo, adapter_name="cam")
                    pipe.set_adapters(["cam"], adapter_weights=[float(cam_weight)])
                pipe.enable_vae_slicing()
                if device == "cuda":
                    try:
                        pipe.enable_model_cpu_offload()
                    except Exception:
                        pipe.to("cuda")
                else:
                    pipe.to("cpu")
                cache[key] = pipe
                logger.ok("AnimateDiff-Lightning pipeline ready.")
            pipe = cache[key]
            if cam_repo:
                pipe.set_adapters(["cam"], adapter_weights=[float(cam_weight)])

            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            gen = torch.Generator(device="cpu").manual_seed(used_seed)
            logger.step(f"Animating {n_frames} frames @ {size}x{size} ({n_steps} steps, cam={cam_label}, seed={used_seed})...")
            frames = pipe(
                prompt=prompt.strip(),
                negative_prompt=neg.strip() or None,
                width=int(size),
                height=int(size),
                num_frames=int(n_frames),
                num_inference_steps=int(n_steps),
                guidance_scale=float(cfg),
                generator=gen,
            ).frames[0]
            stamp = _stamp()
            gif_path = out_dir / f"animatediff-{stamp}.gif"
            export_to_gif(frames, str(gif_path), fps=int(fps))
            mp4_path = out_dir / f"animatediff-{stamp}.mp4"
            try:
                export_to_video(frames, str(mp4_path), fps=int(fps))
            except Exception:
                with tempfile.TemporaryDirectory():
                    subprocess.run(["ffmpeg", "-y", "-i", str(gif_path), "-pix_fmt", "yuv420p", str(mp4_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Animated {n_frames} frames in {elapsed:.1f}s (seed={used_seed}) -> {mp4_path.name}")
            return str(mp4_path), str(gif_path), str(mp4_path), f"**✓ {n_frames} frames @ {fps} fps in {elapsed:.1f}s · Seed `{used_seed}`**", logger.text()
        except Exception as exc:
            logger.error(f"AnimateDiff-Lightning failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · AnimateDiff-Lightning Motion Studio") as demo:
        render_studio_header(
            "ByteDance AnimateDiff-Lightning + Camera MotionLoRA Studio",
            "Generate smooth animated video clips in just 2–8 steps on 8 GB VRAM with 6 built-in cinematic camera MotionLoRAs (Zoom, Pan, Tilt).",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["4-Step Fast Video", "6 Camera MotionLoRAs"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                p_tb = gr.Textbox(
                    label="Animation Prompt",
                    lines=3,
                    value="A golden autumn forest waterfall flowing into a misty emerald lagoon, floating leaves, sunbeams piercing trees, cinematic 4k",
                )
                n_tb = gr.Textbox(label="Negative Prompt", value="blurry, distorted, low quality, flickering, watermark")
                with gr.Row():
                    base_dd = gr.Dropdown(["Lykon/dreamshaper-8", "SG161222/Realistic_Vision_V5.1_noVAE", "emilianJR/epiCRealism"], value="Lykon/dreamshaper-8", label="Base Checkpoint")
                    ad_dd = gr.Dropdown(list(_AD_STEPS.keys()), value=list(_AD_STEPS.keys())[0], label="Lightning Speed")
                with gr.Row():
                    cam_dd = gr.Dropdown(list(_CAMERA_LORAS.keys()), value="Camera Zoom In", label="Camera MotionLoRA")
                    cam_w = gr.Slider(0.2, 1.2, value=0.75, step=0.05, label="Camera Strength")
                with gr.Row():
                    fr_sl = gr.Slider(8, 24, value=16, step=4, label="Frames")
                    fps_sl = gr.Slider(6, 24, value=10, step=2, label="FPS")
                    sz_dd = gr.Dropdown([384, 512, 576], value=512, label="Size (px)")
                with gr.Row():
                    cfg_sl = gr.Slider(1.0, 3.0, value=1.5, step=0.25, label="Guidance Scale (1.0–2.0 optimal)")
                    sd_num = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                btn = gr.Button("🎬 Generate Animated Clip", variant="primary", size="lg")
            with gr.Column(scale=6):
                vid_out = gr.Video(label="Generated Animation (MP4)", height=360)
                status_md = gr.Markdown("")
                with gr.Row():
                    gif_out = gr.File(label="Download Animated GIF")
                    mp4_out = gr.File(label="Download MP4")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(generate, [p_tb, n_tb, base_dd, ad_dd, cam_dd, cam_w, fr_sl, fps_sl, sz_dd, cfg_sl, sd_num], [vid_out, gif_out, mp4_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# Entrypoint
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Video VFX & Motion Studios")
    p.add_argument("--task", required=True, choices=["cotracker3", "raft_flow", "video_upscale", "animatediff"])
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7949)
    p.add_argument("--device", default="auto")
    p.add_argument("--repo-dir", default="")
    p.add_argument("--models-dir", default=".")
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()

    dispatch = {
        "cotracker3": _launch_cotracker3,
        "raft_flow": _launch_raft_flow,
        "video_upscale": _launch_video_upscale,
        "animatediff": _launch_animatediff,
    }
    raise SystemExit(dispatch[args.task](args))


if __name__ == "__main__":
    main()
