#!/usr/bin/env python3
"""LocalSpace 3D, Multi-View, Gaussian Splatting & Mesh Processing Studios.

Covers 6 creator-grade 3D Studios tuned for 8 GB VRAM + 32 GB RAM (zero nvdiffrast/CUDA compile!):
  - triposg        : VAST-AI TripoSG High-Fidelity Single-Image 3D (marching cubes, zero diso build)
  - shap_e         : OpenAI Shap-E Text-to-3D & Image-to-3D Mesh Studio (diffusers native)
  - zero123plus    : Zero123++ 6-View Consistent 3D Turntable Sheet Generator
  - dsine_normals  : DSINE Ultra-Sharp Surface Normals Studio (wraps baegwangbin/DSINE)
  - nerfstudio     : Nerfstudio & Splatfacto 3DGS Training, Data Prep & Interactive Viewer Dashboard
  - depth_to_3d    : Photo-to-3D Textured Relief Mesh (.glb) & Colorized Point Cloud (.ply)
  - mesh_optimizer : 3D Asset Inspector, Hole Repair, Quadric Decimator & Format Converter (CPU)
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import shutil
import subprocess
import sys
import time
import zipfile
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


# ═══════════════════════════════════════════════════════════════════════════════
# 1. VAST-AI TripoSG High-Fidelity Single-Image 3D Studio (Zero diso Compile)
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_triposg(args: argparse.Namespace) -> int:
    import gradio as gr
    import numpy as np
    import torch
    import trimesh
    from huggingface_hub import snapshot_download

    logger = StudioLogger("TripoSG High-Fidelity 3D")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    models_dir = Path(args.models_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.repo_dir:
        repo = Path(args.repo_dir).expanduser().resolve()
        for p in (repo, repo / "scripts"):
            if p.exists() and str(p) not in sys.path:
                sys.path.insert(0, str(p))
    holder: dict[str, Any] = {}

    def generate_3d(img, steps: int, guidance: float, target_faces: int, seed: int):
        if img is None:
            return None, None, None, "Upload a clean object photo first.", logger.text()
        try:
            t0 = time.perf_counter()
            if "pipe" not in holder:
                from briarmbg import BriaRMBG  # type: ignore[import-not-found]
                from triposg.pipelines.pipeline_triposg import TripoSGPipeline  # type: ignore[import-not-found]

                weights_dir = models_dir / "triposg" / "TripoSG"
                rmbg_dir = models_dir / "triposg" / "RMBG-1.4"
                logger.step("Downloading/locating VAST-AI/TripoSG & briaai/RMBG-1.4 checkpoints...")
                snapshot_download("VAST-AI/TripoSG", local_dir=str(weights_dir))
                snapshot_download("briaai/RMBG-1.4", local_dir=str(rmbg_dir))
                rmbg = BriaRMBG.from_pretrained(str(rmbg_dir)).to(device).eval()
                pipe = TripoSGPipeline.from_pretrained(str(weights_dir)).to(device, dtype=dtype)
                holder["rmbg"] = rmbg
                holder["pipe"] = pipe
                logger.ok("TripoSG pipeline ready.")

            from image_process import prepare_image  # type: ignore[import-not-found]

            used_seed = int(seed) if int(seed) >= 0 else 42
            tmp_in = out_dir / f".triposg-in-{_stamp()}.png"
            img.convert("RGB").save(tmp_in)
            logger.step("Removing background & centering object...")
            prep = prepare_image(str(tmp_in), bg_color=np.array([1.0, 1.0, 1.0]), rmbg_net=holder["rmbg"])
            tmp_in.unlink(missing_ok=True)

            logger.step(f"Synthesizing TripoSG 3D mesh (steps={steps}, cfg={guidance}, seed={used_seed})...")
            gen = torch.Generator(device=device).manual_seed(used_seed)
            outputs = holder["pipe"](
                image=prep,
                generator=gen,
                num_inference_steps=int(steps),
                guidance_scale=float(guidance),
                use_flash_decoder=False,
            ).samples[0]
            mesh = trimesh.Trimesh(outputs[0].astype(np.float32), np.ascontiguousarray(outputs[1]))

            if int(target_faces) > 0 and len(mesh.faces) > int(target_faces):
                try:
                    import pymeshlab  # type: ignore[import-not-found]

                    ms = pymeshlab.MeshSet()
                    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=mesh.vertices, face_matrix=mesh.faces))
                    ms.meshing_merge_close_vertices()
                    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target_faces))
                    m2 = ms.current_mesh()
                    mesh = trimesh.Trimesh(vertices=m2.vertex_matrix(), faces=m2.face_matrix())
                except Exception as exc:
                    logger.warn(f"Face reduction skipped: {exc}")

            stamp = _stamp()
            glb_path = out_dir / f"triposg-{stamp}.glb"
            obj_path = out_dir / f"triposg-{stamp}.obj"
            mesh.export(str(glb_path))
            mesh.export(str(obj_path))
            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated {len(mesh.vertices):,} verts / {len(mesh.faces):,} faces in {elapsed:.1f}s -> {glb_path.name}")
            return str(glb_path), str(glb_path), str(obj_path), f"**✓ {len(mesh.vertices):,} verts · {len(mesh.faces):,} faces in {elapsed:.1f}s**", logger.text()
        except Exception as exc:
            logger.error(f"TripoSG failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · TripoSG High-Fidelity 3D Studio") as demo:
        render_studio_header(
            "VAST-AI TripoSG — Rectified-Flow High-Fidelity 3D Mesh Studio",
            "Generate crisp, production-grade 3D meshes (.glb / .obj) from a single object image using marching cubes — zero CUDA C++ compilation needed.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["Interactive 3D Viewer", "Auto Face Reduction"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Single Object Image (Clean Subject)", height=320)
                with gr.Row():
                    st_sl = gr.Slider(15, 75, value=40, step=5, label="Rectified-Flow Steps")
                    cfg_sl = gr.Slider(3.0, 12.0, value=7.0, step=0.5, label="Guidance Scale")
                with gr.Row():
                    face_sl = gr.Slider(0, 100000, value=40000, step=5000, label="Target Face Limit (0=Raw)")
                    sd_num = gr.Number(value=42, precision=0, label="Seed")
                btn = gr.Button("🧊 Generate 3D Mesh", variant="primary", size="lg")
            with gr.Column(scale=6):
                mdl_out = gr.Model3D(label="Interactive 3D Preview", height=400)
                status_md = gr.Markdown("")
                with gr.Row():
                    glb_out = gr.File(label="Download .glb")
                    obj_out = gr.File(label="Download .obj")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(generate_3d, [img_in, st_sl, cfg_sl, face_sl, sd_num], [mdl_out, glb_out, obj_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 2. OpenAI Shap-E Text-to-3D & Image-to-3D Studio (100% Pure PyTorch, Ungated!)
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_shap_e(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    import trimesh
    from diffusers import ShapEImg2ImgPipeline, ShapEPipeline
    from diffusers.utils import export_to_gif, export_to_ply

    logger = StudioLogger("OpenAI Shap-E Text & Image-to-3D")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Any] = {}

    def _export_mesh_and_gif(pipe: Any, out_mesh_obj: Any, out_frames: list[Any], prefix: str):
        stamp = _stamp()
        ply_path = out_dir / f"{prefix}-{stamp}.ply"
        glb_path = out_dir / f"{prefix}-{stamp}.glb"
        gif_path = out_dir / f"{prefix}-{stamp}.gif"
        export_to_ply(out_mesh_obj, str(ply_path))
        mesh = trimesh.load(str(ply_path))
        mesh.export(str(glb_path))
        export_to_gif(out_frames, str(gif_path))
        return glb_path, ply_path, gif_path

    def run_t3d(prompt: str, steps: int, cfg: float, seed: int):
        if not prompt.strip():
            return None, None, None, None, "Enter a 3D object prompt.", logger.text()
        try:
            t0 = time.perf_counter()
            if "t3d" not in cache:
                cache.clear()
                _clear_cuda()
                logger.step(f"Loading openai/shap-e on {device.upper()} ({dtype})...")
                pipe = ShapEPipeline.from_pretrained("openai/shap-e", torch_dtype=dtype).to(device)
                cache["t3d"] = pipe
                logger.ok("Shap-E Text-to-3D ready.")
            pipe = cache["t3d"]
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            gen = torch.Generator(device=device).manual_seed(used_seed)
            logger.step(f"Generating 3D mesh from text ('{prompt.strip()[:50]}', steps={steps})...")
            mesh_out = pipe(prompt.strip(), guidance_scale=float(cfg), num_inference_steps=int(steps), frame_size=128, output_type="mesh", generator=gen).images[0]
            gen2 = torch.Generator(device=device).manual_seed(used_seed)
            gif_frames = pipe(prompt.strip(), guidance_scale=float(cfg), num_inference_steps=int(steps), frame_size=192, output_type="pil", generator=gen2).images[0]
            glb, ply, gif = _export_mesh_and_gif(pipe, mesh_out, gif_frames, "shape-text3d")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated 3D asset in {elapsed:.1f}s -> {glb.name}")
            return str(glb), str(gif), str(glb), str(ply), f"**✓ Generated in {elapsed:.1f}s · Seed `{used_seed}`**", logger.text()
        except Exception as exc:
            logger.error(f"Shap-E Text-to-3D failed: {exc}", exc)
            return None, None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    def run_i3d(img, steps: int, cfg: float, seed: int):
        if img is None:
            return None, None, None, None, "Upload an object image first.", logger.text()
        try:
            t0 = time.perf_counter()
            if "i3d" not in cache:
                cache.clear()
                _clear_cuda()
                logger.step(f"Loading openai/shap-e-img2img on {device.upper()} ({dtype})...")
                pipe = ShapEImg2ImgPipeline.from_pretrained("openai/shap-e-img2img", torch_dtype=dtype).to(device)
                cache["i3d"] = pipe
                logger.ok("Shap-E Image-to-3D ready.")
            pipe = cache["i3d"]
            rgb = img.convert("RGB").resize((256, 256))
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            gen = torch.Generator(device=device).manual_seed(used_seed)
            logger.step(f"Reconstructing 3D mesh from image (steps={steps})...")
            mesh_out = pipe(rgb, guidance_scale=float(cfg), num_inference_steps=int(steps), frame_size=128, output_type="mesh", generator=gen).images[0]
            gen2 = torch.Generator(device=device).manual_seed(used_seed)
            gif_frames = pipe(rgb, guidance_scale=float(cfg), num_inference_steps=int(steps), frame_size=192, output_type="pil", generator=gen2).images[0]
            glb, ply, gif = _export_mesh_and_gif(pipe, mesh_out, gif_frames, "shape-img3d")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Reconstructed 3D asset in {elapsed:.1f}s -> {glb.name}")
            return str(glb), str(gif), str(glb), str(ply), f"**✓ Reconstructed in {elapsed:.1f}s · Seed `{used_seed}`**", logger.text()
        except Exception as exc:
            logger.error(f"Shap-E Image-to-3D failed: {exc}", exc)
            return None, None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · OpenAI Shap-E Text & Image-to-3D") as demo:
        render_studio_header(
            "OpenAI Shap-E — Fast Text-to-3D & Image-to-3D Asset Studio",
            "Generate vertex-colored 3D meshes (.glb & .ply) plus animated 360° turntable GIFs from EITHER plain English text OR a single image in ~4 GB VRAM.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["Text-to-3D + Image-to-3D", "Zero C++ Build"],
        )
        with gr.Tabs():
            with gr.Tab("Text-to-3D"), gr.Row():
                with gr.Column(scale=5):
                    tp_tb = gr.Textbox(label="3D Object Prompt", value="A cozy wooden wizard cottage with a curved blue roof and glowing chimney", lines=2)
                    with gr.Row():
                        ts_sl = gr.Slider(16, 80, value=48, step=8, label="Diffusion Steps")
                        tc_sl = gr.Slider(3.0, 25.0, value=15.0, step=1.0, label="Guidance Scale")
                        tsd = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                    btn_t = gr.Button("🧊 Generate 3D from Text", variant="primary", size="lg")
                    t_gif = gr.Image(label="360° Turntable Preview", height=220)
                with gr.Column(scale=6):
                    t_mdl = gr.Model3D(label="Interactive 3D Mesh (.glb)", height=380)
                    t_md = gr.Markdown("")
                    with gr.Row():
                        t_glb = gr.File(label="Download .glb")
                        t_ply = gr.File(label="Download .ply")
            with gr.Tab("Image-to-3D"), gr.Row():
                with gr.Column(scale=5):
                    i_in = gr.Image(type="pil", label="Single Object Image", height=260)
                    with gr.Row():
                        is_sl = gr.Slider(16, 80, value=48, step=8, label="Diffusion Steps")
                        ic_sl = gr.Slider(1.0, 10.0, value=3.0, step=0.5, label="Guidance Scale")
                        isd = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                    btn_i = gr.Button("🧊 Generate 3D from Image", variant="primary", size="lg")
                    i_gif = gr.Image(label="360° Turntable Preview", height=200)
                with gr.Column(scale=6):
                    i_mdl = gr.Model3D(label="Interactive 3D Mesh (.glb)", height=380)
                    i_md = gr.Markdown("")
                    with gr.Row():
                        i_glb = gr.File(label="Download .glb")
                        i_ply = gr.File(label="Download .ply")
        log_box = render_live_log_panel(logger, out_dir)
        btn_t.click(run_t3d, [tp_tb, ts_sl, tc_sl, tsd], [t_mdl, t_gif, t_glb, t_ply, t_md, log_box])
        btn_i.click(run_i3d, [i_in, is_sl, ic_sl, isd], [i_mdl, i_gif, i_glb, i_ply, i_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Zero123++ 6-View Consistent 3D Turntable Sheet Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_zero123plus(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler

    logger = StudioLogger("Zero123++ 6-View Turntable")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Any] = {}

    def generate(img, model_id: str, steps: int, guidance: float, seed: int):
        if img is None:
            return None, [], None, "Upload a centered object image first.", logger.text()
        try:
            t0 = time.perf_counter()
            if model_id not in cache:
                cache.clear()
                _clear_cuda()
                logger.step(f"Loading {model_id} with Zero123++ custom pipeline on {device.upper()}...")
                pipe = DiffusionPipeline.from_pretrained(
                    model_id,
                    custom_pipeline="sudo-ai/zero123plus-pipeline",
                    torch_dtype=dtype,
                    trust_remote_code=True,
                )
                pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
                if device == "cuda":
                    try:
                        pipe.enable_model_cpu_offload()
                    except Exception:
                        pipe.to("cuda")
                else:
                    pipe.to("cpu")
                cache[model_id] = pipe
                logger.ok(f"Loaded {model_id}")

            rgb = img.convert("RGB")
            used_seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
            gen = torch.Generator(device="cpu").manual_seed(used_seed)
            logger.step(f"Generating 6 consistent 3D viewpoints ({steps} steps, cfg={guidance}, seed={used_seed})...")
            sheet = cache[model_id](rgb, num_inference_steps=int(steps), guidance_scale=float(guidance), generator=gen).images[0]

            # Slice the 2-column × 3-row (640x960) grid into 6 individual camera views
            sw, sh = sheet.size
            cw, ch = sw // 2, sh // 3
            angles = ["Azimuth 30° · Elev +20°", "Azimuth 90° · Elev -10°", "Azimuth 150° · Elev +20°", "Azimuth 210° · Elev -10°", "Azimuth 270° · Elev +20°", "Azimuth 330° · Elev -10°"]
            views: list[tuple[Any, str]] = []
            stamp = _stamp()
            sheet_path = out_dir / f"zero123plus-sheet-{stamp}.png"
            sheet.save(sheet_path)
            zip_path = out_dir / f"zero123plus-6views-{stamp}.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(sheet_path, arcname="turnaround_sheet_3x2.png")
                idx = 0
                for r in range(3):
                    for c in range(2):
                        crop = sheet.crop((c * cw, r * ch, (c + 1) * cw, (r + 1) * ch))
                        views.append((crop, f"View {idx + 1}: {angles[idx]}"))
                        buf = io.BytesIO()
                        crop.save(buf, format="PNG")
                        zf.writestr(f"view_{idx + 1}.png", buf.getvalue())
                        idx += 1

            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated 6-view turnaround in {elapsed:.1f}s -> {zip_path.name}")
            return sheet, views, str(zip_path), f"**✓ 6 Views ({cw}×{ch} each) in {elapsed:.1f}s · Seed `{used_seed}`**", logger.text()
        except Exception as exc:
            logger.error(f"Zero123++ failed: {exc}", exc)
            return None, [], None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Zero123++ 6-View Turntable Studio") as demo:
        render_studio_header(
            "Zero123++ — Multi-View 6-Angle 3D Turnaround Sheet Studio",
            "Generate 6 geometrically consistent camera angles from a single object photo for 3D reconstruction, character sheets, and photogrammetry.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["6 Auto-Cropped Views", "FP16 8 GB Ready"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Single Centered Object Image", height=320)
                mdl_dd = gr.Dropdown(["sudo-ai/zero123plus-v1.2", "sudo-ai/zero123plus-v1.1"], value="sudo-ai/zero123plus-v1.2", label="Zero123++ Version")
                with gr.Row():
                    st_sl = gr.Slider(20, 100, value=50, step=5, label="Denoising Steps")
                    cfg_sl = gr.Slider(1.0, 8.0, value=4.0, step=0.5, label="Guidance Scale")
                    sd_num = gr.Number(value=-1, precision=0, label="Seed (-1=Rand)")
                btn = gr.Button("🔄 Generate 6-View Turnaround", variant="primary", size="lg")
            with gr.Column(scale=6):
                gal_out = gr.Gallery(label="6 Individual Camera Angles", columns=3, height=340)
                sheet_out = gr.Image(type="pil", label="Combined 3×2 Sheet", height=220)
                status_md = gr.Markdown("")
                zip_out = gr.File(label="Download All 6 Views + Sheet (.zip)")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(generate, [img_in, mdl_dd, st_sl, cfg_sl, sd_num], [sheet_out, gal_out, zip_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 4. DSINE Ultra-Sharp Surface Normals Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_dsine_normals(args: argparse.Namespace) -> int:
    import gradio as gr
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms

    logger = StudioLogger("DSINE Surface Normals Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    models_dir = Path(args.models_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.repo_dir:
        rpath = str(Path(args.repo_dir).expanduser().resolve())
        if rpath not in sys.path:
            sys.path.insert(0, rpath)
    has_slider = hasattr(gr, "ImageSlider")
    holder: dict[str, Any] = {}

    def estimate_normals(img, fov_deg: float, progress=gr.Progress(track_tqdm=False)):
        if img is None:
            return None, None, None, "Upload an image first.", logger.text()
        try:
            t0 = time.perf_counter()
            if "model" not in holder:
                wpath = models_dir / "dsine" / "dsine.pt"
                download_with_progress(
                    "https://huggingface.co/camenduru/DSINE/resolve/main/dsine.pt",
                    wpath,
                    logger=logger,
                    gr_progress=progress,
                    label="dsine.pt",
                    min_valid_bytes=1_000_000,
                )
                import hubconf  # type: ignore[import-not-found]

                logger.step(f"Loading DSINE surface normal network on {device.upper()}...")
                mdl = hubconf.dsine(local_file_path=str(wpath))
                mdl.device = torch.device(device)
                mdl.model = mdl.model.to(device).eval()
                holder["model"] = mdl
                logger.ok("DSINE ready.")

            import utils.utils as dsine_utils  # type: ignore[import-not-found]

            rgb = img.convert("RGB")
            arr = np.array(rgb, dtype=np.float32) / 255.0
            t_img = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
            _, _, h, w = t_img.shape
            l_p, r_p, t_p, b_p = dsine_utils.pad_input(h, w)
            t_pad = F.pad(t_img, (l_p, r_p, t_p, b_p), mode="constant", value=0.0)
            norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            t_pad = norm(t_pad)
            intrins = dsine_utils.get_intrins_from_fov(new_fov=float(fov_deg), H=h, W=w, device=torch.device(device)).unsqueeze(0)
            intrins[:, 0, 2] += l_p
            intrins[:, 1, 2] += t_p

            logger.step(f"Estimating sharp surface normals ({w}x{h}, FOV={fov_deg:.0f}°)...")
            with torch.inference_mode():
                pred = holder["model"].model(t_pad, intrins=intrins)[-1]
                pred = pred[:, :, t_p : t_p + h, l_p : l_p + w]
            vis_np = ((pred[0].detach().float().cpu().permute(1, 2, 0).numpy() + 1.0) * 0.5 * 255.0).clip(0, 255).astype(np.uint8)
            out_pil = Image.fromarray(vis_np)
            out_path = out_dir / f"dsine-normals-{_stamp()}.png"
            out_pil.save(out_path)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Estimated surface normals in {elapsed:.2f}s -> {out_path.name}")
            slider_val = (rgb, out_pil) if has_slider else out_pil
            return slider_val, out_pil, str(out_path), f"**✓ Estimated in {elapsed:.2f}s (FOV {fov_deg:.0f}°)** (`{out_path.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"DSINE failed: {exc}", exc)
            return None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · DSINE Surface Normals Studio") as demo:
        render_studio_header(
            "DSINE — Ultra-Sharp 3D Surface Normals Studio (CVPR 2024)",
            "Rethinking inductive biases for razor-sharp surface normal maps ideal for 3D relighting, Blender shading, and ControlNet Normal.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["< 2 GB VRAM", "Camera FOV Control"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Input Image", height=340)
                fov_sl = gr.Slider(25.0, 110.0, value=60.0, step=5.0, label="Estimated Camera Field of View (°)")
                btn = gr.Button("◈ Estimate Surface Normals", variant="primary", size="lg")
            with gr.Column(scale=6):
                cmp_out = gr.ImageSlider(label="Before / After Comparison", height=400) if has_slider else gr.Image(type="pil", label="Surface Normals", height=400)
                status_md = gr.Markdown("")
                with gr.Row():
                    full_out = gr.Image(type="pil", label="Normal Map PNG", height=180)
                    file_out = gr.File(label="Download Normal Map")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(estimate_normals, [img_in, fov_sl], [cmp_out, full_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Nerfstudio & Splatfacto 3DGS Training & Viewer Dashboard
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_nerfstudio(args: argparse.Namespace) -> int:
    import gradio as gr

    logger = StudioLogger("Nerfstudio & Splatfacto 3DGS")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_dir = Path(sys.executable).parent
    viewer_holder: dict[str, Any] = {}

    def _ns_exe(name: str) -> str:
        for cand in (bin_dir / name, bin_dir / f"{name}.exe"):
            if cand.exists():
                return str(cand)
        return shutil.which(name) or name

    def _run_cmd(cmd: list[str], label: str) -> tuple[bool, str]:
        logger.step(f"{label}: {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        assert proc.stdout is not None
        tail: list[str] = []
        for line in proc.stdout:
            s = line.strip()
            if s:
                logger.log(s)
                tail.append(s)
                if len(tail) > 25:
                    tail.pop(0)
        rc = proc.wait()
        return rc == 0, "\n".join(tail)

    def run_train(data_dir: str, method: str, max_iters: int, exp_name: str):
        if not data_dir.strip() or not Path(data_dir.strip()).exists():
            return "", "Enter a valid Nerfstudio dataset folder containing `transforms.json`.", logger.text()
        name = exp_name.strip() or f"scene-{_stamp()}"
        cmd = [
            _ns_exe("ns-train"),
            method,
            "--data",
            data_dir.strip(),
            "--output-dir",
            str(out_dir),
            "--experiment-name",
            name,
            "--max-num-iterations",
            str(int(max_iters)),
            "--viewer.quit-on-train-completion",
            "True",
        ]
        ok, tail = _run_cmd(cmd, f"Training {method}")
        cfgs = sorted(out_dir.glob(f"{name}/{method}/*/config.yml"), key=lambda p: p.stat().st_mtime, reverse=True)
        cfg_str = str(cfgs[0]) if cfgs else ""
        msg = f"**✓ Training complete!** Config: `{cfg_str}`" if ok else f"**✖ Training exited with error** — inspect logs below.\n```\n{tail[-600:]}\n```"
        return cfg_str, msg, logger.text()

    def launch_viewer(config_yml: str, viewer_port: int):
        if not config_yml.strip() or not Path(config_yml.strip()).exists():
            return "Provide a valid trained `config.yml` path first.", logger.text()
        prev = viewer_holder.get("proc")
        if prev is not None and prev.poll() is None:
            prev.terminate()
        cmd = [_ns_exe("ns-viewer"), "--load-config", config_yml.strip(), "--viewer.websocket-port", str(int(viewer_port))]
        logger.step(f"Starting interactive Nerfstudio Viewer on websocket :{viewer_port}...")
        viewer_holder["proc"] = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        url = f"https://viewer.nerf.studio/versions/latest/?websocket_url=ws://localhost:{int(viewer_port)}"
        logger.ok(f"Nerfstudio viewer server running -> {url}")
        return f"**✓ Viewer Active!** Open [Nerfstudio Interactive 3D Viewer]({url}) (`ws://localhost:{int(viewer_port)}`)", logger.text()

    def export_asset(config_yml: str, fmt: str):
        if not config_yml.strip() or not Path(config_yml.strip()).exists():
            return "Provide a valid trained `config.yml` path first.", logger.text()
        exp_dir = out_dir / f"export-{fmt}-{_stamp()}"
        cmd = [_ns_exe("ns-export"), fmt, "--load-config", config_yml.strip(), "--output-dir", str(exp_dir)]
        ok, tail = _run_cmd(cmd, f"Exporting {fmt}")
        return (f"**✓ Exported `{fmt}` to `{exp_dir}`**" if ok else f"**✖ Export failed:**\n```\n{tail[-500:]}\n```"), logger.text()

    with make_blocks("LocalSpace · Nerfstudio & Splatfacto 3DGS") as demo:
        render_studio_header(
            "Nerfstudio & Splatfacto — Local NeRF & 3D Gaussian Splatting Studio",
            "Train Splatfacto (3DGS) or Nerfacto scenes from COLMAP/transforms.json datasets, export .ply Gaussian Splats & meshes, and launch the live interactive 3D viewer.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["Splatfacto 3DGS + Nerfacto", "Live Web Viewer"],
        )
        with gr.Tabs():
            with gr.Tab("1 · Train 3DGS / NeRF"), gr.Row():
                with gr.Column(scale=5):
                    data_tb = gr.Textbox(label="Dataset Folder Path (contains transforms.json)", placeholder="/path/to/nerfstudio-dataset")
                    with gr.Row():
                        meth_dd = gr.Dropdown(["splatfacto", "nerfacto", "instant-ngp", "neus-facto"], value="splatfacto", label="Method")
                        iter_sl = gr.Slider(1000, 30000, value=10000, step=1000, label="Max Iterations")
                    exp_tb = gr.Textbox(label="Experiment Name (Optional)", placeholder="my-room-3dgs")
                    btn_tr = gr.Button("🚀 Start Training", variant="primary", size="lg")
                with gr.Column(scale=6):
                    cfg_out = gr.Textbox(label="Trained config.yml Path (auto-filled after training)")
                    tr_md = gr.Markdown("Tip: Run `ns-download-data nerfstudio --capture-name=poster` to test immediately with a sample scene!")
            with gr.Tab("2 · Interactive Viewer & Export"), gr.Row():
                with gr.Column(scale=5):
                    vcfg_tb = gr.Textbox(label="Trained config.yml Path")
                    vport_num = gr.Number(value=7007, precision=0, label="Viewer WebSocket Port")
                    btn_view = gr.Button("🌐 Launch Real-Time 3D Viewer", variant="primary", size="lg")
                    v_md = gr.Markdown("")
                with gr.Column(scale=5):
                    exp_dd = gr.Dropdown(["gaussian-splat", "pointcloud", "poisson", "tsdf"], value="gaussian-splat", label="Export Format")
                    btn_exp = gr.Button("⬇ Export 3D Asset", size="lg")
                    exp_md = gr.Markdown("")
        log_box = render_live_log_panel(logger, out_dir)
        btn_tr.click(run_train, [data_tb, meth_dd, iter_sl, exp_tb], [cfg_out, tr_md, log_box]).then(lambda c: c, [cfg_out], [vcfg_tb])
        btn_view.click(launch_viewer, [vcfg_tb, vport_num], [v_md, log_box])
        btn_exp.click(export_asset, [vcfg_tb, exp_dd], [exp_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Photo-to-3D Point Cloud & Textured Relief Mesh Studio (Depth Anything V2 + Trimesh)
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_depth_to_3d(args: argparse.Namespace) -> int:
    import cv2
    import gradio as gr
    import numpy as np
    import trimesh
    from transformers import pipeline as hf_pipeline

    logger = StudioLogger("Photo-to-3D Point Cloud & Mesh")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Any] = {}

    def photo_to_3d(img, model_id: str, mesh_res: int, depth_scale: float, fov_deg: float, edge_cut: float, smooth_sigma: float):
        if img is None:
            return None, None, None, None, "Upload any photograph first.", logger.text()
        try:
            t0 = time.perf_counter()
            if model_id not in cache:
                cache.clear()
                _clear_cuda()
                logger.step(f"Loading {model_id} on {device.upper()}...")
                cache[model_id] = hf_pipeline("depth-estimation", model=model_id, device=0 if device == "cuda" else -1)
                logger.ok(f"Loaded {model_id}")

            rgb = img.convert("RGB")
            logger.step(f"Estimating depth & lifting {rgb.width}x{rgb.height} photo to 3D mesh ({mesh_res}px grid)...")
            dep_pil = cache[model_id](rgb)["depth"]
            dep_raw = np.array(dep_pil, dtype=np.float32)

            # Downsample cleanly to target mesh grid
            scale = min(1.0, float(mesh_res) / max(rgb.width, rgb.height))
            nw, nh = max(32, int(rgb.width * scale)), max(32, int(rgb.height * scale))
            col_small = cv2.resize(np.array(rgb), (nw, nh), interpolation=cv2.INTER_AREA)
            d_small = cv2.resize(dep_raw, (nw, nh), interpolation=cv2.INTER_AREA)
            if float(smooth_sigma) > 0.1:
                d_small = cv2.GaussianBlur(d_small, (0, 0), sigmaX=float(smooth_sigma))

            d_norm = (d_small - d_small.min()) / max(1e-6, float(d_small.max() - d_small.min()))
            # Convert relative disparity -> positive depth z in [1.0, 1.0 + depth_scale]
            z = 1.0 + (1.0 - d_norm) * float(depth_scale)
            focal = (nw * 0.5) / max(0.05, math.tan(math.radians(float(fov_deg) * 0.5)))
            ys, xs = np.meshgrid(np.arange(nh, dtype=np.float32), np.arange(nw, dtype=np.float32), indexing="ij")
            vx = (xs - nw * 0.5) * z / focal
            vy = -(ys - nh * 0.5) * z / focal
            vz = -z

            verts = np.stack([vx, vy, vz], axis=-1).reshape(-1, 3)
            vcols = np.concatenate([col_small.reshape(-1, 3), np.full((nh * nw, 1), 255, dtype=np.uint8)], axis=1)

            # Build triangle grid and prune long flying-edge discontinuity triangles
            idx = np.arange(nh * nw, dtype=np.int32).reshape(nh, nw)
            i00 = idx[:-1, :-1].ravel()
            i10 = idx[1:, :-1].ravel()
            i01 = idx[:-1, 1:].ravel()
            i11 = idx[1:, 1:].ravel()
            t1 = np.stack([i00, i10, i01], axis=1)
            t2 = np.stack([i10, i11, i01], axis=1)
            faces = np.concatenate([t1, t2], axis=0)

            if float(edge_cut) > 0:
                z_flat = z.ravel()
                zf = z_flat[faces]
                span = zf.max(axis=1) - zf.min(axis=1)
                faces = faces[span <= float(edge_cut) * float(depth_scale)]

            mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=vcols, process=False)
            cloud = trimesh.points.PointCloud(vertices=verts, colors=vcols)
            stamp = _stamp()
            glb_path = out_dir / f"photo3d-mesh-{stamp}.glb"
            ply_path = out_dir / f"photo3d-cloud-{stamp}.ply"
            mesh.export(str(glb_path))
            cloud.export(str(ply_path))
            elapsed = time.perf_counter() - t0
            logger.ok(f"Lifted photo to 3D ({len(verts):,} verts, {len(faces):,} faces) in {elapsed:.2f}s -> {glb_path.name}")
            return str(glb_path), dep_pil, str(glb_path), str(ply_path), f"**✓ {len(verts):,} vertices · {len(faces):,} triangles in {elapsed:.2f}s**", logger.text()
        except Exception as exc:
            logger.error(f"Photo-to-3D failed: {exc}", exc)
            return None, None, None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Photo-to-3D Point Cloud & Mesh Studio") as demo:
        render_studio_header(
            "Photo-to-3D Interactive Scene, Relief Mesh & Point Cloud Studio",
            "Turn ANY ordinary photo into a navigable vertex-colored 3D .glb mesh and .ply point cloud in seconds using Depth Anything V2 + smart edge pruning.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["GPU & CPU Fast", "Interactive 3D Viewer"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Upload Any Photograph", height=300)
                mdl_dd = gr.Dropdown(
                    ["depth-anything/Depth-Anything-V2-Small-hf", "depth-anything/Depth-Anything-V2-Base-hf"],
                    value="depth-anything/Depth-Anything-V2-Small-hf",
                    label="Depth Backbone",
                )
                with gr.Row():
                    res_sl = gr.Slider(96, 512, value=256, step=32, label="Mesh Grid Resolution")
                    sc_sl = gr.Slider(0.2, 4.0, value=1.4, step=0.1, label="3D Depth Relief Scale")
                with gr.Row():
                    fov_sl = gr.Slider(30.0, 95.0, value=55.0, step=5.0, label="Camera FOV (°)")
                    cut_sl = gr.Slider(0.02, 0.40, value=0.08, step=0.02, label="Flying-Edge Seam Cutoff")
                    sm_sl = gr.Slider(0.0, 3.0, value=0.8, step=0.2, label="Depth Surface Smooth")
                btn = gr.Button("🧊 Lift Photo to 3D Scene", variant="primary", size="lg")
            with gr.Column(scale=6):
                mdl_out = gr.Model3D(label="Interactive 3D Scene (.glb)", height=380)
                status_md = gr.Markdown("")
                with gr.Row():
                    dep_out = gr.Image(type="pil", label="Depth Map", height=160)
                    with gr.Column():
                        glb_out = gr.File(label="Download 3D Mesh (.glb)")
                        ply_out = gr.File(label="Download Point Cloud (.ply)")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(photo_to_3d, [img_in, mdl_dd, res_sl, sc_sl, fov_sl, cut_sl, sm_sl], [mdl_out, dep_out, glb_out, ply_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 7. 3D Asset Inspector, Repair & Remesher Studio (Trimesh + PyMeshLab — 100% CPU!)
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_mesh_optimizer(args: argparse.Namespace) -> int:
    import gradio as gr
    import pymeshlab  # type: ignore[import-not-found]
    import trimesh

    logger = StudioLogger("3D Asset Inspector & Remesher")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("cpu")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def _stats_md(mesh: Any, label: str) -> str:
        ext = [round(float(v), 4) for v in mesh.extents] if hasattr(mesh, "extents") else [0, 0, 0]
        wt = "Yes" if getattr(mesh, "is_watertight", False) else "No"
        return (
            f"**{label}** · Vertices: `{len(mesh.vertices):,}` · Faces: `{len(mesh.faces):,}` · "
            f"Watertight: `{wt}` · Bounds: `{ext[0]} × {ext[1]} × {ext[2]}`"
        )

    def process_mesh(file_path: str | None, target_faces: int, smooth_iters: int, close_holes: bool, normalize: bool, fix_normals: bool, export_fmt: str):
        if not file_path:
            return None, "", None, "Upload a .glb, .obj, .stl, .ply, or .off 3D asset first.", logger.text()
        try:
            t0 = time.perf_counter()
            src = Path(file_path)
            logger.step(f"Loading 3D asset {src.name}...")
            loaded = trimesh.load(str(src), force="mesh")
            before_info = _stats_md(loaded, "Input Mesh")

            # Use PyMeshLab for industrial-grade repair, decimation, hole closing & smoothing
            tmp_in = out_dir / f".tmp-mesh-in-{_stamp()}.ply"
            loaded.export(str(tmp_in))
            ms = pymeshlab.MeshSet()
            ms.load_new_mesh(str(tmp_in))
            tmp_in.unlink(missing_ok=True)

            ms.meshing_remove_duplicate_vertices()
            ms.meshing_remove_duplicate_faces()
            ms.meshing_remove_unreferenced_vertices()
            if close_holes:
                try:
                    ms.meshing_close_holes(maxholesize=100)
                    logger.log("Closed open manifold holes (<= 100 edges).")
                except Exception as exc:
                    logger.warn(f"Hole close skipped (non-manifold edges): {exc}")
            if int(target_faces) > 0 and ms.current_mesh().face_number() > int(target_faces):
                logger.step(f"Decimating mesh -> {int(target_faces):,} target faces (Quadric Edge Collapse)...")
                ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target_faces), preservenormal=True, preservetopology=True)
            if int(smooth_iters) > 0:
                logger.step(f"Applying Taubin smoothing ({int(smooth_iters)} iterations)...")
                ms.apply_coord_taubin_smoothing(stepsmoothnum=int(smooth_iters))
            if fix_normals:
                try:
                    ms.meshing_re_orient_faces_coherently()
                except Exception:
                    pass

            tmp_out = out_dir / f".tmp-mesh-out-{_stamp()}.ply"
            ms.save_current_mesh(str(tmp_out))
            mesh = trimesh.load(str(tmp_out), force="mesh")
            tmp_out.unlink(missing_ok=True)

            if normalize and len(mesh.vertices) > 0:
                mesh.apply_translation(-mesh.bounding_box.centroid)
                max_ext = float(max(mesh.extents)) if len(mesh.extents) else 1.0
                if max_ext > 1e-6:
                    mesh.apply_scale(1.0 / max_ext)

            stamp = _stamp()
            ext = export_fmt.lower().lstrip(".")
            out_file = out_dir / f"{src.stem}-optimized-{stamp}.{ext}"
            mesh.export(str(out_file))
            preview_glb = out_file if ext == "glb" else out_dir / f".preview-{stamp}.glb"
            if preview_glb != out_file:
                mesh.export(str(preview_glb))

            after_info = _stats_md(mesh, "Optimized Mesh")
            elapsed = time.perf_counter() - t0
            report = {
                "input_file": src.name,
                "output_file": out_file.name,
                "input_vertices": len(loaded.vertices),
                "input_faces": len(loaded.faces),
                "output_vertices": len(mesh.vertices),
                "output_faces": len(mesh.faces),
                "watertight": bool(mesh.is_watertight),
            }
            logger.ok(f"Optimized {len(loaded.faces):,} -> {len(mesh.faces):,} faces in {elapsed:.2f}s -> {out_file.name}")
            return str(preview_glb), json.dumps(report, indent=2), str(out_file), f"{before_info}\n\n{after_info}\n\n**✓ Saved `{out_file.name}` in {elapsed:.2f}s**", logger.text()
        except Exception as exc:
            logger.error(f"Mesh optimization failed: {exc}", exc)
            return None, "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · 3D Asset Inspector & Remesher") as demo:
        render_studio_header(
            "3D Asset Inspector, Hole Repair, Quadric Decimator & Converter",
            "Inspect, clean, fill holes, simplify polygon counts, smooth, unit-normalize, and convert between GLB / OBJ / STL / PLY — instant 100% CPU.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["Trimesh + PyMeshLab", "GLB · OBJ · STL · PLY"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                f_in = gr.File(label="Upload 3D Asset (.glb / .obj / .stl / .ply / .off)", type="filepath")
                with gr.Row():
                    tf_sl = gr.Slider(0, 150000, value=25000, step=2500, label="Target Face Count (0 = Keep All)")
                    sm_sl = gr.Slider(0, 20, value=0, step=1, label="Taubin Smoothing Steps")
                with gr.Row():
                    hole_cb = gr.Checkbox(value=True, label="Repair & Close Holes")
                    norm_cb = gr.Checkbox(value=True, label="Center & Unit-Scale")
                    nrm_cb = gr.Checkbox(value=True, label="Re-Orient Normals")
                fmt_dd = gr.Dropdown(["GLB", "OBJ", "STL", "PLY"], value="GLB", label="Export Format")
                btn = gr.Button("🔧 Inspect & Optimize 3D Mesh", variant="primary", size="lg")
            with gr.Column(scale=6):
                mdl_out = gr.Model3D(label="Interactive 3D Mesh Preview", height=360)
                status_md = gr.Markdown("Upload any 3D mesh from TripoSR, Hunyuan3D, TripoSG, Blender, or downloads.")
                with gr.Row():
                    rep_tb = gr.Textbox(label="Topology Diagnostics JSON", lines=8)
                    f_out = gr.File(label="Download Converted Mesh")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(process_mesh, [f_in, tf_sl, sm_sl, hole_cb, norm_cb, nrm_cb, fmt_dd], [mdl_out, rep_tb, f_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# Entrypoint
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace 3D, Multi-View & Mesh Processing Studios")
    p.add_argument(
        "--task",
        required=True,
        choices=["triposg", "shap_e", "zero123plus", "dsine_normals", "nerfstudio", "depth_to_3d", "mesh_optimizer"],
    )
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7953)
    p.add_argument("--device", default="auto")
    p.add_argument("--repo-dir", default="")
    p.add_argument("--models-dir", default=".")
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()

    dispatch = {
        "triposg": _launch_triposg,
        "shap_e": _launch_shap_e,
        "zero123plus": _launch_zero123plus,
        "dsine_normals": _launch_dsine_normals,
        "nerfstudio": _launch_nerfstudio,
        "depth_to_3d": _launch_depth_to_3d,
        "mesh_optimizer": _launch_mesh_optimizer,
    }
    raise SystemExit(dispatch[args.task](args))


if __name__ == "__main__":
    main()
