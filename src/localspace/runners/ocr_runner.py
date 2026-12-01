#!/usr/bin/env python3
"""LocalSpace Document & OCR Studios: IBM Docling, Marker PDF, Surya OCR, PaddleOCR & Microsoft MarkItDown."""

from __future__ import annotations

import argparse
import json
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


def _save_text(text: str, input_path: str, prefix: str, output_dir: Path, ext: str = "md") -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(input_path).stem if input_path else prefix
    out_file = output_dir / f"{stem}-{prefix}-{_stamp()}.{ext}"
    out_file.write_text(text, encoding="utf-8")
    return out_file


# ═══════════════════════════════════════════════════════════════════════════════
# 1. IBM Docling Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_docling_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from docling.document_converter import DocumentConverter

    logger = StudioLogger("IBM Docling Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("auto")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def convert(file_path: str | None, export_fmt: str):
        if not file_path:
            return "", "", None, "Upload a PDF, DOCX, PPTX, HTML, or Image file.", logger.text()
        try:
            t0 = time.perf_counter()
            if "conv" not in holder:
                logger.step("Initializing IBM Docling DocumentConverter (downloads layout/table models on first run)...")
                holder["conv"] = DocumentConverter()
                logger.ok("Docling ready.")
            logger.step(f"Converting {Path(file_path).name} -> {export_fmt}...")
            res = holder["conv"].convert(file_path)
            if export_fmt == "HTML":
                content, ext = res.document.export_to_html(), "html"
            elif export_fmt == "JSON":
                content, ext = json.dumps(res.document.export_to_dict(), indent=2, ensure_ascii=False), "json"
            elif export_fmt == "Plain Text":
                content, ext = res.document.export_to_text(), "txt"
            else:
                content, ext = res.document.export_to_markdown(), "md"
            out_file = _save_text(content, file_path, "docling", out_dir, ext=ext)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Exported {len(content):,} chars in {elapsed:.2f}s -> {out_file.name}")
            preview = content[:8000] if export_fmt == "Markdown" else f"```{ext}\n{content[:4000]}\n```"
            return preview, content, str(out_file), f"**✓ Converted in {elapsed:.2f}s ({len(content):,} chars)**", logger.text()
        except Exception as exc:
            logger.error(f"Docling failed: {exc}", exc)
            return "", "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · IBM Docling Document Studio") as demo:
        render_studio_header(
            "IBM Docling Enterprise Document & PDF Converter",
            "Convert PDFs, DOCX, PPTX, XLSX, HTML & scans into structured Markdown, HTML, or JSON with table & layout recognition.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=4):
                file_in = gr.File(label="Upload Document (PDF / DOCX / PPTX / HTML / Image)", type="filepath")
                fmt_dd = gr.Dropdown(["Markdown", "HTML", "JSON", "Plain Text"], value="Markdown", label="Export Format")
                btn = gr.Button("▤ Convert Document", variant="primary", size="lg")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download Converted File")
            with gr.Column(scale=7), gr.Tabs():
                with gr.Tab("Rendered Preview"):
                    md_prev = gr.Markdown("")
                with gr.Tab("Raw Output (Copyable)"):
                    raw_out = gr.Textbox(label="Converted Document", lines=20)
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(convert, [file_in, fmt_dd], [md_prev, raw_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Marker PDF Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_marker_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from marker.output import text_from_rendered

    logger = StudioLogger("Marker PDF Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("auto")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def convert_pdf(file_path: str | None, output_format: str, force_ocr: bool, page_range: str):
        if not file_path:
            return "", "", None, "Upload a PDF file first.", logger.text()
        try:
            t0 = time.perf_counter()
            if "artifacts" not in holder:
                logger.step("Loading Marker PDF deep-learning models (first run downloads checkpoints)...")
                holder["artifacts"] = create_model_dict()
                logger.ok("Marker models ready.")
            cfg: dict[str, Any] = {"output_format": output_format.lower(), "force_ocr": bool(force_ocr)}
            if page_range.strip():
                cfg["page_range"] = page_range.strip()
            logger.step(f"Converting {Path(file_path).name} (format={output_format}, force_ocr={force_ocr})...")
            conv = PdfConverter(artifact_dict=holder["artifacts"], config=cfg)
            rendered = conv(file_path)
            text, _, _ = text_from_rendered(rendered)
            ext = {"markdown": "md", "json": "json", "html": "html"}.get(output_format.lower(), "md")
            out_file = _save_text(text, file_path, "marker", out_dir, ext=ext)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Converted {len(text):,} chars in {elapsed:.1f}s -> {out_file.name}")
            return text[:8000], text, str(out_file), f"**✓ Converted in {elapsed:.1f}s ({len(text):,} chars)**", logger.text()
        except Exception as exc:
            logger.error(f"Marker PDF failed: {exc}", exc)
            return "", "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Marker PDF Studio") as demo:
        render_studio_header(
            "Marker High-Accuracy PDF to Markdown / LaTeX / JSON Studio",
            "Preserves scientific equations, multi-column layouts, tables, and code blocks cleanly.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=4):
                file_in = gr.File(label="Upload PDF File", type="filepath", file_types=[".pdf"])
                fmt_dd = gr.Dropdown(["Markdown", "JSON", "HTML"], value="Markdown", label="Output Format")
                page_tb = gr.Textbox(label="Page Range (Optional)", placeholder="e.g. 0-5,10")
                ocr_cb = gr.Checkbox(value=False, label="Force Full-Page OCR (for scanned PDFs)")
                btn = gr.Button("▤ Convert PDF", variant="primary", size="lg")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download Output")
            with gr.Column(scale=7), gr.Tabs():
                with gr.Tab("Rendered Preview"):
                    md_prev = gr.Markdown("")
                with gr.Tab("Raw Output"):
                    raw_out = gr.Textbox(label="Extracted Output", lines=20)
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(convert_pdf, [file_in, fmt_dd, ocr_cb, page_tb], [md_prev, raw_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Surya OCR Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_surya_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from PIL import ImageDraw
    from surya.detection import DetectionPredictor
    from surya.recognition import RecognitionPredictor

    logger = StudioLogger("Surya OCR Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("auto")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def run_surya(img, draw_boxes: bool):
        if img is None:
            return None, "", None, "Upload a document or image first.", logger.text()
        try:
            t0 = time.perf_counter()
            if "det" not in holder:
                logger.step("Loading Surya OCR detection & recognition predictors...")
                holder["det"] = DetectionPredictor()
                holder["rec"] = RecognitionPredictor()
                logger.ok("Surya OCR loaded.")
            rgb = img.convert("RGB")
            logger.step(f"Running Surya multilingual OCR ({rgb.width}x{rgb.height})...")
            preds = holder["rec"]([rgb], det_predictor=holder["det"])
            lines: list[str] = []
            vis = rgb.copy()
            draw = ImageDraw.Draw(vis)
            for page in preds:
                for tl in getattr(page, "text_lines", []):
                    lines.append(tl.text)
                    if draw_boxes and getattr(tl, "bbox", None):
                        draw.rectangle(tl.bbox, outline="#7aa2f7", width=2)
            text = "\n".join(lines)
            out_file = _save_text(text, "surya", "surya-ocr", out_dir, ext="txt")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Recognized {len(lines)} lines in {elapsed:.2f}s -> {out_file.name}")
            return vis, text, str(out_file), f"**✓ Recognized {len(lines)} text lines in {elapsed:.2f}s**", logger.text()
        except Exception as exc:
            logger.error(f"Surya OCR failed: {exc}", exc)
            return None, "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Surya 90+ Language OCR Studio") as demo:
        render_studio_header(
            "Surya 90+ Language OCR & Line Detection Studio",
            "High-precision multilingual OCR with visual line bounding-box overlay and copyable text export.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Upload Document / Scan / Screenshot", height=360)
                box_cb = gr.Checkbox(value=True, label="Draw Detected Text Line Boxes")
                btn = gr.Button("▤ Run Surya OCR", variant="primary", size="lg")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download Extracted Text")
            with gr.Column(scale=6):
                img_out = gr.Image(type="pil", label="Detected Text Regions", height=320)
                txt_out = gr.Textbox(label="Recognized Text", lines=14)
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_surya, [img_in, box_cb], [img_out, txt_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 4. PaddleOCR Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_paddle_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import numpy as np
    from paddleocr import PaddleOCR
    from PIL import ImageDraw

    logger = StudioLogger("PaddleOCR Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("auto")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple[str, bool], Any] = {}

    def run_paddle(img, lang: str, angle_cls: bool):
        if img is None:
            return None, "", None, "Upload an image first.", logger.text()
        try:
            t0 = time.perf_counter()
            key = (lang, bool(angle_cls))
            if key not in cache:
                logger.step(f"Loading PaddleOCR (lang={lang}, angle_cls={angle_cls})...")
                cache[key] = PaddleOCR(use_angle_cls=bool(angle_cls), lang=lang)
                logger.ok("PaddleOCR ready.")
            rgb = img.convert("RGB")
            logger.step(f"Running PaddleOCR ({lang}) on {rgb.width}x{rgb.height} image...")
            result = cache[key].ocr(np.array(rgb))
            lines: list[str] = []
            vis = rgb.copy()
            draw = ImageDraw.Draw(vis)
            if result:
                for block in result:
                    if isinstance(block, dict) and "rec_texts" in block:
                        lines.extend(str(t) for t in block["rec_texts"])
                    elif isinstance(block, list):
                        for item in block:
                            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], (list, tuple)):
                                box, (txt, conf) = item[0], item[1]
                                lines.append(f"{txt}  ({conf:.0%})")
                                try:
                                    pts = [(float(p[0]), float(p[1])) for p in box]
                                    draw.polygon(pts, outline="#9ece6a")
                                except Exception:
                                    pass
            text = "\n".join(lines)
            out_file = _save_text(text, "paddleocr", "paddleocr", out_dir, ext="txt")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Extracted {len(lines)} text items in {elapsed:.2f}s -> {out_file.name}")
            return vis, text, str(out_file), f"**✓ Extracted {len(lines)} lines in {elapsed:.2f}s**", logger.text()
        except Exception as exc:
            logger.error(f"PaddleOCR failed: {exc}", exc)
            return None, "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · PaddleOCR Ultra-Light Studio") as demo:
        render_studio_header(
            "PaddleOCR Ultra-Light 80+ Language Studio",
            "Fast rotated-text OCR for receipts, signs, scans, and forms with polygon overlay.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Input Image / Receipt / Scan", height=340)
                lang_dd = gr.Dropdown(
                    ["en", "fr", "german", "es", "it", "pt", "ch", "japan", "korean", "ar", "ru", "latin"],
                    value="en",
                    label="OCR Language",
                )
                ang_cb = gr.Checkbox(value=True, label="Use Text Rotation / Angle Classifier")
                btn = gr.Button("▤ Extract Text", variant="primary", size="lg")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download Extracted Text")
            with gr.Column(scale=6):
                img_out = gr.Image(type="pil", label="Detected Text Polygons", height=320)
                txt_out = gr.Textbox(label="Recognized Text & Confidence", lines=14)
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_paddle, [img_in, lang_dd, ang_cb], [img_out, txt_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Microsoft MarkItDown Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_markitdown_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from markitdown import MarkItDown

    logger = StudioLogger("MarkItDown Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("cpu")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    md_engine = MarkItDown()

    def convert(file_path: str | None):
        if not file_path:
            return "", "", None, "Drag & drop any file (PDF, DOCX, PPTX, XLSX, HTML, CSV, JSON, ZIP) to convert.", logger.text()
        try:
            t0 = time.perf_counter()
            logger.step(f"Converting {Path(file_path).name} with Microsoft MarkItDown...")
            res = md_engine.convert(file_path)
            content = res.text_content or ""
            out_file = _save_text(content, file_path, "markitdown", out_dir, ext="md")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Converted {len(content):,} chars in {elapsed:.2f}s -> {out_file.name}")
            return content[:12000], content, str(out_file), f"**✓ Converted in {elapsed:.2f}s ({len(content):,} chars)**", logger.text()
        except Exception as exc:
            logger.error(f"MarkItDown failed: {exc}", exc)
            return "", "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Microsoft MarkItDown Studio") as demo:
        render_studio_header(
            "Microsoft MarkItDown — Universal File-to-Markdown Studio",
            "Instant LLM-ready Markdown from PDFs, Office docs (DOCX/PPTX/XLSX), HTML, CSV, JSON, and ZIP archives.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=4):
                file_in = gr.File(label="Upload Any Supported Document", type="filepath")
                btn = gr.Button("▤ Convert to Markdown", variant="primary", size="lg")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download Markdown (.md)")
            with gr.Column(scale=7), gr.Tabs():
                with gr.Tab("Rendered Markdown"):
                    md_prev = gr.Markdown("")
                with gr.Tab("Raw Markdown"):
                    raw_out = gr.Textbox(label="Markdown Source", lines=20)
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(convert, [file_in], [md_prev, raw_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Pix2Text Math Formula & Scientific Document OCR Studio
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_pix2text_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from pix2text import Pix2Text  # type: ignore[import-not-found]

    logger = StudioLogger("Pix2Text Math & Document OCR")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Any] = {}

    def _get_p2t(langs: str):
        key = langs.strip() or "en"
        if key not in cache:
            cache.clear()
            logger.step(f"Loading Pix2Text models (langs={key}, device={device}) — first run downloads MFD/MFR/OCR ONNX models...")
            try:
                cache[key] = Pix2Text.from_config(
                    total_configs={"text_formula": {"languages": tuple(k.strip() for k in key.split(",") if k.strip())}},
                    device=device,
                )
            except Exception:
                cache[key] = Pix2Text.from_config(device=device)
            logger.ok("Pix2Text ready.")
        return cache[key]

    def run_p2t(img, mode: str, langs: str, resized_shape: int):
        if img is None:
            return "", "", None, "Upload a screenshot of equations, paper page, or textbook scan.", logger.text()
        try:
            t0 = time.perf_counter()
            p2t = _get_p2t(langs)
            rgb = img.convert("RGB")
            logger.step(f"Running Pix2Text [{mode}] ({rgb.width}x{rgb.height}, resized_shape={resized_shape})...")
            if mode == "Math Formula Only (LaTeX)":
                latex = str(p2t.recognize_formula(rgb)).strip()
                md = f"$$\n{latex}\n$$"
                raw = latex
            elif mode == "Full Page (Layout + Tables + Math)":
                doc = p2t.recognize_page(rgb, resized_shape=int(resized_shape))
                if hasattr(doc, "to_markdown"):
                    md = str(doc.to_markdown(str(out_dir / f"p2t-assets-{_stamp()}")))
                else:
                    md = str(doc)
                raw = md
            else:
                res = p2t.recognize_text_formula(rgb, resized_shape=int(resized_shape), return_text=True)
                md = str(res)
                raw = md
            out_file = _save_text(raw, "pix2text", "pix2text", out_dir, ext="md")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Extracted {len(raw):,} chars in {elapsed:.2f}s -> {out_file.name}")
            return md, raw, str(out_file), f"**✓ Extracted in {elapsed:.2f}s ({len(raw):,} chars)**", logger.text()
        except Exception as exc:
            logger.error(f"Pix2Text failed: {exc}", exc)
            return "", "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Pix2Text Math & Document OCR Studio") as demo:
        render_studio_header(
            "Pix2Text — Open-Source Mathpix Alternative (Math + Layout + Tables)",
            "Recognize handwritten or printed LaTeX equations, mixed scientific text, multi-column layouts, and tables into Markdown & LaTeX.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["KaTeX Live Render", "Formula + Layout + Tables"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Upload Formula / Paper Page / Screenshot", height=340)
                mode_rd = gr.Radio(
                    ["Mixed Text + Math Formulas", "Math Formula Only (LaTeX)", "Full Page (Layout + Tables + Math)"],
                    value="Mixed Text + Math Formulas",
                    label="Recognition Mode",
                )
                with gr.Row():
                    lang_tb = gr.Textbox(value="en", label="OCR Languages (comma-separated, e.g. en,fr,ch_sim)")
                    sz_dd = gr.Dropdown([608, 768, 1024, 1280], value=768, label="Detector Input Size")
                btn = gr.Button("∑ Extract Math & Markdown", variant="primary", size="lg")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download Markdown / LaTeX")
            with gr.Column(scale=6), gr.Tabs():
                with gr.Tab("Rendered Markdown & Equations"):
                    md_out = gr.Markdown("")
                with gr.Tab("Raw LaTeX / Markdown Source"):
                    raw_out = gr.Textbox(label="Copyable LaTeX / Markdown", lines=18)
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_p2t, [img_in, mode_rd, lang_tb, sz_dd], [md_out, raw_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 7. IBM SmolDocling-256M Visual Document & Formula OCR Studio
# ═══════════════════════════════════════════════════════════════════════════════

_SMOLDOCLING_PROMPTS: dict[str, str] = {
    "Full Page -> DocTags & Markdown": "Convert this page to docling.",
    "Math Formula -> LaTeX": "Convert formula to LaTeX.",
    "Table -> Structured OTSL": "Convert table to OTSL.",
    "Code Snippet -> Source Text": "Convert code to text.",
    "Chart -> Data Table": "Convert chart to table.",
}


def _launch_smoldocling_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as _VlmAutoModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as _VlmAutoModel  # type: ignore[no-redef]

    logger = StudioLogger("IBM SmolDocling-256M Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device == "cuda" else torch.float32)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def run_smoldocling(img, task_label: str, custom_prompt: str, max_tokens: int):
        if img is None:
            return "", "", None, "Upload a document page, formula, table, chart, or code screenshot.", logger.text()
        try:
            t0 = time.perf_counter()
            model_id = "ds4sd/SmolDocling-256M-preview"
            if "mdl" not in holder:
                logger.step(f"Loading {model_id} on {device.upper()} ({dtype})...")
                holder["proc"] = AutoProcessor.from_pretrained(model_id)
                holder["mdl"] = _VlmAutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device)
                holder["mdl"].eval()
                logger.ok("IBM SmolDocling-256M ready (< 1 GB VRAM).")
            proc, mdl = holder["proc"], holder["mdl"]
            rgb = img.convert("RGB")
            prompt_text = custom_prompt.strip() or _SMOLDOCLING_PROMPTS[task_label]
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
            chat_prompt = proc.apply_chat_template(messages, add_generation_prompt=True)
            logger.step(f"Running SmolDocling-256M ('{prompt_text}', max_tokens={max_tokens})...")
            inputs = proc(text=chat_prompt, images=[rgb], return_tensors="pt").to(device)
            if device == "cuda":
                inputs = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in inputs.items()}
            with torch.inference_mode():
                out_ids = mdl.generate(**inputs, max_new_tokens=int(max_tokens))
            trimmed = out_ids[:, inputs["input_ids"].shape[1] :]
            doctags = proc.batch_decode(trimmed, skip_special_tokens=False)[0].lstrip()
            for stop_tok in ("<end_of_utterance>", "<|end_of_text|>"):
                doctags = doctags.replace(stop_tok, "").strip()

            md_text = doctags
            if "<doctag>" in doctags or task_label == "Full Page -> DocTags & Markdown":
                try:
                    from docling_core.types.doc import DoclingDocument  # type: ignore[import-not-found]
                    from docling_core.types.doc.document import DocTagsDocument  # type: ignore[import-not-found]

                    dt_doc = DocTagsDocument.from_doctags_and_image_pairs([doctags], [rgb])
                    doc = DoclingDocument.load_from_doctags(dt_doc, document_name="Document")
                    md_text = doc.export_to_markdown()
                except Exception as exc:
                    logger.warn(f"DocTags->Markdown conversion skipped (showing raw DocTags): {exc}")
            elif task_label == "Math Formula -> LaTeX":
                clean = doctags.replace("<formula>", "").replace("</formula>", "").strip()
                md_text = f"$$\n{clean}\n$$"

            out_file = _save_text(md_text, "smoldocling", "smoldocling", out_dir, ext="md")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Converted in {elapsed:.2f}s ({len(md_text):,} chars) -> {out_file.name}")
            return md_text, doctags, str(out_file), f"**✓ Converted in {elapsed:.2f}s ({len(md_text):,} chars)**", logger.text()
        except Exception as exc:
            logger.error(f"SmolDocling failed: {exc}", exc)
            return "", "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · IBM SmolDocling-256M Studio") as demo:
        render_studio_header(
            "IBM SmolDocling-256M — Ultra-Compact Document, Math, Table & Code VLM",
            "End-to-end 256M vision-language document parser (< 1 GB VRAM) extracting full pages, LaTeX equations, tables, code blocks, and charts.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["256M Params · < 1 GB VRAM", "Apache-2.0"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Upload Page / Formula / Table / Chart / Code", height=340)
                task_dd = gr.Dropdown(list(_SMOLDOCLING_PROMPTS.keys()), value=list(_SMOLDOCLING_PROMPTS.keys())[0], label="Document Task")
                custom_tb = gr.Textbox(label="Optional Custom Prompt Override", placeholder="Leave blank to use task preset")
                tok_sl = gr.Slider(256, 4096, value=2048, step=256, label="Max Output Tokens")
                btn = gr.Button("▤ Parse with SmolDocling", variant="primary", size="lg")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download Markdown")
            with gr.Column(scale=6), gr.Tabs():
                with gr.Tab("Rendered Markdown / LaTeX"):
                    md_out = gr.Markdown("")
                with gr.Tab("Raw DocTags Output"):
                    raw_out = gr.Textbox(label="DocTags / Raw Source", lines=18)
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_smoldocling, [img_in, task_dd, custom_tb, tok_sl], [md_out, raw_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 8. EasyOCR 80+ Language Studio
# ═══════════════════════════════════════════════════════════════════════════════

_EASYOCR_LANGS = [
    "en", "fr", "de", "es", "it", "pt", "nl", "pl", "tr", "vi",
    "ch_sim", "ch_tra", "ja", "ko", "ru", "uk", "ar", "hi", "th", "sv",
]


def _launch_easyocr_webui(args: argparse.Namespace) -> int:
    import csv
    import io

    import easyocr  # type: ignore[import-not-found]
    import gradio as gr
    import numpy as np
    from PIL import ImageDraw

    logger = StudioLogger("EasyOCR 80+ Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    readers: dict[tuple[str, ...], Any] = {}

    def run_easy(img, langs: list[str], extra_langs: str, min_conf: float, paragraph: bool, text_ths: float):
        if img is None:
            return None, "", None, None, "Upload an image first.", logger.text()
        try:
            t0 = time.perf_counter()
            chosen = list(langs or ["en"])
            if extra_langs.strip():
                chosen.extend(x.strip() for x in extra_langs.split(",") if x.strip())
            key = tuple(dict.fromkeys(chosen))
            if key not in readers:
                readers.clear()
                logger.step(f"Loading EasyOCR Reader for languages={list(key)} (gpu={is_cuda})...")
                readers[key] = easyocr.Reader(list(key), gpu=(device == "cuda"))
                logger.ok("EasyOCR ready.")
            rgb = img.convert("RGB")
            logger.step(f"Running EasyOCR ({list(key)}, paragraph={paragraph}) on {rgb.width}x{rgb.height}...")
            results = readers[key].readtext(np.array(rgb), paragraph=bool(paragraph), text_threshold=float(text_ths))

            vis = rgb.copy()
            draw = ImageDraw.Draw(vis)
            lines: list[str] = []
            rows: list[dict[str, Any]] = []
            for item in results:
                if paragraph:
                    box, txt = item[0], str(item[1])
                    conf = 1.0
                else:
                    box, txt, conf = item[0], str(item[1]), float(item[2])
                    if conf < float(min_conf):
                        continue
                pts = [(float(p[0]), float(p[1])) for p in box]
                draw.polygon(pts, outline="#7aa2f7")
                draw.text((pts[0][0], max(0, pts[0][1] - 14)), f"{txt[:24]} ({conf:.0%})", fill="#9ece6a")
                lines.append(txt if paragraph else f"{txt}  ({conf:.0%})")
                rows.append({"text": txt, "confidence": round(conf, 4), "polygon": [[round(x, 1), round(y, 1)] for x, y in pts]})

            full_text = "\n".join(lines)
            csv_buf = io.StringIO()
            writer = csv.DictWriter(csv_buf, fieldnames=["text", "confidence", "polygon"])
            writer.writeheader()
            writer.writerows(rows)
            p_csv = _save_text(csv_buf.getvalue(), "easyocr", "easyocr", out_dir, ext="csv")
            p_json = _save_text(json.dumps(rows, indent=2, ensure_ascii=False), "easyocr", "easyocr", out_dir, ext="json")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Recognized {len(rows)} region(s) in {elapsed:.2f}s -> {p_csv.name}")
            return vis, full_text, str(p_csv), str(p_json), f"**✓ Recognized {len(rows)} region(s) in {elapsed:.2f}s**", logger.text()
        except Exception as exc:
            logger.error(f"EasyOCR failed: {exc}", exc)
            return None, "", None, None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · EasyOCR 80+ Language Studio") as demo:
        render_studio_header(
            "EasyOCR 80+ Language Scene & Document OCR Studio",
            "Extract printed text from street signs, receipts, screenshots, and multilingual scans with polygon overlay and CSV/JSON export.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["80+ Languages", "CSV + JSON Export"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Input Image / Scene / Scan", height=320)
                lang_ms = gr.Dropdown(_EASYOCR_LANGS, value=["en"], multiselect=True, label="Languages (Multi-Select)")
                extra_tb = gr.Textbox(label="Extra EasyOCR Codes (Optional, e.g. fa,he,id)", placeholder="Leave blank if using dropdown")
                with gr.Row():
                    conf_sl = gr.Slider(0.0, 0.95, value=0.25, step=0.05, label="Min Confidence")
                    ths_sl = gr.Slider(0.3, 0.95, value=0.70, step=0.05, label="Text Detection Threshold")
                para_cb = gr.Checkbox(value=False, label="Group Lines into Paragraphs")
                btn = gr.Button("▤ Run EasyOCR", variant="primary", size="lg")
                status_md = gr.Markdown("")
                with gr.Row():
                    csv_out = gr.File(label="Download CSV")
                    json_out = gr.File(label="Download JSON")
            with gr.Column(scale=6):
                img_out = gr.Image(type="pil", label="Detected Text Polygons", height=320)
                txt_out = gr.Textbox(label="Recognized Text", lines=14)
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_easy, [img_in, lang_ms, extra_tb, conf_sl, para_cb, ths_sl], [img_out, txt_out, csv_out, json_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 9. RapidOCR Ultra-Fast ONNX Studio (PP-OCRv4 CPU Rocket)
# ═══════════════════════════════════════════════════════════════════════════════

def _launch_rapidocr_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import numpy as np
    from PIL import ImageDraw

    try:
        from rapidocr import RapidOCR  # type: ignore[import-not-found]
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

    logger = StudioLogger("RapidOCR Ultra-Fast ONNX Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("cpu")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def run_rapid(img, use_cls: bool, min_conf: float):
        if img is None:
            return None, "", None, "Upload an image first.", logger.text()
        try:
            t0 = time.perf_counter()
            if "engine" not in holder:
                logger.step("Initializing RapidOCR ONNX PP-OCRv4 engine...")
                holder["engine"] = RapidOCR()
                logger.ok("RapidOCR ONNX ready.")
            rgb = img.convert("RGB")
            logger.step(f"Running RapidOCR ONNX ({rgb.width}x{rgb.height}, use_cls={use_cls})...")
            try:
                res = holder["engine"](np.array(rgb), use_cls=bool(use_cls))
            except TypeError:
                res = holder["engine"](np.array(rgb))

            boxes, txts, scores = [], [], []
            if hasattr(res, "txts") and res.txts is not None:
                # RapidOCR v2/v3 RapidOCROutput object
                boxes = list(res.boxes) if res.boxes is not None else []
                txts = list(res.txts)
                scores = list(res.scores) if res.scores is not None else [1.0] * len(txts)
            elif isinstance(res, tuple) and res and res[0]:
                # RapidOCR v1 tuple: ([[box, txt, score], ...], elapse)
                for row in res[0]:
                    boxes.append(row[0])
                    txts.append(str(row[1]))
                    scores.append(float(row[2]))

            vis = rgb.copy()
            draw = ImageDraw.Draw(vis)
            lines: list[str] = []
            items: list[dict[str, Any]] = []
            for idx, txt in enumerate(txts):
                sc = float(scores[idx]) if idx < len(scores) else 1.0
                if sc < float(min_conf):
                    continue
                lines.append(f"{txt}  ({sc:.0%})")
                poly = []
                if idx < len(boxes) and boxes[idx] is not None:
                    pts = [(float(p[0]), float(p[1])) for p in boxes[idx]]
                    draw.polygon(pts, outline="#9ece6a")
                    poly = [[round(x, 1), round(y, 1)] for x, y in pts]
                items.append({"text": str(txt), "confidence": round(sc, 4), "polygon": poly})

            text = "\n".join(lines)
            p_json = _save_text(json.dumps(items, indent=2, ensure_ascii=False), "rapidocr", "rapidocr", out_dir, ext="json")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Extracted {len(items)} text blocks in {elapsed * 1000:.0f} ms -> {p_json.name}")
            return vis, text, str(p_json), f"**✓ {len(items)} blocks extracted in {elapsed * 1000:.0f} ms**", logger.text()
        except Exception as exc:
            logger.error(f"RapidOCR failed: {exc}", exc)
            return None, "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · RapidOCR Ultra-Fast ONNX Studio") as demo:
        render_studio_header(
            "RapidOCR Ultra-Fast ONNX PP-OCRv4 Studio",
            "Millisecond offline text extraction powered by ONNX Runtime — zero PyTorch required, runs blazingly fast on CPU.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["CPU Millisecond Speed", "PP-OCRv4 ONNX"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Upload Scan / Receipt / Screenshot", height=340)
                with gr.Row():
                    cls_cb = gr.Checkbox(value=True, label="Auto-Detect Rotated Text (Angle Classifier)")
                    conf_sl = gr.Slider(0.0, 0.95, value=0.40, step=0.05, label="Min Confidence")
                btn = gr.Button("⚡ Extract Text Instantly", variant="primary", size="lg")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download JSON")
            with gr.Column(scale=6):
                img_out = gr.Image(type="pil", label="Detected Text Regions", height=320)
                txt_out = gr.Textbox(label="Recognized Text & Confidence", lines=14)
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_rapid, [img_in, cls_cb, conf_sl], [img_out, txt_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# 10. Microsoft TrOCR Handwriting & Printed Line/Page Studio
# ═══════════════════════════════════════════════════════════════════════════════

_TROCR_MODELS = {
    "TrOCR Base Handwritten (Fast · Recommended)": "microsoft/trocr-base-handwritten",
    "TrOCR Large Handwritten (Highest Accuracy)": "microsoft/trocr-large-handwritten",
    "TrOCR Base Printed (Scanned Books/Docs)": "microsoft/trocr-base-printed",
    "TrOCR Large Printed (Dense Print)": "microsoft/trocr-large-printed",
}


def _segment_text_lines_cv2(pil_img: Any, min_line_h: int = 12) -> list[tuple[int, int, int, int]]:
    """Split a multi-line handwritten or printed page into line bounding boxes using horizontal ink projection."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12)
    # Connect characters horizontally into continuous text lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 25), 3))
    dilated = cv2.dilate(bw, kernel, iterations=1)
    row_sum = dilated.sum(axis=1)
    thresh = max(255.0 * 6, float(row_sum.max()) * 0.04)

    boxes: list[tuple[int, int, int, int]] = []
    in_line = False
    y0 = 0
    for y in range(h):
        if row_sum[y] > thresh and not in_line:
            in_line = True
            y0 = y
        elif (row_sum[y] <= thresh or y == h - 1) and in_line:
            y1 = y if row_sum[y] <= thresh else h
            in_line = False
            if (y1 - y0) >= min_line_h:
                band = dilated[y0:y1, :]
                cols = np.where(band.sum(axis=0) > 0)[0]
                if len(cols) > 0:
                    pad_y = max(4, (y1 - y0) // 6)
                    pad_x = max(8, w // 80)
                    boxes.append((max(0, int(cols[0]) - pad_x), max(0, y0 - pad_y), min(w, int(cols[-1]) + pad_x), min(h, y1 + pad_y)))
    return boxes or [(0, 0, w, h)]


def _launch_trocr_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch
    from PIL import ImageDraw
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    logger = StudioLogger("Microsoft TrOCR Handwriting Studio")
    logger.install_stdio_tee()
    device, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, tuple[Any, Any]] = {}

    def run_trocr(img, model_label: str, mode: str, num_beams: int, max_tokens: int, progress=gr.Progress(track_tqdm=False)):
        if img is None:
            return None, "", None, "Upload a handwritten note or cropped line image first.", logger.text()
        try:
            t0 = time.perf_counter()
            model_id = _TROCR_MODELS[model_label]
            if model_id not in cache:
                cache.clear()
                logger.step(f"Loading {model_id} on {device.upper()}...")
                proc = TrOCRProcessor.from_pretrained(model_id)
                mdl = VisionEncoderDecoderModel.from_pretrained(model_id).to(device)
                mdl.eval()
                cache[model_id] = (proc, mdl)
                logger.ok(f"Loaded {model_id}")
            proc, mdl = cache[model_id]
            rgb = img.convert("RGB")
            boxes = [(0, 0, rgb.width, rgb.height)] if mode == "Single Cropped Text Line" else _segment_text_lines_cv2(rgb)
            logger.step(f"Transcribing {len(boxes)} detected line(s) with {model_id.split('/')[-1]} (beams={num_beams})...")

            vis = rgb.copy()
            draw = ImageDraw.Draw(vis)
            lines: list[str] = []
            for idx, (x0, y0, x1, y1) in enumerate(boxes, start=1):
                crop = rgb.crop((x0, y0, x1, y1))
                pixel_values = proc(images=crop, return_tensors="pt").pixel_values.to(device)
                with torch.inference_mode():
                    gen_ids = mdl.generate(pixel_values, num_beams=int(num_beams), max_new_tokens=int(max_tokens))
                line_txt = proc.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
                lines.append(line_txt)
                draw.rectangle([x0, y0, x1, y1], outline="#7aa2f7", width=2)
                draw.text((x0 + 4, max(0, y0 - 14)), f"L{idx}", fill="#e0af68")
                progress(idx / max(1, len(boxes)), desc=f"Line {idx}/{len(boxes)}: {line_txt[:40]}")

            full_text = "\n".join(lines)
            out_file = _save_text(full_text, "trocr", "trocr", out_dir, ext="txt")
            elapsed = time.perf_counter() - t0
            logger.ok(f"Transcribed {len(lines)} line(s) in {elapsed:.2f}s -> {out_file.name}")
            return vis, full_text, str(out_file), f"**✓ Transcribed {len(lines)} line(s) in {elapsed:.2f}s**", logger.text()
        except Exception as exc:
            logger.error(f"TrOCR failed: {exc}", exc)
            return None, "", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Microsoft TrOCR Handwriting Studio") as demo:
        render_studio_header(
            "Microsoft TrOCR — Neural Handwriting & Printed Transcription Studio",
            "Transformer OCR specialized for cursive and handwritten notes, notebooks, letters, and archival scans — with automatic multi-line page segmentation.",
            badge,
            is_cuda,
            out_dir,
            extra_badges=["Auto Multi-Line Splitter", "4 Official Checkpoints"],
        )
        with gr.Row():
            with gr.Column(scale=5):
                img_in = gr.Image(type="pil", label="Upload Handwritten Note / Line Scan", height=320)
                mdl_dd = gr.Dropdown(list(_TROCR_MODELS.keys()), value=list(_TROCR_MODELS.keys())[0], label="TrOCR Model")
                mode_rd = gr.Radio(["Auto-Segment Multi-Line Page", "Single Cropped Text Line"], value="Auto-Segment Multi-Line Page", label="Segmentation Mode")
                with gr.Row():
                    beam_sl = gr.Slider(1, 8, value=4, step=1, label="Beam Search Width")
                    tok_sl = gr.Slider(32, 256, value=96, step=16, label="Max Tokens / Line")
                btn = gr.Button("✍ Transcribe Handwriting", variant="primary", size="lg")
                status_md = gr.Markdown("")
                file_out = gr.File(label="Download Transcript (.txt)")
            with gr.Column(scale=6):
                img_out = gr.Image(type="pil", label="Segmented Text Lines", height=320)
                txt_out = gr.Textbox(label="Transcribed Text", lines=14)
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_trocr, [img_in, mdl_dd, mode_rd, beam_sl, tok_sl], [img_out, txt_out, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


# ═══════════════════════════════════════════════════════════════════════════════
# CLI Fallback
# ═══════════════════════════════════════════════════════════════════════════════

def _save_md_cli(text: str, input_path: str, prefix: str, output_dir: str) -> Path:
    out_file = _save_text(text, input_path, prefix, Path(output_dir), ext="md")
    preview = text[:1600] + ("\n... (truncated preview — see full saved file)" if len(text) > 1600 else "")
    print("\n" + preview + "\n", flush=True)
    print(f"Saved Markdown ({len(text):,} chars) -> {out_file}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_file}", flush=True)
    return out_file


def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Document & OCR Studios Runner")
    p.add_argument(
        "--task",
        required=True,
        choices=[
            "docling",
            "marker",
            "surya",
            "paddleocr",
            "markitdown",
            "pix2text",
            "smoldocling",
            "easyocr",
            "rapidocr",
            "trocr",
        ],
    )
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7882)
    p.add_argument("--device", default="auto")
    p.add_argument("--input", default="")
    p.add_argument("--lang", default="en")
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()

    if args.webui:
        webui_dispatch = {
            "docling": _launch_docling_webui,
            "marker": _launch_marker_webui,
            "surya": _launch_surya_webui,
            "paddleocr": _launch_paddle_webui,
            "markitdown": _launch_markitdown_webui,
            "pix2text": _launch_pix2text_webui,
            "smoldocling": _launch_smoldocling_webui,
            "easyocr": _launch_easyocr_webui,
            "rapidocr": _launch_rapidocr_webui,
            "trocr": _launch_trocr_webui,
        }
        raise SystemExit(webui_dispatch[args.task](args))

    if not args.input:
        raise SystemExit("--input is required in CLI mode (or pass --webui to launch Studio).")

    if args.task == "docling":
        from docling.document_converter import DocumentConverter

        _save_md_cli(DocumentConverter().convert(args.input).document.export_to_markdown(), args.input, "docling", args.output_dir)
    elif args.task == "marker":
        from marker.converters.pdf import PdfConverter
        from marker.models import create_model_dict
        from marker.output import text_from_rendered

        text, _, _ = text_from_rendered(PdfConverter(artifact_dict=create_model_dict())(args.input))
        _save_md_cli(text, args.input, "marker", args.output_dir)
    elif args.task == "surya":
        from PIL import Image
        from surya.detection import DetectionPredictor
        from surya.recognition import RecognitionPredictor

        preds = RecognitionPredictor()([Image.open(args.input).convert("RGB")], det_predictor=DetectionPredictor())
        _save_md_cli("\n".join(line.text for page in preds for line in getattr(page, "text_lines", [])), args.input, "surya-ocr", args.output_dir)
    elif args.task == "paddleocr":
        from paddleocr import PaddleOCR

        result = PaddleOCR(use_angle_cls=True, lang=args.lang or "en").ocr(args.input)
        lines: list[str] = []
        for block in result or []:
            if isinstance(block, dict) and "rec_texts" in block:
                lines.extend(str(t) for t in block["rec_texts"])
            elif isinstance(block, list):
                lines.extend(str(item[1][0]) for item in block if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], (list, tuple)))
        _save_md_cli("\n".join(lines), args.input, "paddleocr", args.output_dir)
    elif args.task == "markitdown":
        from markitdown import MarkItDown

        _save_md_cli(MarkItDown().convert(args.input).text_content or "", args.input, "markitdown", args.output_dir)
    elif args.task == "rapidocr":
        try:
            from rapidocr import RapidOCR  # type: ignore[import-not-found]
        except ImportError:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

        res = RapidOCR()(args.input)
        txts = list(res.txts) if hasattr(res, "txts") and res.txts else [str(r[1]) for r in (res[0] or [])] if isinstance(res, tuple) and res else []
        _save_md_cli("\n".join(txts), args.input, "rapidocr", args.output_dir)


if __name__ == "__main__":
    main()
