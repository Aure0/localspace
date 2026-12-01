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
    p.add_argument("--task", required=True, choices=["docling", "marker", "surya", "paddleocr", "markitdown"])
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7882)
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


if __name__ == "__main__":
    main()
