"""LocalSpace Document & OCR runner: IBM Docling, Marker PDF, Surya OCR, PaddleOCR & MarkItDown."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _save_md(text: str, input_path: str, prefix: str, output_dir: str) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(input_path).stem if input_path else prefix
    out_file = out_dir / f"{stem}-{prefix}-{_stamp()}.md"
    out_file.write_text(text, encoding="utf-8")
    preview = text[:1600] + ("\n... (truncated preview — see full saved file)" if len(text) > 1600 else "")
    print("\n" + preview + "\n", flush=True)
    print(f"Saved Markdown ({len(text):,} chars) -> {out_file}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_file}", flush=True)
    return out_file


def _run_docling(args: argparse.Namespace) -> None:
    from docling.document_converter import DocumentConverter

    print(f"Converting {args.input} with IBM Docling...", flush=True)
    converter = DocumentConverter()
    res = converter.convert(args.input)
    md = res.document.export_to_markdown()
    _save_md(md, args.input, "docling", args.output_dir)


def _run_marker(args: argparse.Namespace) -> None:
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from marker.output import text_from_rendered

    print(f"Converting {args.input} with Marker PDF...", flush=True)
    converter = PdfConverter(artifact_dict=create_model_dict())
    rendered = converter(args.input)
    text, _, _ = text_from_rendered(rendered)
    _save_md(text, args.input, "marker", args.output_dir)


def _run_surya(args: argparse.Namespace) -> None:
    from PIL import Image
    from surya.detection import DetectionPredictor
    from surya.recognition import RecognitionPredictor

    print(f"Running Surya OCR on {args.input}...", flush=True)
    img = Image.open(args.input).convert("RGB")
    det = DetectionPredictor()
    rec = RecognitionPredictor()
    preds = rec([img], det_predictor=det)
    lines = [line.text for page in preds for line in getattr(page, "text_lines", [])]
    text = "\n".join(lines)
    _save_md(text, args.input, "surya-ocr", args.output_dir)


def _run_paddleocr(args: argparse.Namespace) -> None:
    from paddleocr import PaddleOCR

    lang = args.lang or "en"
    print(f"Running PaddleOCR (lang={lang}) on {args.input}...", flush=True)
    ocr = PaddleOCR(use_angle_cls=True, lang=lang)
    result = ocr.ocr(args.input)
    lines: list[str] = []
    if result:
        for block in result:
            if isinstance(block, dict) and "rec_texts" in block:
                lines.extend(str(t) for t in block["rec_texts"])
            elif isinstance(block, list):
                lines.extend(
                    str(item[1][0])
                    for item in block
                    if isinstance(item, (list, tuple))
                    and len(item) >= 2
                    and isinstance(item[1], (list, tuple))
                )
    text = "\n".join(lines)
    _save_md(text, args.input, "paddleocr", args.output_dir)


def _run_markitdown(args: argparse.Namespace) -> None:
    from markitdown import MarkItDown

    print(f"Converting {args.input} with Microsoft MarkItDown...", flush=True)
    md = MarkItDown()
    res = md.convert(args.input)
    _save_md(res.text_content or "", args.input, "markitdown", args.output_dir)


def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Document & OCR Runner")
    p.add_argument(
        "--task",
        required=True,
        choices=["docling", "marker", "surya", "paddleocr", "markitdown"],
    )
    p.add_argument("--input", required=True)
    p.add_argument("--lang", default="en")
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()

    dispatch = {
        "docling": _run_docling,
        "marker": _run_marker,
        "surya": _run_surya,
        "paddleocr": _run_paddleocr,
        "markitdown": _run_markitdown,
    }
    dispatch[args.task](args)


if __name__ == "__main__":
    main()
