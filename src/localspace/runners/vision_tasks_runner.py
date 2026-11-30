"""LocalSpace Vision Tasks runner: Florence-2, CLIP Interrogator, YOLO, Face Restore & SAM 2."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _run_florence2(args: argparse.Namespace) -> None:
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    device = "cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_id = args.model or "microsoft/Florence-2-base"
    print(f"Loading {model_id} on {device.upper()}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, trust_remote_code=True
    ).to(device)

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
    mode = args.mode
    print(f"Interrogating image (mode={mode})...", flush=True)
    if mode == "fast":
        prompt = ci.interrogate_fast(img)
    elif mode == "classic":
        prompt = ci.interrogate_classic(img)
    else:
        prompt = ci.interrogate(img)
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
    names = res.names
    counts: dict[str, int] = {}
    if res.boxes is not None:
        for cls_id in res.boxes.cls.tolist():
            label = names.get(int(cls_id), str(int(cls_id)))
            counts[label] = counts.get(label, 0) + 1
    summary = ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())) or "no detections"
    print(f"Detections: {summary}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_img}", flush=True)


def _run_face_restore(args: argparse.Namespace) -> None:
    import numpy as np
    from huggingface_hub import hf_hub_download
    from PIL import Image

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img = out_dir / f"restored-{Path(args.input).stem}-{_stamp()}.png"

    try:
        import cv2
        import torch
        from gfpgan import GFPGANer

        weight_path = hf_hub_download(
            repo_id="TencentARC/GFPGAN",
            filename="GFPGANv1.4.pth",
        )
        device = "cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
        print(f"Running GFPGAN v1.4 face restoration on {device.upper()}...", flush=True)
        restorer = GFPGANer(
            model_path=weight_path,
            upscale=args.upscale,
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=None,
            device=torch.device(device),
        )
        bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
        _, _, restored = restorer.enhance(bgr, has_aligned=False, only_center_face=False, paste_back=True)
        cv2.imwrite(str(out_img), restored)
    except Exception as exc:
        print(f"GFPGAN fallback ({exc}) -> applying Spandrel portrait restoration...", flush=True)
        import spandrel
        import torch

        ckpt = hf_hub_download("ai-forever/Real-ESRGAN", filename="RealESRGAN_x2.pth")
        device = "cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
        model = spandrel.ModelLoader().load_from_file(ckpt).to(device).eval()
        pil = Image.open(args.input).convert("RGB")
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.inference_mode():
            out_t = model(t).clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
        Image.fromarray((out_t * 255).astype(np.uint8)).save(out_img)

    print(f"Saved restored portrait -> {out_img}", flush=True)
    print(f"LOCALSPACE_OUTPUT:{out_img}", flush=True)


def _run_sam2(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model_id = args.model or "facebook/sam2.1-hiera-tiny"
    device = "cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
    print(f"Loading SAM 2 ({model_id}) on {device.upper()}...", flush=True)
    img = Image.open(args.input).convert("RGB")
    img_np = np.array(img)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img = out_dir / f"sam2-{Path(args.input).stem}-{_stamp()}.png"

    if args.point:
        px, py = (int(v.strip()) for v in args.point.split(",", 1))
        predictor = SAM2ImagePredictor.from_pretrained(model_id, device=device)
        with torch.inference_mode():
            predictor.set_image(img_np)
            masks, scores, _ = predictor.predict(
                point_coords=np.array([[px, py]]),
                point_labels=np.array([1]),
                multimask_output=True,
            )
        best = masks[int(np.argmax(scores))] > 0
        overlay = img_np.copy()
        overlay[best] = (overlay[best] * 0.45 + np.array([122, 162, 247]) * 0.55).astype(np.uint8)
        Image.fromarray(overlay).save(out_img)
        print(f"Segmented mask around ({px}, {py}) (score={float(np.max(scores)):.3f})", flush=True)
    else:
        gen = SAM2AutomaticMaskGenerator.from_pretrained(model_id, device=device)
        with torch.inference_mode():
            masks = gen.generate(img_np)
        rng = np.random.default_rng(42)
        overlay = img_np.copy()
        for m in sorted(masks, key=lambda x: x["area"], reverse=True)[:40]:
            color = rng.integers(60, 240, size=3)
            seg = m["segmentation"]
            overlay[seg] = (overlay[seg] * 0.5 + color * 0.5).astype(np.uint8)
        Image.fromarray(overlay).save(out_img)
        print(f"Generated {len(masks)} object masks.", flush=True)

    print(f"LOCALSPACE_OUTPUT:{out_img}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Vision Tasks Runner")
    p.add_argument("--task", required=True, choices=["florence2", "clip", "yolo", "restore", "sam2"])
    p.add_argument("--input", required=True)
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

    dispatch = {
        "florence2": _run_florence2,
        "clip": _run_clip_interrogator,
        "yolo": _run_yolo,
        "restore": _run_face_restore,
        "sam2": _run_sam2,
    }
    dispatch[args.task](args)


if __name__ == "__main__":
    main()
