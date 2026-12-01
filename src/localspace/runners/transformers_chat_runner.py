#!/usr/bin/env python3
"""LocalSpace HuggingFace Transformers Chat Studio (Full Gradio Chat with live model switcher, sampling controls & logs + CLI)."""

from __future__ import annotations

import argparse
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


def _pick_device(device_arg: str) -> tuple[str, object]:
    import torch

    if device_arg == "cpu" or not torch.cuda.is_available():
        return "cpu", torch.float32
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return "cuda", dtype


def _load_model(model_id: str, device_arg: str, logger: StudioLogger | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, dtype = _pick_device(device_arg)
    msg = f"Loading {model_id} on {device.upper()} ({dtype})..."
    if logger:
        logger.step(msg)
    else:
        print(msg, flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        low_cpu_mem_usage=True,
    )
    if device == "cpu":
        model.to("cpu")
    if logger:
        logger.ok(f"Loaded {model_id} ready for chat.")
    return tok, model, device


def _generate_reply(
    tok,
    model,
    device: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temp: float,
    top_p: float = 0.9,
    top_k: int = 50,
    rep_penalty: float = 1.05,
) -> str:
    import torch

    if hasattr(tok, "apply_chat_template"):
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
    inputs = tok(prompt, return_tensors="pt")
    if device == "cuda":
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=int(max_tokens),
            do_sample=float(temp) > 0.0,
            temperature=max(float(temp), 0.01),
            top_p=float(top_p),
            top_k=int(top_k),
            repetition_penalty=float(rep_penalty),
            pad_token_id=tok.eos_token_id,
        )
    gen = out[0][inputs["input_ids"].shape[-1] :]
    return tok.decode(gen, skip_special_tokens=True).strip()


def run_terminal(args: argparse.Namespace) -> None:
    tok, model, device = _load_model(args.model, args.device)
    messages = [{"role": "system", "content": args.system}, {"role": "user", "content": args.prompt}]
    reply = _generate_reply(tok, model, device, messages, args.max_tokens, args.temperature)
    print("\n" + reply + "\n", flush=True)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"transformers-{datetime.now().strftime('%Y%m%d-%H%M%S')}.md"
    out_file.write_text(f"# Prompt\n\n{args.prompt}\n\n# Response ({args.model})\n\n{reply}\n", encoding="utf-8")
    print(f"LOCALSPACE_OUTPUT:{out_file}", flush=True)


def run_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    import torch

    logger = StudioLogger("HF Transformers Chat Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info(args.device)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, tuple[Any, Any, str]] = {}

    def _get(model_id: str):
        if model_id not in cache:
            cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cache[model_id] = _load_model(model_id, args.device, logger=logger)
        return cache[model_id]

    def chat_send(message: str, history: list, model_id: str, system: str, max_tokens: int, temp: float, top_p: float, top_k: int, rep_pen: float):
        if not message.strip():
            return "", history, logger.text()
        try:
            t0 = time.perf_counter()
            tok, model, dev = _get(model_id.strip())
            msgs = [{"role": "system", "content": system.strip()}]
            for turn in history or []:
                if isinstance(turn, dict):
                    msgs.append({"role": str(turn.get("role", "user")), "content": str(turn.get("content", ""))})
                elif isinstance(turn, (list, tuple)) and len(turn) == 2:
                    msgs.append({"role": "user", "content": str(turn[0])})
                    if turn[1]:
                        msgs.append({"role": "assistant", "content": str(turn[1])})
            msgs.append({"role": "user", "content": message.strip()})
            logger.step(f"Generating reply ({model_id}, max_tokens={max_tokens}, temp={temp:.2f})...")
            reply = _generate_reply(tok, model, dev, msgs, max_tokens, temp, top_p, top_k, rep_pen)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Generated {len(reply)} chars in {elapsed:.1f}s")
            new_hist = [*(history or []), {"role": "user", "content": message.strip()}, {"role": "assistant", "content": reply}]
            return "", new_hist, logger.text()
        except Exception as exc:
            logger.error(f"Generation failed: {exc}", exc)
            new_hist = [*(history or []), {"role": "user", "content": message.strip()}, {"role": "assistant", "content": f"Error: {exc}"}]
            return "", new_hist, logger.text()

    with make_blocks("LocalSpace · HuggingFace Transformers Chat Studio") as demo:
        render_studio_header(
            "HuggingFace Transformers Local Chat Studio",
            "Run any HuggingFace CausalLM directly with custom system prompts, live model switching, and full sampling parameters.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=4):
                model_dd = gr.Dropdown(
                    [
                        "Qwen/Qwen2.5-0.5B-Instruct",
                        "Qwen/Qwen2.5-1.5B-Instruct",
                        "Qwen/Qwen2.5-3B-Instruct",
                        "Qwen/Qwen2.5-7B-Instruct",
                        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
                        "microsoft/Phi-3.5-mini-instruct",
                    ],
                    value=args.model,
                    allow_custom_value=True,
                    label="HuggingFace Model ID (Select or paste any repo)",
                )
                sys_tb = gr.Textbox(label="System Prompt", lines=3, value=args.system)
                max_sl = gr.Slider(64, 4096, value=args.max_tokens, step=64, label="Max New Tokens")
                temp_sl = gr.Slider(0.0, 1.5, value=args.temperature, step=0.05, label="Temperature (0 = Greedy)")
                with gr.Row():
                    topp_sl = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-P")
                    topk_sl = gr.Slider(0, 100, value=50, step=5, label="Top-K")
                rep_sl = gr.Slider(1.0, 1.5, value=1.05, step=0.05, label="Repetition Penalty")
                btn_clr = gr.Button("✕ Clear Conversation")
            with gr.Column(scale=7):
                try:
                    chatbot = gr.Chatbot(label="Local Chat", height=420, type="messages")
                except TypeError:
                    chatbot = gr.Chatbot(label="Local Chat", height=420)
                with gr.Row():
                    msg_tb = gr.Textbox(placeholder="Ask anything locally... (Press Enter to send)", show_label=False, scale=5)
                    btn_send = gr.Button("▶ Send", variant="primary", scale=1)
        log_box = render_live_log_panel(logger, out_dir)
        inputs = [msg_tb, chatbot, model_dd, sys_tb, max_sl, temp_sl, topp_sl, topk_sl, rep_sl]
        msg_tb.submit(chat_send, inputs, [msg_tb, chatbot, log_box])
        btn_send.click(chat_send, inputs, [msg_tb, chatbot, log_box])
        btn_clr.click(lambda: [], outputs=[chatbot])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace HuggingFace Transformers Runner")
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7862)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--prompt", default="Explain how neural networks learn in 4 clear bullet points.")
    p.add_argument("--system", default="You are a concise, helpful local AI assistant.")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()
    if args.webui:
        raise SystemExit(run_webui(args))
    run_terminal(args)


if __name__ == "__main__":
    main()
