"""LocalSpace hybrid runner for HuggingFace Transformers local chat & text generation."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path


def _pick_device(device_arg: str) -> tuple[str, object]:
    import torch

    if device_arg == "cpu" or not torch.cuda.is_available():
        return "cpu", torch.float32
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return "cuda", dtype


def _load_model(model_id: str, device_arg: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, dtype = _pick_device(device_arg)
    print(f"Loading {model_id} on {device.upper()} ({dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        low_cpu_mem_usage=True,
    )
    if device == "cpu":
        model.to("cpu")
    return tok, model, device


def _generate_reply(tok, model, device: str, messages: list[dict[str, str]], max_tokens: int, temp: float) -> str:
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
            max_new_tokens=max_tokens,
            do_sample=temp > 0.0,
            temperature=max(temp, 0.01),
            top_p=0.9,
            pad_token_id=tok.eos_token_id,
        )
    gen = out[0][inputs["input_ids"].shape[-1] :]
    return tok.decode(gen, skip_special_tokens=True).strip()


def run_terminal(args: argparse.Namespace) -> None:
    tok, model, device = _load_model(args.model, args.device)
    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": args.prompt},
    ]
    print("Generating response...", flush=True)
    reply = _generate_reply(tok, model, device, messages, args.max_tokens, args.temperature)
    print("\n" + reply + "\n", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_file = out_dir / f"transformers-{stamp}.md"
    out_file.write_text(
        f"# Prompt\n\n{args.prompt}\n\n# Response ({args.model})\n\n{reply}\n",
        encoding="utf-8",
    )
    print(f"LOCALSPACE_OUTPUT:{out_file}", flush=True)


def run_webui(args: argparse.Namespace) -> None:
    import gradio as gr

    tok, model, device = _load_model(args.model, args.device)

    def respond(message: str, history: list) -> str:
        msgs = [{"role": "system", "content": args.system}]
        for turn in history or []:
            if isinstance(turn, dict):
                msgs.append({"role": turn.get("role", "user"), "content": str(turn.get("content", ""))})
            elif isinstance(turn, (list, tuple)) and len(turn) == 2:
                msgs.append({"role": "user", "content": str(turn[0])})
                if turn[1]:
                    msgs.append({"role": "assistant", "content": str(turn[1])})
        msgs.append({"role": "user", "content": message})
        return _generate_reply(tok, model, device, msgs, args.max_tokens, args.temperature)

    demo = gr.ChatInterface(
        fn=respond,
        title=f"LocalSpace · Transformers Studio ({args.model})",
        description="100% local HuggingFace Transformers chat.",
    )
    demo.launch(server_name=args.host, server_port=args.port, inbrowser=False)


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
        run_webui(args)
    else:
        run_terminal(args)


if __name__ == "__main__":
    main()
