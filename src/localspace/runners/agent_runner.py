"""LocalSpace AI Agents runner: HuggingFace SmolAgents, Browser-Use & Open Interpreter."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
from pathlib import Path


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _save_report(content: str, prefix: str, output_dir: str) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{prefix}-{_stamp()}.md"
    out_file.write_text(content, encoding="utf-8")
    print(f"LOCALSPACE_OUTPUT:{out_file}", flush=True)
    return out_file


def _run_smolagents(args: argparse.Namespace) -> None:
    from smolagents import CodeAgent, DuckDuckGoSearchTool, OpenAIServerModel

    print(f"Starting HuggingFace SmolAgent against {args.api_base} ({args.model})...", flush=True)
    model = OpenAIServerModel(
        model_id=args.model,
        api_base=args.api_base,
        api_key=args.api_key or "localspace",
    )
    tools = [DuckDuckGoSearchTool()] if args.web_search else []
    agent = CodeAgent(tools=tools, model=model, max_steps=args.max_steps)
    result = agent.run(args.task_prompt)
    text = f"# Task\n\n{args.task_prompt}\n\n# SmolAgent Result\n\n{result}\n"
    print("\n" + str(result) + "\n", flush=True)
    _save_report(text, "smolagents", args.output_dir)


def _run_browser_use(args: argparse.Namespace) -> None:
    from browser_use import Agent
    from browser_use.llm import ChatOpenAI

    print(f"Launching Browser-Use agent via {args.api_base} ({args.model})...", flush=True)

    async def _go() -> str:
        llm = ChatOpenAI(
            model=args.model,
            base_url=args.api_base,
            api_key=args.api_key or "localspace",
        )
        agent = Agent(task=args.task_prompt, llm=llm)
        history = await agent.run(max_steps=args.max_steps)
        return str(history.final_result() or history)

    result = asyncio.run(_go())
    text = f"# Browser Task\n\n{args.task_prompt}\n\n# Result\n\n{result}\n"
    print("\n" + result + "\n", flush=True)
    _save_report(text, "browser-use", args.output_dir)


def _run_open_interpreter(args: argparse.Namespace) -> None:
    from interpreter import interpreter

    print(f"Running Open Interpreter via {args.api_base} ({args.model})...", flush=True)
    interpreter.offline = True
    interpreter.auto_run = bool(args.auto_run)
    interpreter.llm.model = f"openai/{args.model}"
    interpreter.llm.api_base = args.api_base
    interpreter.llm.api_key = args.api_key or "localspace"
    messages = interpreter.chat(args.task_prompt, display=True, stream=False)
    lines = [f"**{m.get('role', 'assistant')}**: {m.get('content', '')}" for m in (messages or []) if m.get("content")]
    text = f"# Task\n\n{args.task_prompt}\n\n" + "\n\n".join(lines) + "\n"
    _save_report(text, "open-interpreter", args.output_dir)


def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Local AI Agents Runner")
    p.add_argument("--task", required=True, choices=["smolagents", "browser_use", "open_interpreter"])
    p.add_argument("--prompt", dest="task_prompt", required=True)
    p.add_argument("--api-base", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", default="local-model")
    p.add_argument("--api-key", default="localspace")
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--web-search", action="store_true")
    p.add_argument("--auto-run", action="store_true")
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()

    dispatch = {
        "smolagents": _run_smolagents,
        "browser_use": _run_browser_use,
        "open_interpreter": _run_open_interpreter,
    }
    dispatch[args.task](args)


if __name__ == "__main__":
    main()
