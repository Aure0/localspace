#!/usr/bin/env python3
"""LocalSpace AI Agent & Coding Studios: SmolAgents, Browser-Use, Open Interpreter & Aider AI Coder."""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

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


def _save_report(content: str, prefix: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{prefix}-{_stamp()}.md"
    out_file.write_text(content, encoding="utf-8")
    return out_file


def _launch_smolagents_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from smolagents import CodeAgent, DuckDuckGoSearchTool, OpenAIServerModel

    logger = StudioLogger("SmolAgents Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("cpu")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_agent(prompt: str, api_base: str, model_id: str, api_key: str, max_steps: int, web_search: bool):
        if not prompt.strip():
            return "", None, "Enter a task for the agent.", logger.text()
        try:
            t0 = time.perf_counter()
            logger.step(f"Launching SmolAgents CodeAgent against {api_base} ({model_id}, max_steps={max_steps})...")
            model = OpenAIServerModel(model_id=model_id.strip(), api_base=api_base.strip(), api_key=api_key.strip() or "localspace")
            tools = [DuckDuckGoSearchTool()] if web_search else []
            agent = CodeAgent(tools=tools, model=model, max_steps=int(max_steps))
            result = str(agent.run(prompt.strip()))
            report = f"# Task\n\n{prompt.strip()}\n\n# SmolAgents Result\n\n{result}\n"
            out_file = _save_report(report, "smolagents", out_dir)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Completed in {elapsed:.1f}s -> {out_file.name}")
            return result, str(out_file), f"**✓ Finished in {elapsed:.1f}s** (`{out_file.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"SmolAgents failed: {exc}", exc)
            return f"Error: {exc}", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · HuggingFace SmolAgents Studio") as demo:
        render_studio_header(
            "HuggingFace SmolAgents Local CodeAgent Studio",
            "Run autonomous Python-executing & web-searching AI agents backed by your local llama.cpp / OpenAI-compatible server.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                prompt_tb = gr.Textbox(
                    label="Agent Task / Goal",
                    lines=5,
                    value="Calculate the first 15 Fibonacci numbers in Python and summarize their ratios.",
                )
                api_tb = gr.Textbox(label="OpenAI-Compatible API Base URL", value=args.api_base)
                with gr.Row():
                    mdl_tb = gr.Textbox(label="Model ID", value=args.model)
                    key_tb = gr.Textbox(label="API Key", value=args.api_key, type="password")
                with gr.Row():
                    steps_sl = gr.Slider(1, 20, value=8, step=1, label="Max Agent Steps")
                    web_cb = gr.Checkbox(value=True, label="Enable DuckDuckGo Web Search")
                btn = gr.Button("❖ Run SmolAgent", variant="primary", size="lg")
            with gr.Column(scale=6):
                status_md = gr.Markdown("")
                res_md = gr.Markdown(label="Agent Output")
                file_out = gr.File(label="Download Markdown Report")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_agent, [prompt_tb, api_tb, mdl_tb, key_tb, steps_sl, web_cb], [res_md, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


def _launch_browser_use_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from browser_use import Agent
    from browser_use.llm import ChatOpenAI

    logger = StudioLogger("Browser-Use Agent Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("cpu")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_browser(prompt: str, api_base: str, model_id: str, api_key: str, max_steps: int):
        if not prompt.strip():
            return "", None, "Enter a browser automation task.", logger.text()
        try:
            t0 = time.perf_counter()
            logger.step(f"Starting Browser-Use autonomous agent via {api_base} ({model_id})...")

            async def _go() -> str:
                llm = ChatOpenAI(model=model_id.strip(), base_url=api_base.strip(), api_key=api_key.strip() or "localspace")
                agent = Agent(task=prompt.strip(), llm=llm)
                history = await agent.run(max_steps=int(max_steps))
                return str(history.final_result() or history)

            result = asyncio.run(_go())
            report = f"# Browser Task\n\n{prompt.strip()}\n\n# Result\n\n{result}\n"
            out_file = _save_report(report, "browser-use", out_dir)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Completed in {elapsed:.1f}s -> {out_file.name}")
            return result, str(out_file), f"**✓ Completed in {elapsed:.1f}s** (`{out_file.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"Browser-Use failed: {exc}", exc)
            return f"Error: {exc}", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Browser-Use Autonomous Agent Studio") as demo:
        render_studio_header(
            "Browser-Use Autonomous Web Agent Studio",
            "Let a local vision/chat LLM navigate real websites, extract structured data, and complete browser tasks.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                prompt_tb = gr.Textbox(
                    label="Web Automation Task",
                    lines=5,
                    value="Open https://huggingface.co/spaces and list the top 5 trending Spaces today.",
                )
                api_tb = gr.Textbox(label="OpenAI-Compatible API Base URL", value=args.api_base)
                with gr.Row():
                    mdl_tb = gr.Textbox(label="Model ID", value=args.model)
                    key_tb = gr.Textbox(label="API Key", value=args.api_key, type="password")
                steps_sl = gr.Slider(1, 25, value=10, step=1, label="Max Browser Steps")
                btn = gr.Button("❖ Run Browser Agent", variant="primary", size="lg")
            with gr.Column(scale=6):
                status_md = gr.Markdown("")
                res_md = gr.Markdown("")
                file_out = gr.File(label="Download Report")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_browser, [prompt_tb, api_tb, mdl_tb, key_tb, steps_sl], [res_md, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


def _launch_open_interpreter_webui(args: argparse.Namespace) -> int:
    import gradio as gr
    from interpreter import interpreter

    logger = StudioLogger("Open Interpreter Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("cpu")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_oi(prompt: str, api_base: str, model_id: str, api_key: str, auto_run: bool, offline: bool):
        if not prompt.strip():
            return "", None, "Enter an instruction.", logger.text()
        try:
            t0 = time.perf_counter()
            logger.step(f"Running Open Interpreter via {api_base} ({model_id}, auto_run={auto_run})...")
            interpreter.offline = bool(offline)
            interpreter.auto_run = bool(auto_run)
            interpreter.llm.model = f"openai/{model_id.strip()}"
            interpreter.llm.api_base = api_base.strip()
            interpreter.llm.api_key = api_key.strip() or "localspace"
            messages = interpreter.chat(prompt.strip(), display=False, stream=False)
            lines = [f"**{m.get('role', 'assistant')}**: {m.get('content', '')}" for m in (messages or []) if m.get("content")]
            body = "\n\n".join(lines) or "(No text output)"
            out_file = _save_report(f"# Task\n\n{prompt.strip()}\n\n{body}\n", "open-interpreter", out_dir)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Finished in {elapsed:.1f}s -> {out_file.name}")
            return body, str(out_file), f"**✓ Completed in {elapsed:.1f}s** (`{out_file.name}`)", logger.text()
        except Exception as exc:
            logger.error(f"Open Interpreter failed: {exc}", exc)
            return f"Error: {exc}", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Open Interpreter Studio") as demo:
        render_studio_header(
            "Open Interpreter Local Code Execution Studio",
            "Run natural-language Python, shell, and data analysis tasks locally via your local LLM server.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                prompt_tb = gr.Textbox(
                    label="Instruction",
                    lines=5,
                    value="Inspect the current working directory and summarize the files found.",
                )
                api_tb = gr.Textbox(label="OpenAI-Compatible API Base URL", value=args.api_base)
                with gr.Row():
                    mdl_tb = gr.Textbox(label="Model ID", value=args.model)
                    key_tb = gr.Textbox(label="API Key", value=args.api_key, type="password")
                with gr.Row():
                    auto_cb = gr.Checkbox(value=True, label="Auto-Execute Generated Code")
                    off_cb = gr.Checkbox(value=True, label="Strict Offline Mode")
                btn = gr.Button("❖ Run Open Interpreter", variant="primary", size="lg")
            with gr.Column(scale=6):
                status_md = gr.Markdown("")
                res_md = gr.Markdown("")
                file_out = gr.File(label="Download Transcript")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_oi, [prompt_tb, api_tb, mdl_tb, key_tb, auto_cb, off_cb], [res_md, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


def _launch_aider_webui(args: argparse.Namespace) -> int:
    import gradio as gr

    logger = StudioLogger("Aider AI Coder Studio")
    logger.install_stdio_tee()
    _, badge, is_cuda = detect_runtime_info("cpu")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_aider(instruction: str, project_dir: str, files_csv: str, api_base: str, model_spec: str, api_key: str, edit_format: str, auto_commits: bool):
        if not instruction.strip():
            return "", None, "Enter a coding instruction.", logger.text()
        try:
            t0 = time.perf_counter()
            work_dir = Path(project_dir.strip()).expanduser().resolve() if project_dir.strip() else out_dir
            work_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                "-m",
                "aider",
                "--yes-always",
                "--no-pretty",
                "--model",
                model_spec.strip(),
                "--edit-format",
                edit_format,
                "--message",
                instruction.strip(),
            ]
            if not auto_commits:
                cmd.append("--no-auto-commits")
            for f in [x.strip() for x in files_csv.split(",") if x.strip()]:
                cmd.extend(["--file", f])

            env = os.environ.copy()
            env["OPENAI_API_BASE"] = api_base.strip()
            env["OPENAI_API_KEY"] = api_key.strip() or "localspace"
            logger.step(f"Running Aider in {work_dir} ({model_spec}, format={edit_format})...")
            proc = subprocess.Popen(
                cmd,
                cwd=str(work_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert proc.stdout is not None
            collected: list[str] = []
            for line in proc.stdout:
                clean = line.rstrip("\r\n")
                collected.append(clean)
                if clean:
                    logger.log(f"  {clean}")
            rc = proc.wait()
            output_txt = "\n".join(collected)
            out_file = _save_report(f"# Aider Session\n\n```\n{output_txt}\n```\n", "aider", out_dir)
            elapsed = time.perf_counter() - t0
            logger.ok(f"Aider exited (code {rc}) in {elapsed:.1f}s")
            return output_txt, str(out_file), f"**{'✓' if rc == 0 else '!'} Finished (exit {rc}) in {elapsed:.1f}s**", logger.text()
        except Exception as exc:
            logger.error(f"Aider failed: {exc}", exc)
            return f"Error: {exc}", None, f"**✖ Error:** `{exc}`", logger.text()

    with make_blocks("LocalSpace · Aider AI Coder Studio") as demo:
        render_studio_header(
            "Aider AI Pair-Programming Studio",
            "Run local AI code edits, multi-file refactors, and reviews against any project folder using your local LLM server.",
            badge,
            is_cuda,
            out_dir,
        )
        with gr.Row():
            with gr.Column(scale=5):
                instr_tb = gr.Textbox(
                    label="Coding Instruction / Refactor Request",
                    lines=5,
                    value="Review the target files and suggest concrete performance and readability improvements.",
                )
                proj_tb = gr.Textbox(label="Project / Git Repository Folder", value=str(out_dir))
                files_tb = gr.Textbox(label="Target Files (comma-separated, optional)", placeholder="src/main.py, src/utils.py")
                api_tb = gr.Textbox(label="OpenAI-Compatible API Base URL", value=args.api_base)
                with gr.Row():
                    mdl_tb = gr.Textbox(label="Model Spec", value=args.model or "openai/local-model")
                    key_tb = gr.Textbox(label="API Key", value=args.api_key, type="password")
                with gr.Row():
                    fmt_dd = gr.Dropdown(["diff", "whole", "udiff"], value="diff", label="Edit Format")
                    com_cb = gr.Checkbox(value=False, label="Auto Git Commit")
                btn = gr.Button("▸ Run Aider Task", variant="primary", size="lg")
            with gr.Column(scale=6):
                status_md = gr.Markdown("")
                out_tb = gr.Textbox(label="Aider Output & Diffs", lines=18)
                file_out = gr.File(label="Download Session Log")
        log_box = render_live_log_panel(logger, out_dir)
        btn.click(run_aider, [instr_tb, proj_tb, files_tb, api_tb, mdl_tb, key_tb, fmt_dd, com_cb], [out_tb, file_out, status_md, log_box])
    return launch_studio(demo, args.host, args.port, logger, allowed_paths=[out_dir])


def main() -> None:
    p = argparse.ArgumentParser(description="LocalSpace Local AI Agents Studios Runner")
    p.add_argument("--task", required=True, choices=["smolagents", "browser_use", "open_interpreter", "aider"])
    p.add_argument("--webui", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7888)
    p.add_argument("--prompt", dest="task_prompt", default="")
    p.add_argument("--api-base", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", default="local-model")
    p.add_argument("--api-key", default="localspace")
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--web-search", action="store_true")
    p.add_argument("--auto-run", action="store_true")
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()

    if args.webui:
        webui_dispatch = {
            "smolagents": _launch_smolagents_webui,
            "browser_use": _launch_browser_use_webui,
            "open_interpreter": _launch_open_interpreter_webui,
            "aider": _launch_aider_webui,
        }
        raise SystemExit(webui_dispatch[args.task](args))

    if not args.task_prompt:
        raise SystemExit("--prompt is required in CLI mode (or pass --webui to launch Studio).")
    out_dir = Path(args.output_dir)
    if args.task == "smolagents":
        from smolagents import CodeAgent, DuckDuckGoSearchTool, OpenAIServerModel

        model = OpenAIServerModel(model_id=args.model, api_base=args.api_base, api_key=args.api_key or "localspace")
        agent = CodeAgent(tools=[DuckDuckGoSearchTool()] if args.web_search else [], model=model, max_steps=args.max_steps)
        res = agent.run(args.task_prompt)
        print(res, flush=True)
        print(f"LOCALSPACE_OUTPUT:{_save_report(str(res), 'smolagents', out_dir)}", flush=True)
    elif args.task == "browser_use":
        from browser_use import Agent
        from browser_use.llm import ChatOpenAI

        async def _go() -> str:
            agent = Agent(task=args.task_prompt, llm=ChatOpenAI(model=args.model, base_url=args.api_base, api_key=args.api_key or "localspace"))
            h = await agent.run(max_steps=args.max_steps)
            return str(h.final_result() or h)

        res = asyncio.run(_go())
        print(res, flush=True)
        print(f"LOCALSPACE_OUTPUT:{_save_report(res, 'browser-use', out_dir)}", flush=True)
    elif args.task == "open_interpreter":
        from interpreter import interpreter

        interpreter.offline = True
        interpreter.auto_run = bool(args.auto_run)
        interpreter.llm.model = f"openai/{args.model}"
        interpreter.llm.api_base = args.api_base
        interpreter.llm.api_key = args.api_key or "localspace"
        msgs = interpreter.chat(args.task_prompt, display=True, stream=False)
        txt = "\n\n".join(str(m.get("content", "")) for m in (msgs or []) if m.get("content"))
        print(f"LOCALSPACE_OUTPUT:{_save_report(txt, 'open-interpreter', out_dir)}", flush=True)


if __name__ == "__main__":
    main()
