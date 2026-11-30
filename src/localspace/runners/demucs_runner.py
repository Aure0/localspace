#!/usr/bin/env python3
"""LocalSpace runner for Demucs Audio Stem Separation."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="LocalSpace Demucs Stem Separator")
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", default="htdemucs")
    parser.add_argument("--two-stems", default="all")
    parser.add_argument("--format", default="wav", choices=["wav", "mp3", "flac"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    src = Path(args.input).expanduser().resolve()
    if not src.exists():
        print(f"ERROR: Audio file not found: {src}", file=sys.stderr)
        return 1

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "demucs.separate",
        "-n",
        args.model,
        "-d",
        args.device,
        "-o",
        str(out_dir),
    ]
    if args.two_stems and args.two_stems != "all":
        cmd.extend(["--two-stems", args.two_stems])
    if args.format == "mp3":
        cmd.append("--mp3")
    elif args.format == "flac":
        cmd.append("--flac")
    cmd.append(str(src))

    print(f"Running Demucs ({args.model}) on {args.device}...", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        return proc.returncode

    stem_dir = out_dir / args.model / src.stem
    if stem_dir.exists():
        print(f"\nSeparated stems saved to: {stem_dir}", flush=True)
        for f in sorted(stem_dir.iterdir()):
            print(f"  - {f.name}", flush=True)
            print(f"LOCALSPACE_OUTPUT:{f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
