"""Toothcomb video export.

    python -m videoexport prepare EXPORT VIDEO -o SCRIPT [--base-url URL]
    python -m videoexport render SCRIPT VIDEO -o OUT

prepare does the slow, LLM-backed work once (and caches it); render turns the script
into a video and can be re-run as often as you like at no cost.
"""
import argparse
import logging
import sys
from pathlib import Path

from config import Config
from videoexport.config import VideoConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m videoexport", description="Toothcomb video export.")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="align an analysis export to a video and write a script")
    prepare.add_argument("export", type=Path, help="analysis export from `make export`")
    prepare.add_argument("video", type=Path, help="the source video")
    prepare.add_argument("-o", "--output", type=Path, required=True, help="script file to write (YAML)")
    prepare.add_argument("--base-url", help="base URL of the Toothcomb instance hosting the analysis "
                                            "(overrides video.base_url)")

    render = commands.add_parser("render", help="render a script to a video")
    render.add_argument("script", type=Path, help="script file from prepare")
    render.add_argument("video", type=Path, help="the source video")
    render.add_argument("-o", "--output", type=Path, required=True, help="video file to write (MP4)")

    args = parser.parse_args(argv)
    config = Config()
    logging.basicConfig(level=config.get("log_level", "INFO"),
                        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")

    if args.command == "prepare":
        base_url = args.base_url or VideoConfig.from_config(config).base_url
        if not base_url:
            print("prepare needs the base URL of the Toothcomb instance hosting the analysis: "
                  "pass --base-url or set video.base_url", file=sys.stderr)
            return 2
        from videoexport.prepare import run_prepare
        report = run_prepare(args.export, args.video, args.output, config, base_url)
        print(f"\nWrote {args.output}\n{report.format()}")
    else:
        from videoexport.render import compose
        from videoexport.script import ScriptError
        try:
            warnings = compose.run_render(args.script, args.video, args.output, config)
        except ScriptError as e:
            print(f"{args.script} has mistakes, so nothing was rendered:\n{e}", file=sys.stderr)
            return 1
        print(f"\nWrote {args.output}")
        chapters = compose.youtube_chapters_path(args.output)
        if chapters.exists():
            print(f"Chapters to paste into a YouTube description: {chapters}")
        for warning in warnings:
            print(f"  {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
