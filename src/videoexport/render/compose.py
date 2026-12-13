"""render: draws every screen state, then has ffmpeg lay them over the scaled source video in a
single pass. Works from the script alone; no LLM calls, so it can be re-run freely."""
from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

from config import Config
from videoexport.config import VideoConfig
from videoexport.render.chapters import ffmetadata, video_chapters, youtube_chapters
from videoexport.render.layout import HEIGHT, VIDEO_BOX, WIDTH
from videoexport.render.snapshot import Snapshotter
from videoexport.render.states import ScreenState, Segment, Timeline, build_states
from videoexport.script import Script, load_script

log = logging.getLogger(__name__)

# Shown where the video would be when the source is audio only (the app's ink colour)
_PLACEHOLDER_COLOUR = "0x1a1a2e"


def has_video_stream(path: Path) -> bool:
    """True if the file has real video, not just audio (cover art embedded in an MP3 doesn't count)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                          "stream=codec_type:stream_disposition=attached_pic", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    streams = json.loads(out).get("streams", [])
    return any(not s.get("disposition", {}).get("attached_pic") for s in streams)


def write_concat_list(segments: list[Segment], pngs: dict[ScreenState, Path], path: Path) -> None:
    """An ffmpeg concat-demuxer list that holds each segment's image for its duration. ffmpeg
    ignores the last entry's duration unless the file is listed once more."""
    lines = ["ffconcat version 1.0"]
    for segment in segments:
        lines.append(f"file '{pngs[segment.state]}'")
        lines.append(f"duration {round(segment.end - segment.start, 6)}")
    lines.append(f"file '{pngs[segments[-1].state]}'")
    Path(path).write_text("\n".join(lines) + "\n")


def youtube_chapters_path(out: Path) -> Path:
    """Where render writes the chapter list for a YouTube description, beside the video."""
    out = Path(out)
    return out.with_name(f"{out.stem}-youtube-chapters.txt")


def build_ffmpeg_command(video: Path, concat_list: Path, out: Path, script: Script, timeline: Timeline,
                         config: VideoConfig, has_video: bool = True, chapters: Optional[Path] = None) -> list[str]:
    fps = config.fps
    main = script.video_end - script.video_start
    after = timeline.total_seconds - timeline.opening_seconds - timeline.main_seconds
    total = timeline.total_seconds

    left, top, width, height = VIDEO_BOX
    inputs = ["-ss", str(script.video_start), "-t", str(main), "-i", str(video)]
    if has_video:
        picture, overlay = "[0:v]", "[1:v]"
    else:
        inputs += ["-f", "lavfi", "-i", f"color=c={_PLACEHOLDER_COLOUR}:s={width}x{height}:r={fps}:d={main}"]
        picture, overlay = "[1:v]", "[2:v]"
    inputs += ["-f", "concat", "-safe", "0", "-i", str(concat_list)]
    chapter_args = []
    if chapters is not None:
        chapter_args = ["-map_chapters", str(inputs.count("-i"))]
        inputs += ["-f", "ffmetadata", "-i", str(chapters)]

    filters = ";".join([
        # the source video, scaled into the hole the overlay leaves for it
        f"{picture}scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps={fps},"
        f"tpad=start_duration={timeline.opening_seconds}:stop_duration={round(after, 6)}:color=black,"
        f"pad={WIDTH}:{HEIGHT}:{left}:{top}:color=black[bg]",
        f"{overlay}fps={fps},format=rgba[ov]",
        "[bg][ov]overlay=0:0:format=auto:eof_action=repeat[v]",
        f"[0:a]aresample=48000,adelay=delays={int(round(timeline.opening_seconds * 1000))}:all=1,"
        f"apad=whole_dur={total}[a]",
    ])

    return ["ffmpeg", "-v", "error", "-stats", "-y", *inputs,
            "-filter_complex", filters, "-map", "[v]", "-map", "[a]", *chapter_args, "-t", str(total),
            "-c:v", "libx264", "-crf", str(config.crf), "-preset", config.preset, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)]


def run_render(script_path: Path, video_path: Path, out_path: Path, config: Config) -> list[str]:
    """Render the script to a video, with chapters, and the chapter list for a YouTube description
    beside it (see youtube_chapters_path). Returns warnings, such as text that didn't fit on screen."""
    video_config = VideoConfig.from_config(config)
    script = load_script(script_path)
    segments, timeline = build_states(script, video_config)
    has_video = has_video_stream(video_path)
    if not has_video:
        log.info("%s has no video, so a plain panel stands in for it", Path(video_path).name)

    cache_dir = Path(video_config.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="render-", dir=cache_dir) as tmp:
        tmp = Path(tmp)
        log.info("Drawing %d screens", len({s.state for s in segments}))
        with Snapshotter() as snapshotter:
            pngs = snapshotter.render_all(segments, script, tmp, timeline.opening_seconds)
            warnings = snapshotter.warnings
        write_concat_list(segments, pngs, tmp / "frames.txt")
        chapters = video_chapters(script, timeline)
        (tmp / "chapters.txt").write_text(ffmetadata(chapters, timeline.total_seconds))
        log.info("Encoding %.0fs of video", timeline.total_seconds)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(build_ffmpeg_command(Path(video_path), tmp / "frames.txt", Path(out_path), script, timeline,
                                            video_config, has_video, chapters=tmp / "chapters.txt"), check=True)
    youtube = youtube_chapters(chapters, timeline.total_seconds)
    youtube_path = youtube_chapters_path(out_path)
    if youtube:
        youtube_path.write_text(youtube)
    else:
        youtube_path.unlink(missing_ok=True)
        warnings.append("too few chapters are 10 seconds or longer for a YouTube chapter list, "
                        "so none was written")
    log.info("Wrote %s in %.0fs", out_path, time.monotonic() - started)
    return warnings
