import json
import subprocess
from pathlib import Path

import pytest

from videoexport.config import VideoConfig
from videoexport.render.layout import VIDEO_BOX
from videoexport.render.compose import (build_ffmpeg_command, has_video_stream, run_render, write_concat_list,
                                       youtube_chapters_path)
from videoexport.render.states import COUNTER_KEYS, ScreenState, Segment, Timeline, build_states
from videoexport.script import Headline, Opening, Script, ScriptItem, save_script


def _state(passage):
    return ScreenState("main", passage, 0, tuple((k, 0) for k in COUNTER_KEYS), frozenset(), None)


def _script(video_start=45.0, video_end=50.0):
    items = [ScriptItem(ref, "CLAIM", "false", video_start + 1, video_start + 1 + ref, "Summary.", "", [],
                        f"https://t.example/#job/{ref}") for ref in (1, 2)]
    return Script(script_version=1, base_url="https://t.example", job_id="job", short_link="",
                  video_start=video_start, video_end=video_end,
                  opening=Opening("A Speech", "Jo", "", "", ""), items=items,
                  headlines=[Headline([1], "FALSE CLAIM: one"), Headline([2], "FALSE CLAIM: two")], findings=[])


def _parse_concat(path):
    files, durations = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("file "):
            files.append(line[len("file "):].strip("'"))
        elif line.startswith("duration "):
            durations.append(float(line.split()[1]))
    return files, durations


def test_concat_list_durations_sum_to_total(tmp_path):
    a, b = _state(0), _state(1)
    segments = [Segment(0.0, 2.5, a), Segment(2.5, 4.0, b), Segment(4.0, 7.25, a)]
    pngs = {a: tmp_path / "a.png", b: tmp_path / "b.png"}

    write_concat_list(segments, pngs, tmp_path / "list.txt")

    files, durations = _parse_concat(tmp_path / "list.txt")
    assert durations == [2.5, 1.5, 3.25]
    assert files == [str(pngs[a]), str(pngs[b]), str(pngs[a]), str(pngs[a])]   # last repeated


def test_command_trims_and_delays(tmp_path):
    timeline = Timeline(opening_seconds=7.5, main_seconds=5.0, ending_seconds=3.0, total_seconds=23.5)
    command = build_ffmpeg_command(Path("in.mp4"), tmp_path / "list.txt", Path("out.mp4"), _script(), timeline,
                                   VideoConfig(), has_video=True)
    joined = " ".join(command)
    assert command[command.index("-ss") + 1] == "45.0"
    assert command[command.index("-t") + 1] == "5.0"
    assert "adelay=delays=7500:all=1" in joined
    assert "apad=whole_dur=23.5" in joined
    assert "tpad=start_duration=7.5:stop_duration=11.0" in joined
    assert "libx264" in command and "+faststart" in command
    assert command[-1] == "out.mp4"


def test_video_scaled_into_the_hole_the_overlay_leaves(tmp_path):
    left, top, width, height = VIDEO_BOX
    command = build_ffmpeg_command(Path("in.mp4"), tmp_path / "list.txt", Path("out.mp4"), _script(),
                                   Timeline(7.5, 5.0, 3.0, 23.5), VideoConfig(), has_video=True)
    joined = " ".join(command)
    assert f"scale={width}:{height}:force_original_aspect_ratio=decrease" in joined
    assert f"pad=1920:1080:{left}:{top}" in joined


def test_audio_only_input_gets_placeholder_video(tmp_path):
    timeline = Timeline(7.5, 5.0, 3.0, 23.5)
    command = build_ffmpeg_command(Path("in.mp3"), tmp_path / "list.txt", Path("out.mp4"), _script(), timeline,
                                   VideoConfig(), has_video=False)
    joined = " ".join(command)
    assert "lavfi" in command and "color=" in joined
    assert "[0:v]" not in joined


def test_chapters_file_mapped_into_output(tmp_path):
    command = build_ffmpeg_command(Path("in.mp4"), tmp_path / "list.txt", Path("out.mp4"), _script(),
                                   Timeline(7.5, 5.0, 3.0, 23.5), VideoConfig(), has_video=True,
                                   chapters=tmp_path / "chapters.txt")
    inputs = [command[i + 1] for i, arg in enumerate(command) if arg == "-i"]
    assert inputs[-1] == str(tmp_path / "chapters.txt")
    assert command[command.index("-map_chapters") + 1] == str(len(inputs) - 1)


def test_preset_from_config(tmp_path):
    command = build_ffmpeg_command(Path("in.mp4"), tmp_path / "l.txt", Path("o.mp4"), _script(),
                                   Timeline(1, 5, 0, 14), VideoConfig(preset="veryfast"), has_video=True)
    assert command[command.index("-preset") + 1] == "veryfast"


# ── end to end ──

def _probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
                          "-of", "json", str(path)], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def _make_source(path, with_video, seconds=8):
    inputs = ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    if with_video:
        inputs = ["-f", "lavfi", "-i", f"testsrc=size=640x360:rate=30:duration={seconds}"] + inputs
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-shortest", str(path)], check=True)


class _Config:
    def __init__(self, tmp_path):
        self.values = {"video.cache_dir": str(tmp_path / "cache"), "video.preset": "ultrafast",
                       "video.card_base_seconds": 1.0, "video.card_seconds_per_word": 0.0,
                       "video.closing_seconds": 1.0}

    def get(self, key, default=None):
        return self.values.get(key, default)


@pytest.mark.parametrize("with_video", [True, False], ids=["video", "audio-only"])
def test_end_to_end_render(tmp_path, with_video):
    pytest.importorskip("playwright")
    source = tmp_path / ("source.mp4" if with_video else "source.mp3")
    _make_source(source, with_video)
    script = _script(video_start=1.0, video_end=6.0)
    save_script(script, tmp_path / "script.yaml")
    out = tmp_path / "out.mp4"

    run_render(tmp_path / "script.yaml", source, out, _Config(tmp_path))

    info = _probe(out)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1920, 1080)
    assert any(s["codec_type"] == "audio" for s in info["streams"])
    _, timeline = build_states(script, VideoConfig(card_base_seconds=1.0, card_seconds_per_word=0.0,
                                                   closing_seconds=1.0))
    assert float(info["format"]["duration"]) == pytest.approx(timeline.total_seconds, abs=0.1)
    assert not any((tmp_path / "cache").glob("render-*"))   # temporary frames cleaned up
    chapters = _chapters(out)
    assert [c["tags"]["title"] for c in chapters] == ["Introduction", "False claim: one", "False claim: two",
                                                      "Full analysis"]
    assert float(chapters[1]["start_time"]) == pytest.approx(timeline.opening_seconds + 2.0, abs=0.01)

    # The overlay really is there: the cream opening card, then cream all round the small video
    cream = (245, 240, 232)
    assert _pixel(out, 0.5, 960, 300) == pytest.approx(cream, abs=6)
    assert _pixel(out, timeline.opening_seconds + 2.5, 600, 1000) == pytest.approx(cream, abs=6)
    left, top, width, height = VIDEO_BOX
    assert _pixel(out, timeline.opening_seconds + 2.5, left + width + 4, top + 20) == pytest.approx(cream, abs=6)
    if with_video:   # the test pattern shows through the hole, not cream
        assert _pixel(out, timeline.opening_seconds + 2.5, left + width // 2, top + height // 2) != \
            pytest.approx(cream, abs=6)


def _chapters(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_chapters", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)["chapters"]


def test_youtube_chapter_list_written_beside_video(tmp_path):
    pytest.importorskip("playwright")
    source = tmp_path / "source.mp3"
    _make_source(source, False, seconds=40)
    # a 1s opening card; the passage appears at 1 + 12 = 13s; the speech ends at 1 + 35 = 36s;
    # a 12s closing card: three chapters, each at least 10s long, as YouTube requires
    items = [ScriptItem(1, "CLAIM", "false", 10.0, 12.0, "Summary.", "", [], "l")]
    script = Script(script_version=1, base_url="https://t.example", job_id="job", short_link="", video_start=0.0,
                    video_end=35.0, opening=Opening("A Speech", "Jo", "", "", ""), items=items,
                    headlines=[Headline([1], "FALSE CLAIM: one")], findings=[])
    save_script(script, tmp_path / "script.yaml")
    out = tmp_path / "speech.mp4"
    config = _Config(tmp_path)
    config.values["video.closing_seconds"] = 12.0

    run_render(tmp_path / "script.yaml", source, out, config)

    assert youtube_chapters_path(out) == tmp_path / "speech-youtube-chapters.txt"
    assert youtube_chapters_path(out).read_text() == "0:00 Introduction\n0:13 False claim: one\n0:36 Full analysis\n"


def _pixel(path, t, x, y):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(path), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    i = (y * 1920 + x) * 3
    return tuple(raw[i:i + 3])


def test_has_video_stream(tmp_path):
    _make_source(tmp_path / "v.mp4", True)
    _make_source(tmp_path / "a.mp3", False)
    assert has_video_stream(tmp_path / "v.mp4") is True
    assert has_video_stream(tmp_path / "a.mp3") is False
