"""Chapter markers, so viewers can skip between passages: written into the MP4 (desktop players
show them on the timeline), and as a list to paste into a YouTube description, which is the only
place YouTube reads chapters from."""
from __future__ import annotations

from dataclasses import dataclass

from videoexport.render.states import Timeline, passage_times
from videoexport.script import Script

# YouTube's rules: the list starts at 0:00, has at least three chapters, each at least 10s long
_YOUTUBE_MIN_SECONDS = 10.0
_YOUTUBE_MIN_CHAPTERS = 3
# Passages worth a YouTube chapter (there is room for only some of them)
_NOTABLE_LABELS = ("FALSE CLAIM", "MISLEADING CLAIM")


@dataclass(frozen=True)
class Chapter:
    start: float        # output time, seconds
    title: str
    notable: bool       # kept in the shorter YouTube list


def video_chapters(script: Script, timeline: Timeline) -> list[Chapter]:
    """Introduction, one chapter per passage, the review of the whole speech, then the closing card."""
    def out(source_time: float) -> float:
        return timeline.opening_seconds + source_time - script.video_start

    main_end = timeline.opening_seconds + timeline.main_seconds
    chapters = [Chapter(0.0, "Introduction", True)]
    for at, i in passage_times(script, out):
        label, _, text = script.headlines[i].text.partition(": ")
        title = f"{label.capitalize()}: {text}" if text else script.headlines[i].text
        if chapters[-1].start == at and len(chapters) > 1:
            chapters.pop()      # only the last of passages shown at the same moment is ever on screen
        chapters.append(Chapter(at, title, label in _NOTABLE_LABELS))
    if script.findings:
        chapters.append(Chapter(main_end, "Review of the whole speech", True))
    chapters.append(Chapter(main_end + timeline.ending_seconds, "Full analysis", True))
    return chapters


def ffmetadata(chapters: list[Chapter], total: float) -> str:
    """The chapters as an ffmpeg metadata file, for the MP4."""
    lines = [";FFMETADATA1"]
    ends = [c.start for c in chapters[1:]] + [total]
    for chapter, end in zip(chapters, ends):
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={_ms(chapter.start)}", f"END={_ms(end)}",
                  f"title={_escape(chapter.title)}"]
    return "\n".join(lines) + "\n"


def youtube_chapters(chapters: list[Chapter], total: float) -> str:
    """The notable chapters as lines for a YouTube description, or "" if too few meet YouTube's rules.
    A chapter that starts less than 10s after the one before is left out."""
    kept: list[Chapter] = []
    for chapter in chapters:
        if not chapter.notable:
            continue
        if kept and chapter.start - kept[-1].start < _YOUTUBE_MIN_SECONDS:
            continue
        kept.append(chapter)
    if kept and total - kept[-1].start < _YOUTUBE_MIN_SECONDS:
        kept.pop()
    if len(kept) < _YOUTUBE_MIN_CHAPTERS:
        return ""
    return "".join(f"{_clock(c.start)} {c.title}\n" for c in kept)


def _ms(seconds: float) -> int:
    return int(round(seconds * 1000))


def _escape(text: str) -> str:
    for ch in "\\=;#\n":
        text = text.replace(ch, "\\" + ch)
    return text


def _clock(seconds: float) -> str:
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"
