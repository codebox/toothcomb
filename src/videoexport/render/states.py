"""What is on screen when: turns a script into a list of segments of output time, each with one
unchanging screen state. Render draws each distinct state once and holds it for its segments."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Callable, Optional

from videoexport.config import VideoConfig
from videoexport.script import Script, ScriptItem, headline_time

# Scoreboard counters, in display order: claims by verdict, then the other item types
COUNTER_KEYS = ("false", "misleading", "unsupported", "established",
                "FALLACY", "TACTIC", "RHETORIC", "COMMITMENT", "PREDICTION")


@dataclass(frozen=True)
class ScreenState:
    mode: str                          # opening | main | ending | closing
    passage: Optional[int]             # index into script.headlines, in main mode
    words: int                         # how many words of script.transcript have been said, in main mode
    counts: tuple[tuple[str, int], ...]
    highlighted: frozenset[str]        # counters that have just gone up
    finding: Optional[int]             # index into script.findings, in ending mode


@dataclass(frozen=True)
class Segment:
    start: float                       # output time, seconds
    end: float
    state: ScreenState


@dataclass(frozen=True)
class Timeline:
    opening_seconds: float
    main_seconds: float
    ending_seconds: float
    total_seconds: float


def counter_key(item: ScriptItem) -> str:
    return item.verdict if item.type == "CLAIM" else item.type


def card_seconds(text: str, config: VideoConfig) -> float:
    return config.card_base_seconds + config.card_seconds_per_word * len(text.split())


def build_states(script: Script, config: VideoConfig) -> tuple[list[Segment], Timeline]:
    o = script.opening
    opening_seconds = card_seconds(" ".join([o.title, o.speakers, o.date_and_time, o.location, o.background]),
                                   config)
    main_seconds = script.video_end - script.video_start
    finding_seconds = [card_seconds(f.summary, config) for f in script.findings]
    ending_seconds = sum(finding_seconds)
    timeline = Timeline(opening_seconds, main_seconds, ending_seconds,
                        opening_seconds + main_seconds + ending_seconds + config.closing_seconds)

    def out(source_time: float) -> float:
        return opening_seconds + source_time - script.video_start

    main_start, main_end = opening_seconds, opening_seconds + main_seconds
    passages = passage_times(script, out)
    # Each item is counted when its passage appears (or, if it is in none, when it is said)
    shown_at = {ref: at for at, i in passages for ref in script.headlines[i].items}
    appearances = sorted((shown_at.get(item.ref, out(item.end)), item.ref, counter_key(item))
                         for item in script.items)
    word_times = sorted(out(t) for part in script.transcript for t in part.words)
    zero_counts = tuple((key, 0) for key in COUNTER_KEYS)

    def main_state(t: float) -> ScreenState:
        seen = [a for a in appearances if a[0] <= t]
        counts = {key: 0 for key in COUNTER_KEYS}
        for _, _, key in seen:
            counts[key] += 1
        current = [i for at, i in passages if at <= t]
        return ScreenState(
            mode="main", passage=current[-1] if current else None, words=bisect_right(word_times, t),
            counts=tuple(counts.items()),
            highlighted=frozenset(key for at, _, key in seen if t < at + config.highlight_seconds),
            finding=None)

    segments: list[Segment] = [Segment(0.0, opening_seconds, ScreenState("opening", None, 0, zero_counts,
                                                                        frozenset(), None))]

    # Main section: the state only changes at these moments
    changes = {main_start, main_end}
    for at, _, _ in appearances:
        changes.update({at, at + config.highlight_seconds})
    changes.update(at for at, _ in passages)
    changes.update(word_times)
    times = sorted(t for t in changes if main_start <= t <= main_end)
    for start, end in zip(times, times[1:]):
        _append(segments, Segment(start, end, main_state(start)))

    final_counts = main_state(main_end).counts
    t = main_end
    for i, seconds in enumerate(finding_seconds):
        _append(segments, Segment(t, t + seconds, ScreenState("ending", None, 0, final_counts, frozenset(), i)))
        t += seconds
    _append(segments, Segment(t, t + config.closing_seconds,
                              ScreenState("closing", None, 0, final_counts, frozenset(), None)))
    return segments, timeline


def passage_times(script: Script, out: Callable[[float], float]) -> list[tuple[float, int]]:
    """(output time, index into script.headlines) for each passage, in time order. A passage
    appears once its last item has been said, and stays until the next one appears."""
    items_by_ref = {item.ref: item for item in script.items}
    return sorted((out(headline_time(h, items_by_ref)), i) for i, h in enumerate(script.headlines))


def _append(segments: list[Segment], segment: Segment) -> None:
    """Add a segment, merging it into the previous one when nothing on screen changes."""
    if segment.end <= segment.start:
        return
    if segments and segments[-1].state == segment.state and segments[-1].end == segment.start:
        segments[-1] = Segment(segments[-1].start, segment.end, segment.state)
    else:
        segments.append(segment)
