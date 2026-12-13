"""Finds when each analysed part was said, by matching its text against the timed words of the
video's soundtrack."""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional

from videoexport.export_model import ExportPart, ExportUtterance
from videoexport.normalise import normalise_tokens
from videoexport.word_transcriber import TimedWord


@dataclass(frozen=True)
class PartTiming:
    part_index: int
    start: Optional[float]    # None when the part couldn't be found in the audio
    end: Optional[float]
    match_ratio: float
    # when each word of the part's text (split on spaces) was said; empty when the part is unplaced
    word_starts: tuple[float, ...] = field(default=(), compare=False)


def align_parts(parts: list[ExportPart], words: list[TimedWord], min_match_ratio: float) -> list[PartTiming]:
    """Sequence-align all the parts' tokens against all the spoken tokens in one pass, so the
    parts stay in order and small differences (fillers, corrections, repeats) don't matter."""
    # Each word of a part's text is reduced to tokens on its own, so every token knows its word
    part_tokens, token_part, token_text_word = [], [], []
    for i, part in enumerate(parts):
        for w, text_word in enumerate(part.text.split()):
            for token in normalise_tokens(text_word):
                part_tokens.append(token)
                token_part.append(i)
                token_text_word.append(w)

    spoken_tokens, token_word = [], []
    for i, word in enumerate(words):
        for token in normalise_tokens(word.text):
            spoken_tokens.append(token)
            token_word.append(i)

    matched: list[list[int]] = [[] for _ in parts]   # per part, indexes of the spoken words it matched
    pairs: list[list[tuple[int, int]]] = [[] for _ in parts]   # per part, (text word, spoken word)
    matcher = SequenceMatcher(None, part_tokens, spoken_tokens, autojunk=False)
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            a, b = block.a + k, block.b + k
            matched[token_part[a]].append(token_word[b])
            pairs[token_part[a]].append((token_text_word[a], token_word[b]))

    totals = [0] * len(parts)
    for i in token_part:
        totals[i] += 1

    timings = []
    for i, part in enumerate(parts):
        cluster = _main_cluster(matched[i], totals[i])
        ratio = len(cluster) / totals[i] if totals[i] else 0.0
        if not cluster or ratio < min_match_ratio:
            timings.append(PartTiming(part.index, None, None, ratio))
        else:
            in_cluster = set(cluster)
            heard = [(w, words[b].start) for w, b in pairs[i] if b in in_cluster]
            timings.append(PartTiming(part.index, words[cluster[0]].start, words[cluster[-1]].end, ratio,
                                      _word_starts(len(part.text.split()), heard)))
    return timings


def _word_starts(count: int, heard: list[tuple[int, float]]) -> tuple[float, ...]:
    """A start time for each of a part's `count` words, from (word, time) pairs for the words heard.
    A word said as several tokens starts with its first; words not heard are spread evenly between
    their heard neighbours, or take the nearest heard time at either end. Never goes backwards."""
    known: dict[int, float] = {}
    for w, t in heard:
        known[w] = min(t, known.get(w, t))
    if not known:
        return ()
    marks = sorted(known.items())
    starts = []
    for w in range(count):
        if w in known:
            starts.append(known[w])
            continue
        before = [(i, t) for i, t in marks if i < w]
        after = [(i, t) for i, t in marks if i > w]
        if not before:
            starts.append(after[0][1])
        elif not after:
            starts.append(before[-1][1])
        else:
            (i0, t0), (i1, t1) = before[-1], after[0]
            starts.append(t0 + (t1 - t0) * (w - i0) / (i1 - i0))
    for k in range(1, len(starts)):
        starts[k] = max(starts[k], starts[k - 1])
    return tuple(starts)


def _main_cluster(word_indexes: list[int], part_tokens: int) -> list[int]:
    """The largest group of a part's matched words that lie close together.

    A part's own words are said together; common words matched far away (a stray "taxes" a
    minute later, or scattered phrases in a different speech by the same speaker) are not part
    of the passage. Gaps are measured in words rather than seconds, so a pause or applause
    inside the passage doesn't split it."""
    if not word_indexes:
        return []
    max_gap = part_tokens + 5
    indexes = sorted(set(word_indexes))
    clusters = [[indexes[0]]]
    for index in indexes[1:]:
        if index - clusters[-1][-1] > max_gap:
            clusters.append([])
        clusters[-1].append(index)
    return max(clusters, key=len)


def check_against_stored(timings: list[PartTiming], parts: list[ExportPart], utterances: list[ExportUtterance],
                         tolerance_seconds: float = 30) -> list[str]:
    """Compare the aligned times with the times Toothcomb stored when it transcribed the audio
    itself. The two recordings may start at different points, so the typical difference is taken
    as the offset between them and only parts far from it are reported."""
    offsets = {u.seq: u.offset_seconds for u in utterances}
    pairs = [(t, offsets.get(p.utterance_seq)) for t, p in zip(timings, parts)]
    pairs = [(t, stored) for t, stored in pairs if t.start is not None and stored is not None]
    if not pairs:
        return []

    shift = statistics.median(t.start - stored for t, stored in pairs)
    warnings = []
    for t, stored in pairs:
        expected = stored + shift
        if abs(t.start - expected) > tolerance_seconds:
            warnings.append(f"part {t.part_index} is at {_mmss(t.start)} in the video "
                            f"but {_mmss(expected)} in the stored timings")
    return warnings


def _mmss(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"
