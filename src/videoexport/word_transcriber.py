"""Transcribes a whole soundtrack with Parakeet, keeping a start and end time for every word."""
from __future__ import annotations

import logging
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from config import Config
from videoexport.audio import extract_audio, split_at_silences
from videoexport.cache import JsonCache

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class TimedWord:
    text: str
    start: float
    end: float


class WordTranscriber(Protocol):
    def transcribe_file(self, wav: Path) -> list[TimedWord]: ...


def tokens_to_words(tokens: list[dict], offset: float) -> list[TimedWord]:
    """Join Parakeet's subword tokens into words. A token starting with a space begins a new
    word (as does the first token); anything else, punctuation included, continues the last."""
    words: list[TimedWord] = []
    for token in tokens:
        text = token["token"]
        start, end = token["start"] + offset, token["end"] + offset
        if not words or text.startswith(" "):
            if text.strip():
                words.append(TimedWord(text.strip(), start, end))
        else:
            last = words[-1]
            words[-1] = TimedWord(last.text + text, last.start, max(last.end, end))
    return words


def transcribe_windows(samples: np.ndarray, sample_rate: int, run: Callable[[np.ndarray], list[dict]],
                       target_seconds: float = 30, max_seconds: float = 40) -> list[TimedWord]:
    """Transcribe long audio a window at a time, with word times relative to the whole input."""
    windows = split_at_silences(samples, sample_rate, target_seconds, max_seconds)
    words: list[TimedWord] = []
    for i, (start, end) in enumerate(windows, 1):
        log.info("Transcribing window %d/%d (%.0fs-%.0fs)", i, len(windows), start / sample_rate, end / sample_rate)
        words.extend(tokens_to_words(run(samples[start:end]), offset=start / sample_rate))
    return words


def _parakeet_word_transcriber(config: Config) -> WordTranscriber:
    # Imported here so that loading the video tool doesn't load torch until it's needed
    from transcriber.parakeet_transcriber import ParakeetTranscriber

    class ParakeetWordTranscriber(ParakeetTranscriber):
        """Toothcomb's Parakeet transcriber (same model loading, device choice and MPS padding),
        but keeping every word's timing across a whole soundtrack."""

        def transcribe_file(self, wav: Path) -> list[TimedWord]:
            with wave.open(str(wav)) as w:
                samples = self.audio_to_float32(w.readframes(w.getnframes()))
            return transcribe_windows(samples, SAMPLE_RATE, lambda window: self._run(window)[1])

    return ParakeetWordTranscriber(config)


def transcribe_video_cached(video: Path, config: Config, cache: JsonCache,
                            transcriber: WordTranscriber | None = None) -> list[TimedWord]:
    """Every spoken word in the video with its time. Cached on the video file (path, size and
    modification time) and the model, as transcribing a long speech takes minutes."""
    video = Path(video).resolve()
    stat = video.stat()
    model_id = config.get("parakeet.model") or "nvidia/parakeet-tdt-0.6b-v3"
    key = cache.key("transcription", str(video), str(stat.st_size), str(stat.st_mtime), model_id)

    cached = cache.get(key)
    if cached is not None:
        log.info("Using cached transcription of %s", video.name)
        return [TimedWord(*w) for w in cached]

    started = time.monotonic()
    transcriber = transcriber or _parakeet_word_transcriber(config)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        extract_audio(video, wav)
        words = transcriber.transcribe_file(wav)
    log.info("Transcribed %s: %d words in %.0fs", video.name, len(words), time.monotonic() - started)

    cache.put(key, [[w.text, w.start, w.end] for w in words])
    return words
