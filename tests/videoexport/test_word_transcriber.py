import json
import wave
from pathlib import Path

import numpy as np

from videoexport.cache import JsonCache
from videoexport.word_transcriber import TimedWord, tokens_to_words, transcribe_video_cached, transcribe_windows

FIXTURE = Path(__file__).parent / "fixtures" / "parakeet_tokens.json"


def test_tokens_join_into_words():
    tokens = json.loads(FIXTURE.read_text())["tokens"]   # real Parakeet output

    words = tokens_to_words(tokens, offset=0.0)

    assert [w.text for w in words] == ["that", "attracts", "capital,", "invites", "investment,", "and",
                                       "rewards", "production."]
    assert words[0] == TimedWord("that", 0.24, 0.32)
    assert words[1] == TimedWord("attracts", 0.48, 1.04)


def test_window_offset_added():
    rate = 16000
    samples = np.zeros(70 * rate, dtype=np.float32)
    calls = []

    def run(window):
        calls.append(len(window))
        return [{"token": "hello", "start": 0.5, "end": 0.9}, {"token": " there", "start": 1.0, "end": 1.2}]

    words = transcribe_windows(samples, rate, run, target_seconds=30, max_seconds=40)

    assert len(calls) == 2
    first_window_seconds = calls[0] / rate
    assert words[0] == TimedWord("hello", 0.5, 0.9)
    assert words[2].text == "hello"
    assert abs(words[2].start - (first_window_seconds + 0.5)) < 1e-6


class _FakeTranscriber:
    def __init__(self):
        self.calls = 0

    def transcribe_file(self, wav):
        self.calls += 1
        assert Path(wav).exists()
        return [TimedWord("hi", 0.1, 0.3)]


def _tiny_wav(path):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(16000, dtype=np.int16).tobytes())


class _Config:
    def get(self, key, default=None):
        return {"parakeet.model": "test-model"}.get(key, default)


def test_cached_transcription_not_rerun(tmp_path):
    video = tmp_path / "speech.wav"
    _tiny_wav(video)
    cache = JsonCache(tmp_path / "cache")
    fake = _FakeTranscriber()

    first = transcribe_video_cached(video, _Config(), cache, transcriber=fake)
    second = transcribe_video_cached(video, _Config(), cache, transcriber=fake)

    assert first == second == [TimedWord("hi", 0.1, 0.3)]
    assert fake.calls == 1
