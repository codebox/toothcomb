import numpy as np

from videoexport.audio import split_at_silences

RATE = 16000


def _noise(seconds, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-0.5, 0.5, int(seconds * RATE)).astype(np.float32)


def _check_contiguous(windows, length):
    assert windows[0][0] == 0
    assert windows[-1][1] == length
    for (_, end), (start, _) in zip(windows, windows[1:]):
        assert end == start


def test_windows_cover_input_without_overlap():
    samples = _noise(95)
    for gap in (33, 64):
        samples[gap * RATE:int((gap + 0.5) * RATE)] = 0

    windows = split_at_silences(samples, RATE, target_seconds=30, max_seconds=40)

    _check_contiguous(windows, len(samples))
    cuts = [end / RATE for _, end in windows[:-1]]
    assert len(cuts) == 2
    assert abs(cuts[0] - 33) <= 0.1 and abs(cuts[1] - 64) <= 0.1


def test_no_silence_falls_back_to_max():
    # A steady tone: every frame is equally loud, so there is no quieter place to cut
    t = np.arange(int(100 * RATE)) / RATE
    samples = (0.3 * np.sign(np.sin(2 * np.pi * 200 * t))).astype(np.float32)

    windows = split_at_silences(samples, RATE, target_seconds=30, max_seconds=40)

    _check_contiguous(windows, len(samples))
    assert [end for _, end in windows[:-1]] == [40 * RATE, 80 * RATE]


def test_short_input_is_one_window():
    samples = _noise(12)
    assert split_at_silences(samples, RATE) == [(0, len(samples))]


def test_media_duration(tmp_path):
    import wave
    from videoexport.audio import media_duration
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.zeros(int(2.5 * RATE), dtype=np.int16).tobytes())
    assert abs(media_duration(path) - 2.5) < 0.01
