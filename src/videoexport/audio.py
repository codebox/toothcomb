import subprocess
from pathlib import Path

import numpy as np

FRAME_SECONDS = 0.1
# A frame only counts as a pause if it is this much quieter than the typical frame nearby;
# otherwise there is no good place to cut and the window is cut at its maximum length.
QUIET_RATIO = 0.5


def extract_audio(video: Path, out_wav: Path) -> None:
    """Write the video's soundtrack as 16 kHz mono 16-bit WAV, the format Parakeet expects."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", str(out_wav)], check=True)


def split_at_silences(samples: np.ndarray, sample_rate: int, target_seconds: float = 30,
                      max_seconds: float = 40) -> list[tuple[int, int]]:
    """Cut audio into contiguous, non-overlapping windows that the model can transcribe in one go.

    Each cut falls at the quietest 100 ms frame between target_seconds and max_seconds into the
    window, so it lands in a pause between words rather than in the middle of one.
    """
    total = len(samples)
    frame = int(FRAME_SECONDS * sample_rate)
    target, maximum = int(target_seconds * sample_rate), int(max_seconds * sample_rate)

    windows = []
    start = 0
    while total - start > maximum:
        cut = start + maximum
        candidates = range(start + target, start + maximum - frame + 1, frame)
        rms = np.array([np.sqrt(np.mean(np.square(samples[i:i + frame], dtype=np.float64)))
                        for i in candidates])
        if len(rms):
            quietest = int(np.argmin(rms))
            if rms[quietest] < QUIET_RATIO * np.median(rms):
                cut = candidates[quietest]
        windows.append((start, cut))
        start = cut
    windows.append((start, total))
    return windows


def media_duration(path: Path) -> float:
    """Length of an audio or video file in seconds."""
    result = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                             str(path)], check=True, capture_output=True, text=True)
    return float(result.stdout.strip())
