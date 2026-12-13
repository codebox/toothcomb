from dataclasses import dataclass, fields

from config import Config


@dataclass(frozen=True)
class VideoConfig:
    """The `video:` section of resources/config.yaml, with defaults. Each field can be
    overridden like any other setting, e.g. VIDEO__HEADLINE_MAX_CHARS=80."""
    base_url: str = ""
    short_link: str = ""
    allow_api: bool = False
    summary_model: str = "claude-sonnet-5-5"
    headline_max_chars: int = 90
    detail_max_chars: int = 400
    finding_max_chars: int = 500
    summary_attempts: int = 3
    min_match_ratio: float = 0.5
    trim_padding_seconds: float = 2.0
    highlight_seconds: float = 1.5
    card_base_seconds: float = 6.0
    card_seconds_per_word: float = 0.3
    closing_seconds: float = 8.0
    fps: int = 30
    crf: int = 16
    preset: str = "slow"
    cache_dir: str = "work/video-cache"

    @classmethod
    def from_config(cls, config: Config) -> "VideoConfig":
        values = {}
        for f in fields(cls):
            value = config.get(f"video.{f.name}")
            if value is not None:
                values[f.name] = type(f.default)(value)
        return cls(**values)
