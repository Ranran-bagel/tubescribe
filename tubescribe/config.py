"""Defaults and the options object passed through the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class Backend(str, Enum):
    AUTO = "auto"
    FASTER_WHISPER = "faster-whisper"
    MLX = "mlx"


class Format(str, Enum):
    TXT = "txt"
    SRT = "srt"
    JSON = "json"
    MD = "md"


DEFAULT_MODEL = "small"
DEFAULT_OUTPUT_DIR = Path("outputs")


@dataclass
class Options:
    language: str | None = None
    model: str = DEFAULT_MODEL
    backend: Backend = Backend.AUTO
    formats: list[Format] = field(default_factory=lambda: [Format.MD])
    output_dir: Path = DEFAULT_OUTPUT_DIR
    use_subtitles: bool = True
    keep_audio: bool = False
