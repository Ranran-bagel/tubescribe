"""Core data structures shared by every module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Origin = Literal["subtitles", "whisper"]


@dataclass(frozen=True)
class Segment:
    """A piece of speech with start/end times in seconds."""

    start: float
    end: float
    text: str


@dataclass
class Transcript:
    """A full transcript plus the metadata needed for exporting."""

    title: str
    segments: list[Segment]
    language: str | None = None
    origin: Origin = "whisper"
    source: str = ""
    description: str = ""  # the uploader's video description, often the best summary of a video
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments)
