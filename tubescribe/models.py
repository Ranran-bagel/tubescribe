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


@dataclass(frozen=True)
class Coverage:
    """How much of a video has speech. Little speech means the content is on screen."""

    duration: float
    speech: float  # seconds with speech; overlapping segments count once
    segments: int
    first: float  # when speech starts
    gap: tuple[float, float]  # the longest stretch without speech: (start, end)

    @property
    def ratio(self) -> float:
        return self.speech / self.duration

    @property
    def is_sparse(self) -> bool:
        """Less than half the video is covered: most of it is probably told on screen."""
        return self.ratio < 0.5

    @property
    def is_low(self) -> bool:
        """Sparse, or a minute or more goes by without anything in the transcript."""
        return self.is_sparse or self.gap[1] - self.gap[0] >= 60


@dataclass
class Transcript:
    """A full transcript plus the metadata needed for exporting."""

    title: str
    segments: list[Segment]
    language: str | None = None
    origin: Origin = "whisper"
    source: str = ""
    description: str = ""  # the uploader's video description, often the best summary of a video
    duration: float | None = None  # length of the video in seconds, when known
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments)

    def coverage(self) -> Coverage | None:
        """How much of the video the segments cover; None without a duration or segments."""
        if not self.duration or not self.segments:
            return None
        spans: list[list[float]] = []  # merged (start, end) of speech, in order
        for s in sorted(self.segments, key=lambda s: s.start):
            start = min(max(s.start, 0.0), self.duration)
            end = min(max(s.end, start), self.duration)
            if spans and start <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], end)
            else:
                spans.append([start, end])
        edges = [0.0, *(edge for span in spans for edge in span), self.duration]
        gaps = list(zip(edges[::2], edges[1::2], strict=True))  # before, between, after speech
        return Coverage(
            duration=self.duration,
            speech=sum(end - start for start, end in spans),
            segments=len(self.segments),
            first=spans[0][0],
            gap=max(gaps, key=lambda gap: gap[1] - gap[0]),
        )
