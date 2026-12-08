"""Render a Transcript into TXT, SRT, JSON or Markdown."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

from tubescribe.config import Format
from tubescribe.models import Coverage, Segment, Transcript

MD_SECTION_SECONDS = 60


def timestamp(seconds: float, *, srt: bool = False) -> str:
    """00:01:05 for humans, 00:01:05,250 for SRT."""
    millis = round(seconds * 1000)
    h, rem = divmod(millis, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}" if srt else f"{h:02}:{m:02}:{s:02}"


def to_txt(t: Transcript) -> str:
    return "\n".join(f"[{timestamp(s.start)}] {s.text}" for s in t.segments) + "\n"


def to_srt(t: Transcript) -> str:
    blocks = (
        f"{i}\n{timestamp(s.start, srt=True)} --> {timestamp(s.end, srt=True)}\n{s.text}\n"
        for i, s in enumerate(t.segments, start=1)
    )
    return "\n".join(blocks)


def to_json(t: Transcript) -> str:
    return json.dumps(asdict(t), ensure_ascii=False, indent=2) + "\n"


def to_markdown(t: Transcript) -> str:
    """Readable, LLM/NotebookLM-friendly: metadata header + one paragraph per minute."""
    lines = [f"# {t.title}", ""]
    if t.source:
        lines.append(f"- **Source:** {t.source}")
    lines += [
        f"- **Language:** {t.language or 'unknown'}",
        f"- **Transcribed from:** {t.origin}",
    ]
    if coverage := t.coverage():  # tells a reader (or an AI) when the content is on screen
        lines.append(f"- **Speech coverage:** {describe_coverage(coverage)}")
    lines.append("")
    if t.description:  # verbatim: keeps line breaks and can't pass for headings or transcript
        lines += ["## Description", "", "```text", t.description.strip(), "```", ""]
    for start, chunk in _sections(t.segments, MD_SECTION_SECONDS):
        lines += [f"## [{timestamp(start)}]", "", " ".join(s.text for s in chunk), ""]
    return "\n".join(lines)


RENDERERS = {Format.TXT: to_txt, Format.SRT: to_srt, Format.JSON: to_json, Format.MD: to_markdown}


def export(t: Transcript, fmt: Format, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{safe_filename(t.title)}.{fmt.value}"
    path.write_text(RENDERERS[fmt](t), encoding="utf-8")
    return path


def safe_filename(name: str, max_length: int = 80) -> str:
    """Keep letters of any script, digits, '-', '_' and '.'; collapse everything else."""
    cleaned = re.sub(r"[^\w.-]+", "_", name).strip("._")
    return cleaned[:max_length] or "transcript"


def describe_coverage(c: Coverage) -> str:
    """'4% of 00:04:40 (1 segment), first speech at 00:04:28, longest stretch ...'"""
    plural = "" if c.segments == 1 else "s"
    return (
        f"{c.ratio:.0%} of {timestamp(c.duration)} ({c.segments} segment{plural}), "
        f"first speech at {timestamp(c.first)}, "
        f"longest stretch without speech {timestamp(c.gap[0])}–{timestamp(c.gap[1])}"
    )


def _sections(segments: list[Segment], window: float):
    chunk: list[Segment] = []
    for seg in segments:
        if chunk and seg.start - chunk[0].start >= window:
            yield chunk[0].start, chunk
            chunk = []
        chunk.append(seg)
    if chunk:
        yield chunk[0].start, chunk
