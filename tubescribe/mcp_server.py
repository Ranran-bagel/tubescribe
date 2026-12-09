"""MCP server: lets AI assistants (Claude, Cursor, ...) transcribe videos as a tool.

Run with `tubescribe mcp` (stdio transport). Nothing may be printed to stdout here:
in stdio mode stdout *is* the protocol channel.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

import anyio
from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from tubescribe import downloader, frames, pipeline
from tubescribe.config import DEFAULT_MODEL, Format, Options
from tubescribe.errors import TubeScribeError
from tubescribe.exporter import describe_coverage, export, to_markdown
from tubescribe.models import Transcript

OUTPUT_DIR = Path(os.environ.get("TUBESCRIBE_OUTPUT_DIR", Path.home() / "TubeScribe"))
HINT_FRAMES = 12  # frames suggested when the transcript misses much of a video

server = MCPServer(
    "tubescribe",
    instructions=(
        "Transcribe online videos or local media files on the user's machine. "
        "Call `video_info` first if you need the title, duration or subtitle languages. "
        "`transcribe` returns a timestamped Markdown transcript you can summarize or quote. "
        "`video_frames` shows what is on screen: keyframes in one image plus their times and "
        "file paths. Images cost more than text: read the transcript first, use frames only "
        "when it and the description don't say enough, and choose `max_frames` (1-16, "
        "default 8) by how much the picture matters. When `transcribe` reports low coverage, "
        "make the `video_frames` call it suggests. When it finds no speech at all, the content "
        "is on screen: use `video_frames` with 12-16 frames."
    ),
)

# Whisper is CPU/GPU heavy and models are not safe to share across threads: one job at a time.
_job_lock = anyio.Lock()


@contextmanager
def _user_errors() -> Iterator[None]:
    """Show expected failures to the AI client; the SDK hides any other exception."""
    try:
        yield
    except TubeScribeError as exc:
        raise ToolError(str(exc)) from exc


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
async def video_info(url: str) -> dict[str, Any]:
    """Get a video's title, channel, duration, description and available subtitle languages."""
    with _user_errors():
        info = await anyio.to_thread.run_sync(downloader.fetch_info, url)
    return {
        "title": info.get("title"),
        "channel": info.get("channel") or info.get("uploader"),
        "duration_seconds": info.get("duration"),
        "description": info.get("description"),
        "language": info.get("language"),
        "subtitle_languages": sorted(info.get("subtitles") or {}),
    }


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=True))
async def transcribe(
    source: str,
    ctx: Context,
    language: str | None = None,
    model: str = DEFAULT_MODEL,
    use_subtitles: bool = True,
) -> str:
    """Transcribe a video URL or local audio/video file path into Markdown.

    Args:
        source: Video URL (YouTube etc.) or absolute path to a local media file.
        language: Language code such as "ja", "en", "zh". Auto-detected if omitted.
        model: Whisper model: tiny, base, small, medium, large-v3 or large-v3-turbo.
        use_subtitles: Use uploader-provided subtitles when available (much faster).
    """
    opts = Options(language=language, model=model, use_subtitles=use_subtitles)

    def report(progress: float, total: float | None, message: str) -> None:
        # Called from the worker thread; hop back onto the event loop to notify the client.
        anyio.from_thread.run(ctx.report_progress, progress, total, message)

    def job():
        return pipeline.run(
            source,
            opts,
            on_status=lambda msg: report(0, None, msg),
            on_progress=lambda done, total: report(done, total, "Transcribing"),
        )

    async with _job_lock:
        with _user_errors():
            transcript = await anyio.to_thread.run_sync(job)

    saved = export(transcript, Format.MD, OUTPUT_DIR)
    hint = _coverage_hint(transcript, source)
    return f"{hint}{to_markdown(transcript)}\n---\nSaved to: {saved}\n"


def _coverage_hint(transcript: Transcript, source: str) -> str:
    """A first line with a ready-made `video_frames` call when the transcript leaves gaps.

    One call to copy rather than options: given a choice, clients tend to pick the cheapest.
    """
    coverage = transcript.coverage()
    if coverage is None or not coverage.is_low:
        return ""
    label, text = describe_coverage(coverage, transcript.origin)
    call: dict[str, Any] = {"source": source}
    if coverage.is_sparse:
        where = "Most of this video is probably shown on screen rather than said"
    else:  # one long gap in an otherwise covered video: look only there
        call |= {"start": math.floor(coverage.gap[0]), "end": math.ceil(coverage.gap[1])}
        where = "What happens in the longest gap is probably shown on screen"
    call["max_frames"] = HINT_FRAMES
    hint = (
        f"> **{label} is low:** {text}. {where}, so the transcript alone can't say what it "
        f"shows. Call this next: `video_frames` {json.dumps(call, ensure_ascii=False)}"
    )
    if transcript.origin == "subtitles":
        hint += (
            "\n> Subtitles may leave out speech: if it matters whether anyone talks in the "
            "gaps, `transcribe` with use_subtitles=false lets Whisper listen."
        )
    return hint + "\n\n"


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=True))
async def video_frames(
    source: str,
    ctx: Context,
    max_frames: Annotated[int, Field(ge=1, le=frames.MAX_FRAMES)] = frames.DEFAULT_FRAMES,
    start: Annotated[float, Field(ge=0)] = 0,
    end: float | None = None,
) -> list[str | Image]:
    """Show what is on screen: keyframes as one contact-sheet image, plus text with their times
    and saved file paths.

    Read the transcript first (`transcribe`), then decide how many frames the question needs.
    Every frame costs image tokens:
    - 2-4: mostly someone talking, or just to see what the video looks like
    - 8 (the default when you don't choose): a general overview
    - 12-16: slides, demos or on-screen text carry the content, or the transcript covers
      little of the video (see its coverage line)
    Each frame comes from the steadiest shot in its part of the video; blank frames and
    near-duplicates are dropped, so you may get fewer. To look closer at a moment the
    transcript points to ("as you can see here"), call again with start/end around it.

    Args:
        source: Video URL (YouTube etc.) or absolute path to a local video file.
        max_frames: At most this many frames, 1-16. Defaults to 8.
        start: Start of the range to look at, in seconds.
        end: End of the range, in seconds. Defaults to the end of the video.
    """

    def job() -> frames.FrameSet:
        return frames.run(
            source,
            OUTPUT_DIR,
            max_frames=max_frames,
            start=start,
            end=end,
            on_status=lambda msg: anyio.from_thread.run(ctx.report_progress, 0, None, msg),
        )

    async with _job_lock:
        with _user_errors():
            frame_set = await anyio.to_thread.run_sync(job)

    text = frames.describe(frame_set) + (
        "\nThe contact sheet is attached as an image. If you can't see it, open the contact "
        "sheet or the frame files above with an image tool. Frame times line up with "
        "`transcribe` timestamps.\n"
    )
    return [text, Image(path=frame_set.sheet)]


def main() -> None:
    server.run("stdio")
