"""MCP server: lets AI assistants (Claude, Cursor, ...) transcribe videos as a tool.

Run with `tubescribe mcp` (stdio transport). Nothing may be printed to stdout here:
in stdio mode stdout *is* the protocol channel.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from tubescribe import downloader, pipeline
from tubescribe.config import DEFAULT_MODEL, Format, Options
from tubescribe.errors import TubeScribeError
from tubescribe.exporter import export, to_markdown

OUTPUT_DIR = Path(os.environ.get("TUBESCRIBE_OUTPUT_DIR", Path.home() / "TubeScribe"))

server = MCPServer(
    "tubescribe",
    instructions=(
        "Transcribe online videos or local media files on the user's machine. "
        "Call `video_info` first if you need the title, duration or subtitle languages. "
        "`transcribe` returns a timestamped Markdown transcript you can summarize or quote."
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
    return f"{to_markdown(transcript)}\n---\nSaved to: {saved}\n"


def main() -> None:
    server.run("stdio")
