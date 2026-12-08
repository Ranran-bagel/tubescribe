"""Orchestrates: subtitles first, otherwise download audio and run Whisper.

UI-free on purpose so it can be reused by a web app or an MCP server later.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

from tubescribe import downloader
from tubescribe.config import Options
from tubescribe.errors import TubeScribeError
from tubescribe.models import Transcript
from tubescribe.transcriber import ProgressCallback, create_engine

StatusCallback = Callable[[str], None]


def run(
    source: str,
    opts: Options,
    on_status: StatusCallback = lambda _: None,
    on_progress: ProgressCallback | None = None,
) -> Transcript:
    if not downloader.is_url(source):
        path = Path(source).expanduser()
        if not path.is_file():
            raise TubeScribeError(f"File not found: {source}")
        return _transcribe(
            path,
            title=path.stem,
            source=str(path),
            duration=_media_duration(path),
            opts=opts,
            on_status=on_status,
            on_progress=on_progress,
        )

    on_status("Fetching video info")
    info = downloader.fetch_info(source)
    title = info.get("title") or info.get("id", "video")

    if opts.use_subtitles:
        on_status("Looking for existing subtitles")
        transcript = downloader.fetch_subtitles(info, opts.language)
        if transcript:
            return transcript
        on_status("No subtitles with speech found, falling back to Whisper")

    with tempfile.TemporaryDirectory() as tmp:
        workdir = opts.output_dir if opts.keep_audio else Path(tmp)
        workdir.mkdir(parents=True, exist_ok=True)
        on_status("Downloading audio")
        audio = downloader.download_audio(source, workdir)
        return _transcribe(
            audio,
            title=title,
            source=source,
            description=info.get("description") or "",
            duration=info.get("duration"),
            opts=opts,
            on_status=on_status,
            on_progress=on_progress,
        )


def _transcribe(
    audio: Path,
    *,
    title: str,
    source: str,
    description: str = "",
    duration: float | None = None,
    opts: Options,
    on_status: StatusCallback,
    on_progress: ProgressCallback | None,
) -> Transcript:
    on_status(f"Loading Whisper model '{opts.model}' (first run downloads it)")
    try:
        engine = create_engine(opts.backend, opts.model)
    except TubeScribeError:
        raise
    except Exception as exc:  # network errors, bad model names, corrupted cache...
        raise TubeScribeError(f"Could not load model '{opts.model}': {exc}") from exc
    on_status(f"Transcribing with {engine.name}")
    segments, language = engine.transcribe(audio, opts.language, on_progress)
    if not segments:
        raise TubeScribeError("No speech detected in the audio.")
    return Transcript(
        title=title,
        segments=segments,
        language=language,
        origin="whisper",
        source=source,
        description=description,
        duration=duration,
        extra={"backend": engine.name, "model": opts.model},
    )


def _media_duration(path: Path) -> float | None:
    """Length of a local media file in seconds, or None if it can't be read."""
    import av

    try:
        with av.open(str(path)) as container:
            return container.duration / av.time_base if container.duration else None
    except av.FFmpegError:
        return None
