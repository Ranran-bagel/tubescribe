"""Command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from tubescribe import __version__, frames, pipeline
from tubescribe.config import DEFAULT_MODEL, DEFAULT_OUTPUT_DIR, Backend, Format, Options
from tubescribe.errors import TubeScribeError
from tubescribe.exporter import export

app = typer.Typer(help="Transcribe online videos or local media files, fully on-device.")
console = Console()


def _version(value: bool) -> None:
    if value:
        console.print(f"tubescribe {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show version.")
    ] = False,
) -> None:
    """TubeScribe: subtitle-first, privacy-first video transcription."""


@app.command()
def transcribe(
    source: Annotated[str, typer.Argument(help="Video URL or path to a local audio/video file.")],
    language: Annotated[
        str | None, typer.Option("--language", "-l", help="Language code, e.g. ja, en, zh.")
    ] = None,
    model: Annotated[
        str, typer.Option("--model", "-m", help="tiny | base | small | medium | large-v3 | turbo")
    ] = DEFAULT_MODEL,
    backend: Annotated[Backend, typer.Option("--backend", "-b")] = Backend.AUTO,
    formats: Annotated[
        list[Format] | None,
        typer.Option("--format", "-f", help="Output format, repeatable: -f md -f srt"),
    ] = None,
    output: Annotated[Path, typer.Option("--output", "-o")] = DEFAULT_OUTPUT_DIR,
    subtitles: Annotated[
        bool, typer.Option("--subs/--no-subs", help="Use existing subtitles when available.")
    ] = True,
    keep_audio: Annotated[
        bool, typer.Option("--keep-audio", help="Keep downloaded audio in the output folder.")
    ] = False,
) -> None:
    """Transcribe a video and write the transcript to disk."""
    opts = Options(
        language=language,
        model=model,
        backend=backend,
        formats=formats or [Format.MD],
        output_dir=output,
        use_subtitles=subtitles,
        keep_audio=keep_audio,
    )

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        TextColumn("{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    )
    with progress:
        task = progress.add_task("Starting", total=None)
        try:
            transcript = pipeline.run(
                source,
                opts,
                on_status=lambda msg: progress.update(task, description=msg),
                on_progress=lambda done, total: progress.update(task, completed=done, total=total),
            )
        except TubeScribeError as exc:
            progress.stop()
            console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(1) from exc

    console.print(
        f"[green]✓[/green] {len(transcript.segments)} segments · "
        f"language: {transcript.language or 'unknown'} · from {transcript.origin}"
    )
    for fmt in opts.formats:
        console.print(f"  → {export(transcript, fmt, opts.output_dir)}")


@app.command("frames")
def keyframes(
    source: Annotated[str, typer.Argument(help="Video URL or path to a local video file.")],
    max_frames: Annotated[
        int,
        typer.Option(
            "--max-frames", "-n", help=f"At most this many frames (1-{frames.MAX_FRAMES})."
        ),
    ] = frames.DEFAULT_FRAMES,
    start: Annotated[float, typer.Option(help="Start of the range, in seconds.")] = 0,
    end: Annotated[float | None, typer.Option(help="End of the range, in seconds.")] = None,
    output: Annotated[Path, typer.Option("--output", "-o")] = DEFAULT_OUTPUT_DIR,
) -> None:
    """Save a video's keyframes (where the picture changes) and a contact sheet of them."""
    with console.status("Starting") as status:
        try:
            frame_set = frames.run(
                source,
                output,
                max_frames=max_frames,
                start=start,
                end=end,
                on_status=lambda msg: status.update(msg),
            )
        except TubeScribeError as exc:
            status.stop()
            console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(1) from exc

    console.print(f"[green]✓[/green] {len(frame_set.frames)} keyframes")
    console.print(f"  → {frame_set.sheet}", soft_wrap=True)  # no line breaks inside the path


@app.command()
def mcp() -> None:
    """Run as an MCP server (stdio) for Claude, Cursor and other AI clients."""
    from tubescribe.mcp_server import main as run_server

    run_server()


if __name__ == "__main__":
    app()
