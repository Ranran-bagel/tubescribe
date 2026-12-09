"""Keyframes: the frames where a video's picture changes, for AI clients to look at.

Built to keep image costs low: each frame comes from the steadiest shot in its part of the
video rather than at a fixed interval, blank frames and near-duplicates are dropped, their
number is capped, and they are tiled into one small contact sheet, so a client looks at one
image instead of many. Every frame is also
saved as a file and `describe` lists times and paths as text, for clients that drop images.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tubescribe import downloader
from tubescribe.errors import TubeScribeError
from tubescribe.exporter import safe_filename, timestamp

if TYPE_CHECKING:
    import numpy as np
    from PIL.Image import Image

DEFAULT_FRAMES = 8
MAX_FRAMES = 16
SAMPLE_INTERVAL = 0.5  # seconds between the frames compared to find scene changes
THUMB_SIZE = (64, 36)  # grayscale thumbnails: enough to notice a cut, cheap to compare
SAME_PICTURE = 0.03  # mean thumbnail difference (0-1) below which two frames are duplicates
CUT = 0.08  # mean thumbnail difference (0-1) from the previous sample that starts a new shot
BLANK = 0.03  # thumbnail standard deviation below which a frame is blank (black, one color)
TILE_WIDTH = 384  # contact sheet tiles: small enough to be cheap, big enough to read
SHEET_COLUMNS = 4
FRAME_WIDTH = 960  # saved frame files, for a closer look


@dataclass(frozen=True)
class Keyframe:
    time: float
    path: Path


@dataclass
class FrameSet:
    title: str
    source: str
    duration: float
    start: float
    end: float
    frames: list[Keyframe]
    sheet: Path


def run(
    source: str,
    output_dir: Path,
    *,
    max_frames: int = DEFAULT_FRAMES,
    start: float = 0.0,
    end: float | None = None,
    on_status: Callable[[str], None] = lambda _: None,
) -> FrameSet:
    """Pick keyframes from a video URL or local file; save them and a contact sheet."""
    if not 1 <= max_frames <= MAX_FRAMES:
        raise TubeScribeError(f"max_frames must be between 1 and {MAX_FRAMES}.")
    if start < 0 or (end is not None and end <= start):
        raise TubeScribeError("The range needs 0 <= start < end.")

    if downloader.is_url(source):
        on_status("Downloading video (low resolution)")
        # kept in a cache folder, so a closer look at part of the video doesn't download it again
        video, info = downloader.download_video(source, output_dir / ".videos")
        title = info.get("title") or info.get("id", "video")
    else:
        video = Path(source).expanduser()
        if not video.is_file():
            raise TubeScribeError(f"File not found: {source}")
        title = video.stem

    on_status("Finding scene changes")
    times, thumbs, duration = scan(video, start, end)
    if not times:
        raise TubeScribeError(f"No frames after {timestamp(start)}: the video is shorter.")
    picked = [times[i] for i in pick(times, thumbs, max_frames)]

    on_status("Saving keyframes")
    folder = output_dir / f"{safe_filename(title)}_frames"
    folder.mkdir(parents=True, exist_ok=True)
    images = grab(video, picked)
    frames = []
    for time, image in zip(picked, images, strict=True):
        path = folder / f"{_stamp(time)}.jpg"
        _fit(image, FRAME_WIDTH).save(path, quality=85)
        frames.append(Keyframe(time, path))

    until = min(end, duration) if end is not None else duration
    sheet = folder / f"sheet_{_stamp(start)}_to_{_stamp(until)}.jpg"
    contact_sheet(images, picked).save(sheet, quality=80)
    return FrameSet(title, source, duration, start, until, frames, sheet)


def scan(
    video: Path, start: float = 0.0, end: float | None = None
) -> tuple[list[float], list[np.ndarray], float]:
    """Sample the picture every SAMPLE_INTERVAL seconds: times, thumbnails and duration."""
    import numpy as np

    times: list[float] = []
    thumbs: list[np.ndarray] = []
    with _open(video) as (container, stream):
        duration = _duration(container, stream)
        if start:
            container.seek(round(start / stream.time_base), stream=stream)
        next_time = start
        for frame in container.decode(stream):
            time = frame.time
            if time is None or time < next_time:
                continue
            if end is not None and time >= end:  # the range is [start, end)
                break
            gray = frame.reformat(width=THUMB_SIZE[0], height=THUMB_SIZE[1], format="gray")
            times.append(time)
            thumbs.append(gray.to_ndarray().astype(np.float32) / 255)
            next_time = time + SAMPLE_INTERVAL
    return times, thumbs, duration


def pick(times: list[float], thumbs: list[np.ndarray], max_frames: int) -> list[int]:
    """Indices of the frames to keep.

    The sampled range is split into `max_frames` equal slices, so the whole video is covered.
    Each slice contributes the middle of its longest shot (the samples between two cuts):
    steady shots are the clearest, while the moments around a cut are often transitions and
    title cards. Blank frames are skipped, and so is a frame that looks the same as one
    already kept.
    """
    import numpy as np

    if not times:
        return []
    change = [0.0] + [float(np.abs(b - a).mean()) for a, b in pairwise(thumbs)]
    width = (times[-1] - times[0]) / max_frames or 1.0
    shots: dict[int, list[list[int]]] = {}  # slice -> its shots, as lists of sample indices
    for i, time in enumerate(times):
        slot = min(int((time - times[0]) / width), max_frames - 1)
        if slot not in shots or change[i] >= CUT:
            shots.setdefault(slot, []).append([])
        if thumbs[i].std() >= BLANK:
            shots[slot][-1].append(i)

    kept: list[int] = []
    for slot in sorted(shots):
        longest = max(shots[slot], key=len)
        if not longest:
            continue  # nothing but blank frames in this slice
        i = longest[len(longest) // 2]
        if all(np.abs(thumbs[i] - thumbs[k]).mean() >= SAME_PICTURE for k in kept):
            kept.append(i)
    return kept or [len(times) // 2]  # blank all the way through: one frame shows that


def grab(video: Path, times: list[float]) -> list[Image]:
    """The frames at the given times (seconds), as RGB images."""
    images = []
    with _open(video) as (container, stream):
        for time in times:
            container.seek(round(time / stream.time_base), stream=stream)  # keyframe before it
            frame = None
            for frame in container.decode(stream):
                if frame.time is not None and frame.time >= time - 0.001:
                    break
            if frame is None:
                raise TubeScribeError(f"Could not read the frame at {timestamp(time)}.")
            images.append(frame.to_image())
    return images


def contact_sheet(images: list[Image], times: list[float]) -> Image:
    """Tile the frames left to right, top to bottom, each labelled with its time."""
    from PIL import Image as PILImage
    from PIL import ImageDraw, ImageFont

    tiles = [_fit(image, TILE_WIDTH) for image in images]
    tile_height = max(tile.height for tile in tiles)
    columns = min(SHEET_COLUMNS, len(tiles))
    rows = math.ceil(len(tiles) / columns)
    gap = 4
    size = (columns * (TILE_WIDTH + gap) - gap, rows * (tile_height + gap) - gap)
    sheet = PILImage.new("RGB", size, "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=20)
    for n, (tile, time) in enumerate(zip(tiles, times, strict=True)):
        x, y = (n % columns) * (TILE_WIDTH + gap), (n // columns) * (tile_height + gap)
        sheet.paste(tile, (x, y))
        left, top, right, bottom = draw.textbbox((x + 8, y + 6), timestamp(time), font=font)
        draw.rectangle((left - 4, top - 3, right + 4, bottom + 3), fill="black")
        draw.text((x + 8, y + 6), timestamp(time), fill="yellow", font=font)
    return sheet


def describe(frame_set: FrameSet) -> str:
    """The keyframes as Markdown text: what was picked, where the files are."""
    fs = frame_set
    rows = (f"| {n} | {timestamp(f.time)} | {f.path} |" for n, f in enumerate(fs.frames, 1))
    return "\n".join(
        [
            f"# Keyframes: {fs.title}",
            "",
            f"- **Source:** {fs.source}",
            f"- **Range:** {timestamp(fs.start)}–{timestamp(fs.end)} "
            f"of {timestamp(fs.duration)}",
            f"- **Frames:** {len(fs.frames)}, taken at scene changes, near-duplicates dropped",
            f"- **Contact sheet:** {fs.sheet} (all frames, left to right, top to bottom)",
            "",
            "| # | Time | File |",
            "| --- | --- | --- |",
            *rows,
            "",
        ]
    )


@contextmanager
def _open(video: Path) -> Iterator[tuple[Any, Any]]:
    import av

    try:
        container = av.open(str(video))
    except av.FFmpegError as exc:
        raise TubeScribeError(f"Can't read {video.name}: {exc}") from exc
    with container:
        if not container.streams.video:
            raise TubeScribeError(f"{video.name} has no video track.")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        yield container, stream


def _duration(container: Any, stream: Any) -> float:
    import av

    if container.duration is not None:
        return container.duration / av.time_base
    if stream.duration is not None:
        return float(stream.duration * stream.time_base)
    return 0.0


def _fit(image: Image, width: int) -> Image:
    if image.width <= width:
        return image
    return image.resize((width, round(image.height * width / image.width)))


def _stamp(seconds: float) -> str:
    """A file-name-safe time: 00-04-28.520"""
    return timestamp(seconds, srt=True).replace(":", "-").replace(",", ".")
