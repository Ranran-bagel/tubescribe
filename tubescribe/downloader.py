"""Fetch video metadata, existing subtitles and audio with yt-dlp."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from tubescribe.errors import TubeScribeError
from tubescribe.models import Segment, Transcript

_TIMESTAMP = r"(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})"
_CUE_LINE = re.compile(rf"{_TIMESTAMP}\s+-->\s+{_TIMESTAMP}")
_TAG = re.compile(r"<[^>]+>")
# Sound descriptions such as "[Music]", "(phone rings)", "（拍手）" and "♪": not speech
_SOUND = re.compile(r"\[[^\]]*\]|\([^)]*\)|（[^）]*）|【[^】]*】|[♪♫♬]")


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def fetch_info(url: str) -> dict[str, Any]:
    """Return yt-dlp's metadata dict for a single video (no download)."""
    return _run_ytdlp(url, {"skip_download": True}, download=False)


def fetch_subtitles(info: dict[str, Any], language: str | None) -> Transcript | None:
    """Return a transcript from uploader-provided subtitles, or None if there are none.

    Auto-generated captions are deliberately ignored: Whisper is usually more accurate.
    """
    tracks: dict[str, list[dict[str, Any]]] = info.get("subtitles") or {}
    lang = pick_language(list(tracks), language or info.get("language"))
    if lang is None:
        return None

    vtt = next((t for t in tracks[lang] if t.get("ext") == "vtt"), None)
    if vtt is None:
        return None

    import yt_dlp

    with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
        raw = ydl.urlopen(vtt["url"]).read().decode("utf-8")

    segments = parse_vtt(raw)
    if not segments:  # e.g. only "[Music]" cues: let Whisper listen instead
        return None
    return Transcript(
        title=info.get("title") or info.get("id", "video"),
        segments=segments,
        language=lang,
        origin="subtitles",
        source=info.get("webpage_url", ""),
        description=info.get("description") or "",
        duration=info.get("duration"),
    )


def download_audio(url: str, workdir: Path) -> Path:
    """Download the best audio-only stream; no re-encoding needed for Whisper."""
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(workdir / "%(id)s.%(ext)s"),
    }
    info = _run_ytdlp(url, opts, download=True)
    return Path(info["requested_downloads"][0]["filepath"])


def download_video(url: str, workdir: Path) -> tuple[Path, dict[str, Any]]:
    """Download a low-resolution video-only stream for keyframes; reuse it if already there."""
    opts = {
        # 480p keeps on-screen text legible; H.264 (avc1) decodes fastest
        "format": "bv*[height<=480][vcodec^=avc1]/bv*[height<=480]/b[height<=480]/wv*/w",
        "outtmpl": str(workdir / "%(id)s.%(ext)s"),
    }
    info = _run_ytdlp(url, opts, download=True)
    return Path(info["requested_downloads"][0]["filepath"]), info


def pick_language(available: list[str], preferred: str | None) -> str | None:
    """Choose a subtitle track: exact match, then same base language (ja ~ ja-JP)."""
    if not available:
        return None
    if preferred is None:
        return available[0]

    base = preferred.split("-")[0].lower()
    for lang in available:
        if lang.lower() == preferred.lower():
            return lang
    for lang in available:
        if lang.split("-")[0].lower() == base:
            return lang
    return None


def parse_vtt(content: str) -> list[Segment]:
    """Parse WebVTT into segments, stripping markup, repeated lines and sound-only cues.

    A cue that mixes speech and a sound description, like "(laughs) Sure.", is kept as is:
    parentheses inside speech can be real content.
    """
    segments: list[Segment] = []
    for block in re.split(r"\n\s*\n", content.replace("\r\n", "\n")):
        lines = block.strip().split("\n")
        cue_index = next((i for i, line in enumerate(lines) if _CUE_LINE.search(line)), None)
        if cue_index is None:
            continue  # header, NOTE or STYLE block

        match = _CUE_LINE.search(lines[cue_index])
        assert match is not None
        start, end = _seconds(match.groups()[:4]), _seconds(match.groups()[4:])
        text = " ".join(_TAG.sub("", line).strip() for line in lines[cue_index + 1 :]).strip()

        if _is_speech(text) and not (segments and segments[-1].text == text):
            segments.append(Segment(start, end, text))
    return segments


def _is_speech(text: str) -> bool:
    """False for empty cues and cues that only describe sounds, like "(phone rings)"."""
    return re.search(r"\w", _SOUND.sub("", text)) is not None


def _seconds(parts: tuple[str | None, ...]) -> float:
    hours, minutes, seconds, millis = (int(p or 0) for p in parts)
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


class _SilentLogger:
    """yt-dlp prints errors itself; we re-raise them as TubeScribeError instead."""

    def debug(self, msg: str) -> None: ...
    def warning(self, msg: str) -> None: ...
    def error(self, msg: str) -> None: ...


def _run_ytdlp(url: str, opts: dict[str, Any], *, download: bool) -> dict[str, Any]:
    import yt_dlp

    base = {"quiet": True, "no_warnings": True, "noplaylist": True, "logger": _SilentLogger()}
    try:
        with yt_dlp.YoutubeDL(base | opts) as ydl:
            return ydl.sanitize_info(ydl.extract_info(url, download=download))
    except yt_dlp.utils.DownloadError as exc:
        raise TubeScribeError(f"yt-dlp failed: {exc}") from exc
