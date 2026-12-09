from types import SimpleNamespace

import av
import numpy as np
from typer.testing import CliRunner

from tubescribe import downloader, frames, pipeline
from tubescribe.cli import app
from tubescribe.models import Segment, Transcript

runner = CliRunner()


class FakeEngine:
    name = "fake"

    def transcribe(self, audio, language, on_progress=None):
        return [Segment(0, 1, f"audio from {audio.name}")], language or "en"


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "tubescribe" in result.stdout


def test_frames_command_prints_the_contact_sheet_path_unbroken(tmp_path, monkeypatch):
    sheet = tmp_path / ("long_folder_name" * 6) / "Talk_frames" / "sheet.jpg"  # > 80 columns
    frame_set = frames.FrameSet("Talk", "x.mp4", 9.0, 0.0, 9.0, [], sheet)
    monkeypatch.setattr(frames, "run", lambda source, output, **kw: frame_set)

    result = runner.invoke(app, ["frames", "x.mp4", "-n", "4", "-o", str(tmp_path)])

    assert result.exit_code == 0, result.stdout
    assert str(sheet) in result.stdout  # copyable: no line breaks inside the path


def test_local_file_is_transcribed_and_exported(tmp_path, monkeypatch):
    media = tmp_path / "lecture.mp4"
    media.write_bytes(b"")
    monkeypatch.setattr(pipeline, "create_engine", lambda backend, model: FakeEngine())

    out = tmp_path / "out"
    result = runner.invoke(
        app, ["transcribe", str(media), "-o", str(out), "-f", "txt", "-f", "srt"]
    )

    assert result.exit_code == 0, result.stdout
    assert (out / "lecture.txt").read_text(
        encoding="utf-8"
    ) == "[00:00:00] audio from lecture.mp4\n"
    assert (out / "lecture.srt").exists()


def test_local_file_coverage_uses_the_length_of_the_media(tmp_path, monkeypatch):
    media = tmp_path / "talk.wav"
    with av.open(str(media), "w") as container:  # 2 seconds of silence
        stream = container.add_stream("pcm_s16le", rate=8000)
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 16000), dtype=np.int16), layout="mono")
        frame.rate = 8000
        container.mux(stream.encode(frame))
        container.mux(stream.encode())
    monkeypatch.setattr(pipeline, "create_engine", lambda backend, model: FakeEngine())

    result = runner.invoke(app, ["transcribe", str(media), "-o", str(tmp_path / "out")])

    assert result.exit_code == 0, result.stdout
    markdown = (tmp_path / "out" / "talk.md").read_text(encoding="utf-8")
    assert "- **Speech coverage:** 50% of 00:00:02 (1 speech segment)" in markdown


def test_missing_file_shows_friendly_error():
    result = runner.invoke(app, ["transcribe", "nope.mp4"])
    assert result.exit_code == 1
    assert "File not found" in result.stdout


def test_audio_without_speech_shows_friendly_error(tmp_path, monkeypatch):
    media = tmp_path / "music.mp3"
    media.write_bytes(b"")
    silent = SimpleNamespace(
        name="fake", transcribe=lambda audio, language, on_progress: ([], None)
    )
    monkeypatch.setattr(pipeline, "create_engine", lambda backend, model: silent)

    result = runner.invoke(app, ["transcribe", str(media), "-o", str(tmp_path / "out")])

    assert result.exit_code == 1
    assert "No speech detected" in result.stdout
    assert not (tmp_path / "out").exists()


def test_url_uses_subtitles_before_whisper(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "fetch_info", lambda url: {"title": "Talk"})
    monkeypatch.setattr(
        downloader,
        "fetch_subtitles",
        lambda info, lang: Transcript("Talk", [Segment(0, 1, "subbed")], "ja", "subtitles"),
    )

    def fail(*_):
        raise AssertionError("audio must not be downloaded when subtitles exist")

    monkeypatch.setattr(downloader, "download_audio", fail)

    result = runner.invoke(app, ["transcribe", "https://youtu.be/x", "-o", str(tmp_path)])
    assert result.exit_code == 0, result.stdout
    assert "from subtitles" in result.stdout
    assert "subbed" in (tmp_path / "Talk.md").read_text(encoding="utf-8")


def test_url_falls_back_to_whisper(tmp_path, monkeypatch):
    audio = tmp_path / "abc.webm"
    monkeypatch.setattr(
        downloader,
        "fetch_info",
        lambda url: {"title": "Talk", "description": "About AI", "duration": 4},
    )
    monkeypatch.setattr(downloader, "fetch_subtitles", lambda info, lang: None)
    monkeypatch.setattr(downloader, "download_audio", lambda url, workdir: audio)
    monkeypatch.setattr(pipeline, "create_engine", lambda backend, model: FakeEngine())

    result = runner.invoke(
        app, ["transcribe", "https://youtu.be/x", "-o", str(tmp_path), "-l", "ja"]
    )
    assert result.exit_code == 0, result.stdout
    assert "from whisper" in result.stdout
    assert "language: ja" in result.stdout
    markdown = (tmp_path / "Talk.md").read_text(encoding="utf-8")
    assert "```text\nAbout AI\n```" in markdown
    assert "- **Speech coverage:** 25% of 00:00:04 (1 speech segment)" in markdown
