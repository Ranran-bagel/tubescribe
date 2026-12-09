"""End-to-end tests through a real in-memory MCP client (no network, no models)."""

import json
from types import SimpleNamespace

import pytest
from mcp.client import Client
from PIL import Image

from tubescribe import downloader, frames, mcp_server, pipeline
from tubescribe.models import Segment, Transcript


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeEngine:
    name = "fake"

    def transcribe(self, audio, language, on_progress=None):
        segments = [Segment(0, 5, "First."), Segment(5, 10, "Second.")]
        for s in segments:
            on_progress(s.end, 10.0)
        return segments, "ja"


@pytest.fixture(autouse=True)
def fakes(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_server, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(pipeline, "create_engine", lambda backend, model: FakeEngine())
    monkeypatch.setattr(
        downloader,
        "fetch_info",
        lambda url: {
            "title": "Lecture",
            "description": "Week 1 of the course",
            "duration": 600,
            "subtitles": {"ja": [], "en": []},
        },
    )


@pytest.mark.anyio
async def test_lists_all_tools():
    async with Client(mcp_server.server) as client:
        names = {tool.name for tool in (await client.list_tools()).tools}
    assert names == {"transcribe", "video_info", "video_frames"}


@pytest.mark.anyio
async def test_video_info():
    async with Client(mcp_server.server) as client:
        result = await client.call_tool("video_info", {"url": "https://youtu.be/x"})
    assert result.structured_content["title"] == "Lecture"
    assert result.structured_content["subtitle_languages"] == ["en", "ja"]
    assert result.structured_content["description"] == "Week 1 of the course"


@pytest.mark.anyio
async def test_transcribe_local_file_streams_progress_and_saves(tmp_path):
    media = tmp_path / "talk.mp4"
    media.write_bytes(b"")
    progress = []

    async def on_progress(done, total, message):
        progress.append((done, total, message))

    async with Client(mcp_server.server) as client:
        result = await client.call_tool(
            "transcribe", {"source": str(media)}, progress_callback=on_progress
        )

    text = result.content[0].text
    assert not result.is_error
    assert "# talk" in text and "First. Second." in text
    assert (tmp_path / "out" / "talk.md").exists()
    assert (10.0, 10.0, "Transcribing") in progress


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("length", "hint"),
    [
        (600.0, "> **Speech coverage is low:** 2% of 00:10:00 (2 speech segments)"),
        (10.0, None),  # speech all the way through
        (None, None),  # unknown length
    ],
)
async def test_transcribe_points_to_video_frames_when_speech_is_sparse(
    tmp_path, monkeypatch, length, hint
):
    media = tmp_path / "talk.mp4"
    media.write_bytes(b"")
    monkeypatch.setattr(pipeline, "_media_duration", lambda path: length)

    async with Client(mcp_server.server) as client:
        result = await client.call_tool("transcribe", {"source": str(media)})

    text = result.content[0].text
    if hint:
        assert text.startswith(hint)  # first thing the client reads
        call = json.dumps({"source": str(media), "max_frames": 12})  # one call, whole video
        assert f"Call this next: `video_frames` {call}" in text
        assert "use_subtitles" not in text  # Whisper already listened
    else:
        assert "is low" not in text and "video_frames" not in text


@pytest.mark.anyio
async def test_one_long_gap_gets_a_video_frames_call_for_just_that_gap(tmp_path, monkeypatch):
    media = tmp_path / "lecture.mp4"
    media.write_bytes(b"")
    talk = [Segment(0, 600, "Intro."), Segment(660, 1200, "As you saw in the demo...")]
    engine = SimpleNamespace(
        name="fake", transcribe=lambda audio, language, on_progress: (talk, "en")
    )
    monkeypatch.setattr(pipeline, "create_engine", lambda backend, model: engine)
    monkeypatch.setattr(pipeline, "_media_duration", lambda path: 1200.0)

    async with Client(mcp_server.server) as client:
        result = await client.call_tool("transcribe", {"source": str(media)})

    call = json.dumps({"source": str(media), "start": 600, "end": 660, "max_frames": 12})
    assert f"Call this next: `video_frames` {call}" in result.content[0].text


@pytest.mark.anyio
async def test_sparse_subtitles_also_suggest_letting_whisper_listen(monkeypatch):
    subtitles = Transcript(
        "Gadgets", [Segment(268, 280, "Subscribe!")], "en", "subtitles", duration=280.0
    )
    monkeypatch.setattr(downloader, "fetch_subtitles", lambda info, language: subtitles)

    async with Client(mcp_server.server) as client:
        result = await client.call_tool("transcribe", {"source": "https://youtu.be/x"})

    text = result.content[0].text
    assert text.startswith("> **Subtitle coverage is low:** 4% of 00:04:40 (1 subtitle cue)")
    assert '`video_frames` {"source": "https://youtu.be/x", "max_frames": 12}' in text
    assert "`transcribe` with use_subtitles=false" in text
    assert "without speech" not in text  # the subtitles can't tell


@pytest.mark.anyio
async def test_errors_are_reported_to_the_client():
    async with Client(mcp_server.server) as client:
        result = await client.call_tool("transcribe", {"source": "/no/such/file.mp4"})
    assert result.is_error
    assert "File not found" in result.content[0].text


@pytest.mark.anyio
async def test_video_frames_returns_text_and_the_contact_sheet(tmp_path, monkeypatch):
    sheet = tmp_path / "sheet.jpg"
    Image.new("RGB", (8, 8), "red").save(sheet)
    frame_set = frames.FrameSet(
        title="Lecture",
        source="https://youtu.be/x",
        duration=60.0,
        start=0.0,
        end=60.0,
        frames=[frames.Keyframe(5.0, tmp_path / "00-00-05.000.jpg")],
        sheet=sheet,
    )
    requests = []

    def fake_run(source, output_dir, **kw):
        requests.append(kw)
        return frame_set

    monkeypatch.setattr(frames, "run", fake_run)
    async with Client(mcp_server.server) as client:
        result = await client.call_tool(
            "video_frames", {"source": "https://youtu.be/x", "max_frames": 4, "start": 30}
        )

    text, image = result.content
    assert requests[0]["max_frames"] == 4 and requests[0]["start"] == 30
    assert text.type == "text"
    assert str(sheet) in text.text and "| 1 | 00:00:05 |" in text.text  # text-only fallback
    assert image.type == "image" and image.mime_type == "image/jpeg"


@pytest.mark.anyio
async def test_video_frames_lets_the_client_choose_how_many_frames():
    async with Client(mcp_server.server) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    schema = tools["video_frames"].input_schema["properties"]["max_frames"]
    assert (schema["default"], schema["minimum"], schema["maximum"]) == (8, 1, 16)
    assert "Read the transcript first" in tools["video_frames"].description
    assert "coverage line" in tools["video_frames"].description


@pytest.mark.anyio
async def test_video_frames_reports_bad_requests():
    async with Client(mcp_server.server) as client:
        result = await client.call_tool("video_frames", {"source": "x.mp4", "max_frames": 99})
    assert result.is_error
    assert "max_frames" in result.content[0].text
