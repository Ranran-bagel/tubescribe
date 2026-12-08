"""End-to-end tests through a real in-memory MCP client (no network, no models)."""

import pytest
from mcp.client import Client

from tubescribe import downloader, mcp_server, pipeline
from tubescribe.models import Segment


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
async def test_lists_both_tools():
    async with Client(mcp_server.server) as client:
        names = {tool.name for tool in (await client.list_tools()).tools}
    assert names == {"transcribe", "video_info"}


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
async def test_errors_are_reported_to_the_client():
    async with Client(mcp_server.server) as client:
        result = await client.call_tool("transcribe", {"source": "/no/such/file.mp4"})
    assert result.is_error
    assert "File not found" in result.content[0].text
