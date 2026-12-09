import json

import pytest

from tubescribe.config import Format
from tubescribe.exporter import (
    export,
    safe_filename,
    timestamp,
    to_json,
    to_markdown,
    to_srt,
    to_txt,
)
from tubescribe.models import Segment, Transcript


@pytest.fixture
def transcript():
    return Transcript(
        title="Lecture 1: Intro / 概要",
        segments=[
            Segment(0.0, 2.5, "Hello."),
            Segment(2.5, 5.0, "Welcome."),
            Segment(65.25, 70.0, "Next topic."),
        ],
        language="en",
        source="https://example.com/v",
    )


def test_timestamp():
    assert timestamp(3725.5) == "01:02:05"
    assert timestamp(3725.5, srt=True) == "01:02:05,500"
    assert timestamp(0.9996, srt=True) == "00:00:01,000"


def test_txt(transcript):
    assert to_txt(transcript).splitlines()[2] == "[00:01:05] Next topic."


def test_srt(transcript):
    blocks = to_srt(transcript).strip().split("\n\n")
    assert len(blocks) == 3
    assert blocks[0] == "1\n00:00:00,000 --> 00:00:02,500\nHello."


def test_json_round_trip(transcript):
    data = json.loads(to_json(transcript))
    assert data["title"] == transcript.title
    assert data["segments"][2] == {"start": 65.25, "end": 70.0, "text": "Next topic."}


def test_markdown_groups_by_minute(transcript):
    md = to_markdown(transcript)
    assert md.startswith("# Lecture 1: Intro / 概要")
    assert "## [00:00:00]\n\nHello. Welcome." in md
    assert "## [00:01:05]\n\nNext topic." in md


def test_markdown_shows_the_description_verbatim_before_the_transcript(transcript):
    transcript.description = "Top 5 gadgets:\n5. Bracelet\n# not a heading\n"
    md = to_markdown(transcript)
    assert "## Description\n\n```text\nTop 5 gadgets:\n5. Bracelet\n# not a heading\n```\n" in md
    assert md.index("## Description") < md.index("## [00:00:00]")


def test_markdown_has_no_description_section_without_one(transcript):
    assert "## Description" not in to_markdown(transcript)


@pytest.mark.parametrize(
    ("origin", "line"),
    [
        (
            "subtitles",  # a gap in subtitles is only a gap in captions, not proof of silence
            "- **Subtitle coverage:** 4% of 00:04:40 (2 subtitle cues), first subtitles at "
            "00:04:28, longest gap without subtitles 00:00:00–00:04:28\n",
        ),
        (
            "whisper",
            "- **Speech coverage:** 4% of 00:04:40 (2 speech segments), first speech at "
            "00:04:28, longest gap without speech 00:00:00–00:04:28\n",
        ),
    ],
)
def test_markdown_shows_how_much_of_the_video_the_transcript_covers(transcript, origin, line):
    transcript.origin, transcript.duration = origin, 280.0
    transcript.segments = [Segment(268.0, 275.0, "Thanks for"), Segment(275.0, 280.0, "watching.")]
    assert line in to_markdown(transcript)


def test_markdown_has_no_coverage_line_without_the_video_length(transcript):
    assert "coverage" not in to_markdown(transcript)


def test_safe_filename_keeps_unicode():
    assert safe_filename("Lecture 1: Intro / 概要") == "Lecture_1_Intro_概要"
    assert safe_filename("///") == "transcript"


@pytest.mark.parametrize("fmt", list(Format))
def test_export_writes_every_format(tmp_path, transcript, fmt):
    path = export(transcript, fmt, tmp_path / "out")
    assert path.suffix == f".{fmt.value}"
    assert path.read_text(encoding="utf-8")
