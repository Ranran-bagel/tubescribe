import io

import pytest
import yt_dlp

from tubescribe import downloader
from tubescribe.downloader import is_url, parse_vtt, pick_language

VTT = """WEBVTT
Kind: captions
Language: ja

NOTE this is a comment

1
00:00:01.000 --> 00:00:03.500 align:start position:0%
<c>こんにちは</c>

00:00:03.500 --> 00:00:05.000
こんにちは

01:00:05.250 --> 01:00:07.000
second line
continues here
"""


def test_parse_vtt_strips_markup_dedupes_and_parses_hours():
    segments = parse_vtt(VTT)
    assert [s.text for s in segments] == ["こんにちは", "second line continues here"]
    assert segments[0].start == 1.0
    assert segments[0].end == 3.5
    assert segments[1].start == pytest.approx(3605.25)


# Shaped like real uploader captions of a music-heavy video: sound cues, then speech
SOUND_VTT = """WEBVTT

00:00:00.000 --> 00:00:01.840
[intro music]

00:00:07.040 --> 00:01:02.000
(happy up-beat music)

00:01:03.000 --> 00:01:05.000
♪～

00:01:06.000 --> 00:01:07.000
（拍手）

00:01:08.000 --> 00:01:09.000
[Music] ♪

00:04:28.520 --> 00:04:30.520
Welcome back.

00:04:31.140 --> 00:04:31.820
(laughs) That was close.

00:04:32.000 --> 00:04:33.000
（笑）そうですね
"""


def test_parse_vtt_drops_sound_only_cues_and_keeps_speech():
    segments = parse_vtt(SOUND_VTT)
    assert [s.text for s in segments] == [
        "Welcome back.",
        "(laughs) That was close.",
        "（笑）そうですね",
    ]
    assert segments[0].start == pytest.approx(268.52)


def test_parse_vtt_handles_windows_newlines():
    assert len(parse_vtt(VTT.replace("\n", "\r\n"))) == 2


@pytest.mark.parametrize(
    ("available", "preferred", "expected"),
    [
        (["en", "ja"], "ja", "ja"),
        (["en-US", "ja-JP"], "ja", "ja-JP"),
        (["ja-JP"], "ja-jp", "ja-JP"),
        (["en"], "ja", None),
        (["en", "ja"], None, "en"),
        ([], "ja", None),
    ],
)
def test_pick_language(available, preferred, expected):
    assert pick_language(available, preferred) == expected


def test_is_url():
    assert is_url("https://www.youtube.com/watch?v=abc")
    assert not is_url("lecture.mp4")


def test_fetch_subtitles_keeps_the_video_description_and_length(monkeypatch):
    class FakeYDL:
        def __init__(self, params): ...
        def __enter__(self):
            return self

        def __exit__(self, *exc): ...
        def urlopen(self, url):
            return self  # the response: only read() is used

        def read(self):
            return VTT.encode()

    monkeypatch.setattr("yt_dlp.YoutubeDL", FakeYDL)
    info = {
        "title": "t",
        "description": "Top 5 gadgets",
        "duration": 280,
        "subtitles": {"ja": [{"ext": "vtt", "url": "x"}]},
    }
    transcript = downloader.fetch_subtitles(info, "ja")
    assert (transcript.description, transcript.duration) == ("Top 5 gadgets", 280)


def test_fetch_subtitles_returns_none_without_manual_tracks():
    info = {"title": "t", "subtitles": {}, "automatic_captions": {"ja": [{"ext": "vtt"}]}}
    assert downloader.fetch_subtitles(info, "ja") is None


def test_fetch_subtitles_requires_vtt_track():
    info = {"title": "t", "subtitles": {"ja": [{"ext": "srv3", "url": "x"}]}}
    assert downloader.fetch_subtitles(info, "ja") is None


def test_fetch_subtitles_with_only_sound_cues_falls_back_to_whisper(monkeypatch):
    class FakeYDL:
        def __init__(self, params): ...
        def __enter__(self):
            return self

        def __exit__(self, *exc): ...
        def urlopen(self, url):
            return io.BytesIO(b"WEBVTT\n\n00:00:00.000 --> 00:04:40.000\n[Music]\n")

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    info = {"title": "t", "subtitles": {"en": [{"ext": "vtt", "url": "x"}]}}
    assert downloader.fetch_subtitles(info, "en") is None
