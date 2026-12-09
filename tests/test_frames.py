"""Keyframes on tiny videos made on the fly with PyAV (no network)."""

from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

from tubescribe import downloader, frames
from tubescribe.errors import TubeScribeError

RED, GREEN, BLUE = (255, 0, 0), (0, 255, 0), (0, 0, 255)


def make_video(path: Path, scenes=(RED, GREEN, BLUE), fps=10) -> Path:
    """One second per scene: its color with a white patch in the corner (not a blank frame)."""
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 160, 90, "yuv420p"
        for color in scenes:
            pixels = np.full((90, 160, 3), color, dtype=np.uint8)
            pixels[:30, :50] = 255
            for _ in range(fps):
                container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        container.mux(stream.encode())
    return path


def main_color(path: Path) -> tuple[int, int, int]:
    """The pure color closest to an image's center pixel."""
    pixel = Image.open(path).convert("RGB").getpixel((80, 45))
    return min(
        (RED, GREEN, BLUE), key=lambda c: sum(abs(a - b) for a, b in zip(c, pixel, strict=True))
    )


@pytest.fixture
def video(tmp_path):
    return make_video(tmp_path / "scenes.mp4")


def test_scan_samples_the_picture_every_half_second(video):
    times, thumbs, duration = frames.scan(video)
    assert times == pytest.approx([0, 0.5, 1, 1.5, 2, 2.5])
    assert thumbs[0].shape == (36, 64)
    assert duration == pytest.approx(3, abs=0.2)


def test_run_saves_one_frame_per_scene_and_a_contact_sheet(video, tmp_path):
    frame_set = frames.run(str(video), tmp_path / "out", max_frames=3)

    assert [main_color(f.path) for f in frame_set.frames] == [RED, GREEN, BLUE]
    assert all(0 <= f.time <= 3 for f in frame_set.frames)
    assert frame_set.sheet.parent == tmp_path / "out" / "scenes_frames"
    with Image.open(frame_set.sheet) as sheet:  # 3 tiles in a row, 4 px apart
        assert sheet.size == (3 * frames.TILE_WIDTH + 2 * 4, 90)


def test_run_looks_only_at_the_requested_range(video, tmp_path):
    frame_set = frames.run(str(video), tmp_path / "out", start=1, end=2)
    assert {main_color(f.path) for f in frame_set.frames} == {GREEN}
    assert (frame_set.start, frame_set.end) == (1, 2)


def picture(seed: int) -> np.ndarray:
    """A random grayscale thumbnail: not blank, and unlike any other seed's."""
    return np.random.default_rng(seed).random((36, 64), dtype=np.float32)


BLACK = np.zeros((36, 64), dtype=np.float32)


def test_pick_drops_frames_that_look_the_same():
    times = [i * 0.5 for i in range(20)]
    assert frames.pick(times, [picture(0)] * 20, max_frames=8) == [1]


def test_pick_skips_a_black_intro_even_when_it_is_the_longest_shot():
    times = [i * 0.5 for i in range(10)]
    assert frames.pick(times, [BLACK] * 6 + [picture(0)] * 4, max_frames=1) == [8]


def test_pick_takes_the_middle_of_the_longest_shot_not_a_title_card():
    times = [i * 0.5 for i in range(10)]
    title_card, shot = [picture(1)] * 2, [picture(2)] * 8
    assert frames.pick(times, title_card + shot, max_frames=1) == [6]


def test_pick_still_shows_one_frame_of_a_blank_video():
    times = [i * 0.5 for i in range(6)]
    assert frames.pick(times, [BLACK] * 6, max_frames=3) == [3]


def test_describe_lists_times_and_files(video, tmp_path):
    frame_set = frames.run(str(video), tmp_path / "out", max_frames=3)
    text = frames.describe(frame_set)
    assert str(frame_set.sheet) in text
    assert f"| 3 | 00:00:02 | {frame_set.frames[2].path} |" in text


def test_urls_are_downloaded_into_a_reusable_cache(video, tmp_path, monkeypatch):
    calls = []

    def fake_download(url, workdir):
        calls.append(workdir)
        return video, {"title": "Talk"}

    monkeypatch.setattr(downloader, "download_video", fake_download)
    frame_set = frames.run("https://youtu.be/x", tmp_path / "out", max_frames=2)

    assert calls == [tmp_path / "out" / ".videos"]
    assert frame_set.title == "Talk"
    assert frame_set.sheet.parent.name == "Talk_frames"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_frames": 0}, "max_frames"),
        ({"max_frames": frames.MAX_FRAMES + 1}, "max_frames"),
        ({"start": 2, "end": 1}, "start < end"),
        ({"start": 10}, "shorter"),
    ],
)
def test_run_rejects_bad_requests(video, tmp_path, kwargs, message):
    with pytest.raises(TubeScribeError, match=message):
        frames.run(str(video), tmp_path / "out", **kwargs)


def test_audio_only_files_are_rejected(tmp_path):
    audio = tmp_path / "talk.wav"
    with av.open(str(audio), "w") as container:
        stream = container.add_stream("pcm_s16le", rate=8000)
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 800), dtype=np.int16), layout="mono")
        frame.rate = 8000
        container.mux(stream.encode(frame))
        container.mux(stream.encode())

    with pytest.raises(TubeScribeError, match="no video track"):
        frames.run(str(audio), tmp_path / "out")
