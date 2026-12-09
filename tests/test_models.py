import pytest

from tubescribe.models import Segment, Transcript


def coverage(segments, duration=100.0):
    return Transcript("t", [Segment(*s, "x") for s in segments], duration=duration).coverage()


def test_coverage_merges_overlapping_segments_and_finds_the_longest_gap():
    c = coverage([(0, 10), (5, 20), (30, 40), (90, 100)])
    assert c.speech == 40  # 0-20, 30-40 and 90-100: the overlap counts once
    assert (c.segments, c.first, c.gap) == (4, 0, (40, 90))
    assert c.ratio == pytest.approx(0.4)


def test_coverage_counts_silence_before_the_first_and_after_the_last_segment():
    assert coverage([(95.5, 98)]).gap == (0, 95.5)
    assert coverage([(0, 5), (6, 10)]).gap == (10, 100)


def test_coverage_ignores_times_past_the_end_of_the_video():
    c = coverage([(90, 120), (150, 160)])
    assert (c.speech, c.gap) == (10, (0, 90))


def test_coverage_is_unknown_without_a_duration_or_speech():
    assert coverage([(0, 10)], duration=None) is None
    assert coverage([]) is None


@pytest.mark.parametrize(
    ("segments", "duration", "low", "sparse"),
    [
        ([(268, 280)], 280, True, True),  # music video: one line at the end
        ([(0, 20), (30, 45)], 100, True, True),  # 35% speech, no silent minute
        ([(0, 25), (35, 60)], 100, False, False),  # exactly half
        ([(0, 600), (660, 1200)], 1200, True, False),  # a lecture with a silent one-minute demo
        ([(0, 600), (659, 1200)], 1200, False, False),
    ],
)
def test_coverage_is_low_with_little_speech_or_a_silent_minute(segments, duration, low, sparse):
    c = coverage(segments, duration)
    assert (c.is_low, c.is_sparse) == (low, sparse)
