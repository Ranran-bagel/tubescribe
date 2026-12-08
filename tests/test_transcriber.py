import sys
from types import SimpleNamespace

import faster_whisper
import numpy as np
import pytest
from faster_whisper import vad

from tubescribe import transcriber
from tubescribe.config import Backend
from tubescribe.errors import TubeScribeError
from tubescribe.models import Segment
from tubescribe.transcriber import (
    SAMPLE_RATE,
    FasterWhisperEngine,
    MlxWhisperEngine,
    resolve_backend,
)


def test_auto_prefers_mlx_when_available(monkeypatch):
    monkeypatch.setattr(transcriber, "mlx_available", lambda: True)
    assert resolve_backend(Backend.AUTO) is Backend.MLX


def test_auto_falls_back_to_faster_whisper(monkeypatch):
    monkeypatch.setattr(transcriber, "mlx_available", lambda: False)
    assert resolve_backend(Backend.AUTO) is Backend.FASTER_WHISPER


def test_explicit_mlx_without_support_errors(monkeypatch):
    monkeypatch.setattr(transcriber, "mlx_available", lambda: False)
    with pytest.raises(TubeScribeError):
        resolve_backend(Backend.MLX)


def test_mlx_repo_mapping():
    assert MlxWhisperEngine.repo_for("small") == "mlx-community/whisper-small-mlx"
    assert MlxWhisperEngine.repo_for("turbo") == "mlx-community/whisper-large-v3-turbo"
    assert MlxWhisperEngine.repo_for("me/custom") == "me/custom"
    with pytest.raises(TubeScribeError):
        MlxWhisperEngine.repo_for("huge")


def test_faster_whisper_engine_converts_segments_and_reports_progress(tmp_path):
    fake_segments = [
        SimpleNamespace(start=0.0, end=1.0, text=" hi "),
        SimpleNamespace(start=1.0, end=2.0, text=" there"),
    ]
    fake_model = SimpleNamespace(
        transcribe=lambda *a, **kw: (
            iter(fake_segments),
            SimpleNamespace(language="en", duration=2.0),
        )
    )
    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)  # skip model loading
    engine._model = fake_model

    progress = []
    segments, language = engine.transcribe(
        tmp_path / "a.mp3", None, lambda d, t: progress.append(d)
    )

    assert language == "en"
    assert [s.text for s in segments] == ["hi", "there"]
    assert progress == [1.0, 2.0]


def mlx_engine(monkeypatch, speech, whisper_segments):
    """An MLX engine over 30 s of audio in which the VAD finds `speech` [(start, end), ...]."""
    monkeypatch.setattr(
        faster_whisper,
        "decode_audio",
        lambda path, sampling_rate: np.zeros(30 * SAMPLE_RATE, dtype=np.float32),
    )
    monkeypatch.setattr(
        vad,
        "get_speech_timestamps",
        lambda audio, **kw: [
            {"start": start * SAMPLE_RATE, "end": end * SAMPLE_RATE} for start, end in speech
        ],
    )
    calls = []

    def fake_transcribe(audio, **kw):
        calls.append((audio, kw))
        return {"segments": whisper_segments, "language": kw["language"] or "en"}

    monkeypatch.setitem(sys.modules, "mlx_whisper", SimpleNamespace(transcribe=fake_transcribe))
    return MlxWhisperEngine("small"), calls


def test_mlx_transcribes_only_speech_and_restores_original_times(tmp_path, monkeypatch):
    # Whisper sees 5 s of speech-only audio: [10, 12] then [20, 23] of the original
    engine, calls = mlx_engine(
        monkeypatch,
        speech=[(10, 12), (20, 23)],
        whisper_segments=[
            {"start": 0.0, "end": 2.0, "text": " first "},
            {"start": 2.0, "end": 5.0, "text": " second"},
        ],
    )

    progress = []
    segments, language = engine.transcribe(
        tmp_path / "a.mp3", "ja", lambda d, t: progress.append(d)
    )

    audio, kw = calls[0]
    assert len(audio) == 5 * SAMPLE_RATE
    assert kw["language"] == "ja"
    assert segments == [Segment(10.0, 12.0, "first"), Segment(20.0, 23.0, "second")]
    assert language == "ja"
    assert progress == [23.0]


def test_mlx_skips_whisper_when_there_is_no_speech(tmp_path, monkeypatch):
    engine, calls = mlx_engine(monkeypatch, speech=[], whisper_segments=[])

    assert engine.transcribe(tmp_path / "a.mp3", None) == ([], None)
    assert calls == []
