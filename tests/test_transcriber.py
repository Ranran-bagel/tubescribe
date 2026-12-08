from types import SimpleNamespace

import pytest

from tubescribe import transcriber
from tubescribe.config import Backend
from tubescribe.errors import TubeScribeError
from tubescribe.transcriber import FasterWhisperEngine, MlxWhisperEngine, resolve_backend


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
