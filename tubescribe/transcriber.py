"""Speech-to-text backends behind one small interface."""

from __future__ import annotations

import importlib.util
import platform
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from tubescribe.config import Backend
from tubescribe.errors import TubeScribeError
from tubescribe.models import Segment

# (seconds transcribed, total seconds)
ProgressCallback = Callable[[float, float], None]

SAMPLE_RATE = 16_000  # Whisper and Silero VAD both work on 16 kHz mono


class Engine(Protocol):
    name: str

    def transcribe(
        self, audio: Path, language: str | None, on_progress: ProgressCallback | None = None
    ) -> tuple[list[Segment], str | None]:
        """Return the segments and the detected (or given) language.

        No segments means no speech was found, e.g. a music-only video.
        """
        ...


class FasterWhisperEngine:
    """CTranslate2 Whisper on CPU. Runs everywhere; INT8 keeps it fast and light."""

    name = "faster-whisper"

    def __init__(self, model: str) -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(model, device="cpu", compute_type="int8")

    def transcribe(self, audio, language, on_progress=None):
        segments, info = self._model.transcribe(
            str(audio), language=language, beam_size=5, vad_filter=True
        )
        result = []
        for s in segments:  # a lazy generator: transcription happens while iterating
            result.append(Segment(s.start, s.end, s.text.strip()))
            if on_progress:
                on_progress(s.end, info.duration)
        return result, info.language


class MlxWhisperEngine:
    """Whisper on the Apple Silicon GPU via MLX. Much faster for medium/large models."""

    name = "mlx"
    REPOS = {
        "tiny": "mlx-community/whisper-tiny-mlx",
        "base": "mlx-community/whisper-base-mlx",
        "small": "mlx-community/whisper-small-mlx",
        "medium": "mlx-community/whisper-medium-mlx",
        "large-v3": "mlx-community/whisper-large-v3-mlx",
        "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
        "turbo": "mlx-community/whisper-large-v3-turbo",
    }

    def __init__(self, model: str) -> None:
        self._repo = self.repo_for(model)

    @classmethod
    def repo_for(cls, model: str) -> str:
        if "/" in model:  # already a Hugging Face repo id
            return model
        if model not in cls.REPOS:
            raise TubeScribeError(
                f"Unknown MLX model '{model}'. Choose from: {', '.join(cls.REPOS)}"
            )
        return cls.REPOS[model]

    def transcribe(self, audio, language, on_progress=None):
        import mlx_whisper
        import numpy as np
        from faster_whisper import decode_audio
        from faster_whisper.vad import SpeechTimestampsMap, get_speech_timestamps

        # Whisper makes up text over music and silence ("Thanks for watching!"), so it only
        # gets the speech, found by the same Silero VAD that faster-whisper's vad_filter uses.
        samples = decode_audio(str(audio), sampling_rate=SAMPLE_RATE)
        chunks = get_speech_timestamps(samples, sampling_rate=SAMPLE_RATE)
        if not chunks:
            return [], language
        speech = np.concatenate([samples[c["start"] : c["end"]] for c in chunks])

        out = mlx_whisper.transcribe(
            speech, path_or_hf_repo=self._repo, language=language, verbose=None
        )
        timeline = SpeechTimestampsMap(chunks, SAMPLE_RATE)  # speech-only time -> original time
        segments = [
            Segment(
                timeline.get_original_time(s["start"]),
                timeline.get_original_time(s["end"], is_end=True),
                s["text"].strip(),
            )
            for s in out["segments"]
        ]
        if on_progress and segments:
            on_progress(segments[-1].end, segments[-1].end)
        return segments, out["language"]


def mlx_available() -> bool:
    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    return is_apple_silicon and importlib.util.find_spec("mlx_whisper") is not None


def resolve_backend(backend: Backend) -> Backend:
    if backend is Backend.AUTO:
        return Backend.MLX if mlx_available() else Backend.FASTER_WHISPER
    if backend is Backend.MLX and not mlx_available():
        raise TubeScribeError(
            "MLX backend needs an Apple Silicon Mac and `pip install 'tubescribe[mlx]'`."
        )
    return backend


@lru_cache(maxsize=2)  # keep loaded models warm in long-running processes (MCP server)
def create_engine(backend: Backend, model: str) -> Engine:
    engines = {Backend.FASTER_WHISPER: FasterWhisperEngine, Backend.MLX: MlxWhisperEngine}
    return engines[resolve_backend(backend)](model)
