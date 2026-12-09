"""Audio preparation for the speaker model."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from app.config import MAX_UPLOAD_BYTES


class AudioValidationError(ValueError):
    """Raised when an enrollment recording is unsuitable for embedding extraction."""


@dataclass(frozen=True)
class PreparedAudio:
    waveform: np.ndarray
    sample_rate: int
    duration_sec: float
    rms: float


class SpeakerEmbeddingService:
    """Validate audio and extract normalized ECAPA-TDNN speaker embeddings."""

    MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
    MODEL_SAMPLE_RATE = 16000
    MIN_DURATION_SEC = 2.0
    MAX_DURATION_SEC = 20.0
    MIN_RMS = 0.005
    MAX_CLIPPED_FRACTION = 0.05
    SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg"}

    def __init__(self, model: Any | None = None, model_source: str = MODEL_SOURCE) -> None:
        self._model = model
        self._model_source = model_source

    @classmethod
    def prepare_audio(cls, payload: bytes, filename: str) -> PreparedAudio:
        if not payload:
            raise AudioValidationError("The recording is empty.")
        if len(payload) > MAX_UPLOAD_BYTES:
            raise AudioValidationError("The recording exceeds the 20 MB upload limit.")
        suffix = Path(filename).suffix.lower()
        if suffix not in cls.SUPPORTED_EXTENSIONS:
            raise AudioValidationError(f"Unsupported audio type: {suffix or '(no extension)'}. Use WAV, FLAC, or OGG.")
        try:
            data, sample_rate = sf.read(BytesIO(payload), dtype="float32", always_2d=True)
        except Exception as exc:
            raise AudioValidationError("The audio could not be decoded. Use a valid WAV, FLAC, or OGG recording.") from exc
        if data.size == 0 or sample_rate <= 0:
            raise AudioValidationError("The recording contains no audio samples.")
        waveform = np.mean(data, axis=1, dtype=np.float32)
        duration = float(waveform.size / sample_rate)
        if duration < cls.MIN_DURATION_SEC:
            raise AudioValidationError(f"Recording is too short ({duration:.2f}s); use at least {cls.MIN_DURATION_SEC:.0f} seconds of speech.")
        if duration > cls.MAX_DURATION_SEC:
            raise AudioValidationError(f"Recording is too long ({duration:.2f}s); the maximum is {cls.MAX_DURATION_SEC:.0f} seconds.")
        if not np.isfinite(waveform).all():
            raise AudioValidationError("The recording contains invalid sample values.")
        rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
        if rms < cls.MIN_RMS:
            raise AudioValidationError("The recording is too quiet or silent. Record closer to the microphone.")
        clipped_fraction = float(np.mean(np.abs(waveform) >= 0.999))
        if clipped_fraction > cls.MAX_CLIPPED_FRACTION:
            raise AudioValidationError("The recording is heavily clipped. Please record it again at a lower input level.")
        if sample_rate != cls.MODEL_SAMPLE_RATE:
            from scipy.signal import resample_poly
            from math import gcd

            divisor = gcd(int(sample_rate), cls.MODEL_SAMPLE_RATE)
            waveform = resample_poly(waveform, cls.MODEL_SAMPLE_RATE // divisor, int(sample_rate) // divisor).astype(np.float32)
            sample_rate = cls.MODEL_SAMPLE_RATE
        return PreparedAudio(waveform=waveform, sample_rate=int(sample_rate), duration_sec=duration, rms=rms)

    def extract_embedding(self, payload: bytes, filename: str) -> np.ndarray:
        prepared = self.prepare_audio(payload, filename)
        model = self._load_model()
        import torch

        signal = torch.from_numpy(prepared.waveform).unsqueeze(0)
        with torch.inference_mode():
            encoded = model.encode_batch(signal)
        embedding = encoded.detach().cpu().numpy().astype(np.float32).reshape(-1)
        if embedding.size == 0 or not np.isfinite(embedding).all():
            raise RuntimeError("The speaker model returned an invalid embedding.")
        norm = float(np.linalg.norm(embedding))
        if norm <= 1e-12:
            raise RuntimeError("The speaker model returned a zero-length embedding.")
        return embedding / norm

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from speechbrain.inference.speaker import SpeakerRecognition
                from speechbrain.utils.fetching import LocalStrategy
            except ImportError as exc:
                raise RuntimeError("Speaker verification dependencies are missing. Install the optional speaker requirements.") from exc
            import os
            from pathlib import Path

            cache_dir = Path(os.environ.get("VOXGUARD_SPEAKER_MODEL_DIR", Path.home() / ".cache" / "voxguard" / "ecapa"))
            cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = SpeakerRecognition.from_hparams(
                source=self._model_source,
                savedir=str(cache_dir),
                run_opts={"device": "cpu"},
                local_strategy=LocalStrategy.COPY,
            )
        return self._model


