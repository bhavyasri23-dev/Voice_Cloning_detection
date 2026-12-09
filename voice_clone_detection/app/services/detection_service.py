"""Safe adapter around the project's existing Detector class."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import streamlit as st

from app.config import MAX_UPLOAD_BYTES


@st.cache_resource(show_spinner=False)
def _load_existing_detector():
    # Reuse the original model hub and its trained artifacts; never fit or calibrate here.
    from src.model_hub import Detector

    return Detector()


class DetectionService:
    """Validate an uploaded recording and delegate prediction to src.model_hub.Detector."""

    def __init__(self, detector_provider=_load_existing_detector) -> None:
        self._detector_provider = detector_provider

    @staticmethod
    def accepted_extensions() -> set[str]:
        from src import config as model_config

        return set(model_config.AUDIO_EXTENSIONS)

    def predict_bytes(self, payload: bytes, filename: str) -> tuple[dict[str, Any], float]:
        if not payload:
            raise ValueError("The selected recording is empty.")
        if len(payload) > MAX_UPLOAD_BYTES:
            raise ValueError("The recording exceeds the 20 MB upload limit.")
        suffix = Path(filename).suffix.lower()
        extensions = self.accepted_extensions()
        if suffix not in extensions:
            raise ValueError(f"Unsupported audio extension '{suffix}'. Supported: {', '.join(sorted(extensions))}")

        temp_path: Path | None = None
        start = time.perf_counter()
        try:
            with tempfile.NamedTemporaryFile(prefix="voxguard_", suffix=suffix, delete=False) as temp:
                temp.write(payload)
                temp_path = Path(temp.name)
            result = self._detector_provider().predict(temp_path)
            return result, time.perf_counter() - start
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
