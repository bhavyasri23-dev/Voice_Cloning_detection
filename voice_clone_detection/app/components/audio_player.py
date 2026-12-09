"""Audio upload, microphone capture, preview, and playback component."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from app.services.detection_service import DetectionService


@dataclass(frozen=True)
class AudioRecording:
    filename: str
    payload: bytes


class AudioPlayerComponent:
    def __init__(self, detection_service: DetectionService) -> None:
        self._detection_service = detection_service

    def render(self) -> AudioRecording | None:
        extensions = sorted(ext.lstrip(".") for ext in self._detection_service.accepted_extensions())
        upload_col, mic_col = st.columns(2)
        with upload_col:
            uploaded = st.file_uploader("Upload audio", type=extensions, key="voice_upload")
        with mic_col:
            recorder = getattr(st, "audio_input", None)
            recorded = recorder("Record audio", sample_rate=16000, key="voice_microphone") if recorder else None
            if recorder is None:
                st.caption("Microphone capture requires a Streamlit version with audio_input.")

        if recorded is not None:
            recording = AudioRecording("microphone_recording.wav", recorded.getvalue())
        elif uploaded is not None:
            recording = AudioRecording(Path(uploaded.name).name, uploaded.getvalue())
        else:
            return None

        st.caption(f"Selected audio: {recording.filename} · {len(recording.payload) / 1024:.1f} KB")
        st.audio(recording.payload)
        return recording
