"""Session-scoped detection history; audio bytes and files are never persisted."""
from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st


class HistoryService:
    SESSION_KEY = "voxguard_detection_history"

    def records(self) -> list[dict[str, Any]]:
        return list(st.session_state.get(self.SESSION_KEY, []))

    def add_prediction(self, filename: str, result: dict[str, Any], elapsed_sec: float) -> dict[str, Any]:
        scores = result.get("scores")
        if not isinstance(scores, dict):
            scores = {}
        entry = {
            "time": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
            "filename": filename,
            "prediction": str(result.get("verdict", "UNCERTAIN")).upper(),
            "confidence": result.get("confidence"),
            "p_fake": scores.get("ensemble"),
            "duration_sec": result.get("duration_sec"),
            "processing_sec": elapsed_sec,
            "scores": dict(scores),
        }
        st.session_state.setdefault(self.SESSION_KEY, []).append(entry)
        return entry

    def clear(self) -> None:
        st.session_state[self.SESSION_KEY] = []
