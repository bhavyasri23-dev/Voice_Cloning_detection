"""Persistent analysis history; audio bytes and recordings are never stored."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import streamlit as st

from app.services.biometric_store import BiometricStore


class HistoryService:
    SESSION_KEY = "voxguard_detection_history"

    def __init__(self, store: BiometricStore | None = None) -> None:
        self.store = store or BiometricStore()

    def records(self) -> list[dict[str, Any]]:
        persisted = self.store.list_history()
        records = [self._from_database(row) for row in reversed(persisted)]
        return records

    @staticmethod
    def _from_database(row: dict[str, Any]) -> dict[str, Any]:
        created = row.get("created_at", "")
        try:
            time_label = datetime.fromisoformat(created).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        except (TypeError, ValueError):
            time_label = str(created)
        return {
            "record_id": row.get("record_id"),
            "time": time_label,
            "filename": row.get("filename", "audio recording"),
            "analysis_type": row.get("analysis_type", "AI_SPOOF_ONLY"),
            "prediction": row.get("spoof_verdict", "UNCERTAIN"),
            "confidence": row.get("confidence"),
            "p_fake": row.get("p_fake"),
            "duration_sec": row.get("duration_sec"),
            "processing_sec": row.get("processing_sec"),
            "scores": row.get("scores", {}),
            "profile_id": row.get("profile_id"),
            "identity_outcome": row.get("identity_outcome"),
            "similarity_score": row.get("similarity_score"),
            "identity_score_type": row.get("identity_score_type"),
            "security_decision": row.get("security_decision"),
            "decision_summary": row.get("decision_summary"),
        }

    def add_prediction(
        self,
        filename: str,
        result: dict[str, Any],
        elapsed_sec: float,
        identity_result: dict[str, Any] | None = None,
        combined_result: dict[str, Any] | None = None,
        profile_id: str | None = None,
    ) -> dict[str, Any]:
        scores = result.get("scores")
        if not isinstance(scores, dict):
            scores = {}
        identity_result = identity_result or {}
        combined_result = combined_result or {}
        entry = {
            "time": datetime.now(timezone.utc).isoformat(),
            "filename": filename,
            "analysis_type": "COMBINED" if identity_result else "AI_SPOOF_ONLY",
            "prediction": str(result.get("verdict", "UNCERTAIN")).upper(),
            "confidence": result.get("confidence"),
            "p_fake": scores.get("ensemble"),
            "duration_sec": result.get("duration_sec"),
            "processing_sec": elapsed_sec,
            "scores": dict(scores),
            "profile_id": profile_id,
            "identity_outcome": identity_result.get("identity_outcome"),
            "similarity_score": identity_result.get("similarity_score"),
            "identity_score_type": identity_result.get("score_type"),
            "security_decision": combined_result.get("security_decision"),
            "decision_summary": combined_result.get("summary"),
        }
        persisted = self.store.add_history(entry)
        entry["record_id"] = persisted["record_id"]
        # The same service is used by FastAPI, where Streamlit has no active
        # script session. Persist first; mirror into session state only in UI runs.
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx

            if get_script_run_ctx(suppress_warning=True) is not None:
                st.session_state.setdefault(self.SESSION_KEY, []).append(entry)
        except Exception:
            pass
        return entry

    def clear(self) -> None:
        self.store.clear_history()
        st.session_state[self.SESSION_KEY] = []
