"""Audio inference page backed by the original Detector."""
from __future__ import annotations

from typing import Any

import streamlit as st

from app.components.audio_player import AudioPlayerComponent
from app.components.header import HeaderComponent
from app.components.metric_cards import MetricCardsComponent
from app.services.detection_service import DetectionService
from app.services.history_service import HistoryService


class VoiceDetectionPage:
    def __init__(self, detection: DetectionService, history: HistoryService, header: HeaderComponent,
                 audio: AudioPlayerComponent, cards: MetricCardsComponent) -> None:
        self.detection, self.history, self.header, self.audio, self.cards = detection, history, header, audio, cards

    @staticmethod
    def _display_value(value: Any, suffix: str = "") -> str:
        if isinstance(value, (int, float)):
            return f"{value:.2f}{suffix}"
        return "Not returned"

    def render(self) -> None:
        self.header.render("ANALYSIS WORKSPACE", "AI Voice Detection", "Upload or record audio, listen to it, then run the existing local model pipeline.")
        st.markdown('<div class="vg-note">Audio is temporarily written for inference and removed afterward. No training, threshold update, or candidate model is used.</div>', unsafe_allow_html=True)
        recording = self.audio.render()
        if recording and st.button("Detect Voice", type="primary", key="run_voice_detection"):
            try:
                with st.spinner("Analyzing with the existing Detector…"):
                    result, elapsed = self.detection.predict_bytes(recording.payload, recording.filename)
                entry = self.history.add_prediction(recording.filename, result, elapsed)
                st.session_state["voxguard_last_result"] = {"entry": entry, "result": result}
            except (ValueError, FileNotFoundError) as exc:
                st.error(f"Audio could not be analyzed: {exc}")
            except Exception as exc:
                st.error(f"Detector error: {exc}")
        elif recording is None:
            st.info("Select a supported audio file or make a microphone recording to begin.")

        last = st.session_state.get("voxguard_last_result")
        if last:
            self._render_result(last["entry"], last["result"])

    def _render_result(self, entry: dict[str, Any], result: dict[str, Any]) -> None:
        st.divider()
        st.subheader("Detector result")
        verdict = str(result.get("verdict", "NO VERDICT RETURNED")).upper()
        if verdict in {"REAL", "FAKE", "UNCERTAIN"}:
            tone = {"REAL": "real", "FAKE": "fake", "UNCERTAIN": "uncertain"}[verdict]
            st.markdown(f'<span class="vg-badge vg-{tone}">{verdict}</span>', unsafe_allow_html=True)
        else:
            st.warning(f"Detector did not return a supported verdict: {verdict}")
        self.cards.render([
            ("CONFIDENCE", self._display_value(result.get("confidence"), "" if result.get("confidence") is None else "%") if result.get("confidence") is None else f"{float(result['confidence']):.1%}", "Detector-provided value"),
            ("AUDIO DURATION", self._display_value(result.get("duration_sec"), " s"), "Detector metadata"),
            ("PROCESSING TIME", f"{entry['processing_sec']:.2f} s", "Measured by this request"),
            ("THRESHOLD", self._display_value(result.get("threshold")), "Unmodified detector setting"),
        ])
        scores = result.get("scores")
        if isinstance(scores, dict) and scores:
            st.markdown("#### Model scores · P(FAKE)")
            labels = {"random_forest": "Random Forest", "svm": "SVM", "cnn": "CNN", "ensemble": "Ensemble"}
            cols = st.columns(min(4, len(scores)))
            for col, (key, value) in zip(cols, scores.items()):
                with col:
                    label = labels.get(key, key.replace("_", " ").title())
                    st.metric(label, f"{float(value):.4f}" if isinstance(value, (int, float)) else str(value))
        else:
            st.caption("No per-model scores were included in the Detector response.")
        if result.get("models_agree") is False:
            st.warning("The detector reports model disagreement. Use an independent identity check for sensitive requests.")
        for note in result.get("notes") or []:
            st.caption(note)
