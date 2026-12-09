"""Independent speaker identity and AI spoof analysis page."""
from __future__ import annotations

from typing import Any

import streamlit as st

from app.components.header import HeaderComponent
from app.services.combined_analysis_service import CombinedAnalysisService
from app.services.detection_service import DetectionService
from app.services.history_service import HistoryService
from app.services.speaker_embedding_service import SpeakerEmbeddingService
from app.services.speaker_verification_service import SpeakerVerificationService


class VoiceIdentityVerificationPage:
    def __init__(
        self,
        verification: SpeakerVerificationService,
        detection: DetectionService,
        combined: CombinedAnalysisService,
        history: HistoryService,
        header: HeaderComponent,
    ) -> None:
        self.verification, self.detection, self.combined = verification, detection, combined
        self.history, self.header = history, header

    def render(self) -> None:
        self.header.render("IDENTITY & SPOOF ANALYSIS", "Voice Identity Verification", "Compare against a registered speaker and run the existing AI spoof detector separately.")
        profiles = self.verification.store.list_profiles()
        if not profiles:
            st.info("Register at least one speaker profile before identity verification.")
            return
        options = {f"{item['display_name']} · {item['profile_id']}": item["profile_id"] for item in profiles}
        selected_label = st.selectbox("Registered speaker profile", list(options))
        profile_id = options[selected_label]
        extensions = sorted(ext.lstrip(".") for ext in SpeakerEmbeddingService.SUPPORTED_EXTENSIONS)
        upload_col, mic_col = st.columns(2)
        with upload_col:
            uploaded = st.file_uploader("Upload incoming voice", type=extensions, key="identity_incoming_upload")
        with mic_col:
            recorder = getattr(st, "audio_input", None)
            recorded = recorder("Record incoming voice", sample_rate=16000, key="identity_incoming_mic") if recorder else None
            if recorder is None:
                st.caption("Microphone capture is unavailable; upload a WAV, FLAC, or OGG file.")

        if recorded is not None:
            filename, payload = "incoming_microphone.wav", recorded.getvalue()
        elif uploaded is not None:
            filename, payload = uploaded.name, uploaded.getvalue()
        else:
            filename, payload = "", b""
        if payload:
            st.audio(payload)
            st.caption(f"Incoming sample: {filename} · {len(payload) / 1024:.1f} KB")

        if payload and st.button("Run identity and AI spoof analyses", type="primary", key="run_combined_voice_analysis"):
            identity_result: dict[str, Any] = {"identity_outcome": "UNCERTAIN", "similarity_score": None, "score_type": "cosine_similarity", "threshold_validated": False}
            spoof_result: dict[str, Any] = {"verdict": "UNCERTAIN", "scores": {}, "notes": []}
            elapsed = 0.0
            with st.spinner("Running independent speaker and spoof analyses…"):
                try:
                    identity_result = self.verification.verify(profile_id, payload, filename)
                except Exception as exc:
                    identity_result["error"] = str(exc)
                try:
                    spoof_result, elapsed = self.detection.predict_bytes(payload, filename)
                except Exception as exc:
                    spoof_result["error"] = str(exc)
                    spoof_result["notes"] = [f"AI spoof analysis failed: {exc}"]
            analysis = self.combined.analyze(identity_result, spoof_result)
            entry = self.history.add_prediction(
                filename,
                spoof_result,
                elapsed,
                identity_result=identity_result,
                combined_result=analysis,
                profile_id=profile_id,
            )
            state = {"entry": entry, "identity": identity_result, "spoof": spoof_result, "analysis": analysis, "profile_id": profile_id, "filename": filename}
            st.session_state["voxguard_last_combined"] = state
            st.session_state.pop("voxguard_last_result", None)

        latest = st.session_state.get("voxguard_last_combined")
        if latest:
            self._render_result(latest)

    @staticmethod
    def _render_result(state: dict[str, Any]) -> None:
        st.divider()
        st.subheader("Independent analysis results")
        identity, spoof = st.columns(2)
        with identity:
            st.markdown("#### A. Speaker identity")
            identity_result = state["identity"]
            st.write(f"Outcome: **{identity_result.get('identity_outcome', 'UNCERTAIN')}**")
            score = identity_result.get("similarity_score")
            st.metric("Cosine similarity", f"{score:.4f}" if isinstance(score, (int, float)) else "Unavailable")
            st.caption("This score is not a calibrated probability. No identity threshold has been validated; decisions remain UNCERTAIN.")
            if identity_result.get("error"):
                st.warning(identity_result["error"])
        with spoof:
            st.markdown("#### B. AI spoof detection")
            spoof_result = state["spoof"]
            st.write(f"Existing Detector verdict: **{str(spoof_result.get('verdict', 'UNCERTAIN')).upper()}**")
            scores = spoof_result.get("scores", {})
            if scores:
                st.caption("Actual model scores returned by src.model_hub.Detector · P(FAKE)")
                labels = {"svm": "SVM", "cnn": "CNN", "random_forest": "Random Forest", "ensemble": "Ensemble"}
                cols = st.columns(min(4, len(scores)))
                for col, (name, value) in zip(cols, scores.items()):
                    with col:
                        col.metric(labels.get(name, name), f"{float(value):.4f}" if isinstance(value, (int, float)) else str(value))
            if spoof_result.get("error"):
                st.warning(spoof_result["error"])
        st.divider()
        analysis = state["analysis"]
        st.subheader("Combined security decision")
        st.markdown(f"### {analysis.get('security_decision', 'INSUFFICIENT_EVIDENCE').replace('_', ' ')}")
        st.write(analysis.get("summary", "Insufficient evidence."))
        st.caption("Identity mismatch alone is not AI-spoof evidence. A speaker match alone does not prove the audio is genuine.")
