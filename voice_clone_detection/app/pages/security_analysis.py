"""Combined identity and synthetic-speech risk guidance page."""
import streamlit as st

from app.components.header import HeaderComponent
from app.services.security_service import SecurityAnalysisService


class SecurityAnalysisPage:
    def __init__(self, service: SecurityAnalysisService, header: HeaderComponent) -> None:
        self.service, self.header = service, header

    def render(self) -> None:
        self.header.render("RESPONSE WORKFLOW", "Cybersecurity Analysis", "Review speaker identity and AI spoof results as separate signals.")
        combined = st.session_state.get("voxguard_last_combined")
        if combined:
            self._render_combined(combined)
            return
        last = st.session_state.get("voxguard_last_result")
        if not last:
            st.info("Run AI voice detection or voice identity verification first. No result is inferred without analysis evidence.")
            return
        assessment = self.service.assess(last["result"])
        st.markdown(f'<span class="vg-badge vg-{assessment["verdict"].lower()}">{assessment["verdict"]}</span>', unsafe_allow_html=True)
        st.markdown(f'<div class="vg-risk"><span>AI SPOOF SIGNAL</span><h2>{assessment["risk"]}</h2><p>{assessment["reason"]}</p></div>', unsafe_allow_html=True)
        self._render_actions(assessment)
        st.warning("A synthetic-speech verdict is not proof of a speaker’s identity. A genuine-speech verdict is not proof either.")

    def _render_combined(self, combined: dict) -> None:
        analysis = combined["analysis"]
        assessment = self.service.assess_combined(analysis)
        st.markdown(f'<span class="vg-badge vg-uncertain">{assessment["security_decision"].replace("_", " ")}</span>', unsafe_allow_html=True)
        st.markdown(f'<div class="vg-risk"><span>COMBINED SECURITY DECISION</span><h2>{assessment["risk"]}</h2><p>{assessment["reason"]}</p></div>', unsafe_allow_html=True)
        identity, spoof = st.columns(2)
        with identity:
            st.subheader("Speaker identity analysis")
            st.write(f"Outcome: **{analysis.get('identity_outcome', 'UNCERTAIN')}**")
            score = analysis.get("identity_similarity_score")
            st.write(f"Cosine similarity: **{score:.4f}**" if isinstance(score, (int, float)) else "Cosine similarity is unavailable.")
            st.caption("Similarity is not a probability. No identity threshold has been validated.")
        with spoof:
            st.subheader("AI spoof detection")
            st.write(f"Detector verdict: **{analysis.get('spoof_verdict', 'UNCERTAIN')}**")
            scores = analysis.get("spoof_scores", {})
            if scores:
                st.write("Actual P(FAKE) scores returned by the existing Detector:")
                st.json(scores)
        st.info(analysis.get("summary", "Insufficient evidence."))
        self._render_actions(assessment)

    def _render_actions(self, assessment: dict[str, str]) -> None:
        left, right = st.columns(2)
        with left:
            st.subheader("Recommended action")
            st.write(assessment["action"])
        with right:
            st.subheader("Secondary verification")
            st.write(assessment["recommendation"])
        st.divider()
        st.subheader("Demonstration controls")
        st.caption("These controls only display a simulated outcome. They do not enforce security or change a call/account state.")
        cols = st.columns(3)
        for col, action in zip(cols, ("Allow", "Request Verification", "Hold / Block")):
            with col:
                if st.button(action, key=f"security_{action}"):
                    st.session_state["voxguard_security_action"] = self.service.describe_action(action)
        if st.session_state.get("voxguard_security_action"):
            st.info(st.session_state["voxguard_security_action"])
