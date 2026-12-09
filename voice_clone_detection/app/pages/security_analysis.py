"""Security risk and response guidance page."""
import streamlit as st

from app.components.header import HeaderComponent
from app.services.security_service import SecurityAnalysisService


class SecurityAnalysisPage:
    def __init__(self, service: SecurityAnalysisService, header: HeaderComponent) -> None:
        self.service, self.header = service, header

    def render(self) -> None:
        self.header.render("RESPONSE WORKFLOW", "Cybersecurity Analysis", "Risk interpretation from the latest real Detector result.")
        last = st.session_state.get("voxguard_last_result")
        if not last:
            st.info("Run an audio analysis first. This page does not create a risk result without detector evidence.")
            return
        assessment = self.service.assess(last["result"])
        st.markdown(f'<span class="vg-badge vg-{assessment["verdict"].lower()}">{assessment["verdict"]}</span>', unsafe_allow_html=True)
        st.markdown(f'<div class="vg-risk"><span>RISK LEVEL</span><h2>{assessment["risk"]}</h2><p>{assessment["reason"]}</p></div>', unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            st.subheader("Recommended action")
            st.write(assessment["action"])
        with right:
            st.subheader("Secondary verification")
            st.write(assessment["recommendation"])
        st.divider()
        st.subheader("Demonstration controls")
        st.caption("These buttons only display a simulated outcome. They do not enforce security or change a call/account state.")
        cols = st.columns(3)
        for col, action in zip(cols, ("Allow", "Request Verification", "Hold / Block")):
            with col:
                if st.button(action, key=f"security_{action}"):
                    st.session_state["voxguard_security_action"] = self.service.describe_action(action)
        if st.session_state.get("voxguard_security_action"):
            st.info(st.session_state["voxguard_security_action"])
        st.warning("A synthetic-speech verdict is not proof of a speaker’s identity. A genuine-speech verdict is not proof either.")
