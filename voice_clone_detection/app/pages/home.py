"""Project landing page."""
import streamlit as st

from app.components.header import HeaderComponent


class HomePage:
    def __init__(self, header: HeaderComponent) -> None:
        self.header = header

    @staticmethod
    def _navigate_to_detection() -> None:
        st.session_state["selected_page"] = "AI Voice Detection"

    def render(self) -> None:
        self.header.render("VOICE AUTHENTICITY PLATFORM", "Protect every conversation", "Detection and verification support for voice cloning impersonation attempts.")
        st.markdown(
            '<section class="vg-hero"><div class="vg-eyebrow">AI VOICE SECURITY</div>'
            '<h2>Trust the voice.<br><span>Verify the signal.</span></h2>'
            '<p>AI-generated voices can imitate a familiar speaker. VoxGuard analyzes audio with the project’s existing trained detector and presents results for careful human review.</p></section>',
            unsafe_allow_html=True,
        )
        st.button("Start Detection", type="primary", on_click=self._navigate_to_detection, key="home_start_detection")
        left, right = st.columns(2)
        with left:
            st.subheader("The impersonation threat")
            st.write("A cloned voice may be used in a call or message to make a request seem trustworthy or urgent. Voice similarity alone is not reliable proof of identity.")
        with right:
            st.subheader("A measured response")
            st.write("The detector scores audio patterns associated with its training data. Suspicious or uncertain results should lead to independent verification before acting.")
        st.markdown("#### Project workflow")
        cols = st.columns(3)
        for col, number, heading, body in zip(
            cols,
            ("01", "02", "03"),
            ("Analyze audio", "Review evidence", "Verify independently"),
            ("Upload or record a short sample.", "Inspect the actual prediction and available model scores.", "Use a trusted secondary channel for sensitive requests."),
        ):
            with col:
                st.markdown(f'<div class="vg-step"><span>{number}</span><b>{heading}</b><p>{body}</p></div>', unsafe_allow_html=True)
        st.info("Research prototype. Detection output is not proof of who is speaking, and response controls are simulations.")
