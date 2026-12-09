"""Project landing page."""
import streamlit as st

from app.components.header import HeaderComponent


class HomePage:
    def __init__(self, header: HeaderComponent) -> None:
        self.header = header

    @staticmethod
    def _navigate(page: str) -> None:
        st.session_state["selected_page"] = page

    def render(self) -> None:
        self.header.render("VOICE AUTHENTICITY PLATFORM", "Protect every conversation", "Separate speaker identity verification from AI-generated voice detection.")
        st.markdown(
            '<section class="vg-hero"><div class="vg-eyebrow">AI VOICE SECURITY</div>'
            '<h2>Trust the voice.<br><span>Verify the signal.</span></h2>'
            '<p>Register a speaker with consent, compare incoming audio with encrypted enrollment embeddings, and separately score synthetic-speech evidence with the original trained detector.</p></section>',
            unsafe_allow_html=True,
        )
        action_cols = st.columns(3)
        for col, label, page in zip(
            action_cols,
            ("Register Original Voice", "Verify Voice Identity", "Detect AI Voice"),
            ("Original Voice Registration", "Voice Identity Verification", "AI Voice Detection"),
        ):
            with col:
                st.button(label, type="primary" if page == "Voice Identity Verification" else "secondary", on_click=self._navigate, args=(page,), key=f"home_{page}")
        left, right = st.columns(2)
        with left:
            st.subheader("Speaker identity analysis")
            st.write("ECAPA-TDNN embeddings produce a cosine similarity score against a registered profile. Until an evaluation set supports a threshold, identity outcomes remain UNCERTAIN.")
        with right:
            st.subheader("AI spoof analysis")
            st.write("The existing SVM, CNN, Random Forest, and ensemble detector reports synthetic-speech evidence independently of speaker identity.")
        st.markdown("#### Review both signals")
        cols = st.columns(3)
        for col, number, heading, body in zip(
            cols,
            ("01", "02", "03"),
            ("Register with consent", "Analyze independently", "Respond with care"),
            ("Enroll multiple samples; raw voice files are not retained.", "Check identity similarity and AI spoof scores separately.", "An identity mismatch alone does not mean synthetic speech."),
        ):
            with col:
                st.markdown(f'<div class="vg-step"><span>{number}</span><b>{heading}</b><p>{body}</p></div>', unsafe_allow_html=True)
        st.info("Research prototype. Neither a similarity score nor a spoof verdict proves who is speaking or detects every cloned voice.")
