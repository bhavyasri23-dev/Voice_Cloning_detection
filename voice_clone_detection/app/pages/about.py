"""Project information and architecture."""
import streamlit as st

from app.components.header import HeaderComponent


class AboutPage:
    def __init__(self, header: HeaderComponent) -> None:
        self.header = header

    def render(self) -> None:
        self.header.render("PROJECT OVERVIEW", "About Project", "AI-powered voice-cloning detection and impersonation response.")
        st.markdown('<div class="vg-hero"><div class="vg-eyebrow">B.TECH FINAL-YEAR PROJECT</div><h2>AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks</h2><p>A system prototype that combines synthetic-speech classification with risk-aware guidance and independent identity verification.</p></div>', unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            st.subheader("Project objectives")
            st.markdown("- Score audio with the project’s existing trained models.\n- Present model verdicts and scores without altering them.\n- Surface uncertainty and encourage secondary verification.\n- Keep security actions human-controlled in this prototype.")
            st.subheader("ML detection layer")
            st.write("`src.model_hub.Detector` loads the saved Random Forest, SVM plus Platt calibrator, and CNN. It performs audio loading, preprocessing, feature extraction, and the existing ensemble scoring.")
        with right:
            st.subheader("Cybersecurity prevention layer")
            st.write("The application explains risk from the detector result and suggests a proportionate follow-up. Demonstration controls do not enforce access policy or block communications.")
            st.subheader("Technology")
            st.write("Python · Streamlit · Plotly · librosa · NumPy · scikit-learn · PyTorch · SoundFile")
            st.subheader("Future scope")
            st.write("Broader held-out speakers, synthesis families, languages, microphones, codecs, and telephone channels; audited production enforcement only after robust evaluation.")
