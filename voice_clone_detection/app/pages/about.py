"""Project information and architecture."""
import streamlit as st

from app.components.header import HeaderComponent


class AboutPage:
    def __init__(self, header: HeaderComponent) -> None:
        self.header = header

    def render(self) -> None:
        self.header.render("PROJECT OVERVIEW", "About Project", "AI-powered voice cloning detection and impersonation response.")
        st.markdown('<div class="vg-hero"><div class="vg-eyebrow">B.TECH FINAL-YEAR PROJECT</div><h2>AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks</h2><p>A prototype that keeps speaker verification separate from synthetic-speech detection and reports insufficient evidence when decisions are not validated.</p></div>', unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            st.subheader("Project objectives")
            st.markdown("- Register consented speaker samples and protect embeddings with AES-GCM encryption.\n- Compare incoming voices with a selected profile using a separate ECAPA-TDNN model.\n- Score synthetic-speech evidence with the original SVM, CNN, Random Forest, and ensemble.\n- Preserve uncertainty and use a separate channel for sensitive identity checks.")
            st.subheader("Speaker identity layer")
            st.write("SpeechBrain’s pretrained ECAPA-TDNN model extracts speaker embeddings. The displayed cosine score is not a probability. Until a suitable evaluation set supports a threshold, identity outcomes remain UNCERTAIN.")
        with right:
            st.subheader("AI spoof detection layer")
            st.write("`src.model_hub.Detector` loads the existing Random Forest, SVM plus Platt calibrator, CNN, and ensemble. Its preprocessing, weights, and threshold are unchanged.")
            st.subheader("Data handling")
            st.write("Raw uploaded or recorded voice samples are processed temporarily and not stored. Speaker embeddings are encrypted in SQLite; profile deletion removes associated embeddings and analysis history. Encryption keys must be kept outside the database and source tree.")
            st.subheader("Technology")
            st.write("Python · Streamlit · SpeechBrain ECAPA-TDNN · SQLite · AES-GCM · PyTorch · scikit-learn · SoundFile")
