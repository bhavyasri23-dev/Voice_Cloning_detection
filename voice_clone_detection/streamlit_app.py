r"""VoxGuard Streamlit entry point.

Use a dedicated x64 Python 3.12 environment (SpeechBrain documents support through 3.12):
    & "$env:LOCALAPPDATA\Programs\Python\Python312-x64\python.exe" -m venv .venv-voxguard
    .venv-voxguard\\Scripts\\python.exe -m pip install -r streamlit_requirements.txt
    .venv-voxguard\\Scripts\\python.exe -m streamlit run streamlit_app.py

Set VOXGUARD_EMBEDDING_KEY before launch to enable speaker registration and verification.
"""
import streamlit as st

from app.application import VoxGuardApplication
from app.config import STYLE_FILE


st.set_page_config(
    page_title="VoxGuard | Voice Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    stylesheet = STYLE_FILE.read_text(encoding="utf-8")
    st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)
except OSError as exc:
    st.warning(f"Could not load the shared stylesheet: {exc}")

VoxGuardApplication().run()
