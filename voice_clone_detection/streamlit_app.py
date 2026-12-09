"""VoxGuard Streamlit entry point.

Launch from the repository root with:
    candidate\\.venv\\Scripts\\python.exe -m streamlit run streamlit_app.py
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
