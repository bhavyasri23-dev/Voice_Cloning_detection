"""Shared sidebar navigation component."""
import streamlit as st

from app.config import PAGE_NAMES


class SidebarComponent:
    def render(self) -> str:
        with st.sidebar:
            st.markdown('<div class="vg-brand"><span class="vg-brand-mark">V</span><span><b>VOXGUARD</b><small>VOICE SECURITY</small></span></div>', unsafe_allow_html=True)
            st.markdown('<div class="vg-workspace">PROJECT WORKSPACE <span>●</span></div>', unsafe_allow_html=True)
            selected = st.radio("Navigation", PAGE_NAMES, key="selected_page", label_visibility="collapsed")
            st.divider()
            st.markdown("**SYSTEM STATUS**")
            st.markdown('<div class="vg-status-line"><i></i> Local detector available</div>', unsafe_allow_html=True)
            st.caption("FastAPI is not required by this Streamlit interface.")
            st.caption("Voice labels are model outputs, not identity verification.")
        return selected
