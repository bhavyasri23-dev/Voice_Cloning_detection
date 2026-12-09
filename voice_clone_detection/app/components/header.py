"""Shared page header component."""
import streamlit as st


class HeaderComponent:
    def render(self, eyebrow: str, title: str, description: str) -> None:
        st.markdown(f'<div class="vg-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
        st.title(title)
        st.caption(description)
