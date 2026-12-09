"""Consistent dashboard and inference metric cards."""
from __future__ import annotations

from collections.abc import Sequence

import streamlit as st


class MetricCardsComponent:
    def render(self, items: Sequence[tuple[str, str, str]]) -> None:
        columns = st.columns(len(items))
        for column, (label, value, help_text) in zip(columns, items):
            with column:
                st.markdown(
                    f'<div class="vg-card"><div class="vg-card-label">{label}</div>'
                    f'<div class="vg-card-value">{value}</div><div class="vg-card-help">{help_text}</div></div>',
                    unsafe_allow_html=True,
                )
