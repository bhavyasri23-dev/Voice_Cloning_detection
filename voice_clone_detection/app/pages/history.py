"""Search and filter current-session inference history."""
import pandas as pd
import streamlit as st

from app.components.header import HeaderComponent
from app.services.history_service import HistoryService


class HistoryPage:
    def __init__(self, history: HistoryService, header: HeaderComponent) -> None:
        self.history, self.header = history, header

    def render(self) -> None:
        self.header.render("ANALYSIS RECORDS", "Detection History", "Session history only; audio content is not persisted.")
        records = self.history.records()
        if not records:
            st.info("No session results yet. Analyze an audio file to create the first record.")
            return
        search_col, filter_col = st.columns([2, 1])
        query = search_col.text_input("Search filename", placeholder="Search current session")
        verdict_filter = filter_col.selectbox("Prediction", ("All", "REAL", "FAKE", "UNCERTAIN"))
        frame = pd.DataFrame([{k: v for k, v in row.items() if k != "scores"} for row in records[::-1]])
        if query:
            frame = frame[frame["filename"].str.contains(query, case=False, na=False)]
        if verdict_filter != "All":
            frame = frame[frame["prediction"] == verdict_filter]
        st.dataframe(frame, hide_index=True, width="stretch")
        if frame.empty:
            st.caption("No records match the selected search/filter.")
        if st.button("Clear session history", type="secondary"):
            self.history.clear()
            st.session_state.pop("voxguard_last_result", None)
            st.rerun()
