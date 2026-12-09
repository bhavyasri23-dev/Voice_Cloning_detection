"""Persistent detection, identity, and combined-analysis history."""
import pandas as pd
import streamlit as st

from app.components.header import HeaderComponent
from app.services.history_service import HistoryService


class HistoryPage:
    def __init__(self, history: HistoryService, header: HeaderComponent) -> None:
        self.history, self.header = history, header

    def render(self) -> None:
        self.header.render("ANALYSIS RECORDS", "Detection History", "Persistent result metadata only; raw audio is not stored.")
        records = self.history.records()
        if not records:
            st.info("No saved analyses yet. Run audio analysis to create the first record.")
            return
        search_col, verdict_col, decision_col = st.columns([2, 1, 1.4])
        query = search_col.text_input("Search filename or profile", placeholder="Search saved history")
        verdict_filter = verdict_col.selectbox("Spoof verdict", ("All", "REAL", "FAKE", "UNCERTAIN"))
        decisions = ["All"] + sorted({str(row.get("security_decision")) for row in records if row.get("security_decision")})
        decision_filter = decision_col.selectbox("Security decision", decisions)

        visible_columns = [
            "time", "filename", "analysis_type", "profile_id", "prediction", "identity_outcome",
            "similarity_score", "security_decision", "confidence", "duration_sec", "processing_sec",
        ]
        frame = pd.DataFrame([{key: row.get(key) for key in visible_columns} for row in records[::-1]])
        if query:
            searchable = frame["filename"].fillna("").astype(str) + " " + frame["profile_id"].fillna("").astype(str)
            frame = frame[searchable.str.contains(query, case=False, na=False)]
        if verdict_filter != "All":
            frame = frame[frame["prediction"] == verdict_filter]
        if decision_filter != "All":
            frame = frame[frame["security_decision"] == decision_filter]
        st.dataframe(frame, hide_index=True, width="stretch")
        if frame.empty:
            st.caption("No records match the selected search/filter.")
        if st.button("Clear persistent history", type="secondary"):
            self.history.clear()
            st.session_state.pop("voxguard_last_result", None)
            st.session_state.pop("voxguard_last_combined", None)
            st.rerun()
