"""Persistent analysis activity dashboard."""
import streamlit as st

from app.components.charts import ChartsComponent
from app.components.header import HeaderComponent
from app.components.metric_cards import MetricCardsComponent
from app.services.history_service import HistoryService


class DashboardPage:
    def __init__(self, history: HistoryService, header: HeaderComponent, cards: MetricCardsComponent, charts: ChartsComponent) -> None:
        self.history, self.header, self.cards, self.charts = history, header, cards, charts

    def render(self) -> None:
        self.header.render("WORKSPACE OVERVIEW", "Dashboard", "Counts reflect persistent analysis metadata; audio is never included.")
        records = self.history.records()
        counts = {label: sum(str(item.get("prediction", "")).upper() == label for item in records) for label in ("REAL", "FAKE", "UNCERTAIN")}
        self.cards.render([
            ("TOTAL ANALYSES", str(len(records)), "Saved history"),
            ("GENUINE VOICES", str(counts["REAL"]), "Spoof detector verdicts"),
            ("SYNTHETIC VOICES", str(counts["FAKE"]), "Spoof detector verdicts"),
            ("UNCERTAIN", str(counts["UNCERTAIN"]), "Spoof detector verdicts"),
        ])
        if not records:
            st.info("No detections yet. Counts are zero because the persistent history is empty.")
        left, right = st.columns([.9, 1.1])
        with left:
            st.subheader("Saved spoof verdict distribution")
            self.charts.render_session_results(counts)
        with right:
            st.subheader("Recent analysis activity")
            if records:
                columns = ("time", "filename", "analysis_type", "prediction", "identity_outcome", "security_decision")
                st.dataframe([{key: row.get(key) for key in columns} for row in records[-8:][::-1]], hide_index=True, width="stretch")
            else:
                st.caption("Recent activity will appear here after an analysis.")
