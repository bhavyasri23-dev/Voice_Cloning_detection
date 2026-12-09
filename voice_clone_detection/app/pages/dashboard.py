"""Session activity dashboard."""
from app.components.charts import ChartsComponent
from app.components.header import HeaderComponent
from app.components.metric_cards import MetricCardsComponent
from app.services.history_service import HistoryService
import streamlit as st


class DashboardPage:
    def __init__(self, history: HistoryService, header: HeaderComponent, cards: MetricCardsComponent, charts: ChartsComponent) -> None:
        self.history, self.header, self.cards, self.charts = history, header, cards, charts

    def render(self) -> None:
        self.header.render("WORKSPACE OVERVIEW", "Dashboard", "Counts reflect actual analyses recorded in this browser session only.")
        records = self.history.records()
        counts = {label: sum(str(item.get("prediction", "")).upper() == label for item in records) for label in ("REAL", "FAKE", "UNCERTAIN")}
        self.cards.render([
            ("TOTAL ANALYSES", str(len(records)), "This session"),
            ("GENUINE VOICES", str(counts["REAL"]), "Detector verdicts"),
            ("SYNTHETIC VOICES", str(counts["FAKE"]), "Detector verdicts"),
            ("UNCERTAIN", str(counts["UNCERTAIN"]), "Detector verdicts"),
        ])
        if not records:
            st.info("No detections yet. Counts are zero because this session has no analysis records; no demonstration totals are substituted.")
        left, right = st.columns([.9, 1.1])
        with left:
            st.subheader("Session result distribution")
            self.charts.render_session_results(counts)
        with right:
            st.subheader("Recent detection activity")
            if records:
                st.dataframe([{k: v for k, v in row.items() if k != "scores"} for row in records[-8:][::-1]], hide_index=True, width="stretch")
            else:
                st.caption("Recent activity will appear here after an analysis.")
