"""Plotly charts for persistent history and saved evaluation metrics."""
from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


class ChartsComponent:
    COLORS = {"REAL": "#34D399", "FAKE": "#F87171", "UNCERTAIN": "#FBBF24"}

    def render_session_results(self, counts: dict[str, int]) -> None:
        rows = [{"Prediction": label, "Count": count} for label, count in counts.items() if count]
        if not rows:
            st.info("Saved history chart will appear after an audio analysis.")
            return
        fig = px.pie(pd.DataFrame(rows), names="Prediction", values="Count", hole=.62,
                     color="Prediction", color_discrete_map=self.COLORS)
        fig.update_layout(**self._layout(), legend_title_text="", height=310)
        st.plotly_chart(fig, width="stretch")

    def render_confusion_matrix(self, matrix: list[list[int]]) -> None:
        fig = go.Figure(go.Heatmap(
            z=matrix,
            x=["Predicted REAL", "Predicted FAKE"],
            y=["Actual REAL", "Actual FAKE"],
            colorscale=[[0, "#17243A"], [1, "#2563EB"]],
            text=matrix,
            texttemplate="%{text}",
            showscale=False,
        ))
        layout = self._layout()
        layout.update(height=315, margin=dict(l=10, r=10, t=10, b=10))
        fig.update_layout(**layout)
        st.plotly_chart(fig, width="stretch")

    def render_model_comparison(self, models: dict[str, Any], operating_point: str) -> None:
        rows = []
        for name, item in models.items():
            scores = item.get(operating_point, {})
            for metric in ("accuracy", "precision", "recall", "f1"):
                value = scores.get(metric)
                if isinstance(value, (float, int)):
                    rows.append({"Model": name.replace("_", " ").upper(), "Metric": metric.upper(), "Score": value})
        if not rows:
            st.info("No comparable metrics are available at this saved operating point.")
            return
        fig = px.bar(pd.DataFrame(rows), x="Model", y="Score", color="Metric", barmode="group",
                     range_y=[0, 1], color_discrete_sequence=["#3B82F6", "#34D399", "#FBBF24", "#A78BFA"])
        fig.update_layout(**self._layout(), height=350, legend_title_text="")
        st.plotly_chart(fig, width="stretch")

    @staticmethod
    def _layout() -> dict[str, Any]:
        return {
            "template": "plotly_dark",
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
            "font": {"family": "Segoe UI, sans-serif", "color": "#D7E1EF"},
            "margin": {"l": 10, "r": 10, "t": 10, "b": 10},
        }
