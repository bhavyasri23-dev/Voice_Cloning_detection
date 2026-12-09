"""Read-only evaluation report viewer."""
import streamlit as st

from app.components.charts import ChartsComponent
from app.components.header import HeaderComponent
from app.components.metric_cards import MetricCardsComponent
from app.services.metrics_service import MetricsService


class ModelPerformancePage:
    def __init__(self, metrics: MetricsService, header: HeaderComponent, cards: MetricCardsComponent,
                 charts: ChartsComponent) -> None:
        self.metrics, self.header, self.cards, self.charts = metrics, header, cards, charts

    def render(self) -> None:
        self.header.render("VALIDATION SUMMARY", "Model Performance", "Values below are loaded from the existing saved evaluation report.")
        try:
            report = self.metrics.load()
        except (OSError, ValueError) as exc:
            st.error(str(exc))
            return
        st.markdown(f'<div class="vg-note">Source: <code>{self.metrics.relative_source()}</code> · saved test set n={report.get("n_test", "unknown")} · read-only</div>', unsafe_allow_html=True)
        models = report["models"]
        model_names = list(models)
        default = model_names.index("ensemble") if "ensemble" in model_names else 0
        chosen = st.selectbox("Model", model_names, index=default, format_func=lambda x: x.replace("_", " ").upper())
        operating_point = st.radio("Saved operating point", ("at_0.5", "at_val_eer_threshold"), horizontal=True,
                                   format_func=lambda x: "Threshold 0.5" if x == "at_0.5" else "Validation-selected threshold")
        values = models[chosen].get(operating_point)
        if not isinstance(values, dict):
            st.warning("The selected metric operating point is not present in the report.")
            return
        def metric_text(key: str) -> str:
            value = values.get(key)
            return f"{value:.3f}" if isinstance(value, (int, float)) else "Not in report"
        self.cards.render([
            ("ACCURACY", metric_text("accuracy"), "Saved report"),
            ("PRECISION", metric_text("precision"), "Saved report"),
            ("RECALL", metric_text("recall"), "Saved report"),
            ("F1-SCORE", metric_text("f1"), "Saved report"),
        ])
        far, frr = values.get("far"), values.get("frr")
        st.caption(f"False-positive rate (FAR): {far:.3f}" if isinstance(far, (int, float)) else "False-positive rate: not included in report")
        st.caption(f"False-negative rate (FRR): {frr:.3f}" if isinstance(frr, (int, float)) else "False-negative rate: not included in report")
        left, right = st.columns([.9, 1.1])
        matrix = values.get("confusion_matrix")
        with left:
            st.subheader("Confusion matrix")
            if isinstance(matrix, list) and len(matrix) == 2 and all(isinstance(row, list) and len(row) == 2 for row in matrix):
                self.charts.render_confusion_matrix(matrix)
            else:
                st.info("No confusion matrix is present at this operating point.")
        with right:
            st.subheader("Saved model comparison")
            self.charts.render_model_comparison(models, operating_point)
        st.caption(f"Selected report threshold: {metric_text('threshold')}. The test set has {report.get('n_test', 'unknown')} samples; these saved results do not guarantee real-world performance.")
