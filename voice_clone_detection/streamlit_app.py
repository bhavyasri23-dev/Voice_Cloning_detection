"""Streamlit UI for the existing VoxGuard voice detector.

Run from the project root with the project's existing virtual environment:
    python -m streamlit run streamlit_app.py

Inference is delegated to src.model_hub.Detector; this app does not train models,
change thresholds, or write to the model/data directories.
"""
from __future__ import annotations

import json
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
METRICS_FILE = ROOT / "results" / "final_evaluation.json"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
PAGES = (
    "Home",
    "Dashboard",
    "AI Voice Detection",
    "Cybersecurity Analysis",
    "Detection History",
    "Model Performance",
    "About Project",
)

st.set_page_config(
    page_title="VoxGuard | Voice Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    html, body, [class*="css"] { font-family: 'Segoe UI', system-ui, sans-serif; }
    .stApp { background: radial-gradient(ellipse at 78% 0%, #142744 0, #0b1220 42%); color:#e8eef8; }
    [data-testid="stSidebar"] { background:#0d1626; border-right:1px solid #22314a; }
    [data-testid="stSidebar"] h1 { font-family:'Space Grotesk',sans-serif; color:#eaf3ff; }
    h1,h2,h3 { font-family:'Space Grotesk',sans-serif; letter-spacing:-.025em; }
    h1 { color:#eff6ff; } h2,h3 { color:#e1ebf8; }
    p, label, [data-testid="stCaptionContainer"] { color:#a2b2c9; }
    .vg-eyebrow { color:#69baff; font-size:.72rem; letter-spacing:.14em; font-weight:700; text-transform:uppercase; }
    .vg-hero { padding:2rem 2.2rem; border:1px solid #335276; border-radius:20px;
      background:linear-gradient(120deg,#14243a,#10203a 60%,#132b49); margin:1rem 0 1.4rem; }
    .vg-hero h1 { font-size:clamp(2.1rem,4vw,3.4rem); margin:.45rem 0 .65rem; }
    .vg-hero p { max-width:780px; font-size:1.02rem; line-height:1.75; }
    .vg-card { background:linear-gradient(145deg,#121f32,#101a2a); border:1px solid #263852;
      border-radius:15px; padding:1.15rem 1.25rem; min-height:120px; }
    .vg-card-label { color:#91a4bd; font-size:.76rem; text-transform:uppercase; letter-spacing:.09em; }
    .vg-card-value { color:#f0f6ff; font:700 2rem 'Space Grotesk',sans-serif; margin:.25rem 0; }
    .vg-status { display:inline-block; border-radius:20px; padding:.25rem .7rem; font-size:.78rem; font-weight:700; }
    .vg-real { background:#153d36; color:#68e0b5; } .vg-fake { background:#46242e; color:#ff8293; }
    .vg-uncertain { background:#45391f; color:#ffd27b; }
    .vg-note { padding:.8rem 1rem; background:#15243a; border:1px solid #2b4666; border-radius:10px; color:#b3c6df; }
    div.stButton > button { border-radius:9px; border:1px solid #3a74aa; background:#1b68a8; color:white; font-weight:700; }
    div.stButton > button:hover { border-color:#78bfff; background:#277fc5; color:white; }
    [data-testid="stDataFrame"] { border:1px solid #263852; border-radius:10px; overflow:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_detector():
    """Load the existing project detector once; never fit or calibrate anything here."""
    from src.model_hub import Detector

    return Detector()


def card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f'<div class="vg-card"><div class="vg-card-label">{label}</div>'
        f'<div class="vg-card-value">{value}</div><div class="vg-card-label">{note}</div></div>',
        unsafe_allow_html=True,
    )


def badge(verdict: str) -> str:
    kind = {"REAL": "real", "FAKE": "fake", "UNCERTAIN": "uncertain"}.get(verdict, "uncertain")
    return f'<span class="vg-status vg-{kind}">{verdict}</span>'


def page_title(eyebrow: str, title: str, description: str) -> None:
    st.markdown(f'<div class="vg-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(description)


def initialize_state() -> None:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("security_action", None)


def go_to_detection() -> None:
    st.session_state["selected_page"] = "AI Voice Detection"


def home_page() -> None:
    st.markdown(
        '<div class="vg-eyebrow">VOICE AUTHENTICITY PLATFORM</div>'
        '<div class="vg-hero"><h1>Protect every conversation.</h1>'
        '<p>AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks. '
        'VoxGuard analyzes audio with the project’s existing trained detector and helps people '
        'make a careful verification decision when a voice may have been cloned.</p></div>',
        unsafe_allow_html=True,
    )
    a, b = st.columns(2)
    with a:
        st.subheader("The threat")
        st.write(
            "Voice cloning systems can imitate a person’s tone and speaking style. An impersonator "
            "may use a generated voice in a call or voice message to pressure someone into acting."
        )
    with b:
        st.subheader("How this project responds")
        st.write(
            "The detector extracts audio features and scores the recording with the trained "
            "Random Forest, SVM, and CNN pipeline. A separate response layer can encourage "
            "secondary verification; this prototype does not enforce real security actions."
        )
    st.markdown('<div class="vg-note">Model outputs are evidence for review, not proof of identity. Results depend on the available training and evaluation data.</div>', unsafe_allow_html=True)
    st.button("Start Detection", type="primary", key="home_start", on_click=go_to_detection)


def dashboard_page() -> None:
    page_title("WORKSPACE OVERVIEW", "Dashboard", "Counts below are real results from this browser session only.")
    records = st.session_state.history
    totals = {label: sum(r["prediction"] == label for r in records) for label in ("REAL", "FAKE", "UNCERTAIN")}
    cols = st.columns(4)
    for col, label, value, note in zip(
        cols,
        ("AUDIO ANALYSED", "GENUINE VOICES", "SYNTHETIC VOICES", "UNCERTAIN"),
        (len(records), totals["REAL"], totals["FAKE"], totals["UNCERTAIN"]),
        ("This session", "Detector verdict", "Detector verdict", "Detector verdict"),
    ):
        with col:
            card(label, str(value), note)
    if not records:
        st.info("No audio has been analyzed in this session yet. These cards will update after a detection.")
        return
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Session results")
        frame = pd.DataFrame([{"Prediction": k, "Count": v} for k, v in totals.items() if v])
        fig = px.pie(frame, names="Prediction", values="Count", hole=.62,
                     color="Prediction", color_discrete_map={"REAL": "#55dbb1", "FAKE": "#fb7185", "UNCERTAIN": "#f4bd69"})
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=8,r=8,t=20,b=8), legend_title_text="")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Recent detection activity")
        st.dataframe(pd.DataFrame(records[-8:][::-1]), hide_index=True, width="stretch")


def read_upload(upload: Any, recording: Any) -> tuple[bytes, str, str] | None:
    if recording is not None:
        return recording.getvalue(), "microphone_recording.wav", ".wav"
    if upload is not None:
        name = Path(upload.name).name
        return upload.getvalue(), name, Path(name).suffix.lower()
    return None


def run_prediction(payload: bytes, filename: str, suffix: str) -> tuple[dict[str, Any], float]:
    from src import config

    if suffix not in config.AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio extension '{suffix}'. Supported: {', '.join(sorted(config.AUDIO_EXTENSIONS))}")
    if not payload:
        raise ValueError("The selected audio file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise ValueError("Audio exceeds the 20 MB upload limit.")

    path: Path | None = None
    started = time.perf_counter()
    try:
        with tempfile.NamedTemporaryFile(prefix="voxguard_", suffix=suffix, delete=False) as handle:
            handle.write(payload)
            path = Path(handle.name)
        result = get_detector().predict(path)
        elapsed = time.perf_counter() - started
        return result, elapsed
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def detection_page() -> None:
    page_title("ANALYSIS WORKSPACE", "AI Voice Detection", "Run the existing project Detector directly; no model is trained or recalibrated here.")
    st.markdown('<div class="vg-note">Uploads are processed locally by the existing Python detector. Temporary audio files are deleted after prediction; only the result summary is kept in this Streamlit session.</div>', unsafe_allow_html=True)
    left, right = st.columns([1.2, .8])
    with left:
        uploaded = st.file_uploader("Upload an audio recording", type=["wav", "flac", "mp3", "ogg", "m4a"], key="audio_upload")
        audio_input = getattr(st, "audio_input", None)
        if audio_input is not None:
            recorded = audio_input("Or record a voice sample", sample_rate=16000, key="voice_recording")
        else:
            recorded = None
            st.warning("Microphone input requires a newer Streamlit version. Use the audio uploader or install the listed Streamlit dependency.")
        selected = read_upload(uploaded, recorded)
        if selected:
            audio_bytes, filename, suffix = selected
            st.caption(f"Selected: {filename} · {len(audio_bytes) / 1024:.1f} KB")
            st.audio(audio_bytes)
            if st.button("Detect Voice", type="primary", key="detect_submit"):
                try:
                    with st.spinner("Loading the existing model and analyzing audio…"):
                        result, elapsed = run_prediction(audio_bytes, filename, suffix)
                    verdict = str(result.get("verdict", "UNCERTAIN")).upper()
                    if verdict not in {"REAL", "FAKE", "UNCERTAIN"}:
                        verdict = "UNCERTAIN"
                    scores = result.get("scores") or {}
                    entry = {
                        "time": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
                        "filename": filename,
                        "prediction": verdict,
                        "confidence": float(result.get("confidence", 0.0)),
                        "p_fake": float(scores.get("ensemble", 0.0)),
                        "duration_sec": float(result.get("duration_sec", 0.0)),
                        "processing_sec": elapsed,
                    }
                    st.session_state.history.append(entry)
                    st.session_state.last_result = {"entry": entry, "result": result}
                except Exception as exc:
                    st.error(f"Audio analysis failed: {exc}")
        else:
            st.info("Choose an audio file or record a sample to enable detection.")
    with right:
        st.subheader("Supported analysis")
        st.write("The existing detector performs mono conversion, 16 kHz resampling, silence trimming, fixed-window preparation, feature extraction, and model scoring.")
        st.caption("Accepted types and minimum usable duration follow src/config.py and src/model_hub.py.")

    last = st.session_state.last_result
    if last:
        entry, result = last["entry"], last["result"]
        st.divider()
        st.subheader("Detection result")
        st.markdown(badge(entry["prediction"]), unsafe_allow_html=True)
        cols = st.columns(4)
        for col, label, value, note in zip(
            cols,
            ("CONFIDENCE", "P(FAKE), ENSEMBLE", "DURATION", "PROCESSING TIME"),
            (f"{entry['confidence']:.1%}", f"{entry['p_fake']:.3f}", f"{entry['duration_sec']:.2f} s", f"{entry['processing_sec']:.2f} s"),
            ("Detector response", "Existing SVM/CNN ensemble", "Audio metadata", "This request"),
        ):
            with col:
                card(label, value, note)
        scores = result.get("scores", {})
        model_cols = st.columns(4)
        for col, key, label in zip(model_cols, ("random_forest", "svm", "cnn", "ensemble"), ("Random Forest", "SVM", "CNN", "Ensemble")):
            with col:
                if key in scores:
                    st.metric(f"P(FAKE) · {label}", f"{float(scores[key]):.3f}")
        notes = result.get("notes") or []
        for note in notes:
            st.caption(note)
        if entry["prediction"] == "UNCERTAIN":
            st.warning("The connected detector reported UNCERTAIN. Treat the recording as unverified.")
        elif result.get("models_agree") is False:
            st.warning("Models disagree. Review the recording and use an independent identity check.")


def security_page() -> None:
    page_title("RESPONSE WORKFLOW", "Cybersecurity Analysis", "Risk follows the latest actual detector result; available actions are simulations only.")
    last = st.session_state.last_result
    if not last:
        st.info("Run an audio detection first to populate this page with an actual result.")
        return
    entry = last["entry"]
    verdict = entry["prediction"]
    risk = {"FAKE": "HIGH", "UNCERTAIN": "ELEVATED / UNRESOLVED", "REAL": "LOWER SIGNAL RISK"}.get(verdict, "UNRESOLVED")
    st.write("Latest file:", entry["filename"])
    st.markdown(badge(verdict), unsafe_allow_html=True)
    st.subheader(f"Risk level: {risk}")
    if verdict == "FAKE":
        st.warning("The detector classified this audio as FAKE. Pause any sensitive request and verify the speaker through a separate trusted channel.")
    elif verdict == "UNCERTAIN":
        st.warning("The detector did not have sufficient evidence for a reliable class. Do not treat this as identity verification.")
    else:
        st.success("The detector classified this audio as REAL. A REAL result does not authenticate the caller or replace normal security checks.")
    st.markdown("#### Demonstration response")
    st.caption("Selecting an action only displays a local confirmation; it does not block, allow, or contact anyone.")
    cols = st.columns(3)
    for col, action in zip(cols, ("Allow", "Request Secondary Verification", "Hold / Block")):
        with col:
            if st.button(action, key=f"action_{action}"):
                st.session_state.security_action = action
    if st.session_state.security_action:
        st.info(f"Simulation only: **{st.session_state.security_action}** selected. No security control was executed.")


def history_page() -> None:
    page_title("ANALYSIS RECORDS", "Detection History", "Results are held in Streamlit session memory and are not written to disk.")
    records = st.session_state.history
    if not records:
        st.info("No session history yet. Analyze an audio file to add the first record.")
        return
    a, b = st.columns([2, 1])
    search = a.text_input("Search filename", placeholder="Type a filename")
    verdict_filter = b.selectbox("Prediction", ["All", "REAL", "FAKE", "UNCERTAIN"])
    frame = pd.DataFrame(records[::-1])
    if search:
        frame = frame[frame.filename.str.contains(search, case=False, na=False)]
    if verdict_filter != "All":
        frame = frame[frame.prediction == verdict_filter]
    st.dataframe(frame, hide_index=True, width="stretch")
    if st.button("Clear session history"):
        st.session_state.history.clear()
        st.session_state.last_result = None
        st.rerun()


def model_performance_page() -> None:
    page_title("VALIDATION SUMMARY", "Model Performance", "Metrics are read from the project’s saved evaluation report; no values are generated by this app.")
    if not METRICS_FILE.is_file():
        st.warning(f"Evaluation report not found: {METRICS_FILE}")
        return
    try:
        report = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        models = report["models"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        st.error(f"Could not read evaluation metrics: {exc}")
        return
    st.markdown(f'<div class="vg-note">Source: <code>{METRICS_FILE.relative_to(ROOT)}</code> · saved test evaluation with n={report.get("n_test", "unknown")} samples. Read-only display.</div>', unsafe_allow_html=True)
    choices = list(models)
    selected = st.selectbox("Model", choices, index=choices.index("ensemble") if "ensemble" in choices else 0)
    model_report = models[selected]
    threshold_choice = st.radio("Saved operating point", ["at_0.5", "at_val_eer_threshold"], horizontal=True, format_func=lambda x: "Threshold 0.5" if x == "at_0.5" else "Validation-selected threshold", key="metric_threshold")
    metrics = model_report.get(threshold_choice)
    if not metrics:
        st.warning("That operating point is not present in the saved report.")
        return
    cols = st.columns(5)
    for col, key, label in zip(cols, ("accuracy", "precision", "recall", "f1", "roc_auc"), ("Accuracy", "Precision", "Recall", "F1-score", "ROC AUC")):
        with col:
            val = metrics.get(key)
            st.metric(label, f"{val:.3f}" if isinstance(val, (float, int)) else "—")
    st.caption(f"FAR / false-positive rate: {metrics.get('far', float('nan')):.3f} · FRR / false-negative rate: {metrics.get('frr', float('nan')):.3f} · threshold recorded in report: {metrics.get('threshold', float('nan')):.3f}")
    cm = metrics.get("confusion_matrix")
    if cm and len(cm) == 2 and all(len(row) == 2 for row in cm):
        left, right = st.columns([1, 1.2])
        with left:
            st.subheader("Confusion matrix")
            fig = go.Figure(go.Heatmap(z=cm, x=["Predicted REAL", "Predicted FAKE"], y=["Actual REAL", "Actual FAKE"], colorscale=[[0,"#12243a"],[1,"#2783c7"]], text=cm, texttemplate="%{text}", showscale=False))
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10,r=10,t=10,b=10), height=310)
            st.plotly_chart(fig, width="stretch")
        with right:
            st.subheader("Saved model comparison")
            comparison = []
            for model_name, values in models.items():
                point = values.get(threshold_choice, {})
                for metric_name in ("accuracy", "precision", "recall", "f1"):
                    if isinstance(point.get(metric_name), (float, int)):
                        comparison.append({"Model": model_name, "Metric": metric_name.upper(), "Score": point[metric_name]})
            if comparison:
                fig = px.bar(pd.DataFrame(comparison), x="Model", y="Score", color="Metric", barmode="group", range_y=[0,1], color_discrete_sequence=["#58a8f7", "#55dbb1", "#f4bd69", "#b99bff"])
                fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=5,r=5,t=10,b=5), legend_title_text="")
                st.plotly_chart(fig, width="stretch")
    st.caption("Use these as the saved report’s results, not a guarantee of real-world performance. The test set is small; check the report and evaluation design before drawing broader conclusions.")


def about_page() -> None:
    page_title("PROJECT OVERVIEW", "About Project", "A B.Tech final-year prototype for voice cloning detection and impersonation risk response.")
    st.markdown('<div class="vg-hero"><h1>AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks</h1><p>The project combines audio machine learning with a security workflow that encourages independent verification when a voice request is suspicious or uncertain.</p></div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.subheader("Objectives")
        st.markdown("- Detect synthetic or cloned speech using the existing trained pipeline.\n- Show model scores and processing details transparently.\n- Treat uncertainty as a reason to verify identity independently.\n- Keep final security decisions with the human operator.")
        st.subheader("ML detection layer")
        st.write("The Streamlit interface imports `src.model_hub.Detector`. The Detector owns audio validation, preprocessing, feature extraction, Random Forest/SVM/CNN scoring, and the existing ensemble verdict.")
    with right:
        st.subheader("Cybersecurity response layer")
        st.write("The application maps the latest detector result to an explanatory risk message and provides simulated response controls. It does not enforce access control or block communications.")
        st.subheader("Technology")
        st.write("Python · Streamlit · Plotly · librosa · NumPy · scikit-learn · PyTorch · SoundFile")
        st.subheader("Future scope")
        st.write("Evaluate on broader speakers, synthesis systems, languages, devices, and real-world channels; connect a verified response workflow only after security and performance review.")


initialize_state()
with st.sidebar:
    st.markdown("# 🛡️ VoxGuard")
    st.caption("VOICE SECURITY · RESEARCH WORKSPACE")
    selected_page = st.radio("Navigation", PAGES, key="selected_page", label_visibility="collapsed")
    st.divider()
    st.markdown("**Model status**")
    st.caption("Existing local model · loaded on first detection")
    st.caption("FastAPI and security enforcement are not used by this UI.")

PAGE_RENDERERS = {
    "Home": home_page,
    "Dashboard": dashboard_page,
    "AI Voice Detection": detection_page,
    "Cybersecurity Analysis": security_page,
    "Detection History": history_page,
    "Model Performance": model_performance_page,
    "About Project": about_page,
}
PAGE_RENDERERS[selected_page]()
