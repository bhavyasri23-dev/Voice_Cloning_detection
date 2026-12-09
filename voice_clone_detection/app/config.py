"""Presentation configuration; model configuration remains owned by src.config."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
STYLE_FILE = APP_DIR / "styles" / "main.css"
METRICS_FILE = PROJECT_ROOT / "results" / "final_evaluation.json"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
PAGE_NAMES = (
    "Home",
    "Dashboard",
    "AI Voice Detection",
    "Cybersecurity Analysis",
    "Detection History",
    "Model Performance",
    "About Project",
)

PAGE_DESCRIPTIONS = {
    "Home": "Voice authenticity and impersonation risk workspace",
    "Dashboard": "A view of detection activity in this session",
    "AI Voice Detection": "Analyze audio with the existing trained detector",
    "Cybersecurity Analysis": "Review risk signals and recommended response",
    "Detection History": "Review analysis records from this session",
    "Model Performance": "Saved held-out evaluation results",
    "About Project": "Project objectives, architecture, and technology",
}
