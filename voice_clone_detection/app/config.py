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
    "Original Voice Registration",
    "Voice Identity Verification",
    "AI Voice Detection",
    "Cybersecurity Analysis",
    "Detection History",
    "Model Performance",
    "About Project",
)

PAGE_DESCRIPTIONS = {
    "Home": "Voice authenticity and impersonation risk workspace",
    "Dashboard": "A view of persistent detection activity",
    "Original Voice Registration": "Enroll multiple consented voice samples into an encrypted speaker profile",
    "Voice Identity Verification": "Compare an incoming voice with a registered profile and run separate spoof analysis",
    "AI Voice Detection": "Analyze audio with the existing trained detector",
    "Cybersecurity Analysis": "Review separate identity and synthetic-speech signals",
    "Detection History": "Review persistent identity, spoof, and security analysis records",
    "Model Performance": "Saved held-out evaluation results",
    "About Project": "Project objectives, architecture, and technology",
}
