"""Central configuration for the voice cloning detection project."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
REAL_DIR = RAW_DIR / "small_dataset" / "real"
FAKE_DIR = RAW_DIR / "small_dataset" / "fake"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = PROJECT_ROOT / "logs"

# Audio settings
SAMPLE_RATE = 16000          # Hz, all audio is resampled to this
DURATION_SEC = 4.0           # every clip is fixed to this length
N_SAMPLES = int(SAMPLE_RATE * DURATION_SEC)
MIN_DURATION_SEC = 0.5       # files shorter than this are rejected
MIN_SAMPLES = int(SAMPLE_RATE * MIN_DURATION_SEC)
TRIM_TOP_DB = 30             # silence threshold for trimming
PEAK_TARGET = 0.95           # peak normalization target

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}

# Labels: 0 = real (bonafide human voice), 1 = fake (cloned/synthetic)
LABEL_MAP = {"real": 0, "fake": 1}

# Splits
VAL_SIZE = 0.15
TEST_SIZE = 0.15
RANDOM_SEED = 42