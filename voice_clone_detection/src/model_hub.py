"""Loads all trained models and runs a raw audio file through the full pipeline."""
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from src import config
from src.audio_preprocessing import load_audio, preprocess_waveform, trim_silence
from src.cnn_model import VoiceCNN, apply_stats
from src.feature_extraction import SEGMENT_SAMPLES, extract_features
from src.train_cnn import CHECKPOINT_PATH, predict_scores

RF_PATH = config.MODELS_DIR / "random_forest.joblib"
SVM_PATH = config.MODELS_DIR / "svm_rbf.joblib"
PLATT_PATH = config.MODELS_DIR / "svm_platt.joblib"
CPU = torch.device("cpu")


def load_cnn(path=CHECKPOINT_PATH):
    """Return (network in eval mode, checkpoint meta dict)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run run_module3_cnn.py first.")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = VoiceCNN()
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, ckpt["meta"]


def fit_platt(svm, X_val: np.ndarray, y_val: np.ndarray) -> LogisticRegression:
    """Map raw SVM decision values to P(fake) using the validation split."""
    d = svm.decision_function(X_val).reshape(-1, 1)
    return LogisticRegression(C=100.0).fit(d, y_val)


def svm_probability(svm, platt, X: np.ndarray) -> np.ndarray:
    d = svm.decision_function(X).reshape(-1, 1)
    return platt.predict_proba(d)[:, 1]


class Detector:
    """Raw audio file -> preprocessing -> features -> RF / SVM / CNN / ensemble scores."""

    def __init__(self, threshold: float = 0.5):
        for p in (RF_PATH, SVM_PATH):
            if not p.exists():
                raise FileNotFoundError(f"{p} not found. Run run_module3_baselines.py first.")
        if not PLATT_PATH.exists():
            raise FileNotFoundError(f"{PLATT_PATH} not found. Run evaluate_all.py first.")
        self.threshold = float(threshold)
        self.rf = joblib.load(RF_PATH)
        self.svm = joblib.load(SVM_PATH)
        self.platt = joblib.load(PLATT_PATH)
        self.net, self.meta = load_cnn()

    def prepare(self, path) -> Dict:
        """Exactly the Module 1 + Module 2 pipeline for a single file."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if path.suffix.lower() not in config.AUDIO_EXTENSIONS:
            raise ValueError(
                f"Unsupported extension '{path.suffix}'. Use one of {sorted(config.AUDIO_EXTENSIONS)}"
            )
        try:
            y = load_audio(str(path))
        except Exception as exc:
            raise ValueError(f"Could not decode audio: {exc}") from exc
        if len(y) == 0:
            raise ValueError("Audio file is empty")
        if float(np.max(np.abs(y))) < 1e-6:
            raise ValueError("Audio is silent")

        duration = len(y) / config.SAMPLE_RATE
        trimmed_len = len(trim_silence(y))
        if trimmed_len < config.MIN_SAMPLES:
            raise ValueError(
                f"Not enough speech after silence trimming "
                f"({trimmed_len / config.SAMPLE_RATE:.2f}s, need >= {config.MIN_DURATION_SEC}s)"
            )
        wave = preprocess_waveform(y)
        if wave is None:
            raise ValueError("Audio is silent or invalid after preprocessing")
        if len(wave) != SEGMENT_SAMPLES:
            raise ValueError(f"Unexpected segment length {len(wave)} (expected {SEGMENT_SAMPLES})")

        feats = extract_features(wave)
        notes = []
        if trimmed_len > config.N_SAMPLES:
            notes.append(f"clip is longer than {config.DURATION_SEC:.0f}s: only the centre "
                         f"{config.DURATION_SEC:.0f}s were analysed")
        elif trimmed_len < config.N_SAMPLES:
            notes.append(f"clip is shorter than {config.DURATION_SEC:.0f}s: audio was repeated to fill the window")
        return {
            "summary": feats["summary"],
            # same float16 round-trip as the stored training features
            "logmel": feats["logmel"].astype(np.float16).astype(np.float32),
            "duration_sec": duration,
            "notes": notes,
        }

    def score(self, prepared: Dict) -> Dict[str, float]:
        """Probability of 'fake' from every model, from prepared features."""
        summary = prepared["summary"][None, :].astype(np.float32)
        mel = prepared["logmel"][None, :, :]
        if self.meta["needs_normalization"]:
            mel = apply_stats(mel)
        mel = np.ascontiguousarray(mel, dtype=np.float32)

        rf = float(self.rf.predict_proba(summary)[0, 1])
        svm = float(svm_probability(self.svm, self.platt, summary)[0])
        cnn = float(predict_scores(self.net, mel, CPU)[0])
        return {"random_forest": rf, "svm": svm, "cnn": cnn, "ensemble": (svm + cnn) / 2.0}

    def predict(self, path) -> Dict:
        prepared = self.prepare(path)
        scores = self.score(prepared)
        p = scores["ensemble"]
        is_fake = p >= self.threshold
        return {
            "file": str(path),
            "verdict": "FAKE" if is_fake else "REAL",
            "confidence": p if is_fake else 1.0 - p,
            "scores": scores,
            "models_agree": (scores["svm"] >= self.threshold) == (scores["cnn"] >= self.threshold),
            "threshold": self.threshold,
            "duration_sec": prepared["duration_sec"],
            "notes": prepared["notes"],
        }