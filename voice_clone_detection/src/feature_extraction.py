"""Feature extraction: log-mel, MFCC(+deltas), summary vector, and train-only statistics."""
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src import config

# ---------- Paths (independent of config naming differences) ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
STATS_PATH = MODELS_DIR / "feature_stats.npz"

# ---------- Feature parameters ----------
SR = int(getattr(config, "SAMPLE_RATE", 16000))
SEGMENT_SAMPLES = int(getattr(config, "SEGMENT_SAMPLES", SR * 4))
N_FFT = 512
WIN_LENGTH = 400            # 25 ms at 16 kHz
HOP_LENGTH = 160            # 10 ms at 16 kHz
N_MELS = 128
N_MFCC = 40
FMIN = 20.0
FMAX = SR / 2.0
CONTRAST_BANDS = 5          # gives 6 contrast rows

N_FRAMES = 1 + SEGMENT_SAMPLES // HOP_LENGTH          # 401 for 4 s @ 16 kHz
# rows: mfcc(40) + delta(40) + 6 spectral scalars + 6 contrast = 92 ; mean+std -> 184
SUMMARY_DIM = 2 * (2 * N_MFCC + 6 + (CONTRAST_BANDS + 1))


def load_segment(path) -> np.ndarray:
    """Load a processed segment (.npy waveform or audio file) as mono float32,
    forced to exactly SEGMENT_SAMPLES at SR."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        y = np.load(path, allow_pickle=False).astype(np.float32)
        sr = SR
    else:
        y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if y.size == 0:
        raise ValueError("empty audio")
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    if len(y) < SEGMENT_SAMPLES:
        y = np.tile(y, int(np.ceil(SEGMENT_SAMPLES / len(y))))
    return y[:SEGMENT_SAMPLES].astype(np.float32)

def compute_logmel(y: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX, power=2.0,
    )
    return librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None).astype(np.float32)


def compute_mfcc_stack(logmel: np.ndarray) -> np.ndarray:
    """MFCC + delta + delta-delta stacked: shape (3 * N_MFCC, T)."""
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=N_MFCC)
    d1 = librosa.feature.delta(mfcc, order=1)
    d2 = librosa.feature.delta(mfcc, order=2)
    return np.vstack([mfcc, d1, d2]).astype(np.float32)


def compute_summary(y: np.ndarray, mfcc_stack: np.ndarray) -> np.ndarray:
    """Utterance-level statistics (mean and std over time) for classical models."""
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH))
    rows = [
        mfcc_stack[:N_MFCC],                 # MFCC
        mfcc_stack[N_MFCC:2 * N_MFCC],       # delta MFCC
        librosa.feature.spectral_centroid(S=S, sr=SR),
        librosa.feature.spectral_bandwidth(S=S, sr=SR),
        librosa.feature.spectral_rolloff(S=S, sr=SR),
        librosa.feature.spectral_flatness(S=S),
        librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP_LENGTH),
        librosa.feature.rms(S=S, frame_length=N_FFT),
        librosa.feature.spectral_contrast(S=S, sr=SR, n_bands=CONTRAST_BANDS, fmin=125.0),
    ]
    t = min(r.shape[1] for r in rows)
    mat = np.vstack([r[:, :t] for r in rows])
    return np.concatenate([mat.mean(axis=1), mat.std(axis=1)]).astype(np.float32)


def extract_features(y: np.ndarray) -> dict:
    logmel = compute_logmel(y)
    mfcc = compute_mfcc_stack(logmel)
    summary = compute_summary(y, mfcc)
    for name, arr in (("logmel", logmel), ("mfcc", mfcc), ("summary", summary)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"non-finite values in {name}")
    return {"logmel": logmel, "mfcc": mfcc, "summary": summary}


def save_features(path, feats: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        logmel=feats["logmel"].astype(np.float16),
        mfcc=feats["mfcc"].astype(np.float16),
        summary=feats["summary"].astype(np.float32),
    )


def compute_stats(feature_paths) -> dict:
    """Streaming per-bin mean/std over TRAIN feature files only."""
    s_lm = q_lm = np.zeros(N_MELS, dtype=np.float64)
    s_lm, q_lm = np.zeros(N_MELS), np.zeros(N_MELS)
    s_mf, q_mf = np.zeros(3 * N_MFCC), np.zeros(3 * N_MFCC)
    s_su, q_su = np.zeros(SUMMARY_DIM), np.zeros(SUMMARY_DIM)
    n_t = n_f = 0
    for p in feature_paths:
        with np.load(p) as z:
            lm = z["logmel"].astype(np.float64)
            mf = z["mfcc"].astype(np.float64)
            su = z["summary"].astype(np.float64)
        s_lm += lm.sum(axis=1); q_lm += (lm ** 2).sum(axis=1)
        s_mf += mf.sum(axis=1); q_mf += (mf ** 2).sum(axis=1)
        s_su += su;             q_su += su ** 2
        n_t += lm.shape[1]
        n_f += 1
    if n_f == 0:
        raise RuntimeError("No training feature files to compute statistics from.")

    def finish(s, q, n):
        mean = s / n
        std = np.sqrt(np.maximum(q / n - mean ** 2, 0.0))
        return mean.astype(np.float32), np.maximum(std, 1e-5).astype(np.float32)

    lm_mean, lm_std = finish(s_lm, q_lm, n_t)
    mf_mean, mf_std = finish(s_mf, q_mf, n_t)
    su_mean, su_std = finish(s_su, q_su, n_f)
    return {
        "logmel_mean": lm_mean, "logmel_std": lm_std,
        "mfcc_mean": mf_mean, "mfcc_std": mf_std,
        "summary_mean": su_mean, "summary_std": su_std,
    }


def save_stats(stats: dict, path=STATS_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **stats)