"""Audio preprocessing: load, resample, trim, normalize, fix length, save."""
import logging
from pathlib import Path
from typing import Dict, Optional

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

from src import config

logger = logging.getLogger(__name__)


def load_audio(path: str, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """Load as mono float32 and resample to `sr`."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def trim_silence(y: np.ndarray, top_db: int = config.TRIM_TOP_DB) -> np.ndarray:
    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    return trimmed


def normalize_peak(y: np.ndarray, target: float = config.PEAK_TARGET) -> Optional[np.ndarray]:
    """Scale so max |amplitude| == target. Returns None for (near-)silent audio."""
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak < 1e-6:
        return None
    return (y / peak * target).astype(np.float32)


def fix_length(y: np.ndarray, n_samples: int = config.N_SAMPLES) -> np.ndarray:
    """Center-crop long clips; wrap-pad (repeat) short clips to avoid artificial silence."""
    if len(y) >= n_samples:
        start = (len(y) - n_samples) // 2
        return y[start:start + n_samples]
    return np.pad(y, (0, n_samples - len(y)), mode="wrap")


def preprocess_waveform(y: np.ndarray) -> Optional[np.ndarray]:
    """Full pipeline on an already loaded waveform. Returns None if unusable."""
    y = trim_silence(y)
    if len(y) < config.MIN_SAMPLES:
        return None
    y = normalize_peak(y)
    if y is None or not np.all(np.isfinite(y)):
        return None
    return fix_length(y)


def preprocess_file(path: str) -> Optional[np.ndarray]:
    """Load + preprocess one file. Returns None (and logs) on failure."""
    try:
        return preprocess_waveform(load_audio(path))
    except Exception as exc:
        logger.warning("Failed to preprocess %s: %s", path, exc)
        return None


def preprocess_dataset(
    splits: Dict[str, pd.DataFrame],
    out_dir: Path = config.PROCESSED_DIR,
    manifest_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """Preprocess every file in every split and save one .npy per file.

    Writes manifest_<split>.csv with `processed_path` relative to `out_dir`.
    """
    out_dir = Path(out_dir)
    manifest_dir = Path(manifest_dir) if manifest_dir else out_dir
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifests = {}

    for split_name, df in splits.items():
        records, failed = [], 0
        for i, row in enumerate(
            tqdm(df.itertuples(index=False), total=len(df), desc=f"Preprocessing {split_name}")
        ):
            wav = preprocess_file(row.path)
            if wav is None:
                failed += 1
                continue
            target_dir = out_dir / split_name / row.label_name
            target_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{i:06d}_{Path(row.path).stem}.npy"
            np.save(target_dir / fname, wav)
            records.append(
                {
                    "processed_path": (Path(split_name) / row.label_name / fname).as_posix(),
                    "label": row.label,
                    "label_name": row.label_name,
                    "source_path": row.path,
                    "split": split_name,
                }
            )

        manifest = pd.DataFrame(records)
        manifest.to_csv(manifest_dir / f"manifest_{split_name}.csv", index=False)
        manifests[split_name] = manifest
        logger.info("%s: %d saved, %d failed", split_name, len(manifest), failed)

    return manifests