"""Loads the feature files created by Module 2."""
from pathlib import Path
from typing import List, Tuple

import numpy as np

from src import config

FEATURES_DIR = config.DATA_DIR / "features"


def list_split_files(split: str, features_dir: Path = FEATURES_DIR) -> Tuple[List[Path], np.ndarray]:
    """Return sorted .npz paths of a split and their labels (from the real/fake folder)."""
    files: List[Path] = []
    labels: List[int] = []
    for class_name, label in config.LABEL_MAP.items():
        folder = Path(features_dir) / split / class_name
        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder}. Run Module 2 first.")
        found = sorted(folder.glob("*.npz"))
        files.extend(found)
        labels.extend([label] * len(found))
    if not files:
        raise ValueError(f"No feature files found for split '{split}' in {features_dir}")
    return files, np.asarray(labels, dtype=np.int64)


def load_summary(split: str, features_dir: Path = FEATURES_DIR) -> Tuple[np.ndarray, np.ndarray]:
    """Return (X, y): X has shape (N, 184) float32, y has shape (N,) int64."""
    files, y = list_split_files(split, features_dir)
    rows = []
    for f in files:
        with np.load(f) as data:
            rows.append(data["summary"])
    X = np.stack(rows).astype(np.float32)
    if not np.all(np.isfinite(X)):
        raise ValueError(f"Non-finite values found in '{split}' summary features")
    return X, y