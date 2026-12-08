"""CNN model, log-mel loading/normalization and augmentation for Module 3B."""
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src import config
from src.data_utils import list_split_files

STATS_PATH = config.MODELS_DIR / "feature_stats.npz"


# ----------------------------------------------------------------- data
def load_logmel(split: str):
    """Return (X, y): X has shape (N, 128, T) float32, y has shape (N,) int64."""
    files, y = list_split_files(split)
    arrays = []
    for f in files:
        with np.load(f) as data:
            arrays.append(data["logmel"].astype(np.float32))
    X = np.stack(arrays)
    if not np.all(np.isfinite(X)):
        raise ValueError(f"Non-finite values in log-mel features of split '{split}'")
    return X, y


def needs_normalization(X_train: np.ndarray) -> bool:
    """False if the stored features already look standardized (per-bin mean~0, std~1)."""
    mean = X_train.mean(axis=(0, 2))
    std = X_train.std(axis=(0, 2))
    already = np.abs(mean).max() < 0.1 and np.abs(std - 1.0).max() < 0.2
    return not already


def apply_stats(X: np.ndarray, stats_path=STATS_PATH) -> np.ndarray:
    with np.load(stats_path) as s:
        mean = s["logmel_mean"].astype(np.float32)
        std = s["logmel_std"].astype(np.float32)
    return ((X - mean[None, :, None]) / (std[None, :, None] + 1e-8)).astype(np.float32)


def load_logmel_normalized(split: str, needs_norm: bool):
    X, y = load_logmel(split)
    if needs_norm:
        X = apply_stats(X)
    return X, y


# ------------------------------------------------------------ augmentation
def augment_spec(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Augment one normalized log-mel (F, T). Returns a new array."""
    x = x.copy()
    n_freq, n_time = x.shape

    # random circular time shift (clips were wrap-padded in Module 1, so this is natural)
    shift = int(rng.integers(-n_time // 10, n_time // 10 + 1))
    if shift:
        x = np.roll(x, shift, axis=1)

    # frequency masking (fill with 0 = the normalized mean)
    for _ in range(2):
        w = int(rng.integers(0, min(15, n_freq) + 1))
        if w:
            f0 = int(rng.integers(0, n_freq - w + 1))
            x[f0:f0 + w, :] = 0.0

    # time masking
    for _ in range(2):
        w = int(rng.integers(0, min(40, n_time) + 1))
        if w:
            t0 = int(rng.integers(0, n_time - w + 1))
            x[:, t0:t0 + w] = 0.0

    # light gaussian noise
    if rng.random() < 0.5:
        x = x + rng.normal(0.0, 0.05, size=x.shape).astype(np.float32)
    return x.astype(np.float32)


class LogMelDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False, seed: int = 0):
        self.X = X
        self.y = y.astype(np.float32)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        x = self.X[i]
        if self.augment:
            x = augment_spec(x, self.rng)
        return torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0), torch.tensor(self.y[i])


# ------------------------------------------------------------------ model
def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class VoiceCNN(nn.Module):
    """Input (B, 1, n_mels, T) -> one logit per clip (higher = more likely fake)."""

    def __init__(self, channels=(16, 32, 64, 128), dropout: float = 0.4):
        super().__init__()
        layers, c_in = [], 1
        for c in channels:
            layers.append(_block(c_in, c))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c_in, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)