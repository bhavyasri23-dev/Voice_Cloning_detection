"""PyTorch Dataset and DataLoader helpers for the cached features."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src import feature_extraction as fe

VALID_FEATURES = ("logmel", "mfcc", "summary")


class FeatureDataset(Dataset):
    """Returns (x, label). x is (1, F, T) for logmel/mfcc, or (D,) for summary."""

    def __init__(self, manifest_csv, stats_path=fe.STATS_PATH, feature="logmel", augment=False):
        if feature not in VALID_FEATURES:
            raise ValueError(f"feature must be one of {VALID_FEATURES}")
        self.df = pd.read_csv(manifest_csv)
        self.feature = feature
        self.augment = augment
        st = np.load(stats_path)
        self.mean = st[f"{feature}_mean"].astype(np.float32)
        self.std = st[f"{feature}_std"].astype(np.float32)
        if feature != "summary":
            self.mean = self.mean[:, None]
            self.std = self.std[:, None]

    def __len__(self):
        return len(self.df)

    @property
    def labels(self):
        return self.df["label"].to_numpy()

    def _spec_augment(self, x: np.ndarray) -> np.ndarray:
        """Light SpecAugment: one frequency mask and one time mask (set to the mean = 0)."""
        f, t = x.shape
        fw = np.random.randint(0, max(2, f // 10))
        f0 = np.random.randint(0, max(1, f - fw))
        x[f0:f0 + fw, :] = 0.0
        tw = np.random.randint(0, max(2, t // 10))
        t0 = np.random.randint(0, max(1, t - tw))
        x[:, t0:t0 + tw] = 0.0
        return x

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with np.load(row["feature_path"]) as z:
            x = z[self.feature].astype(np.float32)
        x = (x - self.mean) / self.std
        if self.feature != "summary":
            if self.augment:
                x = self._spec_augment(x)
            x = x[None, :, :]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(float(row["label"]), dtype=torch.float32)


def make_loader(split, feature="logmel", batch_size=32, augment=None, balanced=False,
                num_workers=0, manifest_csv=None):
    """Build a DataLoader for 'train', 'val' or 'test'.

    - augment defaults to True for train only.
    - balanced=True uses a weighted sampler so both classes appear equally often.
    - num_workers=0 is the safest setting on Windows.
    """
    manifest_csv = manifest_csv or (fe.FEATURES_DIR / f"{split}_features.csv")
    if augment is None:
        augment = split == "train"
    ds = FeatureDataset(manifest_csv, feature=feature, augment=augment)

    sampler, shuffle = None, split == "train"
    if balanced and split == "train":
        labels = ds.labels
        class_counts = np.bincount(labels, minlength=2).astype(np.float64)
        weights = 1.0 / class_counts[labels]
        sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(ds), replacement=True)
        shuffle = False

    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                      num_workers=num_workers, drop_last=False)