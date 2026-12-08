"""Scans, validates and splits the audio dataset."""
import logging
import random
from pathlib import Path
from typing import Dict, Optional, Tuple

import librosa
import pandas as pd
import soundfile as sf
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src import config

logger = logging.getLogger(__name__)


def scan_dataset(
    real_dir: Path = config.REAL_DIR,
    fake_dir: Path = config.FAKE_DIR,
    max_per_class: Optional[int] = None,
) -> pd.DataFrame:
    """Collect all audio files from the real/fake folders into a DataFrame."""
    rows = []
    rng = random.Random(config.RANDOM_SEED)

    for label_name, folder in (("real", real_dir), ("fake", fake_dir)):
        folder = Path(folder)
        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder}")

        files = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in config.AUDIO_EXTENSIONS
        )
        if not files:
            raise ValueError(
                f"No audio files found in {folder}. "
                f"Supported extensions: {sorted(config.AUDIO_EXTENSIONS)}"
            )
        if max_per_class is not None and len(files) > max_per_class:
            files = rng.sample(files, max_per_class)
            files.sort()

        for p in files:
            rows.append(
                {
                    "path": str(p),
                    "filename": p.name,
                    "label": config.LABEL_MAP[label_name],
                    "label_name": label_name,
                }
            )

    df = pd.DataFrame(rows)
    logger.info("Scanned %d files (%s)", len(df), df["label_name"].value_counts().to_dict())
    return df


def _probe_audio(path: str) -> Tuple[float, int]:
    """Return (duration_sec, sample_rate); raises if the file is unreadable."""
    try:
        info = sf.info(path)
        if info.frames <= 0 or info.samplerate <= 0:
            raise RuntimeError("empty audio")
        return info.frames / info.samplerate, info.samplerate
    except Exception:
        # Fallback for formats soundfile cannot read (e.g. m4a)
        duration = librosa.get_duration(path=path)
        sr = int(librosa.get_samplerate(path))
        if duration <= 0:
            raise RuntimeError("empty audio")
        return float(duration), sr


def validate_files(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Check every file is readable and long enough. Returns (valid_df, invalid_df)."""
    durations, rates, errors = [], [], []

    for path in tqdm(df["path"], desc="Validating audio"):
        try:
            dur, sr = _probe_audio(path)
            durations.append(dur)
            rates.append(sr)
            errors.append(None if dur >= config.MIN_DURATION_SEC
                          else f"too short ({dur:.2f}s)")
        except Exception as exc:
            durations.append(None)
            rates.append(None)
            errors.append(f"unreadable: {exc}")

    df = df.copy()
    df["duration_sec"] = durations
    df["sample_rate"] = rates
    df["error"] = errors

    invalid = df[df["error"].notna()].reset_index(drop=True)
    valid = df[df["error"].isna()].drop(columns=["error"]).reset_index(drop=True)

    if len(invalid):
        logger.warning("%d invalid files were removed", len(invalid))
        for row in invalid.itertuples(index=False):
            logger.warning("  %s -> %s", row.path, row.error)
    return valid, invalid


def split_dataset(
    df: pd.DataFrame,
    val_size: float = config.VAL_SIZE,
    test_size: float = config.TEST_SIZE,
    seed: int = config.RANDOM_SEED,
) -> Dict[str, pd.DataFrame]:
    """Stratified train/val/test split (keeps the real/fake ratio in every split)."""
    min_class_count = df["label"].value_counts().min()
    if min_class_count < 10:
        raise ValueError(
            f"Need at least 10 valid files per class for a stratified split "
            f"(smallest class has {min_class_count})."
        )

    train_df, temp_df = train_test_split(
        df, test_size=val_size + test_size, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_size / (val_size + test_size),
        stratify=temp_df["label"],
        random_state=seed,
    )
    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


def save_splits(splits: Dict[str, pd.DataFrame], out_dir: Path = config.METADATA_DIR) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    logger.info("Split CSVs saved to %s", out_dir)


def load_splits(in_dir: Path = config.METADATA_DIR) -> Dict[str, pd.DataFrame]:
    in_dir = Path(in_dir)
    splits = {}
    for name in ("train", "val", "test"):
        csv_path = in_dir / f"{name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"{csv_path} not found. Run run_module1.py first.")
        splits[name] = pd.read_csv(csv_path)
    return splits


def print_summary(splits: Dict[str, pd.DataFrame]) -> None:
    print("\n=== Dataset split summary ===")
    for name, df in splits.items():
        counts = df["label_name"].value_counts().to_dict()
        print(f"{name:>5}: {len(df):6d} files | real={counts.get('real', 0)} fake={counts.get('fake', 0)}")