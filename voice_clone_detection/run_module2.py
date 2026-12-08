"""Module 2: extract features for all splits, compute train-only stats, save manifests.

Reads data/processed/manifest_<split>.csv produced by Module 1 (.npy waveforms).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import feature_extraction as fe

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

SPLITS = ("train", "val", "test")


def load_manifest(split: str) -> pd.DataFrame:
    path = fe.PROCESSED_DIR / f"manifest_{split}.csv"
    if not path.exists():
        print(f"ERROR: {path} not found. Run run_module1.py first.")
        sys.exit(1)
    df = pd.read_csv(path)
    df["segment_path"] = df["processed_path"].apply(lambda p: str(fe.PROCESSED_DIR / p))
    missing = [p for p in df["segment_path"] if not Path(p).exists()]
    if missing:
        print(f"ERROR: {len(missing)} processed files listed in {path.name} are missing, e.g. {missing[0]}")
        sys.exit(1)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="max files per class per split (quick test)")
    ap.add_argument("--overwrite", action="store_true", help="recompute cached feature files")
    args = ap.parse_args()

    fe.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    fe.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    failures, feature_manifests = [], {}

    for split in SPLITS:
        df = load_manifest(split)
        if args.limit:
            df = df.groupby("label", group_keys=False).head(args.limit).reset_index(drop=True)

        kept_rows, summ_list = [], []
        it = df.iterrows()
        if tqdm:
            it = tqdm(it, total=len(df), desc=f"features:{split}")

        for _, r in it:
            stem = Path(r["segment_path"]).stem
            out = fe.FEATURES_DIR / split / r["label_name"] / f"{stem}.npz"
            try:
                if out.exists() and not args.overwrite:
                    with np.load(out) as z:
                        summ = z["summary"]
                else:
                    y = fe.load_segment(r["segment_path"])
                    feats = fe.extract_features(y)
                    fe.save_features(out, feats)
                    summ = feats["summary"]
            except Exception as e:
                failures.append({"segment_path": r["segment_path"], "split": split, "error": str(e)})
                continue
            row = r.to_dict()
            row["feature_path"] = str(out)
            kept_rows.append(row)
            summ_list.append(summ)

        manifest = pd.DataFrame(kept_rows)
        if manifest.empty or manifest["label"].nunique() < 2:
            print(f"ERROR: split '{split}' ended up with fewer than 2 classes after extraction.")
            sys.exit(1)
        manifest.to_csv(fe.FEATURES_DIR / f"{split}_features.csv", index=False)
        np.savez(fe.FEATURES_DIR / f"summary_{split}.npz",
                 X=np.vstack(summ_list).astype(np.float32),
                 y=manifest["label"].to_numpy().astype(np.int64))
        feature_manifests[split] = manifest

    print("\nComputing normalization statistics from TRAIN split only...")
    stats = fe.compute_stats(feature_manifests["train"]["feature_path"].tolist())
    fe.save_stats(stats)

    if failures:
        pd.DataFrame(failures).to_csv(fe.LOGS_DIR / "feature_failures.csv", index=False)

    print("\n=== Module 2 summary ===")
    for split, m in feature_manifests.items():
        real = int((m["label"] == 0).sum())
        fake = int((m["label"] == 1).sum())
        print(f"{split:>5}: {len(m):6d} segments | real={real} | fake={fake}")
    print(f"log-mel shape per segment : ({fe.N_MELS}, {fe.N_FRAMES})")
    print(f"MFCC stack shape          : ({3 * fe.N_MFCC}, {fe.N_FRAMES})")
    print(f"summary vector size       : {fe.SUMMARY_DIM}")
    print(f"failed segments           : {len(failures)} (see logs/feature_failures.csv)" if failures
          else "failed segments           : 0")
    print(f"stats saved to            : {fe.STATS_PATH}")
    print(f"features saved under      : {fe.FEATURES_DIR}")


if __name__ == "__main__":
    main()