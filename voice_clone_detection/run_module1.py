"""Runs Module 1: scan -> validate -> split -> preprocess."""
import argparse
import logging
import sys

from src import config
from src.audio_preprocessing import preprocess_dataset
from src.dataset_loader import (
    print_summary,
    save_splits,
    scan_dataset,
    split_dataset,
    validate_files,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 1: dataset loading + preprocessing")
    parser.add_argument("--max-per-class", type=int, default=None,
                        help="Limit files per class (useful for a quick trial run)")
    args = parser.parse_args()

    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(config.LOGS_DIR / "module1.log", encoding="utf-8"),
        ],
    )

    df = scan_dataset(max_per_class=args.max_per_class)
    valid_df, invalid_df = validate_files(df)
    if not invalid_df.empty:
        invalid_df.to_csv(config.METADATA_DIR / "invalid_files.csv", index=False)

    splits = split_dataset(valid_df)
    save_splits(splits)
    print_summary(splits)

    manifests = preprocess_dataset(splits)
    print("\n=== Preprocessing summary ===")
    for name, m in manifests.items():
        print(f"{name:>5}: {len(m)} clips saved "
              f"({config.N_SAMPLES} samples @ {config.SAMPLE_RATE} Hz each)")
    print(f"\nProcessed audio: {config.PROCESSED_DIR}")
    print("Module 1 complete.")


if __name__ == "__main__":
    main()