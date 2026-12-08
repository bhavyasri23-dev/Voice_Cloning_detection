"""Lists everything under data/features and models/feature_stats.npz with shapes."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def describe(path: Path) -> None:
    rel = path.relative_to(ROOT)
    if path.suffix == ".npy":
        arr = np.load(path, allow_pickle=True)
        print(f"{rel} | shape={arr.shape} dtype={arr.dtype}")
    elif path.suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        print(f"{rel}")
        for key in data.files:
            print(f"    key '{key}': shape={data[key].shape} dtype={data[key].dtype}")
    else:
        print(f"{rel} | {path.stat().st_size} bytes")


def main() -> None:
    feat_dir = ROOT / "data" / "features"
    files = sorted(p for p in feat_dir.rglob("*") if p.is_file())
    print(f"{len(files)} files under {feat_dir}\n")
    for p in files[:40]:
        describe(p)
    if len(files) > 40:
        print(f"... and {len(files) - 40} more files")
    print()
    stats = ROOT / "models" / "feature_stats.npz"
    if stats.exists():
        describe(stats)


if __name__ == "__main__":
    main()