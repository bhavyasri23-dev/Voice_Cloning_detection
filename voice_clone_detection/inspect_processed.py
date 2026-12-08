"""Inspects the .npy files and CSVs that your Module 1 produced."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"

print("=== Folder layout (first 3 files per folder) ===")
folders = sorted({p.parent for p in PROC.rglob("*.npy")})
for f in folders:
    files = sorted(f.glob("*.npy"))
    print(f"{f.relative_to(ROOT)}  ({len(files)} files)")
    for p in files[:3]:
        print("    ", p.name)

print("\n=== Array contents (first 5 files) ===")
for p in sorted(PROC.rglob("*.npy"))[:5]:
    a = np.load(p, allow_pickle=False)
    print(f"{p.relative_to(PROC)} | shape={a.shape} dtype={a.dtype} "
          f"min={a.min():.4f} max={a.max():.4f} mean={a.mean():.4f}")

print("\n=== Shape summary over all 200 arrays ===")
shapes = {}
for p in PROC.rglob("*.npy"):
    s = np.load(p, mmap_mode="r").shape
    shapes[s] = shapes.get(s, 0) + 1
print(shapes)

print("\n=== CSV files ===")
for c in sorted(PROC.rglob("*.csv")):
    df = pd.read_csv(c)
    print(f"\n{c.relative_to(ROOT)}  rows={len(df)}")
    print("columns:", list(df.columns))
    print(df.head(3).to_string())