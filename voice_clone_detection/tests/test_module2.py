"""Self-contained tests for Module 2 (synthetic audio, no dataset needed)."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import soundfile as sf
from torch.utils.data import DataLoader

from src import feature_extraction as fe
from src.feature_dataset import FeatureDataset


def synth(kind, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(fe.SEGMENT_SAMPLES) / fe.SR
    if kind == "tone":
        y = 0.5 * np.sin(2 * np.pi * (200 + 30 * seed) * t) + 0.01 * rng.standard_normal(t.size)
    else:
        y = 0.3 * rng.standard_normal(t.size)
    return (y / np.max(np.abs(y)) * 0.95).astype(np.float32)


def main():
    tmp = Path(tempfile.mkdtemp())

    # 1. load_segment: .wav pad/truncate and .npy loading
    sf.write(str(tmp / "short.wav"), synth("tone", 0)[: fe.SR * 2], fe.SR)
    sf.write(str(tmp / "long.wav"), np.tile(synth("tone", 0), 2), fe.SR)
    assert len(fe.load_segment(tmp / "short.wav")) == fe.SEGMENT_SAMPLES
    assert len(fe.load_segment(tmp / "long.wav")) == fe.SEGMENT_SAMPLES
    np.save(tmp / "seg.npy", synth("tone", 3))
    y_npy = fe.load_segment(tmp / "seg.npy")
    assert y_npy.shape == (fe.SEGMENT_SAMPLES,) and y_npy.dtype == np.float32
    print("[PASS] load_segment handles .wav (pad/truncate) and .npy")

    # 2. feature shapes and finiteness
    feats = fe.extract_features(synth("tone", 1))
    assert feats["logmel"].shape == (fe.N_MELS, fe.N_FRAMES), feats["logmel"].shape
    assert feats["mfcc"].shape == (3 * fe.N_MFCC, fe.N_FRAMES), feats["mfcc"].shape
    assert feats["summary"].shape == (fe.SUMMARY_DIM,), feats["summary"].shape
    assert all(np.all(np.isfinite(v)) for v in feats.values())
    print(f"[PASS] Shapes: logmel {feats['logmel'].shape}, mfcc {feats['mfcc'].shape}, summary {feats['summary'].shape}")

    # 3. features discriminate between different signal types
    tone = fe.extract_features(synth("tone", 2))["summary"]
    noise = fe.extract_features(synth("noise", 2))["summary"]
    assert np.linalg.norm(tone - noise) > 1.0
    print("[PASS] Tone and noise give clearly different summary vectors")

    # 4. save / reload, float16 round trip
    fe.save_features(tmp / "f.npz", feats)
    with np.load(tmp / "f.npz") as z:
        assert z["logmel"].dtype == np.float16 and z["summary"].dtype == np.float32
        assert np.allclose(z["logmel"].astype(np.float32), feats["logmel"], atol=0.5)
    print("[PASS] Feature save/load round trip")

    # 5. stats + dataset on a small synthetic manifest
    rows = []
    for i in range(8):
        kind = "tone" if i % 2 == 0 else "noise"
        p = tmp / "feat" / f"{i}.npz"
        fe.save_features(p, fe.extract_features(synth(kind, i)))
        rows.append({"feature_path": str(p), "label": i % 2})
    manifest = tmp / "train_features.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    stats = fe.compute_stats([r["feature_path"] for r in rows])
    fe.save_stats(stats, tmp / "stats.npz")
    assert all(np.all(np.isfinite(v)) and v.dtype == np.float32 for v in stats.values())
    assert np.all(stats["logmel_std"] > 0)
    print("[PASS] Normalization statistics computed")

    ds = FeatureDataset(manifest, stats_path=tmp / "stats.npz", feature="logmel")
    x, y = ds[0]
    assert tuple(x.shape) == (1, fe.N_MELS, fe.N_FRAMES) and y.item() in (0.0, 1.0)
    overall = float(np.mean([ds[i][0].numpy().mean() for i in range(len(ds))]))
    assert abs(overall) < 1e-2, overall
    print(f"[PASS] FeatureDataset logmel: shape {tuple(x.shape)}, normalized mean {overall:.5f}")

    for feat, expected in (("mfcc", (1, 3 * fe.N_MFCC, fe.N_FRAMES)), ("summary", (fe.SUMMARY_DIM,))):
        d = FeatureDataset(manifest, stats_path=tmp / "stats.npz", feature=feat)
        assert tuple(d[0][0].shape) == expected
    print("[PASS] FeatureDataset mfcc and summary modes")

    aug = FeatureDataset(manifest, stats_path=tmp / "stats.npz", feature="logmel", augment=True)
    assert tuple(aug[0][0].shape) == (1, fe.N_MELS, fe.N_FRAMES)
    print("[PASS] Augmentation keeps shape")

    # 6. DataLoader batching
    loader = DataLoader(FeatureDataset(manifest, stats_path=tmp / "stats.npz"), batch_size=4)
    xb, yb = next(iter(loader))
    assert tuple(xb.shape) == (4, 1, fe.N_MELS, fe.N_FRAMES) and tuple(yb.shape) == (4,)
    print(f"[PASS] Batch shape {tuple(xb.shape)}")

    print("\nALL MODULE 2 TESTS PASSED")


if __name__ == "__main__":
    main()