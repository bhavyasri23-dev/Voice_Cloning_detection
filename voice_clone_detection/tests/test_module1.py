"""Tests Module 1 on temporary synthetic audio (does not touch your real data)."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.audio_preprocessing import fix_length, normalize_peak, preprocess_dataset
from src.dataset_loader import scan_dataset, split_dataset, validate_files


def make_clip(path: Path, sr: int, seconds: float, rng, stereo=False) -> None:
    n = int(sr * seconds)
    t = np.arange(n) / sr
    y = 0.3 * np.sin(2 * np.pi * rng.uniform(100, 400) * t) + 0.05 * rng.standard_normal(n)
    y[: int(0.2 * sr)] = 0.0  # leading silence so trimming has something to do
    if stereo:
        y = np.stack([y, y], axis=1)
    sf.write(str(path), y.astype(np.float32), sr)


def main() -> None:
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        real_dir, fake_dir = tmp / "real", tmp / "fake"
        real_dir.mkdir()
        fake_dir.mkdir()

        for i in range(20):
            make_clip(real_dir / f"r{i}.wav", sr=[16000, 22050, 44100][i % 3],
                      seconds=rng.uniform(1.0, 6.0), rng=rng, stereo=(i == 0))
            make_clip(fake_dir / f"f{i}.wav", sr=16000,
                      seconds=rng.uniform(1.0, 6.0), rng=rng)
        (fake_dir / "corrupt.wav").write_bytes(b"this is not audio")

        # 1. scan
        df = scan_dataset(real_dir, fake_dir)
        assert len(df) == 41, f"expected 41 files, got {len(df)}"
        print("PASS scan_dataset")

        # 2. validate (corrupt file must be rejected)
        valid, invalid = validate_files(df)
        assert len(valid) == 40 and len(invalid) == 1, (len(valid), len(invalid))
        print("PASS validate_files (corrupt file rejected)")

        # 3. split
        splits = split_dataset(valid)
        total = sum(len(s) for s in splits.values())
        assert total == 40
        for name, s in splits.items():
            assert set(s["label"]) == {0, 1}, f"{name} split is missing a class"
        paths = [set(s["path"]) for s in splits.values()]
        assert not (paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2]), "split leakage"
        print("PASS split_dataset (stratified, no overlap)")

        # 4. unit checks
        assert len(fix_length(np.ones(100, dtype=np.float32))) == config.N_SAMPLES
        assert len(fix_length(np.ones(config.N_SAMPLES * 2, dtype=np.float32))) == config.N_SAMPLES
        assert normalize_peak(np.zeros(1000, dtype=np.float32)) is None
        print("PASS fix_length / normalize_peak")

        # 5. full preprocessing
        out = tmp / "processed"
        manifests = preprocess_dataset(splits, out_dir=out)
        n_saved = 0
        for name, m in manifests.items():
            for rel in m["processed_path"]:
                arr = np.load(out / rel)
                assert arr.shape == (config.N_SAMPLES,), arr.shape
                assert arr.dtype == np.float32
                assert np.all(np.isfinite(arr))
                assert np.max(np.abs(arr)) <= 1.0
                n_saved += 1
        assert n_saved == 40, n_saved
        print(f"PASS preprocess_dataset ({n_saved} clips, shape ({config.N_SAMPLES},))")

    print("\nALL MODULE 1 TESTS PASSED")


if __name__ == "__main__":
    main()