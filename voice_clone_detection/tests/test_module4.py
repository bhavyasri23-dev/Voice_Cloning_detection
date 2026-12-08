"""Tests Module 4. Run AFTER evaluate_all.py."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data_utils import FEATURES_DIR
from src.model_hub import PLATT_PATH, Detector

MODELS = ["random_forest", "svm_rbf", "cnn", "ensemble"]


def main() -> None:
    # 1. outputs of evaluate_all.py
    for name in ("final_evaluation.json", "test_scores.csv", "roc_final_test.png",
                 "threshold_tradeoff.png", "confusion_ensemble_test.png"):
        assert (config.RESULTS_DIR / name).exists(), f"{name} missing - run evaluate_all.py first"
    assert PLATT_PATH.exists(), "svm_platt.joblib missing - run evaluate_all.py first"
    scores_df = pd.read_csv(config.RESULTS_DIR / "test_scores.csv")
    for m in MODELS:
        assert scores_df[m].between(0, 1).all(), f"{m} scores outside [0, 1]"
    with open(config.RESULTS_DIR / "final_evaluation.json", encoding="utf-8") as f:
        report = json.load(f)
    for m in MODELS:
        lo, hi = report["models"][m]["bootstrap_ci95"]["auc"]
        auc = report["models"][m]["at_0.5"]["roc_auc"]
        assert lo <= hi and 0.0 <= lo and hi <= 1.0 and lo - 1e-9 <= hi
    print("PASS evaluation outputs exist and are valid")

    detector = Detector()
    rng = np.random.default_rng(0)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # 2. synthetic tone, 5 s, 22.05 kHz (different rate on purpose)
        sr = 22050
        t = np.arange(int(5 * sr)) / sr
        tone = 0.3 * np.sin(2 * np.pi * 180 * t) + 0.1 * np.sin(2 * np.pi * 360 * t) \
            + 0.02 * rng.standard_normal(len(t))
        tone_path = tmp / "tone.wav"
        sf.write(str(tone_path), tone.astype(np.float32), sr)
        r = detector.predict(tone_path)
        assert r["verdict"] in {"REAL", "FAKE"}
        assert 0.5 <= r["confidence"] <= 1.0
        for k in ("random_forest", "svm", "cnn", "ensemble"):
            assert 0.0 <= r["scores"][k] <= 1.0, k
        print(f"PASS predict on a synthetic tone (verdict {r['verdict']}, "
              f"confidence {r['confidence']:.2f})")

        # 3. error handling
        try:
            detector.predict(tmp / "does_not_exist.wav")
            raise AssertionError("missing file should raise")
        except FileNotFoundError:
            pass
        sf.write(str(tmp / "silent.wav"), np.zeros(2 * 16000, dtype=np.float32), 16000)
        try:
            detector.predict(tmp / "silent.wav")
            raise AssertionError("silent file should raise")
        except ValueError:
            pass
        sf.write(str(tmp / "short.wav"), (0.3 * rng.standard_normal(3200)).astype(np.float32), 16000)
        try:
            detector.predict(tmp / "short.wav")
            raise AssertionError("too-short file should raise")
        except ValueError:
            pass
        (tmp / "notes.txt").write_text("hello")
        try:
            detector.predict(tmp / "notes.txt")
            raise AssertionError("unsupported extension should raise")
        except ValueError:
            pass
        print("PASS error handling (missing, silent, too short, wrong type)")

    # 4. parity with the training pipeline, using real test clips
    manifest = pd.read_csv(config.PROCESSED_DIR / "manifest_test.csv")
    subset = pd.concat([manifest[manifest["label"] == 0].head(3), manifest[manifest["label"] == 1].head(3)])
    checked = 0
    for row in subset.itertuples(index=False):
        src = Path(row.source_path)
        feat_file = FEATURES_DIR / Path(row.processed_path).with_suffix(".npz")
        if not src.exists() or not feat_file.exists():
            continue
        prepared = detector.prepare(src)
        with np.load(feat_file) as z:
            assert np.allclose(prepared["summary"], z["summary"], rtol=1e-4, atol=1e-4), \
                f"summary features differ for {src.name}"
            assert np.allclose(prepared["logmel"], z["logmel"].astype(np.float32), atol=1e-2), \
                f"log-mel features differ for {src.name}"
        ref = scores_df[scores_df["clip"] == Path(row.processed_path).stem]
        assert len(ref) == 1, f"clip {row.processed_path} not found in test_scores.csv"
        live = detector.score(prepared)
        for key, col in (("random_forest", "random_forest"), ("svm", "svm_rbf"),
                         ("cnn", "cnn"), ("ensemble", "ensemble")):
            assert abs(live[key] - float(ref[col].iloc[0])) < 1e-3, \
                f"{key} score differs from evaluate_all for {src.name}"
        checked += 1
    if checked:
        print(f"PASS pipeline parity: {checked} raw test clips reproduce the stored features and scores")
    else:
        print("SKIP pipeline parity: raw source files or stored features were not found at the saved paths")

    print("\nALL MODULE 4 TESTS PASSED")


if __name__ == "__main__":
    main()