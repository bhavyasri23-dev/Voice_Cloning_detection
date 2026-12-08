"""Tests Module 3B. Run AFTER run_module3_cnn.py."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.cnn_model import (
    LogMelDataset,
    VoiceCNN,
    augment_spec,
    count_parameters,
    load_logmel_normalized,
    needs_normalization,
)
from src.metrics import compute_metrics
from src.train_cnn import CHECKPOINT_PATH, fit, predict_scores, set_seed


def main() -> None:
    # 1. model shape
    model = VoiceCNN()
    out = model(torch.zeros(2, 1, 128, 401))
    assert out.shape == (2,), out.shape
    print(f"PASS model forward shape ({count_parameters(model)} parameters)")

    # 2. augmentation
    rng = np.random.default_rng(0)
    x = rng.normal(size=(128, 401)).astype(np.float32)
    x_copy = x.copy()
    aug = augment_spec(x, rng)
    assert aug.shape == x.shape and aug.dtype == np.float32
    assert np.all(np.isfinite(aug)) and not np.allclose(aug, x)
    assert np.array_equal(x, x_copy), "augmentation must not modify its input"
    print("PASS augmentation (shape, finite, input untouched)")

    # 3. normalization detection
    raw = rng.normal(loc=-30.0, scale=12.0, size=(10, 128, 50)).astype(np.float32)
    std_feats = rng.normal(size=(10, 128, 5000)).astype(np.float32)
    assert needs_normalization(raw) is True
    assert needs_normalization(std_feats) is False
    print("PASS normalization detection")

    # 4. training loop learns a synthetic separable problem
    set_seed(0)
    n_each, F, T = 80, 64, 100
    y_syn = np.repeat([0, 1], n_each)
    X_syn = rng.normal(size=(2 * n_each, F, T)).astype(np.float32)
    X_syn[y_syn == 1, F // 2:, :] += 1.0
    order = rng.permutation(2 * n_each)
    X_syn, y_syn = X_syn[order], y_syn[order]
    train_ds = LogMelDataset(X_syn[:120], y_syn[:120], augment=True, seed=0)
    val_ds = LogMelDataset(X_syn[120:], y_syn[120:], augment=False)
    small = VoiceCNN(channels=(8, 16, 32, 32))
    hist = fit(small, train_ds, val_ds, torch.device("cpu"), epochs=12, batch_size=16, patience=12)
    scores = predict_scores(small, X_syn[120:], torch.device("cpu"))
    m = compute_metrics(y_syn[120:], (scores >= 0.5).astype(int), scores)
    assert m["roc_auc"] > 0.9, m
    assert hist["val_loss"][hist["best_epoch"] - 1] <= hist["val_loss"][0] + 1e-9
    print(f"PASS training loop learns synthetic data (val AUC {m['roc_auc']:.3f})")

    # 5. saved checkpoint reproduces the reported metrics
    assert CHECKPOINT_PATH.exists(), "cnn_best.pt missing - run run_module3_cnn.py first"
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    net = VoiceCNN()
    net.load_state_dict(ckpt["state_dict"])
    needs_norm = ckpt["meta"]["needs_normalization"]
    X_test, y_test = load_logmel_normalized("test", needs_norm)
    scores = predict_scores(net, X_test, torch.device("cpu"))
    assert scores.shape == y_test.shape and np.all((scores >= 0) & (scores <= 1))
    metrics = compute_metrics(y_test, (scores >= 0.5).astype(int), scores)

    with open(config.RESULTS_DIR / "cnn_metrics.json", encoding="utf-8") as f:
        reported = json.load(f)
    assert abs(metrics["accuracy"] - reported["test"]["accuracy"]) < 1e-9
    assert abs(metrics["roc_auc"] - reported["test"]["roc_auc"]) < 1e-4
    print(f"PASS checkpoint reloads and reproduces test metrics (acc {metrics['accuracy']:.3f})")

    # 6. output files
    for name in ("cnn_training_curves.png", "confusion_cnn_test.png",
                 "roc_all_models_test.png", "cnn_metrics.json"):
        assert (config.RESULTS_DIR / name).exists(), f"{name} missing"
    print("PASS result files exist")

    print("\nALL MODULE 3B TESTS PASSED")


if __name__ == "__main__":
    main()