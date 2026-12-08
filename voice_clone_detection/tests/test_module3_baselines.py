"""Tests Module 3A. Run AFTER run_module3_baselines.py."""
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.baseline_models import build_candidates, evaluate_model, get_scores
from src.data_utils import FEATURES_DIR, load_summary
from src.metrics import compute_eer, compute_metrics


def main() -> None:
    # 1. EER / metrics maths
    y = np.array([0, 0, 0, 1, 1, 1])
    assert compute_eer(y, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])) == 0.0
    assert compute_eer(y, np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])) == 1.0
    m = compute_metrics(y, y, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]))
    assert m["accuracy"] == 1.0 and m["roc_auc"] == 1.0 and m["confusion_matrix"] == [[3, 0], [0, 3]]
    print("PASS metrics / EER maths")

    # 2. Loader vs. Module 2 summary files
    for split in ("train", "val", "test"):
        X, labels = load_summary(split)
        assert X.shape[1] == 184 and X.shape[0] == len(labels)
        assert set(labels.tolist()) == {0, 1}, f"{split} is missing a class"
        ref_path = FEATURES_DIR / f"summary_{split}.npz"
        if ref_path.exists():
            with np.load(ref_path) as ref:
                assert ref["X"].shape == X.shape, (split, ref["X"].shape, X.shape)
                assert np.bincount(ref["y"]).tolist() == np.bincount(labels).tolist()
                assert np.allclose(ref["X"].sum(axis=0), X.sum(axis=0), atol=1e-2), \
                    f"{split}: features differ from summary_{split}.npz"
    print("PASS data loader (shapes, classes, matches Module 2 summary files)")

    # 3. Model pipeline on synthetic separable data
    rng = np.random.default_rng(0)
    y_syn = np.repeat([0, 1], 150)
    X_syn = rng.normal(size=(300, 20)).astype(np.float32)
    X_syn[y_syn == 1] += 1.5
    order = rng.permutation(300)
    X_syn, y_syn = X_syn[order], y_syn[order]
    for name, (est, _) in build_candidates().items():
        est.fit(X_syn[:200], y_syn[:200])
        scores = get_scores(est, X_syn[200:])
        metrics, _ = evaluate_model(est, X_syn[200:], y_syn[200:])
        assert scores.shape == (100,)
        assert metrics["roc_auc"] > 0.95, (name, metrics["roc_auc"])
    print("PASS model pipelines learn a separable synthetic problem")

    # 4. Saved models and outputs from the real run
    X_val, y_val = load_summary("val")
    for name in ("random_forest", "svm_rbf"):
        path = config.MODELS_DIR / f"{name}.joblib"
        assert path.exists(), f"{path} missing - run run_module3_baselines.py first"
        model = joblib.load(path)
        pred = model.predict(X_val)
        assert pred.shape == y_val.shape and set(np.unique(pred)) <= {0, 1}
        assert (config.RESULTS_DIR / f"confusion_{name}_test.png").exists()
    assert (config.RESULTS_DIR / "baseline_metrics.json").exists()
    assert (config.RESULTS_DIR / "roc_baselines_test.png").exists()
    print("PASS saved models reload and predict; metrics + plots exist")

    print("\nALL MODULE 3A TESTS PASSED")


if __name__ == "__main__":
    main()