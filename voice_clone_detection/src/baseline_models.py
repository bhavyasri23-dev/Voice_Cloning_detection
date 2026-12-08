"""Trains Random Forest and SVM baselines on the 184-dim summary features."""
import json
import logging
from typing import Dict

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.data_utils import load_summary
from src.metrics import compute_metrics, plot_confusion_matrix, plot_roc

logger = logging.getLogger(__name__)


def build_candidates(seed: int = config.RANDOM_SEED) -> Dict[str, tuple]:
    """Return {name: (estimator, param_grid)}."""
    rf = RandomForestClassifier(random_state=seed, n_jobs=1)
    svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", random_state=seed)),
        ]
    )
    return {
        "random_forest": (
            rf,
            {
                "n_estimators": [200, 500],
                "max_depth": [None, 10, 20],
                "min_samples_leaf": [1, 2],
            },
        ),
        "svm_rbf": (
            svm,
            {
                "clf__C": [0.1, 1, 10, 100],
                "clf__gamma": ["scale", 0.001, 0.01],
            },
        ),
    }


def get_scores(model, X: np.ndarray) -> np.ndarray:
    """Score for the 'fake' class (higher = more likely fake)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate_model(model, X: np.ndarray, y: np.ndarray):
    scores = get_scores(model, X)
    y_pred = model.predict(X)
    return compute_metrics(y, y_pred, scores), scores


def train_and_evaluate(cv_folds: int = 5, seed: int = config.RANDOM_SEED) -> Dict:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_summary("train")
    X_val, y_val = load_summary("val")
    X_test, y_test = load_summary("test")
    logger.info("Loaded train=%s val=%s test=%s", X_train.shape, X_val.shape, X_test.shape)

    folds = int(min(cv_folds, np.bincount(y_train).min()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    results: Dict = {}
    test_curves = {}

    for name, (estimator, grid) in build_candidates(seed).items():
        logger.info("Training %s (%d-fold CV grid search on train only)...", name, folds)
        search = GridSearchCV(
            estimator, grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_

        model_path = config.MODELS_DIR / f"{name}.joblib"
        joblib.dump(model, model_path)

        val_metrics, _ = evaluate_model(model, X_val, y_val)
        test_metrics, test_scores = evaluate_model(model, X_test, y_test)
        test_curves[name] = (y_test, test_scores)

        plot_confusion_matrix(
            test_metrics["confusion_matrix"],
            f"{name} (test)",
            config.RESULTS_DIR / f"confusion_{name}_test.png",
        )

        results[name] = {
            "best_params": search.best_params_,
            "cv_roc_auc": float(search.best_score_),
            "val": val_metrics,
            "test": test_metrics,
            "model_path": str(model_path),
        }
        logger.info("%s: CV AUC=%.4f | val acc=%.4f | test acc=%.4f",
                    name, search.best_score_, val_metrics["accuracy"], test_metrics["accuracy"])

    plot_roc(test_curves, "ROC curves (test set)", config.RESULTS_DIR / "roc_baselines_test.png")

    out_path = config.RESULTS_DIR / "baseline_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Metrics saved to %s", out_path)
    return results


def print_results(results: Dict) -> None:
    print("\n=== Baseline results ===")
    header = f"{'model':<14}{'split':<6}{'acc':>7}{'prec':>7}{'recall':>8}{'f1':>7}{'auc':>7}{'eer':>7}"
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        for split in ("val", "test"):
            m = r[split]
            print(f"{name:<14}{split:<6}{m['accuracy']:>7.3f}{m['precision']:>7.3f}"
                  f"{m['recall']:>8.3f}{m['f1']:>7.3f}{m['roc_auc']:>7.3f}{m['eer']:>7.3f}")
        print(f"  best params: {r['best_params']} | CV AUC: {r['cv_roc_auc']:.3f}")
        print(f"  test confusion matrix [[TN, FP], [FN, TP]]: {r['test']['confusion_matrix']}")