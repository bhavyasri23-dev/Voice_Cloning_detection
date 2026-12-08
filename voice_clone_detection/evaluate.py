"""Module 4A: final comparison of all models (+ ensemble) on the test set."""
import argparse
import json
import logging
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from src import config
from src.cnn_model import load_logmel_normalized
from src.data_utils import list_split_files, load_summary
from src.metrics import compute_eer, compute_metrics, plot_confusion_matrix, plot_roc
from src.model_hub import PLATT_PATH, RF_PATH, SVM_PATH, fit_platt, load_cnn, svm_probability
from src.train_cnn import predict_scores

logger = logging.getLogger(__name__)

MODELS = ["random_forest", "svm_rbf", "cnn", "ensemble"]
PAIRS = [("cnn", "svm_rbf"), ("ensemble", "svm_rbf"), ("ensemble", "cnn")]


def score_all(X_sum, X_mel, rf, svm, platt, net):
    s_svm = svm_probability(svm, platt, X_sum)
    s_cnn = predict_scores(net, X_mel, torch.device("cpu"))
    return {
        "random_forest": rf.predict_proba(X_sum)[:, 1],
        "svm_rbf": s_svm,
        "cnn": s_cnn,
        "ensemble": (s_svm + s_cnn) / 2.0,
    }


def eer_threshold(y, s) -> float:
    fpr, tpr, thr = roc_curve(y, s)
    diff = np.abs((1.0 - tpr) - fpr)
    diff[~np.isfinite(thr)] = np.inf
    return float(thr[int(np.argmin(diff))])


def metrics_at(y, s, thr: float) -> dict:
    m = compute_metrics(y, (s >= thr).astype(int), s)
    (tn, fp), (fn, tp) = m["confusion_matrix"]
    m["far"] = fn / (fn + tp) if (fn + tp) else 0.0   # fakes accepted as real
    m["frr"] = fp / (fp + tn) if (fp + tn) else 0.0   # real voices rejected as fake
    m["threshold"] = float(thr)
    return m


def bootstrap(y, scores, n_boot: int, seed: int):
    """Stratified bootstrap over test clips. Returns CIs and paired AUC differences."""
    rng = np.random.default_rng(seed)
    idx0, idx1 = np.where(y == 0)[0], np.where(y == 1)[0]
    boot = {n: {"auc": [], "acc": [], "eer": []} for n in scores}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(idx0, len(idx0)), rng.choice(idx1, len(idx1))])
        yb = y[idx]
        for name, s in scores.items():
            sb = s[idx]
            boot[name]["auc"].append(roc_auc_score(yb, sb))
            boot[name]["acc"].append(float(((sb >= 0.5).astype(int) == yb).mean()))
            boot[name]["eer"].append(compute_eer(yb, sb))

    ci = {}
    for name, d in boot.items():
        ci[name] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in d.items()}
    diffs = {}
    for a, b in PAIRS:
        d = np.array(boot[a]["auc"]) - np.array(boot[b]["auc"])
        lo, hi = np.percentile(d, [2.5, 97.5])
        diffs[f"{a}_minus_{b}"] = {"mean": float(d.mean()), "ci95": [float(lo), float(hi)],
                                   "ci_includes_zero": bool(lo <= 0.0 <= hi)}
    return ci, diffs


def plot_tradeoff(y, scores, path) -> None:
    grid = np.linspace(0, 1, 101)
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
    for ax, name in zip(axes.ravel(), MODELS):
        s = scores[name]
        far = [((s < t) & (y == 1)).sum() / (y == 1).sum() for t in grid]
        frr = [((s >= t) & (y == 0)).sum() / (y == 0).sum() for t in grid]
        ax.plot(grid, far, label="FAR (fake accepted as real)")
        ax.plot(grid, frr, label="FRR (real rejected as fake)")
        ax.set_title(name)
        ax.set_xlabel("threshold on P(fake)")
        ax.set_ylabel("rate")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 4A: final evaluation")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(config.LOGS_DIR / "module4_evaluate.log", encoding="utf-8")],
    )

    rf, svm = joblib.load(RF_PATH), joblib.load(SVM_PATH)
    net, meta = load_cnn()
    X_val, y_val = load_summary("val")
    X_test, y_test = load_summary("test")
    M_val, yv2 = load_logmel_normalized("val", meta["needs_normalization"])
    M_test, yt2 = load_logmel_normalized("test", meta["needs_normalization"])
    assert np.array_equal(y_val, yv2) and np.array_equal(y_test, yt2), "summary / log-mel ordering mismatch"

    platt = fit_platt(svm, X_val, y_val)
    joblib.dump(platt, PLATT_PATH)
    logger.info("SVM Platt calibrator fitted on the validation split and saved to %s", PLATT_PATH)

    val_scores = score_all(X_val, M_val, rf, svm, platt, net)
    test_scores = score_all(X_test, M_test, rf, svm, platt, net)

    results = {"n_test": int(len(y_test)), "models": {}}
    for name in MODELS:
        thr_val = eer_threshold(y_val, val_scores[name])
        results["models"][name] = {
            "at_0.5": metrics_at(y_test, test_scores[name], 0.5),
            "at_val_eer_threshold": metrics_at(y_test, test_scores[name], thr_val),
        }

    ci, diffs = bootstrap(y_test, test_scores, args.n_boot, args.seed)
    for name in MODELS:
        results["models"][name]["bootstrap_ci95"] = ci[name]
    results["paired_auc_differences"] = diffs

    # ----- outputs
    plot_roc({n: (y_test, test_scores[n]) for n in MODELS}, "ROC curves (test set)",
             config.RESULTS_DIR / "roc_final_test.png")
    plot_tradeoff(y_test, test_scores, config.RESULTS_DIR / "threshold_tradeoff.png")
    plot_confusion_matrix(results["models"]["ensemble"]["at_0.5"]["confusion_matrix"],
                          "Ensemble (test)", config.RESULTS_DIR / "confusion_ensemble_test.png")

    clips = [p.stem for p in list_split_files("test")[0]]
    df = pd.DataFrame({"clip": clips, "label": y_test, **{n: test_scores[n] for n in MODELS}})
    df.to_csv(config.RESULTS_DIR / "test_scores.csv", index=False)
    with open(config.RESULTS_DIR / "final_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    # ----- console report
    n = len(y_test)
    print(f"\n=== Final comparison on the test set ({n} clips, 95% bootstrap CIs, {args.n_boot} resamples) ===")
    print(f"{'model':<14}{'AUC':>7}{'  AUC 95% CI':<18}{'acc@0.5':>9}{'  acc 95% CI':<18}{'EER':>7}{'  EER 95% CI':<16}")
    for name in MODELS:
        m, c = results["models"][name]["at_0.5"], ci[name]
        print(f"{name:<14}{m['roc_auc']:>7.3f}  [{c['auc'][0]:.3f}, {c['auc'][1]:.3f}]  "
              f"{m['accuracy']:>7.3f}  [{c['acc'][0]:.3f}, {c['acc'][1]:.3f}]  "
              f"{m['eer']:>6.3f}  [{c['eer'][0]:.3f}, {c['eer'][1]:.3f}]")

    print("\n=== Operating point: threshold set at each model's validation EER ===")
    print(f"{'model':<14}{'threshold':>10}{'test acc':>10}{'FAR':>8}{'FRR':>8}")
    for name in MODELS:
        m = results["models"][name]["at_val_eer_threshold"]
        print(f"{name:<14}{m['threshold']:>10.3f}{m['accuracy']:>10.3f}{m['far']:>8.3f}{m['frr']:>8.3f}")

    print("\n=== Paired AUC differences (bootstrap) ===")
    for k, d in diffs.items():
        verdict = "NOT distinguishable" if d["ci_includes_zero"] else "significant difference"
        print(f"{k:<28} mean {d['mean']:+.3f}  95% CI [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]  -> {verdict}")

    print(f"\nPlots + tables saved in {config.RESULTS_DIR}")
    print("Module 4A complete.")


if __name__ == "__main__":
    main()