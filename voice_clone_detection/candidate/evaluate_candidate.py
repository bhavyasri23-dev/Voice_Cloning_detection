"""Re-score the held-out split with trained candidate artifacts only."""
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from train_candidate import (OUT, ROOT, SmallCNN, logits, metrics, metrics_from_predictions,
                             read_splits, select_threshold, conformal_q)


def main():
    report_path = OUT / "report.json"
    if not report_path.exists():
        raise FileNotFoundError("Run candidate/train_candidate.py first")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    data = read_splits()
    svm = joblib.load(OUT / "svm.joblib")
    svm_cal = joblib.load(OUT / "svm_calibrator.joblib")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = data["test"]
    val = data["val"]
    raw = {"svm": svm_cal.predict_proba(
        svm.decision_function(test["summary"]).reshape(-1, 1))[:, 1]}
    val_scores = {"svm": svm_cal.predict_proba(
        svm.decision_function(val["summary"]).reshape(-1, 1))[:, 1]}
    for name in ("cnn_augmented", "cnn_no_augmentation"):
        ckpt = torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=False)
        model = SmallCNN(); model.load_state_dict(ckpt["state_dict"]); model.to(device).eval()
        z = logits(model, test["mels"], device)
        zv = logits(model, val["mels"], device)
        cal = joblib.load(OUT / f"{name}_calibrator.joblib")
        raw[name] = cal.predict_proba(z.reshape(-1, 1))[:, 1]
        val_scores[name] = cal.predict_proba(zv.reshape(-1, 1))[:, 1]
    raw["ensemble_augmented"] = (raw["svm"] + raw["cnn_augmented"]) / 2
    raw["ensemble_no_augmentation"] = (raw["svm"] + raw["cnn_no_augmentation"]) / 2
    val_scores["ensemble_augmented"] = (val_scores["svm"] + val_scores["cnn_augmented"]) / 2
    val_scores["ensemble_no_augmentation"] = (val_scores["svm"] + val_scores["cnn_no_augmentation"]) / 2
    output, y = {}, test["y"]
    for name, p in raw.items():
        pv = val_scores[name]
        q = conformal_q(pv, val["y"])
        threshold = select_threshold(val["y"], pv)
        pred = []
        for score in p:
            accepted = [c for c in (0, 1)
                        if (score if c == 0 else 1-score) <= q[str(c)]]
            pred.append(accepted[0] if len(accepted) == 1 else -1)
        output[name] = {
            "metrics_at_0_5": metrics(y, p),
            "metrics_at_validation_threshold": metrics(y, p, threshold),
            "validation_threshold": threshold,
            "uncertainty_alpha": .1,
            "uncertainty_n": int(np.sum(np.asarray(pred) < 0)),
            "uncertainty_coverage": float(np.mean(np.asarray(pred) >= 0)),
            "uncertainty_resolved_metrics": metrics_from_predictions(y, pred, p),
        }
    (OUT / "reevaluation.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    # Replace test portions in the training report with this independently
    # reproducible evaluation, keeping all validation choices fixed.
    report["held_out_test"] = output
    reference_path = ROOT / "results" / "final_evaluation.json"
    if reference_path.exists():
        original = json.loads(reference_path.read_text(encoding="utf-8"))
        report["original_project_reference_same_saved_test_split"] = {
            "warning": "Historical metrics are from the same small split but are not evidence of external generalization.",
            "n_test": original.get("n_test"),
            "models_at_0_5": {name: original["models"][name]["at_0.5"]
                               for name in ("svm_rbf", "cnn", "ensemble")}}
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
