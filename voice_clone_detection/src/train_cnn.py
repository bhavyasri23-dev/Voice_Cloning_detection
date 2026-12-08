"""Training loop (early stopping, best checkpoint), evaluation and plots for the CNN."""
import copy
import json
import logging
import random
from pathlib import Path
from typing import Dict, Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import config
from src.baseline_models import get_scores
from src.cnn_model import (
    LogMelDataset,
    VoiceCNN,
    count_parameters,
    load_logmel,
    load_logmel_normalized,
    needs_normalization,
)
from src.data_utils import load_summary
from src.metrics import compute_metrics, plot_confusion_matrix, plot_roc

logger = logging.getLogger(__name__)

CHECKPOINT_PATH = config.MODELS_DIR / "cnn_best.pt"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over the loader. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    ys, ss = [], []
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total_loss += loss.item() * len(yb)
            n += len(yb)
            ys.append(yb.detach().cpu().numpy())
            ss.append(torch.sigmoid(logits).detach().cpu().numpy())
    y = np.concatenate(ys).astype(int)
    s = np.concatenate(ss)
    acc = float(((s >= 0.5).astype(int) == y).mean())
    return total_loss / n, acc, y, s


def predict_scores(model, X: np.ndarray, device, batch_size: int = 32) -> np.ndarray:
    """Probability of 'fake' for every clip in X (N, F, T)."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).unsqueeze(1).to(device)
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def fit(
    model,
    train_ds,
    val_ds,
    device,
    epochs: int = 60,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 12,
    ckpt_path: Optional[Path] = None,
    meta: Optional[dict] = None,
) -> Dict:
    """Train with validation-loss early stopping. Leaves the BEST weights loaded in `model`."""
    model.to(device)
    drop_last = len(train_ds) % batch_size == 1  # BatchNorm cannot train on a batch of 1
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=drop_last)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}
    best_val, best_epoch, best_state, wait = float("inf"), 0, None, 0

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc, _, _ = run_epoch(model, val_loader, criterion, device)
        scheduler.step(va_loss)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        improved = va_loss < best_val - 1e-4
        if improved:
            best_val, best_epoch, wait = va_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            if ckpt_path is not None:
                Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"state_dict": best_state, "epoch": epoch, "val_loss": va_loss, "meta": meta or {}},
                    ckpt_path,
                )
        else:
            wait += 1

        logger.info(
            "epoch %3d/%d | train loss %.4f acc %.3f | val loss %.4f acc %.3f | lr %.1e%s",
            epoch, epochs, tr_loss, tr_acc, va_loss, va_acc,
            optimizer.param_groups[0]["lr"], "  <- best" if improved else "",
        )
        if wait >= patience:
            logger.info("Early stopping: no val-loss improvement for %d epochs", patience)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_loss"] = best_val
    history["epochs_run"] = len(history["train_loss"])
    return history


def plot_history(history: Dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].axvline(history["best_epoch"], color="gray", linestyle="--", linewidth=0.8, label="best epoch")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(epochs, history["train_acc"], label="train (augmented)")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train_and_evaluate(
    epochs: int = 60,
    batch_size: int = 16,
    lr: float = 1e-3,
    patience: int = 12,
    seed: int = config.RANDOM_SEED,
) -> Dict:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_raw, y_train = load_logmel("train")
    needs_norm = needs_normalization(X_train_raw)
    logger.info(
        "Stored log-mels %s -> %s",
        X_train_raw.shape,
        "NOT standardized, applying feature_stats.npz" if needs_norm else "already standardized, skipping",
    )
    X_train, y_train = load_logmel_normalized("train", needs_norm)
    X_val, y_val = load_logmel_normalized("val", needs_norm)
    X_test, y_test = load_logmel_normalized("test", needs_norm)
    del X_train_raw

    train_ds = LogMelDataset(X_train, y_train, augment=True, seed=seed)
    val_ds = LogMelDataset(X_val, y_val, augment=False)

    model = VoiceCNN()
    n_params = count_parameters(model)
    logger.info("Device: %s | trainable parameters: %d", device, n_params)

    meta = {"needs_normalization": bool(needs_norm), "n_mels": int(X_train.shape[1]),
            "n_frames": int(X_train.shape[2]), "seed": seed}
    history = fit(model, train_ds, val_ds, device, epochs=epochs, batch_size=batch_size,
                  lr=lr, patience=patience, ckpt_path=CHECKPOINT_PATH, meta=meta)
    logger.info("Best epoch: %d (val loss %.4f)", history["best_epoch"], history["best_val_loss"])
    plot_history(history, config.RESULTS_DIR / "cnn_training_curves.png")

    # evaluation with the best weights
    val_scores = predict_scores(model, X_val, device)
    test_scores = predict_scores(model, X_test, device)
    val_metrics = compute_metrics(y_val, (val_scores >= 0.5).astype(int), val_scores)
    test_metrics = compute_metrics(y_test, (test_scores >= 0.5).astype(int), test_scores)
    plot_confusion_matrix(test_metrics["confusion_matrix"], "CNN (test)",
                          config.RESULTS_DIR / "confusion_cnn_test.png")

    # ROC comparison with the baselines (same test ordering in both loaders)
    curves = {"cnn": (y_test, test_scores)}
    X_test_sum, y_test_sum = load_summary("test")
    assert np.array_equal(y_test_sum, y_test)
    for name in ("random_forest", "svm_rbf"):
        path = config.MODELS_DIR / f"{name}.joblib"
        if path.exists():
            curves[name] = (y_test, get_scores(joblib.load(path), X_test_sum))
    plot_roc(curves, "ROC curves (test set)", config.RESULTS_DIR / "roc_all_models_test.png")

    results = {
        "needs_normalization": bool(needs_norm),
        "n_params": n_params,
        "best_epoch": history["best_epoch"],
        "epochs_run": history["epochs_run"],
        "val": val_metrics,
        "test": test_metrics,
        "history": history,
        "checkpoint": str(CHECKPOINT_PATH),
    }
    with open(config.RESULTS_DIR / "cnn_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    return results


def print_results(results: Dict) -> None:
    print("\n=== CNN results ===")
    print(f"best epoch: {results['best_epoch']} of {results['epochs_run']} run "
          f"| parameters: {results['n_params']}")
    header = f"{'split':<6}{'acc':>7}{'prec':>7}{'recall':>8}{'f1':>7}{'auc':>7}{'eer':>7}"
    print(header)
    print("-" * len(header))
    for split in ("val", "test"):
        m = results[split]
        print(f"{split:<6}{m['accuracy']:>7.3f}{m['precision']:>7.3f}{m['recall']:>8.3f}"
              f"{m['f1']:>7.3f}{m['roc_auc']:>7.3f}{m['eer']:>7.3f}")
    print(f"test confusion matrix [[TN, FP], [FN, TP]]: {results['test']['confusion_matrix']}")