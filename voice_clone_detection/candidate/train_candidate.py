"""Train isolated SVM/CNN/ensemble candidates using existing split assignments."""
from __future__ import annotations

import json
import random
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import butter, sosfilt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "artifacts"
SR, CLIP_SECONDS, N_MELS, N_FFT, HOP = 16000, 3.0, 64, 512, 160
N_SAMPLES = int(SR * CLIP_SECONDS)
SEED = 417


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def get_rows(split):
    """Resolve split filenames locally; metadata CSVs contain stale absolute paths."""
    csv = ROOT / "data" / "metadata" / f"{split}.csv"
    df = pd.read_csv(csv)
    rows = []
    for row in df.itertuples(index=False):
        label_name = str(row.label_name)
        path = ROOT / "data" / "raw" / "small_dataset" / label_name / str(row.filename)
        if not path.is_file():
            raise FileNotFoundError(f"Cannot resolve {split} clip {path}")
        rows.append({"path": path, "filename": str(row.filename),
                     "label": int(row.label), "label_name": label_name})
    result = pd.DataFrame(rows)
    if set(result.label.unique()) != {0, 1}:
        raise ValueError(f"{split} must contain both labels")
    return result


def crop_or_pad(wave, rng=None, random_crop=False):
    if len(wave) >= N_SAMPLES:
        start = (rng.integers(0, len(wave) - N_SAMPLES + 1)
                 if random_crop and rng is not None else (len(wave) - N_SAMPLES) // 2)
        return wave[start:start + N_SAMPLES].astype(np.float32, copy=True)
    # Zero padding avoids repeating a short utterance into an artificial loop.
    return np.pad(wave, (0, N_SAMPLES - len(wave))).astype(np.float32)


def load_wave(path):
    wave, _ = librosa.load(str(path), sr=SR, mono=True)
    wave, _ = librosa.effects.trim(wave, top_db=35)
    if len(wave) < int(.5 * SR) or not np.isfinite(wave).all():
        raise ValueError(f"unusable audio: {path}")
    return wave.astype(np.float32)


def mel(wave):
    spec = librosa.feature.melspectrogram(y=wave, sr=SR, n_fft=N_FFT,
        hop_length=HOP, win_length=400, n_mels=N_MELS, fmin=40, fmax=7600,
        power=2.0)
    # Per-clip reference removes simple gain as a shortcut; absolute gain is
    # independently randomized during training.
    db = librosa.power_to_db(spec, ref=np.max, top_db=80)
    return db.astype(np.float32)


def summary_features(wave):
    m = mel(wave)
    mfcc = librosa.feature.mfcc(S=m, n_mfcc=24)
    delta = librosa.feature.delta(mfcc)
    mat = np.vstack([mfcc, delta])
    centroid = librosa.feature.spectral_centroid(y=wave, sr=SR, n_fft=N_FFT, hop_length=HOP)
    flatness = librosa.feature.spectral_flatness(y=wave, n_fft=N_FFT, hop_length=HOP)
    zcr = librosa.feature.zero_crossing_rate(wave, frame_length=N_FFT, hop_length=HOP)
    extras = np.vstack([centroid / SR, flatness, zcr])
    mat = np.vstack([mat, extras])
    return np.concatenate([mat.mean(axis=1), mat.std(axis=1)]).astype(np.float32)


def read_splits():
    data = {}
    for split in ("train", "val", "test"):
        df = get_rows(split)
        waves, summaries = [], []
        for row in df.itertuples(index=False):
            w = crop_or_pad(load_wave(row.path))
            waves.append(w)
            summaries.append(summary_features(w))
        data[split] = {"df": df, "waves": waves,
                       "summary": np.stack(summaries),
                       "y": df.label.to_numpy(dtype=np.int64),
                       "mels": np.stack([mel(w) for w in waves])}
    # Overlap is an error even if metadata were accidentally duplicated.
    names = {s: set(d["df"].filename) for s, d in data.items()}
    if any(names[a] & names[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("A clip occurs in more than one split")
    return data


def augment_wave(wave, rng):
    x = wave.copy()
    # Gain variation, then sensor-like noise at a randomized SNR.
    x *= float(10 ** rng.uniform(-9, 6) / 10)
    if rng.random() < .8:
        rms = np.sqrt(np.mean(x * x) + 1e-10)
        snr_db = rng.uniform(15, 38)
        noise = rng.normal(size=x.shape).astype(np.float32)
        noise *= rms / (10 ** (snr_db / 20) * (np.sqrt(np.mean(noise * noise)) + 1e-8))
        x += noise
    # Random microphone/telephony bandwidth; filtering is zero-phase-free and
    # intentionally mild so it does not erase all class-specific cues.
    if rng.random() < .55:
        cutoff = float(rng.uniform(3200, 7200))
        x = sosfilt(butter(4, cutoff, fs=SR, btype="lowpass", output="sos"), x).astype(np.float32)
    if rng.random() < .25:
        cutoff = float(rng.uniform(70, 280))
        x = sosfilt(butter(3, cutoff, fs=SR, btype="highpass", output="sos"), x).astype(np.float32)
    # Simulate narrow-band capture followed by resampling back to 16 kHz.
    if rng.random() < .2:
        rate = int(rng.choice([8000, 11025, 12000]))
        x = librosa.resample(librosa.resample(x, orig_sr=SR, target_sr=rate),
                             orig_sr=rate, target_sr=SR)
    # Short room impulse response, with direct sound dominant.
    if rng.random() < .2:
        length = int(rng.uniform(.025, .09) * SR)
        ir = np.zeros(length, dtype=np.float32)
        ir[0] = 1.0
        delays = rng.integers(80, length, size=4)
        ir[delays] += rng.uniform(.03, .16, size=4)
        x = np.convolve(x, ir, mode="full")[:len(x)].astype(np.float32)
    x = np.nan_to_num(x)
    peak = float(np.max(np.abs(x)))
    if peak > 1:
        x /= peak
    return x


class WaveDataset(Dataset):
    def __init__(self, waves, labels, augment=False):
        self.waves, self.labels, self.augment = waves, labels, augment
        self.rng = np.random.default_rng(SEED + (1 if augment else 0))
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        w = self.waves[idx]
        if self.augment:
            w = augment_wave(w, self.rng)
        return torch.from_numpy(mel(w)[None]), torch.tensor(float(self.labels[idx]))


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        blocks, ci = [], 1
        for co in (16, 32, 48):
            blocks += [nn.Conv2d(ci, co, 3, padding=1, bias=False),
                       nn.BatchNorm2d(co), nn.GELU(), nn.MaxPool2d(2)]
            ci = co
        self.body = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(.35), nn.Linear(ci, 1))
    def forward(self, x): return self.head(self.body(x)).squeeze(1)


def logits(model, mels, device):
    model.eval(); out = []
    with torch.no_grad():
        for start in range(0, len(mels), 16):
            x = torch.from_numpy(mels[start:start+16, None]).to(device)
            out.extend(model(x).cpu().numpy().tolist())
    return np.asarray(out)


def calibrate(raw, y):
    return LogisticRegression(C=.5, solver="lbfgs", max_iter=1000).fit(
        np.asarray(raw).reshape(-1, 1), y)


def metrics(y, p, threshold=.5):
    pred = (p >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {"n": int(len(y)), "threshold": float(threshold),
        "confusion_matrix_rows_true_real_fake_columns_predicted_real_fake": cm.tolist(),
        "true_real": {"n": int(tn+fp), "correct_real": int(tn), "false_fake": int(fp),
            "false_positive_rate": float(fp/(tn+fp)) if tn+fp else 0.0,
            "precision_real": float(tn/(tn+fn)) if tn+fn else 0.0,
            "recall_real": float(tn/(tn+fp)) if tn+fp else 0.0,
            "f1_real": float(2*tn/(2*tn+fp+fn)) if 2*tn+fp+fn else 0.0},
        "true_fake": {"n": int(fn+tp), "correct_fake": int(tp), "false_real": int(fn),
            "false_negative_rate": float(fn/(fn+tp)) if fn+tp else 0.0,
            "precision_fake": float(tp/(tp+fp)) if tp+fp else 0.0,
            "recall_fake": float(tp/(fn+tp)) if fn+tp else 0.0,
            "f1_fake": float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.0},
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p))}


def metrics_from_predictions(y, pred, p):
    """Metrics for selective conformal labels, where -1 denotes UNCERTAIN."""
    y, pred, p = np.asarray(y), np.asarray(pred), np.asarray(p)
    keep = pred >= 0
    if not keep.any():
        return {"n_resolved": 0, "coverage": 0.0, "metrics": None}
    resolved = pred[keep]
    yt = y[keep]
    cm = confusion_matrix(yt, resolved, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {"n_resolved": int(keep.sum()), "coverage": float(keep.mean()),
        "confusion_matrix_rows_true_real_fake_columns_predicted_real_fake": cm.tolist(),
        "accuracy": float(accuracy_score(yt, resolved)),
        "macro_f1": float(f1_score(yt, resolved, average="macro", zero_division=0)),
        "true_real": {"n": int(tn+fp), "false_fake": int(fp),
            "false_positive_rate": float(fp/(tn+fp)) if tn+fp else 0.0,
            "precision": float(tn/(tn+fn)) if tn+fn else 0.0,
            "recall": float(tn/(tn+fp)) if tn+fp else 0.0,
            "f1": float(2*tn/(2*tn+fp+fn)) if 2*tn+fp+fn else 0.0},
        "true_fake": {"n": int(fn+tp), "false_real": int(fn),
            "false_negative_rate": float(fn/(fn+tp)) if fn+tp else 0.0,
            "precision": float(tp/(tp+fp)) if tp+fp else 0.0,
            "recall": float(tp/(fn+tp)) if fn+tp else 0.0,
            "f1": float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.0}}


def select_threshold(y, p):
    # Validation-only operating point: best balanced accuracy among thresholds
    # with <= 20% genuine-to-fake errors. No test feedback is used.
    options = np.unique(np.r_[0.0, p, 1.0])
    feasible = []
    for t in options:
        m = metrics(y, p, float(t))
        if m["true_real"]["false_positive_rate"] <= .20:
            feasible.append((.5*(m["true_real"]["recall_real"] + m["true_fake"]["recall_fake"]), t))
    return float(max(feasible, key=lambda z: (z[0], -z[1]))[1])


def conformal_q(p, y, alpha=.1):
    # Class-conditional split-conformal nonconformity quantiles from validation.
    qs = {}
    for label in (0, 1):
        scores = 1 - (1-p if label == 0 else p)[y == label]
        k = min(len(scores), int(np.ceil((len(scores)+1)*(1-alpha))))
        qs[str(label)] = float(np.sort(scores)[k-1])
    return qs


def save_json(obj, path):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def train_cnn(data, device, augment):
    model = SmallCNN().to(device)
    train_dl = DataLoader(WaveDataset(data["train"]["waves"], data["train"]["y"], augment),
                          batch_size=16, shuffle=True)
    val_dl = DataLoader(WaveDataset(data["val"]["waves"], data["val"]["y"], False),
                        batch_size=16, shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=.5)
    lossfn = nn.BCEWithLogitsLoss(); best, patience, best_state, history = float("inf"), 0, None, []
    for epoch in range(1, 31):
        model.train(); train_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); loss = lossfn(model(xb), yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0); opt.step()
            train_loss += float(loss.detach()) * len(yb)
        model.eval(); val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_dl:
                val_loss += float(lossfn(model(xb.to(device)), yb.to(device))) * len(yb)
        val_loss /= len(data["val"]["y"]); sched.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss/len(data["train"]["y"]),
                        "val_loss": val_loss})
        if val_loss < best - 1e-4:
            best, patience = val_loss, 0
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            patience += 1
        if patience >= 7: break
    model.load_state_dict(best_state); model.to(device)
    return model, history, best


def main():
    seed_everything(); OUT.mkdir(parents=True, exist_ok=True)
    data = read_splits()
    summary = {s: {"total": len(d["y"]), "real": int((d["y"] == 0).sum()),
                   "fake": int((d["y"] == 1).sum())} for s,d in data.items()}
    # SVM hyperparameter search is strictly training-only.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    svm = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")),
        {"svc__C": [.1, 1, 10], "svc__gamma": ["scale", .001, .01]},
        scoring="roc_auc", cv=cv, refit=True, n_jobs=-1)
    svm.fit(data["train"]["summary"], data["train"]["y"])
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn_models, cnn_histories = {}, {}
    for name, augment in (("cnn_augmented", True), ("cnn_no_augmentation", False)):
        model, history, best_loss = train_cnn(data, device, augment)
        cnn_models[name] = model
        cnn_histories[name] = {"epochs": history, "best_val_loss": best_loss}
        torch.save({"state_dict": model.state_dict(), "seed": SEED,
                    "best_val_loss": best_loss, "epochs": len(history),
                    "augmentation": augment}, OUT / f"{name}.pt")
    raw_scores = {}
    for name, model_scores in (
        ("svm", {s: svm.decision_function(data[s]["summary"]) for s in data}),
    ):
        cal = calibrate(model_scores["val"], data["val"]["y"])
        raw_scores[name] = {s: cal.predict_proba(np.asarray(v).reshape(-1,1))[:,1]
                            for s,v in model_scores.items()}
        import joblib
        joblib.dump(cal, OUT / f"{name}_calibrator.joblib")
    for name, model in cnn_models.items():
        scores = {s: logits(model, data[s]["mels"], device) for s in data}
        cal = calibrate(scores["val"], data["val"]["y"])
        raw_scores[name] = {s: cal.predict_proba(np.asarray(v).reshape(-1,1))[:,1]
                            for s,v in scores.items()}
        import joblib
        joblib.dump(cal, OUT / f"{name}_calibrator.joblib")
    raw_scores["ensemble"] = {s: (raw_scores["svm"][s] + raw_scores["cnn_augmented"][s])/2 for s in data}
    import joblib
    joblib.dump(svm.best_estimator_, OUT / "svm.joblib")
    thresholds, qs, reports = {}, {}, {"split_counts": summary, "training_cv_auc": float(svm.best_score_),
        "svm_best_params": svm.best_params_, "cnn_histories": cnn_histories,
        "validation_selection": {}, "held_out_test": {},
        "external_evaluation": {"available": False, "reason": "No separately identified external recordings were found in the workspace."}}
    for name in raw_scores:
        yv, pv = data["val"]["y"], raw_scores[name]["val"]
        thresholds[name] = select_threshold(yv, pv)
        qs[name] = conformal_q(pv, yv)
        reports["validation_selection"][name] = {
            "metrics_at_0_5": metrics(yv, pv),
            "metrics_at_validation_threshold": metrics(yv, pv, thresholds[name]),
            "threshold": thresholds[name], "conformal_quantiles_alpha_0_1": qs[name]}
        yt, pt = data["test"]["y"], raw_scores[name]["test"]
        base = metrics(yt, pt)
        operating = metrics(yt, pt, thresholds[name])
        sets = []
        for score in pt:
            labels = [label for label in (0,1)
                      if (score if label == 0 else 1-score) <= qs[name][str(label)]]
            sets.append(labels)
        verdict = np.array([x[0] if len(x)==1 else -1 for x in sets])
        keep = verdict >= 0
        resolved = metrics_from_predictions(yt, verdict, pt)
        reports["held_out_test"][name] = {"metrics_at_0_5": base,
            "metrics_at_validation_threshold": operating,
            "uncertainty": {"alpha": .1, "n_uncertain": int((~keep).sum()),
                "coverage": float(keep.mean()), "resolved_metrics": resolved,
                "predictions": ["UNCERTAIN" if v < 0 else ("FAKE" if v==1 else "REAL") for v in verdict]}}
    save_json(reports, OUT / "report.json")
    pd.DataFrame({"filename": data["test"]["df"].filename, "label": data["test"]["y"],
                  **{n: raw_scores[n]["test"] for n in raw_scores}}).to_csv(OUT / "test_scores.csv", index=False)
    (OUT / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__": main()
