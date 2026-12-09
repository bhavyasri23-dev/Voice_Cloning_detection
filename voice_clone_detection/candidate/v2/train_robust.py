"""Train original-architecture CNN ablations in a candidate-only directory."""
from __future__ import annotations
import json, random, sys
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfilt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "candidate"))
OUT = Path(__file__).resolve().parent / "artifacts"
from src import config
from src.audio_preprocessing import preprocess_file
from src.baseline_models import get_scores
from src.cnn_model import LogMelDataset, VoiceCNN, apply_stats, load_logmel
from src.feature_extraction import extract_features
from src.train_cnn import fit
from train_candidate import conformal_q, metrics, metrics_from_predictions, select_threshold

SEED = 842


def seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def source_files(split):
    files, _ = __import__("src.data_utils", fromlist=["list_split_files"]).list_split_files(split)
    result = []
    for f in files:
        label = f.parent.name
        ident = f.stem.split("_", 1)[-1] + ".flac"
        p = config.RAW_DIR / "small_dataset" / label / ident
        if not p.is_file():
            raise FileNotFoundError(p)
        result.append(p)
    return result


def channel_view(wave, rng):
    """One mild label-preserving channel effect, applied identically per class."""
    x = wave.copy()
    choice = int(rng.integers(0, 5))
    if choice == 0:  # room/device noise; SNR remains high
        rms = np.sqrt(np.mean(x*x) + 1e-10)
        n = rng.normal(size=x.shape).astype(np.float32)
        n *= rms / (10 ** (rng.uniform(27, 38)/20) * (np.sqrt(np.mean(n*n)) + 1e-8))
        x += n
    elif choice == 1:  # microphone/phone bandwidth
        lo, hi = float(rng.uniform(65, 130)), float(rng.uniform(6800, 7800))
        x = sosfilt(butter(2, [lo, hi], fs=16000, btype="bandpass", output="sos"), x).astype(np.float32)
    elif choice == 2:  # small room response with direct path dominant
        ir = np.zeros(int(.045*16000), np.float32); ir[0] = 1
        ir[int(.011*16000)] = .07; ir[int(.027*16000)] = .035
        x = np.convolve(x, ir, mode="full")[:len(x)].astype(np.float32)
    elif choice == 3:  # narrow-band conversion commonly seen in calls
        rate = int(rng.choice([12000, 16000]))
        if rate != 16000:
            x = librosa.resample(librosa.resample(x, orig_sr=16000, target_sr=rate),
                                 orig_sr=rate, target_sr=16000)
    else:  # small gain variation
        x *= float(10 ** (rng.uniform(-4, 4)/20))
    # Preserve the same fixed input length and avoid clipping.
    x = np.nan_to_num(x[:len(wave)])
    peak = float(np.max(np.abs(x)))
    if peak > .99: x *= .99 / peak
    return x.astype(np.float32)


def normalized_original_features():
    values, labels, summaries = {}, {}, {}
    for split in ("train", "val", "test"):
        x, y = load_logmel(split)
        values[split] = apply_stats(x)
        labels[split] = y
        # summary rows use identical sorted file order
        files = __import__("src.data_utils", fromlist=["list_split_files"]).list_split_files(split)[0]
        summaries[split] = np.stack([np.load(p, allow_pickle=False)["summary"] for p in files]).astype(np.float32)
    return values, labels, summaries


def main():
    OUT.mkdir(parents=True, exist_ok=True); seed(SEED)
    xs, ys, summaries = normalized_original_features()
    # SVM is the original fitted model, loaded read-only and copied into candidate artifacts.
    svm = joblib.load(config.MODELS_DIR / "svm_rbf.joblib")
    joblib.dump(svm, OUT / "svm_original.joblib")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trained, histories, calibs, scores = {}, {}, {}, {}
    train_waves = None
    rng = np.random.default_rng(SEED)
    paths = source_files("train")
    train_waves = [preprocess_file(str(p)) for p in paths]
    if any(w is None for w in train_waves):
        raise ValueError("A training clip failed the original project preprocessing")
    aug_x = []
    for wave in train_waves:
        feats = extract_features(channel_view(wave, rng))
        aug_x.append(((feats["logmel"] - np.load(config.MODELS_DIR / "feature_stats.npz")["logmel_mean"][:,None]) /
                      np.load(config.MODELS_DIR / "feature_stats.npz")["logmel_std"][:,None]).astype(np.float32))
    aug_x = np.stack(aug_x)
    variants = {"original_pipeline": (xs["train"], ys["train"]),
                "mild_channel_aug": (np.concatenate([xs["train"], aug_x]),
                    np.concatenate([ys["train"], ys["train"]]))}
    for name, (xt, yt) in variants.items():
        seed(SEED)
        train_ds = LogMelDataset(xt, yt, augment=True, seed=SEED)
        val_ds = LogMelDataset(xs["val"], ys["val"], augment=False)
        model = VoiceCNN()
        history = fit(model, train_ds, val_ds, device, epochs=60, batch_size=16,
                      lr=1e-3, patience=12, ckpt_path=None,
                      meta={"candidate": "v2", "variant": name})
        model.eval(); trained[name] = model; histories[name] = history
        torch.save({"state_dict": model.state_dict(), "meta": {"variant": name,
                    "seed": SEED, "needs_normalization": True}}, OUT / f"{name}.pt")
        raw = {}
        for split in ("train", "val", "test"):
            raw[split] = []
            with torch.no_grad():
                for i in range(0, len(xs[split]), 32):
                    xb = torch.from_numpy(xs[split][i:i+32, None]).to(device)
                    raw[split].extend(torch.sigmoid(model(xb)).cpu().numpy().tolist())
            raw[split] = np.asarray(raw[split])
        cal = LogisticRegression(C=.5, max_iter=1000).fit(raw["val"].reshape(-1,1), ys["val"])
        calibs[name] = cal; scores[name] = {s: cal.predict_proba(v.reshape(-1,1))[:,1] for s,v in raw.items()}
        joblib.dump(cal, OUT / f"{name}_calibrator.joblib")
    # Calibrate the original SVM on validation only. Keep original calibration untouched.
    svm_raw = {s: svm.decision_function(summaries[s]) for s in summaries}
    svm_cal = LogisticRegression(C=.5, max_iter=1000).fit(svm_raw["val"].reshape(-1,1), ys["val"])
    joblib.dump(svm_cal, OUT / "svm_candidate_calibrator.joblib")
    scores["svm"] = {s: svm_cal.predict_proba(v.reshape(-1,1))[:,1] for s,v in svm_raw.items()}
    scores["ensemble_original_cnn"] = {s:(scores["svm"][s]+scores["original_pipeline"][s])/2 for s in scores["svm"]}
    scores["ensemble_mild_aug"] = {s:(scores["svm"][s]+scores["mild_channel_aug"][s])/2 for s in scores["svm"]}
    # OOD reference uses standardized summary features and a validation-calibrated nearest-neighbor cutoff.
    scaler = StandardScaler().fit(summaries["train"])
    train_z = scaler.transform(summaries["train"]); val_z = scaler.transform(summaries["val"])
    dval = np.sqrt(((val_z[:,None,:]-train_z[None,:,:])**2).mean(axis=2)).min(axis=1)
    ood_cut = float(np.quantile(dval, .95, method="higher"))
    joblib.dump(scaler, OUT / "novelty_scaler.joblib")
    np.save(OUT / "train_feature_reference.npy", train_z.astype(np.float32))
    report = {"split_counts": {s:{"n":len(ys[s]),"real":int((ys[s]==0).sum()),"fake":int((ys[s]==1).sum())} for s in ys},
        "data_protocol": {"train_only_fit":True,"validation_only_selection_calibration_and_ood_cutoff":True,
            "test_used_only_for_final_reporting":True},
        "augmentation": {"applied_to_training_only":True,"views_per_clip":1,
            "effects":["high-SNR additive noise","mild microphone band limiting","short room response","narrow-band resampling","small gain change"]},
        "cnn_histories": histories,"novelty_cutoff_95pct_validation_nearest_distance":ood_cut,
        "validation":{},"held_out_test":{},
        "external_evaluation":{"available":False,"reason":"No external recordings are available in the project workspace."}}
    q = {}
    for name, sc in scores.items():
        pv=sc["val"]; thresholds=select_threshold(ys["val"],pv); q[name]=conformal_q(pv,ys["val"])
        report["validation"][name]={"threshold":thresholds,"conformal_quantiles_alpha_0_1":q[name],
            "metrics_at_0_5":metrics(ys["val"],pv),"metrics_at_validation_threshold":metrics(ys["val"],pv,thresholds)}
        pt=sc["test"]; report["held_out_test"][name]={"metrics_at_0_5":metrics(ys["test"],pt),
            "metrics_at_validation_threshold":metrics(ys["test"],pt,thresholds)}
    dtest=np.sqrt(((scaler.transform(summaries["test"])[:,None,:]-train_z[None,:,:])**2).mean(axis=2)).min(axis=1)
    output=[]
    for i in range(len(ys["test"])):
        p=scores["ensemble_mild_aug"]["test"][i]
        labels=[c for c in (0,1) if (p if c==0 else 1-p)<=q["ensemble_mild_aug"][str(c)]]
        ood=bool(dtest[i]>ood_cut)
        pred=(labels[0] if len(labels)==1 and not ood else -1)
        output.append({"label":int(ys["test"][i]),"p_fake":float(p),"novelty_distance":float(dtest[i]),
            "out_of_distribution":ood,"prediction":"UNCERTAIN" if pred<0 else ("FAKE" if pred else "REAL")})
    pred=np.array([-1 if r["prediction"]=="UNCERTAIN" else int(r["prediction"]=="FAKE") for r in output])
    report["held_out_test"]["selective_ensemble_mild_aug"]={"n_uncertain":int((pred<0).sum()),
        "coverage":float((pred>=0).mean()),"resolved_metrics":metrics_from_predictions(ys["test"],pred,scores["ensemble_mild_aug"]["test"]),
        "uncertain_due_to_ood":int(sum(r["out_of_distribution"] for r in output))}
    ref=ROOT/"results"/"final_evaluation.json"
    if ref.exists():
        old=json.loads(ref.read_text(encoding="utf-8")); report["original_project_reference"]={
            "n_test":old["n_test"],"models_at_0_5":{n:old["models"][n]["at_0.5"] for n in ("svm_rbf","cnn","ensemble")}}
    (OUT/"test_predictions.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    (OUT/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    pd.DataFrame({"label":ys["test"],**{n:v["test"] for n,v in scores.items()}}).to_csv(OUT/"test_scores.csv",index=False)
    print(json.dumps({"validation":report["validation"],"held_out_test":report["held_out_test"],
        "original_project_reference":report.get("original_project_reference")},indent=2))

if __name__=="__main__": main()
