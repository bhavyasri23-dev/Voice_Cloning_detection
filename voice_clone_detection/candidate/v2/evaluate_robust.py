"""Re-evaluate v2 artifacts on the untouched test split, without fitting."""
import json, sys
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "candidate"))
OUT = Path(__file__).resolve().parent / "artifacts"
from src import config
from src.cnn_model import VoiceCNN, apply_stats, load_logmel
from src.data_utils import list_split_files
from train_candidate import metrics, metrics_from_predictions


def cnn_prob(path, X):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = VoiceCNN(); model.load_state_dict(ckpt["state_dict"]); model.eval()
    vals=[]
    with torch.no_grad():
        for i in range(0,len(X),32):
            vals.extend(torch.sigmoid(model(torch.from_numpy(X[i:i+32,None]))).numpy().tolist())
    return np.asarray(vals)


def main():
    report = json.loads((OUT/"report.json").read_text(encoding="utf-8"))
    def summaries(split):
        files, labels = list_split_files(split)
        xs=[]
        for p in files:
            with np.load(p,allow_pickle=False) as z: xs.append(z["summary"])
        return np.stack(xs).astype(np.float32), labels
    Xv,yv=summaries("val")
    Xt,yt=summaries("test")
    svm=joblib.load(OUT/"svm_original.joblib")
    svmcal=joblib.load(OUT/"svm_candidate_calibrator.joblib")
    out={"original_reference":report.get("original_project_reference"),"candidate":{}}
    raw={}
    for name in ("original_pipeline","mild_channel_aug"):
        mval=cnn_prob(OUT/f"{name}.pt",apply_stats(load_logmel("val")[0]))
        mtest=cnn_prob(OUT/f"{name}.pt",apply_stats(load_logmel("test")[0]))
        cal=joblib.load(OUT/f"{name}_calibrator.joblib")
        raw[name]={"val":cal.predict_proba(mval.reshape(-1,1))[:,1],
                   "test":cal.predict_proba(mtest.reshape(-1,1))[:,1]}
    raw["svm"]={"val":svmcal.predict_proba(svm.decision_function(Xv).reshape(-1,1))[:,1],
                "test":svmcal.predict_proba(svm.decision_function(Xt).reshape(-1,1))[:,1]}
    raw["ensemble_original_cnn"]={s:(raw["svm"][s]+raw["original_pipeline"][s])/2 for s in ("val","test")}
    raw["ensemble_mild_aug"]={s:(raw["svm"][s]+raw["mild_channel_aug"][s])/2 for s in ("val","test")}
    thresholds={k:report["validation"][k]["threshold"] for k in raw}
    for name in raw:
        p=raw[name]["test"]
        out["candidate"][name]={"metrics_at_0_5":metrics(yt,p),
            "metrics_at_validation_threshold":metrics(yt,p,thresholds[name]),
            "fixed_validation_threshold":float(thresholds[name])}
    q=report["validation"]["ensemble_mild_aug"]["conformal_quantiles_alpha_0_1"]
    scaler=joblib.load(OUT/"novelty_scaler.joblib")
    trainz=np.load(OUT/"train_feature_reference.npy")
    distance=np.sqrt(((scaler.transform(Xt)[:,None,:]-trainz[None,:,:])**2).mean(axis=2)).min(axis=1)
    cutoff=report["novelty_cutoff_95pct_validation_nearest_distance"]
    pred=[]
    for p,d in zip(raw["ensemble_mild_aug"]["test"],distance):
        classes=[c for c in (0,1) if (p if c==0 else 1-p)<=q[str(c)]]
        pred.append(classes[0] if len(classes)==1 and d<=cutoff else -1)
    pred=np.asarray(pred)
    out["candidate"]["ensemble_mild_aug_selective"]={"n_uncertain":int((pred<0).sum()),
        "coverage":float((pred>=0).mean()),"resolved_metrics":metrics_from_predictions(yt,pred,raw["ensemble_mild_aug"]["test"]),
        "uncertain_due_to_ood":int((distance>cutoff).sum())}
    (OUT/"reevaluation.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2))

if __name__=="__main__": main()
