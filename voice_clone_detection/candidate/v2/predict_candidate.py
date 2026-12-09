"""Standalone inference helper for the v2 candidate; does not touch the API."""
import json, sys
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
OUT=Path(__file__).resolve().parent/"artifacts"
from src import config
from src.audio_preprocessing import preprocess_file
from src.cnn_model import VoiceCNN, apply_stats
from src.feature_extraction import extract_features


class CandidateDetector:
    def __init__(self):
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.meta=json.loads((OUT/"report.json").read_text(encoding="utf-8"))
        self.svm=joblib.load(OUT/"svm_original.joblib")
        self.svm_cal=joblib.load(OUT/"svm_candidate_calibrator.joblib")
        self.cnn_cal=joblib.load(OUT/"mild_channel_aug_calibrator.joblib")
        self.scaler=joblib.load(OUT/"novelty_scaler.joblib")
        self.trainz=np.load(OUT/"train_feature_reference.npy")
        self.cutoff=float(self.meta["novelty_cutoff_95pct_validation_nearest_distance"])
        self.q=self.meta["validation"]["ensemble_mild_aug"]["conformal_quantiles_alpha_0_1"]
        self.threshold=float(self.meta["validation"]["ensemble_mild_aug"]["threshold"])
        ckpt=torch.load(OUT/"mild_channel_aug.pt",map_location="cpu",weights_only=False)
        self.cnn=VoiceCNN(); self.cnn.load_state_dict(ckpt["state_dict"]); self.cnn.to(self.device).eval()

    def predict(self,path):
        wave=preprocess_file(str(path))
        if wave is None: raise ValueError("Audio is silent, too short, or could not be preprocessed")
        feat=extract_features(wave)
        summary=feat["summary"].astype(np.float32)[None,:]
        svm_score=float(self.svm_cal.predict_proba(
            self.svm.decision_function(summary).reshape(-1,1))[0,1])
        mel=apply_stats(feat["logmel"][None].astype(np.float32))
        with torch.no_grad():
            cnn_raw=float(torch.sigmoid(self.cnn(torch.from_numpy(mel[:,None]).to(self.device))).cpu().item())
        cnn_score=float(self.cnn_cal.predict_proba([[cnn_raw]])[0,1])
        p=(svm_score+cnn_score)/2
        z=self.scaler.transform(summary)
        distance=float(np.sqrt(((z[:,None,:]-self.trainz[None,:,:])**2).mean(axis=2)).min())
        ood=distance>self.cutoff
        labels=[c for c in (0,1) if (p if c==0 else 1-p)<=self.q[str(c)]]
        if ood or len(labels)!=1:
            verdict="UNCERTAIN"
        else:
            verdict="FAKE" if labels[0]==1 else "REAL"
        return {"verdict":verdict,"p_fake":p,"svm_p_fake":svm_score,"cnn_p_fake":cnn_score,
            "validation_threshold_reference":self.threshold,"novelty_distance":distance,
            "novelty_cutoff":self.cutoff,"out_of_distribution":bool(ood)}


def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("audio",nargs="+"); args=ap.parse_args()
    detector=CandidateDetector()
    for file in args.audio:
        try: print(json.dumps({"file":file,**detector.predict(file)},indent=2))
        except Exception as exc: print(json.dumps({"file":file,"error":str(exc)},indent=2))

if __name__=="__main__": main()
