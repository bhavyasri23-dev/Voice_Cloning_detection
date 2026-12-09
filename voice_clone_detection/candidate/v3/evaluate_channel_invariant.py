"""Frozen evaluation for v3; an optional external genuine clip is score-only."""
import argparse, json, sys
from pathlib import Path
import joblib, numpy as np, torch

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/"candidate"))
OUT=Path(__file__).resolve().parent/"artifacts"
from src.audio_preprocessing import preprocess_file
from src.cnn_model import VoiceCNN,load_logmel
from src.data_utils import list_split_files
from src.feature_extraction import extract_features
from train_candidate import metrics
from train_channel_invariant import cmvn,dynamic_summary

def score(wave,cnn,ccal,svm,scal,device):
    f=extract_features(wave); m=cmvn(f["logmel"][None])
    with torch.no_grad(): r=float(torch.sigmoid(cnn(torch.from_numpy(m[:,None]).to(device))).cpu().item())
    cp=float(ccal.predict_proba([[r]])[0,1])
    sr=float(scal.predict_proba(svm.decision_function(dynamic_summary(m[0])[None]).reshape(-1,1))[0,1])
    return {"p_fake_cnn":cp,"p_fake_svm":sr,"p_fake_ensemble":(cp+sr)/2,
            "legacy_summary":f["summary"].astype(np.float32)[None]}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--external-genuine",default=None); a=ap.parse_args()
    report=json.loads((OUT/"report.json").read_text(encoding="utf-8")); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck=torch.load(OUT/"cnn_cmvn.pt",map_location="cpu",weights_only=False); cnn=VoiceCNN(); cnn.load_state_dict(ck["state_dict"]); cnn.to(device).eval()
    ccal=joblib.load(OUT/"cnn_cmvn_calibrator.joblib"); svm=joblib.load(OUT/"svm_cmvn.joblib"); scal=joblib.load(OUT/"svm_cmvn_calibrator.joblib")
    out={"validation_test_separation":"external input below is never used to fit or choose a threshold","test":{}}
    probs={}
    for split in ("val","test"):
        X,y=load_logmel(split); X=cmvn(X); cnnraw=[]
        with torch.no_grad():
            for i in range(0,len(X),32): cnnraw.extend(torch.sigmoid(cnn(torch.from_numpy(X[i:i+32,None]).to(device))).cpu().numpy().tolist())
        cp=ccal.predict_proba(np.asarray(cnnraw).reshape(-1,1))[:,1]
        files,_=list_split_files(split); summaries=[]
        for p in files:
            with np.load(p,allow_pickle=False) as z: summaries.append(z["logmel"].astype(np.float32))
        dyn=np.stack([dynamic_summary(cmvn(x[None])[0]) for x in summaries])
        sp=scal.predict_proba(svm.decision_function(dyn).reshape(-1,1))[:,1]
        probs[split]={"cnn_cmvn":cp,"svm_cmvn":sp,"ensemble_cmvn":(cp+sp)/2,"y":y}
    for name in ("cnn_cmvn","svm_cmvn","ensemble_cmvn"):
        y=probs["test"]["y"]; p=probs["test"][name]; thr=report["validation"][name]["threshold"]
        out["test"][name]={"metrics_at_0_5":metrics(y,p),"metrics_at_validation_threshold":metrics(y,p,thr),"validation_threshold":thr}
    if a.external_genuine:
        wave=preprocess_file(a.external_genuine)
        if wave is None: raise ValueError("External audio failed preprocessing")
        s=score(wave,cnn,ccal,svm,scal,device); p=s["p_fake_ensemble"]
        # Novelty model and fixed cutoff are inherited from v2 and are not refit.
        old=Path(ROOT/"candidate"/"v2"/"artifacts")
        nsc=joblib.load(old/"novelty_scaler.joblib"); tr=np.load(old/"train_feature_reference.npy")
        d=float(np.sqrt(((nsc.transform(s["legacy_summary"])[:,None,:]-tr[None,:,:])**2).mean(axis=2)).min())
        cutoff=float(report["unchanged_v2_novelty_cutoff"]); q=report["validation"]["ensemble_cmvn"]["conformal_quantiles_alpha_0_1"]
        labels=[c for c in (0,1) if (p if c==0 else 1-p)<=q[str(c)]]
        out["external_genuine"]={"path":a.external_genuine,"known_label":"REAL (user-provided)",
            "p_fake_cnn":s["p_fake_cnn"],"p_fake_svm":s["p_fake_svm"],"p_fake_ensemble":p,
            "raw_0_5_classification":"FAKE" if p>=.5 else "REAL","novelty_distance":d,"unchanged_novelty_cutoff":cutoff,
            "out_of_distribution":bool(d>cutoff),"conformal_labels":["REAL" if c==0 else "FAKE" for c in labels],
            "operational_verdict":"UNCERTAIN" if d>cutoff or len(labels)!=1 else ("FAKE" if labels[0] else "REAL"),
            "use":"external evaluation only; not used in training, calibration, or threshold selection"}
    (OUT/"evaluation.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2))

if __name__=="__main__":main()
