"""Frozen evaluation of v4, including optional score-only genuine external audio."""
import argparse,json,sys
from pathlib import Path
import joblib,numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"candidate"));sys.path.insert(0,str(ROOT/"candidate"/"v3"))
OUT=Path(__file__).resolve().parent/"artifacts"
from src import config
from src.audio_preprocessing import preprocess_file
from src.cnn_model import VoiceCNN,apply_stats,load_logmel
from src.data_utils import list_split_files
from src.feature_extraction import extract_features
from train_candidate import metrics
from train_channel_invariant import dynamic_summary

def centered(x):return (x-x.mean(axis=2,keepdims=True)).astype(np.float32)
def score_wave(w,cnn,cc,svm,sc,device):
    f=extract_features(w); m=centered(apply_stats(f["logmel"][None]))
    with torch.no_grad():r=float(torch.sigmoid(cnn(torch.from_numpy(m[:,None]).to(device))).cpu().item())
    cp=float(cc.predict_proba([[r]])[0,1]);d=dynamic_summary(m[0])[None]
    sp=float(sc.predict_proba(svm.decision_function(d).reshape(-1,1))[0,1])
    return cp,sp,f["summary"].astype(np.float32)[None]

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--external-genuine",default=None);a=ap.parse_args()
    report=json.loads((OUT/"report.json").read_text(encoding="utf-8"));dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck=torch.load(OUT/"cnn_centered.pt",map_location="cpu",weights_only=False);cnn=VoiceCNN();cnn.load_state_dict(ck["state_dict"]);cnn.to(dev).eval()
    cc=joblib.load(OUT/"cnn_calibrator.joblib");svm=joblib.load(OUT/"svm.joblib");sc=joblib.load(OUT/"svm_calibrator.joblib")
    probs={};out={"test":{},"external_genuine":None}
    for split in ("val","test"):
        x,y=load_logmel(split);x=centered(apply_stats(x));raw=[]
        with torch.no_grad():
            for i in range(0,len(x),32):raw.extend(torch.sigmoid(cnn(torch.from_numpy(x[i:i+32,None]).to(dev))).cpu().numpy().tolist())
        cp=cc.predict_proba(np.asarray(raw).reshape(-1,1))[:,1]
        fs,_=list_split_files(split);mel=[]
        for f in fs:
            with np.load(f,allow_pickle=False) as z:mel.append(z["logmel"].astype(np.float32))
        dyn=np.stack([dynamic_summary(centered(apply_stats(m[None]))[0]) for m in mel])
        sp=sc.predict_proba(svm.decision_function(dyn).reshape(-1,1))[:,1]
        probs[split]={"cnn_centered":cp,"svm_centered":sp,"ensemble_centered":(cp+sp)/2,"y":y}
    for name in ("cnn_centered","svm_centered","ensemble_centered"):
        p=probs["test"][name];thr=report["validation"][name]["threshold"]
        out["test"][name]={"metrics_at_0_5":metrics(probs["test"]["y"],p),"metrics_at_validation_threshold":metrics(probs["test"]["y"],p,thr),"validation_threshold":thr}
    if a.external_genuine:
        w=preprocess_file(a.external_genuine)
        if w is None:raise ValueError("External recording could not be preprocessed")
        cp,sp,summ=score_wave(w,cnn,cc,svm,sc,dev);p=(cp+sp)/2
        v2=ROOT/"candidate"/"v2"/"artifacts";nsc=joblib.load(v2/"novelty_scaler.joblib");tr=np.load(v2/"train_feature_reference.npy")
        dist=float(np.sqrt(((nsc.transform(summ)[:,None,:]-tr[None,:,:])**2).mean(axis=2)).min())
        cutoff=float(json.loads((v2/"report.json").read_text(encoding="utf-8"))["novelty_cutoff_95pct_validation_nearest_distance"])
        q=report["validation"]["ensemble_centered"]["conformal_quantiles_alpha_0_1"]
        labels=[c for c in (0,1) if (p if c==0 else 1-p)<=q[str(c)]]
        out["external_genuine"]={"path":a.external_genuine,"known_label":"REAL (user-provided)","p_fake_cnn":cp,"p_fake_svm":sp,"p_fake_ensemble":p,
            "raw_0_5_classification":"FAKE" if p>=.5 else "REAL","conformal_labels":["REAL" if c==0 else "FAKE" for c in labels],
            "novelty_distance":dist,"unchanged_v2_cutoff":cutoff,"out_of_distribution":bool(dist>cutoff),
            "operational_verdict":"UNCERTAIN" if dist>cutoff or len(labels)!=1 else ("FAKE" if labels[0] else "REAL"),
            "use":"external evaluation only; no model fitting or selection"}
    (OUT/"evaluation.json").write_text(json.dumps(out,indent=2),encoding="utf-8");print(json.dumps(out,indent=2))
if __name__=="__main__":main()
