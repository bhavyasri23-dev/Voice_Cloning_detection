"""Train/evaluate channel-normalized CNN and SVM candidates without external data."""
from __future__ import annotations
import json, random, sys
from pathlib import Path

import joblib, librosa, numpy as np, pandas as pd, torch
from scipy.signal import butter, sosfilt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/"candidate"))
OUT=Path(__file__).resolve().parent/"artifacts"
from src import config
from src.audio_preprocessing import preprocess_file
from src.cnn_model import LogMelDataset, VoiceCNN, load_logmel
from src.data_utils import list_split_files
from src.feature_extraction import extract_features
from src.train_cnn import fit
from train_candidate import conformal_q, metrics, metrics_from_predictions, select_threshold

SEED=519

def seed_all():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def cmvn(x):
    # Per-utterance, per-mel-band normalization removes fixed spectral tilt.
    mu=x.mean(axis=2,keepdims=True)
    sd=np.maximum(x.std(axis=2,keepdims=True),1e-3)
    return ((x-mu)/sd).astype(np.float32)

def summaries(split):
    fs,y=list_split_files(split); rows=[]
    for p in fs:
        with np.load(p,allow_pickle=False) as z: rows.append(z["summary"])
    return np.stack(rows).astype(np.float32),y

def raw_paths(split):
    fs,_=list_split_files(split); out=[]
    for f in fs:
        name=f.stem.split("_",1)[-1]+".flac"
        p=config.RAW_DIR/"small_dataset"/f.parent.name/name
        if not p.exists(): raise FileNotFoundError(p)
        out.append(p)
    return out

def channel_view(w,rng):
    x=w.copy(); mode=int(rng.integers(0,5))
    if mode==0:
        rms=np.sqrt(np.mean(x*x)+1e-10); n=rng.normal(size=x.shape).astype(np.float32)
        x+=n*rms/(10**(rng.uniform(27,38)/20)*(np.sqrt(np.mean(n*n))+1e-8))
    elif mode==1:
        lo,hi=float(rng.uniform(65,130)),float(rng.uniform(6800,7800))
        x=sosfilt(butter(2,[lo,hi],fs=16000,btype="bandpass",output="sos"),x).astype(np.float32)
    elif mode==2:
        ir=np.zeros(720,np.float32); ir[0]=1; ir[176]=.07; ir[432]=.035
        x=np.convolve(x,ir,mode="full")[:len(x)].astype(np.float32)
    elif mode==3:
        rate=int(rng.choice([12000,16000]))
        if rate!=16000: x=librosa.resample(librosa.resample(x,orig_sr=16000,target_sr=rate),orig_sr=rate,target_sr=16000)
    else: x*=float(10**(rng.uniform(-4,4)/20))
    x=np.nan_to_num(x[:len(w)]); peak=float(np.max(np.abs(x)))
    if peak>.99: x*=.99/peak
    return x.astype(np.float32)

def dynamic_summary(x):
    # Time dynamics after removing each utterance's static spectral profile.
    d=np.diff(x,axis=1); dd=np.diff(d,axis=1)
    return np.concatenate([np.abs(d).mean(1),d.std(1),np.abs(dd).mean(1),dd.std(1)]).astype(np.float32)

def main():
    seed_all(); OUT.mkdir(parents=True,exist_ok=True)
    X={}; Y={}; S={}; D={}
    for split in ("train","val","test"):
        mel,y=load_logmel(split); X[split]=cmvn(mel); Y[split]=y
        S[split],ys=summaries(split)
        if not np.array_equal(y,ys): raise ValueError(f"label/file order mismatch in {split}")
        D[split]=np.stack([dynamic_summary(a) for a in X[split]])
    # Materialize a single mild channel view per TRAIN clip only.
    rng=np.random.default_rng(SEED); aug=[]
    for path in raw_paths("train"):
        wave=preprocess_file(str(path))
        if wave is None: raise ValueError(f"Could not preprocess training file {path}")
        feat=extract_features(channel_view(wave,rng))
        aug.append(cmvn(feat["logmel"][None])[0])
    aug=np.stack(aug)
    Xaug=np.concatenate([X["train"],aug]); Yaug=np.concatenate([Y["train"],Y["train"]])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1,min(4,torch.get_num_threads())))
    model=VoiceCNN()
    train_ds=LogMelDataset(Xaug,Yaug,augment=True,seed=SEED)
    val_ds=LogMelDataset(X["val"],Y["val"],augment=False)
    history=fit(model,train_ds,val_ds,device,epochs=60,batch_size=16,lr=1e-3,patience=12,ckpt_path=None,
        meta={"candidate":"v3","representation":"utterance_band_cmvn","augmented_training_views":1})
    model.eval(); torch.save({"state_dict":model.state_dict(),"meta":{"seed":SEED,
        "representation":"utterance_band_cmvn","needs_normalization":False}},OUT/"cnn_cmvn.pt")
    cnnraw={}
    for split in X:
        vals=[]
        with torch.no_grad():
            for i in range(0,len(X[split]),32):
                vals.extend(torch.sigmoid(model(torch.from_numpy(X[split][i:i+32,None]).to(device))).cpu().numpy().tolist())
        cnnraw[split]=np.asarray(vals)
    cnncal=LogisticRegression(C=.5,max_iter=1000).fit(cnnraw["val"].reshape(-1,1),Y["val"])
    joblib.dump(cnncal,OUT/"cnn_cmvn_calibrator.joblib")
    cnn={s:cnncal.predict_proba(v.reshape(-1,1))[:,1] for s,v in cnnraw.items()}
    # Training-only CV searches normalized temporal summaries; validation calibrates scores only.
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    search=GridSearchCV(make_pipeline(StandardScaler(),SVC(kernel="rbf")),
        {"svc__C":[.1,1,10],"svc__gamma":["scale",.001,.01]},
        scoring="roc_auc",cv=cv,refit=True,n_jobs=-1)
    search.fit(D["train"],Y["train"]); svm=search.best_estimator_
    raw={s:svm.decision_function(D[s]) for s in D}
    svmcal=LogisticRegression(C=.5,max_iter=1000).fit(raw["val"].reshape(-1,1),Y["val"])
    sv={s:svmcal.predict_proba(v.reshape(-1,1))[:,1] for s,v in raw.items()}
    joblib.dump(svm,OUT/"svm_cmvn.joblib"); joblib.dump(svmcal,OUT/"svm_cmvn_calibrator.joblib")
    probs={"cnn_cmvn":cnn,"svm_cmvn":sv,"ensemble_cmvn":{s:(cnn[s]+sv[s])/2 for s in X}}
    report={"split_counts":{s:{"n":len(Y[s]),"real":int((Y[s]==0).sum()),"fake":int((Y[s]==1).sum())} for s in Y},
        "protocol":{"train_only_fit":True,"validation_only_calibration_and_selection":True,"test_only_final_evaluation":True},
        "representation":"per-utterance, per-mel-band mean/variance normalization; CNN sees temporal deviations; SVM uses first/second temporal-difference statistics",
        "augmentation":"one mild channel-simulated view per training utterance; noise, bandwidth, short room response, narrow-band resampling, gain; no external clips",
        "cnn_history":history,"svm_cv_auc":float(search.best_score_),"svm_best_params":search.best_params_,"validation":{},"held_out_test":{},
        "external_evaluation":{"available":False}}
    thresholds={}; quantiles={}
    for name,p in probs.items():
        thresholds[name]=select_threshold(Y["val"],p["val"]); quantiles[name]=conformal_q(p["val"],Y["val"])
        report["validation"][name]={"threshold":thresholds[name],"conformal_quantiles_alpha_0_1":quantiles[name],
            "metrics_at_0_5":metrics(Y["val"],p["val"]),"metrics_at_validation_threshold":metrics(Y["val"],p["val"],thresholds[name])}
        report["held_out_test"][name]={"metrics_at_0_5":metrics(Y["test"],p["test"]),
            "metrics_at_validation_threshold":metrics(Y["test"],p["test"],thresholds[name])}
    # Keep the v2 OOD cutoff unchanged; don't move it to make external results look better.
    old=json.loads((ROOT/"candidate"/"v2"/"artifacts"/"report.json").read_text(encoding="utf-8"))
    report["unchanged_v2_novelty_cutoff"]=old["novelty_cutoff_95pct_validation_nearest_distance"]
    ref=ROOT/"results"/"final_evaluation.json"
    if ref.exists():
        base=json.loads(ref.read_text(encoding="utf-8")); report["original_baseline"]={
            "n_test":base["n_test"],"models_at_0_5":{n:base["models"][n]["at_0.5"] for n in ("svm_rbf","cnn","ensemble")}}
    np.savez(OUT/"test_probabilities.npz",y=Y["test"],**{n:v["test"] for n,v in probs.items()})
    (OUT/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({"validation":report["validation"],"held_out_test":report["held_out_test"],"svm_cv_auc":report["svm_cv_auc"]},indent=2))

if __name__=="__main__": main()
