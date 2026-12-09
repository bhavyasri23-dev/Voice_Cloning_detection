"""Train a less aggressive, channel-centered CNN/SVM ablation."""
import json,random,sys
from pathlib import Path
import joblib,librosa,numpy as np,torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV,StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"candidate"));sys.path.insert(0,str(ROOT/"candidate"/"v3"))
OUT=Path(__file__).resolve().parent/"artifacts"
from src import config
from src.audio_preprocessing import preprocess_file
from src.cnn_model import LogMelDataset,VoiceCNN,apply_stats,load_logmel
from src.data_utils import list_split_files
from src.feature_extraction import extract_features
from src.train_cnn import fit
from train_candidate import conformal_q,metrics,select_threshold
from train_channel_invariant import channel_view,raw_paths,dynamic_summary

SEED=719
def center(x):return (x-x.mean(axis=2,keepdims=True)).astype(np.float32)
def summaries(split):
    fs,y=list_split_files(split);rows=[]
    for f in fs:
        with np.load(f,allow_pickle=False) as z:rows.append(z["summary"])
    return np.stack(rows).astype(np.float32),y

def main():
    OUT.mkdir(parents=True,exist_ok=True);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    X={};Y={};D={};S={}
    for split in ("train","val","test"):
        m,y=load_logmel(split);X[split]=center(apply_stats(m));Y[split]=y
        S[split],ys=summaries(split)
        if not np.array_equal(y,ys):raise ValueError(f"feature order mismatch: {split}")
        D[split]=np.stack([dynamic_summary(z) for z in X[split]])
    stats=np.load(config.MODELS_DIR/"feature_stats.npz");mu=stats["logmel_mean"][:,None];sd=stats["logmel_std"][:,None]
    rng=np.random.default_rng(SEED);aug=[]
    for path in raw_paths("train"):
        wave=preprocess_file(str(path))
        if wave is None:raise ValueError(f"bad training audio: {path}")
        mel=extract_features(channel_view(wave,rng))["logmel"]
        aug.append(center(((mel-mu)/sd)[None])[0])
    aug=np.stack(aug); xt=np.concatenate([X["train"],aug]);yt=np.concatenate([Y["train"],Y["train"]])
    torch.set_num_threads(max(1,min(4,torch.get_num_threads())));device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=VoiceCNN();hist=fit(model,LogMelDataset(xt,yt,augment=True,seed=SEED),
        LogMelDataset(X["val"],Y["val"],augment=False),device,epochs=60,batch_size=16,lr=1e-3,patience=12,ckpt_path=None)
    model.eval();torch.save({"state_dict":model.state_dict(),"meta":{"representation":"global_train_standardize_then_per_utterance_band_center","seed":SEED}},OUT/"cnn_centered.pt")
    rawcnn={}
    for s in X:
        p=[]
        with torch.no_grad():
            for i in range(0,len(X[s]),32):p.extend(torch.sigmoid(model(torch.from_numpy(X[s][i:i+32,None]).to(device))).cpu().numpy().tolist())
        rawcnn[s]=np.asarray(p)
    cc=LogisticRegression(C=.5,max_iter=1000).fit(rawcnn["val"].reshape(-1,1),Y["val"])
    joblib.dump(cc,OUT/"cnn_calibrator.joblib");cnn={s:cc.predict_proba(p.reshape(-1,1))[:,1] for s,p in rawcnn.items()}
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    gs=GridSearchCV(make_pipeline(StandardScaler(),SVC(kernel="rbf")),{"svc__C":[.1,1,10],"svc__gamma":["scale",.001,.01]},scoring="roc_auc",cv=cv,refit=True,n_jobs=-1)
    gs.fit(D["train"],Y["train"]);svm=gs.best_estimator_;r={s:svm.decision_function(D[s]) for s in D}
    sc=LogisticRegression(C=.5,max_iter=1000).fit(r["val"].reshape(-1,1),Y["val"]);joblib.dump(svm,OUT/"svm.joblib");joblib.dump(sc,OUT/"svm_calibrator.joblib")
    sv={s:sc.predict_proba(v.reshape(-1,1))[:,1] for s,v in r.items()};P={"cnn_centered":cnn,"svm_centered":sv,"ensemble_centered":{s:(cnn[s]+sv[s])/2 for s in X}}
    report={"counts":{s:{"n":len(Y[s]),"real":int((Y[s]==0).sum()),"fake":int((Y[s]==1).sum())} for s in Y},"protocol":"train-only fitting; validation-only calibration/threshold/conformal; test only final scoring","representation":"original train-only per-band global scaling followed by per-utterance band mean removal; per-band variation scale preserved","validation":{},"held_out_test":{}}
    q={}
    for name,p in P.items():
        t=select_threshold(Y["val"],p["val"]);q[name]=conformal_q(p["val"],Y["val"])
        report["validation"][name]={"threshold":t,"conformal_quantiles_alpha_0_1":q[name],"metrics_at_0_5":metrics(Y["val"],p["val"]),"metrics_at_validation_threshold":metrics(Y["val"],p["val"],t)}
        report["held_out_test"][name]={"metrics_at_0_5":metrics(Y["test"],p["test"]),"metrics_at_validation_threshold":metrics(Y["test"],p["test"],t)}
    report["svm_train_cv_auc"]=float(gs.best_score_);report["svm_best_params"]=gs.best_params_
    np.savez(OUT/"test_probabilities.npz",y=Y["test"],**{k:v["test"] for k,v in P.items()})
    (OUT/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report["held_out_test"],indent=2))
if __name__=="__main__":main()
