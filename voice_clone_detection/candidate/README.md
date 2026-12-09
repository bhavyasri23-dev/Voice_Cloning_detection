# Isolated voice detector candidate

This directory contains an experimental pipeline. It does not load, replace, or
write the original project's checkpoints, calibration, thresholds, API, website,
or results. Run it from the project root:

```powershell
python candidate\train_candidate.py
```

Outputs are written only to `candidate/artifacts/`. The script consumes the
existing `data/metadata/{train,val,test}.csv` split assignments and resolves
clips by label and filename inside `data/raw/small_dataset`. This avoids the
stale absolute paths in those CSVs while keeping the saved assignments. The
test split is not used for fitting, model selection, calibration, or uncertainty
selection. Candidate SVM hyperparameters are chosen by cross-validation within
training only. The CNN uses training-only waveform augmentation and validation
loss early stopping. Score calibration, operating thresholds, and classwise
conformal uncertainty are fit from validation only.

The training set has only 70 clips per class. Validation and test each have 15
per class. These results measure performance on the existing small source pool;
they do not demonstrate transfer to laptop microphones or unseen synthesis
systems. The workspace contains no separate external evaluation recordings.

The CNN augmentation models plausible channel variation (gain, additive noise,
band limiting, resampling degradation, and short reverberation). It is applied
only while loading training examples. It is experimental and its value must be
judged against validation and held-out test metrics rather than assumed.

`evaluate_candidate.py` can re-evaluate saved candidate artifacts without
training. A verdict is `UNCERTAIN` when split-conformal class prediction returns
both labels. Reported FPR means genuine recordings predicted fake; FNR means AI
recordings predicted real. The uncertainty report includes coverage so selective
metrics are not mistaken for full-set performance.
