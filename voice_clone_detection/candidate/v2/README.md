# Candidate v2: original pipeline with mild channel simulation

This is a second isolated experiment; v1 artifacts are retained. It trains the
project's original four-block CNN architecture from scratch twice: once with
the existing spectrogram masking only, and once with one extra mild, randomized
recording-channel view per training clip. Both versions use the original
preprocessing, 4-second log-mel feature extraction, train-only feature
statistics, and validation-loss early stopping. The original SVM is loaded for
comparison and is copied into v2 artifacts; it is never modified.

Training and evaluation:

```powershell
candidate\.venv\Scripts\python.exe candidate\v2\train_robust.py
candidate\.venv\Scripts\python.exe candidate\v2\evaluate_robust.py
```

`train.csv` is used to fit the CNNs, the SVM calibration, feature scaling, and
the SVM's novelty reference. `val.csv` is used for early stopping, calibration,
operating-point choice, conformal uncertainty, and the novelty cutoff. `test.csv`
is scored only after those choices are fixed. Outputs are confined to
`candidate/v2/artifacts/`.

The runtime predictor returns `UNCERTAIN` if conformal prediction cannot
separate the classes or if the clip is outside the validation-calibrated
training-feature range. This is an abstention safeguard, not a claim that
unfamiliar clips can be classified. No external voice recordings are present in
the workspace, so laptop and unseen-generator performance remains unverified.

The candidate has a standalone smoke-tested CLI (it is not connected to
FastAPI):

```powershell
candidate\.venv\Scripts\python.exe candidate\v2\predict_candidate.py path\to\clip.wav
```

For a future backend integration, import `CandidateDetector` from
`candidate.v2.predict_candidate`, create one instance at application startup,
and call `.predict(path)` for each saved audio file. It returns `verdict`,
`p_fake`, the calibrated component scores, and novelty distance/flag. Keep the
existing API disconnected until external evaluation supports deployment.

On the current 30-clip held-out set, the v2 mild-augmentation ensemble achieved
100% accuracy, precision, recall, F1, and AUC at the common 0.5 score cutoff
(confusion matrix `[[15, 0], [0, 15]]`). The saved original ensemble scored
96.7% (one AI clip missed; `[[15, 0], [1, 14]]`). At the operating threshold
selected from validation (0.527), the candidate scored 96.7% on test, equal to
the original ensemble. With the uncertainty rule, it abstained on 2/30 clips
(93.3% coverage) and classified 27 of the 28 resolved clips correctly. This
is a small, same-source test result, not evidence of reliable real-world
performance.
