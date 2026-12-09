# Candidate v3: channel-normalized voice cues

This isolated experiment tests whether the original log-mel representation
retains stationary microphone coloration. Each utterance is normalized per mel
band over time (cepstral-style mean/variance normalization), which removes
static spectral tilt while retaining within-utterance spectral dynamics. The
CNN uses the original architecture and mild channel augmentation on training
clips only. An SVM uses time-difference summaries from the same normalized
representation. v1, v2, and every original artifact are left intact.

Run training and held-out evaluation:

```powershell
candidate\.venv\Scripts\python.exe candidate\v3\train_channel_invariant.py
candidate\.venv\Scripts\python.exe candidate\v3\evaluate_channel_invariant.py
```

The optional `--external-genuine` argument scores a labeled genuine recording
after training, without using it for fitting, calibration, threshold selection,
or augmentation. It is intended for external evaluation only.

```powershell
candidate\.venv\Scripts\python.exe candidate\v3\evaluate_channel_invariant.py --external-genuine "C:\Users\Ch Bhavya sri\Downloads\my-recording.wav"
```

All outputs and checkpoints are under `candidate/v3/artifacts/`. An external
recording can improve the evaluation evidence, but one clip is not enough to
establish laptop or real-world generalization.
