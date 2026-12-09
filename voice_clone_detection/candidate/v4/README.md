# Candidate v4: band-centered, scale-preserving experiment

v3's full per-utterance mean/variance normalization lowered the external
genuine recording's fake score but reduced held-out test accuracy. v4 tests a
less aggressive change: subtract each mel band's utterance mean after the
original train-only global normalization, but preserve that band's temporal
variation scale. Training uses existing train clips and the same mild channel
augmentation recipe; validation alone calibrates and selects. The external
genuine clip is scored only after artifacts are frozen.

```powershell
candidate\.venv\Scripts\python.exe candidate\v4\train_centered.py
candidate\.venv\Scripts\python.exe candidate\v4\evaluate_centered.py --external-genuine "C:\Users\Ch Bhavya sri\Downloads\my-recording.wav"
```

Artifacts are isolated under `candidate/v4/artifacts/`; v1-v3 are preserved.
