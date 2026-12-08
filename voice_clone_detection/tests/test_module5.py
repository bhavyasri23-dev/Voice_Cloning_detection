"""Tests Module 5 (FastAPI backend). Run AFTER evaluate_all.py."""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import api
from src import config


def wav_bytes(samples: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def main() -> None:
    rng = np.random.default_rng(0)
    with TestClient(api.app) as client:      # the `with` block runs the startup (loads models)
        # 1. health + page
        r = client.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"
        r = client.get("/")
        assert r.status_code == 200 and "Voice Clone Detector" in r.text
        print("PASS /health and test page")

        # 2. prediction on a synthetic tone
        sr = 22050
        t = np.arange(5 * sr) / sr
        tone = 0.3 * np.sin(2 * np.pi * 180 * t) + 0.02 * rng.standard_normal(len(t))
        r = client.post("/predict", files={"file": ("tone.wav", wav_bytes(tone, sr), "audio/wav")})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["file"] == "tone.wav" and body["verdict"] in {"REAL", "FAKE"}
        assert 0.5 <= body["confidence"] <= 1.0
        for k in ("random_forest", "svm", "cnn", "ensemble"):
            assert 0.0 <= body["scores"][k] <= 1.0
        assert isinstance(body["models_agree"], bool) and isinstance(body["notes"], list)
        print(f"PASS /predict returns a valid result (verdict {body['verdict']})")

        # 3. threshold handling
        r = client.post("/predict?threshold=0.0",
                        files={"file": ("tone.wav", wav_bytes(tone, sr), "audio/wav")})
        assert r.status_code == 200 and r.json()["verdict"] == "FAKE" and r.json()["threshold"] == 0.0
        r = client.post("/predict?threshold=1.5",
                        files={"file": ("tone.wav", wav_bytes(tone, sr), "audio/wav")})
        assert r.status_code == 422
        print("PASS threshold parameter (applied and validated)")

        # 4. error responses
        r = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
        assert r.status_code == 400
        r = client.post("/predict", files={"file": ("empty.wav", b"", "audio/wav")})
        assert r.status_code == 400
        silent = wav_bytes(np.zeros(2 * 16000), 16000)
        r = client.post("/predict", files={"file": ("silent.wav", silent, "audio/wav")})
        assert r.status_code == 422 and "detail" in r.json()
        r = client.post("/predict", files={"file": ("broken.wav", b"not audio at all" * 50, "audio/wav")})
        assert r.status_code == 422
        old_limit = api.MAX_BYTES
        api.MAX_BYTES = 1000
        try:
            r = client.post("/predict", files={"file": ("big.wav", wav_bytes(tone, sr), "audio/wav")})
            assert r.status_code == 413
        finally:
            api.MAX_BYTES = old_limit
        print("PASS error handling (400 type/empty, 422 silent/corrupt, 413 too large)")

        # 5. API result equals the stored evaluation score for a real test clip
        scores_csv = config.RESULTS_DIR / "test_scores.csv"
        manifest = config.PROCESSED_DIR / "manifest_test.csv"
        checked = 0
        if scores_csv.exists() and manifest.exists():
            scores_df = pd.read_csv(scores_csv)
            m = pd.read_csv(manifest)
            for row in pd.concat([m[m.label == 0].head(2), m[m.label == 1].head(2)]).itertuples(index=False):
                src = Path(row.source_path)
                if not src.exists():
                    continue
                with open(src, "rb") as f:
                    r = client.post("/predict", files={"file": (src.name, f.read(), "audio/wav")})
                assert r.status_code == 200, r.text
                ref = scores_df[scores_df["clip"] == Path(row.processed_path).stem]
                assert len(ref) == 1
                assert abs(r.json()["scores"]["ensemble"] - float(ref["ensemble"].iloc[0])) < 1e-3
                checked += 1
        if checked:
            print(f"PASS API reproduces evaluate_all scores on {checked} real test clips")
        else:
            print("SKIP stored-score comparison: source files or test_scores.csv not found")

    print("\nALL MODULE 5 TESTS PASSED")


if __name__ == "__main__":
    main()