from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.services.biometric_store import BiometricStore


class PersistentAnalysisHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "history.sqlite3"
        self.key = b"H" * 32

    def test_history_persists_and_profile_deletion_cascades(self) -> None:
        store = BiometricStore(self.path, encryption_key=self.key)
        profile = store.create_profile("History Speaker", [np.array([1.0, 0.0]), np.array([0.9, 0.1])], "test-model")
        store.add_history({
            "filename": "recording.wav",
            "analysis_type": "COMBINED",
            "prediction": "FAKE",
            "confidence": 0.81,
            "p_fake": 0.81,
            "duration_sec": 4.0,
            "processing_sec": 0.5,
            "scores": {"svm": 0.7, "cnn": 0.9, "random_forest": 0.8, "ensemble": 0.8},
            "profile_id": profile["profile_id"],
            "identity_outcome": "UNCERTAIN",
            "similarity_score": 0.6,
            "identity_score_type": "cosine_similarity",
            "security_decision": "INSUFFICIENT_EVIDENCE",
            "decision_summary": "Speaker threshold is not validated.",
        })
        reopened = BiometricStore(self.path, encryption_key=self.key)
        records = reopened.list_history()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["scores"]["ensemble"], 0.8)
        self.assertEqual(records[0]["security_decision"], "INSUFFICIENT_EVIDENCE")
        self.assertTrue(reopened.delete_profile(profile["profile_id"]))
        self.assertEqual(reopened.list_history(), [])

    def test_spoof_only_history_is_available_without_biometric_key(self) -> None:
        store = BiometricStore(self.path, encryption_key=None)
        self.assertFalse(store.encryption_ready())
        store.add_history({"filename": "spoof.wav", "prediction": "REAL", "scores": {"ensemble": 0.1}})
        reopened = BiometricStore(self.path, encryption_key=None)
        self.assertEqual(reopened.list_history()[0]["spoof_verdict"], "REAL")


if __name__ == "__main__":
    unittest.main()
