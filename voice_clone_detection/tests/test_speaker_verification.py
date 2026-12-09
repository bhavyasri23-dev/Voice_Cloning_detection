from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from app.services.biometric_store import BiometricStore
from app.services.speaker_verification_service import SpeakerVerificationService


class SpeakerVerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = BiometricStore(Path(self.temp.name) / "profiles.sqlite3", encryption_key=b"V" * 32)
        self.model_name = "test-ecapa-v1"
        self.profile = self.store.create_profile(
            "Enrolled Speaker",
            [np.array([1.0, 0.0]), np.array([0.99, 0.01])],
            self.model_name,
        )
        self.extractor = Mock()
        self.extractor.MODEL_SOURCE = self.model_name
        self.extractor.extract_embedding.return_value = np.array([1.0, 0.0])
        self.service = SpeakerVerificationService(self.store, self.extractor)

    def test_reports_similarity_without_an_identity_decision(self) -> None:
        result = self.service.verify(self.profile["profile_id"], b"ephemeral audio", "incoming.wav")
        self.assertAlmostEqual(result["similarity_score"], 0.9999745, places=5)
        self.assertEqual(result["score_type"], "cosine_similarity")
        self.assertEqual(result["identity_outcome"], "UNCERTAIN")
        self.assertFalse(result["threshold_validated"])
        self.assertIn("not a probability", result["score_range"])

    def test_low_similarity_is_not_labeled_mismatch_or_fake(self) -> None:
        self.extractor.extract_embedding.return_value = np.array([0.0, 1.0])
        result = self.service.verify(self.profile["profile_id"], b"ephemeral audio", "incoming.wav")
        self.assertLess(result["similarity_score"], 0.02)
        self.assertEqual(result["identity_outcome"], "UNCERTAIN")

    def test_model_version_mismatch_returns_uncertain_without_score(self) -> None:
        self.extractor.MODEL_SOURCE = "different-model"
        result = self.service.verify(self.profile["profile_id"], b"ephemeral audio", "incoming.wav")
        self.assertIsNone(result["similarity_score"])
        self.assertEqual(result["identity_outcome"], "UNCERTAIN")
        self.assertIn("model versions differ", result["decision_reason"])

    def test_unknown_profile_is_reported(self) -> None:
        with self.assertRaises(KeyError):
            self.service.verify("missing-profile", b"ephemeral audio", "incoming.wav")


if __name__ == "__main__":
    unittest.main()
