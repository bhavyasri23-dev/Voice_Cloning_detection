from __future__ import annotations

import unittest

from app.services.combined_analysis_service import CombinedAnalysisService
from app.services.security_service import SecurityAnalysisService


class CombinedAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = CombinedAnalysisService()
        self.identity = {"identity_outcome": "MATCH", "similarity_score": 0.8, "score_type": "cosine_similarity", "threshold_validated": True}
        self.spoof = {"verdict": "REAL", "confidence": 0.9, "threshold": 0.5, "scores": {"svm": 0.1, "cnn": 0.2, "random_forest": 0.15, "ensemble": 0.15}}

    def test_all_four_independent_outcome_combinations(self) -> None:
        expected = {
            ("MATCH", "REAL"): "LIKELY_GENUINE_REGISTERED_SPEAKER",
            ("MATCH", "FAKE"): "POSSIBLE_CLONED_VOICE_IMPERSONATION",
            ("MISMATCH", "REAL"): "IDENTITY_NOT_VERIFIED_OTHER_SPEAKER_POSSIBLE",
            ("MISMATCH", "FAKE"): "POSSIBLE_SYNTHETIC_IMPERSONATION",
        }
        for (identity, spoof), decision in expected.items():
            with self.subTest(identity=identity, spoof=spoof):
                result = self.service.analyze(
                    {**self.identity, "identity_outcome": identity},
                    {**self.spoof, "verdict": spoof},
                )
                self.assertEqual(result["security_decision"], decision)

    def test_uncertain_identity_preserves_spoof_evidence_but_decision_is_insufficient(self) -> None:
        result = self.service.analyze({"identity_outcome": "UNCERTAIN", "similarity_score": 0.83}, {**self.spoof, "verdict": "FAKE"})
        self.assertEqual(result["security_decision"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result["identity_outcome"], "UNCERTAIN")
        self.assertEqual(result["spoof_verdict"], "FAKE")
        self.assertEqual(result["spoof_scores"], self.spoof["scores"])

    def test_missing_or_uncertain_evidence_never_invents_a_combined_result(self) -> None:
        self.assertEqual(self.service.analyze(None, self.spoof)["security_decision"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(self.service.analyze(self.identity, None)["security_decision"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(self.service.analyze(self.identity, {**self.spoof, "verdict": "UNCERTAIN"})["security_decision"], "INSUFFICIENT_EVIDENCE")

    def test_security_guidance_does_not_call_mismatch_fake(self) -> None:
        analysis = self.service.analyze({"identity_outcome": "MISMATCH"}, {**self.spoof, "verdict": "REAL"})
        guidance = SecurityAnalysisService().assess_combined(analysis)
        self.assertEqual(guidance["security_decision"], "IDENTITY_NOT_VERIFIED_OTHER_SPEAKER_POSSIBLE")
        self.assertIn("may be another genuine person", guidance["reason"])
        self.assertIn("not evidence of AI-generated speech", guidance["recommendation"])


if __name__ == "__main__":
    unittest.main()
